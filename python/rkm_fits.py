"""Shared fit batching, deterministic keys and restartable trace orchestration.

The emitted method owns every numerical transition, synchronization and
admission decision. This module only prepares inputs, batches compatible fits,
indexes trace blocks and commits complete carries. It never retries a failed
fit or removes a diagnostic exception from the attempted-fit ledger.
"""
from collections import defaultdict
from copy import deepcopy
import importlib.metadata
import os
from pathlib import Path
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np
import treebars as tb

from rkm_bundle import FitJob, ExportBundle
from rkm_state import chain_report, value
from rkm_jax import compiler_options as _compiler_options
from rkm_storage import Store, atomic_json, canonical, digest, file_digest, output_lock
from rkm_trace import PrefixIndex, trace_block

SELECTION_WARNING = (
    "Completion-based chain selection can bias inference. Inspect all chain outcomes; "
    "diagnostics on admitted draws cannot rule out that bias.")


def fit_key(seed, fit_id, chain, purpose):
    """Version-1 SHA256 fit identity, then independent chain/purpose domains."""
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if not isinstance(fit_id, str) or not fit_id:
        raise ValueError("fit_id must be a nonempty string")
    if purpose not in ("warmup", "sampling", "initialization", "method") or chain < 0:
        raise ValueError("unknown key domain")
    key = jax.random.key(seed, impl="threefry2x32")
    identity = bytes.fromhex(digest(canonical(["rkm-fit-key-v1", fit_id])))
    for word in np.frombuffer(identity, dtype=">u4"):
        key = jax.random.fold_in(key, int(word))
    key = jax.random.fold_in(key, chain)
    return jax.random.fold_in(key, {"warmup": 1, "sampling": 2, "initialization": 3, "method": 4}[purpose])


def fingerprint(value):
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise TypeError("input mapping keys must be strings")
        return digest(canonical({k: fingerprint(v) for k, v in value.items()}))
    if value is None:
        return digest(b"null")
    try:
        array = np.asarray(value)
    except ValueError:
        return digest(canonical([fingerprint(v) for v in value]))
    if array.dtype.hasobject:
        raise TypeError("object-valued inputs need an explicit numeric or string representation")
    shape = list(array.shape)
    array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
    return digest(canonical(dict(dtype=array.dtype.str, shape=shape)) + array.tobytes())


def _signature(tree):
    leaves, structure = jax.tree.flatten(tree)
    return dict(tree=str(structure), leaves=[dict(shape=list(np.shape(a)), dtype=np.asarray(a).dtype.str)
                                           for a in leaves])


def _stack(trees):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *trees)


def _slice(tree, index):
    return jax.tree.map(lambda x: x[index], tree)


def _jit(function):
    return jax.jit(function, compiler_options=_compiler_options())


def _graph_fingerprint(executable):
    # JAX exposes this text for inspection, without a stability guarantee.
    # Keep it as audit evidence, never as an executable or an identity gate.
    representation = executable.as_text()
    return None if not representation else digest(representation.encode())


def _environment():
    files = ("rkm_fits.py", "rkm_bundle.py", "rkm_jax.py", "rkm_state.py", "rkm_blackjax.py", "rkm_storage.py", "rkm_trace.py",
             "rkm_warmuphmc.py", "rkm_lanes.py")
    return dict(python=platform.python_version(),
        packages={n: importlib.metadata.version(n) for n in ("jax", "jaxlib", "numpy", "blackjax")},
        accelerator_packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                              if d.metadata["Name"].lower().replace("_", "-").startswith(("jax-cuda", "nvidia-"))},
        runtime={n: file_digest(Path(__file__).with_name(n)) for n in files},
        treebars=file_digest(tb.__file__), x64=bool(jax.config.jax_enable_x64),
        backend=jax.default_backend(), devices=[dict(platform=d.platform, kind=d.device_kind, id=d.id)
                                                for d in jax.devices()],
        host=platform.node(), system=platform.platform(), xla_flags=os.environ.get("XLA_FLAGS", ""),
        prng="threefry2x32", key_scheme="rkm-fit-key-v1", compiler_options=_compiler_options())


def _compiled(bundle, segment_draws, data, starts, warm_keys, sample_keys, timing):
    """Compile initialize/round/judge for these shapes and return the first carry.

    Data, starts and keys are arguments of every executable, and each fit's
    state template is built from its own prepared data inside the compiled
    initializer. One compilation therefore serves every batch with the same
    shapes, and no fit's stored state holds values derived from another fit.
    """
    def initialize_one(prepared, initial, warm, sample):
        method = bundle.bind(prepared)
        template = bundle.template(prepared, segment_draws)
        def chain(values, warm_key, sample_key):
            state = template
            for name, v in values.items():
                state = method.WRITERS[method.QUANTITIES.index(name)](state, v)
            root = "chain_key" if "chain_key" in method.QUANTITIES else "key"
            state = method.WRITERS[method.QUANTITIES.index(root)](state, warm_key)
            if "sampling_key" in method.QUANTITIES:
                state = method.WRITERS[method.QUANTITIES.index("sampling_key")](state, sample_key)
            return state
        states = jax.vmap(chain)(initial, warm, sample)
        return method.begin_quorum(states, bundle.min_completed, jnp.asarray(bundle.thresholds))

    started = time.perf_counter()
    init = _jit(jax.vmap(initialize_one)).lower(data, starts, warm_keys, sample_keys).compile()
    timing["compile"] += time.perf_counter() - started
    started = time.perf_counter()
    carry = jax.block_until_ready(init(data, starts, warm_keys, sample_keys))
    timing["initialize"] += time.perf_counter() - started

    def round_one(prepared, c):
        return bundle.bind(prepared).round_quorum(c)

    def judge_one(prepared, c, endpoints, count):
        method = bundle.bind(prepared)
        def publish(c):
            states = jax.vmap(method.WRITERS[method.QUANTITIES.index("mass_prefix")])(c.states, endpoints)
            states = jax.vmap(method.WRITERS[method.QUANTITIES.index("mass_prefix_count")])(states, count)
            return method.judge_quorum(c._replace(states=states))
        return jax.lax.cond(c.pending, publish, lambda c: c, c)

    started = time.perf_counter()
    run = _jit(jax.vmap(round_one)).lower(data, carry).compile()
    endpoints = jnp.zeros((len(starts["step_size"]), bundle.chains, 21), dtype=bundle.dtype)
    counts = value(bundle.module, carry.states, "draw_index")
    judge = _jit(jax.vmap(judge_one)).lower(data, carry, endpoints, counts).compile()
    timing["compile"] += time.perf_counter() - started
    memory = run.memory_analysis()
    allocation = None if memory is None else dict(argument_bytes=memory.argument_size_in_bytes,
        output_bytes=memory.output_size_in_bytes, temporary_bytes=memory.temp_size_in_bytes,
        alias_bytes=memory.alias_size_in_bytes)
    graphs = {name: _graph_fingerprint(executable)
              for name, executable in (("initialize", init), ("round", run), ("judge", judge))}
    return carry, init, run, judge, allocation, graphs


def _outcomes(bundle, states, index):
    reports = chain_report(bundle.module, states)
    for chain, report in enumerate(reports):
        report["warmup_divergences"] = int(value(bundle.module, states, "warmup_divergences")[chain])
        report["sampling_divergences"] = int(value(bundle.module, states, "sampling_divergences")[chain])
        report["transitions"] = int(value(bundle.module, states, "transitions")[chain])
        report["epochs_recorded"] = sorted(index.chains[chain])
    return reports


def run_fits(bundle, jobs, output, *, batch_size, segment_draws, resume=False, lanes=None):
    """Run all fits with isolated chain quorums and an atomic checkpoint per round.

    Resume requires identical sources, inputs, starts, environment and batching.
    Fit order is canonicalized by ID. Key ownership is independent of batching;
    bitwise equality across different compiled batch shapes is not promised.
    All trace blocks include every chain, even excluded or nonfinite outcomes.
    Batches with the same prepared shapes and length share one compilation,
    kept on the bundle for later calls in this process. A resume continues
    interrupted and pending batches; committed complete batches are not rerun.
    The root ledger is written when a call starts and when it ends; read it
    with ``fit_ledger`` after a hard stop.

    A ``WarmupHMCBundle`` runs each batch's chains on ``lanes`` lanes (default:
    every chain of the batch at once), batched by gradient evaluation: a fit's
    lanes are released as soon as its quorum settles and refilled with queued
    chains (``rkm_lanes``). Such a run cannot yet resume an interrupted batch.
    """
    if batch_size < 1 or segment_draws < 1:
        raise ValueError("batch_size and segment_draws must be positive")
    jobs = sorted(list(jobs), key=lambda j: j.fit_id)
    if len({j.fit_id for j in jobs}) != len(jobs):
        raise ValueError("duplicate fit IDs")
    if any(not isinstance(j.fit_id, str) or not j.fit_id for j in jobs):
        raise ValueError("fit IDs must be nonempty strings")
    with output_lock(output):
        root = Store(output)
        try:
            return _run_locked(bundle, jobs, root, batch_size, segment_draws, resume, lanes)
        except BaseException as error:
            atomic_json(root.directory / f"error-{time.time_ns()}.json",
                dict(type=type(error).__name__, message=str(error), resume=resume))
            raise


def fit_ledger(output):
    """The root ledger of ``output``, reconciled with its batch manifests.

    Each batch's manifest is its own commit point; the root ledger is written
    when a ``run_fits`` call starts and when it returns or raises. After a hard
    stop it therefore still lists that call's fits as pending. This reader
    reports those whose batch manifest is complete as complete and those with
    a partial batch manifest as interrupted.
    """
    output = Path(output)
    if not (output / "manifest.json").exists():
        raise FileNotFoundError(f"no committed run in {output}")
    ledger, saved = Store(output).manifest(), {}
    for fit_id, attempt in ledger["attempts"].items():
        group = attempt.get("group")
        if attempt["status"] != "pending" or not (output / group / "manifest.json").exists():
            continue
        if group not in saved:
            saved[group] = Store(output / group).manifest()
        if saved[group]["identity_hash"] != ledger["identity_hash"] or fit_id not in saved[group]["ids"]:
            raise ValueError(f"batch {group} does not belong to this run")
        ledger["attempts"][fit_id] = (
            dict(status="complete", group=group, diagnostics=saved[group]["fits"][fit_id]["diagnostics"])
            if saved[group]["complete"] else
            dict(status="interrupted", group=group, error_type=None,
                 error="stopped before its batch completed"))
    return ledger


def admitted_draws(output, fit_id):
    """The retained draws of a completed fit's admitted chains, read back from ``output``.

    A chain's retained draws are the trace blocks of its final epoch (its
    ``restarts`` count), in order of their ``start`` offsets, which must be
    contiguous from 0. Returns a dict with ``draws`` (draws × coordinates, the
    admitted chains one after another in chain order), ``log_density`` (one per
    draw), ``chains`` (the admitted chain indices), ``lengths`` (draws per
    admitted chain) and ``outcomes`` (every chain's outcome, admitted or not:
    see ``SELECTION_WARNING``), plus ``batch_timing`` in seconds for the batch
    containing the fit. Raises unless the fit completed.
    """
    output = Path(output)
    attempt = fit_ledger(output)["attempts"][fit_id]
    if attempt["status"] != "complete":
        raise ValueError(f"fit {fit_id!r} is {attempt['status']}, not complete")
    store = Store(output / attempt["group"])
    manifest = store.manifest()
    fit = manifest["fits"][fit_id]
    outcomes = fit["outcomes"]
    chains = [c for c, o in enumerate(outcomes) if o.get("status") == "admitted"]
    # Copy the retained slices so the block's discarded epochs, excluded
    # chains and diagnostic arrays can be released before reading the next.
    pieces = {c: [] for c in chains}
    dimension = 0
    for reference in fit["traces"]:
        block = store.read_arrays(reference)
        dimension = block["draws"].shape[1]
        for c in chains:
            n = int(block["count"][c])
            if n > 0 and int(block["epoch"][c]) == int(outcomes[c]["restarts"]):
                if n > min(block["draws"].shape[-1], block["log_density"].shape[-1]):
                    raise ValueError(f"chain {c} of fit {fit_id!r}: count exceeds trace block capacity")
                pieces[c].append((int(block["start"][c]), block["draws"][c, :, :n].T.copy(),
                                  block["log_density"][c, :n].copy()))
    draws, densities, lengths = [], [], []
    for c in chains:
        offset = 0
        for start, positions, log_density in sorted(pieces[c], key=lambda piece: piece[0]):
            if start != offset:
                raise ValueError(f"chain {c} of fit {fit_id!r}: trace block at {start}, expected {offset}")
            draws.append(positions)
            densities.append(log_density)
            offset += len(positions)
        if offset != int(outcomes[c].get("retained_draws", offset)):
            raise ValueError(f"chain {c} of fit {fit_id!r}: trace length differs from its recorded total")
        lengths.append(offset)
    return dict(
        draws=np.concatenate(draws) if draws else np.zeros((0, dimension)),
        log_density=np.concatenate(densities) if densities else np.zeros(0),
        chains=chains, lengths=lengths, outcomes=outcomes, batch_timing=manifest.get("timing", {}))


def _run_locked(bundle, jobs, root, batch_size, segment_draws, resume, lanes=None):
    prepared, initials, attempts, groups = {}, {}, {}, defaultdict(list)
    identities = []
    for job in jobs:
        identity = dict(fit_id=job.fit_id, seed=job.seed, parent=job.parent)
        attempts[job.fit_id] = dict(status="pending")
        try:
            fit_key(job.seed, job.fit_id, 0, "warmup")  # validate before compilation
            identity.update(inputs=fingerprint(job.inputs), initial=fingerprint(job.initial))
            prepared[job.fit_id] = bundle.prepare(deepcopy(job.inputs))
            initials[job.fit_id] = bundle.initial_values(job, prepared[job.fit_id])
            identity.update(prepared=fingerprint(prepared[job.fit_id]),
                            initial_values=fingerprint(initials[job.fit_id]))
            signature = digest(canonical(_signature((prepared[job.fit_id], initials[job.fit_id]))))
            groups[signature].append(job)
        except Exception as error:
            attempts[job.fit_id] = dict(status="invalid", error_type=type(error).__name__, error=str(error))
        identities.append(identity)
    batches = []
    for signature in sorted(groups):
        for offset in range(0, len(groups[signature]), batch_size):
            batch = groups[signature][offset:offset + batch_size]
            group_id = digest(canonical([signature, [job.fit_id for job in batch]]))
            batches.append((signature, group_id, batch))
            for job in batch:
                attempts[job.fit_id] = dict(status="pending", group=group_id)
    identity = dict(bundle=bundle.identity, environment=_environment(), jobs=identities,
                    batch_size=batch_size, segment_draws=segment_draws, padding=0)
    if bundle.kind == "warmuphmc":
        lanes = batch_size * bundle.chains if lanes is None else lanes
        if lanes < 1:
            raise ValueError("lanes must be positive")
        identity.update(lanes=lanes)
    elif lanes is not None:
        raise ValueError("only a warmuphmc bundle schedules chains on lanes")
    identity_hash = digest(canonical(identity))
    if (root.directory / "manifest.json").exists():
        if not resume:
            raise FileExistsError("output already has a committed run; choose resume=True or a new output")
        ledger = fit_ledger(root.directory)
        if ledger["identity_hash"] != identity_hash:
            raise ValueError("restart identity mismatch (sources, data, starts, settings, environment or batching)")
        attempts = ledger["attempts"]
    else:
        ledger = dict(identity=identity, identity_hash=identity_hash, attempts=attempts,
                      selection_warning=SELECTION_WARNING if bundle.kind != "fixed_dense" else None)
        root.commit(ledger)

    # Between that commit and the one below, each batch's own manifest is its
    # commit point: rewriting this ledger per batch would cost time and disk
    # quadratic in the number of fits.
    try:
        with tb.with_progress("state", description="RKM fits", snapshot=os.environ.get("KB_PROGRESS_FILE")) as progress:
            for signature, group_id, batch in batches:
                ids = [job.fit_id for job in batch]
                if all(attempts[i]["status"] == "complete" for i in ids):
                    continue  # Committed by an earlier call; not rerun.
                store = Store(root.directory / group_id)
                with tb.with_progress(progress, description=f"Fits {', '.join(ids)}") as group_progress:
                    try:
                        if bundle.kind == "warmuphmc":
                            manifest = _run_group_lanes(bundle, batch, prepared, initials, store,
                                identity_hash, segment_draws, lanes, group_progress)
                        else:
                            manifest = _run_group(bundle, batch, prepared, initials, store, identity_hash,
                                                  signature, segment_draws, resume, group_progress)
                    except BaseException as error:
                        for fit_id in ids:
                            attempts[fit_id] = dict(status="interrupted", group=group_id,
                                error_type=type(error).__name__, error=str(error))
                        raise
                    for fit_id in ids:
                        attempts[fit_id] = dict(status="complete", group=group_id,
                            diagnostics=manifest["fits"][fit_id]["diagnostics"])
    finally:
        root.commit(ledger)
    return root.manifest()


def _run_group(bundle, jobs, prepared, initials, store, identity_hash, signature, segment_draws,
               resume, progress):
    ids = [j.fit_id for j in jobs]
    saved = store.manifest() if (store.directory / "manifest.json").exists() else None
    if saved and (not resume or saved["identity_hash"] != identity_hash or saved["ids"] != ids):
        raise ValueError("group restart identity mismatch")
    timing = {k: 0.0 for k in ("compile", "initialize", "device", "transfer", "checkpoint", "diagnostics")}
    started = time.perf_counter()
    data = _stack([prepared[i] for i in ids])
    starts = _stack([initials[i] for i in ids])
    # Centring carries one continuous method stream through warm-up, sampling
    # and restarts. The fixed policy has an independent frozen-sampling stream.
    purpose = "warmup" if bundle.kind == "fixed_dense" else "method"
    warm = _stack([jnp.stack([fit_key(j.seed, j.fit_id, c, purpose) for c in range(bundle.chains)]) for j in jobs])
    sample = _stack([jnp.stack([fit_key(j.seed, j.fit_id, c, "sampling") for c in range(bundle.chains)]) for j in jobs])
    timing["initialize"] += time.perf_counter() - started
    key = (digest(canonical(bundle.identity)), signature, len(ids), segment_draws)
    reused = key in bundle.executables
    with tb.with_progress(progress, description="Initialize" if reused else "Compile and initialize"):
        if reused:
            init, run, judge, allocation, graphs = bundle.executables[key]
            started = time.perf_counter()
            carry = jax.block_until_ready(init(data, starts, warm, sample))
            timing["initialize"] += time.perf_counter() - started
        else:
            carry, init, run, judge, allocation, graphs = _compiled(
                bundle, segment_draws, data, starts, warm, sample, timing)
            bundle.executables[key] = (init, run, judge, allocation, graphs)
    indices = [PrefixIndex(bundle.chains) for _ in ids]
    fits = {i: dict(traces=[], outcomes=None, diagnostics=None) for i in ids}
    if saved:
        carry = store.restore(saved["checkpoint"], carry)
        fits = saved["fits"]
        for i, fit_id in enumerate(ids):
            for reference in fits[fit_id]["traces"]:
                indices[i].append(store.read_arrays(reference))
        for k in timing:
            timing[k] += saved["timing"][k]
    manifest = dict(identity_hash=identity_hash, ids=ids, coordinates=bundle.coordinates,
        coordinate_frame="model", fits=fits, timing=timing, allocation=allocation,
        compilations=(saved["compilations"] if saved else []) + [dict(graph_sha256=graphs, reused=reused)],
        complete=False, host=platform.node())

    def commit():
        started = time.perf_counter()
        manifest["checkpoint"] = store.checkpoint(carry)
        timing["checkpoint"] += time.perf_counter() - started
        started = time.perf_counter()
        store.commit(manifest)
        timing["checkpoint"] += time.perf_counter() - started

    if not saved:
        commit()
    with tb.with_progress(progress, description="Warm-up and sampling rounds") as rounds:
        while not np.all(np.asarray(carry.finished)):
            was_finished = np.asarray(carry.finished)
            started = time.perf_counter()
            pending = jax.block_until_ready(run(data, carry))
            timing["device"] += time.perf_counter() - started
            started = time.perf_counter()
            host = jax.device_get(pending.states)
            timing["transfer"] += time.perf_counter() - started
            endpoints = []
            counts = np.asarray(value(bundle.module, host, "draw_index"))
            epochs = np.asarray(value(bundle.module, host, "restarts"))
            for i, fit_id in enumerate(ids):
                if not was_finished[i]:
                    block = trace_block(bundle.module, _slice(host, i))
                    if np.any(block["count"]):
                        indices[i].append(block)
                        started = time.perf_counter()
                        fits[fit_id]["traces"].append(store.write_arrays(block))
                        timing["checkpoint"] += time.perf_counter() - started
                endpoints.append(indices[i].endpoints(epochs[i], counts[i], bundle.dtype))
            started = time.perf_counter()
            endpoints, counts = jax.device_put(np.stack(endpoints)), jax.device_put(counts)
            jax.block_until_ready((endpoints, counts))
            timing["transfer"] += time.perf_counter() - started
            started = time.perf_counter()
            carry = jax.block_until_ready(judge(data, pending, endpoints, counts))
            timing["device"] += time.perf_counter() - started
            commit()
            tb.update_progress(rounds, f"round {int(np.max(np.asarray(carry.rounds)))}")

    started = time.perf_counter()
    host = jax.device_get(carry.states)
    for i, fit_id in enumerate(ids):
        fits[fit_id]["outcomes"] = _outcomes(bundle, _slice(host, i), indices[i])
        try:
            finite = True
            for reference in fits[fit_id]["traces"]:
                block = store.read_arrays(reference)
                for c, n in enumerate(block["count"]):
                    finite &= bool(np.all(np.isfinite(block["draws"][c, :, :int(n)])))
                    finite &= bool(np.all(np.isfinite(block["log_density"][c, :int(n)])))
            fits[fit_id]["diagnostics"] = dict(status="ok" if finite else "nonfinite", finite=finite,
                scope="all recorded chains and epochs; mixing diagnostics remain a consumer view")
        except Exception as error:
            fits[fit_id]["diagnostics"] = dict(status="error", error_type=type(error).__name__, error=str(error))
    timing["diagnostics"] += time.perf_counter() - started
    manifest["complete"] = True
    commit()
    return manifest


def _run_group_lanes(bundle, jobs, prepared, initials, store, identity_hash, segment_draws, lanes, progress):
    """One batch of a warmuphmc bundle on its lanes (``rkm_lanes.run_lanes``)."""
    from rkm_lanes import run_lanes
    ids = [j.fit_id for j in jobs]
    if (store.directory / "manifest.json").exists():
        saved = store.manifest()
        if saved.get("complete") and saved["identity_hash"] == identity_hash and saved["ids"] == ids:
            return saved
        raise NotImplementedError("a lane-scheduled batch cannot resume yet; rerun it into a new output")
    keys = {j.fit_id: jnp.stack([fit_key(j.seed, j.fit_id, c, "method") for c in range(bundle.chains)])
            for j in jobs}
    manifest = dict(identity_hash=identity_hash, ids=ids, coordinates=bundle.coordinates,
                    coordinate_frame="model", complete=False, host=platform.node(), lanes=lanes)
    store.commit(manifest)
    with tb.with_progress(progress, description="Warm-up and sampling rounds") as rounds:
        def on_round(n, settled, busy):
            tb.update_progress(rounds, f"round {n}: {int(settled.sum())} of {len(ids)} fits settled, "
                                       f"{int(busy.sum())} lanes busy")
        result = run_lanes(bundle, jobs, prepared, initials, keys, lanes=lanes,
                           segment_draws=segment_draws, store=store, on_round=on_round)
    fits = {}
    for fit_id in ids:
        finite = True
        for reference in result["traces"][fit_id]:
            block = store.read_arrays(reference)
            for c, n in enumerate(block["count"]):
                finite &= bool(np.all(np.isfinite(block["draws"][c, :, :int(n)])))
                finite &= bool(np.all(np.isfinite(block["log_density"][c, :int(n)])))
        fits[fit_id] = dict(traces=result["traces"][fit_id], outcomes=result["outcomes"][fit_id],
            diagnostics=dict(status="ok" if finite else "nonfinite", finite=finite,
                scope="all recorded chains and epochs; mixing diagnostics remain a consumer view"))
    manifest.update(fits=fits, timing=result["timing"], rounds=result["rounds"], complete=True)
    store.commit(manifest)
    return manifest
