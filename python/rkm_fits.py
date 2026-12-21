"""Shared fit batching, deterministic keys and restartable trace orchestration.

The emitted method owns every numerical transition, synchronization and
admission decision. This module only prepares inputs, batches compatible fits,
indexes trace blocks and commits complete carries. It never retries a failed
fit or removes a diagnostic exception from the attempted-fit ledger.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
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
from rkm_reader import run_reader
from rkm_compaction import compact_fit_traces, register_fit_consumer
from rkm_storage import Store, atomic_json, canonical, digest, file_digest, output_lock
from rkm_trace import PrefixIndex, retained_trace, trace_block
from rkm_diagnostics import diagnose_retained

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
             "rkm_warmuphmc.py", "rkm_lanes.py", "rkm_diagnostics.py", "rkm_compaction.py")
    return dict(python=platform.python_version(),
        packages={n: importlib.metadata.version(n) for n in ("jax", "jaxlib", "numpy", "scipy", "blackjax", "arviz-stats")},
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
    interrupted and pending batches. A finalized fit is "quorum_failed" if
    fewer than min_completed chains were admitted. Both final statuses are
    terminal on resume, and a shortfall leaves the other fits free to finish.
    The root ledger is written when a call starts and when it ends; read it
    with ``fit_ledger`` after a hard stop.

    A ``WarmupHMCBundle`` runs each batch's chains on ``lanes`` lanes (default:
    every chain of the batch at once), batched by gradient evaluation: a fit's
    lanes are released as soon as its quorum settles and refilled with queued
    chains (``rkm_lanes``). Between rounds it commits a checkpoint of every
    lane's state and the scheduler's, so a resume continues an interrupted
    batch from its last commit exactly; a stop loses the rounds since then.
    A ``ReplicaExchangeBundle`` batch commits likewise between calibration
    rounds and between sampling segments, and resumes on the physical lane
    count it started with. For GPU replica exchange, ``lanes`` bounds physical
    concurrency. The group
    manifest's ``lane_plan`` records the chosen width and allocator budget.
    """
    return _fit_call(bundle, jobs, output, batch_size, segment_draws, resume, lanes, finalize=True)


def sample_fits(bundle, jobs, output, *, batch_size, segment_draws, resume=False, lanes=None):
    """Run the sampling stage of run_fits, with the same arguments and restart rules.

    Each newly sampled batch commits its traces, outcomes and diagnostic inputs.
    Its attempts have status "sampled" until finalize_fit_diagnostics(output)
    or a synchronous run_fits resume commits the reports.
    """
    return _fit_call(bundle, jobs, output, batch_size, segment_draws, resume, lanes, finalize=False)


def _fit_call(bundle, jobs, output, batch_size, segment_draws, resume, lanes, finalize):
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
            if resume and (root.directory / "manifest.json").exists():
                # Refuse before preparing/compiling a model, including completed
                # batches that ordinary resume would otherwise silently skip.
                groups = {a["group"] for a in root.manifest()["attempts"].values() if "group" in a}
                for group in groups:
                    Store(root.directory / group).require_raw()
            return _run_locked(bundle, jobs, root, batch_size, segment_draws, resume, lanes, finalize)
        except BaseException as error:
            atomic_json(root.directory / f"error-{time.time_ns()}.json",
                dict(type=type(error).__name__, message=str(error), resume=resume))
            raise


def fit_ledger(output):
    """The root ledger of ``output``, reconciled with its batch manifests.

    After a hard stop the root ledger can lag behind a batch's own manifest.
    This reader recovers sampled and completed batches from their commit
    points, and reports unfinished sampling in a partial batch as interrupted.
    For older completed attempts it derives the quorum counts and fit status
    from the saved chain outcomes and the run's original min_completed.
    """
    output = Path(output)
    if not (output / "manifest.json").exists():
        raise FileNotFoundError(f"no committed run in {output}")
    return _reconcile(Store(output).manifest(), output)


def _reconcile(ledger, output):
    by_group = defaultdict(list)
    for fit_id, attempt in ledger["attempts"].items():
        legacy_complete = attempt["status"] == "complete" and "quorum" not in attempt
        if legacy_complete or attempt["status"] in ("pending", "interrupted", "sampled"):
            by_group[attempt["group"]].append(fit_id)
    for group, ids in by_group.items():
        if not (output / group / "manifest.json").exists():
            if any(ledger["attempts"][i]["status"] in ("sampled", "complete") for i in ids):
                raise FileNotFoundError(f"batch {group} is missing its manifest")
            continue
        saved = Store(output / group).manifest()
        if saved["identity_hash"] != ledger["identity_hash"] or not set(ids).issubset(saved["ids"]):
            raise ValueError(f"batch {group} does not belong to this run")
        for fit_id in ids:
            if saved["complete"] or saved.get("sampled"):
                fit = saved["fits"][fit_id]
                required = ledger["identity"]["bundle"]["settings"]["min_completed"]
                admitted = sum(chain["status"] == "admitted" for chain in fit["outcomes"])
                attempt = dict(status="sampled", group=group, quorum=dict(admitted=admitted, required=required))
                if saved["complete"]:
                    attempt.update(status="complete" if admitted >= required else "quorum_failed",
                                   diagnostics=fit["diagnostics"])
            elif ledger["attempts"][fit_id]["status"] == "interrupted":
                continue  # Preserve a recorded sampling exception.
            else:
                attempt = dict(status="interrupted", group=group, error_type=None,
                               error="stopped before its batch completed")
            ledger["attempts"][fit_id] = attempt
    # Compaction has a separate durable commit point and never rewrites the
    # sampling manifests. Reconcile its disposition even after an interrupted
    # unlink, without pretending to verify the removed bytes.
    groups = {a["group"] for a in ledger["attempts"].values() if "group" in a}
    for group in groups:
        if not (output / group / "compaction.json").exists():
            continue
        store = Store(output / group)
        record = store.compaction()
        if record:
            if (record["identity_hash"] != ledger["identity_hash"] or
                    file_digest(store.directory / "manifest.json") != record["manifest_sha256"]):
                raise ValueError("compaction provenance no longer matches the batch manifest")
            for fit_id, fit in store.manifest()["fits"].items():
                removed = sum(ref["file"] in record["files"] for ref in fit["traces"])
                if removed:
                    ledger["attempts"][fit_id].update(
                        trace_disposition="compacted" if removed == len(fit["traces"]) else "partial",
                        recompute_required=True)
    return ledger


def _finalize_group(store, manifest, progress):
    started = time.perf_counter()
    coordinates = manifest["coordinates"]
    for fit_id in manifest["ids"]:
        fit = manifest["fits"][fit_id]
        with tb.with_progress(progress, description=f"Diagnostics for {fit_id}") as report:
            tb.update_progress(report, "Reading retained draws")
            def on_block(start, stop):
                tb.update_progress(report, f"Coordinates {start + 1}–{stop} of {len(coordinates)}")
            fit["diagnostics"] = diagnose_retained(store, fit_id, fit, coordinates,
                                                   manifest["rhat_threshold"], on_block=on_block)
    manifest["timing"]["diagnostics"] = time.perf_counter() - started
    manifest["complete"] = True
    store.commit(manifest)


def finalize_fit_diagnostics(output):
    """Commit reports for sampled batches from disk in a CPU-only environment.

    Completed batches are skipped. Pending, interrupted and invalid attempts
    retain their status. Retry after an I/O failure or a process interruption.
    """
    output = Path(output)
    with output_lock(output):
        ledger = fit_ledger(output)
        groups = dict.fromkeys(a["group"] for a in ledger["attempts"].values() if a["status"] == "sampled")
        root = Store(output)
        try:
            with tb.with_progress("state", description="Fit diagnostics",
                                  snapshot=os.environ.get("KB_PROGRESS_FILE")) as progress:
                for group in groups:
                    store = Store(output / group)
                    _finalize_group(store, store.manifest(), progress)
        finally:
            _reconcile(ledger, output)
            if ledger != root.manifest():
                root.commit(ledger)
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
    if attempt.get("recompute_required"):
        Store(output / attempt["group"]).require_raw()
    if attempt["status"] == "quorum_failed":
        quorum = attempt["quorum"]
        raise ValueError(f"fit {fit_id!r} is quorum_failed: admitted {quorum['admitted']} "
                         f"of {quorum['required']} required")
    if attempt["status"] != "complete":
        raise ValueError(f"fit {fit_id!r} is {attempt['status']}, not complete")
    store = Store(output / attempt["group"])
    manifest = store.manifest()
    fit = manifest["fits"][fit_id]
    trace, _, _ = retained_trace(store, fit_id, fit)
    return dict(trace, outcomes=fit["outcomes"], batch_timing=manifest.get("timing", {}))


def _run_locked(bundle, jobs, root, batch_size, segment_draws, resume, lanes, finalize):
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
        levels = getattr(bundle, "levels", 1)
        lanes = batch_size * bundle.chains * levels if lanes is None else lanes
        if not isinstance(lanes, (int, np.integer)) or lanes < levels:
            raise ValueError(f"lanes must be an integer of at least {levels}")
        lanes = int(lanes)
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
    def sampled_batches(progress):
        for signature, group_id, batch in batches:
            ids = [job.fit_id for job in batch]
            if all(attempts[i]["status"] in ("complete", "quorum_failed") for i in ids):
                continue
            store = Store(root.directory / group_id)
            if all(attempts[i]["status"] == "sampled" for i in ids):
                if finalize:
                    yield store, store.manifest()
                continue
            with tb.with_progress(progress, description=f"Fits {', '.join(ids)}") as group_progress:
                try:
                    if bundle.kind == "warmuphmc":
                        manifest = _run_group_lanes(bundle, batch, prepared, initials, store,
                            identity_hash, segment_draws, lanes, resume, group_progress)
                    else:
                        manifest = _run_group(bundle, batch, prepared, initials, store, identity_hash,
                                              signature, segment_draws, resume, group_progress)
                    manifest.update(sampled=True, rhat_threshold=bundle.settings["rhat_threshold"])
                    lane_state = manifest.pop("lane_state", None)
                    store.commit(manifest)
                    if lane_state:
                        store.discard(lane_state["checkpoint"]["block"])
                except BaseException as error:
                    for fit_id in ids:
                        attempts[fit_id] = dict(status="interrupted", group=group_id,
                            error_type=type(error).__name__, error=str(error))
                    raise
            yield store, manifest

    try:
        with tb.with_progress("state", description="RKM fits", snapshot=os.environ.get("KB_PROGRESS_FILE")) as progress:
            with ThreadPoolExecutor(max_workers=1) as worker:
                pending_report = None
                try:
                    for store, manifest in sampled_batches(progress):
                        if finalize:
                            # Sample one batch while the previous report runs.
                            # Join it before submitting the next one.
                            if pending_report is not None:
                                pending_report.result()
                            pending_report = worker.submit(_finalize_group, store, manifest, progress)
                finally:
                    if pending_report is not None:
                        pending_report.result()
    finally:
        root.commit(_reconcile(ledger, root.directory))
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

    if saved:
        # A stop after the last round may leave no further rounds to commit.
        manifest["checkpoint"] = saved["checkpoint"]
    else:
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

    host = jax.device_get(carry.states)
    for i, fit_id in enumerate(ids):
        fits[fit_id]["outcomes"] = _outcomes(bundle, _slice(host, i), indices[i])
    return manifest


def _run_group_lanes(bundle, jobs, prepared, initials, store, identity_hash, segment_draws, lanes,
                     resume, progress):
    """One batch of a warmuphmc bundle on its lanes (``rkm_lanes.run_lanes``).

    The batch manifest's ``lane_state`` is the scheduler's latest checkpoint,
    from which a resume continues; the sampled commit drops it.
    """
    from rkm_lanes import run_lanes
    from rkm_replica import ReplicaExchangeBundle
    ids = [j.fit_id for j in jobs]
    replica = isinstance(bundle, ReplicaExchangeBundle)
    saved = store.manifest() if (store.directory / "manifest.json").exists() else None
    if saved and (not resume or saved["identity_hash"] != identity_hash or saved["ids"] != ids):
        raise ValueError("group restart identity mismatch")
    if saved and saved.get("complete"):
        return saved
    if saved and "lane_state" not in saved:
        # Batches from releases before lane checkpoints (later for replica exchange) commit none.
        raise NotImplementedError(
            "this lane batch committed no lane checkpoint to resume from; rerun it into a new output")
    keys = {j.fit_id: jnp.stack([fit_key(j.seed, j.fit_id, c, "method") for c in range(bundle.chains)])
            for j in jobs}
    if saved:
        resumed = saved.get("resumed_at_rounds", []) + [saved["lane_state"]["rounds"]]
        manifest = dict(saved, resumed_at_rounds=resumed)
    else:
        manifest = dict(identity_hash=identity_hash, ids=ids, coordinates=bundle.coordinates,
                        coordinate_frame="model", complete=False, host=platform.node(), lanes=lanes)
        store.commit(manifest)
    with tb.with_progress(progress, description="Warm-up and sampling rounds") as rounds:
        def on_round(n, settled, busy):
            tb.update_progress(rounds, f"round {n}: {int(settled.sum())} of {len(ids)} fits settled, "
                                       f"{int(busy.sum())} lanes busy")
        runner = getattr(bundle, "run_lanes", partial(run_lanes, bundle))

        def on_commit(record):
            previous = manifest.get("lane_state")
            manifest["lane_state"] = record
            store.commit(manifest)
            if previous and previous["checkpoint"]["block"]["file"] != record["checkpoint"]["block"]["file"]:
                store.discard(previous["checkpoint"]["block"])
        options = dict(on_commit=on_commit, saved=saved and saved["lane_state"])
        if replica:
            def on_plan(plan):
                manifest["lane_plan"] = plan
                store.commit(manifest)
                tb.update_progress(rounds, f"{plan['physical_lanes']} physical replica lanes "
                                   f"({plan['requested_lanes']} requested)")
            options["on_plan"] = on_plan
        result = runner(jobs, prepared, initials, keys, lanes=lanes,
                        segment_draws=segment_draws, store=store, on_round=on_round, **options)
    fits = {i: dict(traces=result["traces"][i], outcomes=result["outcomes"][i], diagnostics=None)
            for i in ids}
    result["timing"]["diagnostics"] = 0.0
    manifest.update(fits=fits, timing=result["timing"], rounds=result["rounds"])
    return manifest
