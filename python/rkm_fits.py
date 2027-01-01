"""Shared fit batching, deterministic keys and restartable trace orchestration.

The emitted method owns every numerical transition, synchronization and
admission decision. This module only prepares inputs, batches compatible fits,
indexes trace blocks and commits complete carries. It never retries a failed
fit or removes a diagnostic exception from the attempted-fit ledger.
"""
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
import importlib.metadata
import os
from pathlib import Path
import platform
import re
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import treebars as tb

from rkm_bundle import FitJob, ExportBundle
from rkm_jax import compiler_options as _compiler_options
from rkm_reader import run_reader
from rkm_compaction import compact_fit_traces, register_fit_consumer
from rkm_storage import Store, atomic_json, canonical, digest, file_digest, output_lock
from rkm_trace import retained_trace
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
    if isinstance(value, Mapping):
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


def _prepared_leaves(prepared):
    """The prepared data as the pytree that JAX reads, but with strings as leaves.

    JAX keeps strings in the structure, whose text gives an array of them by its
    address in memory. Another call does not repeat that address.
    """
    return jax.tree.flatten(dict(prepared), is_leaf=lambda x: isinstance(x, (np.ndarray, str)))


def _leaf_fingerprint(leaf):
    return repr(leaf.tolist()) if isinstance(leaf, np.ndarray) and leaf.dtype.hasobject else fingerprint(leaf)


def prepared_fingerprint(prepared):
    """What ``prepare_data`` made of a fit's inputs: every value and the structure around them.

    The prepared data are a mapping but no dict, and may hold what ``fingerprint``
    refuses in inputs: lists of records, arrays of strings, rows packed in a class
    of the model's module.
    """
    leaves, structure = _prepared_leaves(prepared)
    return digest(canonical([str(structure), [_leaf_fingerprint(x) for x in leaves]]))


def _holds_nan(leaf):
    return isinstance(leaf, np.ndarray) and leaf.dtype.hasobject and any(
        isinstance(x, (float, complex, np.generic)) and x != x for x in leaf.flat)


def _signature(fit_id, prepared, initial):
    """What fits must share to run as one batch. It names the batch's folder, so every call must repeat it.

    A string is static to JAX: fits whose strings differ cannot be stacked, so
    its contents count here, where a number's shape and dtype are enough. A NaN
    among strings equals no other NaN, so such a fit is a batch of its own.
    """
    def described(leaf):
        array = np.asarray(leaf)
        entry = dict(type=type(leaf).__name__, shape=list(array.shape), dtype=array.dtype.str)
        return entry if array.dtype.kind in "biufc" else dict(entry, contents=_leaf_fingerprint(leaf))
    leaves, structure = _prepared_leaves(prepared)
    starts, start_structure = jax.tree.flatten(initial)
    return dict(names=list(prepared), data=[str(structure), [described(x) for x in leaves]],
                starts=[str(start_structure), [described(x) for x in starts]],
                alone=fit_id if any(map(_holds_nan, leaves)) else None)


def _installed_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _runner_packages():
    """The versions of the packages that every fit runs with.

    One that is not installed raises ``PackageNotFoundError``. This needs no
    bundle, so a caller can ask before it writes an export.
    """
    return {n: importlib.metadata.version(n) for n in ("jax", "jaxlib", "numpy", "scipy", "arviz-stats")}


def _environment(bundle):
    files = ("rkm_fits.py", "rkm_bundle.py", "rkm_checks.py", "rkm_jax.py", "rkm_state.py", "rkm_nuts_random.py",
             "rkm_storage.py", "rkm_trace.py", "rkm_warmuphmc.py", "rkm_stream.py", "rkm_lanes.py",
             "rkm_diagnostics.py", "rkm_compaction.py")
    environment = dict(python=platform.python_version(),
        packages=_runner_packages(),
        accelerator_packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                              if d.metadata["Name"].lower().replace("_", "-").startswith(("jax-cuda", "nvidia-"))},
        runtime={n: file_digest(Path(__file__).with_name(n)) for n in files},
        treebars=file_digest(tb.__file__), x64=bool(jax.config.jax_enable_x64),
        backend=jax.default_backend(), devices=[dict(platform=d.platform, kind=d.device_kind, id=d.id)
                                                for d in jax.devices()],
        host=platform.node(), system=platform.platform(), xla_flags=os.environ.get("XLA_FLAGS", ""),
        prng="threefry2x32", key_scheme="rkm-fit-key-v1", compiler_options=_compiler_options())
    # What a model's module may need beyond JAX. ReactiveKernels solves an ODE with both packages. A model without
    # one can import equinox for its loops, inside functions that a fit need not call, so a missing package is no
    # error here. Only a module with an ODE has a choice of solver, read from RK_JAX_ODE_KERNEL when it is loaded.
    source = (bundle.directory / "model.py").read_text(encoding="utf-8")
    packages = {n: _installed_version(n) for n in ("diffrax", "equinox")
                if re.search(rf"^\s*(import\b.*\b{n}\b|from\s+{n}\b)", source, re.MULTILINE)}
    if "diffrax" in packages:  # its stiff solver finds roots and solves linear systems with these two
        packages.update({n: _installed_version(n) for n in ("lineax", "optimistix")})
    if packages:
        environment.update(model_packages=packages)
    if hasattr(bundle.model, "RK_ODE_KERNEL"):
        environment.update(ode_kernel=bundle.model.RK_ODE_KERNEL)
    return environment


def run_fits(bundle, jobs, output, *, batch_size, segment_draws, resume=False, lanes=None):
    """Run all fits with isolated chain quorums and atomic lane checkpoints.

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

    Each bundle runs each batch's chains on ``lanes`` lanes (default:
    every chain of the batch at once), batched by gradient evaluation: a fit's
    lanes are released as soon as its quorum settles and refilled with queued
    chains (``rkm_lanes``). Between rounds it commits a checkpoint of every
    lane's state and the scheduler's, so a resume continues an interrupted
    batch from its last commit exactly; a stop loses the rounds since then.
    A batch that stopped before its first commit has no manifest, and a
    resume starts it again. A ``ReplicaExchangeBundle`` batch commits likewise
    between calibration rounds and between sampling segments, first when its
    lanes are sized, and resumes on the physical lane count it started with.
    Dense fits need at least one lane per sibling
    (lanes >= chains) to share tuning. For GPU replica exchange, ``lanes`` bounds physical
    concurrency. The group
    manifest's ``lane_plan`` records the chosen width and allocator budget.
    The manifest's ``shared_inputs`` names the prepared inputs that the batch
    was given once because they are equal in all its fits.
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


def _place(where):
    return where.get("coordinate", "the log density")


def _agreement_words(report):
    """What a stored report says of how the chains agree, as far as it was computed."""
    reasons = []
    # Reports from before the comparison with unfinished chains have no `left_out`.
    for left in report.get("left_out", ()):
        if left["result"] == "disagrees":
            reasons.append(f"chain {left['chain']} (counted from 0), which was left out unfinished, differs from "
                           f"the kept chains in the {left['worst']['measure']} of {_place(left['worst'])}")
    rhat, worst = report["max_rhat"], report["worst"]
    if rhat is not None:
        words = f"R-hat is {'infinite' if rhat == 'Infinity' else round(rhat, 4)} for {_place(worst['max_rhat'])}"
        above = float(rhat) > report["rhat_threshold"]
        reasons.append(words + (f", above {report['rhat_threshold']}" if above else ""))
    for name in ("bulk", "tail"):
        ess = report[f"min_{name}_ess"]
        if ess is not None:
            reasons.append(f"the smallest {name} ESS is {ess:.0f} for {_place(worst[f'min_{name}_ess'])}")
    return reasons


def _report_warning(fit_id, report):
    """What ``admitted_draws`` warns of where the stored report of a fit does not read ``ok``."""
    status = report["status"]
    if status == "disagree":
        return (f"The chains of fit {fit_id!r} disagree: {'; '.join(_agreement_words(report))}. Do not rely on a "
                "summary of these draws. The whole report is in `diagnostics`. The model may need more draws, other "
                "starts or another parametrization.")
    if status == "error":  # Such a report has nothing else.
        reasons = [f"the report failed with {report['error_type']}: {report['error']}"]
    else:
        reasons = ["a recorded draw of some chain is not finite"] if status == "nonfinite" else []
        reasons += [f"chain {left['chain']} (counted from 0), which was left out unfinished, neither clearly agrees "
                    "nor clearly disagrees with the kept chains"
                    for left in report.get("left_out", ()) if left["result"] == "unchecked"]
        if "reason" in report:
            reasons.append(f"R-hat was not computed ({report['reason']})")
        reasons += [f"`{name}` is undefined for {_place(undefined['first'])}, the first of {undefined['count']}"
                    for name, undefined in report.get("undefined", {}).items()]
        reasons += _agreement_words(report)
    return (f"The diagnostics of fit {fit_id!r} read `{status}`: {'; '.join(reasons)}. "
            "The whole report is in `diagnostics`.")


def admitted_draws(output, fit_id, *, warn=True):
    """The retained draws of a completed fit's admitted chains, read back from ``output``.

    A chain's retained draws are the trace blocks of its final epoch (its
    ``restarts`` count), in order of their ``start`` offsets, which must be
    contiguous from 0. Returns a dict with ``draws`` (draws × coordinates, the
    admitted chains one after another in chain order), ``log_density`` (one per
    draw), ``chains`` (the admitted chain indices), ``lengths`` (draws per
    admitted chain) and ``outcomes`` (every chain's outcome, admitted or not:
    see ``SELECTION_WARNING``), plus ``batch_timing`` in seconds for the batch
    containing the fit, and ``diagnostics``, the fit's report as it was stored.

    Warns for every ``status`` of the report but ``ok``, and returns the same draws.
    With ``warn=False`` that is left to the caller.

    Raises unless the fit completed. A fit of ``sample_fits`` has no report and is
    not complete until ``finalize_fit_diagnostics(output)`` has made it.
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
        raise ValueError(f"fit {fit_id!r} is {attempt['status']}, not complete" + (
            ": finalize_fit_diagnostics(output) makes its report" if attempt["status"] == "sampled" else ""))
    store = Store(output / attempt["group"])
    manifest = store.manifest()
    fit = manifest["fits"][fit_id]
    trace, _, _ = retained_trace(store, fit_id, fit)
    report = fit["diagnostics"]
    if warn and report["status"] != "ok":
        warnings.warn(_report_warning(fit_id, report), stacklevel=2)
    return dict(trace, outcomes=fit["outcomes"], batch_timing=manifest.get("timing", {}), diagnostics=report)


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
            identity.update(prepared=prepared_fingerprint(prepared[job.fit_id]),
                            initial_values=fingerprint(initials[job.fit_id]))
            signature = digest(canonical(_signature(job.fit_id, prepared[job.fit_id], initials[job.fit_id])))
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
    identity = dict(bundle=bundle.identity, environment=_environment(bundle), jobs=identities,
                    batch_size=batch_size, segment_draws=segment_draws, padding=0)
    levels = getattr(bundle, "levels", 1)
    lanes = batch_size * bundle.chains * levels if lanes is None else lanes
    minimum = bundle.chains if bundle.kind == "fixed_dense" else levels
    if isinstance(lanes, bool) or not isinstance(lanes, (int, np.integer)) or lanes < minimum:
        raise ValueError(f"lanes must be an integer of at least {minimum} for {bundle.kind}")
    lanes = int(lanes)
    identity.update(lanes=lanes)
    identity_hash = digest(canonical(identity))
    if (root.directory / "manifest.json").exists():
        if not resume:
            raise FileExistsError("output already has a committed run; choose resume=True or a new output")
        ledger = fit_ledger(root.directory)
        if ledger["identity_hash"] != identity_hash:
            raise ValueError("restart identity mismatch (sources, data, starts, settings, environment or batching)")
        moved = [i for i in sorted(attempts) if attempts[i].get("group") != ledger["attempts"][i].get("group")]
        if moved:
            raise ValueError(
                f"this resume would look for the batch folders of the fits {', '.join(moved)} under other names than "
                "the run recorded, and would sample them again. Run these fits in a new output. Fits that are "
                "complete can still be read from this one (fit_ledger, admitted_draws)")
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
                    manifest = _run_group_lanes(bundle, batch, prepared, initials, store,
                        identity_hash, segment_draws, lanes, resume, group_progress)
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


def _run_group_lanes(bundle, jobs, prepared, initials, store, identity_hash, segment_draws, lanes,
                     resume, progress):
    """One batch on its lanes (``rkm_lanes.run_lanes``).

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
    def roots(job, purpose):
        return jnp.stack([fit_key(job.seed, job.fit_id, c, purpose) for c in range(bundle.chains)])
    if bundle.kind == "fixed_dense":
        keys = {j.fit_id: roots(j, "warmup") for j in jobs}
        initials = {j.fit_id: dict(initials[j.fit_id], sampling_key=roots(j, "sampling")) for j in jobs}
    else:
        keys = {j.fit_id: roots(j, "method") for j in jobs}
    if saved:
        resumed = saved.get("resumed_at_rounds", []) + [saved["lane_state"]["rounds"]]
        manifest = dict(saved, resumed_at_rounds=resumed)
    else:
        # Not committed here: the batch's first commit is its first lane
        # checkpoint. A stop before that one leaves no manifest, and the
        # resume starts the batch again.
        manifest = dict(identity_hash=identity_hash, ids=ids, coordinates=bundle.coordinates,
                        coordinate_frame="model", complete=False, host=platform.node(), lanes=lanes)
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
                # The first lane checkpoint follows the plan and commits it.
                manifest["lane_plan"] = plan
                tb.update_progress(rounds, f"{plan['physical_lanes']} physical replica lanes "
                                   f"({plan['requested_lanes']} requested)")
            options["on_plan"] = on_plan
        result = runner(jobs, prepared, initials, keys, lanes=lanes,
                        segment_draws=segment_draws, store=store, on_round=on_round, **options)
    fits = {i: dict(traces=result["traces"][i], outcomes=result["outcomes"][i], diagnostics=None)
            for i in ids}
    result["timing"]["diagnostics"] = 0.0
    if "allocation" in result:
        manifest.update(allocation=result["allocation"], reused=result["reused"])
        if result.get("compilations"):
            manifest["compilations"] = result["compilations"]
    manifest.update(fits=fits, timing=result["timing"], rounds=result["rounds"],
                    shared_inputs=result["shared_inputs"])
    return manifest
