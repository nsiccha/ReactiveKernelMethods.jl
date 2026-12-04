"""Runner failure retention, key ownership and compiled allocation acceptance."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from threading import Event
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import treebars as tb
from rkm_bundle import ExportBundle, FitJob
from rkm_fits import admitted_draws, run_fits, sample_fits, finalize_fit_diagnostics, fit_key, fit_ledger, fingerprint, _compiled, _stack
from rkm_storage import Store, output_lock
from rkm_blackjax import make_adaptive_nuts

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--allocation-only", action="store_true")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
inputs = dict(shift=np.zeros(3), scale=np.array([1.0, 2.0, 0.5]))


def bundle(kind="fixed_dense", draws=5):
    return ExportBundle(ROOT / "test/generated/orchestration" / f"{kind}-Float64",
        kind=kind, chains=2, draws=draws, warmup=20, window_length=20,
        max_windows=2, min_completed=2, variance_cond_target=50, max_tree_depth=3)


def groups(path):
    root = Store(path)
    ledger = root.manifest()
    return [Store(path / name) for name in sorted({a["group"] for a in ledger["attempts"].values()
                                                 if "group" in a})]


with tb.with_progress("state", description="RKM storage and allocation edges") as progress:
    keys = {(i, c, p): np.asarray(jax.random.key_data(fit_key(91, i, c, p))).tobytes()
            for i in ("a", "b", "c") for c in range(4)
            for p in ("warmup", "sampling", "initialization", "method")}
    assert len(set(keys.values())) == len(keys)
    for batch_size in (1, 2, 4):
        ids = ["c", "b", "a"]
        for offset in range(0, len(ids), batch_size):
            for i in ids[offset:offset + batch_size]:
                for c in range(4):
                    for p in ("warmup", "sampling", "initialization", "method"):
                        assert np.asarray(jax.random.key_data(fit_key(91, i, c, p))).tobytes() == keys[i,c,p]
    tb.update_progress(progress, "Independent key domains and batch-order invariance")

    memory = {}
    for kind in ("fixed_dense", "centering"):
        allocations = []
        for draws in (35, 35000):
            b = bundle(kind, draws)
            job = FitJob("memory", deepcopy(inputs), 91)
            prepared = b.prepare(job.inputs)
            initial = b.initial_values(job)
            timing = dict(compile=0., initialize=0.)
            keys_array = jnp.stack([fit_key(job.seed, job.fit_id, c, "warmup") for c in range(b.chains)])
            carry, _, _, _, allocation, _ = _compiled(b, 20,
                _stack([prepared]), _stack([initial]), _stack([keys_array]),
                _stack([keys_array]), timing)
            shapes = [(list(x.shape), str(x.dtype)) for x in jax.tree.leaves(carry)]
            allocations.append(dict(draws=draws, allocation=allocation, shapes=shapes, timing=timing))
        assert allocations[0]["allocation"] == allocations[1]["allocation"], allocations
        assert allocations[0]["shapes"] == allocations[1]["shapes"], allocations
        memory[kind] = allocations
        tb.update_progress(progress, f"{kind}: identical allocation at 35 and 35000 draws")
    if args.allocation_only:
        (args.output / "passed.json").write_text(json.dumps(dict(memory=memory), indent=2))
        print("Bounded compiled allocation passed on", jax.default_backend(), flush=True)
        sys.exit(0)

    # Later batches of the same shapes reuse the first batch's executables and
    # match an independent compilation in every stored leaf, valid or not.
    shared = bundle()
    four = [FitJob(name, dict(shift=np.full(3, 0.3 * i), scale=inputs["scale"]), 60 + i)
            for i, name in enumerate("abcd")]

    def committed(path, ids):
        store = next(s for s in groups(path) if s.manifest()["ids"] == ids)
        saved = store.manifest()
        blocks = [saved["checkpoint"]["block"]] + [t for i in ids for t in saved["fits"][i]["traces"]]
        return saved, [store.read_arrays(reference) for reference in blocks]

    path = args.output / "shared-compilation"
    result = run_fits(shared, four, path, batch_size=2, segment_draws=20)
    assert len(shared.executables) == 1
    (first, _), (second, reused_arrays) = committed(path, ["a", "b"]), committed(path, ["c", "d"])
    assert [m["compilations"] for m in (first, second)] == [
        [dict(graph_sha256=first["compilations"][0]["graph_sha256"], reused=r)] for r in (False, True)]
    assert second["timing"]["compile"] == 0 < first["timing"]["compile"]
    run_fits(bundle(), four[2:], args.output / "independent-compilation", batch_size=2, segment_draws=20)
    independent, fresh_arrays = committed(args.output / "independent-compilation", ["c", "d"])
    assert not independent["compilations"][0]["reused"]
    assert independent["fits"].keys() == second["fits"].keys() and len(fresh_arrays) == len(reused_arrays)
    for fit_id in second["fits"]:
        assert independent["fits"][fit_id]["outcomes"] == second["fits"][fit_id]["outcomes"]
    for fresh, reused in zip(fresh_arrays, reused_arrays):
        assert fresh.keys() == reused.keys()
        for leaf in fresh:
            np.testing.assert_array_equal(fresh[leaf], reused[leaf], err_msg=leaf)
    # Resuming a complete run reruns nothing: no batch manifest changes. The
    # same holds after a hard stop, which leaves the root ledger pending while
    # the batch manifests are complete; the ledger reader reconciles them.
    before = {s.directory.name: s.manifest() for s in groups(path)}
    assert run_fits(shared, four, path, batch_size=2, segment_draws=20, resume=True) == result
    Store(path).commit(dict(result, attempts={
        i: dict(status="pending", group=a["group"]) for i, a in result["attempts"].items()}))
    assert fit_ledger(path) == result
    assert run_fits(shared, four, path, batch_size=2, segment_draws=20, resume=True) == result
    assert {s.directory.name: s.manifest() for s in groups(path)} == before
    assert Store(path).manifest() == result
    tb.update_progress(progress, "Batches share one compilation and match an independent one exactly")

    staged = args.output / "staged"
    with patch("rkm_fits.diagnose_retained", side_effect=AssertionError("sampling computed diagnostics")):
        sampled = sample_fits(shared, four, staged, batch_size=2, segment_draws=20)
        assert all(a["status"] == "sampled" and "diagnostics" not in a for a in sampled["attempts"].values())
        Store(staged).commit(dict(sampled, attempts={
            i: dict(status="pending", group=a["group"]) for i, a in sampled["attempts"].items()}))
        assert fit_ledger(staged) == sampled
        with patch("rkm_fits._run_group", side_effect=AssertionError("sampled batch was rerun")):
            assert sample_fits(shared, four, staged, batch_size=2, segment_draws=20, resume=True) == sampled
    with output_lock(staged), np.testing.assert_raises_regex(RuntimeError, "another writer"):
        finalize_fit_diagnostics(staged)
    # Finalize in a process with no usable JAX backend. Exit just after the
    # first batch commit, before the root ledger or lock can be cleaned up.
    interrupted = subprocess.run(
        [sys.executable, str(ROOT / "test/fit_worker.py"), str(staged), "--stop-after-report"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cuda"))
    assert interrupted.returncode == 75 and Store(staged).manifest() == sampled

    # A retry that loses the second completion write still preserves the first.
    original_commit = Store.commit
    def fail_second(store, manifest):
        if manifest.get("complete") and manifest["ids"] == ["c", "d"]:
            raise OSError("interrupted publication")
        original_commit(store, manifest)

    with patch.object(Store, "commit", fail_second), np.testing.assert_raises_regex(OSError, "publication"):
        finalize_fit_diagnostics(staged)
    partial = fit_ledger(staged)["attempts"]
    assert [partial[i]["status"] for i in "abcd"] == ["complete", "complete", "sampled", "sampled"]
    first_path = staged / partial["a"]["group"] / "manifest.json"
    first_bytes = first_path.read_bytes()
    with patch("rkm_fits._run_group", side_effect=AssertionError("sampled batch was rerun")):
        finished = run_fits(shared, four, staged, batch_size=2, segment_draws=20, resume=True)
    assert first_path.read_bytes() == first_bytes and finished == result
    with patch("rkm_fits.diagnose_retained", side_effect=AssertionError("repeated diagnostics")):
        assert finalize_fit_diagnostics(staged) == result

    # The first report can wait for the second batch to finish sampling.
    # Its exception reaches the caller and both batches can still finalize.
    failed = args.output / "worker-error"
    second_sampled = Event()
    def record_sampling(store, manifest):
        original_commit(store, manifest)
        if manifest.get("sampled") and manifest["ids"] == ["c", "d"]:
            second_sampled.set()

    def fail_during_overlap(*args, **kwargs):
        assert second_sampled.wait(timeout=30), "diagnostics held up sampling the second batch"
        raise OSError("report read failed")

    with patch.object(Store, "commit", record_sampling), patch("rkm_fits.diagnose_retained", fail_during_overlap):
        with np.testing.assert_raises_regex(OSError, "report read failed"):
            run_fits(shared, four, failed, batch_size=2, segment_draws=20)
    assert all(a["status"] == "sampled" for a in fit_ledger(failed)["attempts"].values())
    assert finalize_fit_diagnostics(failed) == result

    # Older complete group manifests predate the sampled marker and settings.
    for store in groups(staged):
        legacy = store.manifest()
        del legacy["sampled"], legacy["rhat_threshold"]
        store.commit(legacy)
    Store(staged).commit(sampled)
    assert finalize_fit_diagnostics(staged) == result

    b = bundle()
    jobs = [FitJob("good", deepcopy(inputs), 91),
            FitJob("nonfinite", dict(shift=np.zeros(3), scale=np.zeros(3)), 92),
            FitJob("invalid", {}, 93)]
    path = args.output / "failed-fits"
    result = run_fits(b, jobs, path, batch_size=2, segment_draws=20)
    assert result["attempts"]["invalid"]["status"] == "invalid"
    assert result["attempts"]["good"]["diagnostics"].get("finite") is True
    assert result["attempts"]["nonfinite"]["diagnostics"]["status"] == "nonfinite"
    for store in groups(path):
        for fit in store.manifest()["fits"].values():
            assert all(o["retained_draws"] == 5 for o in fit["outcomes"])
            assert sum(int(np.sum(store.read_arrays(t)["count"])) for t in fit["traces"]) == 10
    tb.update_progress(progress, "Invalid and nonfinite attempts retained beside a successful fit")

    # The opaque test binding flags every sampling transition as divergent.
    # Admission remains entirely in the emitted centring method.
    excluded = bundle("centering", draws=5)
    excluded.settings["variance_cond_target"] = 1e6
    def excluded_binding(prepared):
        def factory(control):
            def density(q):
                position, jacobian = excluded.maps.map(q, control)
                return excluded.model.log_density(position, **prepared) + jacobian
            return density
        bindings = make_adaptive_nuts(factory, window_length=20, max_tree_depth=3)
        step = bindings["sampler_step"]
        def marked(*args):
            result = step(*args)
            return (*result[:-1], jnp.logical_or(result[-1], ~args[3]))
        return excluded.module.bind(**dict(bindings, sampler_step=marked))
    excluded.bind = excluded_binding
    path = args.output / "all-excluded"
    sampled = sample_fits(excluded, jobs[:1], path, batch_size=1, segment_draws=20)
    assert sampled["attempts"]["good"]["status"] == "sampled"
    assert sampled["attempts"]["good"]["quorum"] == {"admitted": 0, "required": 2}
    result = finalize_fit_diagnostics(path)
    attempt = result["attempts"]["good"]
    assert attempt["status"] == "quorum_failed" and attempt["quorum"] == sampled["attempts"]["good"]["quorum"]
    with np.testing.assert_raises_regex(ValueError, "admitted 0 of 2 required"):
        admitted_draws(path, "good")
    assert result["selection_warning"]
    store = groups(path)[0]
    fit = store.manifest()["fits"]["good"]
    assert fit["diagnostics"]["status"] == "unavailable" and not fit["diagnostics"]["admitted_chains"]
    assert all(o["status"] == "stuck_divergence" and o["retained_draws"] == 5 for o in fit["outcomes"])
    assert sum(int(np.sum(store.read_arrays(t)["count"])) for t in fit["traces"]) == 10

    # Older roots marked a reported fit complete even when it missed quorum.
    # Recover its verdict from outcomes without reading traces or rerunning diagnostics.
    legacy = deepcopy(result)
    legacy["attempts"]["good"]["status"] = "complete"
    del legacy["attempts"]["good"]["quorum"]
    Store(path).commit(legacy)
    with patch.object(Store, "read_arrays", side_effect=AssertionError("read trace during recovery")):
        assert fit_ledger(path) == result
        assert Store(path).manifest() == legacy
        assert finalize_fit_diagnostics(path) == result and Store(path).manifest() == result
    with patch("rkm_fits._run_group", side_effect=AssertionError("reran a terminal fit")):
        assert run_fits(excluded, jobs[:1], path, batch_size=1, segment_draws=20, resume=True) == result

    # A diagnostic exception remains a visible outcome, without retrying a fit.
    original_read = Store.read_arrays
    def failed_diagnostic(self, reference):
        arrays = original_read(self, reference)
        if "draws" in arrays:
            raise RuntimeError("injected diagnostic read failure")
        return arrays
    Store.read_arrays = failed_diagnostic
    try:
        result = run_fits(b, jobs[:1], args.output / "diagnostic-error", batch_size=1, segment_draws=20)
        assert result["attempts"]["good"]["diagnostics"]["status"] == "error"
    finally:
        Store.read_arrays = original_read

    original_checkpoint = Store.checkpoint
    def failed_disk(*_):
        raise OSError("injected checkpoint write failure")
    Store.checkpoint = failed_disk
    path = args.output / "infrastructure-error"
    try:
        try:
            run_fits(b, [jobs[0], FitJob("pending", deepcopy(inputs), 94)], path,
                     batch_size=1, segment_draws=20)
            raise AssertionError("infrastructure error was swallowed")
        except OSError:
            statuses = [a["status"] for a in Store(path).manifest()["attempts"].values()]
            assert sorted(statuses) == ["interrupted", "pending"]
            assert list(path.glob("error-*.json"))
    finally:
        Store.checkpoint = original_checkpoint
    # The same call with resume=True then finishes the interrupted and pending fits.
    resumed = run_fits(b, [jobs[0], FitJob("pending", deepcopy(inputs), 94)], path,
                       batch_size=1, segment_draws=20, resume=True)
    assert all(a["status"] == "complete" and a["diagnostics"].get("finite") is True
               for a in resumed["attempts"].values()), resumed["attempts"]

    # Changed-target starts contain only explicitly mapped model-frame values.
    initial = b.initial_values(jobs[0])
    initial["model_position"] += 0.1
    parent = dict(identity="a"*64, source_frame="model", target_frame="model",
        source_coordinates=list(b.coordinates), coordinate_mapping={n:n for n in b.coordinates})
    warm = FitJob("warm", dict(shift=np.ones(3), scale=inputs["scale"]), 95, initial, parent)
    invalid = FitJob("bad-parent", inputs, 96, initial, dict(parent, target_frame="sampler"))
    result = run_fits(b, [warm, invalid], args.output / "changed-target", batch_size=2, segment_draws=20)
    assert result["attempts"]["bad-parent"]["status"] == "invalid"
    assert result["attempts"]["warm"]["status"] == "complete"
    store = groups(args.output / "changed-target")[0]
    assert all(o["transitions"] == 25 and o["retained_draws"] == 5
               for o in store.manifest()["fits"]["warm"]["outcomes"])
    # A cold fit may override per-chain positions and step sizes without a
    # parent; dispersed starts and a smaller first step are consumer policy.
    defaults = b.initial_values(jobs[0])
    override = dict(model_position=defaults["model_position"] + 0.1 * np.array([[1.0], [-1.0]]),
                    step_size=np.full(2, 0.25))
    dispersed = FitJob("dispersed", deepcopy(inputs), 97, override)
    values = b.initial_values(dispersed)
    assert all(np.array_equal(values[name], override[name]) for name in override)
    assert all(np.array_equal(values[name], defaults[name]) for name in ("control", "inverse_mass"))
    unsupported = FitJob("bad-initial", deepcopy(inputs), 98, dict(gradient=np.zeros((2, 3))))
    result = run_fits(b, [dispersed, unsupported], args.output / "cold-initial", batch_size=2, segment_draws=20)
    assert result["attempts"]["bad-initial"]["status"] == "invalid"
    assert result["attempts"]["dispersed"]["diagnostics"].get("finite") is True
    recorded = {j["fit_id"]: j for j in result["identity"]["jobs"]}
    assert recorded["dispersed"]["parent"] is None and recorded["dispersed"]["initial"] != fingerprint(None)
    tb.update_progress(progress, "Diagnostic/infrastructure errors, changed-target and cold starts retained")
    (args.output / "passed.json").write_text(json.dumps(dict(memory=memory,
        checks="key domains; bounded allocation; shared compilation; ledger reconciliation; invalid/nonfinite fits; "
               "diagnostic/infrastructure errors; changed-target and cold starts"), indent=2))
print("Runner edge acceptance passed on", jax.default_backend(), flush=True)
