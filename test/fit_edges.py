"""Runner failure retention, key ownership and compiled allocation acceptance."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import treebars as tb
from rkm_bundle import ExportBundle, FitJob
from rkm_fits import run_fits, fit_key, fit_ledger, fingerprint, _compiled, _stack
from rkm_storage import Store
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
    result = run_fits(excluded, jobs[:1], path, batch_size=1, segment_draws=20)
    assert result["selection_warning"]
    store = groups(path)[0]
    fit = store.manifest()["fits"]["good"]
    assert fit["diagnostics"]["status"] == "unavailable" and not fit["diagnostics"]["admitted_chains"]
    assert all(o["status"] == "stuck_divergence" and o["retained_draws"] == 5 for o in fit["outcomes"])
    assert sum(int(np.sum(store.read_arrays(t)["count"])) for t in fit["traces"]) == 10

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
