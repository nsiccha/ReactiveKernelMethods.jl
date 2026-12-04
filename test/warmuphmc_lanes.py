"""run_fits with a warmuphmc bundle on fewer lanes than chains: refill and quorums.

Usage: python test/warmuphmc_lanes.py <bundle from test/warmuphmc_bundle.jl> <new output>
       python test/warmuphmc_lanes.py <bundles from test/warmuphmc_bundle.jl DIR precision>

Eight Gaussian fits with different scales, four chains each, run on 12 lanes:
every fit must settle its quorum, chains must be refilled onto released lanes,
and each fit's admitted draws must have the fit's scales.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_bundle import FitJob, WarmupHMCBundle
from rkm_fits import run_fits
from rkm_lanes import LaneExecutables
from rkm_storage import Store


def check_lane_precision(directory):
    """Compile and execute the first batched round with x64 on in all four exports."""
    print("lane precision on", jax.devices())
    for dtype in (np.float32, np.float64):
        for halo in ("ring", "online"):
            path = Path(directory) / f"{dtype.__name__.capitalize()}-{halo}"
            bundle = WarmupHMCBundle(path, chains=2, init="start")
            assert jax.config.jax_enable_x64
            assert bundle.dtype == dtype and bundle.settings["method"]["halo"] == halo
            job = FitJob("gaussian", {"scales": [1.0, 1.5]}, seed=13)
            prepared = bundle.prepare(job.inputs)
            stacked = jax.tree.map(lambda x: jnp.expand_dims(x, 0), prepared)
            lane_fit = jnp.zeros(2, dtype=jnp.int32)
            lanes = LaneExecutables(bundle, bundle.segment_length)
            template = bundle.template(prepared, bundle.segment_length)
            states = jax.tree.map(lambda x: jnp.stack([x, x]), template)
            keys = jax.random.split(jax.random.key(job.seed), bundle.chains)
            states = lanes.start(stacked, states, jnp.ones(2, dtype=bool), lane_fit,
                                 bundle.initial_values(job, prepared), keys)
            args = (stacked, lane_fit, states, jnp.asarray(bundle.segment_evaluations))
            run = lanes.run.lower(*args).compile()
            fields = jax.device_get(lanes.read(run(*args),
                ("evaluations", "in_transition", "n_states", "halo_size", "halo_sum_q")))
            evaluations = fields["evaluations"] + np.where(fields["in_transition"], fields["n_states"], 0)
            assert np.all(evaluations == bundle.segment_evaluations), fields
            assert np.all(fields["halo_size"] > 0), fields
            assert fields["halo_sum_q"].dtype == dtype and np.isfinite(fields["halo_sum_q"]).all()
            print(path.name, "evaluations", evaluations, "halo size", fields["halo_size"])


def check_round_storage():
    with TemporaryDirectory() as directory:
        store = Store(directory)
        blocks = [(str(i), dict(draws=np.arange(i + 7, dtype=np.float32))) for i in range(2)]
        legacy = store.write_arrays(blocks[0][1])
        refs = store.write_round(blocks)
        first, second = refs.values()
        assert first["file"] == second["file"] and second["offset"] == first["bytes"]
        assert first["sha256"] == legacy["sha256"]
        for fit_id, arrays in blocks:
            np.testing.assert_array_equal(store.read_arrays(refs[fit_id])["draws"], arrays["draws"])
        np.testing.assert_array_equal(store.read_arrays(legacy)["draws"], blocks[0][1]["draws"])
        store.commit(dict(complete=False))
        path = store.directory / first["file"]
        with path.open("r+b") as stream:
            stream.write(b"X")
        with np.testing.assert_raises_regex(ValueError, "checksum mismatch"):
            store.read_arrays(first)
        np.testing.assert_array_equal(store.read_arrays(second)["draws"], blocks[1][1]["draws"])
        with path.open("r+b") as stream:
            stream.truncate(second["offset"])
        with np.testing.assert_raises_regex(ValueError, "truncated"):
            store.read_arrays(second)
        with np.testing.assert_raises_regex(ValueError, "invalid"):
            store.read_arrays(dict(first, file="../" + first["file"]))
        existing = set(store.directory.iterdir())
        with patch("rkm_storage.os.replace", side_effect=OSError("failed publication")):
            with np.testing.assert_raises_regex(OSError, "failed publication"):
                store.write_round(blocks[1:])
        assert set(store.directory.iterdir()) == existing
        assert not store.manifest()["complete"]


def check_starts(bundle_dir, job):
    # Compare the bundle's shared start to the same points supplied per chain,
    # and check that callers choosing direct positions keep those values.
    shared = WarmupHMCBundle(bundle_dir, chains=4, init="pathfinder_from_start")
    prepared = shared.prepare(job.inputs)
    points = np.tile(np.asarray(shared.metadata["start"], dtype=shared.dtype), (shared.chains, 1))
    def initial(bundle, **values):
        return bundle.initial_values(FitJob(job.fit_id, job.inputs, job.seed, values), prepared)

    exported = initial(shared)
    same_points = initial(shared, position=points)
    np.testing.assert_allclose(same_points["position"], exported["position"], atol=1e-8)
    np.testing.assert_allclose(same_points["inverse_mass"], exported["inverse_mass"], atol=1e-8)
    assert not np.allclose(exported["position"], points)
    assert not np.allclose(exported["inverse_mass"], 1)

    points = points + np.arange(shared.chains)[:, None] + 1
    default = WarmupHMCBundle(bundle_dir, chains=4)
    from_points = initial(default, position=points)
    overridden = initial(shared, position=points)
    np.testing.assert_array_equal(from_points["position"], overridden["position"])
    np.testing.assert_array_equal(from_points["inverse_mass"], overridden["inverse_mass"])
    assert not np.allclose(from_points["position"], exported["position"])
    metric = np.full_like(points, 2.5)
    direct = initial(default, position=points, inverse_mass=metric)
    np.testing.assert_array_equal(direct["position"], points)
    np.testing.assert_array_equal(direct["inverse_mass"], metric)
    metric_only = initial(shared, inverse_mass=metric)
    np.testing.assert_array_equal(metric_only["position"], exported["position"])
    np.testing.assert_array_equal(metric_only["inverse_mass"], metric)
    direct = initial(WarmupHMCBundle(bundle_dir, init="start"), position=points)
    np.testing.assert_array_equal(direct["position"], points)
    np.testing.assert_array_equal(direct["inverse_mass"], np.ones_like(points))
    points[1, 0] = np.nan
    with np.testing.assert_raises_regex(ValueError, r"nonfinite .*chains \[2\]"):
        initial(default, position=points)


def main(bundle_dir, output):
    check_round_storage()
    bundle = WarmupHMCBundle(bundle_dir, chains=4, init="start")
    if bundle.n_cells:
        return centring(bundle, output)
    d = len(bundle.coordinates)
    rng = np.random.default_rng(5)
    jobs = [FitJob(fit_id=f"fit{i}", inputs=dict(scales=np.exp(rng.uniform(-2, 2, d))), seed=100 + i)
            for i in range(8)]
    check_starts(bundle_dir, jobs[0])
    ledger = run_fits(bundle, jobs, output, batch_size=8, segment_draws=bundle.segment_length, lanes=12)
    attempts = ledger["attempts"]
    assert all(a["status"] == "complete" for a in attempts.values()), attempts
    group = next(iter(attempts.values()))["group"]
    store = Store(Path(output) / group)
    manifest = store.manifest()
    files = {ref["file"] for fit in manifest["fits"].values() for ref in fit["traces"]}
    assert files == {p.name for p in store.directory.glob("*.npzpack")}
    assert 0 < len(files) <= manifest["rounds"]
    print("rounds", manifest["rounds"], "lanes", manifest["lanes"], "timing",
          {k: round(v, 1) for k, v in manifest["timing"].items()})
    for job in jobs:
        fit = manifest["fits"][job.fit_id]
        outcomes = fit["outcomes"]
        statuses = [o.get("status") for o in outcomes]
        admitted = [o["chain"] - 1 for o in outcomes if o.get("status") == "admitted"]
        assert len(admitted) >= bundle.min_completed, (job.fit_id, statuses)
        diagnostics = fit["diagnostics"]
        assert diagnostics["admitted_chains"] == admitted and diagnostics["finite"]
        assert diagnostics["status"] == ("disagree" if diagnostics["max_rhat"] > 1.02 else "ok")
        draws = {c: [] for c in admitted}
        for reference in fit["traces"]:
            block = store.read_arrays(reference)
            for c in admitted:
                if int(block["epoch"][c]) == outcomes[c]["restarts"] and block["count"][c]:
                    draws[c].append(block["draws"][c, :, :int(block["count"][c])])
        pooled = np.concatenate([np.concatenate(v, axis=1) for v in draws.values()], axis=1)
        ratio = pooled.std(axis=1) / job.inputs["scales"]
        depths = [o.get("sampling_depths") for o in outcomes if o.get("started")]
        steps = [o.get("step_size") for o in outcomes if o.get("started")]
        print(job.fit_id, statuses, "sd/scale", np.round(ratio, 2), "steps", np.round(steps, 3),
              "sampling depths", depths)
        assert pooled.shape[1] >= bundle.min_completed * 200
        assert np.all(np.abs(ratio - 1) < 0.25), ratio
    print("all fits settled with admitted draws of the right scale")


def centring(bundle, output):
    """The one-cell funnel bundle with adaptive centring (test/warmuphmc_bundle.jl
    DIR centring): sharp data move chains from the non-centred start, so lanes
    run the between-rounds transport; every fit settles with finite draws.
    A chain whose first window passes WarmupHMC's scale test never restarts and
    keeps its non-centred frame with a small step, which the quorum may flag
    `stuck_stepsize`, as WarmupHMC's own does; so admission is not asserted."""
    jobs = [FitJob(fit_id=f"fit{i}", inputs=dict(y=1.5, sigma=s), seed=200 + i)
            for i, s in enumerate((0.05, 0.05, 0.1, 0.2, 0.5, 1.0))]
    ledger = run_fits(bundle, jobs, output, batch_size=6, segment_draws=bundle.segment_length, lanes=10)
    attempts = ledger["attempts"]
    group = next(iter(attempts.values()))["group"]
    store = Store(Path(output) / group)
    manifest = store.manifest()
    print("rounds", manifest["rounds"], "lanes", manifest["lanes"], "timing",
          {k: round(v, 1) for k, v in manifest["timing"].items()})
    updates = 0
    for job in jobs:
        outcomes = manifest["fits"][job.fit_id]["outcomes"]
        admitted = sum(chain["status"] == "admitted" for chain in outcomes)
        attempt = attempts[job.fit_id]
        assert attempt["quorum"] == {"admitted": admitted, "required": bundle.min_completed}
        assert attempt["status"] == ("complete" if admitted >= bundle.min_completed else "quorum_failed")
        started = [o for o in outcomes if o.get("started")]
        assert all(o["centering_rejections"] == 0 for o in started)
        updates += sum(o["centering_updates"] for o in started)
        for reference in manifest["fits"][job.fit_id]["traces"]:
            block = store.read_arrays(reference)
            assert np.all(np.isfinite(block["draws"]))
        print(job.fit_id, "sigma", job.inputs["sigma"], [o.get("status") for o in outcomes],
              "controls", [o["control"] for o in started],
              "updates", [o["centering_updates"] for o in started], "steps",
              np.round([o["step_size"] for o in started], 3))
    assert updates > 0, "no chain moved its centring"
    print(f"all fits settled; {updates} centring updates ran between rounds")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check_lane_precision(sys.argv[1])
    else:
        main(*sys.argv[1:])
