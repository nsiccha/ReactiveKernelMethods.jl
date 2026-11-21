"""run_fits with a warmuphmc bundle on fewer lanes than chains: refill and quorums.

Usage: python test/warmuphmc_lanes.py <bundle from test/warmuphmc_bundle.jl> <new output>

Eight Gaussian fits with different scales, four chains each, run on 12 lanes:
every fit must settle its quorum, chains must be refilled onto released lanes,
and each fit's admitted draws must have the fit's scales.
"""
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from rkm_bundle import FitJob, WarmupHMCBundle
from rkm_fits import run_fits
from rkm_storage import Store


def main(bundle_dir, output):
    bundle = WarmupHMCBundle(bundle_dir, chains=4, init="start")
    if bundle.n_cells:
        return centring(bundle, output)
    d = len(bundle.coordinates)
    rng = np.random.default_rng(5)
    jobs = [FitJob(fit_id=f"fit{i}", inputs=dict(scales=np.exp(rng.uniform(-2, 2, d))), seed=100 + i)
            for i in range(8)]
    ledger = run_fits(bundle, jobs, output, batch_size=8, segment_draws=bundle.segment_length, lanes=12)
    attempts = ledger["attempts"]
    assert all(a["status"] == "complete" for a in attempts.values()), attempts
    group = next(iter(attempts.values()))["group"]
    store = Store(Path(output) / group)
    manifest = store.manifest()
    print("rounds", manifest["rounds"], "lanes", manifest["lanes"], "timing",
          {k: round(v, 1) for k, v in manifest["timing"].items()})
    for job in jobs:
        fit = manifest["fits"][job.fit_id]
        outcomes = fit["outcomes"]
        statuses = [o.get("status") for o in outcomes]
        admitted = [o["chain"] - 1 for o in outcomes if o.get("status") == "admitted"]
        assert len(admitted) >= bundle.min_completed, (job.fit_id, statuses)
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
    assert all(a["status"] == "complete" for a in attempts.values()), attempts
    group = next(iter(attempts.values()))["group"]
    store = Store(Path(output) / group)
    manifest = store.manifest()
    print("rounds", manifest["rounds"], "lanes", manifest["lanes"], "timing",
          {k: round(v, 1) for k, v in manifest["timing"].items()})
    updates = 0
    for job in jobs:
        outcomes = manifest["fits"][job.fit_id]["outcomes"]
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
    main(*sys.argv[1:])
