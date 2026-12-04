"""Exercise the public cold-chain trace, quorum, model-frame exchange and failed calibration.

Run with a Gaussian warmuphmc_bundle.jl export, same-precision write_replica_exchange
modules and a new output directory. For adaptive maps pass --centering and an export
from warmuphmc_bundle.jl DIR replica-centring instead.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_bundle import FitJob
from rkm_fits import admitted_draws, finalize_fit_diagnostics, run_fits, sample_fits
from rkm_lanes import LaneExecutables
from rkm_replica import ReplicaExchangeBundle, _sample_segments, _warm_cohorts
from rkm_replica_memory import replica_lane_plan

MODEL = """
import jax.numpy as jnp
def prepare_data(separation):
    return dict(separation=jnp.asarray(separation))
def log_prior(q, **data):
    return -jnp.vdot(q, q) / 2
def log_jacobian(q, **data):
    return jnp.zeros((), q.dtype)
def log_likelihood(q, separation):
    v = q[0] * separation
    return jnp.logaddexp(v, -v) - jnp.log(2.)
def log_density(q, **data):
    return log_prior(q, **data) + log_likelihood(q, **data)
"""


def check_refill_schedule():
    # One slow temperature holds the first admission group. Another belongs to
    # a later chain of that fit and must be dropped when the fit settles.
    fits, chains, levels, lanes = 7, 3, 2, 5
    number = np.arange(fits * chains * levels).reshape(fits, chains, levels)
    duration = np.ones_like(number)
    duration[0, 0, 0], duration[0, 2, 0], duration[-1, -1, -1] = 6, 70, 50
    ids = list(range(fits))
    initials = {f: dict(number=number[f], duration=duration[f]) for f in ids}
    prepared = {f: np.asarray(f) for f in ids}
    keys = {f: jax.random.split(jax.random.key(f), chains) for f in ids}
    bundle = SimpleNamespace(chains=chains, levels=levels, betas=np.arange(levels),
        segment_evaluations=1, template=lambda data, draws: jnp.zeros(2, dtype=int))
    widths, assigned = [], []

    class TimedLanes:
        def start(self, data, states, mask, rows, initial, keys):
            fresh = np.stack((initial["number"], initial["duration"]), axis=1)
            return np.where(mask[:, None], fresh, states)

        def run(self, data, rows, states, evaluations):
            states = np.array(states).copy()
            live = states[:, 1] > 0
            tag = states[live, 0]
            # Check the actual model data and temperature after refill or compaction.
            np.testing.assert_array_equal(np.asarray(data[0])[rows[live]], tag // (chains * levels))
            np.testing.assert_array_equal(np.asarray(data[1])[rows[live]], tag % levels)
            widths.append(len(rows))
            assigned.append(set(tag))
            states[:, 1] -= 1
            return states

        def transport_pending(self, data, rows, states, busy):
            return states

        def read(self, states, names):
            return {n: np.where(states[:, 1] <= 0, 4, 2) if n == "phase" else states[:, 0] for n in names}

    settled = np.zeros(fits, bool)
    groups = _warm_cohorts(bundle, TimedLanes(), ids, prepared, initials, keys, lanes, 1, settled, lambda _: None)
    first, states = next(groups)
    assert first == [(0, 0), (0, 1)]
    np.testing.assert_array_equal(states["position"], number[0, :2])
    assert any(0 in tags and number[1, 0, 0] in tags for tags in assigned)
    settled[0] = True
    batches = [first]
    for group, states in groups:
        batches.append(group)
        np.testing.assert_array_equal(states["position"], [number[f, c] for f, c in group])
    rest = [(f, c) for f in ids[1:] for c in range(chains)]
    width = lanes // levels
    assert batches[1:] == [rest[i:i+width] for i in range(0, len(rest), width)]
    assert widths[0] == lanes and min(widths) == widths[-1] == 2
    lockstep = sum(len(g) * levels * max(duration[f, c].max() for f, c in g) for g in batches)
    assert sum(widths) < lockstep


def check(gaussian, methods, output):
    fixture = output / "mixture"
    fixture.mkdir(parents=True)
    for name in ("export.json", "method.py"):
        shutil.copyfile(gaussian / name, fixture / name)
    (fixture / "model.py").write_text(MODEL)
    bundle = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .25, .65, 1],
        chains=3, min_completed=2, init="start", steps=5, draws=1200)
    for bad in ([0, 0, 1], [0, .5], [0, np.nan, 1], [0, 1, .9, 1]):
        with np.testing.assert_raises_regex(ValueError, "strictly"):
            ReplicaExchangeBundle(fixture, methods=methods, temperatures=bad)
    dtype = bundle.dtype
    # Detailed balance with distinct, non-unit Jacobians at the two endpoints.
    pair = jax.jit(bundle.pair.bind(likelihood=lambda q: -(q[0]**2-4)**2,
        to_model=lambda q,c: (q*jnp.exp(c), c[0]), from_model=lambda q,c: q*jnp.exp(-c)).transition)
    c1, c2 = jnp.array([np.log(.5)], dtype), jnp.array([np.log(2.)], dtype)
    for left, right, u, want in ((-2.,.5,.5,(2.,-.5,True,0.)), (0.,1.,.5,(0.,1.,False,-16.)),
                                  (0.,1.,0.,(4.,0.,True,-16.))):
        actual = pair(jnp.array([left], dtype),jnp.array([right], dtype),c1,c2,dtype.type(0),dtype.type(1),dtype.type(u))
        np.testing.assert_allclose([actual[0][0],actual[1][0],actual[2],actual[3]],want,atol=1e-6)
    job = FitJob("mixture", {"separation": 3.}, seed=31871)
    run = output / "run"
    # Fit just one physical ladder at a time, but keep all three cold chains in
    # the original admission group. Judging after each chunk would omit one.
    data = bundle.prepare(job.inputs)
    args = (bundle, LaneExecutables(bundle, bundle.segment_length), _sample_segments(bundle),
            data, bundle.initial_values(job, data), jax.random.key(0))
    with patch("rkm_replica_memory.allocator_budget", return_value=1):
        with np.testing.assert_raises_regex(MemoryError, "One replica ladder"):
            replica_lane_plan(*args, 12, 1, bundle.segment_length)
    with patch("rkm_replica_memory.allocator_budget", return_value=2**40):
        one = replica_lane_plan(*args, bundle.levels, 1, bundle.segment_length)
    with patch("rkm_replica_memory.allocator_budget", return_value=one["estimated_peak_bytes"]):
        requested = np.int64(12) if dtype == np.float32 else None
        sampled = sample_fits(bundle, [job], run, batch_size=1, segment_draws=bundle.segment_length,
                              lanes=requested)
    assert sampled["attempts"][job.fit_id]["status"] == "sampled"
    group = sampled["attempts"][job.fit_id]["group"]
    plan = json.loads((run / group / "manifest.json").read_text())["lane_plan"]
    assert plan["requested_lanes"] == 12 and plan["physical_lanes"] < 2 * bundle.levels
    assert plan["stage_bytes"][plan["limiting_phase"]] == plan["estimated_peak_bytes"] <= plan["budget_bytes"]
    # Omitted and explicit full-batch widths still have the same resume identity.
    assert sample_fits(bundle, [job], run, batch_size=1, segment_draws=bundle.segment_length,
                       lanes=12, resume=True) == sampled
    ledger = finalize_fit_diagnostics(run)
    attempt = ledger["attempts"][job.fit_id]
    assert attempt["status"] == "complete", attempt
    fit = json.loads((run / attempt["group"] / "manifest.json").read_text())["fits"][job.fit_id]
    draws = admitted_draws(run, job.fit_id)["draws"]
    assert len(draws) == bundle.draws * 3
    resumed = run_fits(bundle, [job], run, batch_size=1, segment_draws=bundle.segment_length,
                       lanes=12, resume=True)
    assert resumed["attempts"] == ledger["attempts"]
    changed = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .2, .65, 1],
        chains=3, min_completed=2, init="start", steps=5, draws=1200)
    with np.testing.assert_raises_regex(ValueError, "identity mismatch"):
        run_fits(changed, [job], run, batch_size=1, segment_draws=bundle.segment_length,
                 lanes=12, resume=True)
    assert draws.dtype == dtype
    # p(q1) = (N(-3,1) + N(3,1))/2; the remaining coordinates are iid N(0,1).
    assert abs((draws[:,0] > 0).mean() - .5) < .10
    assert abs(np.mean(draws[:,0]**2) - 10.) < 1.0
    np.testing.assert_allclose(draws[:,1:].var(axis=0), 1, atol=.17)
    for chain in fit["outcomes"]:
        summary = chain["replica_exchange"]
        assert summary["pair_attempts"] == [600,600,600]
        assert min(summary["pair_accepts"]) > 0 and sum(summary["round_trips"]) > 0
        assert summary["gradient_evaluations_per_temperature"] == bundle.draws * 6
    print("Mixture cold draws", draws.shape, "positive fraction", (draws[:,0] > 0).mean(),
          "second moment", np.mean(draws[:,0]**2), "R-hat", attempt["diagnostics"]["max_rhat"])


def check_failure(gaussian, methods, output):
    # A constant prior has no step-size crossing at beta zero. Force the search
    # limit low so the test reaches the ladder failure through a genuine warm-up.
    fixture = output / "flat-prior"
    fixture.mkdir(parents=True)
    shutil.copyfile(gaussian / "method.py", fixture / "method.py")
    metadata = json.loads((gaussian / "export.json").read_text())
    for field in metadata["state_spec"]:
        if field["name"] == "max_search_iterations":
            field["value"] = 6
    (fixture / "export.json").write_text(json.dumps(metadata))
    model = MODEL.replace("return -jnp.vdot(q, q) / 2",
                          'return jnp.where(data["separation"] == 0, 0., -jnp.vdot(q, q) / 2)')
    (fixture / "model.py").write_text(model.replace("return jnp.logaddexp(v, -v) - jnp.log(2.)",
                                                   "return -jnp.vdot(q, q) / 2"))
    bundle = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .5, 1], chains=2,
        min_completed=1, init="start", draws=16)
    jobs = [FitJob("flat", {"separation": 0.}, seed=123), FitJob("normal", {"separation": 1.}, seed=124)]
    ledger = run_fits(bundle, jobs, output / "failed-fit",
                      batch_size=2, segment_draws=bundle.segment_length, lanes=9)
    assert ledger["attempts"]["flat"]["status"] == "quorum_failed"
    assert ledger["attempts"]["flat"]["quorum"] == {"admitted": 0, "required": 1}
    assert ledger["attempts"]["normal"]["status"] == "complete"
    group = ledger["attempts"]["flat"]["group"]
    fits = json.loads((output / "failed-fit" / group / "manifest.json").read_text())["fits"]
    fit = fits["flat"]
    assert fit["traces"] == []
    assert all(c["status"] == "unconverged" and c["retained_draws"] == 0 for c in fit["outcomes"])
    assert all(c["warmup"]["phase"][0] == bundle.module.PHASES[4] for c in fit["outcomes"])
    assert fits["normal"]["traces"] and any(c["status"] == "admitted" for c in fits["normal"]["outcomes"])
    admitted = sum(c["status"] == "admitted" for c in fits["normal"]["outcomes"])
    assert ledger["attempts"]["normal"]["quorum"] == {"admitted": admitted, "required": 1}
    assert len(admitted_draws(output / "failed-fit", "normal")["chains"]) == admitted
    with np.testing.assert_raises_regex(ValueError, "admitted 0 of 1 required"):
        admitted_draws(output / "failed-fit", "flat")
    assert run_fits(bundle, jobs, output / "failed-fit", batch_size=2,
                    segment_draws=bundle.segment_length, lanes=9, resume=True) == ledger


def check_centering(export, methods, output):
    bundle = ReplicaExchangeBundle(export, methods=methods, temperatures=[0, .2, 1], chains=3,
        min_completed=3, init="start", steps=6, draws=512)
    job = FitJob("funnel", dict(y=1.5, sigma=.05), seed=203)
    ledger = run_fits(bundle, [job], output, batch_size=1, segment_draws=bundle.segment_length, lanes=9)
    group = ledger["attempts"][job.fit_id]["group"]
    fit = json.loads((output / group / "manifest.json").read_text())["fits"][job.fit_id]
    from rkm_storage import Store
    store = Store(output / group)
    different = False
    for chain in fit["outcomes"]:
        controls = np.asarray(chain["warmup"]["control"])
        different |= np.any(controls != controls[0])
    assert different
    for ref in fit["traces"]:
        block = store.read_arrays(ref)
        for c, n in enumerate(block["count"]):
            positions = block["draws"][c,:,:n].T
            expected = jax.vmap(lambda x: bundle.model.log_density(x, **job.inputs))(positions)
            np.testing.assert_allclose(block["log_density"][c,:n], expected, atol=1e-6, rtol=1e-6)
    assert fit["traces"]
    print("Centring controls differ within ladders; every stored density matches its model-frame draw.")


if __name__ == "__main__":
    if sys.argv[1] == "--centering":
        check_centering(*map(Path, sys.argv[2:]))
    else:
        check_refill_schedule()
        paths = tuple(map(Path, sys.argv[1:]))
        check(*paths)
        check_failure(*paths)
