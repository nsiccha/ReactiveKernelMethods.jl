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

from changed_runner import REPLICA_FILES, RUNNER_FILES, check_changed_files
from rkm_bundle import FitJob
from rkm_fits import admitted_draws, finalize_fit_diagnostics, fit_ledger, run_fits, sample_fits
from rkm_lanes import LaneExecutables
import rkm_lanes
import rkm_replica
from rkm_replica import ReplicaExchangeBundle, _batch_operations, _sample_segments, _warm_cohorts
from rkm_replica_memory import replica_lane_plan
from rkm_storage import Store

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
    pair = bundle.checks.compiled(bundle.pair.bind(likelihood=lambda q: -(q[0]**2-4)**2,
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
    # The plan of the operations that the batch below builds: its one fit
    # shares every prepared input with itself, so none has a lane axis.
    shared, warmup, sample = _batch_operations(bundle, [data], bundle.segment_length)
    assert all(shared), shared
    args = (bundle, warmup, sample, data, bundle.initial_values(job, data), jax.random.key(0))
    with patch("rkm_replica_memory.allocator_budget", return_value=1):
        with np.testing.assert_raises_regex(MemoryError, "One replica ladder"):
            replica_lane_plan(*args, 12, 1, bundle.segment_length, shared=shared)
    with patch("rkm_replica_memory.allocator_budget", return_value=2**40):
        one = replica_lane_plan(*args, bundle.levels, 1, bundle.segment_length, shared=shared)
    # The plan counts a shared input once, and nothing of it for each lane.
    assert one["shared_prepared_bytes"] == sum(leaf.nbytes for leaf in jax.tree.leaves(data)) > 0, one
    assert one["prepared_bytes_per_lane"] == 0, one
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
    # A resume goes on only with the runner files the run began with: the
    # bundle, made anew as a new process makes it, holds the digests of the
    # scheduler's own files, and the environment holds those of the others.
    assert {n for n in bundle.sources if n.startswith("rkm_")} == set(REPLICA_FILES)
    def resume():
        again = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .25, .65, 1],
            chains=3, min_completed=2, init="start", steps=5, draws=1200)
        return run_fits(again, [job], run, batch_size=1, segment_draws=bundle.segment_length,
                        lanes=12, resume=True)
    assert check_changed_files(resume, sorted({*REPLICA_FILES, *RUNNER_FILES}))["attempts"] == ledger["attempts"]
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


def check_unusable_points(gaussian, methods, output):
    """A chain that an exchange puts where HMC cannot start sits out its steps, and the ladder goes on.

    The log likelihood is 0 beyond q[0] = 1 with a gradient of NaN there, as
    the side of `jnp.where` that is not taken gives it. The prior goes there,
    so the chain at temperature 0 does, and only an exchange brings the others.
    A quarter of the posterior lies there: the cold draws must have it. A step
    that a chain sits out is a divergence, so the default limit of the quorum
    refuses such a cold chain, and a limit of 1 admits it.
    """
    fixture = output / "unusable-points"
    fixture.mkdir(parents=True)
    for name in ("export.json", "method.py"):
        shutil.copyfile(gaussian / name, fixture / name)
    told = """    v = q[0] * separation
    return jnp.logaddexp(v, -v) - jnp.log(2.)
"""
    assert MODEL.count(told) == 1
    (fixture / "model.py").write_text(MODEL.replace(told, """    below = 1 - q[0]
    value = -separation * jnp.where(below > 0, below * jnp.sqrt(below), 0.)
    return jnp.where(q[0] < -50, jnp.nan, value)
"""))
    bundle = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .4, 1],
        chains=3, min_completed=2, init="start", steps=2, draws=1200,
        thresholds=dict(max_admitted_divergent_fraction=1))
    dtype = bundle.dtype
    data = bundle.prepare({"separation": .5})
    value, gradient = jax.value_and_grad(lambda q: bundle.model.log_likelihood(q, **data))(jnp.full(2, 1.5, dtype))
    assert value == 0 and jnp.isnan(gradient[0])

    # One step: a chain beyond the edge moves at temperature 0 alone, and one at NaN stays too.
    metric, control = jnp.ones(2, dtype), jnp.zeros(0, dtype)
    local = bundle.checks.compiled(lambda q, beta, key: rkm_replica._local(
        bundle, data, q, control, metric, dtype.type(.1), beta, key))
    for start, beta, stays in ((1.5, 0, False), (1.5, .4, True), (1.5, 1, True), (-60., .4, True), (-1., 1, False)):
        q = jnp.array([start, .25], dtype)
        position, divergent = local(q, dtype.type(beta), jax.random.key(5))
        assert bool(divergent) == stays and np.array_equal(position, q) == stays, (start, beta, position, divergent)

    # One segment, with the middle chain at NaN: an exchange takes it to temperature 0, and no chain is left there.
    width = bundle.segment_length
    size = lambda x: jnp.broadcast_to(x, (1, *x.shape))
    q = jnp.array([[0., 0.], [-60., 0.], [1.5, 0.]], dtype)
    (moved, _, _), events = _sample_segments(bundle)(
        jax.tree.map(size, data), size(q), size(jnp.zeros((3, 0), dtype)), size(jnp.ones((3, 2), dtype)),
        size(jnp.full(3, .4, dtype)), jax.random.split(jax.random.key(6), 1), size(jnp.arange(3)),
        tuple(rkm_replica._empty_blocks(bundle, 1, 2, dtype).values()), 0, width)
    assert np.all(np.abs(moved[0, 1:, 0]) < 10) and np.all(np.isfinite(events[1]))

    jobs = [FitJob("edge", {"separation": .5}, seed=125), FitJob("other", {"separation": .25}, seed=126)]
    ledger = run_fits(bundle, jobs, output / "unusable-points-run", batch_size=2,
                      segment_draws=bundle.segment_length, lanes=9)
    for job in jobs:
        attempt = ledger["attempts"][job.fit_id]
        assert attempt["status"] == "complete", attempt
        fit = json.loads((output / "unusable-points-run" / attempt["group"] / "manifest.json").read_text())
        for chain in fit["fits"][job.fit_id]["outcomes"]:
            prior, *others = chain["replica_exchange"]["sampling_divergences"]
            assert prior == 0 and min(others) > 0, (job.fit_id, prior, others)
        x = np.linspace(-9, 9, 180_001)
        below = np.maximum(1 - x, 0)
        weight = np.exp(-x**2 / 2 - job.inputs["separation"] * below * np.sqrt(below))
        draws = admitted_draws(output / "unusable-points-run", job.fit_id)["draws"]
        found, expected = (draws[:, 0] > 1).mean(), weight[x > 1].sum() / weight.sum()
        assert abs(found - expected) < .1, (job.fit_id, found, expected)
        print(f"{job.fit_id}: {found:.3f} of the cold draws lie where the gradient is NaN, {expected:.3f} expected")

    # With the default limit the cold chains of "edge" are not admitted, and the other fit of the batch goes on: at
    # -1 the likelihood pushes away from the edge, and 0.4 % of that posterior lies beyond it.
    usual = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .4, 1],
        chains=3, min_completed=2, init="start", steps=2, draws=600)
    jobs = [FitJob("edge", {"separation": .5}, seed=125), FitJob("inside", {"separation": -1.}, seed=127)]
    ledger = run_fits(usual, jobs, output / "unusable-points-usual", batch_size=2,
                      segment_draws=usual.segment_length, lanes=9)
    assert ledger["attempts"]["edge"]["status"] == "quorum_failed", ledger["attempts"]["edge"]
    assert ledger["attempts"]["inside"]["status"] == "complete", ledger["attempts"]["inside"]
    group = ledger["attempts"]["edge"]["group"]
    fits = json.loads((output / "unusable-points-usual" / group / "manifest.json").read_text())["fits"]
    left_out = [c for c in fits["edge"]["outcomes"] if c["status"] == "stuck_divergence"]
    assert len(left_out) >= 2, fits["edge"]["outcomes"]
    assert all(c["sampling_divergences"] > .1 * usual.draws for c in left_out), left_out


class Stop(Exception):
    """Stands in for a stop (`kill`, a compute-token deadline) between two commits."""


def _stop_after(owner, name, at):
    """Patch `owner.name` to raise Stop after its `at`-th call has run."""
    original, calls = getattr(owner, name), 0

    def stopping(self, *args):
        nonlocal calls
        result = original(self, *args)
        calls += 1
        if calls == at:
            raise Stop(f"stopped after {calls} calls of {name}")
        return result
    return patch.object(owner, name, stopping)


def check_resume(gaussian, methods, output):
    """Stop a replica batch once in calibration and once in sampling, then resume each.

    Each stop comes after a round's work and before its commit, so the resume
    repeats that round. Commits follow every round here (no spacing), which puts
    the sampling resume between two segments of one chunk. Each resumed batch
    must reproduce the uninterrupted one in every trace block (content-addressed,
    so a reference names its bytes), chain outcome, diagnostic and round count,
    and leave no checkpoint behind.
    """
    fixture = output / "resume"
    fixture.mkdir(parents=True)
    for name in ("export.json", "method.py"):
        shutil.copyfile(gaussian / name, fixture / name)
    (fixture / "model.py").write_text(MODEL)
    bundle = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .5, 1], chains=3,
        min_completed=2, init="start", steps=4, draws=150)
    assert bundle.draws > 2 * bundle.segment_length
    jobs = [FitJob(f"fit{i}", {"separation": s}, seed=4100 + i) for i, s in enumerate((1., 2.))]
    # Three ladders per admission group and per physical chunk: two groups, with
    # the second fit's temperatures calibrated ahead while the first group runs.
    options = dict(batch_size=2, segment_draws=bundle.segment_length, lanes=9)
    rounds, transport = 0, LaneExecutables.transport_pending

    def counting(self, *args):
        nonlocal rounds
        rounds += 1
        return transport(self, *args)
    with patch.object(LaneExecutables, "transport_pending", counting):
        ledger = run_fits(bundle, jobs, output / "uninterrupted", **options)
    group = ledger["attempts"]["fit0"]["group"]
    reference = Store(output / "uninterrupted" / group).manifest()
    assert reference["rounds"] > rounds > 2, (reference["rounds"], rounds)
    stops = dict(calibration=_stop_after(LaneExecutables, "transport_pending", rounds // 2),
                 sampling=_stop_after(Store, "write_round", 2))
    for phase, stop in stops.items():
        resumed = output / f"resumed-{phase}"
        with patch.object(rkm_lanes, "COMMIT_SPACING", 0), stop:
            with np.testing.assert_raises(Stop):
                run_fits(bundle, jobs, resumed, **options)
        assert all(a["status"] == "interrupted" for a in fit_ledger(resumed)["attempts"].values())
        store = Store(resumed / group)
        state = store.manifest()["lane_state"]
        assert 0 < state["rounds"] < reference["rounds"]
        if phase == "calibration":
            assert state["sampling"] is None and state["cohort"], state["sampling"]
        else:
            assert 0 < state["sampling"]["start"] < bundle.draws, state["sampling"]
        assert {p.name for p in store.directory.glob("*.npz")} == {state["checkpoint"]["block"]["file"]}
        final_ledger = run_fits(bundle, jobs, resumed, resume=True, **options)
        final = store.manifest()
        assert final["resumed_at_rounds"] == [state["rounds"]]
        assert final["rounds"] == reference["rounds"], (final["rounds"], reference["rounds"])
        assert "lane_state" not in final and not list(store.directory.glob("*.npz"))
        for job in jobs:
            assert final["fits"][job.fit_id] == reference["fits"][job.fit_id], job.fit_id
            assert final_ledger["attempts"][job.fit_id] == ledger["attempts"][job.fit_id], job.fit_id
        print(f"stopped in {phase} after round {state['rounds']} of {reference['rounds']}: "
              "the resumed batch reproduced every trace block and outcome")


def check_stop_before_checkpoint(gaussian, methods, output):
    """Stop a replica batch before its first lane checkpoint is committed, then resume the run.

    In two runs, at two places. The first is while the lanes are sized: that
    comes before the batch's first lane checkpoint, and on a card it compiles
    the stages and can raise `MemoryError`. The second is the first write of
    arrays to the batch's folder, which is the lane checkpoint's own: the plan
    of the lanes is known by then and nothing is committed yet. Either stop
    must leave no manifest in the batch's folder. The resume must start that
    batch again in its own folder and run the batch after it, and both must
    give what a run that never stopped gives.
    """
    fixture = output / "early-stop"
    fixture.mkdir(parents=True)
    for name in ("export.json", "method.py"):
        shutil.copyfile(gaussian / name, fixture / name)
    (fixture / "model.py").write_text(MODEL)
    bundle = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .5, 1], chains=2,
        min_completed=1, init="start", steps=4, draws=16)
    # Two fits with batch_size 1 are two batches: the stop is in the first.
    jobs = [FitJob(f"fit{i}", {"separation": 1.}, seed=4200 + i) for i in range(2)]
    options = dict(batch_size=1, segment_draws=bundle.segment_length)
    reference = run_fits(bundle, jobs, output / "never-stopped", **options)
    assert all(a["status"] == "complete" for a in reference["attempts"].values()), reference["attempts"]
    stops = (
        ("while the first batch's lanes were sized", "stopped-early", MemoryError("no room for one ladder"),
         lambda error: patch("rkm_replica.replica_lane_plan", side_effect=error)),
        ("at the first write of the first batch's lane checkpoint", "stopped-at-the-checkpoint",
         OSError("no room for the checkpoint"), lambda error: patch.object(Store, "write_arrays", side_effect=error)))
    for where, name, error, stop in stops:
        run = output / name
        with stop(error) as stopped_at:
            with np.testing.assert_raises_regex(type(error), str(error)):
                run_fits(bundle, jobs, run, **options)
            assert stopped_at.call_count == 1, (where, stopped_at.call_count)
        stopped = fit_ledger(run)["attempts"]
        assert stopped["fit0"]["status"] == "interrupted", stopped
        assert stopped["fit0"]["error_type"] == type(error).__name__, stopped
        assert stopped["fit1"]["status"] == "pending", stopped
        # The stop left no manifest: nothing says that this batch can be continued.
        assert not (run / stopped["fit0"]["group"] / "manifest.json").exists(), where
        ledger = run_fits(bundle, jobs, run, resume=True, **options)
        assert ledger["attempts"] == reference["attempts"], ledger["attempts"]
        for job in jobs:
            group = ledger["attempts"][job.fit_id]["group"]
            store = Store(run / group)
            final = store.manifest()
            # Nothing was committed to continue from: the batch ran from its start.
            assert "resumed_at_rounds" not in final and "lane_state" not in final
            assert not list(store.directory.glob("*.npz"))
            expected = Store(output / "never-stopped" / group).manifest()
            assert final["fits"] == expected["fits"] and final["rounds"] == expected["rounds"], job.fit_id
        print(f"stopped {where}: no manifest was left, the resume ran that batch from its start and "
              "the batch after it, each with the trace blocks and outcomes of a run that never stopped")


def check_shared_inputs(gaussian, methods, output):
    """A batch whose fits share their prepared input is given it once, and a batch whose fits differ is not.

    Two fits with the same data in one batch: the warm-up's lanes and the
    ladders of a segment are given that input once, and both fits must
    complete. The same batch runs again with the input stacked over the
    lanes, and a batch of two fits with different data has a row for each
    lane by itself. The two layouts are two compilations, so equal bits are
    not asked of them; whether they wrote the same trace blocks is printed.
    What a fit computes with an input it is given once is held in
    distribution by `check`: its batch of one fit shares every input.
    """
    fixture = output / "shared-inputs"
    fixture.mkdir(parents=True)
    for name in ("export.json", "method.py"):
        shutil.copyfile(gaussian / name, fixture / name)
    (fixture / "model.py").write_text(MODEL)

    def bundle():
        return ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .5, 1], chains=2,
            min_completed=1, init="start", steps=4, draws=16)

    def run(name, jobs):
        fresh = bundle()
        return run_fits(fresh, jobs, output / name, batch_size=2, segment_draws=fresh.segment_length)

    built, operations = [], rkm_replica._batch_operations

    def recorded(*args):
        result = operations(*args)
        built.append(result[0])
        return result

    # The fits and seeds of `check_stop_before_checkpoint`, which holds that they complete.
    same = [FitJob(f"fit{i}", {"separation": 1.}, seed=4200 + i) for i in range(2)]
    other = [FitJob(f"fit{i}", {"separation": 1. + i / 1000}, seed=4200 + i) for i in range(2)]
    with patch("rkm_replica._batch_operations", recorded):
        ledger = run("shared", same)
        with patch("rkm_replica.shared_leaves", lambda trees: (False,) * len(jax.tree.leaves(trees[0]))):
            stacked = run("shared-stacked", same)
        differing = run("not-shared", other)
    assert len(built) == 3 and all(built[0]) and not any(built[1]) and not any(built[2]), built
    for arm in (ledger, stacked, differing):
        assert all(a["status"] == "complete" for a in arm["attempts"].values()), arm["attempts"]

    def manifests(name, arm):
        return [Store(output / name / arm["attempts"][job.fit_id]["group"]).manifest() for job in same]

    # Each manifest says which layout ran.
    for name, arm, names in (("shared", ledger, ["separation"]), ("shared-stacked", stacked, []),
                             ("not-shared", differing, [])):
        named = [manifest["shared_inputs"] for manifest in manifests(name, arm)]
        assert named == [names] * len(same), (name, named)
    equal = all(once["fits"] == each["fits"] and once["rounds"] == each["rounds"]
                for once, each in zip(manifests("shared", ledger), manifests("shared-stacked", stacked)))
    print("two fits with one prepared input: the batch was given it once and both fits completed; against the "
          "same batch with a row for each lane it wrote",
          "the same trace blocks and outcomes" if equal else "other bits")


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
        check_unusable_points(*paths)
        check_resume(*paths)
        check_stop_before_checkpoint(*paths)
        check_shared_inputs(*paths)
