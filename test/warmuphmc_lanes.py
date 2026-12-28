"""run_fits with a warmuphmc bundle on fewer lanes than chains: refill and quorums.

Usage: python test/warmuphmc_lanes.py <bundle from test/warmuphmc_bundle.jl> <new output>
       python test/warmuphmc_lanes.py <bundles from test/warmuphmc_bundle.jl DIR precision>

Eight Gaussian fits with different scales, four chains each, run on 12 lanes:
every fit must settle its quorum, chains must be refilled onto released lanes,
and each fit's admitted draws must have the fit's scales. Each batch is then run
again into `<output>-resumed`, with a checkpoint after every round, stopped
after a third of its rounds and resumed: it must reproduce the uninterrupted
batch exactly.

The starts from Pathfinder are checked on the first of these fits
(`check_starts`), in `Float32` with the precision bundles, and with a centring
map on the one-cell bundle. How they are distributed is for
test/pathfinder_start.jl and test/warmuphmc_pathfinder.jl.

A fit of one chain on one lane is checked beside them (`check_one_lane`): the
rows its round is compiled at where command buffers apply, without a card,
and the run with the idle row that such a round has. That run is stopped and
resumed too, and once more into `<output>-idle-row-resumed-from-the-start`
with no checkpoint but the one before its first round. On a card it also runs
that fit with the same round compiled without command buffers; equal bits are
not required of the two.

A batch whose fits share a prepared input is checked too (`check_shared_inputs`):
the round is given that input once, a later batch in which it differs does not
take the kept round, and the batch's results are those of the same batch with
every input stacked over the fits.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from functools import partial
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_bundle import FitJob, WarmupHMCBundle
from rkm_fits import admitted_draws, fit_ledger, run_fits
import rkm_lanes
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
    # The starts from Pathfinder of a float32 bundle, whose module draws under a typed key, with x64 on too.
    bundle = WarmupHMCBundle(Path(directory) / "Float32-ring", chains=4)
    scales = np.array([1.0, 1.5])
    initial = bundle.initial_values(FitJob("gaussian", dict(scales=scales), seed=13), bundle.prepare(dict(scales=scales)))
    assert initial["position"].dtype == initial["inverse_mass"].dtype == np.float32
    in_the_bulk(initial, scales)
    print("Float32-ring starts", initial["position"].tolist(), "metric", initial["inverse_mass"].tolist())


def in_the_bulk(initial, scales):
    """Each chain has its own start in the bulk of a Gaussian of these scales, with a metric of their size."""
    position, metric = initial["position"], initial["inverse_mass"]
    assert np.all(np.abs(position / scales) < 7), position / scales
    assert len(np.unique(position[:, 0])) == len(position), position
    assert np.median(np.abs(np.log(metric / scales ** 2))) < 1, metric / scales ** 2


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


class Stop(Exception):
    """Stands in for a stop (`kill`, a compute-token deadline) between two commits."""


def check_resume(bundle, jobs, output, reference, *, checkpoints=True, **options):
    """Stop the batch of `reference` after a third of its rounds, then resume it.

    The stop comes after a round's traces are written and before the round
    commits. Which rounds it loses is set here: a run spaces its checkpoints
    by the clock (`rkm_lanes.COMMIT_SPACING`), and a check that left them to
    it would hold what the clock gave. While the stopped batch runs, either a
    checkpoint follows every round (`checkpoints=True`), and the stop loses
    the round it comes in, or none follows the one before the first round
    (`checkpoints=False`), and the stop loses every round. The saved state
    must then name the trace files of the rounds it kept and no other, and
    the folder must hold beside them the trace files of the lost rounds and no
    other. The resume spaces its checkpoints as every run does. It must ignore
    the lost files and run their rounds again: the resumed batch must
    reproduce every trace block (content-addressed, so a reference names its
    bytes), every chain outcome and diagnostic, and the round count, and must
    leave no lane checkpoint behind.
    """
    resumed = Path(f"{output}-resumed" if checkpoints else f"{output}-resumed-from-the-start")
    group = next(iter(fit_ledger(output)["attempts"].values()))["group"]
    store = Store(resumed / group)
    stop_at = max(1, reference["rounds"] // 3)
    # The trace files of each round that wrote any, in the order of the rounds.
    written = []
    write_round = Store.write_round

    def stopping(self, blocks):
        references = write_round(self, blocks)
        written.append({ref["file"] for ref in references.values()})
        if len(written) == stop_at:
            raise Stop(f"stopped after {len(written)} rounds with traces")
        return references

    # At 0 a checkpoint is due after every round. At infinity none is due: the
    # one before the first round is made whatever the spacing.
    spacing = 0 if checkpoints else math.inf
    with patch.object(rkm_lanes, "COMMIT_SPACING", spacing), patch.object(Store, "write_round", stopping):
        with np.testing.assert_raises(Stop):
            run_fits(bundle, jobs, resumed, segment_draws=bundle.segment_length, **options)
    attempts = fit_ledger(resumed)["attempts"]
    assert all(a["status"] == "interrupted" for a in attempts.values()), attempts
    saved = store.manifest()
    state = saved["lane_state"]
    if checkpoints:
        kept, lost = written[:-1], written[-1:]
        assert 0 < state["rounds"] < reference["rounds"], (state["rounds"], reference["rounds"])
    else:
        kept, lost = [], written
        assert state["rounds"] == 0, state["rounds"]
    # Superseded checkpoints are removed after each commit.
    assert {p.name for p in store.directory.glob("*.npz")} == {state["checkpoint"]["block"]["file"]}
    committed = {ref["file"] for refs in state["traces"].values() for ref in refs}
    packs = {p.name for p in store.directory.glob("*.npzpack")}
    assert committed <= packs, sorted(committed - packs)
    uncommitted = packs - committed
    assert committed == set().union(*kept), (sorted(committed), kept)
    # Each lost round wrote one file, and they are the files that no state names.
    assert all(len(files) == 1 for files in lost), lost
    assert uncommitted == set().union(*lost), (sorted(uncommitted), lost)

    with np.testing.assert_raises(FileExistsError):
        run_fits(bundle, jobs, resumed, segment_draws=bundle.segment_length, **options)
    store.commit({k: v for k, v in saved.items() if k not in ("lane_state", "format")})
    with np.testing.assert_raises_regex(NotImplementedError, "no lane checkpoint"):
        run_fits(bundle, jobs, resumed, segment_draws=bundle.segment_length, resume=True, **options)
    store.commit({k: v for k, v in saved.items() if k != "format"})

    ledger = run_fits(bundle, jobs, resumed, segment_draws=bundle.segment_length, resume=True, **options)
    final = store.manifest()
    assert final["resumed_at_rounds"] == [state["rounds"]]
    assert final["rounds"] == reference["rounds"], (final["rounds"], reference["rounds"])
    assert "lane_state" not in final and not list(store.directory.glob("*.npz"))
    for fit_id, fit in reference["fits"].items():
        assert final["fits"][fit_id] == fit, fit_id
        assert ledger["attempts"][fit_id] == fit_ledger(output)["attempts"][fit_id], fit_id
    print(f"stopped after {len(written)} rounds with traces, with "
          + ("a checkpoint after every round" if checkpoints else "no checkpoint after the one before the first round")
          + f", and resumed from the checkpoint after {state['rounds']} of {reference['rounds']} rounds, which had "
          f"not kept {len(lost)} of the rounds with traces: the resumed batch reproduced every trace block and outcome")


def check_starts(bundle_dir, job):
    # Compare the bundle's shared start to the same points supplied per chain,
    # and check that callers choosing direct positions keep those values. The
    # exported start of this bundle is the target's maximum.
    scales = np.asarray(job.inputs["scales"])
    shared = WarmupHMCBundle(bundle_dir, chains=4, init="pathfinder_from_start")
    prepared = shared.prepare(job.inputs)
    points = np.tile(np.asarray(shared.metadata["start"], dtype=shared.dtype), (shared.chains, 1))
    def initial(bundle, **values):
        return bundle.initial_values(FitJob(job.fit_id, job.inputs, job.seed, values), prepared)

    exported = initial(shared)
    same_points = initial(shared, position=points)
    np.testing.assert_allclose(same_points["position"], exported["position"], atol=1e-8)
    np.testing.assert_allclose(same_points["inverse_mass"], exported["inverse_mass"], atol=1e-8)
    in_the_bulk(exported, scales)
    # Beside the maximum, where an optimizer ends, one step of a path measures the target's scales too.
    in_the_bulk(initial(shared, position=points + 1e-3 * scales), scales)

    points = points + np.arange(shared.chains)[:, None] + 1
    default = WarmupHMCBundle(bundle_dir, chains=4)
    from_points = initial(default, position=points)
    overridden = initial(shared, position=points)
    np.testing.assert_array_equal(from_points["position"], overridden["position"])
    np.testing.assert_array_equal(from_points["inverse_mass"], overridden["inverse_mass"])
    assert not np.allclose(from_points["position"], exported["position"])
    # From points that the paths draw.
    in_the_bulk(initial(default), scales)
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


class Compiled(Exception):
    """Carries what a round was given out of the place where `run_lanes` would compile it.

    Its arguments: the rows of the lanes, the rows of the states, how many rows
    were given a chain at the start, each row's phase, the prepared inputs, and
    the options the runner built its lane operations with.
    """


class _StopsAtTheRound:
    """Stands where `LaneExecutables` stands, and compiles nothing.

    Its `start` counts the rows that are given a chain and writes the phase
    `STARTED` into them, a code that is neither a fresh template's nor an ended
    chain's; every other row keeps the state it had.
    """
    sync_flag = between_flag = None
    STARTED = 1

    def __init__(self, bundle, segment_draws, **options):
        self.options = options
        at = bundle.module.QUANTITIES.index("phase")
        self.read, self.write = bundle.module.READERS[at], bundle.module.WRITERS[at]
        self.assigned = 0
        # `run.lower` is where `run_lanes` compiles its round.
        self.run = self

    def start(self, stacked, states, mask, fit, initial, key):
        self.assigned += int(np.asarray(mask).sum())

        def given_a_chain(state, taken):
            phase = self.read(state)[1]
            return self.write(state, jnp.where(taken, jnp.asarray(self.STARTED, phase.dtype), phase))

        return jax.vmap(given_a_chain)(states, mask)

    def lower(self, stacked, fit, states, evaluations):
        phases = [int(phase) for phase in np.asarray(jax.vmap(lambda state: self.read(state)[1])(states))]
        raise Compiled(len(fit), jax.tree.leaves(states)[0].shape[0], self.assigned, phases, stacked, self.options)


def compared(first, first_draws, second, second_draws):
    """In words, whether two runs wrote the same bits. Printed, never held.

    Two compilations of a round are two programs, and no test here asks them
    for equal bits: each is held by what its own fits must show.
    """
    if first["fits"] == second["fits"] and first["rounds"] == second["rounds"]:
        return "the same trace blocks and outcomes"
    rounds = f"{first['rounds']} and {second['rounds']} rounds"
    if first_draws.shape != second_draws.shape:
        return f"other bits ({rounds}): {len(first_draws)} and {len(second_draws)} draws were kept"
    differing = np.flatnonzero(np.any(first_draws != second_draws, axis=1))
    if not len(differing):
        return f"the same draws, in other trace blocks or with other outcomes ({rounds})"
    return (f"other bits ({rounds}): the draws differ from draw {differing[0] + 1} of {len(first_draws)} on, "
            f"by at most {np.abs(first_draws - second_draws).max():.3g}")


def check_one_lane(bundle_dir, job, output):
    """A fit on one lane: the rows of its round, and the run with an idle row.

    A round that is compiled with command buffers has at least
    `rkm_lanes.COMMAND_BUFFER_ROWS` rows, and they apply on a card. The plan
    needs no card: the process is told that its backend is a GPU, and the
    place where `run_lanes` compiles its round reports what it was given and
    stops the run there: the rows, how many of them were given a chain at the
    start, and each row's phase. No chain goes to a row beyond the lanes,
    however many chains wait, and such a row is in the phase of a chain that
    has ended, which a round leaves as it is. On a CPU a round keeps the rows
    of its lanes.

    The fit of one chain on one lane then runs on this process's backend twice:
    with the rows this backend gives one lane, and with the rows of a card.
    Each must admit the chain with all its draws, every draw finite and of the
    fit's scales, and the runner's result must count one lane both times. On a
    CPU the first fit has one row and the second an idle row beside it.
    Whether the two wrote the same trace blocks is printed and not held: two
    compiled shapes are not promised the same rounding. On a card both fits
    have the idle row, so they are one program run twice, and the printed line
    says that. The run with the idle row is then stopped and resumed twice
    (`check_resume`): from the checkpoint after the round before the stop, and
    from the one before the first round, so that the resume runs every round
    again. Each resume must reproduce the run exactly, so a checkpoint carries
    the idle row.

    On a card the fit is also run with its round compiled without command
    buffers, at the same rows. That fit is held to what every fit here is held
    to, and to the phase in which the fit with command buffers ended. Equal
    bits are not required of the two: they are two compilations with different
    options, of a method that is compiled without the determinism options. A
    bound on the difference of their draws would hold nothing either, because
    one rounding difference in the warm-up changes a tree or an acceptance,
    and from there the two are different chains. Whether the bits are equal is
    printed, and where they are not, the rounds of each fit, the first draw
    that differs and the largest difference.
    """
    def one(chains=1):
        return WarmupHMCBundle(bundle_dir, chains=chains, min_completed=1, init="start")

    def rows(backend, lanes, chains):
        bundle = one(chains)
        prepared = bundle.prepare(job.inputs)
        keys = jax.random.split(jax.random.key(job.seed), chains)
        with patch("rkm_lanes.LaneExecutables", _StopsAtTheRound), \
                patch("jax.default_backend", return_value=backend):
            try:
                rkm_lanes.run_lanes(bundle, [job], {job.fit_id: prepared},
                    {job.fit_id: bundle.initial_values(job, prepared)}, {job.fit_id: keys},
                    lanes=lanes, segment_draws=bundle.segment_length, store=None)
            except Compiled as compiled:
                lanes_given, states_given, assigned, phases = compiled.args[:4]
                assert lanes_given == states_given == len(phases), compiled.args[:4]
                # No chain is given a row beyond the lanes, however many chains wait.
                assert assigned == min(lanes, chains), compiled.args[:4]
                # The rows of the lanes took their chains; a row beyond them is in the phase of an ended chain.
                idle = [rkm_lanes._ENDED] * (states_given - assigned)
                assert phases == [_StopsAtTheRound.STARTED] * assigned + idle, compiled.args[:4]
                return lanes_given
        raise AssertionError("run_lanes did not reach the compilation of its round")

    single = rows("gpu", 1, 1)
    assert single > 1, f"with command buffers a one-lane round is compiled at {single} row"
    assert single == rkm_lanes.COMMAND_BUFFER_ROWS == rows("gpu", 1, 4)
    assert rows("gpu", 3, 4) == 3 and rows("gpu", 12, 4) == 4
    assert rows("cpu", 1, 1) == 1 and rows("cpu", 3, 4) == 3
    print(f"where command buffers apply, a one-lane round has {single} rows; on a CPU it has 1")

    scales = np.asarray(job.inputs["scales"])

    def fit(name, **options):
        bundle = one()
        path = Path(f"{output}-{name}")
        results, run_lanes = [], rkm_lanes.run_lanes

        def counted(*args, **settings):
            results.append(run_lanes(*args, **settings))
            return results[-1]

        with patch("rkm_lanes.run_lanes", counted):
            ledger = run_fits(bundle, [job], path, batch_size=1, segment_draws=bundle.segment_length,
                              lanes=1, **options)
        # The runner counts the lanes that chains ran on, also where its round has an idle row.
        assert [result["lanes"] for result in results] == [1], [result["lanes"] for result in results]
        attempt = ledger["attempts"][job.fit_id]
        assert attempt["status"] == "complete", attempt
        manifest = Store(path / attempt["group"]).manifest()
        outcome, = manifest["fits"][job.fit_id]["outcomes"]
        assert outcome["status"] == "admitted", outcome
        draws = admitted_draws(path, job.fit_id)["draws"]
        assert len(draws) == outcome["retained_draws"] == bundle.metadata["settings"]["n_draws"], outcome
        # One chain: a half of the scale, where the eight fits below hold a quarter for three chains and more.
        ratio = draws.std(axis=0) / scales
        assert np.all(np.isfinite(draws)) and np.all(np.abs(ratio - 1) < 0.5), (name, ratio)
        return bundle, path, manifest, draws

    def phase(manifest):
        return manifest["fits"][job.fit_id]["outcomes"][0]["phase"]

    own = rkm_lanes.round_rows(1)
    _, _, plain, plain_draws = fit("backend-rows")
    planned = []

    def as_on_a_card(lanes):
        planned.append(max(lanes, rkm_lanes.COMMAND_BUFFER_ROWS))
        return planned[-1]

    with patch("rkm_lanes.round_rows", as_on_a_card):
        bundle, path, padded, padded_draws = fit("idle-row")
        assert planned == [rkm_lanes.COMMAND_BUFFER_ROWS], planned
        assert phase(padded) == phase(plain), (phase(padded), phase(plain))
        words = compared(padded, padded_draws, plain, plain_draws)
        if own == 1:
            print("one chain beside an idle row: admitted with all its draws; against the fit on one row,", words)
        else:
            print(f"a round of one lane has {own} rows on this backend, so the fit beside an idle row ran twice, as "
                  "one program: admitted with all its draws both times; the second run against the first,", words)
        check_resume(bundle, [job], path, padded, batch_size=1, lanes=1)
        check_resume(bundle, [job], path, padded, batch_size=1, lanes=1, checkpoints=False)

    if jax.default_backend() != "gpu":
        print("no card in this process: the one-lane fit with command buffers was not run")
        return
    with patch("rkm_lanes.LaneExecutables", partial(LaneExecutables, command_buffers=False)):
        _, _, reference, reference_draws = fit("no-command-buffers")
    assert phase(plain) == phase(reference), (phase(plain), phase(reference))
    print("on a card: the one-lane fit with command buffers and the same round compiled without them each admit "
          "the chain with all its draws, finite and of the fit's scales, and end in the same phase; the first "
          "against the second,", compared(plain, plain_draws, reference, reference_draws))


def check_shared_inputs(bundle_dir, output):
    """A prepared input that is equal in every fit of a batch is passed once.

    The plan compiles nothing: the place where `run_lanes` compiles its round
    reports the prepared inputs it was given and what the runner named as
    shared. The scales are this model's one prepared leaf. Three fits with the
    same scales give the round that leaf in its own shape, without a row for
    each fit. Three fits with their own scales give it a row for each.

    The compiled round is kept across batches under a signature, and a round
    compiled for a shared leaf takes that leaf whole. So the signature names
    the shared leaves; the shapes need not tell. Here a batch of as many fits
    as the model has coordinates shares a leaf of that many rows, and a second
    batch on the same bundle has a leaf of one row that differs in every fit.
    Both give the round a leaf of the same shape, and the second must not take
    the round that is kept for the first.

    Then a batch that shares its leaf runs twice on this process's backend: as
    it is, and with every leaf stacked over the fits, which is the layout from
    before leaves were shared. Each run must complete every fit with finite
    draws of the scales that the fits share: a standard deviation within a
    half of the scale, for one chain, as for the one-lane fit. That holds the
    shared leaf in what a fit computes with it. The two runs are two
    compilations, so equal bits are not asked of them; whether they wrote the
    same trace blocks is printed.

    A batch with a shared leaf beside one that differs is the centring
    bundle's (`centring`: every fit has the same `y` and its own `sigma`), with
    its transport between rounds and its resume.
    """
    def one():
        return WarmupHMCBundle(bundle_dir, chains=1, min_completed=1, init="start")

    def handed(bundle, jobs):
        prepared = {j.fit_id: bundle.prepare(j.inputs) for j in jobs}
        initials = {j.fit_id: bundle.initial_values(j, prepared[j.fit_id]) for j in jobs}
        keys = {j.fit_id: jax.random.split(jax.random.key(j.seed), bundle.chains) for j in jobs}
        with patch("rkm_lanes.LaneExecutables", _StopsAtTheRound):
            try:
                rkm_lanes.run_lanes(bundle, jobs, prepared, initials, keys, lanes=len(jobs),
                    segment_draws=bundle.segment_length, store=None)
            except Compiled as compiled:
                stacked, options = compiled.args[4:]
                return [tuple(np.shape(x)) for x in jax.tree.leaves(stacked)], options.get("shared")
        raise AssertionError("run_lanes did not reach the compilation of its round")

    d = len(one().coordinates)
    rng = np.random.default_rng(11)
    scales = np.exp(rng.uniform(-1, 1, d))
    same = [FitJob(fit_id=f"same{i}", inputs=dict(scales=scales), seed=300 + i) for i in range(3)]
    own = [FitJob(fit_id=f"own{i}", inputs=dict(scales=scales * (1 + i)), seed=300 + i) for i in range(3)]
    shapes, shared = handed(one(), same)
    assert shapes == [(d,)], f"the round is given the scales that every fit shares in the shape {shapes[0]}"
    assert shared == (True,), shared
    assert handed(one(), own) == ([(3, d)], (False,))

    kept = one()
    square = np.exp(rng.uniform(-1, 1, (d, d)))
    whole = [FitJob(fit_id=f"whole{i}", inputs=dict(scales=square), seed=320 + i) for i in range(d)]
    rows = [FitJob(fit_id=f"row{i}", inputs=dict(scales=square[i]), seed=320 + i) for i in range(d)]
    first, second = handed(kept, whole), handed(kept, rows)
    assert first == ([(d, d)], (True,)), first
    assert second == ([(d, d)], (False,)) and len(kept.executables) == 2, \
        f"a batch whose leaf differs between its fits took the round kept for a shared leaf: {second}"
    print(f"a leaf that every fit shares reaches the round once, in the shape {(d,)}; a later batch in "
          "which it differs gets a round of its own")

    def committed(path, ledger):
        attempts = ledger["attempts"]
        assert all(a["status"] == "complete" for a in attempts.values()), attempts
        manifest = Store(Path(path) / next(iter(attempts.values()))["group"]).manifest()
        assert all(fit["traces"] for fit in manifest["fits"].values())
        kept = []
        for job in same:
            draws = admitted_draws(path, job.fit_id)["draws"]
            ratio = draws.std(axis=0) / scales
            assert np.all(np.isfinite(draws)) and np.all(np.abs(ratio - 1) < 0.5), (str(path), job.fit_id, ratio)
            kept.append(draws)
        return manifest, np.concatenate(kept)

    options = dict(batch_size=3, segment_draws=one().segment_length, lanes=3)
    once = Path(f"{output}-shared-leaf")
    ledger = run_fits(one(), same, once, **options)
    with patch("rkm_lanes.shared_leaves", lambda trees: (False,) * len(jax.tree.leaves(trees[0]))):
        stacked = Path(f"{output}-shared-leaf-stacked")
        reference = run_fits(one(), same, stacked, **options)
    (shared_run, shared_draws), (stacked_run, stacked_draws) = committed(once, ledger), committed(stacked, reference)
    # The manifest says which layout ran.
    named = shared_run["shared_inputs"], stacked_run["shared_inputs"]
    assert named == (["scales"], []), named
    print(f"three fits with one shared leaf, {shared_run['rounds']} rounds: each fit complete with finite draws of "
          "the shared scales, with the leaf passed once and with it stacked over the fits; the first run against "
          "the second,", compared(shared_run, shared_draws, stacked_run, stacked_draws))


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
    check_one_lane(bundle_dir, jobs[0], output)
    check_shared_inputs(bundle_dir, output)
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
        # Every chain that was not kept is listed. An unfinished one is compared.
        left_out = {left["chain"]: left["result"] for left in diagnostics["left_out"]}
        assert sorted(admitted + list(left_out)) == list(range(len(outcomes)))
        assert all((left_out[c] is not None) == (statuses[c] == "unfinished") for c in left_out)
        assert diagnostics["status"] == (
            "disagree" if diagnostics["max_rhat"] > 1.02 or "disagrees" in left_out.values() else
            "unchecked" if "unchecked" in left_out.values() else "ok")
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
    check_resume(bundle, jobs, output, manifest, batch_size=8, lanes=12)


def centring(bundle, output):
    """The one-cell funnel bundle with adaptive centring (test/warmuphmc_bundle.jl
    DIR centring): sharp data move chains from the non-centred start, so lanes
    run the between-rounds transport; every fit settles with finite draws.
    A chain whose first window passes WarmupHMC's scale test never restarts and
    keeps its non-centred frame with a small step, which the quorum may flag
    `stuck_stepsize`, as WarmupHMC's own does; so admission is not asserted."""
    jobs = [FitJob(fit_id=f"fit{i}", inputs=dict(y=1.5, sigma=s), seed=200 + i)
            for i, s in enumerate((0.05, 0.05, 0.1, 0.2, 0.5, 1.0))]
    # The start from Pathfinder is a point in the sampler's frame, at the controls that the chains start with.
    default = WarmupHMCBundle(bundle.directory, chains=4)
    prepared = default.prepare(jobs[0].inputs)
    initial = default.initial_values(jobs[0], prepared)
    density = jax.vmap(default.logdensity(prepared))(initial["position"], initial["control"])
    assert np.isfinite(density).all() and (initial["inverse_mass"] > 0).all(), (density, initial)
    ledger = run_fits(bundle, jobs, output, batch_size=6, segment_draws=bundle.segment_length, lanes=10)
    attempts = ledger["attempts"]
    group = next(iter(attempts.values()))["group"]
    store = Store(Path(output) / group)
    manifest = store.manifest()
    print("rounds", manifest["rounds"], "lanes", manifest["lanes"], "timing",
          {k: round(v, 1) for k, v in manifest["timing"].items()})
    # Every fit has the same `y` and its own `sigma`.
    assert manifest["shared_inputs"] == ["y"], manifest["shared_inputs"]
    updates = 0
    for job in jobs:
        outcomes = manifest["fits"][job.fit_id]["outcomes"]
        admitted = sum(chain["status"] == "admitted" for chain in outcomes)
        attempt = attempts[job.fit_id]
        assert attempt["quorum"] == {"admitted": admitted, "required": bundle.min_completed}
        assert attempt["status"] == ("complete" if admitted >= bundle.min_completed else "quorum_failed")
        started = [o for o in outcomes if o.get("started")]
        assert all(o["centering_rejections"] == 0 for o in started)
        # What the warm-up's later rules did is in the report of every chain.
        for o in started:
            assert isinstance(o["still_rising"], bool) and 0 <= o["rising_restarts"] <= 2
            assert 0 <= o["centering_restarts"] <= o["restarts"]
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
    check_resume(bundle, jobs, output, manifest, batch_size=6, lanes=10)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check_lane_precision(sys.argv[1])
    else:
        main(*sys.argv[1:])
