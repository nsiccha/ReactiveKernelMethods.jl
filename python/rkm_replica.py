"""Likelihood replica exchange with independently tuned WarmupHMC replicas."""
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from rkm_bundle import WarmupHMCBundle
from rkm_checks import unchecked
from rkm_jax import load_module
from rkm_lanes import (COMMAND_BUFFER_ROWS, Commits, LaneExecutables, lane_axes, mapped_leaves, settle_quorums,
                       shared_inputs, shared_leaves, stack_prepared, _WAITING, _reference, _round_blocks,
                       _verdict_report)
from rkm_nuts_random import momentum_and_tree
from rkm_replica_memory import TUNING_FIELDS, replica_lane_plan
from rkm_storage import carry_arrays, carry_from_arrays, file_digest
from rkm_trace import TraceIndex


class ReplicaExchangeBundle(WarmupHMCBundle):
    """One independent ladder per cold chain, with a fixed HMC transition per temperature.

    Supply the strictly increasing inverse temperatures, including zero and one.
    'methods' points to the modules emitted by Julia's write_replica_exchange.
    Every temperature runs its own WarmupHMC fit, then freezes its tuning.
    'draws' is the number of *new* cold draws per ladder after tuning.
    """
    def __init__(self, directory, *, temperatures, methods=None, steps=8, draws=None, **kwargs):
        super().__init__(directory, **kwargs)
        self.betas = np.array(temperatures, dtype=self.dtype, copy=True)
        self.betas.setflags(write=False)
        if (self.betas.ndim != 1 or len(self.betas) < 2 or self.betas[0] != 0 or
                self.betas[-1] != 1 or not np.all(np.diff(self.betas) > 0)):
            raise ValueError("temperatures must increase strictly from 0 to 1 in export precision")
        self.levels = len(self.betas)
        draws = self.metadata["settings"]["n_draws"] if draws is None else draws
        for name, n in (("draws", draws), ("steps", steps)):
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.steps, self.draws = int(steps), int(draws)
        for name in ("log_prior", "log_likelihood", "log_jacobian"):
            if not callable(getattr(self.model, name, None)):
                raise ValueError(f"replica exchange requires model.{name}")
        if self.maps is not None and not hasattr(self.maps, "inverse"):
            raise ValueError("replica exchange requires both map and inverse; re-export the centring maps")
        directory = self.directory if methods is None else Path(methods)
        for name in ("hmc", "pair", "kernels"):
            path = directory / f"replica_{name}.py"
            self.sources[path.name] = file_digest(path)
            setattr(self, name, load_module(path))
            self.checks.require(getattr(self, name), path.name)
        if self.kernels.DTYPE != self.dtype.name:
            raise ValueError("exchange modules and model must have the same precision")
        for runtime in ("rkm_replica.py", "rkm_replica_memory.py", "rkm_nuts_random.py"):
            self.sources[runtime] = file_digest(Path(__file__).with_name(runtime))
        self.settings.update(replica_exchange=dict(temperatures=self.betas.tolist(), steps=self.steps,
            draws=self.draws, seed_domains="rkm-replica-v1"))

    def logdensity(self, prepared):
        data, beta = prepared

        def target(q, control):
            position, frame_jacobian = self.to_model(q, control)
            prior = self.model.log_prior(position, **data)
            jacobian = self.model.log_jacobian(position, **data) + frame_jacobian
            # At beta zero the likelihood may be undefined on part of the prior's support.
            return jax.lax.cond(beta == 0, lambda: prior + jacobian,
                lambda: self.kernels.target(prior, self.model.log_likelihood(position, **data), jacobian, beta))
        return target

    def to_model(self, q, control):
        return (q, jnp.zeros((), q.dtype)) if self.maps is None else self.maps.map(q, control)

    def from_model(self, q, control):
        return q if self.maps is None else self.maps.inverse(q, control)

    def initial_values(self, job, prepared):
        values = []
        for t, beta in enumerate(self.betas):
            domain = json.dumps(["rkm-replica-v1", job.fit_id, t], ensure_ascii=False)
            initial = {}
            for name, value in (job.initial or {}).items():
                array = np.asarray(value)
                if array.ndim == 3:
                    if array.shape[:2] != (self.chains, self.levels):
                        raise ValueError(f"initial {name} must have chain and temperature axes")
                    array = array[:, t]
                initial[name] = array
            values.append(super().initial_values(replace(job, fit_id=domain, initial=initial), (prepared, beta)))
        return jax.tree.map(lambda *x: np.stack(x, axis=1), *values)

    def run_lanes(self, *args, **kwargs):
        return run_replica_lanes(self, *args, **kwargs)


def _local(bundle, data, q, control, metric, epsilon, beta, key):
    """One HMC transition at the temperature `beta`: the new position, and whether it diverged.

    HMC refuses a start that no trajectory leaves: a log density of NaN or inf,
    or a gradient that is not finite. An exchange can put a chain at such a
    point. The chain at temperature 0 goes where the prior does, and the
    exchange asks the log likelihood there, not its gradient. The chain then
    stays where it is, counts a divergence, and waits for the next exchange.
    """
    joint = jax.value_and_grad(bundle.logdensity((data, beta)))
    step = bundle.hmc.bind(value_and_gradient=joint).transition
    momentum, accept_key = momentum_and_tree(key, q, metric)
    uniform = jax.random.uniform(accept_key, dtype=q.dtype)
    # This fresh evaluation also rebuilds the destination temperature's cache after a swap.
    density, gradient = joint(q, control)
    usable = (density < jnp.inf) & jnp.all(jnp.isfinite(gradient))
    # Under a map over lanes every lane runs the step, so one that sits it out hands it zeros.
    position, _, _, _, _, error = step(q, momentum, uniform, epsilon, bundle.steps, metric, control,
                                       jnp.where(usable, density, 0), jnp.where(usable, gradient, 0))
    return jnp.where(usable, position, q), ~usable | ~jnp.isfinite(error) | (error > 1000)


def _exchange_likelihood(bundle, data):
    """The log likelihood that an exchange asks, with -inf in place of NaN and inf.

    The exchange refuses to start from a chain above temperature 0 at NaN or
    inf. It gives no chain such a point, but a centring map can round the point
    that it gave across the edge of the likelihood's support. At -inf the chain
    hands the point on towards temperature 0 with the next exchange.
    """
    def likelihood(x):
        value = bundle.model.log_likelihood(x, **data)
        return jnp.where(value < jnp.inf, value, -jnp.inf)
    return likelihood


def _sample_segments(bundle, data_axes=0):
    """Compile one bounded segment, vmapped over independent ladders of compatible fits.

    `data_axes` are the axes of the ladders' prepared inputs under that map:
    `rkm_lanes.lane_axes`, with no axis at an input the fits share.
    """
    levels, betas = bundle.levels, jnp.asarray(bundle.betas)
    lanes, compiled = bundle.checks.lanes, bundle.checks.compiled
    edge_offsets = 2 * jnp.arange(levels // 2)

    def segment(data, q, control, metric, epsilon, key, labels, blocks, start, width):
        pair = bundle.pair.bind(to_model=bundle.to_model, from_model=bundle.from_model,
            likelihood=_exchange_likelihood(bundle, data)).transition
        def step(carry, index):
            q, labels = carry
            local_key, pair_key = jax.random.split(jax.random.fold_in(key, index))
            q, divergent = lanes(lambda x, c, m, e, b, k: _local(bundle, data, x, c, m, e, b, k))(
                q, control, metric, epsilon, betas, jax.random.split(local_key, levels))
            left = edge_offsets + (index % 2 if levels > 2 else 0)
            right = left + 1
            # Invalid tail pairs (even level count, odd phase) read a padded
            # lane and drop both writes. Every real endpoint is written at most once.
            valid = right < levels
            read_right = jnp.minimum(right, levels - 1)
            uniform = jax.random.uniform(pair_key, left.shape, dtype=q.dtype)
            lpos, rpos, accept, _ = lanes(pair)(q[left], q[read_right], control[left],
                control[read_right], betas[left], betas[read_right], uniform)
            write_left = jnp.where(valid, left, levels)
            q = q.at[write_left].set(lpos, mode="drop").at[right].set(rpos, mode="drop")
            accepted = valid & accept
            llabels = jnp.where(accepted, labels[read_right], labels[left])
            rlabels = jnp.where(accepted, labels[left], labels[read_right])
            labels = labels.at[write_left].set(llabels, mode="drop").at[right].set(rlabels, mode="drop")
            attempts = jnp.zeros(levels - 1, dtype=bool).at[left].set(valid, mode="drop")
            accepts = jnp.zeros_like(attempts).at[left].set(accepted, mode="drop")
            cold, _ = bundle.to_model(q[-1], control[-1])
            density = bundle.model.log_density(cold, **data)
            return (q, labels), (cold, density, divergent, attempts, accepts, labels[0], labels[-1])
        (q, labels), events = jax.lax.scan(step, (q, labels), start + jnp.arange(width))
        # The segment's cold draws join the ladder's blocks, as a round's draws
        # join an ordinary chain's: the same emitted kernel sums them up.
        blocks = bundle.kernels.blocks(*blocks, events[0].T, events[1], width, start, bundle.draws, True)
        return (q, labels, blocks), events
    return compiled(lanes(segment, in_axes=(data_axes, 0, 0, 0, 0, 0, 0, 0, None, None)), static_argnums=9)


def _batch_operations(bundle, trees, segment_draws):
    """What a batch's fits share of their prepared inputs `trees`, and the batch's compiled operations.

    Returns `shared` (`rkm_lanes.shared_leaves`), the lane operations of the
    warm-up and the sampling segment. A prepared input that is equal in every
    fit has no lane axis anywhere in the batch: not in the warm-up's lanes, not
    in the ladders of a segment and not in the plan of the lanes' memory. A
    lane's temperature, the last leaf of its inputs, always has one.
    """
    shared = shared_leaves(trees)
    return (shared, LaneExecutables(bundle, segment_draws, shared=(*shared, False)),
            _sample_segments(bundle, lane_axes(trees[0], shared)))


# A cold chain's blocks, in the order of the emitted kernels' arguments
# (`_stream_blocks` and `_stream_mass` in src/streaming.jl).
_BLOCKS = ("block_means", "block_squares", "block_range", "density_means", "density_squares", "density_max")


def _empty_blocks(bundle, size, dimension, dtype):
    count = bundle.kernels.SCORE["blocks"]
    shapes = ((dimension, count), (dimension, count), (dimension, 2), (count,), (count,), ())
    return {name: jnp.zeros((size, *shape), dtype) for name, shape in zip(_BLOCKS, shapes)}


@jax.jit
def _take_lanes(states, take):
    return jax.tree.map(lambda x: x[take], states)


def _finished_tuning(executables, states, done, width):
    fields = executables.read(states, TUNING_FIELDS)
    if len(done) < width:
        # Transfer just the finished rows, padding to reuse small gather kernels.
        padded = min(width, 1 << (len(done) - 1).bit_length())
        fields = _take_lanes(fields, np.pad(done, (0, padded - len(done)), mode="edge"))
    host = jax.device_get(fields)
    return [{name: values[i].copy() for name, values in host.items()} for i in range(len(done))]


class _Calibration:
    """Everything calibration carries from one round to the next.

    `ladder` and `temperature` are positions in the fixed ladder and
    temperature orders; taking from them skips fits settled by then. `cohort`
    is the admission group being calibrated (None between groups), and `need`
    the position of its first temperature not yet known to be tuned.
    """

    def __init__(self, fits, capacity):
        self.slots = np.zeros((capacity, 3), np.int32)
        self.busy = np.zeros(capacity, bool)
        self.states = None
        self.sparse_rounds = self.ladder = self.temperature = self.need = 0
        self.ready = [{} for _ in range(fits)]
        self.cohort = None


def _take(order, position, count, settled):
    """Up to `count` items of `order` from `position`, skipping settled fits."""
    items = []
    while len(items) < count and position < len(order):
        item = order[position]
        position += 1
        if not settled[item[0]]:
            items.append(item)
    return items, position


def _lane_data(prepared, ids, fits, shared=None):
    """The prepared inputs of lanes that run the fits `fits`: a row for each lane, and a shared input once."""
    distinct, per_lane = np.unique(fits, return_inverse=True)
    trees = [prepared[ids[i]] for i in distinct]
    if shared is None:
        shared = (False,) * len(jax.tree.leaves(trees[0]))
    stacked, _ = stack_prepared(trees, shared)
    return mapped_leaves(lambda x: x[per_lane], stacked, shared)


def _warm_cohorts(bundle, executables, ids, prepared, initials, keys, lanes, segment_draws, settled,
                  progress, *, capacity=None, state=None, shared=None):
    """Refill individual temperatures, but yield the original cold-chain admission groups.

    The caller judges each returned group and updates settled before requesting
    the next. Look-ahead work for a subsequently settled fit is discarded.
    `state`, a `_Calibration`, carries the rounds; `progress` runs after each
    round, when it is complete, and the run continues from a restored one.
    `shared` names the prepared inputs that have no lane axis, as `executables`
    were built with them (`_batch_operations`); without it every input has one.
    """
    if not ids:
        return
    chains, levels = bundle.chains, bundle.levels
    fits = range(len(ids))
    ladders = list(product(fits, range(chains)))
    temperatures = list(product(fits, range(chains), range(levels)))
    group_size = min(lanes // levels, len(ids) * chains)
    capacity = min(lanes if capacity is None else capacity, len(ids) * chains * levels)
    s = _Calibration(len(ids), capacity) if state is None else state
    betas = jnp.asarray(bundle.betas)
    starts = [initials[i] for i in ids]
    roots = jnp.stack([keys[i] for i in ids])
    warm_keys = unchecked(unchecked(lambda k: jax.random.split(jax.random.fold_in(k, 0), levels)))(roots)
    # The lanes' data follow from their slots.
    # A lane's inputs are its fit's prepared inputs and its temperature.
    lane_shared = None if shared is None else (*shared, False)
    data = None if s.states is None else (_lane_data(prepared, ids, s.slots[:, 0], shared), betas[s.slots[:, 2]])
    rows = jnp.arange(len(s.slots))
    evaluations = jnp.asarray(bundle.segment_evaluations)
    while True:
        if s.cohort is None:
            cohort, s.ladder = _take(ladders, s.ladder, group_size, settled)
            if not cohort:
                return
            s.busy &= ~settled[s.slots[:, 0]]
            for f in np.flatnonzero(settled):
                s.ready[f].clear()
            s.cohort, s.need = cohort, 0
        required = [(f, c, t) for f, c in s.cohort for t in range(levels)]
        while s.need < len(required):
            f, c, t = required[s.need]
            if (c, t) in s.ready[f]:
                s.need += 1
                continue
            free = np.flatnonzero(~s.busy)
            new, s.temperature = _take(temperatures, s.temperature, len(free), settled)
            if new:
                take = free[:len(new)]
                previous_fits = s.slots[take, 0]
                s.slots[take] = new
                s.busy[take] = True
                f, c, t = s.slots.T
                if data is None or np.any(previous_fits != f[take]):
                    fit_data = _lane_data(prepared, ids, f, shared)
                else:
                    fit_data = data[0]
                data = (fit_data, betas[t])
                mask = np.zeros(len(s.slots), bool)
                mask[take] = True
                if s.states is None:
                    example = (prepared[ids[f[0]]], bundle.betas[t[0]])
                    s.states = unchecked(lambda _: bundle.template(example, segment_draws))(jnp.arange(len(s.slots)))
                initial = {name: np.stack([starts[fit][name][chain, temp] for fit, chain, temp in s.slots])
                           for name in starts[0]}
                s.states = executables.start(data, s.states, mask, rows, initial, warm_keys[f, c, t])

            count = int(s.busy.sum())
            # Geometric widths bound the number of compilations. Only compile a
            # narrower kernel if the pool stays sparse for eight rounds. Keep
            # `COMMAND_BUFFER_ROWS` rows even for the last temperature, on
            # every backend: `rkm_lanes` says why a round has no fewer.
            width = len(s.slots)
            while width > COMMAND_BUFFER_ROWS and count <= max(COMMAND_BUFFER_ROWS, width // 4):
                width = max(COMMAND_BUFFER_ROWS, width // 4)
            s.sparse_rounds = s.sparse_rounds + 1 if width < len(s.slots) else 0
            if s.sparse_rounds == 8:
                take = np.r_[np.flatnonzero(s.busy), np.flatnonzero(~s.busy)[:width - count]]
                s.states = _take_lanes(s.states, take)
                data = mapped_leaves(lambda x: _take_lanes(x, take), data, lane_shared)
                s.slots, s.busy = s.slots[take], s.busy[take]
                rows = jnp.arange(width)
                s.sparse_rounds = 0

            s.states = executables.run(data, rows, s.states, evaluations)
            s.states = executables.transport_pending(data, rows, s.states, s.busy)
            phase = np.asarray(executables.read(s.states, ("phase",))["phase"])
            done = np.flatnonzero(s.busy & (phase >= 4))
            if len(done):
                records = _finished_tuning(executables, s.states, done, len(s.slots))
                for (f, c, t), record in zip(s.slots[done], records):
                    s.ready[f][int(c), int(t)] = record
                s.busy[done] = False
                if len(done) == count:
                    s.states = None
            progress(s.busy.copy())

        records = [s.ready[f].pop((c, t)) for f, c, t in required]
        cohort, s.cohort = s.cohort, None
        yield cohort, jax.tree.map(lambda *xs: np.stack(xs).reshape((len(cohort), levels) + xs[0].shape),
                                   *records)


def _record_visits(stages, trips, hot_labels, cold_labels):
    # A labelled walker must visit cold, then hot, then cold again.
    for hot, cold in zip(hot_labels, cold_labels):
        if stages[hot] == 1:
            stages[hot] = 2
        if stages[cold] == 2:
            trips[cold] += 1
        stages[cold] = 1


_COUNTERS = ("sparse_rounds", "ladder", "temperature", "need")
_CHUNK = ("q", "labels", *_BLOCKS, "attempts", "accepts", "divergences", "trips", "stages")


def run_replica_lanes(bundle, jobs, prepared, initials, keys, *, lanes, segment_draws, store,
                      on_round=None, on_plan=None, on_commit=None, saved=None):
    """Calibrate and sample every ladder of `jobs` on at most `lanes` physical lanes.

    With `on_commit`, the run checkpoints its complete state between rounds of
    calibration and between sampling segments, as `run_lanes` does: the
    calibration lanes and their queue, tuned temperatures not yet sampled, the
    ladders being sampled, the quorum inputs and the reports, with the traces
    written so far. `saved`, such a record, continues the run exactly, on the
    physical lane count the batch started with.
    """
    levels, chains = bundle.levels, bundle.chains
    if lanes < levels:
        raise ValueError(f"replica exchange requires at least {levels} physical lanes for one ladder")
    ids = [j.fit_id for j in jobs]
    indices = [TraceIndex(chains) for _ in ids]
    reports = {i: [dict(chain=c + 1, started=False, status="not_started") for c in range(chains)] for i in ids}
    traces = {i: [] for i in ids}
    summaries = np.tile(np.asarray(_WAITING, bundle.dtype), (len(ids), chains, 1))
    verdicts = np.tile(np.asarray([0, np.nan, np.nan, np.nan], bundle.dtype), (len(ids), chains, 1))
    # A ladder that failed its tuning: exhausted, without draws, a score or a window end.
    failed = np.asarray(_WAITING, bundle.dtype)
    failed[:2] = (5, 0)
    settled = np.zeros(len(ids), bool)
    timing = dict(warmup=0., sampling=0., checkpoint=0.)
    if not ids:
        return dict(traces=traces, outcomes=reports, rounds=0, timing=timing, shared_inputs=[])
    shared, warmup, sample = _batch_operations(bundle, [prepared[i] for i in ids], segment_draws)
    plan = replica_lane_plan(bundle, warmup, sample, prepared[ids[0]], initials[ids[0]], keys[ids[0]][0],
                             lanes, len(ids), segment_draws, shared=shared)
    if saved is None:
        if on_plan:
            on_plan(plan)
        capacity = plan["physical_lanes"]
    else:
        # The schedule depends on the physical lane count: keep the original one.
        capacity = int(saved["capacity"])
        if plan["physical_lanes"] < capacity:
            raise MemoryError(f"this device fits {plan['physical_lanes']} physical replica lanes; the batch "
                              f"started on {capacity}: resume it on a device with as much memory")
    # A finished cold chain's summary row. Its score is the emitted kernel's, with
    # the constants the kernels were written with. A ladder has no warm-up windows.
    score = bundle.kernels.SCORE
    stats = bundle.checks.compiled(lambda blocks, n, eps, div: bundle.kernels.summary(
        4, eps, div, n, bundle.kernels.mass(*blocks, n, n, score["min_blocks"],
            jnp.asarray(score["block_ratio"], bundle.dtype), jnp.asarray(score["growth_cap"], bundle.dtype)),
        jnp.asarray(np.nan, bundle.dtype), jnp.asarray(np.nan, bundle.dtype)))
    calibration = _Calibration(len(ids), min(capacity, len(ids) * chains * levels))
    # The admission group being sampled: its ladders, their tuning, the first
    # row of the chunk on the lanes and that chunk's state between segments.
    sampling = None
    count_rounds = 0

    def lane_template(width):
        example = (prepared[ids[0]], bundle.betas[0])
        return unchecked(lambda _: bundle.template(example, segment_draws))(jnp.arange(width))

    def checkpoint():
        c = calibration
        host = dict(summaries=summaries, verdicts=verdicts, settled=settled, slots=c.slots, busy=c.busy,
                    **{name: np.int64(getattr(c, name)) for name in _COUNTERS})
        ready = [[f, ct[0], ct[1]] for f in range(len(ids)) for ct in c.ready[f]]
        for f, ct0, ct1 in ready:
            for name, value in c.ready[f][ct0, ct1].items():
                host[f"ready_{f}_{ct0}_{ct1}_{name}"] = value
        record = dict(capacity=capacity, rounds=count_rounds, traces=traces, reports=reports,
                      timing=dict(timing), width=len(c.slots), ready=ready,
                      cohort=c.cohort and [list(map(int, x)) for x in c.cohort], sampling=None)
        if sampling is not None:
            record["sampling"] = dict(cohort=[list(map(int, x)) for x in sampling["cohort"]],
                                      row=sampling["row"], start=None)
            host.update({f"tuning_{k}": v for k, v in sampling["tuning"].items()})
            chunk = sampling["chunk"]
            if chunk is not None:
                record["sampling"]["start"] = chunk["start"]
                host.update({f"chunk_{k}": np.asarray(jax.device_get(chunk[k])) for k in _CHUNK})
        schema = None
        if c.states is not None:
            schema, arrays = carry_arrays(c.states)
            host.update({f"lane_{k}": v for k, v in arrays.items()})
        record["checkpoint"] = dict(block=store.write_arrays(host), schema=schema)
        return record

    def restore():
        nonlocal sampling, count_rounds
        store.require_raw()
        host = store.read_arrays(saved["checkpoint"]["block"])
        c = calibration
        for name, array in (("summaries", summaries), ("verdicts", verdicts), ("settled", settled)):
            array[...] = host[name]
        c.slots, c.busy = host["slots"].copy(), host["busy"].copy()
        if len(c.slots) != saved["width"]:
            raise ValueError("replica checkpoint width differs from its record")
        for name in _COUNTERS:
            setattr(c, name, int(host[name]))
        for f, ct0, ct1 in saved["ready"]:
            prefix = f"ready_{f}_{ct0}_{ct1}_"
            c.ready[f][ct0, ct1] = {k[len(prefix):]: v for k, v in host.items() if k.startswith(prefix)}
        c.cohort = saved["cohort"] and [tuple(x) for x in saved["cohort"]]
        schema = saved["checkpoint"]["schema"]
        if schema is not None:
            lanes_saved = {k[len("lane_"):]: v for k, v in host.items() if k.startswith("lane_")}
            c.states = carry_from_arrays(schema, lanes_saved, lane_template(len(c.slots)))
        if saved["sampling"] is not None:
            record = saved["sampling"]
            sampling = dict(cohort=[tuple(x) for x in record["cohort"]], row=record["row"], chunk=None,
                            tuning={k[len("tuning_"):]: v for k, v in host.items() if k.startswith("tuning_")})
            if record["start"] is not None:
                chunk = {k: host[f"chunk_{k}"] for k in _CHUNK}
                for k in ("q", "labels", *_BLOCKS):
                    chunk[k] = jnp.asarray(chunk[k])
                sampling["chunk"] = dict(chunk, start=record["start"])
        count_rounds = int(saved["rounds"])
        traces.update(saved["traces"])
        reports.update(saved["reports"])
        for f, fit_id in enumerate(ids):
            for reference in traces[fit_id]:
                indices[f].append(store.read_arrays(reference))
        for name in timing:
            timing[name] += saved["timing"][name]

    commit = Commits(on_commit, checkpoint, timing)

    def warm_progress(active):
        nonlocal count_rounds
        count_rounds += 1
        if on_round:
            on_round(count_rounds, settled, active)
        commit()

    def begin_chunk(cohort, tuning):
        good = np.all(tuning["phase"] == 4, axis=1)
        for row, (f, c) in enumerate(cohort):
            report = {k: tuning[k][row].tolist() for k in ("evaluations", "transitions", "control", "restarts")}
            report.update(phase=[bundle.module.PHASES[int(v) - 1] for v in tuning["phase"][row]],
                divergences=tuning["warmup_divergences"][row].tolist(),
                stepsize_search_trials=(1 + tuning["search_iterations"][row]).tolist(),
                step_size=[_reference(v) for v in tuning["step_size"][row]])
            reports[ids[f]][c].update(started=True, phase="complete" if good[row] else "failed",
                step_size=report["step_size"][-1], retained_draws=0, restarts=0, warmup=report)
            if not good[row]:
                summaries[f, c] = failed
        good_rows = np.flatnonzero(good)
        if not len(good_rows):
            return None
        q = tuning["position"][good_rows]
        size = len(good_rows)
        divergences = np.zeros((size, levels), int)
        stages = np.zeros_like(divergences)
        stages[:, -1] = 1
        return dict(start=0, q=jnp.asarray(q), labels=jnp.tile(jnp.arange(levels), (size, 1)),
                    **_empty_blocks(bundle, size, q.shape[-1], q.dtype),
                    attempts=np.zeros((size, levels - 1), int), accepts=np.zeros((size, levels - 1), int),
                    divergences=divergences, trips=np.zeros_like(divergences), stages=stages)

    def sample_chunk(cohort, tuning, chunk):
        nonlocal count_rounds
        data, _ = stack_prepared([prepared[ids[f]] for f, _ in cohort], shared)
        roots = jnp.stack([keys[ids[f]][c] for f, c in cohort])
        good_rows = np.flatnonzero(np.all(tuning["phase"] == 4, axis=1))
        active = [cohort[r] for r in good_rows]
        choose = lambda x: x[good_rows]
        control, metric, epsilon = (choose(tuning[k]) for k in ("control", "inverse_mass", "step_size"))
        active_data = mapped_leaves(choose, data, shared)
        sampling_keys = unchecked(lambda k: jax.random.fold_in(k, 1))(choose(roots))
        size = len(active)
        while chunk["start"] < bundle.draws:
            start = chunk["start"]
            length = min(segment_draws, bundle.draws - start)
            t0 = time.perf_counter()
            (chunk["q"], chunk["labels"], blocks), events = sample(
                active_data, chunk["q"], control, metric, epsilon, sampling_keys, chunk["labels"],
                tuple(chunk[name] for name in _BLOCKS), start, length)
            chunk.update(zip(_BLOCKS, blocks))
            draws, density, div, tried, accepted, hot, cold = jax.device_get(events)
            del events
            chunk["attempts"] += tried.sum(axis=1)
            chunk["accepts"] += accepted.sum(axis=1)
            chunk["divergences"] += div.sum(axis=1)
            timing["sampling"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            for k in range(size):
                _record_visits(chunk["stages"][k], chunk["trips"][k], hot[k], cold[k])
            phase = 4 if start + length == bundle.draws else 3
            fields = dict(trace_count=np.full(size, length), trace_epoch=np.zeros(size, int),
                trace_start=np.full(size, start), trace_transition_start=np.full(size, start),
                phase=np.full(size, phase))
            big = dict(draws=draws.swapaxes(1, 2), log_densities=density, trace_divergent=div[:, :, -1])
            fits, chains_in_fit = np.asarray(active).T
            blocks = _round_blocks(ids, indices, fits, chains_in_fit, range(size), fields, big, verdicts)
            for i, ref in store.write_round(blocks).items():
                traces[i].append(ref)
            timing["checkpoint"] += time.perf_counter() - t0
            chunk["start"] = start + length
            count_rounds += 1
            if on_round:
                on_round(count_rounds, settled, np.ones(size * levels, bool))
            commit()
        attempts, accepts, divergences, trips = (chunk[k] for k in ("attempts", "accepts", "divergences", "trips"))
        for k, (f, c) in enumerate(active):
            # The cold chain's committed trace must hold the draws its blocks summed.
            indices[f].check(c, 0, bundle.draws)
            summaries[f, c] = np.asarray(stats(tuple(chunk[name][k] for name in _BLOCKS), bundle.draws,
                epsilon[k, -1], divergences[k, -1]))
            reports[ids[f]][c].update(retained_draws=bundle.draws,
                sampling_divergences=int(divergences[k, -1]), replica_exchange=dict(
                    pair_attempts=attempts[k].tolist(), pair_accepts=accepts[k].tolist(),
                    round_trips=trips[k].tolist(), sampling_divergences=divergences[k].tolist(),
                    gradient_evaluations_per_temperature=bundle.draws * (bundle.steps + 1)))

    def sample_cohort():
        # The cohort's ladders run in chunks of the physical lanes; one chunk's
        # state stays in `sampling` between its segments.
        chunk_size = capacity // levels
        cohort, tuning = sampling["cohort"], sampling["tuning"]
        while sampling["row"] < len(cohort):
            rows = slice(sampling["row"], sampling["row"] + chunk_size)
            part = {name: values[rows] for name, values in tuning.items()}
            if sampling["chunk"] is None:
                sampling["chunk"] = begin_chunk(cohort[rows], part)
            if sampling["chunk"] is not None:
                sample_chunk(cohort[rows], part, sampling["chunk"])
            sampling.update(row=sampling["row"] + chunk_size, chunk=None)

    if saved is None:
        commit(force=True)
    else:
        restore()
        if sampling is not None:
            sample_cohort()
            sampling = None
            verdicts = settle_quorums(warmup, bundle, summaries, verdicts, settled)
    t0 = time.perf_counter()
    for cohort, tuning in _warm_cohorts(bundle, warmup, ids, prepared, initials, keys, lanes,
                                        segment_draws, settled, warm_progress, capacity=capacity,
                                        state=calibration, shared=shared):
        timing["warmup"] += time.perf_counter() - t0
        sampling = dict(cohort=cohort, tuning=tuning, row=0, chunk=None)
        sample_cohort()
        sampling = None
        verdicts = settle_quorums(warmup, bundle, summaries, verdicts, settled)
        t0 = time.perf_counter()
    for f, i in enumerate(ids):
        for c, report in enumerate(reports[i]):
            if report["started"]:
                report.update(_verdict_report(bundle.module, verdicts[f, c]))
    return dict(traces=traces, outcomes=reports, rounds=count_rounds, timing=timing,
                shared_inputs=shared_inputs(prepared[ids[0]], shared))
