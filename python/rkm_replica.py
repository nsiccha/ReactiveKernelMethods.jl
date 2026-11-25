"""Likelihood replica exchange with independently tuned WarmupHMC replicas."""
from dataclasses import replace
from itertools import islice, product
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from rkm_bundle import WarmupHMCBundle
from rkm_jax import load_module
from rkm_lanes import LaneExecutables, _WAITING, _reference, _round_blocks, _verdict_report
from rkm_nuts_random import momentum_and_tree
from rkm_replica_memory import TUNING_FIELDS, replica_lane_plan
from rkm_storage import file_digest
from rkm_trace import PrefixIndex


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
    joint = jax.value_and_grad(bundle.logdensity((data, beta)))
    step = bundle.hmc.bind(value_and_gradient=joint).transition
    momentum, accept_key = momentum_and_tree(key, q, metric)
    uniform = jax.random.uniform(accept_key, dtype=q.dtype)
    # This fresh evaluation also rebuilds the destination temperature's cache after a swap.
    density, gradient = joint(q, control)
    position, _, _, _, _, error = step(q, momentum, uniform, epsilon, bundle.steps, metric,
                                       control, density, gradient)
    return position, (~jnp.isfinite(error)) | (error > 1000)


def _sample_segments(bundle):
    """Compile one bounded segment, vmapped over independent ladders of compatible fits."""
    levels, betas = bundle.levels, jnp.asarray(bundle.betas)
    edge_offsets = 2 * jnp.arange(levels // 2)

    def segment(data, q, control, metric, epsilon, key, labels, moments, density_sum, start, width):
        pair = bundle.pair.bind(to_model=bundle.to_model, from_model=bundle.from_model,
            likelihood=lambda x: bundle.model.log_likelihood(x, **data)).transition
        def step(carry, index):
            q, labels, moments, density_sum = carry
            local_key, pair_key = jax.random.split(jax.random.fold_in(key, index))
            q, divergent = jax.vmap(lambda x, c, m, e, b, k: _local(bundle, data, x, c, m, e, b, k))(
                q, control, metric, epsilon, betas, jax.random.split(local_key, levels))
            left = edge_offsets + (index % 2 if levels > 2 else 0)
            right = left + 1
            # Invalid tail pairs (even level count, odd phase) read a padded
            # lane and drop both writes. Every real endpoint is written at most once.
            valid = right < levels
            read_right = jnp.minimum(right, levels - 1)
            uniform = jax.random.uniform(pair_key, left.shape, dtype=q.dtype)
            lpos, rpos, accept, _ = jax.vmap(pair)(q[left], q[read_right], control[left],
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
            # Keep the same online moments and batch-means input as ordinary cold chains.
            empty = jnp.zeros(1, dtype=q.dtype)
            _, prefix, _, _, _, _, moments, density_sum = bundle.kernels.record_counts(
                empty, empty, jnp.zeros(1, bool), 0, index, bundle.draws, 0, moments, density_sum,
                cold, density, jnp.zeros((), q.dtype), divergent[-1])
            return (q, labels, moments, density_sum), (cold, density, prefix[0], divergent,
                attempts, accepts, labels[0], labels[-1])
        return jax.lax.scan(step, (q, labels, moments, density_sum), start + jnp.arange(width))
    return jax.jit(jax.vmap(segment, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None, None)), static_argnums=10)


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


def _warm_cohorts(bundle, executables, ids, prepared, initials, keys, lanes, segment_draws, settled,
                  progress, *, capacity=None):
    """Refill individual temperatures, but yield the original cold-chain admission groups.

    The caller judges each returned group and updates settled before requesting
    the next. Look-ahead work for a subsequently settled fit is discarded.
    """
    if not ids:
        return
    chains, levels = bundle.chains, bundle.levels
    fits = range(len(ids))
    ladders = ((f, c) for f, c in product(fits, range(chains)) if not settled[f])
    temperatures = ((f, c, t) for f, c, t in product(fits, range(chains), range(levels)) if not settled[f])
    group_size = min(lanes // levels, len(ids) * chains)
    capacity = min(lanes if capacity is None else capacity, len(ids) * chains * levels)
    slots = np.zeros((capacity, 3), np.int32)
    busy = np.zeros(capacity, bool)
    betas = jnp.asarray(bundle.betas)
    starts = [initials[i] for i in ids]
    roots = jnp.stack([keys[i] for i in ids])
    warm_keys = jax.vmap(jax.vmap(lambda k: jax.random.split(jax.random.fold_in(k, 0), levels)))(roots)
    states = None
    data = None
    rows = jnp.arange(capacity)
    evaluations = jnp.asarray(bundle.segment_evaluations)
    ready = [{} for _ in ids]
    sparse_rounds = 0
    while cohort := list(islice(ladders, group_size)):
        busy &= ~settled[slots[:, 0]]
        for f in np.flatnonzero(settled):
            ready[f].clear()
        required = [(f, c, t) for f, c in cohort for t in range(levels)]
        pending = iter(required)
        missing = next(pending, None)
        while missing is not None:
            f, c, t = missing
            if (c, t) in ready[f]:
                missing = next(pending, None)
                continue
            free = np.flatnonzero(~busy)
            new = list(islice(temperatures, len(free)))
            if new:
                take = free[:len(new)]
                previous_fits = slots[take, 0]
                slots[take] = new
                busy[take] = True
                f, c, t = slots.T
                if data is None or np.any(previous_fits != f[take]):
                    distinct, per_lane = np.unique(f, return_inverse=True)
                    fit_data = jax.tree.map(lambda *xs: jnp.stack(xs)[per_lane], *(prepared[ids[i]] for i in distinct))
                else:
                    fit_data = data[0]
                data = (fit_data, betas[t])
                mask = np.zeros(len(slots), bool)
                mask[take] = True
                if states is None:
                    example = (prepared[ids[f[0]]], bundle.betas[t[0]])
                    states = jax.vmap(lambda _: bundle.template(example, segment_draws))(jnp.arange(len(slots)))
                initial = {name: np.stack([starts[fit][name][chain, temp] for fit, chain, temp in slots])
                           for name in starts[0]}
                states = executables.start(data, states, mask, rows, initial, warm_keys[f, c, t])

            count = int(busy.sum())
            # Geometric widths bound the number of compilations. Only compile a
            # narrower kernel if the pool stays sparse for eight rounds. Keep
            # two rows even for the last temperature: at width one the CUDA
            # command-buffer round can corrupt an otherwise valid phase.
            width = len(slots)
            while width > 2 and count <= max(2, width // 4):
                width = max(2, width // 4)
            sparse_rounds = sparse_rounds + 1 if width < len(slots) else 0
            if sparse_rounds == 8:
                take = np.r_[np.flatnonzero(busy), np.flatnonzero(~busy)[:width - count]]
                states = _take_lanes(states, take)
                data = _take_lanes(data, take)
                slots, busy = slots[take], busy[take]
                rows = jnp.arange(width)
                sparse_rounds = 0

            states = executables.run(data, rows, states, evaluations)
            states = executables.transport_pending(data, rows, states, busy)
            phase = np.asarray(executables.read(states, ("phase",))["phase"])
            done = np.flatnonzero(busy & (phase >= 4))
            if len(done):
                records = _finished_tuning(executables, states, done, len(slots))
                for (f, c, t), record in zip(slots[done], records):
                    ready[f][c, t] = record
                busy[done] = False
                if len(done) == count:
                    states = None
            progress(busy.copy())

        records = [ready[f].pop((c, t)) for f, c, t in required]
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


def run_replica_lanes(bundle, jobs, prepared, initials, keys, *, lanes, segment_draws, store,
                      on_round=None, on_plan=None):
    levels, chains = bundle.levels, bundle.chains
    if lanes < levels:
        raise ValueError(f"replica exchange requires at least {levels} physical lanes for one ladder")
    ids = [j.fit_id for j in jobs]
    indices = [PrefixIndex(chains) for _ in ids]
    reports = {i: [dict(chain=c + 1, started=False, status="not_started") for c in range(chains)] for i in ids}
    traces = {i: [] for i in ids}
    summaries = np.tile(np.asarray(_WAITING, bundle.dtype), (len(ids), chains, 1))
    verdicts = np.tile(np.asarray([0, np.nan, np.nan, np.nan], bundle.dtype), (len(ids), chains, 1))
    settled = np.zeros(len(ids), bool)
    timing = dict(warmup=0., sampling=0., checkpoint=0.)
    if not ids:
        return dict(traces=traces, outcomes=reports, rounds=0, timing=timing)
    warmup = LaneExecutables(bundle, segment_draws)
    sample = _sample_segments(bundle)
    plan = replica_lane_plan(bundle, warmup, sample, prepared[ids[0]], initials[ids[0]], keys[ids[0]][0],
                             lanes, len(ids), segment_draws)
    if on_plan:
        on_plan(plan)
    capacity = plan["physical_lanes"]
    stats = jax.jit(lambda m, total, n, p, eps, div: bundle.kernels.summary(
        4, eps, div, n, bundle.kernels.mass(m, total, n, p, n)))
    count_rounds = 0

    def warm_progress(active):
        nonlocal count_rounds
        count_rounds += 1
        if on_round:
            on_round(count_rounds, settled, active)

    def sample_chunk(cohort, tuning):
        nonlocal count_rounds
        data = jax.tree.map(lambda *a: jnp.stack(a), *(prepared[ids[f]] for f, _ in cohort))
        roots = jnp.stack([keys[ids[f]][c] for f, c in cohort])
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
                summaries[f, c] = [5, 0, 0, np.nan, np.nan, 0]
        good_rows = np.flatnonzero(good)
        active = [cohort[r] for r in good_rows]
        if active:
            choose = lambda x: x[good_rows]
            q, control, metric, epsilon = (choose(tuning[k]) for k in ("position", "control", "inverse_mass", "step_size"))
            active_data = jax.tree.map(choose, data)
            sampling_keys = jax.vmap(lambda k: jax.random.fold_in(k, 1))(choose(roots))
            size = len(active)
            labels = jnp.tile(jnp.arange(levels), (size, 1))
            moments = jnp.zeros((size, q.shape[-1], 2), q.dtype)
            density_sum = jnp.zeros(size, q.dtype)
            attempts = np.zeros((size, levels - 1), int)
            accepts = np.zeros_like(attempts)
            divergences = np.zeros((size, levels), int)
            trips, stages = np.zeros_like(divergences), np.zeros_like(divergences)
            stages[:, -1] = 1
            for start in range(0, bundle.draws, segment_draws):
                length = min(segment_draws, bundle.draws - start)
                t0 = time.perf_counter()
                (q, labels, moments, density_sum), events = sample(active_data, q, control, metric,
                    epsilon, sampling_keys, labels, moments, density_sum, start, length)
                draws, density, prefix, div, tried, accepted, hot, cold = jax.device_get(events)
                del events
                attempts += tried.sum(axis=1)
                accepts += accepted.sum(axis=1)
                divergences += div.sum(axis=1)
                timing["sampling"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                for k in range(size):
                    _record_visits(stages[k], trips[k], hot[k], cold[k])
                phase = 4 if start + length == bundle.draws else 3
                fields = dict(trace_count=np.full(size, length), trace_epoch=np.zeros(size, int),
                    trace_start=np.full(size, start), trace_transition_start=np.full(size, start),
                    phase=np.full(size, phase))
                big = dict(draws=draws.swapaxes(1, 2), log_densities=density, trace_prefix=prefix,
                           trace_divergent=div[:, :, -1])
                fits, chains_in_fit = np.asarray(active).T
                blocks = _round_blocks(ids, indices, fits, chains_in_fit, range(size), fields, big, verdicts)
                for i, ref in store.write_round(blocks).items():
                    traces[i].append(ref)
                timing["checkpoint"] += time.perf_counter() - t0
                count_rounds += 1
                if on_round:
                    on_round(count_rounds, settled, np.ones(size * levels, bool))
            for k, (f, c) in enumerate(active):
                counts = np.zeros(chains, int)
                counts[c] = bundle.draws
                ends = indices[f].endpoints(np.zeros(chains, int), counts, bundle.dtype)[c]
                summaries[f, c] = np.asarray(stats(moments[k], density_sum[k], bundle.draws,
                    ends, epsilon[k, -1], divergences[k, -1]))
                reports[ids[f]][c].update(retained_draws=bundle.draws,
                    sampling_divergences=int(divergences[k, -1]), replica_exchange=dict(
                        pair_attempts=attempts[k].tolist(), pair_accepts=accepts[k].tolist(),
                        round_trips=trips[k].tolist(), sampling_divergences=divergences[k].tolist(),
                        gradient_evaluations_per_temperature=bundle.draws * (bundle.steps + 1)))
    t0 = time.perf_counter()
    for cohort, tuning in _warm_cohorts(bundle, warmup, ids, prepared, initials, keys, lanes,
                                        segment_draws, settled, warm_progress, capacity=capacity):
        timing["warmup"] += time.perf_counter() - t0
        chunk_size = capacity // levels
        for start in range(0, len(cohort), chunk_size):
            rows = slice(start, start + chunk_size)
            sample_chunk(cohort[rows], {name: values[rows] for name, values in tuning.items()})
        new, admitted, running = map(np.asarray, warmup.admit(summaries, verdicts, False, bundle.thresholds))
        verdicts = np.where(settled[:, None, None], verdicts, new)
        finishing = ~settled & ((admitted >= bundle.min_completed) | ~running)
        if np.any(finishing):
            final, _, _ = warmup.admit(summaries, verdicts, True, bundle.thresholds)
            verdicts = np.where(finishing[:, None, None], np.asarray(final), verdicts)
            settled |= finishing
        t0 = time.perf_counter()
    for f, i in enumerate(ids):
        for c, report in enumerate(reports[i]):
            if report["started"]:
                report.update(_verdict_report(bundle.module, verdicts[f, c]))
    return dict(traces=traces, outcomes=reports, rounds=count_rounds, timing=timing)
