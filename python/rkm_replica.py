"""Likelihood replica exchange with independently tuned WarmupHMC replicas."""
from dataclasses import replace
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
        for runtime in ("rkm_replica.py", "rkm_nuts_random.py"):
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


def _warm_ladders(bundle, executables, data, initials, keys, segment_draws, progress):
    """Warm each physical lane to a completed window, including pending frame transports."""
    n = len(keys)
    rows = jnp.arange(n)
    template = jax.vmap(lambda _: bundle.template(data, segment_draws))(rows)
    states = executables.start(data, template, jnp.ones(n, bool), rows, initials, keys)
    evaluations = jnp.asarray(bundle.segment_evaluations)
    rounds = 0
    while True:
        states = executables.run(data, rows, states, evaluations)
        states = executables.transport_pending(data, rows, states, np.ones(n, bool))
        phase = np.asarray(executables.read(states, ("phase",))["phase"])
        rounds += 1
        progress(rounds, phase < 4)
        if np.all(phase >= 4):
            break
    names = ("position", "control", "inverse_mass", "step_size", "evaluations", "transitions",
             "warmup_divergences", "restarts", "phase", "search_iterations")
    return executables.read(states, names), rounds


def _record_visits(stages, trips, hot_labels, cold_labels):
    # A labelled walker must visit cold, then hot, then cold again.
    for hot, cold in zip(hot_labels, cold_labels):
        if stages[hot] == 1:
            stages[hot] = 2
        if stages[cold] == 2:
            trips[cold] += 1
        stages[cold] = 1


def run_replica_lanes(bundle, jobs, prepared, initials, keys, *, lanes, segment_draws, store, on_round=None):
    levels, chains = bundle.levels, bundle.chains
    if lanes < levels:
        raise ValueError(f"replica exchange requires at least {levels} physical lanes for one ladder")
    ids = [j.fit_id for j in jobs]
    queue = [(f, c) for f in range(len(ids)) for c in range(chains)]
    width = min(lanes // levels, len(queue))
    indices = [PrefixIndex(chains) for _ in ids]
    reports = {i: [dict(chain=c + 1, started=False, status="not_started") for c in range(chains)] for i in ids}
    traces = {i: [] for i in ids}
    summaries = np.tile(np.asarray(_WAITING, bundle.dtype), (len(ids), chains, 1))
    verdicts = np.tile(np.asarray([0, np.nan, np.nan, np.nan], bundle.dtype), (len(ids), chains, 1))
    settled = np.zeros(len(ids), bool)
    warmup = LaneExecutables(bundle, segment_draws)
    sample = _sample_segments(bundle)
    stats = jax.jit(lambda m, total, n, p, eps, div: bundle.kernels.summary(
        4, eps, div, n, bundle.kernels.mass(m, total, n, p, n)))
    count_rounds = 0
    timing = dict(warmup=0., sampling=0., checkpoint=0.)
    while queue:
        cohort, queue = queue[:width], queue[width:]
        n = len(cohort)
        data = jax.tree.map(lambda *a: jnp.stack(a), *(prepared[ids[f]] for f, _ in cohort))
        repeated = jax.tree.map(lambda a: jnp.repeat(a, levels, axis=0), data)
        physical = (repeated, jnp.tile(bundle.betas, n))
        starts = jax.tree.map(lambda *a: jnp.concatenate(a),
            *(jax.tree.map(lambda a: a[c], initials[ids[f]]) for f, c in cohort))
        roots = jnp.stack([keys[ids[f]][c] for f, c in cohort])
        warm_keys = jax.vmap(lambda k: jax.random.split(jax.random.fold_in(k, 0), levels))(roots).reshape(-1)
        t0 = time.perf_counter()
        def warm_progress(r, active):
            if on_round:
                on_round(count_rounds + r, settled, active)
        tuned, rounds = _warm_ladders(bundle, warmup, physical, starts, warm_keys, segment_draws, warm_progress)
        count_rounds += rounds
        tuned = {k: v.reshape((n, levels) + v.shape[1:]) for k, v in tuned.items()}
        tuning = jax.device_get({name: tuned[name] for name in (
            "phase", "evaluations", "warmup_divergences", "transitions", "control", "step_size", "restarts", "search_iterations")})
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
        timing["warmup"] += time.perf_counter() - t0
        good_rows = np.flatnonzero(good)
        active = [cohort[r] for r in good_rows]
        if active:
            choose = lambda x: x[good_rows]
            q, control, metric, epsilon = (choose(tuned[k]) for k in ("position", "control", "inverse_mass", "step_size"))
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
        new, admitted, running = map(np.asarray, warmup.admit(summaries, verdicts, False, bundle.thresholds))
        verdicts = np.where(settled[:, None, None], verdicts, new)
        finishing = ~settled & ((admitted >= bundle.min_completed) | ~running)
        if np.any(finishing):
            final, _, _ = warmup.admit(summaries, verdicts, True, bundle.thresholds)
            verdicts = np.where(finishing[:, None, None], np.asarray(final), verdicts)
            settled |= finishing
            queue = [(f, c) for f, c in queue if not settled[f]]
    for f, i in enumerate(ids):
        for c, report in enumerate(reports[i]):
            if report["started"]:
                report.update(_verdict_report(bundle.module, verdicts[f, c]))
    return dict(traces=traces, outcomes=reports, rounds=count_rounds, timing=timing)
