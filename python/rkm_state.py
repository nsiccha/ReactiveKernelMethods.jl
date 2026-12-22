"""Input construction and reading for the emitted adaptive centring method."""
import numpy as np
import jax
import jax.numpy as jnp

from rkm_checks import Checks
from rkm_jax import STREAM_MOMENTS


def centering_state(method, *, key, model_position, control, indices,
                    candidates=None, schedule="quorum", max_windows=None,
                    window_length=100, n_draws=400, variance_cond_target=2.0,
                    step_size=1.0, inverse_mass=None):
    """One chain's initial state, as Julia's ``centering_state``.

    ``schedule="quorum"`` runs centring windows until the chain converges, at
    most ``max_windows`` (default 16); ``"fixed"`` runs exactly ``max_windows``
    (default 8; zero goes straight to terminal tuning). Indices use Julia's
    1-based RK coordinate convention on both targets.
    """
    model_position = jnp.asarray(model_position)
    dtype = model_position.dtype
    # Validate static constructor inputs on the host before staging any of
    # their array operations. The runner compiles template initialization.
    control = np.asarray(control, dtype=dtype)
    indices = np.asarray(indices)
    candidates = np.asarray(np.linspace(0, 1, 11) if candidates is None else candidates, dtype=dtype)
    if schedule not in ("quorum", "fixed"):
        raise ValueError("schedule must be 'quorum' or 'fixed'")
    if max_windows is None:
        max_windows = 16 if schedule == "quorum" else 8
    inverse_mass = (np.ones(model_position.shape, dtype=dtype) if inverse_mass is None
                    else np.asarray(inverse_mass, dtype=dtype))
    if len(indices) != len(control) or len(np.unique(indices)) != len(indices):
        raise ValueError("one distinct index per control is required")
    if (not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 1) or np.any(indices > len(model_position))):
        raise ValueError("indices must be integer RK coordinates")
    if not (np.all((np.asarray(control) >= 0) & (np.asarray(control) <= 1))
            and np.all((np.asarray(candidates) >= 0) & (np.asarray(candidates) <= 1))):
        raise ValueError("controls and candidates must lie in [0, 1]")
    if max_windows < 0 or window_length < 3 or n_draws < 0:
        raise ValueError("invalid warm-up or draw counts")
    if schedule == "quorum" and max_windows < 1:
        raise ValueError("a quorum schedule needs at least one window")
    if not variance_cond_target > 1:
        raise ValueError("variance_cond_target must exceed 1")
    if inverse_mass.shape != model_position.shape or not np.all(
            np.isfinite(np.asarray(inverse_mass)) & (np.asarray(inverse_mass) > 0)):
        raise ValueError("inverse_mass needs one positive finite entry per coordinate")
    if not (np.isfinite(step_size) and step_size > 0):
        raise ValueError("step_size must be positive and finite")
    adaptive = schedule == "quorum"
    streaming = "trace_count" in method.QUANTITIES
    capacity = window_length if streaming else n_draws
    stream = dict(
        trace_prefix=jnp.zeros(capacity, dtype=dtype), trace_divergent=jnp.zeros(capacity, dtype=bool),
        trace_count=0, trace_epoch=0, trace_start=0, trace_transition_start=0, transitions=0,
        sample_moments=jnp.zeros((len(model_position), STREAM_MOMENTS), dtype=dtype),
        density_sum=jnp.asarray(0, dtype=dtype), mass_prefix=jnp.zeros(21, dtype=dtype),
        mass_prefix_count=0) if streaming else {}
    return method.initialize(
        key=key, model_position=model_position, control=jnp.asarray(control),
        indices=jnp.asarray(indices), candidates=jnp.asarray(candidates), window_length=window_length,
        n_draws=n_draws, max_windows=max_windows, adaptive=adaptive,
        variance_cond_target=jnp.asarray(variance_cond_target, dtype=dtype),
        draws=jnp.zeros((len(model_position), capacity), dtype=dtype),
        log_densities=jnp.zeros(capacity, dtype=dtype),
        control_history=jnp.zeros((len(control), max_windows), dtype=dtype),
        condition_history=jnp.zeros(max_windows, dtype=dtype),
        draw_index=0, window_index=0, step_index=0,
        phase=2 if (not adaptive and max_windows == 0) else 1,
        position=model_position, gradient=jnp.zeros_like(model_position),
        logdensity=jnp.asarray(0.0, dtype=dtype), divergent=False,
        warmup_divergences=0, sampling_divergences=0,
        step_size=jnp.asarray(step_size, dtype=dtype), inverse_mass=jnp.asarray(inverse_mass),
        window_condition=jnp.asarray(np.inf, dtype=dtype), restart=False, restarts=0,
        verdict=jnp.asarray([0.0, np.nan, np.nan, np.nan], dtype=dtype),
        **stream,
    )


def quorum_thresholds(stuck_stepsize_ratio=10.0, max_admitted_divergent_fraction=0.1,
                      max_admitted_log_mass_gap=25.0):
    """WarmupHMC's completion-quorum defaults; Inf, 1 and Inf switch them off."""
    if not stuck_stepsize_ratio >= 1:
        raise ValueError("stuck_stepsize_ratio must be at least 1 (inf switches it off)")
    if not 0 <= max_admitted_divergent_fraction <= 1:
        raise ValueError("max_admitted_divergent_fraction must lie in [0, 1]")
    if not max_admitted_log_mass_gap >= 0:
        raise ValueError("max_admitted_log_mass_gap must be nonnegative (inf switches it off)")
    return jnp.asarray([stuck_stepsize_ratio, max_admitted_divergent_fraction,
                        max_admitted_log_mass_gap], dtype=float)


def fixed_state(method, *, key, sampling_key, model_position, warmup=1000,
                segment_draws=100, n_draws=1000, step_size=1.0, inverse_mass=None):
    """Initial state of the emitted dense/shared fixed method."""
    position = jnp.asarray(model_position)
    dtype, dimension = position.dtype, len(position)
    metric = np.eye(dimension, dtype=dtype) if inverse_mass is None else np.asarray(inverse_mass, dtype=dtype)
    if metric.shape != (dimension, dimension) or not np.all(np.isfinite(metric)):
        raise ValueError("a finite dense inverse mass matrix is required")
    if not np.allclose(metric, metric.T):
        raise ValueError("inverse mass matrix must be symmetric")
    np.linalg.cholesky(metric)
    if warmup < 3 or segment_draws < 1 or n_draws < 0 or not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("invalid fixed-method settings")
    return method.initialize(key=key, sampling_key=sampling_key, model_position=position,
        control=jnp.empty(0, dtype=dtype), window_length=warmup, segment_length=segment_draws,
        n_draws=n_draws, draws=jnp.zeros((dimension, segment_draws), dtype=dtype),
        log_densities=jnp.zeros(segment_draws, dtype=dtype), draw_index=0, warmup_index=0,
        window_index=0, phase=1, position=position, gradient=jnp.zeros_like(position),
        logdensity=jnp.asarray(0, dtype=dtype), divergent=False, warmup_divergences=0,
        sampling_divergences=0, step_size=jnp.asarray(step_size, dtype=dtype),
        inverse_mass=jnp.asarray(metric), restarts=0,
        verdict=jnp.asarray([0, np.nan, np.nan, np.nan], dtype=dtype),
        zero_jacobian=jnp.asarray(0, dtype=dtype),
        trace_prefix=jnp.zeros(segment_draws, dtype=dtype),
        trace_divergent=jnp.zeros(segment_draws, dtype=bool), trace_count=0, trace_epoch=0,
        trace_start=0, trace_transition_start=0, transitions=0,
        sample_moments=jnp.zeros((dimension, STREAM_MOMENTS), dtype=dtype),
        density_sum=jnp.asarray(0, dtype=dtype), mass_prefix=jnp.zeros(21, dtype=dtype),
        mass_prefix_count=0)


def chain_batch(method, template, keys):
    """A batch of chains that share ``template`` and differ in their keys."""
    writer = method.WRITERS[method.QUANTITIES.index("key")]
    return Checks.of(method).lanes(lambda key: writer(template, key))(keys)


def value(method, state, name):
    """Read a valid output, including a leading batch produced by vmap."""
    index = method.QUANTITIES.index(name)
    if not np.all(np.asarray(state[1][..., index])):
        raise ValueError(f"{name} is not materialized; use its generated reader")
    return state[0][index]


def chain_report(method, state):
    """Per-chain outcome of a quorum run, as plain Python values."""
    verdict = np.asarray(value(method, state, "verdict"))
    phase = np.asarray(value(method, state, "phase"))
    windows = np.asarray(value(method, state, "window_index"))
    draws = np.asarray(value(method, state, "draw_index"))
    def reference(v):
        return None if np.isnan(v) else float(v) if np.isfinite(v) else str(float(v))
    reports = []
    for i in range(verdict.shape[0]):
        reports.append(dict(
            chain=i + 1, status=method.STATUSES[int(verdict[i, 0])],
            phase=method.PHASES[int(phase[i]) - 1], windows=int(windows[i]),
            retained_draws=int(draws[i]),
            restarts=int(np.asarray(value(method, state, "restarts"))[i]),
            reference_step_size=reference(verdict[i, 1]),
            reference_log_mass=reference(verdict[i, 2]),
            reference_log_mass_se=reference(verdict[i, 3]),
        ))
    return reports
