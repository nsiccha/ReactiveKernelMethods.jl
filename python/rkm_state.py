"""Input construction for the emitted adaptive centring method."""
import numpy as np
import jax.numpy as jnp


def centering_state(method, *, key, model_position, control, indices,
                    candidates=None, n_windows=4, window_length=100, n_draws=400):
    """Indices use Julia's 1-based RK coordinate convention on both targets."""
    model_position = jnp.asarray(model_position)
    control = jnp.asarray(control, dtype=model_position.dtype)
    indices = np.asarray(indices)
    candidates = jnp.asarray(np.linspace(0, 1, 11) if candidates is None else candidates,
                             dtype=model_position.dtype)
    if len(indices) != len(control) or len(np.unique(indices)) != len(indices):
        raise ValueError("one distinct index per control is required")
    if (not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 1) or np.any(indices > len(model_position))):
        raise ValueError("indices must be integer RK coordinates")
    if not (np.all((np.asarray(control) >= 0) & (np.asarray(control) <= 1))
            and np.all((np.asarray(candidates) >= 0) & (np.asarray(candidates) <= 1))):
        raise ValueError("controls and candidates must lie in [0, 1]")
    if n_windows < 0 or window_length < 3 or n_draws < 0:
        raise ValueError("invalid warm-up or draw counts")
    return method.initialize(
        key=key, model_position=model_position, control=control,
        indices=jnp.asarray(indices), candidates=candidates, n_windows=n_windows,
        window_length=window_length, n_draws=n_draws,
        draws=jnp.zeros((len(model_position), n_draws), dtype=model_position.dtype),
        control_history=jnp.zeros((len(control), n_windows), dtype=model_position.dtype),
        draw_index=0, window_index=0, step_index=0, adapting=True,
        position=model_position, gradient=jnp.zeros_like(model_position), divergent=False,
        warmup_divergences=0, sampling_divergences=0,
    )


def value(method, state, name):
    """Read a valid output, including a leading batch produced by vmap."""
    index = method.QUANTITIES.index(name)
    if not np.all(np.asarray(state[1][..., index])):
        raise ValueError(f"{name} is not materialized; use its generated reader")
    return state[0][index]
