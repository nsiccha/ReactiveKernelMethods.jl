"""JAX bindings of the emitted WarmupHMC warm-up: keys, halo uniforms and its start.

The warm-up's numerical method is emitted from Julia (``warmuphmc_method``).
This module supplies the per-transition keys, the halo recorder's reservoir
uniforms and WarmupHMC's default start, Pathfinder from a ``Uniform(-2, 2)``
draw, through BlackJAX's ``blackjax.vi.pathfinder``.
"""
import jax
import jax.numpy as jnp

# Domain separator of the halo's uniforms from the NUTS streams of a transition key.
_HALO_STREAM = 1000003


def transition_key(chain_key, transition):
    """The key of one transition (0 is the initial step-size search)."""
    return jax.random.fold_in(chain_key, transition)


def halo_uniform(key, leaf):
    """The reservoir uniform of one leaf visit of a transition."""
    stream = jax.random.fold_in(jax.random.fold_in(key, _HALO_STREAM), leaf)
    return jax.random.uniform(stream, dtype=jnp.result_type(float))


def _diagonal_covariance(state):
    # BlackJAX's inverse-Hessian factorization: diag(alpha) + beta gamma beta'.
    beta, gamma = state.beta, state.gamma
    return state.alpha + jnp.sum((beta @ gamma) * beta, axis=1)


def pathfinder_start(key, logdensity, dimension, dtype, *, init_radius=2.0, maxiter=100,
                     history_length=6, ndraws_elbo=1, redraws=10):
    """WarmupHMC's default ``init``: Pathfinder from a ``Uniform(-r, r)`` start.

    WarmupHMC's settings (``mypathfinder``): 100 L-BFGS iterations, history 6,
    one ELBO draw per iterate, one draw from the selected fit. A draw outside
    the support is redrawn from the same fit up to ten times, then the fit's
    iterate stands in, as in WarmupHMC 0.2.6 and later. Returns the position and
    the diagonal of the fit's covariance, WarmupHMC's first diagonal metric
    (``_initial_diagonal_scale``), plus whether the start is finite.
    The line search is BlackJAX's, not Pathfinder.jl's Hager-Zhang search.

    The log density only ever sees ``dtype`` positions, under the caller's
    x64 setting. Under x64 BlackJAX builds part of the fit in float64 (its
    ELBO draws and ``sample``), which a float32 model rejects, so every point
    is cast at the density. The x64 mode itself stays on: emitted modules
    request float64 and int64 internally (special functions, indices).
    """
    from blackjax.vi import pathfinder

    def density(q):
        return logdensity(jnp.asarray(q, dtype))

    start_key, fit_key, draw_key = jax.random.split(key, 3)
    start = jax.random.uniform(start_key, (dimension,), dtype, -init_radius, init_radius)
    fit, _ = pathfinder.approximate(fit_key, density, start, num_samples=ndraws_elbo,
                                    maxiter=maxiter, maxcor=history_length)

    def draw(i):
        position, _ = pathfinder.sample(jax.random.fold_in(draw_key, i), fit)
        position = jnp.asarray(position, dtype)
        return position, jnp.isfinite(density(position))

    def redraw(carry):
        i, position, finite = carry
        position, finite = draw(i)
        return i + 1, position, finite

    first, finite = draw(0)
    count, position, finite = jax.lax.while_loop(
        lambda c: jnp.logical_and(~c[2], c[0] < redraws + 1), redraw, (1, first, finite))
    position = jnp.where(finite, position, fit.position).astype(dtype)
    squared_scale = _diagonal_covariance(fit).astype(dtype)
    usable = jnp.all(jnp.isfinite(squared_scale) & (squared_scale > 0)) & jnp.isfinite(density(position))
    return position, squared_scale, usable


def _float(value):
    return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}.get(value, value)


def warmuphmc_state(module, spec, *, key, position, inverse_mass, control=None, dtype):
    """One chain's state from Julia's ``warmuphmc_state_spec`` (export.json).

    WarmupHMC's ``init = (; position, squared_scale)``: the start and the
    diagonal of its covariance as inverse mass. Integers follow JAX's default
    integer width; floats take the export's ``dtype``.
    """
    values = {}
    for entry in spec:
        name, kind = entry["name"], entry["kind"]
        if kind == "key":
            values[name] = key
            continue
        dt = {"bool": jnp.bool_, "int": jnp.int_, "float": dtype}[kind]
        if "shape" not in entry:
            value = _float(entry["value"]) if kind == "float" else entry["value"]
            values[name] = jnp.asarray(value, dtype=dt)
        elif "fill" in entry:
            fill = _float(entry["fill"]) if kind == "float" else entry["fill"]
            values[name] = jnp.full(tuple(entry["shape"]), fill, dtype=dt)
        else:
            data = [_float(v) for v in entry["values"]] if kind == "float" else entry["values"]
            values[name] = jnp.asarray(data, dtype=dt).reshape(tuple(entry["shape"]))
    position = jnp.asarray(position, dtype=dtype)
    inverse_mass = jnp.asarray(inverse_mass, dtype=dtype)
    if position.shape != values["position"].shape or inverse_mass.shape != values["inverse_mass"].shape:
        raise ValueError("position and inverse_mass must match the exported dimension")
    values.update(position=position, inverse_mass=inverse_mass)
    if control is not None:
        control = jnp.asarray(control, dtype=dtype)
        if control.shape != values["control"].shape:
            raise ValueError("one control per exported centring cell is required")
        values["control"] = control
    return module.initialize(**values)


def replay_transition_key(tapes, transition):
    """Row ``transition`` of replay tapes, in NUTS's injected key format plus halo uniforms."""
    return tuple(tape[transition] for tape in tapes)


def replay_halo_uniform(key, leaf):
    return key[4][leaf]


def replay_momentum(key, position, inverse_mass):
    return key[0] / jnp.sqrt(inverse_mass), key


def replay_doubling(key, depth0):
    return key[1][depth0], (key[2], 1 << depth0), key[3][depth0]
