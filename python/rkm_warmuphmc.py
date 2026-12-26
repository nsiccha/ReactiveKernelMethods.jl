"""JAX bindings of the emitted WarmupHMC warm-up: keys, halo uniforms and its start.

The warm-up's numerical method is emitted from Julia (``warmuphmc_method``).
This module supplies the per-transition keys, the halo recorder's reservoir
uniforms and the BlackJAX Pathfinder start from uniform or supplied points.
"""
import numbers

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


def _pathfinder_draw(fit_key, draw_key, density, point, dtype, maxiter, history_length,
                     ndraws_elbo, redraws):
    from blackjax.vi import pathfinder

    fit, info = pathfinder.approximate(fit_key, density, point, num_samples=ndraws_elbo,
                                       maxiter=maxiter, maxcor=history_length)
    # BlackJAX scores the starting point, whose Gaussian is N(point + gradient, I) whatever the
    # target's scale, and every later iterate but the last. A path of one step has no other score.
    measured = jnp.any(jnp.isfinite(info.path.elbo[1:]))

    def draw(i):
        position, _ = pathfinder.sample(jax.random.fold_in(draw_key, i), fit)
        position = jnp.asarray(position, dtype)
        return position, jnp.isfinite(density(position))

    def redraw(carry):
        i, position, finite = carry
        position, finite = draw(i)
        return i + 1, position, finite

    first, finite = draw(0)
    _, position, finite = jax.lax.while_loop(
        lambda c: jnp.logical_and(~c[2], c[0] < redraws + 1), redraw, (1, first, finite))
    position = jnp.where(finite, position, fit.position).astype(dtype)
    squared_scale = _diagonal_covariance(fit).astype(dtype)
    usable = jnp.all(jnp.isfinite(squared_scale) & (squared_scale > 0)) & jnp.isfinite(density(position))
    usable = usable & jnp.all(jnp.isfinite(position))
    return position, squared_scale, usable, jnp.isfinite(fit.elbo), measured


def pathfinder_start(key, logdensity, dimension, dtype, *, start=None, **settings):
    """Return one chain's position, covariance diagonal and success flag.

    With no supplied point, try up to ten uniform starts. A finite supplied
    point that gives no fit gets two jittered attempts, then a unit metric at
    that point. A path that ends after one step gives no fit there, as one from
    a point near a maximum does: it measured no scale of the target. A supplied
    point with nonfinite density or gradient fails.
    BlackJAX scores each L-BFGS iterate with one ELBO draw. Draws outside the
    support get up to ten redraws from the fit, then its iterate stands in.
    """
    position, metric, usable, _ = _pathfinder_start(
        key, logdensity, dimension, dtype, start=start, **settings)
    return position, metric, usable


def _pathfinder_start(key, logdensity, dimension, dtype, *, start=None, init_radius=2.0, maxiter=100,
                      history_length=6, ndraws_elbo=1, redraws=10, tries=10):
    if tries < 1:
        raise ValueError("tries must be positive")
    start_key, fit_key, draw_key = jax.random.split(key, 3)
    # Under x64 BlackJAX can hand a float32 bundle float64 ELBO and sample points.
    def density(q):
        return logdensity(jnp.asarray(q, dtype))

    ones = jnp.ones(dimension, dtype)

    def attempt(point, fit_key):
        value, gradient = jax.value_and_grad(density)(point)
        valid = jnp.all(jnp.isfinite(point)) & jnp.isfinite(value) & jnp.all(jnp.isfinite(gradient))
        def fit():
            return _pathfinder_draw(fit_key, draw_key, density, point, dtype, maxiter,
                                    history_length, ndraws_elbo, redraws)
        position, metric, usable, fitted, measured = jax.lax.cond(
            valid & jnp.any(gradient != 0), fit, lambda: (point, ones, False, False, False))
        return position, metric, usable, fitted & (measured | (not supplied)), valid

    supplied = start is not None
    if supplied:
        start = jnp.asarray(start, dtype)
        if start.shape != (dimension,):
            raise ValueError("Pathfinder start must match the coordinate layout")
        # Keep this first point independent of the key: vmap can run the
        # deterministic L-BFGS path once for chains sharing a point and control.
        position, metric, usable, fitted, valid = attempt(start, fit_key)
        first = (1, position, metric, usable, fitted | ~valid)
        limit = 3
    else:
        first = (0, jnp.zeros(dimension, dtype), ones, False, False)
        limit = tries

    def retry(carry):
        i = carry[0]
        if supplied:
            noise = jax.random.normal(jax.random.fold_in(start_key, i), (dimension,), dtype)
            point = start + jnp.where(i == 1, jnp.asarray(0.05, dtype), jnp.asarray(1.0, dtype)) * noise
            trial_fit_key = jax.random.fold_in(fit_key, i)
        else:
            # Preserve the first uniform start, fit and draw streams.
            def trial_key(k):
                return jax.lax.cond(i == 0, lambda: k, lambda: jax.random.fold_in(k, i))
            point = jax.random.uniform(trial_key(start_key), (dimension,), dtype, -init_radius, init_radius)
            trial_fit_key = trial_key(fit_key)
        position, metric, usable, fitted, _ = attempt(point, trial_fit_key)
        return i + 1, position, metric, usable, fitted

    _, position, metric, usable, done = jax.lax.while_loop(
        lambda carry: (carry[0] < limit) & ~jnp.asarray(carry[4]), retry, first)
    if supplied:
        position = jnp.where(done, position, start)
        metric = jnp.where(done, metric, ones)
        usable = valid & (~done | usable)
        return position, metric, usable, valid
    return position, metric, usable & done, jnp.asarray(True)


def _float(value):
    return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}.get(value, value)


def stream_key(seed):
    """A chain's stream key as an emitted module reads it: the 64-bit integer.

    ``warmuphmc_randomness(:stream)`` draws from an integer key with
    ReactiveKernels' counter-based draws. An integer is taken by its low 64
    bits, as Julia takes it (``key % Int64``): ``2**64 - 1`` is the key -1. A
    module without JAX's 64-bit mode holds an integer in 32 bits, so a key
    beyond them cannot enter it, and in this version it refuses one of JAX's
    typed keys in its place (``test/random_draws.jl``).
    """
    if not jax.config.jax_enable_x64:
        raise ValueError("a chain that draws from a stream needs JAX's 64-bit mode: "
                         "its key is a 64-bit integer, and a 32-bit module holds a typed JAX key instead")
    if isinstance(seed, numbers.Integral):
        seed = (int(seed) + 2**63) % 2**64 - 2**63
    return jnp.asarray(seed, dtype=jnp.int64)


def stream_fold(key, data):
    """The key that a stream's key gives for the integer ``data``.

    This is ``ReactiveKernels.random_fold(key, data)``, the number an emitted
    module computes for it: one Threefry2x32 block (20 rounds) of the 64-bit
    key at the 64-bit counter ``data``, each split into its high and its low
    32-bit word, and the block's two words, high word first, read as a 64-bit
    integer. A dense chain's second key is ``stream_fold(key, 0)``
    (``warmuphmc_state``). Needs JAX's 64-bit mode.
    """
    # A second text of ReactiveKernels' definition, which has no function for
    # Python: an emitted module holds it under a private name. The test
    # `test/warmup_draws.jl` holds this one to Julia's numbers.
    from jax.extend.random import threefry_2x32
    k = jax.lax.bitcast_convert_type(stream_key(key), jnp.uint64)
    c = jax.lax.bitcast_convert_type(stream_key(data), jnp.uint64)
    words = threefry_2x32(((k >> 32).astype(jnp.uint32), (k & 0xFFFFFFFF).astype(jnp.uint32)),
                          jnp.stack([(c >> 32).astype(jnp.uint32), (c & 0xFFFFFFFF).astype(jnp.uint32)]))
    bits = (words[0].astype(jnp.uint64) << 32) | words[1].astype(jnp.uint64)
    return jax.lax.bitcast_convert_type(bits, jnp.int64)


def _key_kind(value):
    """What a given key is: an ``integer``, a ``JAX key`` or something else, named by its type."""
    if isinstance(value, numbers.Integral):
        return "integer"
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return type(value).__name__
    if jnp.issubdtype(dtype, jax.dtypes.prng_key):
        return "JAX key"
    return "integer" if jnp.issubdtype(dtype, jnp.integer) else f"{type(value).__name__} of {dtype}"


def _check_key(name, value, kinds):
    """Refuse a key of the other kind by name, as Julia does where the method is built.

    A method that draws from a stream reads one integer for a key. Any other
    method reads a JAX key, typed or as its raw words, and never one integer.
    """
    kind = _key_kind(value)
    scalar = kind == "integer" and jnp.ndim(value) == 0
    if "stream_key" in kinds.values():
        if not scalar:
            what = "an array of integers" if kind == "integer" else f"a {kind}"
            raise ValueError(
                f"`{name}` is {what}, and this method draws from a stream (`warmuphmc_randomness(:stream)`), "
                f"whose key is an integer: pass an integer, as in `{name}=17`")
    elif "key" in kinds.values() and scalar:
        raise ValueError(
            f"`{name}` is an integer, the key of a stream, and this method reads a JAX key: pass "
            "`jax.random.key(seed)`, or export the method with `randomness=warmuphmc_randomness(:stream)` "
            "from a prototype built with `key=0`")


def warmuphmc_state(module, spec, *, key, sampling_key=None, position, inverse_mass, control=None,
                    logdensity=None, gradient=None, dtype):
    """One chain's state from Julia's ``warmuphmc_state_spec`` (export.json).

    WarmupHMC's ``init = (; position, squared_scale)``: the start and the
    diagonal of its covariance as inverse mass. Integers follow JAX's default
    integer width; floats take the export's ``dtype``. ``key`` is a JAX PRNG
    key, or an integer for a spec whose keys are ``stream_key``. A key of the
    other kind is refused.

    A dense chain (``fixed_dense_method``) has two keys, ``key`` for its
    warm-up and ``sampling_key`` for its draws, as Julia's
    ``fixed_dense_state`` takes them. Transition ``t`` of either part draws
    under its key with ``t`` folded in, so one key for both would give the
    draws the random numbers of the warm-up. Such a chain is refused without
    ``sampling_key``. Pass ``sampling_key=jax.random.fold_in(key, 0)``, or
    ``sampling_key=stream_fold(key, 0)`` for a chain that draws from a stream:
    no transition of the warm-up draws under it.

    A dense chain also takes ``logdensity`` and ``gradient``, the target's
    value and its gradient at ``position``, as ``jax.value_and_grad`` gives
    them: its first transition takes both from the state, and the builder
    does not hold the target. Such a chain is refused without them. A chain
    of ``warmuphmc_method`` evaluates the target at its start, so it takes
    neither.
    """
    kinds = {entry["name"]: entry["kind"] for entry in spec}
    _check_key("key", key, kinds)
    # An extension's input may have the name too. It is a number of its own.
    two_keys = kinds.get("sampling_key") in ("key", "stream_key")
    if two_keys and sampling_key is None:
        same, second = (("integer", "rkm_warmuphmc.stream_fold(key, 0)") if kinds["sampling_key"] == "stream_key"
                        else ("key", "jax.random.fold_in(key, 0)"))
        raise ValueError(
            "this chain has two keys, `key` for its warm-up and `sampling_key` for its draws, and "
            f"`sampling_key` is missing. The same {same} for both would give the draws the random numbers "
            f"of the warm-up: pass `sampling_key={second}`, under which no transition of the warm-up draws")
    if two_keys:
        _check_key("sampling_key", sampling_key, kinds)
    elif sampling_key is not None:
        raise ValueError("`sampling_key` is the second key of a dense chain (`fixed_dense_method`), and this "
                         "method's chain has one key: leave `sampling_key` out")
    # A dense chain is known as for its keys. Its first transition takes the
    # target's value from the state, where a chain of `warmuphmc_method`
    # evaluates the target before its first transition.
    at_start = {"logdensity": logdensity, "gradient": gradient}
    missing = [f"`{name}`" for name, value in at_start.items() if value is None]
    if two_keys and missing:
        raise ValueError(
            "the first transition of this chain takes the target's value and gradient at the start as the "
            f"state has them, and {' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing. The "
            "builder does not hold the target: pass its value and gradient at `position`, as "
            "`jax.value_and_grad` gives them (`logdensity, gradient = jax.value_and_grad(density)(position)`)")
    if not two_keys and len(missing) < 2:
        raise ValueError("`logdensity` and `gradient` are the target's value and gradient at the start of a "
                         "dense chain (`fixed_dense_method`), and this method's chain evaluates the target at "
                         "its start: leave `logdensity` and `gradient` out")
    values = {}
    for entry in spec:
        name, kind = entry["name"], entry["kind"]
        root = sampling_key if name == "sampling_key" else key
        if kind == "key":
            values[name] = root
            continue
        if kind == "stream_key":
            values[name] = stream_key(root)
            continue
        dt = {"bool": bool, "int": int, "float": dtype}[kind]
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
    if two_keys:
        logdensity, gradient = jnp.asarray(logdensity, dtype=dtype), jnp.asarray(gradient, dtype=dtype)
        if logdensity.shape != values["logdensity"].shape or gradient.shape != values["gradient"].shape:
            raise ValueError("logdensity must be one number and gradient must match the exported dimension")
        values.update(logdensity=logdensity, gradient=gradient)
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
