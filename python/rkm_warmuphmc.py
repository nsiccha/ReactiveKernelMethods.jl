"""JAX bindings of the emitted WarmupHMC warm-up: keys, streams, halo uniforms and its state.

The numerical methods are emitted from Julia: the warm-up
(``warmuphmc_method``) and a chain's start (``pathfinder_start_method``). This
module supplies the per-transition keys, the stream of a start, the halo
recorder's reservoir uniforms and a chain's state from the exported description.
"""
import numbers

import jax
import jax.numpy as jnp
import numpy as np

# A chain's key where its method draws from a stream. Callers find `stream_fold` and `stream_key` here too.
from rkm_stream import _typed_key, stream_fold, stream_key

# The keys of a stream that a caller gives for a chain. Every other key of a
# stream in a chain's state is one that a round computes.
_CHAIN_KEYS = ("chain_key", "sampling_key")

# Domain separator of the halo's uniforms from the NUTS streams of a transition key.
_HALO_STREAM = 1000003


def transition_key(chain_key, transition):
    """The key of one transition (0 is the initial step-size search)."""
    return jax.random.fold_in(chain_key, transition)


def halo_uniform(key, leaf):
    """The reservoir uniform of one leaf visit of a transition."""
    stream = jax.random.fold_in(jax.random.fold_in(key, _HALO_STREAM), leaf)
    return jax.random.uniform(stream, dtype=jnp.result_type(float))


def _float(value):
    return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}.get(value, value)


def key_stream(key, dtype):
    """The stream that begins under a typed JAX key, as an emitted module of ``dtype`` reads its ``rng``.

    Both precisions draw the same numbers from it. The key's two words are the
    high and the low word of the stream's 64-bit key. A ``float64`` module holds
    that key as one integer, and a ``float32`` one, whose integers have 32 bits
    outside of JAX's 64-bit mode, as the typed key itself.
    """
    counter = jnp.asarray(0, dtype=int)
    if jnp.dtype(dtype) == jnp.float32:
        return dict(key=key, counter=counter)
    high, low = jax.random.key_data(key).astype(jnp.uint64)
    return dict(key=jax.lax.bitcast_convert_type((high << 32) | low, jnp.int64), counter=counter)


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


def spec_value(entry, dtype):
    """The value of a ``bool``, ``int`` or ``float`` entry of a description that Julia wrote (``warmuphmc_state``)."""
    kind = entry["kind"]
    dt = {"bool": bool, "int": int, "float": dtype}[kind]
    if "shape" not in entry:
        value = _float(entry["value"]) if kind == "float" else entry["value"]
        return jnp.asarray(value, dtype=dt)
    if "fill" in entry:
        fill = _float(entry["fill"]) if kind == "float" else entry["fill"]
        return jnp.full(tuple(entry["shape"]), fill, dtype=dt)
    data = [_float(v) for v in entry["values"]] if kind == "float" else entry["values"]
    return jnp.asarray(data, dtype=dt).reshape(tuple(entry["shape"]))


PATHFINDER_FACTOR = ("pf_active", "pf_unit", "pf_scale", "pf_along", "pf_across", "pf_gain")


def warmuphmc_state(module, spec, *, key, sampling_key=None, position, inverse_mass, control=None,
                    logdensity=None, gradient=None, factor=None, dtype):
    """One chain's state from Julia's ``warmuphmc_state_spec`` (export.json).

    WarmupHMC's ``init = (; position, squared_scale)``: the start and the
    diagonal of its covariance as inverse mass. Integers follow JAX's default
    integer width; floats take the export's ``dtype``. ``key`` is a JAX PRNG
    key, or an integer for a spec whose keys are ``stream_key``. A key of the
    other kind is refused.

    A chain that draws from a stream needs JAX's 64-bit mode. For a
    ``float32`` export its state has the chain's own key as the integer and
    the keys that a round computes as JAX's typed keys, of the same bits: a
    ``float32`` module computes them in that form, and both branches of a
    round have to give the same type.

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
    single = np.dtype(dtype) == np.dtype("float32")
    for entry in spec:
        name, kind = entry["name"], entry["kind"]
        root = sampling_key if name == "sampling_key" else key
        if kind == "key":
            values[name] = root
            continue
        if kind == "stream_key":
            values[name] = stream_key(root) if name in _CHAIN_KEYS or not single else _typed_key(root)
            continue
        values[name] = spec_value(entry, dtype)
    position = jnp.asarray(position, dtype=dtype)
    inverse_mass = jnp.asarray(inverse_mass, dtype=dtype)
    if position.shape != values["position"].shape or inverse_mass.shape != values["inverse_mass"].shape:
        raise ValueError("position and inverse_mass must match the exported dimension")
    values.update(position=position, inverse_mass=inverse_mass)
    if ("pf_active" in values) != (factor is not None):
        raise ValueError("the start and exported warm-up must have the same metric")
    if factor is not None:
        if set(factor) != set(PATHFINDER_FACTOR):
            raise ValueError("a Pathfinder start needs every field of its factor")
        for name in PATHFINDER_FACTOR:
            x = jnp.asarray(factor[name], dtype=values[name].dtype)
            if x.shape != values[name].shape:
                raise ValueError(f"{name} must match the exported factor shape {values[name].shape}")
            values[name] = x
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
