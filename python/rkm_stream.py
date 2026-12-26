"""The key of a chain that draws from a stream, as an emitted module reads it.

A method built with ``warmuphmc_randomness(:stream)`` or ``nuts_randomness(:stream)``
draws its own random numbers from one integer for each chain, on every target.
"""
import numbers

import jax
import jax.numpy as jnp


def stream_key(seed):
    """A chain's stream key as an emitted module reads it: the 64-bit integer.

    A stream draws from an integer key with ReactiveKernels' counter-based
    draws. An integer is taken by its low 64 bits, as Julia takes it
    (``key % Int64``): ``2**64 - 1`` is the key -1. Needs JAX's 64-bit mode.

    A ``float32`` module reads a chain's key as this integer too. The keys
    that such a module computes from it are JAX's typed keys, and
    ``rkm_warmuphmc.warmuphmc_state`` gives a state's computed keys in that
    form. Without its 64-bit mode JAX has no 64-bit integer. Nothing here
    builds a chain's state for a process without that mode, and no test runs
    a chain in one.
    """
    if not jax.config.jax_enable_x64:
        raise ValueError("a chain that draws from a stream needs JAX's 64-bit mode: "
                         "its key is a 64-bit integer, and JAX has none without that mode")
    if isinstance(seed, numbers.Integral):
        seed = (int(seed) + 2**63) % 2**64 - 2**63
    return jnp.asarray(seed, dtype=jnp.int64)


def _typed_key(seed):
    """A stream's key as one of JAX's typed keys: its two 32-bit words, the high word first.

    A ``float32`` module holds a key that it computes in this form:
    ReactiveKernels' ``random_fold`` returns one there. The bits are those of
    ``stream_key(seed)``. Needs JAX's 64-bit mode.
    """
    bits = jax.lax.bitcast_convert_type(stream_key(seed), jnp.uint64)
    words = jnp.stack([(bits >> 32).astype(jnp.uint32), (bits & 0xFFFFFFFF).astype(jnp.uint32)], axis=-1)
    return jax.random.wrap_key_data(words, impl="threefry2x32")


def stream_fold(key, data):
    """The key that a stream's key gives for the integer ``data``.

    This is ``ReactiveKernels.random_fold(key, data)``, the number an emitted
    module computes for it: one Threefry2x32 block (20 rounds) of the 64-bit
    key at the 64-bit counter ``data``, each split into its high and its low
    32-bit word, and the block's two words, high word first, read as a 64-bit
    integer. A dense chain's second key is ``stream_fold(key, 0)``
    (``rkm_warmuphmc.warmuphmc_state``). A method folds the keys of its own
    transitions itself. Needs JAX's 64-bit mode.
    """
    # A second text of ReactiveKernels' definition, which has no function for
    # Python: an emitted module holds it under a private name, and importing a
    # module emitted for it alone would turn on JAX's 64-bit mode for the whole
    # process. The test `test/warmup_draws.jl` holds this one to Julia's numbers.
    from jax.extend.random import threefry_2x32
    k = jax.lax.bitcast_convert_type(stream_key(key), jnp.uint64)
    c = jax.lax.bitcast_convert_type(stream_key(data), jnp.uint64)
    words = threefry_2x32(((k >> 32).astype(jnp.uint32), (k & 0xFFFFFFFF).astype(jnp.uint32)),
                          jnp.stack([(c >> 32).astype(jnp.uint32), (c & 0xFFFFFFFF).astype(jnp.uint32)]))
    bits = (words[0].astype(jnp.uint64) << 32) | words[1].astype(jnp.uint64)
    return jax.lax.bitcast_convert_type(bits, jnp.int64)
