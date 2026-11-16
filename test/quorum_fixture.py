"""JAX mirror of `quorum_fixture.jl`: the same deterministic sampler, exactly."""
import jax.numpy as jnp

VARIANCES = jnp.array([1.0, 9.0, 1.0])
SHIFTED = jnp.array([9.0, 9.0, 1.0])


def _between(key, lo, hi):
    return jnp.logical_and(key > lo, key < hi)


def _offset(key):
    return jnp.array([0.3*jnp.sin(key), 0.9*jnp.cos(1.3*key), 0.3*jnp.sin(0.7*key)])


def sampler_init(key, q, control, length, step_size, inverse_mass):
    return (q, jnp.asarray(0, dtype=jnp.int64), jnp.asarray(step_size, dtype=jnp.float64),
            jnp.asarray(inverse_mass, dtype=jnp.float64))


def sampler_step(key, state, control, adapting, at_end):
    q = state[0] + _offset(key) - _offset(key - 1)
    g = -q / jnp.where(jnp.logical_and(key > 50030, key <= 50040), SHIFTED, VARIANCES)
    density = -jnp.sum(q*q / VARIANCES) / 2 - jnp.where(_between(key, 30000, 40000), 100.0, 0.0)
    learned = jnp.logical_and(adapting, at_end)
    step_size = jnp.where(learned, jnp.where(_between(key, 10000, 20000), 1e-3, 0.5), state[2])
    metric = jnp.where(learned, jnp.where(_between(key, 40000, 50000), jnp.ones(3), VARIANCES), state[3])
    divergent = jnp.logical_or(
        jnp.logical_and(jnp.logical_and(~adapting, _between(key, 20000, 30000)), key % 2 == 0),
        key % 97 == 0)
    return key + 1, (q, state[1] + 1, step_size, metric), q, g, density, divergent


def sampler_tuning(state):
    return state[2], state[3]


BINDINGS = dict(sampler_init=sampler_init, sampler_step=sampler_step, sampler_tuning=sampler_tuning)
