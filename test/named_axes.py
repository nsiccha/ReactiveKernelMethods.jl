"""Run each emitted module at independent sizes without regenerating it."""
import sys
sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, sys.argv[1])
jax.config.update("jax_enable_x64", True)

import alone, bare, both, chol, mixed, part, record, search, without, wrapped

for module in (alone, bare, both, chol, part, record, search, without, wrapped):
    assert not hasattr(module, "STATIC_INPUTS")
    assert not hasattr(module, "STATIC_FIELDS")

for d in (1, 3):
    lower = jnp.eye(d)
    raw, = jax.jit(bare.transition)(lower)
    nested, = jax.jit(wrapped.transition)(dict(outer=dict(factor=lower)))
    np.testing.assert_array_equal(raw, lower)
    np.testing.assert_array_equal(nested["outer"]["factor"], lower)

step = jax.jit(search.bind(score=lambda x: x @ x).transition)
for d, depth in [(2, 2), (1, 3), (3, 1), (4, 2)]:
    x = jnp.arange(1, d + 1, dtype=float)
    for read, change in [(True, False), (False, True), (True, True)]:
        score, trial = step(dict(start=dict(x=x)), 1., depth, 0, read, change, jnp.ones(depth))
        expected = x * (2 if change else 1)
        np.testing.assert_array_equal(trial, expected)
        np.testing.assert_array_equal(score, expected @ expected)

depth = jnp.ones(2)
step = jax.jit(both.bind(score=lambda x: x @ x).transition)
reserve = jax.jit(alone.transition)
for a, b in [(1, 3), (3, 1), (2, 2)]:
    info = dict(x=jnp.ones(a), y=jnp.ones(b))
    score, trial = step(info, 1., 2, 0, True, False, depth)
    np.testing.assert_array_equal(trial, np.full((max(a, b),), 2.))
    assert score == 4 * max(a, b)
    reserve(info)

for evaluate in (reserve, lambda i: step(i, 1., 2, 0, False, False, depth)):
    try:
        evaluate(dict(x=jnp.ones(2), y=jnp.ones(3)))
    except ValueError as exc:
        assert "broadcast" in str(exc), exc
    else:
        raise AssertionError("incompatible axes accepted")


def make(info, scale):
    return jnp.tile(info["x"] * scale, (2 ** info["count"], 1))


assert mixed.STATIC_FIELDS == ("info.count",)
assert not hasattr(mixed, "STATIC_INPUTS")
transition = mixed.bind(make=make).transition


def call(count, x):
    return transition(dict(count=count, x=x), 1., 2, 0, True, True, depth)


step = jax.jit(call, static_argnums=(0,))
for count, d in [(2, 2), (1, 3), (3, 1), (3, 4)]:
    x = jnp.arange(1, d + 1, dtype=float)
    actual, = step(count, x)
    np.testing.assert_array_equal(actual, np.tile(2 * x, (2 ** count, 1)))
try:
    jax.jit(call)(2, x)
except TypeError as exc:
    assert "info.count must be a static integer" in str(exc), exc
else:
    raise AssertionError("accepted a dynamic count")

for module, build in (
    (record, lambda i, s: dict(first=s, rest=dict(v=i["x"] * s))),
    (chol, lambda i, s: jnp.eye(i["x"].size)),
    (part, lambda i, s: dict(v=i["x"] * s, rest=dict(unknown=jnp.ones(1)))),
    (without, lambda i, s: dict(v=i["x"] * s, rest=dict(n=i["count"], plan=None))),
):
    step = jax.jit(module.bind(make=build).transition)
    for d in (1, 3):
        info = dict(count=2, x=jnp.ones(d))
        value, = step(info, 1., 2, 0, False, False, depth)
        jax.tree_util.tree_map(np.testing.assert_array_equal, value, build(info, 1.))
