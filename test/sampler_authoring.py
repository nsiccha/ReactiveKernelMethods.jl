"""Execute the two public authoring examples with different positions and trip counts."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, sys.argv[1])
jax.config.update("jax_enable_x64", True)


def leapfrog(q, p, dt, n):
    for _ in range(n):
        p = p - dt * q / 2
        q = q + dt * p
        p = p - dt * q / 2
    return q, p


for dtype in (np.float32, np.float64):
    suffix = "Float32" if dtype is np.float32 else "Float64"
    keyword = importlib.import_module(f"keyword_{suffix}")
    local = importlib.import_module(f"local_{suffix}")
    array = importlib.import_module(f"array_{suffix}")
    assert keyword.INPUTS == ("step", "tries", "limit")
    assert keyword.OUTPUTS == ("tries", "step")
    assert local.INPUTS == ("step", "limit")
    assert local.OUTPUTS == ("accepted", "tries", "step")
    assert array.INPUTS == ("step", "offsets")
    assert array.OUTPUTS == ("shifted",)
    for n in (0, 3):
        count, step = jax.jit(keyword.transition)(dtype(1), np.int64(9), np.int64(n))
        assert count == n and step == dtype(2.0**-n) and step.dtype == dtype
        accepted, count, step = jax.jit(local.transition)(dtype(1), np.int64(n))
        assert accepted and count == n and step == dtype(2.0**-n)
    accepted, counts_out, steps_out = jax.jit(jax.vmap(local.transition))(
        np.array([1, 2], dtype), np.array([0, 3], np.int64))
    np.testing.assert_array_equal(accepted, [True, True])
    np.testing.assert_array_equal(counts_out, [0, 3])
    np.testing.assert_array_equal(steps_out, [1, 0.25])
    (shifted,) = jax.jit(array.transition)(dtype(1), np.array([2, 4], dtype))
    np.testing.assert_array_equal(shifted, [3, 5])
    pure = importlib.import_module(f"trajectory_{suffix}")
    opaque = importlib.import_module(f"forced_{suffix}")
    assert pure.INPUTS == ("q", "p", "dt", "steps")
    assert opaque.INPUTS == ("x", "v", "dt")
    dt = dtype(0.125)
    q = np.array([[0.25, -0.5], [0.5, 0.75]], dtype)
    p = np.array([[1, 0], [-1, 0.25]], dtype)
    counts = np.array([0, 3], np.int32)
    actual = jax.jit(jax.vmap(pure.transition, in_axes=(0, 0, None, 0)))(q, p, dt, counts)
    ref = [leapfrog(x, v, dt, n) for x, v, n in zip(q, p, counts, strict=True)]
    for i, (x, v) in enumerate(ref):
        for a, e in zip(actual, (x, v, (x @ x + v @ v) / 2), strict=True):
            assert a.dtype == dtype
            np.testing.assert_allclose(a[i], e, rtol=1e-6 if dtype is np.float32 else 1e-14)
    seen = []
    def force(x):
        jax.debug.callback(lambda a: seen.append(np.asarray(a).copy()), x)
        return -x
    step = jax.jit(opaque.bind(target_force=force).transition)
    result = step(jnp.asarray(q[0]), jnp.asarray(p[0]), dt)
    jax.block_until_ready(result)
    jax.effects_barrier()
    assert len(seen) == 2
    for a, e in zip(result, leapfrog(q[0], p[0], dt, 1), strict=True):
        np.testing.assert_array_equal(a, e)

    joint = importlib.import_module(f"joint_{suffix}")
    seen.clear()
    def value_force(x):
        return jnp.vdot(x, x) / 2, force(x)
    step = jax.jit(joint.bind(joint=value_force).transition)
    actual = step(jnp.array([0.5], dtype), jnp.array([1], dtype), dtype(0.5))
    jax.block_until_ready(actual)
    jax.effects_barrier()
    assert len(seen) == 2
    for field, expected in zip(actual, ([0.875], [0.3125], 0.875**2 / 2), strict=True):
        np.testing.assert_array_equal(field, expected)
