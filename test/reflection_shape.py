"""Check directional estimates and the restart bound in one JAX batch."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])
import probe


def check(d):
    a = np.ones((5, d))
    b = a * np.arange(1., d + 1)**2
    b[1] = 0
    b[3] = 4
    start = a + np.arange(d) / d
    start[2] = np.eye(1, d)[0]
    tol = np.full(5, 1e-8)
    if d > 1:
        tol[4] = 0
    batch = jax.jit(jax.vmap(probe.kernel))
    f, ok, g, reverse_ok, evidence = batch(a, b, np.zeros((5, d, 1)), start, tol)
    success = [True, False, True, True, d == 1]
    np.testing.assert_array_equal(ok, success)
    np.testing.assert_array_equal(reverse_ok, success)
    last = 1 if d == 1 else np.nan
    # LOBPCG can pick a different direction from Lanczos after the start
    # has missed the top eigenvector. The result must still be a lower
    # eigenvalue and both residual checks must have passed.
    missed = float(f[2])
    assert np.isclose(missed, b[2, :max(1, d - 1)]).any()
    np.testing.assert_allclose(f, [d**2, np.nan, missed, 4., last], equal_nan=True)
    np.testing.assert_allclose(g, [1., np.nan, 1., 0.25, last], equal_nan=True)
    np.testing.assert_allclose(evidence, [d, 1., np.sqrt(missed), 1., 1.])


check(1)
check(6)
