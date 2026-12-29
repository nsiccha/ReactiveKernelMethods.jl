import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
from same_shape import close

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])

for name, dtype in (("Float32", np.float32), ("Float64", np.float64)):
    module = import_module(f"factor_{name}")
    compiled = jax.jit(module.transition)
    directions = np.array([[1, 2, -3], [3, 0, 1]], dtype=dtype)
    replacement = np.array([0.25, -0.5], dtype=dtype)
    for m in ([[2, 0.375], [0.375, 1.25]], [[4, -0.5], [-0.5, 3]]):
        mass = np.array(m, dtype=dtype)
        inputs = dict(mass=mass, momentum=np.ones(2, dtype), directions=directions, replacement=replacement)
        factor, velocity, solutions, volume = compiled(*(jnp.asarray(inputs[n]) for n in module.INPUTS))
        assert factor.dtype == velocity.dtype == solutions.dtype == volume.dtype == dtype
        tolerance = 16 * np.finfo(dtype).eps
        for got, expected in ((factor, np.linalg.cholesky(mass)),
                              (velocity, np.linalg.solve(mass, replacement)),
                              (solutions, np.linalg.solve(mass, directions)),
                              (volume, np.linalg.slogdet(mass)[1])):
            close(got, expected, rtol=tolerance, atol=tolerance)
