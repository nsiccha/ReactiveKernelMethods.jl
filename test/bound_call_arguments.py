"""Execute emitted bound calls against their mathematical Julia results."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import numpy as np

sys.path.insert(0, sys.argv[1])
jax.config.update("jax_enable_x64", True)

for name, binding, expected in (
    ("direct", lambda x: x * x, 72.25),
    ("ordered", lambda a, b, c, d, e: 100*a + 10*b + c + d + e, 888.0),
    ("nested", lambda a, b: a + b, 72.75),
    ("captured", lambda x: x * x, 110.25),
    ("pure", None, 72.25),
):
    module = importlib.import_module(name)
    bound = module if binding is None else module.bind(f=binding)
    actual = jax.jit(bound.transition)(np.float64(0.5), np.float64(8.0))
    np.testing.assert_array_equal(actual, (expected,))
