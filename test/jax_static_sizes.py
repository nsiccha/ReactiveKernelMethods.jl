"""Trace the emitted static sizes under jax.jit: a traced size would fail."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import numpy as np

sys.path.insert(0, sys.argv[1])
jax.config.update("jax_enable_x64", True)

module = importlib.import_module("static_sizes")
assert module.INPUTS == ("X0", "scale", "pool"), module.INPUTS
assert module.OUTPUTS == ("O", "W", "v", "ones_d"), module.OUTPUTS
O, W, v, ones_d = jax.jit(module.transition)(np.zeros((3, 4)), np.float64(1.5), np.zeros(5))
np.testing.assert_array_equal(O, np.full((6, 4), 1.5))
np.testing.assert_array_equal(W, np.zeros((11, 5)))
np.testing.assert_array_equal(v, np.zeros(4))
np.testing.assert_array_equal(ones_d, np.ones(3))

# Literal sizes, also read by a bound kernel with Int64 arguments: two
# different literals stay two values.
literal = importlib.import_module("literal_sizes")
assert literal.INPUTS == ("X0", "seed"), literal.INPUTS
assert literal.OUTPUTS == ("L", "T"), literal.OUTPUTS
L, T = jax.jit(literal.transition)(np.zeros((3, 4)), np.int64(7))
np.testing.assert_array_equal(L, np.zeros((3, 2)))
np.testing.assert_array_equal(T, np.full((9, 2), 7.0))
