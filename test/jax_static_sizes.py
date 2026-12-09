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

# The segment's variates bound in a closed method: directions and both uniform
# tapes are those of nuts_variates exactly, the normals to rounding, and a
# failed argument check raises when the program runs.
draw = importlib.import_module("variates_draw")
expected = importlib.import_module("variates_expected")
assert draw.INPUTS == ("X0", "seed", "t"), draw.INPUTS
assert draw.OUTPUTS == ("normals", "directions", "leaves", "doublings"), draw.OUTPUTS
step = jax.jit(draw.transition)
for (seed, t), tapes in zip(expected.DRAWS, expected.TAPES):
    normals, directions, leaves, doublings = step(np.zeros((3, 4)), np.int64(seed), np.int64(t))
    want = [np.asarray(w) for w in tapes]
    assert np.shape(normals) == (3, 2) and np.shape(leaves) == (7, 2), (np.shape(normals), np.shape(leaves))
    np.testing.assert_allclose(normals, want[0], rtol=1e-15, atol=1e-15)
    np.testing.assert_array_equal(directions, want[1])
    assert np.asarray(directions).dtype == np.bool_
    np.testing.assert_array_equal(leaves, want[2])
    np.testing.assert_array_equal(doublings, want[3])
try:
    jax.block_until_ready(step(np.zeros((3, 4)), np.int64(7), np.int64(-1)))
except Exception as error:
    assert "first_transition must be nonnegative" in str(error), str(error)
else:
    raise AssertionError("a negative transition number did not raise")
