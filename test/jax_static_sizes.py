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

# Entry inputs declared data: `prepare_data` takes them once per run, and the
# sizes they set are static to jax.jit; new values trace again.
data = importlib.import_module("data_sizes")
assert data.INPUTS == ("X0",) and data.DATA == ("k",), (data.INPUTS, data.DATA)
step = jax.jit(data.transition)
(O,) = step(np.zeros((3, 4)), **data.prepare_data(2))
np.testing.assert_array_equal(O, np.zeros(5))
(O,) = step(np.zeros((3, 4)), **data.prepare_data(4))
np.testing.assert_array_equal(O, np.zeros(7))

fixed = importlib.import_module("fixed_sizes")
assert fixed.INPUTS == ("X0", "scale") and fixed.DATA == ("k", "cfg"), (fixed.INPUTS, fixed.DATA)
assert fixed.OUTPUTS == ("O", "W", "V", "U"), fixed.OUTPUTS
step = jax.jit(fixed.transition)
for k, cfg in ((2, {"n": 3, "modes": [2, 3]}), (1, {"n": 2, "modes": np.array([2, 2])})):
    O, W, V, U = step(np.zeros((3, 4)), np.float64(1.5), **fixed.prepare_data(k, cfg))
    np.testing.assert_array_equal(O, np.zeros(k + 3))
    np.testing.assert_array_equal(W, np.zeros((cfg["n"], 3)))
    np.testing.assert_array_equal(V, np.full(int(np.prod(cfg["modes"])), 1.5))
    np.testing.assert_array_equal(U, np.full(2 * cfg["n"], float(k)))

aliased = importlib.import_module("aliased_sizes")
assert aliased.INPUTS == ("X0",) and aliased.DATA == ("k", "cfg"), (aliased.INPUTS, aliased.DATA)
step = jax.jit(aliased.transition)
for k, n in ((2, 3), (1, 2)):
    (U,) = step(np.zeros((3, 4)), **aliased.prepare_data(k, {"n": n, "modes": [2, 3]}))
    np.testing.assert_array_equal(U, np.zeros(k + n))

# A size written again by the same recipe is static too.
X1 = np.arange(1.0, 13.0).reshape((4, 3)).T
repeated = importlib.import_module("repeated_sizes")
A, col = jax.jit(repeated.transition)(X1, np.float64(1.5))
np.testing.assert_array_equal(A, np.full(3, 1.5))
np.testing.assert_array_equal(col, [4.0, 5.0, 6.0])
repeated = importlib.import_module("repeated_data_sizes")
assert repeated.INPUTS == ("X0",) and repeated.DATA == ("scale",), (repeated.INPUTS, repeated.DATA)
A, col = jax.jit(repeated.transition)(X1, **repeated.prepare_data(np.float64(1.5)))
np.testing.assert_array_equal(A, np.full(3, 1.5))
np.testing.assert_array_equal(col, [4.0, 5.0, 6.0])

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
