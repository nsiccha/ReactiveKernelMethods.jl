"""Trace the emitted static sizes under jax.jit: a traced size would fail."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
from collections import namedtuple

import jax
import numpy as np
from same_shape import equal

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

# Records carry fixed sizes together with changing state. Reusing the
# preparation must use each call's state, while a record made before a state
# update must retain the old value, also inside a loop and through aliases.
mixed = importlib.import_module("mixed_sizes")
mixed_loop = importlib.import_module("mixed_loop_sizes")
mixed_branch = importlib.import_module("mixed_branch_sizes")
for module in (mixed, mixed_loop, mixed_branch):
    assert module.DATA == ("cfg",) and "scale" in module.INPUTS, (module.DATA, module.INPUTS)
    step = jax.jit(module.transition)
    def arguments(scale):
        values = {"X0": np.zeros((3, 4)), "scale": scale}
        return tuple(values[name] for name in module.INPUTS)
    for n in (3, 5):
        prepared = module.prepare_data({"n": n, "modes": [2, 3]})
        for scale in (1.5, 4.0, -2.0):
            result = step(*arguments(np.float64(scale)), **prepared)
            if module is mixed:
                A, B, C, D, control = result
                for value in (A, B, C):
                    np.testing.assert_array_equal(value, np.full(n, scale + 1))
                np.testing.assert_array_equal(D, np.full(n, scale + 13))
                equal(control, scale + 13)
            elif module is mixed_loop:
                total, control = result
                np.testing.assert_array_equal(total, np.full(n, 3 * scale + 3))
                equal(control, scale + 3)
            else:
                A, B, control = result
                offset = 1 if scale > 0 else -1
                np.testing.assert_array_equal(A, np.full(n, scale + offset))
                np.testing.assert_array_equal(B, np.full(n, scale + offset))
                equal(control, scale + 101 * offset)
        batch = jax.jit(jax.vmap(lambda scale: module.transition(*arguments(scale), **prepared)))
        result = batch(np.array([1.5, 4.0, -2.0]))
        expected = np.array([1.5, 4.0, -2.0])
        if module is mixed:
            expected = expected + 1
        elif module is mixed_loop:
            expected = 3 * expected + 3
        else:
            expected = expected + np.where(expected > 0, 1, -1)
        np.testing.assert_array_equal(result[0], np.repeat(expected[:, None], n, axis=1))

# A single method result can bundle several RK output ports.
bundled = importlib.import_module("bundled_branch_sizes")
for scale in (1.5, -2.0):
    values = {"X0": np.zeros((3, 4)), "scale": np.float64(scale)}
    (pair,) = jax.jit(bundled.transition)(*(values[name] for name in bundled.INPUTS), **bundled.prepare_data(3))
    np.testing.assert_array_equal(pair[0], np.full(3, scale))
    np.testing.assert_array_equal(pair[1], np.full(3, 2 * scale))

# A record of data that a call reads beside the state. Every form that a cast leaves as it is runs.
def refused(words, prepare, table):
    try:
        prepare(table)
    except ValueError as error:
        assert words in str(error), str(error)
    else:
        raise AssertionError(f"no refusal of {table}, which should say: {words}")


def total(module, table):
    values = {"X0": np.zeros((3, 4)), "scale": np.float64(1.5)}
    (result,) = jax.jit(module.transition)(*(values[name] for name in module.INPUTS), **module.prepare_data(table))
    return float(result)


counted = importlib.import_module("counted_data")
assert counted.DATA == ("table",), counted.DATA
table = {"counts": [1, 2, 3], "weights": [0.5, 1.0, 1.5]}
for same in (table, dict(reversed(table.items())), tuple(table.values()),
             {**table, "counts": [1.0, 2.0, 3.0]}, {**table, "counts": np.array([1, 2, 3], dtype=np.uint8)},
             {**table, "weights": np.array([0.5, 1.0, 1.5], dtype=np.float32)}, table.values(), iter(table.values())):
    assert total(counted, same) == 16.0, same
assert total(counted, {**table, "weights": [1, 1, 1]}) == 15.0
assert total(counted, {**table, "counts": [3000000000, 0, 0]}) == 6000000000.0
for counts, words in (([1.5, 2, 3], "`table.counts` holds 1.5, which int64 does not hold"),
                      ([1, np.nan, 3], "`table.counts` holds nan, which int64 does not hold"),
                      (np.array([1, 2, 2**63], dtype=np.uint64),
                       "`table.counts` holds 9223372036854775808, which int64 does not hold")):
    refused(words, counted.prepare_data, {**table, "counts": counts})
    # The entries of a record by their places, whatever gives them.
    refused(words, counted.prepare_data, {**table, "counts": counts}.values())
refused("`k` holds 1.5, which int64 does not hold", data.prepare_data, 1.5)
refused("`cfg.modes` holds 2.5, which int64 does not hold", lambda cfg: fixed.prepare_data(2, cfg),
        {"n": 3, "modes": [2.5, 3]})
(O,) = data.transition(np.zeros((3, 4)), **data.prepare_data(2.0))
np.testing.assert_array_equal(O, np.zeros(5))
# ReactiveKernels' cast reads the entries of a record by name since its 0.2.296 and refuses a name it does not know.
refused("expected the fields (counts, weights); unknown: label", counted.prepare_data, {**table, "label": "unused"})
refused("expected the fields (counts, weights); missing: weights", counted.prepare_data, {"counts": [1, 2, 3]})
# The kernel that reads `counts` calls it `weights`. The caller is told of `counts`.
renamed = importlib.import_module("renamed_data")
assert renamed.DATA == ("counts",), renamed.DATA
assert total(renamed, [1, 2]) == total(renamed, [1.0, 2.0]) == 4.5
refused("`counts` holds 1.5, which int64 does not hold", renamed.prepare_data, [1.5, 2])
# Rows that can be read only once: the check hands on what it read.
rowed = importlib.import_module("rowed_data")
rows = [[1, 2], [3]]
assert total(rowed, rows) == total(rowed, (row for row in rows)) == total(rowed, map(tuple, rows)) == 3.0
refused("`rows[1]` holds 2.5, which int64 does not hold", rowed.prepare_data, iter([[1], [2.5]]))
# 1.5 is refused for every integer scalar, as ReactiveKernels refuses it for every one that a kernel declares. Up to
# 0.1.96 a module made 1 of it in `k` above, which sets a size, and in `shift`, which the transition is handed. It read
# 1.5 in `step`, with which `prepare_data` computes, and in `moves.by`, an entry of a record.
shifted = importlib.import_module("shifted_data")
assert shifted.DATA == ("shift", "step", "moves"), shifted.DATA
right = {"shift": 1, "step": 2, "moves": {"by": 3}}
for same in (right, {"shift": 1.0, "step": np.float64(2.0), "moves": {"by": 3.0}}):
    values = {"X0": np.zeros((3, 4)), "scale": np.float64(1.5)}
    results = jax.jit(shifted.transition)(*(values[name] for name in shifted.INPUTS), **shifted.prepare_data(**same))
    equal(results, (2.5, 6.0, 4.5), err_msg=str(same))
instead = " holds 1.5, which int64 does not hold. Give integers there, or declare the entry with floating-point numbers"
for name, entry, value in (("shift", "`shift`", 1.5), ("step", "`step`", 1.5), ("moves", "`moves.by`", {"by": 1.5})):
    refused(entry + instead, lambda other: shifted.prepare_data(**{**right, **other}), {name: value})
# By their places, the two entries would be taken for one another.
refused("`table` has the fields (weights, counts), and (counts, weights)", counted.prepare_data,
        namedtuple("Table", "weights counts")(table["weights"], table["counts"]))

# Without its 64-bit mode JAX would hold an integer of 64 bits in 32, as another number.
counted_single = importlib.import_module("counted_single")
jax.config.update("jax_enable_x64", False)
try:
    assert total(counted_single, table) == 16.0
    refused("holds 3000000000, which int32 does not hold. Without its 64-bit mode", counted_single.prepare_data,
            {**table, "counts": [3000000000, 0, 0]})
    # A finite number stays finite. One that is too small for the precision is zero there, as the tail of a table is.
    refused("`table.weights` holds 1e+300, which float32 does not hold. This module holds float64 values as",
            counted_single.prepare_data, {**table, "weights": [0.5, 1e300, 1.5]})
    assert total(counted_single, {**table, "weights": [0.5, np.exp(-15.0**2 / 2), 1.5]}) == 14.0
finally:
    jax.config.update("jax_enable_x64", True)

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
