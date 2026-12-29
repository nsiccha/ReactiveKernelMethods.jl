"""Bounded advances of the stateful quorum modules emitted by quorum_common.jl."""
import sys

sys.dont_write_bytecode = True

from pathlib import Path

import jax
from jax.experimental import checkify
import numpy as np

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True)
sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parents[1] / "python")]
import rkm_checks
import clock_count
import clock_count_checked
import copying
import independent
import reset_by
import short_step
import together
import together_checked
import writing

THRESHOLDS = np.array([10.0, 0.1, 25.0, 4.0, 10.0, 1.0])
VERDICT = np.array([0.0, np.nan, np.nan, np.nan])


def values(module, carry, name):
    return np.asarray(carry.states[0][module.QUANTITIES.index(name)])


def same(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(a, b, strict=True)


states = jax.vmap(lambda late: short_step.initialize(clock=0, steps=3, late=late, verdict=VERDICT))(
    np.array([True]))
start = short_step.begin_quorum(states, 1, THRESHOLDS)
after = jax.jit(short_step.advance_quorum)(start, 1)
np.testing.assert_array_equal(values(short_step, after, "clock"), [3])
np.testing.assert_array_equal(values(short_step, after, "late"), [False])

# One round changes the clocks to [-1, 1]. Only a selected negative count fails.
for module in (clock_count, clock_count_checked):
    checks = rkm_checks.Checks.of(module)
    begin = checks.compiled(module.begin_quorum)
    advance = checks.compiled(module.advance_quorum)

    def counted_step(clocks, flags):
        states = jax.vmap(lambda clock, late: module.initialize(clock=clock, steps=1, late=late, verdict=VERDICT))(
            np.array(clocks), np.array(flags))
        return jax.block_until_ready(advance(begin(states, 2, THRESHOLDS), 1))

    for clocks, flags in (([-2, 0], [False, True]), ([-2, 0], [False, False]), ([-1, 0], [False, True])):
        after = counted_step(clocks, flags)
        np.testing.assert_array_equal(values(module, after, "clock"), np.array(clocks) + 1)
        np.testing.assert_array_equal(values(module, after, "late"), [False, False])
    failure = checkify.JaxRuntimeError if module is clock_count_checked else jax.errors.JaxRuntimeError
    with np.testing.assert_raises_regex(failure, "repeat count must be"):
        counted_step([-2, 0], [True, False])
    print("quorum_stateful:", module.__name__, "passed")

# A write alone must keep a cache in the state. Only the first lane recomputes.
states = jax.vmap(lambda clock: writing.initialize(clock=clock, steps=1, verdict=VERDICT))(np.array([1, 2]))
after = jax.jit(writing.advance_quorum)(writing.begin_quorum(states, 2, THRESHOLDS), 1)
following = writing.QUANTITIES.index("#following")
np.testing.assert_array_equal(values(writing, after, "clock"), [2, 4])
np.testing.assert_array_equal(after.states[1][:, following], [False, True])
assert values(writing, after, "#following")[1] == 99
_, current = jax.vmap(writing.READERS[following])(after.states)
np.testing.assert_array_equal(current, [3, 99])

# Setting a literal zero keeps the scalar's width even with x64 enabled.
reset = reset_by.bind(shift=lambda level: level / 4)
states = jax.vmap(lambda late: reset.initialize(clock=0, steps=1, late=late, shared=True, level=np.float32(2),
    by=np.float32(1), verdict=VERDICT.astype(np.float32)))(np.array([False, True]))
after = jax.jit(reset.advance_quorum)(reset.begin_quorum(states, 2, THRESHOLDS.astype(np.float32)), 1)
np.testing.assert_array_equal(values(reset, after, "by"), np.array([1, 0], dtype=np.float32), strict=True)
print("quorum_stateful: write-only cache and Float32 reset passed")

# The round ticks once. Only the last two clocks have reached three, so the
# copy ticks those again. The last chain finishes and waits for a reference.
states = jax.vmap(lambda clock: copying.initialize(clock=clock, steps=1, verdict=VERDICT))(
    np.array([1, 2, 4]))
start = copying.begin_quorum(states, 3, THRESHOLDS)
after = jax.jit(copying.advance_quorum)(start, 1)
np.testing.assert_array_equal(values(copying, after, "clock"), [2, 4, 6])
np.testing.assert_array_equal(values(copying, after, "summary")[:, 0], [1, 1, 4])
np.testing.assert_array_equal(values(copying, after, "verdict")[:, 0], [0, 0, 1])
for name, valid in (("#late", [True, False, False]), ("#following", [False, False, False])):
    np.testing.assert_array_equal(after.states[1][:, copying.QUANTITIES.index(name)], valid)

for module in (independent, together, together_checked):
    assert module.BINDINGS == ("shift",)
    checks = rkm_checks.Checks.of(module)
    asked = []

    def shift(level):
        jax.debug.callback(asked.append, level)
        if module is together_checked:
            checkify.check(level > 0, "nonpositive level")
        return level / 4

    bound = module.bind(shift=shift)
    dtype = np.float32 if module is independent else np.float64
    steps = np.array([1, 3] if module is independent else [3, 3])
    begin = checks.compiled(bound.begin_quorum)
    one = checks.compiled(bound.round_quorum)
    judge = checks.compiled(bound.judge_quorum)
    advance = checks.compiled(bound.advance_quorum)

    def start(flags, levels):
        states = jax.vmap(lambda count, late, level: bound.initialize(
            clock=0, steps=count, late=late, shared=True, level=level, by=dtype(0), verdict=VERDICT.astype(dtype)
        ))(steps, np.array(flags), levels)
        return begin(states, 2, THRESHOLDS.astype(dtype))

    for flags in ([False, False], [False, True], [True, True]):
        levels = np.array([1.0, 2.0], dtype=dtype)
        initial = start(flags, levels)
        asked.clear()
        pending = jax.block_until_ready(one(initial))
        jax.effects_barrier()
        assert bool(asked) == any(flags)
        want = levels * (1 + steps * flags / 4)
        if module is not independent:
            want += want.max()
        assert values(module, pending, "level").dtype == dtype
        np.testing.assert_array_equal(values(module, pending, "level"), want)
        np.testing.assert_array_equal(values(module, pending, "late"), [False, False])
        np.testing.assert_array_equal(values(module, pending, "by"), np.where(flags, levels / 4, 0.0))

        # A pause before judgment must not repeat the step or the synchronization.
        same(one(pending), pending)
        same(advance(pending, 0), pending)
        same(advance(pending, 1), advance(initial, 2))
        same(advance(initial, 1), judge(pending))

    if module is together_checked:
        # The same failed check is ignored on an unselected chain and reported on a selected one.
        levels = np.array([-1.0, 2.0])
        jax.block_until_ready(one(start([False, True], levels)))
        try:
            one(start([True, False], levels))
        except checkify.JaxRuntimeError as error:
            assert "nonpositive level" in str(error)
        else:
            raise AssertionError("the requested step lost its check")
    print("quorum_stateful:", module.__name__, "passed")
