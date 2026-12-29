"""Run the emitted drivers of quorum_common.jl whose method has a step between rounds.

A batch computes the step only in a round after which one of its chains asks for it, and every value is that of the
rule for each chain by itself: on one device, and for one batch split across four.
"""
import os
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True
# Four devices of the CPU, before JAX starts.
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"

import importlib
from pathlib import Path

import jax

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parent.parent / "python")]
import rkm_checks

THRESHOLDS = np.array([10.0, 0.1, 25.0, 4.0, 10.0, 1.0])  # `CHAIN_VERDICT_DEFAULTS`
CHAINS, STEPS = 4, 3
FLAGS = {"none": [0, 0, 0, 0], "one, of the last chain": [0, 0, 0, 1], "two": [1, 0, 1, 0], "all": [1, 1, 1, 1]}


def shift(level):
    # Exact in floating point, so that no compiler's rounding enters a comparison of bits.
    return level / 4


def batch(module, flags):
    start = lambda clock, late, level: module.initialize(
        clock=clock, steps=STEPS, late=late, level=level, verdict=np.array([0.0, np.nan, np.nan, np.nan]))
    return jax.vmap(start)(np.arange(CHAINS), np.array(flags, dtype=bool), 0.25 + 0.5 * np.arange(CHAINS))


def each_chain(module, checks):
    """The rule for each chain by itself, which computes the step in every chain and selects."""
    at = module.QUANTITIES.index("steps")

    def rounds(states):
        steps = states[0][at][0]

        def one(state):
            state = module.run(module.WRITERS[at](state, steps))
            return jax.lax.cond(state[0][module.BETWEEN_WHEN], module.between, lambda s: s, state)
        return checks.lanes(one)(states)
    return checks.compiled(rounds)


def assert_same_bits(got, want):
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (a, b)


for name in ("moving", "moving_plain", "moving_checked"):
    module = importlib.import_module(name)
    checks = rkm_checks.Checks.of(module)
    asked = []

    def counted(level):
        jax.debug.callback(asked.append, level)
        return shift(level)

    bound, counting = module.bind(shift=shift), module.bind(shift=counted)
    level, late = (module.QUANTITIES.index(n) for n in ("level", "late"))
    begin, advance = checks.compiled(bound.begin_quorum), checks.compiled(bound.round_quorum)
    count, by_chain = checks.compiled(counting.round_quorum), each_chain(bound, checks)
    across = NamedSharding(Mesh(np.array(jax.devices()[:CHAINS]), ("chains",)), PartitionSpec("chains"))
    for said, flags in FLAGS.items():
        states = batch(module, flags)
        after = advance(begin(states, CHAINS, THRESHOLDS))
        judged = begin(states, CHAINS, THRESHOLDS).states
        assert_same_bits(after.states, by_chain(judged))
        flags = np.array(flags, dtype=bool)
        moved = np.asarray(after.states[0][level]) != np.asarray(states[0][level])
        np.testing.assert_array_equal(moved, flags, err_msg=said)
        assert not np.any(np.asarray(after.states[0][late])), said
        # The work: nothing where no chain asks, and the step of every chain where one does.
        asked.clear()
        jax.block_until_ready(count(begin(states, CHAINS, THRESHOLDS)))
        jax.effects_barrier()
        assert len(asked) == (CHAINS if flags.any() else 0), (said, len(asked))
        # One batch, a chain on each device: every device takes the branch that the flag of any chain asks for.
        split = begin(jax.tree.map(lambda x: jax.device_put(x, across), states), CHAINS, THRESHOLDS)
        assert split.states[0][level].sharding.is_equivalent_to(across, 1), split.states[0][level].sharding
        assert_same_bits(advance(split).states, after.states)
        # A round that waits for its judgment is not run again, whatever the flags say.
        pending = after._replace(states=states)
        assert_same_bits(advance(pending), pending)
    print("quorum_between:", name, "takes the step in a round after which a chain asks for it, and in no other")
