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
STEPS = 3
FLAGS = {"no chain": [0, 0, 0, 0], "the last chain": [0, 0, 0, 1], "two chains": [1, 0, 1, 0],
         "every chain": [1, 1, 1, 1], "no chain of a batch of one": [0], "the chain of a batch of one": [1]}


def shift(level):
    # Exact in floating point, so that no compiler's rounding enters a comparison of bits.
    return level / 4


def batch(module, flags):
    start = lambda clock, late, level: module.initialize(
        clock=clock, steps=STEPS, late=late, shared=True, level=level, verdict=np.array([0.0, np.nan, np.nan, np.nan]))
    chains = np.arange(len(flags))
    return jax.vmap(start)(chains, np.array(flags, dtype=bool), 0.25 + 0.5 * chains)


def each_chain(module, checks):
    """The rule for each chain by itself, which computes the step in every chain and selects, and then the
    synchronization of the batch."""
    at = module.QUANTITIES.index("steps")

    def rounds(states):
        steps = states[0][at][0]

        def one(state):
            state = module.run(module.WRITERS[at](state, steps))
            return jax.lax.cond(state[0][module.BETWEEN_WHEN], module.between, lambda s: s, state)
        states = checks.lanes(one)(states)
        if not hasattr(module, "SYNC_WHEN"):
            return states
        return jax.lax.cond(jnp.all(states[0][module.SYNC_WHEN]), module.synchronize, lambda s: s, states)
    return checks.compiled(rounds)


def assert_same_bits(got, want):
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (a, b)


# JAX's checkify refuses a mapped loop that can run longer in one chain than in another. So that the module of that
# mode compiles shows that the loops of the round and of the step have one count for the batch.
for name in ("moving", "moving_plain", "moving_checked", "moving_synchronized"):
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
    for said, flags in FLAGS.items():
        chains, states = len(flags), batch(module, flags)
        flags = np.array(flags, dtype=bool)
        carry = begin(states, chains, THRESHOLDS)
        after = advance(carry)
        assert_same_bits(after.states, by_chain(carry.states))
        # The chains that ask for the step have its result and the others their own level, and what the
        # synchronization gathers comes after both.
        want = np.asarray(states[0][level]) * (1 + flags * STEPS / 4)
        if name == "moving_synchronized":
            want = want + want.max()
        np.testing.assert_array_equal(np.asarray(after.states[0][level]), want, err_msg=said)
        assert not np.any(np.asarray(after.states[0][late])), said
        # The work: nothing where no chain asks, and the step of every chain where one does.
        asked.clear()
        jax.block_until_ready(count(carry))
        jax.effects_barrier()
        assert len(asked) == (chains if flags.any() else 0), (said, len(asked))
        # One batch with a chain on each device: every device takes the branch that the flag of any chain asks for.
        across = NamedSharding(Mesh(np.array(jax.devices()[:chains]), ("chains",)), PartitionSpec("chains"))
        split = begin(jax.tree.map(lambda x: jax.device_put(x, across), states), chains, THRESHOLDS)
        assert split.states[0][level].sharding.is_equivalent_to(across, 1), split.states[0][level].sharding
        assert_same_bits(advance(split), after)
        # A round that waits for its judgment is not run again, nor is a finished quorum, whatever the flags say.
        for stopped in (after._replace(states=states),
                        carry._replace(states=states, finished=jnp.asarray(True))):
            assert_same_bits(advance(stopped), stopped)
    print("quorum_between:", name, "takes the step in a round after which a chain asks for it, and in no other")
