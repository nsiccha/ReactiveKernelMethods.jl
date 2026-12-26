"""Host-only trace-reader regressions; no model export or JAX execution needed.

Run with: python3 -B test/trace.py
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_storage import Store
from rkm_trace import TraceIndex, posterior_blocks, restore_history, retained_trace


class PosteriorBlocksTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Store(temporary.name)
        self.outcomes = [
            dict(status="admitted", restarts=1, retained_draws=4),
            dict(status="stuck_divergence", restarts=0, retained_draws=4),
            dict(chain=3, started=False, status="not_started"),
        ]

    def block(self, start, epoch):
        return dict(draws=np.arange(12.0).reshape(3, 2, 2) + start,
                    log_density=np.zeros((3, 2)), count=[2, 2, 0],
                    start=[start, start, 0], epoch=[epoch, 0, 0])

    def test_resume_keeps_the_checkpoint_independent(self):
        first, second = [self.store.write_arrays(self.block(start, 1)) for start in (0, 2)]
        saved = dict(traces={"a": [first, second], "b": [first]},
                     reports={"a": self.outcomes, "b": [dict(row, retained_draws=2) for row in self.outcomes]},
                     timing={"checkpoint": 3.0})
        # The run's order can differ from the key order of the saved JSON.
        indices = [TraceIndex(3), TraceIndex(3)]
        timing = {"checkpoint": 0.5}
        traces, reports = restore_history(saved, self.store, ["b", "a"], indices, timing)
        self.assertEqual(timing["checkpoint"], 3.5)
        indices[1].check(0, 1, 4)
        indices[0].append(self.store.read_arrays(second))
        indices[0].check(0, 1, 4)
        traces["b"].append(second)
        reports["b"][0].update(retained_draws=4)
        self.assertEqual(saved["traces"]["b"], [first])
        self.assertEqual(saved["reports"]["b"][0]["retained_draws"], 2)

    def test_excluded_reader_skips_unstarted_chains(self):
        # Lane quorums can settle before the third chain starts. Its sparse
        # trace row is empty and its outcome has no restart count.
        first, second = self.block(0, 1), self.block(2, 1)
        fit = dict(outcomes=self.outcomes,
                   traces=[self.store.write_arrays(b) for b in (first, second)])
        admitted = list(posterior_blocks(self.store, fit))
        self.assertEqual([c for c, _ in admitted], [0, 0])
        all_chains = list(posterior_blocks(self.store, fit, include_excluded=True))
        self.assertEqual([c for c, _ in all_chains], [0, 1, 0, 1])
        for (_, actual), (block, chain) in zip(all_chains, [(first, 0), (first, 1), (second, 0), (second, 1)]):
            np.testing.assert_array_equal(actual, block["draws"][chain].T)
        retained, _, _ = retained_trace(self.store, "fit", fit)
        np.testing.assert_array_equal(retained["draws"], np.concatenate([part for _, part in admitted]))

    def test_empty_and_previous_epochs_do_not_yield(self):
        old = self.block(0, 0)
        old["count"] = [2, 0, 0]
        empty = self.block(0, 1)
        empty["count"] = [0, 0, 0]
        fit = dict(outcomes=self.outcomes,
                   traces=[self.store.write_arrays(b) for b in (old, empty)])
        self.assertEqual(list(posterior_blocks(self.store, fit, include_excluded=True)), [])

    def test_recorded_chain_still_requires_epoch_metadata(self):
        # Do not silently hide malformed metadata for a row that has draws.
        self.outcomes[1].pop("restarts")
        fit = dict(outcomes=self.outcomes, traces=[self.store.write_arrays(self.block(0, 1))])
        with self.assertRaisesRegex(KeyError, "restarts"):
            list(posterior_blocks(self.store, fit, include_excluded=True))


class TraceIndexTest(unittest.TestCase):
    def block(self, count, start, epoch):
        return dict(draws=np.zeros((2, 3, 4)), count=count, start=start, epoch=epoch)

    def test_blocks_continue_each_other(self):
        index = TraceIndex(2)
        index.append(self.block([4, 0], [0, 0], [0, 0]))
        index.append(self.block([3, 2], [4, 0], [0, 1]))
        self.assertEqual(index.chains, [{0: 7}, {1: 2}])
        # A repeated block, a gap and a block wider than its buffer are refused.
        for block in (self.block([3, 0], [4, 0], [0, 0]), self.block([1, 0], [9, 0], [0, 0])):
            with self.assertRaisesRegex(ValueError, "non-contiguous or duplicate"):
                index.append(block)
        with self.assertRaisesRegex(ValueError, "invalid trace offsets"):
            index.append(self.block([5, 0], [7, 0], [0, 0]))

    def test_a_carry_must_hold_what_was_committed(self):
        index = TraceIndex(2)
        index.append(self.block([4, 2], [0, 0], [0, 1]))
        index.check(0, 0, 4)
        index.check(1, 1, 2)
        # A chain without draws in its current epoch has nothing to compare.
        index.check(0, 1, 0)
        # Another count, another epoch, and an epoch nothing was committed for.
        for chain, epoch, count in ((0, 0, 5), (1, 0, 2), (0, 3, 1)):
            with self.assertRaisesRegex(ValueError, "does not match the carry's current epoch"):
                index.check(chain, epoch, count)


if __name__ == "__main__":
    unittest.main()
