"""Host-only trace-reader regressions; no model export or JAX execution needed.

Run with: kb-jax-python -B test/trace.py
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
from rkm_trace import posterior_blocks, retained_trace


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


if __name__ == "__main__":
    unittest.main()
