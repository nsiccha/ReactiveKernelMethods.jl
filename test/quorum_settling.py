"""When `settle_quorums` judges a fit and when it freezes one, on a host admission rule,
which admission device a process is refused for, and which compiler options a
dense bundle's admission gets on a device.

Usage: PYTHONPATH=python python test/quorum_settling.py (`test/quorum.jl` runs it)
"""
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

sys.dont_write_bytecode = True
import jax
import numpy as np

from rkm_jax import compiler_options
from rkm_lanes import Commits, admission_device, admission_options, settle_quorums

WAITING, ADMITTED, UNFINISHED = 0, 2, 7


def admit(summaries, verdicts, settle, thresholds):
    """Admit chains in phase 4. A settling pass also closes the ones still running."""
    phase = np.asarray(summaries)[..., 0]
    result = np.array(verdicts)
    waiting = result[..., 0] == WAITING
    result[..., 0] = np.where(waiting & (phase == 4), ADMITTED, result[..., 0])
    if settle:
        result[..., 0] = np.where(result[..., 0] == WAITING, UNFINISHED, result[..., 0])
    return result, np.sum(result[..., 0] == ADMITTED, axis=1), np.any(phase < 4, axis=1)


class SettlingTest(unittest.TestCase):
    executables = SimpleNamespace(admit=admit)
    bundle = SimpleNamespace(min_completed=2, thresholds=np.zeros(6))

    def settle(self, phases, verdicts, settled):
        summaries = np.asarray(phases, dtype=float)[..., None]
        return settle_quorums(self.executables, self.bundle, summaries, verdicts, settled)

    def test_a_fit_settles_on_its_quorum_or_when_no_chain_runs(self):
        settled = np.zeros(3, dtype=bool)
        # Fit 0 reaches its quorum, fit 1 is still short, fit 2 has stopped short.
        verdicts = self.settle([[4, 4, 1], [4, 1, 1], [4, 5, 5]], np.zeros((3, 3, 1)), settled)
        np.testing.assert_array_equal(settled, [True, False, True])
        np.testing.assert_array_equal(verdicts[..., 0], [[ADMITTED, ADMITTED, UNFINISHED],
                                                         [ADMITTED, WAITING, WAITING],
                                                         [ADMITTED, UNFINISHED, UNFINISHED]])
        # A settled fit keeps its verdicts, whatever its chains report later.
        final = self.settle([[4, 4, 4], [4, 4, 1], [4, 4, 4]], verdicts, settled)
        np.testing.assert_array_equal(final[[0, 2]], verdicts[[0, 2]])
        np.testing.assert_array_equal(final[1, :, 0], [ADMITTED, ADMITTED, UNFINISHED])
        self.assertTrue(settled.all())


class AdmissionDeviceTest(unittest.TestCase):
    def test_a_platform_this_jax_lacks_is_refused_with_both_remedies(self):
        self.assertIsNone(admission_device(None))
        self.assertEqual(admission_device("cpu"), "cpu")
        with self.assertRaises(RuntimeError) as refused:
            admission_device("no-such-platform")
        message = str(refused.exception)
        # JAX's own error lists the platforms the process has.
        self.assertIn(str(refused.exception.__cause__), message)
        for part in ("ADMISSION_DEVICE = 'no-such-platform'", "Add 'no-such-platform' to JAX_PLATFORMS",
                     "rkm_lanes.ADMISSION_DEVICE = None"):
            self.assertIn(part, message)

    def test_a_dense_admission_gets_the_options_of_its_devices_platform(self):
        # The CPU has none, and None is JAX's default device.
        self.assertEqual(admission_options("cpu"), {})
        self.assertEqual(admission_options(None), compiler_options())
        # A card reports the platform "gpu" under either of its names (the
        # stack's run prints it on one). No card is needed here: a stand-in
        # for `jax.devices` reports it. Read from the name, "cuda" got none.
        determinism = compiler_options("gpu")
        self.assertTrue(determinism)
        with mock.patch.object(jax, "devices", lambda name=None: [SimpleNamespace(platform="gpu")]):
            for name in ("cuda", "gpu"):
                self.assertEqual(admission_options(name), determinism)


class CommitsTest(unittest.TestCase):
    def test_commits_are_forced_or_spaced_by_their_cost(self):
        records, timing = [], dict(checkpoint=0.0)
        commit = Commits(records.append, lambda n: n, timing)
        commit(1, force=True)
        self.assertGreater(timing["checkpoint"], 0)
        commit.cost = 1e6
        commit(2)
        commit.cost = 0.0
        commit(3)
        self.assertEqual(records, [1, 3])
        Commits(None, self.fail, timing)(4, force=True)


if __name__ == "__main__":
    unittest.main()
