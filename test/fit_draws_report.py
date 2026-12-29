"""What `admitted_draws` says of a fit's report, on written draws. No model fits, exports or GPU work.

Run with: python3 -B test/fit_draws_report.py
test/gpu_diagnostics.jl runs these tests too, and reads the same fits through Julia's GPU sampler.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_fits import admitted_draws, finalize_fit_diagnostics, fit_ledger
from rkm_storage import Store, canonical, digest

CHAINS, DRAWS = 4, 400


def fits():
    """The draws (chains × coordinates × draws) and the chains' statuses of each fit."""
    rng = np.random.default_rng(1)
    good, apart, left_out, stuck = rng.standard_normal((4, CHAINS, 2, DRAWS))
    apart[3, 1] += 3          # one kept chain lies elsewhere in `b`
    left_out[3, 1] += 30      # the kept chains agree, and the unfinished one lies elsewhere
    stuck[:] = np.arange(CHAINS)[:, None, None]  # no chain moves: R-hat is infinite
    kept = ["admitted"] * CHAINS
    return dict(good=(good, kept), apart=(apart, kept), stuck=(stuck, kept),
                left_out=(left_out, ["admitted"] * 3 + ["unfinished"]))


def write_fits(output):
    """Commit the fits as `sample_fits` leaves them: sampled, without a report."""
    written = fits()
    group = digest(b"written draws")
    store = Store(Path(output) / group)
    traces = store.write_round((i, dict(
        draws=draws, log_density=-0.5 * np.sum(draws ** 2, axis=1), count=[DRAWS] * CHAINS, start=[0] * CHAINS,
        epoch=[0] * CHAINS, divergent=np.zeros((CHAINS, DRAWS), dtype=bool))) for i, (draws, _) in written.items())
    identity = dict(bundle=dict(settings=dict(min_completed=3), source="written"),
                    jobs=[dict(fit_id=i, seed=n, inputs=digest(i.encode())) for n, i in enumerate(written)])
    store.commit(dict(
        identity_hash=digest(canonical(identity)), ids=list(written), coordinates=["a", "b"], complete=False,
        sampled=True, timing={}, rhat_threshold=1.02,
        fits={i: dict(traces=[traces[i]], diagnostics=None, outcomes=[
            dict(status=status, restarts=0, retained_draws=DRAWS) for status in statuses])
              for i, (_, statuses) in written.items()}))
    Store(output).commit(dict(identity=identity, identity_hash=digest(canonical(identity)), selection_warning=None,
                              attempts={i: dict(status="pending", group=group) for i in written}))


def read(output, fit_id, **keywords):
    """What `admitted_draws` returns, and the texts of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = admitted_draws(output, fit_id, **keywords)
    assert all(w.category is UserWarning and w.filename == __file__ for w in caught)
    return result, [str(w.message) for w in caught]


class DrawsReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.sampled, cls.output = Path(temporary.name, "sampled"), Path(temporary.name, "complete")
        write_fits(cls.sampled)
        write_fits(cls.output)
        cls.attempts = finalize_fit_diagnostics(cls.output)["attempts"]

    def check(self, fit_id, status):
        """The report is the stored one, and the draws are those that were written."""
        self.assertEqual(self.attempts[fit_id]["status"], "complete")
        with patch("rkm_fits.diagnose_retained", side_effect=AssertionError("computed the report again")):
            result, texts = read(self.output, fit_id)
        self.assertEqual(result["diagnostics"]["status"], status)
        self.assertEqual(result["diagnostics"], self.attempts[fit_id]["diagnostics"])
        draws = fits()[fit_id][0][result["chains"]]
        np.testing.assert_array_equal(result["draws"], draws.transpose(0, 2, 1).reshape(-1, 2))
        return result["diagnostics"], texts

    def test_a_good_fit_has_its_report_and_no_warning(self):
        report, texts = self.check("good", "ok")
        self.assertEqual(texts, [])
        self.assertLess(report["max_rhat"], 1.02)

    def test_chains_that_disagree_give_one_warning(self):
        report, texts = self.check("apart", "disagree")
        self.assertEqual(len(texts), 1)
        for words in ("fit 'apart'", f"R-hat is {round(report['max_rhat'], 4)} for b, above 1.02",
                      f"the smallest bulk ESS is {report['min_bulk_ess']:.0f} for b",
                      f"the smallest tail ESS is {report['min_tail_ess']:.0f} for ", "`diagnostics`"):
            self.assertIn(words, texts[0])
        self.assertNotIn("left out", texts[0])

    def test_the_warning_can_be_left_to_the_caller(self):
        result, texts = read(self.output, "apart", warn=False)
        self.assertEqual((result["diagnostics"]["status"], texts), ("disagree", []))

    def test_a_chain_that_was_left_out_is_named(self):
        report, texts = self.check("left_out", "disagree")
        self.assertLess(report["max_rhat"], 1.02)
        self.assertEqual(len(texts), 1)
        worst = report["left_out"][0]["worst"]
        self.assertIn("chain 3 (counted from 0), which was left out unfinished, differs from the kept chains in the "
                      f"{worst['measure']} of {worst.get('coordinate', 'the log density')}", texts[0])
        self.assertNotIn("above", texts[0])

    def test_an_infinite_rhat_is_said(self):
        report, texts = self.check("stuck", "disagree")
        self.assertEqual(report["max_rhat"], "Infinity")
        self.assertEqual(len(texts), 1)
        self.assertIn("R-hat is infinite for a, above 1.02", texts[0])

    def test_a_fit_without_a_report_is_refused_with_the_call_that_makes_it(self):
        self.assertEqual(fit_ledger(self.sampled)["attempts"]["good"]["status"], "sampled")
        with self.assertRaisesRegex(ValueError, "'good' is sampled, not complete.*finalize_fit_diagnostics"):
            admitted_draws(self.sampled, "good")


if __name__ == "__main__":
    unittest.main()
