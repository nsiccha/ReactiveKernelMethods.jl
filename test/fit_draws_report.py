"""What `admitted_draws` says of a fit's report, for each of its statuses, on written draws. No model fits, exports or GPU work.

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
    """The draws (chains × coordinates × draws) of each fit, and each chain's status and number of draws."""
    rng = np.random.default_rng(1)
    good, apart, left_out, stuck, broken, worst, uneven, still, brief = rng.standard_normal((9, CHAINS, 2, DRAWS))
    apart[3, 1] += 3          # one kept chain lies elsewhere in `b`
    left_out[3, 1] += 30      # the kept chains agree, and the unfinished one lies elsewhere
    stuck[:] = np.arange(CHAINS)[:, None, None]  # no chain moves: R-hat is infinite
    broken[0, 0, 7] = np.nan  # a kept draw is not finite
    worst[2, 1] += 3          # one kept chain lies elsewhere, and another chain has a draw that is not finite
    worst[3, 0, 7] = np.nan
    still[:, 0] = 1           # `a` never moves, so its R-hat is undefined
    kept, all_draws = ["admitted"] * CHAINS, [DRAWS] * CHAINS
    unfinished = ["admitted"] * 3 + ["unfinished"]
    return dict(good=(good, kept, all_draws), apart=(apart, kept, all_draws), stuck=(stuck, kept, all_draws),
                left_out=(left_out, unfinished, all_draws), broken=(broken, kept, all_draws),
                worst=(worst, ["admitted"] * 3 + ["stuck_stepsize"], all_draws),
                uneven=(uneven, kept, [DRAWS] * 3 + [DRAWS // 2]), still=(still, kept, all_draws),
                brief=(brief, unfinished, [DRAWS] * 3 + [2]))


def write_fits(output):
    """Commit the fits as `sample_fits` leaves them: sampled, without a report."""
    written = fits()
    group = digest(b"written draws")
    store = Store(Path(output) / group)
    traces = store.write_round((i, dict(
        draws=draws, log_density=-0.5 * np.sum(draws ** 2, axis=1), count=lengths, start=[0] * CHAINS,
        epoch=[0] * CHAINS, divergent=np.zeros((CHAINS, DRAWS), dtype=bool)))
        for i, (draws, _, lengths) in written.items())
    identity = dict(bundle=dict(settings=dict(min_completed=3), source="written"),
                    jobs=[dict(fit_id=i, seed=n, inputs=digest(i.encode())) for n, i in enumerate(written)])
    store.commit(dict(
        identity_hash=digest(canonical(identity)), ids=list(written), coordinates=["a", "b"], complete=False,
        sampled=True, timing={}, rhat_threshold=1.02,
        fits={i: dict(traces=[traces[i]], diagnostics=None, outcomes=[
            dict(status=status, restarts=0, retained_draws=n) for status, n in zip(statuses, lengths)])
              for i, (_, statuses, lengths) in written.items()}))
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
        cls.directory = Path(temporary.name)
        cls.sampled, cls.output = cls.directory / "sampled", cls.directory / "complete"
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
        draws, _, lengths = fits()[fit_id]
        np.testing.assert_array_equal(result["draws"],
                                      np.concatenate([draws[c, :, :lengths[c]].T for c in result["chains"]]))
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

    def check_words(self, fit_id, status, *words):
        """The one warning of a fit whose report reads neither `ok` nor `disagree`."""
        report, texts = self.check(fit_id, status)
        self.assertEqual(len(texts), 1)
        self.assertTrue(texts[0].startswith(f"The diagnostics of fit {fit_id!r} read `{status}`: "), texts[0])
        self.assertTrue(texts[0].endswith(". The whole report is in `diagnostics`."), texts[0])
        for part in words:
            self.assertIn(part, texts[0])
        self.assertEqual(read(self.output, fit_id, warn=False)[1], [])
        return report, texts[0]

    def test_a_kept_draw_that_is_not_finite(self):
        report, _ = self.check_words("broken", "nonfinite", "a recorded draw of some chain is not finite",
                                     "R-hat was not computed (nonfinite retained draws)")
        self.assertIsNone(report["max_rhat"])

    def test_a_draw_that_is_not_finite_does_not_hide_a_bad_rhat(self):
        report, text = self.check_words("worst", "nonfinite", "a recorded draw of some chain is not finite")
        self.assertGreater(report["max_rhat"], 1.02)
        self.assertIn(f"R-hat is {round(report['max_rhat'], 4)} for b, above 1.02", text)
        self.assertNotIn("not computed", text)

    def test_chains_of_unequal_length(self):
        self.check_words("uneven", "unavailable", "R-hat was not computed (requires at least two admitted chains of "
                                                  "equal length with four or more draws each)")

    def test_a_coordinate_that_never_moves(self):
        report, text = self.check_words("still", "unavailable", "`max_rhat` is undefined for a, the first of 1")
        self.assertNotIn("reason", report)
        self.assertNotIn("not computed", text)

    def test_an_unfinished_chain_that_is_too_short_to_judge(self):
        report, _ = self.check_words("brief", "unchecked", "chain 3 (counted from 0), which was left out unfinished, "
                                     "neither clearly agrees nor clearly disagrees with the kept chains")
        self.assertIsNone(report["left_out"][0]["worst"])

    def test_a_report_that_failed(self):
        output = self.directory / "error"
        write_fits(output)
        with patch("rkm_diagnostics.agreement", side_effect=RuntimeError("no memory")):
            attempt = finalize_fit_diagnostics(output)["attempts"]["good"]
        self.assertEqual(attempt["diagnostics"], dict(status="error", error_type="RuntimeError", error="no memory"))
        result, texts = read(output, "good")
        self.assertEqual(result["diagnostics"], attempt["diagnostics"])
        self.assertEqual(texts, ["The diagnostics of fit 'good' read `error`: the report failed with RuntimeError: "
                                 "no memory. The whole report is in `diagnostics`."])

    def test_a_fit_without_a_report_is_refused_with_the_call_that_makes_it(self):
        self.assertEqual(fit_ledger(self.sampled)["attempts"]["good"]["status"], "sampled")
        with self.assertRaisesRegex(ValueError, "'good' is sampled, not complete.*finalize_fit_diagnostics"):
            admitted_draws(self.sampled, "good")


if __name__ == "__main__":
    unittest.main()
