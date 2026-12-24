"""A fit's diagnostics compare the chain that the quorum left out unfinished with the kept ones.

A quorum below the number of chains ends a fit while its slowest chain still
runs. If that chain is the one in another mode, the kept chains agree and their
R-hat is good. Each case here writes such a trace by hand and reads the report.
Host only; no model export, no fit and no compilation.

Run with: python3 -B test/left_out_chain.py
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_diagnostics import agreement, compare, fit_diagnostics
from rkm_storage import Store
from rkm_trace import retained_trace

KEPT, DRAWS, WIDTH, CAPACITY = 3, 1000, 3, 100
UNFINISHED = dict(status="unfinished", restarts=1)


# Healthy chains that would read `disagrees` if one settled coordinate were
# enough: kind, factors, effects that they reach, correlation, draws and seed.
SLOW = (("alone", 100, 1000, 0.99, 200, 5), ("scale", 10, 1000, 0.9, 60, 2), ("mean", 10, 1000, 0.95, 60, 0),
        ("mean", 50, 150, 0.97, 100, 7))


def effects(kind, groups, reach, rng, draws, correlation):
    """Draws of 1,000 effects and of a factor for each group, which moves as an AR(1). An effect is fresh noise,
    alone or, among the first `reach`, with its group's factor as its log scale or as 30 % of its variance. The
    factors are coordinates too if they reach every effect."""
    factors, noise = rng.standard_normal((draws, groups)), rng.standard_normal((draws, 1000))
    for t in range(1, draws):
        factors[t] = correlation * factors[t - 1] + np.sqrt(1 - correlation**2) * factors[t]
    own = factors[:, np.arange(reach) % groups]
    density = -(noise**2).sum(axis=1) / 2 - (factors**2).sum(axis=1) / 2
    q = noise.copy()
    if kind == "scale":
        q[:, :reach] *= np.exp(own)
        density -= own.sum(axis=1)
    elif kind == "mean":
        q[:, :reach] = np.sqrt(0.3) * own + np.sqrt(0.7) * q[:, :reach]
    return dict(draws=np.concatenate([q, factors], axis=1) if reach == 1000 else q, log_density=density)


class LeftOutChainTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Store(temporary.name)
        self.rng = np.random.default_rng(20261224)

    def chain(self, draws, width=WIDTH):
        """Independent standard normal draws, and a log density that belongs to them."""
        q = self.rng.standard_normal((draws, width))
        return q, -(q**2).sum(axis=1) / 2

    def fit(self, chains, outcomes, *, divergent=None):
        """Trace blocks of `CAPACITY` draws, as rounds write them. `chains` holds each chain's epochs in order."""
        width = max(q.shape[1] for epochs in chains for q, _ in epochs)
        pieces = [[(epoch, start, q[start:start + CAPACITY], density[start:start + CAPACITY])
                   for epoch, (q, density) in enumerate(epochs) for start in range(0, len(q), CAPACITY)]
                  for epochs in chains]
        traces = []
        for r in range(max(map(len, pieces))):
            block = dict(draws=np.zeros((len(chains), width, CAPACITY)), log_density=np.zeros((len(chains), CAPACITY)),
                         divergent=np.zeros((len(chains), CAPACITY), bool), count=np.zeros(len(chains), int),
                         start=np.zeros(len(chains), int), epoch=np.zeros(len(chains), int))
            for c, own in enumerate(pieces):
                if r < len(own):
                    epoch, start, q, density = own[r]
                    n = len(q)
                    block["draws"][c, :, :n], block["log_density"][c, :n] = q.T, density
                    block["count"][c], block["start"][c], block["epoch"][c] = n, start, epoch
                    if divergent and c in divergent:
                        block["divergent"][c, :n] = np.arange(start, start + n) < divergent[c]
            traces.append(self.store.write_arrays(block))
        return dict(outcomes=outcomes, traces=traces)

    def kept(self, width=WIDTH):
        """Three chains that restarted once and then returned their draws."""
        chains = [[self.chain(CAPACITY, width), self.chain(DRAWS, width)] for _ in range(KEPT)]
        return chains, [dict(status="admitted", restarts=1, retained_draws=DRAWS) for _ in range(KEPT)]

    def report(self, fit, width=WIDTH):
        bundle = SimpleNamespace(coordinates=[f"x{i}" for i in range(width)], settings={"rhat_threshold": 1.02})
        report = fit_diagnostics(self.store, "sample", fit, bundle)
        self.assertNotEqual(report["status"], "error", report)
        return report

    def left_out(self, draws, *, outcome=UNFINISHED, width=WIDTH, **options):
        """The report of three kept chains and one that was left out with these draws in its current epoch."""
        chains, outcomes = self.kept(width)
        # Its first epoch lies far off. A restart dropped it, so nothing compares it.
        q, density = self.chain(CAPACITY, width)
        report = self.report(self.fit([*chains, [(q + 50, density - 500), draws]], [*outcomes, outcome], **options), width)
        self.assertEqual(report["admitted_chains"], [0, 1, 2])
        self.assertLess(report["max_rhat"], 1.02)
        entry, = report["left_out"]
        self.assertEqual((entry["chain"], entry["status"], entry["draws"]), (3, outcome["status"], len(draws[0])))
        return report, entry

    def test_a_chain_that_agrees_leaves_the_status(self):
        report, entry = self.left_out(self.chain(700))
        self.assertEqual((report["status"], entry["result"]), ("ok", "agrees"))
        self.assertEqual(entry["not_judged"], dict(location=0, spread=0))

    def test_a_chain_in_another_mode(self):
        q, density = self.chain(400)
        q[:, 1] += 6
        report, entry = self.left_out((q, density))
        self.assertEqual((report["status"], entry["result"]), ("disagree", "disagrees"))
        self.assertEqual((entry["worst"]["coordinate"], entry["worst"]["measure"]), ("x1", "location"))
        self.assertGreater(entry["worst"]["shift"], 1)

    def test_a_chain_with_another_spread(self):
        for factor in (0.1, 5):
            with self.subTest(factor=factor):
                q, density = self.chain(400)
                q[:, 2] *= factor
                report, entry = self.left_out((q, density))
                self.assertEqual((report["status"], entry["result"]), ("disagree", "disagrees"))
                self.assertEqual((entry["worst"]["coordinate"], entry["worst"]["measure"]), ("x2", "spread"))

    def test_the_log_density_alone(self):
        q, density = self.chain(400)
        report, entry = self.left_out((q, density - 20))
        self.assertEqual((report["status"], entry["result"]), ("disagree", "disagrees"))
        self.assertEqual((entry["worst"]["quantity"], entry["worst"]["measure"]), ("log_density", "location"))

    def test_what_the_draws_do_not_prove_is_unchecked(self):
        # A chain that came from another mode to this one: half of its draws
        # are far off, but they are one event and not hundreds.
        q, density = self.chain(400)
        q[:200, 0] += 6
        report, entry = self.left_out((q, density))
        self.assertEqual((report["status"], entry["result"]), ("unchecked", "unchecked"))
        self.assertEqual((entry["not_judged"]["location"], entry["worst"]["coordinate"]), (1, "x0"))

    def test_draws_that_settle_the_location_alone(self):
        # NUTS changes a coordinate's sign at nearly every draw and its size
        # slowly, so a few dozen draws settle the location before the spread.
        # Here the sizes go once through a normal's and back.
        size = np.sort(np.abs(self.rng.standard_normal(100)))
        size = np.concatenate([size[::2], size[1::2][::-1]])[:, None]
        q = size * self.rng.choice([-1, 1], (len(size), WIDTH))
        report, entry = self.left_out((q, self.chain(len(q))[1]))
        self.assertEqual((report["status"], entry["result"]), ("ok", "agrees"))
        self.assertEqual(entry["not_judged"], dict(location=0, spread=WIDTH))

    def test_a_healthy_slow_chain_in_a_large_model(self):
        # Each chain samples the kept chains' distribution. Some of its
        # coordinates look settled and shifted, by chance or since the slow
        # scale or mean that they share is hidden under their fresh noise.
        for kind, groups, reach, correlation, draws, seed in SLOW:
            with self.subTest(kind=kind, reach=reach):
                kept = effects(kind, groups, reach, np.random.default_rng(0), KEPT * DRAWS, 0)
                slow = effects(kind, groups, reach, np.random.default_rng(seed), draws, correlation)
                result = compare(kept, slow, [f"x{i}" for i in range(kept["draws"].shape[1])])
                self.assertEqual(result["result"], "unchecked", result)

    def test_another_mode_in_a_large_model(self):
        kept = effects("alone", 10, 1000, np.random.default_rng(0), KEPT * DRAWS, 0)
        other = effects("alone", 10, 1000, np.random.default_rng(1), 200, 0)
        other["draws"][:, 700] += 6
        result = compare(kept, other, [f"x{i}" for i in range(1010)])
        self.assertEqual((result["result"], result["worst"]["coordinate"]), ("disagrees", "x700"))

    def test_too_few_draws_are_unchecked(self):
        for draws in (0, 3, 7, 12):
            with self.subTest(draws=draws):
                report, entry = self.left_out(self.chain(draws))
                self.assertEqual((report["status"], entry["result"]), ("unchecked", "unchecked"))

    def test_a_chain_left_out_for_another_reason_is_listed_and_not_compared(self):
        # It was judged already. Its own divergences stand in its entry, since
        # the fit's `divergent_percent` counts the kept chains alone.
        q, density = self.chain(200)
        outcome = dict(status="stuck_divergence", restarts=1)
        report, entry = self.left_out((q + 6, density), outcome=outcome, divergent={3: 150})
        self.assertEqual((report["status"], entry["result"]), ("ok", None))
        self.assertEqual((entry["divergent_percent"], report["divergent_percent"]), (75.0, 0.0))

    def test_a_chain_that_never_started(self):
        chains, outcomes = self.kept()
        empty = np.zeros((0, WIDTH)), np.zeros(0)
        report = self.report(self.fit([*chains, [empty]], [*outcomes, dict(chain=4, started=False, status="not_started")]))
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["left_out"], [dict(chain=3, status="not_started", draws=0, divergent_percent=None,
                                                   result=None)])

    def test_a_fit_that_keeps_every_chain_reads_as_before(self):
        chains, outcomes = self.kept()
        fit = self.fit(chains, outcomes)
        report = self.report(fit)
        self.assertEqual(report["left_out"], [])
        trace, _, _ = retained_trace(self.store, "sample", fit)
        self.assertNotIn("left_out", trace)
        expected = agreement(trace, [f"x{i}" for i in range(WIDTH)], 1.02)
        self.assertEqual({name: report[name] for name in expected}, expected)
        self.assertEqual(report["status"], "ok")

    def test_the_kept_chains_own_disagreement_stays(self):
        chains, outcomes = self.kept()
        chains[2][1][0][:, 0] += 6
        # The left-out chain has too few draws to be compared with anything.
        report = self.report(self.fit([*chains, [self.chain(CAPACITY), self.chain(5)]], [*outcomes, UNFINISHED]))
        self.assertEqual((report["status"], report["left_out"][0]["result"]), ("disagree", "unchecked"))
        # A nonfinite draw in any chain takes precedence, here the left-out one's.
        chains, outcomes = self.kept()
        q, density = self.chain(400)
        q[17, 1] = np.nan
        self.assertEqual(self.report(self.fit([*chains, [self.chain(CAPACITY), (q + 6, density)]],
                                              [*outcomes, UNFINISHED]))["status"], "nonfinite")

    def test_one_kept_chain(self):
        # One chain has no R-hat. The chain beside it can still contradict it.
        for shift, status, result in ((0, "unavailable", "agrees"), (6, "disagree", "disagrees")):
            with self.subTest(shift=shift):
                chains, outcomes = self.kept()
                q, density = self.chain(400)
                report = self.report(self.fit([chains[0], [self.chain(CAPACITY), (q + shift, density)]],
                                              [outcomes[0], UNFINISHED]))
                self.assertEqual((report["status"], report["left_out"][0]["result"]), (status, result))

    def test_more_coordinates_than_one_block_of_them(self):
        # The report works through 32 coordinates at a time.
        for index in (31, 32, 64):
            with self.subTest(index=index):
                q, density = self.chain(400, 67)
                q[:, index] += 6
                _, entry = self.left_out((q, density), width=67)
                self.assertEqual((entry["result"], entry["worst"]["coordinate"]), ("disagrees", f"x{index}"))


if __name__ == "__main__":
    unittest.main()
