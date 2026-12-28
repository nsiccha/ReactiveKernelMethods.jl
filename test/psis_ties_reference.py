"""Record the Pareto-smoothed importance weights of a case with tied log ratios, for test/psis_ties_reference.jl.

Usage: python test/psis_ties_reference.py > test/psis_ties_reference.jl

Needs numpy and arviz-stats (recorded with numpy 2.5.5 and arviz-stats 1.3.3). Nothing here is run by the tests.

Among draws with equal ratios, arviz-stats gives the smoothed values in the order of numpy's `argsort`, which is not
a stable sort: which of the tied draws receives which value is not defined there. The Pareto shape and the weights
as a set are. This script records them with the one rule a stable sort gives: of draws with equal ratios the
earlier draw comes first, so it has the smaller smoothed weight, and where a tie reaches across the start of the
tail the later draws are the ones in the tail. It gets that order in two ways and stops unless they agree: by
running arviz-stats with a stable `argsort`, and by sorting each tie group's weights from arviz-stats as it is.
"""
import sys

sys.dont_write_bytecode = True

import numpy as np
from arviz_stats.base import array_stats
from scipy.special import logsumexp

SEED = 63
DRAWS = 60
TAIL = 12  # 60 / 5


def smoothed(lr):
    """arviz-stats' normalized smoothed log weights and Pareto shape, as test/psis_reference.jl records them."""
    lw, k = array_stats.psislw(-(lr - np.max(lr)), r_eff=1)
    lw = np.asarray(lw, dtype=float)
    return lw - logsumexp(lw), float(k)


def with_stable_argsort(function, *arguments):
    plain = np.argsort

    def stable(a, *args, **kwargs):
        kwargs.setdefault("kind", "stable")
        return plain(a, *args, **kwargs)

    np.argsort = stable
    try:
        return function(*arguments)
    finally:
        np.argsort = plain


# The call is the one behind the recorded cases: it gives back the first of them.
first = np.random.default_rng(11).standard_normal(50)
assert first[0] == 0.03419276725318417
assert abs(smoothed(first)[1] - 0.44795554511457814) <= 1e-13

# Standard normal draws rounded to eighths: every value and every difference of two is exact in binary. Adding 0.0
# makes a -0.0 a 0.0, which numpy's order counts as equal to it and Julia's does not.
lr = np.round(np.random.default_rng(SEED).standard_normal(DRAWS) * 8) / 8 + 0.0
assert not np.any(np.signbit(lr[lr == 0]))
order = np.argsort(lr, kind="stable")
tail, body = lr[order[DRAWS - TAIL:]], lr[order[:DRAWS - TAIL]]
cutoff = body[-1]
at_cutoff = int(np.sum(tail == cutoff))
# What the case is for: a tie that reaches across the start of the tail, a tie inside the tail above it, a tie at
# the largest ratio, and a tail that is still smoothed (its first quartile lies above its smallest value).
assert at_cutoff in (1, 2) and np.sum(body == cutoff) >= 1
above = tail[tail > cutoff]
assert np.any(np.diff(above[:-2]) == 0)
assert tail[-1] == tail[-2]
assert len(np.unique(lr)) < DRAWS - 10

lw, k = smoothed(lr)
stable_lw, stable_k = with_stable_argsort(smoothed, lr)
assert np.isfinite(k) and k == stable_k
assert np.array_equal(np.sort(lw), np.sort(stable_lw))
grouped = lw.copy()
for value in np.unique(lr):
    (members,) = np.nonzero(lr == value)
    grouped[members] = np.sort(lw[members])
assert np.array_equal(grouped, stable_lw)
# The smoothing gave tied draws different weights, so the order of ties shows in the result.
assert any(len(set(stable_lw[lr == value])) > 1 for value in np.unique(lr))


def rows(values, per_row=5):
    values = [repr(float(v)) for v in values]
    return ",\n".join("        " + ", ".join(values[i:i + per_row]) for i in range(0, len(values), per_row))


sys.stdout.write(f"""# Pareto-smoothed importance weights of log ratios with ties, for `psis_log_weights` of src/psis.jl: the Pareto
# shape and the weights from arviz_stats 1.3.3 (`array_stats.psislw(-(lr - max(lr)), r_eff = 1)`, then normalized),
# as the cases of psis_reference.jl. The log ratios are numpy draws (default_rng({SEED}): {DRAWS} standard normals) rounded
# to eighths, so that many are equal: {len(np.unique(lr))} different values among {DRAWS}. {at_cutoff + int(np.sum(body == cutoff))} draws share the value at the start of the tail
# of {TAIL}, {at_cutoff} of them inside it, and the two largest ratios are equal.
#
# Which of several draws with equal ratios receives which smoothed weight is not defined by arviz-stats: it follows
# numpy's `argsort`, which is not stable. `lw` has them by the rule of a stable sort: of draws with equal ratios
# the earlier draw has the smaller weight, and of a tie across the start of the tail the later draws are in the
# tail. The shape `k` and the weights as a set do not depend on that rule.
#
# Written by test/psis_ties_reference.py, which says how the rule was applied and checked, on 23 December 2026 with
# numpy {np.__version__}. arviz-stats and numpy are named in THIRD_PARTY_NOTICES.md.
const PSIS_TIES_REFERENCE = (name = "n{DRAWS}_ties", k = {k!r},
     lr = [
{rows(lr)}],
     lw = [
{rows(stable_lw)}])
""")
