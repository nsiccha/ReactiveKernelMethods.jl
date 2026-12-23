# Pareto-smoothed importance weights of log ratios with ties, for `psis_log_weights` of src/psis.jl: the Pareto
# shape and the weights from arviz_stats 1.3.3 (`array_stats.psislw(-(lr - max(lr)), r_eff = 1)`, then normalized),
# as the cases of psis_reference.jl. The log ratios are numpy draws (default_rng(63): 60 standard normals) rounded
# to eighths, so that many are equal: 24 different values among 60. 3 draws share the value at the start of the tail
# of 12, 2 of them inside it, and the two largest ratios are equal.
#
# Which of several draws with equal ratios receives which smoothed weight is not defined by arviz-stats: it follows
# numpy's `argsort`, which is not stable. `lw` has them by the rule of a stable sort: of draws with equal ratios
# the earlier draw has the smaller weight, and of a tie across the start of the tail the later draws are in the
# tail. The shape `k` and the weights as a set do not depend on that rule.
#
# Written by test/psis_ties_reference.py, which says how the rule was applied and checked, on 23 December 2026 with
# numpy 2.5.5. arviz-stats and numpy are named in THIRD_PARTY_NOTICES.md.
const PSIS_TIES_REFERENCE = (name = "n60_ties", k = 0.546699279912178,
     lr = [
        0.75, 2.375, -1.625, -0.125, 1.25,
        1.125, 1.375, 0.25, 1.25, 2.375,
        0.875, 1.375, -0.625, -2.0, -0.25,
        0.0, 1.125, -0.375, 0.125, 0.125,
        1.75, 0.25, -0.25, 0.125, 0.375,
        1.0, -0.625, 1.75, 1.125, 0.75,
        0.875, 0.0, -1.25, -0.375, -0.625,
        1.0, -0.875, 0.25, 0.5, -1.625,
        -0.375, 0.125, 1.375, -0.625, 0.75,
        0.375, -0.875, 0.875, 0.625, -0.625,
        0.5, 0.375, -0.625, -1.375, 0.25,
        0.375, 0.75, 1.0, 1.5, 0.75],
     lw = [
        -4.036798032331485, -2.781235658812704, -6.411798032331485, -4.911798032331485, -3.5748078652081743,
        -3.661798032331485, -3.483266493948443, -4.536798032331485, -3.5321657638585067, -2.411798032331485,
        -3.911798032331485, -3.426208446509153, -5.411798032331485, -6.786798032331485, -5.036798032331485,
        -4.786798032331485, -3.6462154445208386, -5.161798032331485, -4.661798032331485, -4.661798032331485,
        -3.1662905218208515, -4.536798032331485, -5.036798032331485, -4.661798032331485, -4.411798032331485,
        -3.786798032331485, -5.411798032331485, -3.017009731570369, -3.612508730147541, -4.036798032331485,
        -3.911798032331485, -4.786798032331485, -6.036798032331485, -5.161798032331485, -5.411798032331485,
        -3.786798032331485, -5.661798032331485, -4.536798032331485, -4.286798032331485, -6.411798032331485,
        -5.161798032331485, -4.661798032331485, -3.3581020871939598, -5.411798032331485, -4.036798032331485,
        -4.411798032331485, -5.661798032331485, -3.911798032331485, -4.161798032331485, -5.411798032331485,
        -4.286798032331485, -4.411798032331485, -5.411798032331485, -6.161798032331485, -4.536798032331485,
        -4.411798032331485, -4.036798032331485, -3.786798032331485, -3.2742535173403544, -4.036798032331485])
