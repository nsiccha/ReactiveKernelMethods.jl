# Pareto-smoothed importance sampling (PSIS) of log importance ratios, on the definitions of arviz-stats 1.3's
# `psislw`. Moved from PreWarmupHMC (`ext/online_daily.jl`) with its numbers unchanged; test/diagnostics.jl holds it
# to arviz-stats' recorded values.
#
# Written on single elements, as diagnostics.jl, whose sort it uses: no slices, sorting, comprehensions or `vcat`.
# An array holds its draws in its first `n` entries (a run-time number); the entries after are padding.

"""
    psis_tail_length(n)

The number of draws in the smoothed tail of `n` draws, with `r_eff = 1`: `3 sqrt(n)` above 225 draws and `n / 5`
otherwise, rounded down (arviz-stats 1.3's `_get_ps_tails`, the loo package's rule).
"""
@traceable function psis_tail_length(n)
    t = ifelse(n > 225, floor(3.0 * sqrt(1.0 * n)), floor(n / 5.0))
    Int(t)
end

"""
    generalized_pareto_fit(x, m)

The shape and scale `(k, sigma)` of the generalized Pareto distribution fitted to a sorted sample `x[1:m]`
(ascending, all positive): Zhang and Stephens' empirical Bayes estimate with the weakly informative prior on the
shape of Vehtari et al. (2024), as arviz-stats 1.3's `_gpdfit` without weights.

`(NaN, NaN)` when the first quartile is not above the minimum (a sample far from a generalized Pareto), and
`(Inf, NaN)` when the shape is not a number.
"""
@traceable function generalized_pareto_fit(x, m)
    prior_bs = 3.0
    prior_k = 10.0
    m_est = 30 + Int(floor(sqrt(1.0 * m)))
    q = Int(floor(m / 4.0 + 0.5 - 1.0)) + 1
    xstar = x[q]
    k_out = NaN
    sigma_out = NaN
    if xstar > x[1]
        # the grid's `m_est` entries in buffers of a fixed size (JAX has no array whose length depends on data)
        b = zeros(length(x) + 30)
        ks = zeros(length(x) + 30)
        ls = zeros(length(x) + 30)
        top = -Inf
        for j in 1:m_est
            bj = (1.0 - sqrt(m_est / (j - 0.5))) / (prior_bs * xstar) + 1.0 / x[m]
            b[j] = bj
            total = 0.0
            for i in 1:m
                total = total + log1p(-bj * x[i])
            end
            kj = total / m
            ks[j] = kj
            lj = m * (log(-bj / kj) - kj - 1.0)
            ls[j] = lj
            top = max(top, lj)
        end
        z = 0.0
        for j in 1:m_est
            z = z + exp(ls[j] - top)
        end
        lz = top + log(z)
        # the posterior weights of the grid, those below 10 machine epsilons dropped, then normalized
        wsum = 0.0
        wb = 0.0
        for j in 1:m_est
            wj = exp(ls[j] - lz)
            if wj >= 2.220446049250313e-15       # 10 eps(1.0), as a literal (no C++ call for eps)
                wsum = wsum + wj
                wb = wb + wj * b[j]
            end
        end
        b_post = wb / wsum
        total = 0.0
        for i in 1:m
            total = total + log1p(-b_post * x[i])
        end
        kappa = total / m
        sigma_out = -kappa / b_post
        k_out = (m * kappa + prior_k * 0.5) / (m + prior_k)
        if isnan(k_out)
            k_out = Inf
        end
    end
    (k_out, sigma_out)
end

"""
    normalized_log_weights(lw, n)

The log weights `lw[1:n]` normalized, so that the weights sum to 1, in a vector of `length(lw)` that is `-Inf`
after entry `n`.
"""
@traceable function normalized_log_weights(lw, n)
    N = length(lw)
    top = -Inf
    for i in 1:n
        top = max(top, lw[i])
    end
    z = 0.0
    for i in 1:n
        z = z + exp(lw[i] - top)
    end
    lz = top + log(z)
    out = zeros(N)
    for i in 1:N
        out[i] = ifelse(i <= n, lw[i] - lz, -Inf)
    end
    out
end

"""
    psis_log_weights(lr, n)

Pareto-smoothed importance sampling of the log importance ratios `lr[1:n]`, with `r_eff = 1`, as arviz-stats 1.3's
`psislw` on `-(lr - max)`. Returns `(lw, k)`: `lw[1:n]` are the normalized smoothed log weights, `lw` is `-Inf`
after entry `n`, and `k` is the Pareto shape. Entries of `lr` after `n` take no part. `lr` holds `Float64` or
`Float32` values; the arithmetic is `Float64` for both, so `Float32` ratios give the result of the same values as
`Float64`.

Nothing is checked. With a `NaN` or `+Inf` among `lr[1:n]`, or with values that are all `-Inf`, every weight is
`NaN`; [`importance_resampling_method`](@ref) refuses such ratios before it calls this.

The largest [`psis_tail_length`](@ref)`(n)` ratios are replaced by the expected order statistics of the
generalized Pareto distribution fitted to their excess over the largest ratio below them
([`generalized_pareto_fit`](@ref)), none larger than the largest ratio; then the log weights are normalized
([`normalized_log_weights`](@ref)).

The weights are only normalized, not smoothed, when the tail has fewer than 5 draws, as with `n < 25`, or its
values are all equal (`k = Inf`; arviz-stats refuses such a sample), or when the fit gives no finite shape (`k` as
the fit gives it). With `n` from 25 to 29 the tail has 5 draws, of which the first quartile is the first, so where
such a tail is fitted at all, the fit gives `NaN` for every sample, as arviz-stats' does. What arviz-stats does in
these two cases was read in its source and not run.

Such a `k` says that no shape was estimated, and nothing of how good the sample is. A caller who holds the shape to
a threshold asks `k <= threshold`, which is false for `Inf` and for `NaN`; `k > threshold` is false for a `NaN`
too, and takes it for a good sample.

A ratio of `-Inf` is a weight of zero, always. A tail that holds one is therefore not smoothed either (`k = Inf`):
that is the case where fewer ratios are finite than the tail is long. By the source of arviz-stats 1.3.3, which was
read and not run, it smooths such a tail and gives each of its `-Inf` draws the fitted quantile as a weight; this is
the one place known where the weights are not arviz-stats'.

Among draws with equal ratios the earlier draw comes first ([`prefix_sortperm`](@ref)): it receives the smaller
smoothed weight, and where a tie reaches across the start of the tail, the later draws are the ones smoothed.
arviz-stats leaves that order to numpy's `argsort`, which is not stable; `k` and the weights as a set are the same
either way.
"""
@traceable function psis_log_weights(lr, n)
    N = length(lr)
    top = -Inf
    for i in 1:n
        top = max(top, lr[i])
    end
    a = zeros(N)
    for i in 1:N
        a[i] = ifelse(i <= n, lr[i] - top, -Inf)
    end
    M = psis_tail_length(n)
    k = Inf
    if M >= 5
        order = prefix_sortperm(a, n)      # diagnostics.jl's stable order of the first n
        first_tail = n - M + 1
        cutoff = a[order[first_tail - 1]]
        max_tail = a[order[n]]
        min_tail = a[order[first_tail]]
        # A ratio of -Inf is a weight of zero, always, so a tail that reaches one is not smoothed: the quantiles of
        # the fit would give each such draw a weight, as arviz-stats 1.3.3 does (`_ps_tail` replaces every entry of
        # the tail; read, not run). A tail of finite ratios above a cutoff of -Inf is smoothed as before.
        # 2.2250738585072014e-308 is numpy's finfo(float).tiny (floatmin, no C++ call).
        if (min_tail > -Inf) & (abs(max_tail - min_tail) >= 2.2250738585072014e-308)
            ec = exp(cutoff)
            x = zeros(N)
            for j in 1:M
                x[j] = exp(a[order[first_tail + j - 1]]) - ec
            end
            fit = generalized_pareto_fit(x, M)
            k = fit[1] + 0.0
            sigma = fit[2] + 0.0
            if isfinite(k) & (sigma > 0.0)
                for j in 1:M
                    p = (j - 0.5) / M
                    # the generalized Pareto quantile (k = 0: the exponential's); one expression, as JAX takes it
                    qj = ifelse(k == 0.0, ec - sigma * log1p(-p), ec + sigma * expm1(-k * log1p(-p)) / k)
                    s = min(log(qj), max_tail)
                    a[order[first_tail + j - 1]] = s
                end
            end
        end
    end
    (normalized_log_weights(a, n), k)
end

"""
    kish_effective_size(lw, n)

Kish's effective sample size `1 / sum(w .^ 2)` of the weights `w = exp.(lw[1:n])`, for normalized log weights
`lw` ([`normalized_log_weights`](@ref)).
"""
@traceable function kish_effective_size(lw, n)
    s = 0.0
    for i in 1:n
        s = s + exp(2.0 * lw[i])
    end
    1.0 / s
end
