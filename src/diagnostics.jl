# Convergence diagnostics of saved draws: bulk and tail effective sample size (ESS) and rank-normalized split R-hat.
# The ESS is the rule of MCMCDiagnosticTools 0.3.20 (`ess`), with every lag summed, written out here on single
# elements; test/diagnostics.jl holds it to the library's recorded values. Two answers are not the library's. A
# series that never changes has no ESS here, asked of its values before any arithmetic, where the library's
# arithmetic gives a number if the mean of the values is not exact. And where the 95% quantile of all draws is one
# of them, that draw counts for the upper tail here, where the library leaves it out if Julia's `quantile` comes
# out just below it (`coordinate_ess_rhat`). The R-hat is on the definition of numpyro
# 0.22's `split_gelman_rubin`, and the library's values for it are the same. The parts came from PreWarmupHMC
# (`ext/online_ess.jl` and `online_normal_quantile`).
#
# Written on single elements, so that one source runs natively and emits to JAX and to portable C++: a heap sort of
# indices and Wichura's AS 241 are written out, and every array has a size fixed by its argument's (JAX has no array
# whose length depends on data), of which a function reads the first `n` entries.

"""
    normal_quantile(p, upper)

The standard normal quantile of `p`. `upper` is `1 - p`, computed by the caller where it is exact, so that a `p`
near 1 loses no digits. Wichura's algorithm AS 241 (PPND16, as StatsFuns' `norminvcdf`); relative error about 1e-16
against scipy's `norm.ppf`.
"""
@traceable function normal_quantile(p, upper)
    q = p - 0.5
    out = 0.0
    if abs(q) <= 0.425
        r = 0.180625 - q * q
        num = (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r + 6.7265770927008700853e4) * r +
                   4.5921953931549871457e4) * r + 1.3731693765509461125e4) * r + 1.9715909503065514427e3) * r +
                1.3314166789178437745e2) * r + 3.3871328727963666080e0)
        den = (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r + 3.9307895800092710610e4) * r +
                   2.1213794301586595867e4) * r + 5.3941960214247511077e3) * r + 6.8718700749205790830e2) * r +
                4.2313330701600911252e1) * r + 1.0)
        out = q * num / den
    else
        tail = ifelse(q < 0.0, p, upper)
        s = sqrt(-log(tail))
        z = 0.0
        if s < 5.0
            t = s - 1.6
            num = (((((((7.74545014278341407640e-4 * t + 2.27238449892691845833e-2) * t + 2.41780725177450611770e-1) * t +
                       1.27045825245236838258e0) * t + 3.64784832476320460504e0) * t + 5.76949722146069140550e0) * t +
                    4.63033784615654529590e0) * t + 1.42343711074968357734e0)
            den = (((((((1.05075007164441684324e-9 * t + 5.47593808499534494600e-4) * t + 1.51986665636164571966e-2) * t +
                       1.48103976427480074590e-1) * t + 6.89767334985100004550e-1) * t + 1.67638483018380384940e0) * t +
                    2.05319162663775882187e0) * t + 1.0)
            z = num / den
        else
            t = s - 5.0
            num = (((((((2.01033439929228813265e-7 * t + 2.71155556874348757815e-5) * t + 1.24266094738807843860e-3) * t +
                       2.65321895265761230930e-2) * t + 2.96560571828504891230e-1) * t + 1.78482653991729133580e0) * t +
                    5.46378491116411436990e0) * t + 6.65790464350110377720e0)
            den = (((((((2.04426310338993978564e-15 * t + 1.42151175831644588870e-7) * t + 1.84631831751005468180e-5) * t +
                       7.86869131145613259100e-4) * t + 1.48753612908506148525e-2) * t + 1.36929880922735805310e-1) * t +
                    5.99832206555887937690e-1) * t + 1.0)
            z = num / den
        end
        out = ifelse(q < 0.0, -z, z)
    end
    out
end

"""
    prefix_sortperm(v, n)

The order that sorts `v[1:n]` ascending, as a vector of `length(v)` indices of which the first `n` count. Equal
values keep the order they have in `v` (a stable sort, as `sortperm`'s), and `-0.0` and `0.0` count as equal. `n`
is a run-time number: the entries of `v` after it take no part, and their indices follow the first `n` in the
result.

It is `sortperm` of a copy of `v` in which every entry after `n` is NaN, which sorts last. ReactiveKernels
translates that to JAX from 0.2.258 on, and to C++. The copy holds `0.0` for a zero of either sign, written as a
choice: a compiled JAX function reduces `x + 0.0` to `x` and would keep the sign, and `sortperm` puts `-0.0` first.
"""
@traceable function prefix_sortperm(v, n)
    key = zeros(length(v))
    for i in 1:length(v)
        key[i] = ifelse(i <= n, ifelse(v[i] == 0.0, 0.0, v[i] + 0.0), NaN)
    end
    sortperm(key)
end

"""
    average_ranks(v, o, n)

The ranks of `v[1:n]`, given the order `o` that sorts it ([`prefix_sortperm`](@ref)): tied values share the mean of
their positions, as `scipy.stats.rankdata` with method "average".
"""
@traceable function average_ranks(v, o, n)
    r = zeros(length(v))
    i = 1
    while i <= n
        j = i
        going = true
        while going
            if j < n
                if v[o[j + 1]] == v[o[i]]
                    j = j + 1
                else
                    going = false
                end
            else
                going = false
            end
        end
        a = 0.5 * (i + j)
        for k in i:j
            r[o[k]] = a
        end
        i = j + 1
    end
    r
end

"""
    rank_normal_scores(v, o, n)

The normal scores of `v[1:n]`: the standard normal quantiles of `(rank - 0.375) / (n + 0.25)`, the ranks averaged
over ties ([`average_ranks`](@ref)). `o` is the order that sorts `v`.
"""
@traceable function rank_normal_scores(v, o, n)
    r = average_ranks(v, o, n)
    z = zeros(length(v))
    for i in 1:n
        p = (r[i] - 0.375) / (n + 0.25)
        upper = (n + 0.625 - r[i]) / (n + 0.25)
        z[i] = normal_quantile(p, upper)
    end
    z
end

"""
    chain_variances(Z, m, n)

For `m` chains of `n` draws, chain `k`'s draw `i` at `Z[(k - 1) n + i]`: the mean within-chain variance (divisor
`n - 1`), the variance estimator and the chains' means (in the first `m` entries of a vector of `length(Z)`).

The estimator is the within-chain variance times `(n - 1) / n`, plus the variance of the chains' means where there
are two chains or more: `W` and `var₊` of MCMCDiagnosticTools, and for two chains or more the results of numpyro's
`_compute_chain_variance_stats`. For one chain numpyro returns the estimator for both, by its source, which was read
and not run.
"""
@traceable function chain_variances(Z, m, n)
    means = zeros(length(Z))
    for k in 1:m
        s = 0.0
        for i in 1:n
            s = s + Z[(k - 1) * n + i]
        end
        means[k] = s / n
    end
    within = 0.0
    for k in 1:m
        s = 0.0
        for i in 1:n
            dev = Z[(k - 1) * n + i] - means[k]
            s = s + dev * dev
        end
        within = within + s / (n - 1)
    end
    within = within / m
    estimator = within * (n - 1) / n
    if m > 1
        grand = 0.0
        for k in 1:m
            grand = grand + means[k]
        end
        grand = grand / m
        between = 0.0
        for k in 1:m
            dev = means[k] - grand
            between = between + dev * dev
        end
        estimator = estimator + between / (m - 1)
    end
    (within, estimator, means)
end

"""
    chain_autocovariance(Z, m, n, means, t)

The chains' mean autocovariance at lag `t`, by direct products: each chain's sum over its `n - t` products, divided
by `n` (MCMCDiagnosticTools' `mean_autocov`, and numpyro's `autocovariance` with `bias = True`). `means` are
[`chain_variances`](@ref)' third result.
"""
@traceable function chain_autocovariance(Z, m, n, means, t)
    total = 0.0
    for k in 1:m
        s = 0.0
        for i in 1:n-t
            s = s + (Z[(k - 1) * n + i] - means[k]) * (Z[(k - 1) * n + i + t] - means[k])
        end
        total = total + s / n
    end
    total / m
end

# Long positive sequences need up to n lags. Zero padding prevents circular overlap.
# Use real work arrays and scalar butterflies so the same calculation emits to C++ and JAX. The power
# spectrum is real and even, so the second forward transform equals the unscaled inverse.
#
# No loop of a pass reads an array that it writes. XLA copies whole arrays in every round of a loop that swaps
# entries of one array or updates two arrays from one another: the stages of width 1,024 in arrays of 16,000 entries
# took 21 ms so, and take 0.04 ms as they stand (plain JAX 0.12.2, one CPU). So the reversed order goes from `xr` to
# `re`, and a stage reads `re, im` and writes `xr, xi`, or the other way round: two stages a round, there and back,
# and for an odd number of stages one more and a copy. A stage's angles are every (width / 2 half)-th of the last
# stage's, so one table serves them all. They differ by powers of two alone, so the numbers are those of
# `cos(-pi a / half)` to the last bit.
"""
    chain_autocovariances(Z, m, n, means)

The chains' mean autocovariance at every lag at once, lag `t` in entry `t + 1`, with the divisor of
[`chain_autocovariance`](@ref): a radix-2 Fourier transform of each chain, `O(m n log n)` work where the direct
products of `n` lags take `O(m n^2)`.
"""
@traceable function chain_autocovariances(Z, m, n, means)
    width = 1
    while width < 2 * n
        width = 2 * width
    end
    re = zeros(4 * length(Z))
    im = zeros(4 * length(Z))
    xr = zeros(4 * length(Z))
    xi = zeros(4 * length(Z))
    cosines = zeros(2 * length(Z))
    sines = zeros(2 * length(Z))
    for a in 0:div(width, 2)-1
        angle = -3.141592653589793 * a / div(width, 2)
        cosines[a + 1] = cos(angle)
        sines[a + 1] = sin(angle)
    end
    ac = zeros(length(Z))
    for k in 1:m
        # `xr` holds what a pass transforms: the padded chain, then the power spectrum.
        for i in 1:n
            xr[i] = Z[(k - 1) * n + i] - means[k]
        end
        for i in n+1:width
            xr[i] = 0.0
        end
        for pass in 1:2
            j = 0
            for i in 1:width
                re[i] = xr[j + 1]
                im[i] = 0.0
                bit = div(width, 2)
                while (bit > 0) & (j >= bit)
                    j = j - bit
                    bit = div(bit, 2)
                end
                j = j + bit
            end
            half = 1
            while 2 * half < width
                for a in 0:half-1
                    wr = cosines[a * div(width, 2 * half) + 1]
                    wi = sines[a * div(width, 2 * half) + 1]
                    for b in 0:div(width, 2 * half)-1
                        left = 2 * half * b + a + 1
                        right = left + half
                        tr = wr * re[right] - wi * im[right]
                        ti = wr * im[right] + wi * re[right]
                        xr[right] = re[left] - tr
                        xi[right] = im[left] - ti
                        xr[left] = re[left] + tr
                        xi[left] = im[left] + ti
                    end
                end
                twice = 2 * half
                for a in 0:twice-1
                    wr = cosines[a * div(width, 2 * twice) + 1]
                    wi = sines[a * div(width, 2 * twice) + 1]
                    for b in 0:div(width, 2 * twice)-1
                        left = 2 * twice * b + a + 1
                        right = left + twice
                        tr = wr * xr[right] - wi * xi[right]
                        ti = wr * xi[right] + wi * xr[right]
                        re[right] = xr[left] - tr
                        im[right] = xi[left] - ti
                        re[left] = xr[left] + tr
                        im[left] = xi[left] + ti
                    end
                end
                half = 2 * twice
            end
            if half < width
                for a in 0:half-1
                    wr = cosines[a * div(width, 2 * half) + 1]
                    wi = sines[a * div(width, 2 * half) + 1]
                    for b in 0:div(width, 2 * half)-1
                        left = 2 * half * b + a + 1
                        right = left + half
                        tr = wr * re[right] - wi * im[right]
                        ti = wr * im[right] + wi * re[right]
                        xr[right] = re[left] - tr
                        xi[right] = im[left] - ti
                        xr[left] = re[left] + tr
                        xi[left] = im[left] + ti
                    end
                end
                for i in 1:width
                    re[i] = xr[i]
                    im[i] = xi[i]
                end
            end
            if pass == 1
                for i in 1:width
                    xr[i] = re[i] * re[i] + im[i] * im[i]
                end
            end
        end
        for i in 1:n
            ac[i] = ac[i] + re[i] / width / n / m
        end
    end
    ac
end

"""
    values_change(Z, N)

Whether `Z[1:N]` holds two different values: its largest is above its smallest. It is asked of the values
themselves, by comparisons alone and before any mean, so the answer is the same on every host and every target.
`false` for no values.

[`effective_sample_size`](@ref) and [`split_rhat`](@ref) give NaN where it is `false`. A sum of copies of one
number is not always exact, so their mean can differ from them in the last place, and arithmetic on that mean
finds a variance where there is none: sixty copies of `0.3`, added in order, have the mean `0.3000000000000004`.
"""
@traceable function values_change(Z, N)
    lowest = Inf
    highest = -Inf
    for i in 1:N
        x = 1.0 * Z[i]
        lowest = ifelse(x < lowest, x, lowest)
        highest = ifelse(x > highest, x, highest)
    end
    highest > lowest
end

"""
    chain_halves(Z, m, n)

Each of `m` chains of `n` draws cut in two, chain `k`'s draw `i` at `Z[(k - 1) n + i]`: `2 m` chains of `n ÷ 2`
draws in the first `2 m (n ÷ 2)` entries of a vector of `length(Z)`, the chains' first halves and then their
second halves. The middle draw of an odd `n` is left out.
"""
@traceable function chain_halves(Z, m, n)
    h = div(n, 2)
    S = zeros(length(Z))
    for k in 1:m
        for i in 1:h
            S[(k - 1) * h + i] = Z[(k - 1) * n + i]
            S[(m + k - 1) * h + i] = Z[(k - 1) * n + n - h + i]
        end
    end
    S
end

"""
    effective_sample_size(Z, m, n; maxlag = n)

The effective sample size of `m` chains of `n` draws, chain `k`'s draw `i` at `Z[(k - 1) n + i]`, by the rule of
MCMCDiagnosticTools 0.3.20: its `ess` with `kind = :basic` and `split_chains = 1`.

Which estimator this is:

- It is taken of the values in `Z` as they are given. Nothing is rank-normalized here and no chain is cut in two:
  [`coordinate_ess_rhat`](@ref) passes the halves ([`chain_halves`](@ref)) of the normal scores of the draws for
  the bulk, and of indicators for the tail.
- The autocorrelation at lag `t` is `1 - (W - c(t)) / V`, with `W` the mean variance within a chain, `V` the
  variance estimator of all chains ([`chain_variances`](@ref)) and `c(t)` the chains' mean autocovariance
  ([`chain_autocovariance`](@ref)).
- The autocorrelations are summed in pairs of lags: 0 and 1, 2 and 3, and so on. A pair at or below 0 ends the
  sum, and no pair counts for more than the pair before it, the first one included (Geyer's initial monotone
  sequence).
- The last lag is `min(maxlag, n - 4)`: a pair is summed if its first lag is at least 2 below it. The `n - 4` is
  the library's own bound, whatever `maxlag` is. By default every lag up to it is summed. The library's default
  is `maxlag = 250`, which gives a larger result for chains whose autocorrelation reaches further.
- After the last pair summed, the autocorrelation at the next even lag is added once if it is above 0. With a last
  lag of 1 nothing is added.
- The result is `m n / tau`, with `tau` twice the sum of the pairs, plus that one autocorrelation, less 1. `tau`
  is at least `1 / log10(m n)`, as in Stan's estimator, so the result is never negative and at most
  `m n log10(m n)`.

The result is NaN, for no number:

- for `n` below 5, where the library gives none, and for `maxlag` below 1, which the library refuses;
- for values that never change ([`values_change`](@ref)). This is the one answer of this function that is not
  the library's. The library asks nothing and leaves it to its arithmetic, which gives NaN where the mean of the
  values is exact and a number where it is not: 4.15 for 4 chains of 60 copies of `0.3`, on the processor that
  recorded test/diagnostics_reference_values.jl;
- where a value is NaN.

Chains that are each constant and differ from one another are not such a case. Every autocorrelation is 1 there,
the sum runs to the last lag, and the result is a small number, as the library's is.
"""
@traceable function effective_sample_size(Z, m, n; maxlag = n)
    varies = values_change(Z, m * n)
    stats = chain_variances(Z, m, n)
    within = stats[1]
    estimator = stats[2]
    means = stats[3]
    last_lag = min(maxlag, n - 4)
    # The first pair, lags 0 and 1. `running` is the last pair counted: the next one counts for no more.
    rho1 = 1.0 - (within - chain_autocovariance(Z, m, n, means, 1)) / estimator
    running = 1.0 + rho1
    total = running
    # The even lag after the last pair counted.
    at = 2
    going = true
    # Short sequences end cheaply with direct products. Bound their number independently of the prefix length.
    transformed = false
    ac = zeros(length(Z))
    for i in 1:div(n, 2)
        going = going & (2 * i < last_lag - 1)
        if going
            if i < 32
                cov_even = chain_autocovariance(Z, m, n, means, 2 * i)
                cov_odd = chain_autocovariance(Z, m, n, means, 2 * i + 1)
            else
                if i == 32
                    ac = chain_autocovariances(Z, m, n, means)
                    transformed = true
                end
                cov_even = ac[2 * i + 1]
                cov_odd = ac[2 * i + 2]
            end
            even = 1.0 - (within - cov_even) / estimator
            odd = 1.0 - (within - cov_odd) / estimator
            pair = even + odd
            going = pair > 0.0
            running = ifelse(going & (pair < running), pair, running)
            total = ifelse(going, total + running, total)
            at = ifelse(going, 2 * i + 2, at)
        end
    end
    # The autocorrelation at that even lag, once, and only if it is above 0. A NaN is not at or below 0 and stays.
    single = 0.0
    if last_lag > 1
        if transformed
            cov_at = ac[at + 1]
        else
            cov_at = chain_autocovariance(Z, m, n, means, at)
        end
        rho_at = 1.0 - (within - cov_at) / estimator
        single = ifelse(rho_at <= 0.0, 0.0, rho_at)
    end
    tau = 2.0 * total + single - 1.0
    # The lower bound of Stan's estimator, `1 / log10(m n)`, with `log(10)` as a literal so that every target needs
    # `log` alone. A comparison and not a `max`: a NaN fails it on every target and stays a NaN, where a `max` that
    # is emitted as C's `fmax` returns the bound for a NaN, and values with a NaN would get the largest result.
    bound = 2.302585092994046 / log(1.0 * m * n)
    tau = ifelse(tau < bound, bound, tau)
    ifelse(varies & (n > 4) & (maxlag >= 1), m * n / tau, NaN)
end

"""
    split_rhat(Z, m, n)

The split R-hat of `m` chains of `n` draws, chain `k`'s draw `i` at `Z[(k - 1) n + i]`, by the estimator of numpyro
0.22's `split_gelman_rubin`: each chain's first and last `n ÷ 2` draws count as two chains
([`chain_halves`](@ref)), so the middle draw of an odd `n` is left out, and the result is the square root of the
variance estimator over the mean within-chain variance of those `2 m` chains.

It is taken of the values in `Z` as they are given. Nothing is rank-normalized or folded here:
[`coordinate_ess_rhat`](@ref) passes the normal scores of the draws and of their distance from the median, and
takes the larger of the two.

NaN if the values in those halves never change ([`values_change`](@ref)). Chains that are each constant and
differ from one another have a variance within of 0, or of rounding where a mean is not exact: the result is then
an infinity or a very large number.
"""
@traceable function split_rhat(Z, m, n)
    h = div(n, 2)
    S = chain_halves(Z, m, n)
    stats = chain_variances(S, 2 * m, h)
    ifelse(values_change(S, 2 * m * h), sqrt(stats[2] / stats[1]), NaN)
end

"""
    linear_quantile(v, o, q, n)

The quantile at `q` of `v[1:n]`, given the order `o` that sorts it, as numpy's `quantile` with method "linear":
the values on either side of position `(n - 1) q`, mixed as numpy's `_lerp` mixes them. A `Float32` value is made
a `Float64` before the two are mixed.

Where the position is a whole number, the quantile is the value at that position itself, natively and in every
emitted program: the rest of the position is then taken as zero, whatever the subtraction gives.
"""
@traceable function linear_quantile(v, o, q, n)
    at = (n - 1) * q
    below = 0
    for k in 1:n-1
        if k <= at
            below = k
        end
    end
    # A compiled program may take the product above and this subtraction in one step. At a position that is a whole
    # number the rest would then be the rounding of the product and not zero, and the quantile no value of `v`.
    gamma = ifelse(at <= below, 0.0, at - below)
    i = below + 1
    j = min(i + 1, n)
    a = 1.0 * v[o[i]]
    b = 1.0 * v[o[j]]
    diff = b - a
    ifelse(gamma >= 0.5, b - diff * (1.0 - gamma), a + diff * gamma)
end

"""
    coordinate_ess_rhat(V, m, n; maxlag = n)

`(bulk, tail, rhat)` of one coordinate of `m` chains of `n` draws, `V[1:m n]` chain by chain; entries of `V` after
those are not read, and one chain alone (`m = 1`) is allowed. The two ESS are those of MCMCDiagnosticTools 0.3.20
(`ess` with `kind = :bulk` and `kind = :tail`) with every lag summed, and the R-hat is its `rhat` with
`kind = :rank`, apart from the two answers named below.

- `bulk`: the [`effective_sample_size`](@ref) of the normal scores of the draws ([`rank_normal_scores`](@ref)),
  each chain cut in two ([`chain_halves`](@ref)). The ranks are of all draws and the cut comes after them, so the
  middle draw of an odd `n` has a rank and is then left out.
- `tail`: the smaller effective sample size of two indicators, each chain cut in two: of a draw at or below the 5%
  quantile, and of a draw at or below the 95% quantile ([`linear_quantile`](@ref), of all draws).
- `rhat`: the larger [`split_rhat`](@ref) of the normal scores of the draws and of the normal scores of their
  distance from the median.

`maxlag` is the last lag of the three sums, as [`effective_sample_size`](@ref) takes it. By default every lag is
summed. The library's default is 250.

The two ESS are NaN for fewer than ten draws a chain: a half must have five. Each of the three is NaN where its
parts are, as for a coordinate that never changes, which is asked of its values ([`values_change`](@ref)). The
values of `V[1:m n]` must be finite; see [`worst_ess_rhat`](@ref) for input that may not be.

Two answers are not the library's:

- A coordinate that never changes gives NaN, where the library's arithmetic can give a number
  ([`effective_sample_size`](@ref)).
- Where the 95% quantile of all draws is one of the draws, that draw is at or below the quantile and counts for
  the upper tail. The quantile is a draw where `m n - 1` is a multiple of 20, which needs an odd `m` and an odd
  `n`. The library marks a draw with Julia's `quantile`, whose position `m n * 0.95 + (1 - 0.95)` comes out a
  last place below the whole number for some of these totals, 41 and 61 among them (Julia 1.10). Its quantile is
  then mixed from the draw and the one below it and mostly comes out just below the draw, the draw is not
  marked, and its tail ESS is that of another indicator. The lower tail is the same in both.
  test/diagnostics_reference_values_more.jl has the library's numbers for six such coordinates. The difference
  is that of Julia 1.10: a later `quantile` takes the position in one rounding (`fma`, Statistics 1.11.5), which
  gives the whole number, and the draw is then marked there too. That was read and not run.

`V` holds `Float64` or `Float32` values. The arithmetic is `Float64` for both, so `Float32` values give the result
of the same values as `Float64`.
"""
@traceable function coordinate_ess_rhat(V, m, n; maxlag = n)
    N = m * n
    h = div(n, 2)
    o = prefix_sortperm(V, N)
    z = rank_normal_scores(V, o, N)
    z_halves = chain_halves(z, m, n)
    bulk = effective_sample_size(z_halves, 2 * m, h; maxlag)
    lo = linear_quantile(V, o, 0.05, N)
    hi = linear_quantile(V, o, 0.95, N)
    # Both indicators are of a draw at or below its quantile, the library's `x .≤ quantile(x, p)` for either tail.
    lower = zeros(length(V))
    upper = zeros(length(V))
    for i in 1:N
        lower[i] = ifelse(V[i] <= lo, 1.0, 0.0)
        upper[i] = ifelse(V[i] <= hi, 1.0, 0.0)
    end
    lower_halves = chain_halves(lower, m, n)
    upper_halves = chain_halves(upper, m, n)
    tail_lo = effective_sample_size(lower_halves, 2 * m, h; maxlag)
    tail_hi = effective_sample_size(upper_halves, 2 * m, h; maxlag)
    tail = ifelse(isnan(tail_lo) | isnan(tail_hi), NaN, min(tail_lo, tail_hi))
    # The median of all draws, for the folded scores of the R-hat.
    half = div(N, 2)
    a = 1.0 * V[o[max(half, 1)]]
    b = 1.0 * V[o[half + 1]]
    middle = ifelse(2 * half == N, (a + b) / 2, b)
    folded = zeros(length(V))
    for i in 1:N
        folded[i] = abs(V[i] - middle)
    end
    fo = prefix_sortperm(folded, N)
    zf = rank_normal_scores(folded, fo, N)
    r1 = split_rhat(z, m, n)
    r2 = split_rhat(zf, m, n)
    rhat = ifelse(isnan(r1) | isnan(r2), NaN, max(r1, r2))
    (bulk, tail, rhat)
end

"""
    worst_ess_rhat(draws, counted, n; maxlag = n)

`(bulk, tail, rhat, finite)` over every coordinate of the saved `draws`: the smallest bulk ESS, the smallest
tail ESS and the largest rank-normalized R-hat ([`coordinate_ess_rhat`](@ref), which takes `maxlag`), and whether
every value read is finite.

`draws` is an `AbstractMatrix` with a coordinate a row and the chains side by side: with `C = length(counted)`
chains and `capacity = size(draws, 2) ÷ C` columns a chain, chain `c`'s draws are columns
`(c - 1) capacity + 1, …`. Only the first `n` draws of each chain `c` with `counted[c]` are read, one entry at a
time, so `draws` can be a lazy view over a longer history, and the working memory is that of one coordinate. `n` is
a run-time number. The entries are `Float64` or `Float32`; each is made a `Float64` as it is read, so `Float32`
draws give the result of the same values as `Float64`.

`bulk` and `tail` are NaN if any coordinate's is (numpy's `min`); `rhat` is the largest over the coordinates where
it is a number (numpy's `nanmax`) and NaN if none is. So one coordinate that never changes makes `bulk` and `tail`
NaN, and a rule that waits for them to reach a number does not end. A caller that knows why a coordinate of its
model is constant leaves it out of `draws`. A value that is not finite is reported, not judged: `finite`
is `false`, and the other three then cover only the coordinates before the first one with such a value. Which
chains count, how short a chain may be and what a non-finite value means are the caller's rules.
"""
@traceable function worst_ess_rhat(draws, counted, n; maxlag = n)
    d = size(draws, 1)
    C = length(counted)
    capacity = div(size(draws, 2), C)
    m = 0
    for c in 1:C
        m = m + ifelse(counted[c], 1, 0)
    end
    N = m * n
    finite = true
    bulk = Inf
    tail = Inf
    bulk_nan = false
    tail_nan = false
    rhat = -Inf
    rhat_any = false
    V = zeros(size(draws, 2))
    for j in 1:d
        k = 0
        for c in 1:C
            if counted[c]
                for i in 1:n
                    x = draws[j, (c - 1) * capacity + i]
                    finite = finite & isfinite(x)
                    V[k * n + i] = x
                end
                k = k + 1
            end
        end
        if finite
            got = coordinate_ess_rhat(V, m, n; maxlag)
            bulk_nan = bulk_nan | isnan(got[1])
            tail_nan = tail_nan | isnan(got[2])
            bulk = ifelse(isnan(got[1]), bulk, min(bulk, got[1]))
            tail = ifelse(isnan(got[2]), tail, min(tail, got[2]))
            if !isnan(got[3])
                rhat = max(rhat, got[3])
                rhat_any = true
            end
        end
    end
    (ifelse(bulk_nan, NaN, bulk), ifelse(tail_nan, NaN, tail), ifelse(rhat_any, rhat, NaN), finite)
end

@kernel ess_rhat_point(draws, counted, n) = begin
    got = worst_ess_rhat(draws, counted, n)
    ess_bulk = got[1] + 0.0
    ess_tail = got[2] + 0.0
    rhat = got[3] + 0.0
    finite = got[4] & true
end

"""
    ess_rhat_point

[`worst_ess_rhat`](@ref) as a kernel: saved draws as a state, with the inputs `draws`, `counted` and `n` as that
function takes them, and the fields `ess_bulk`, `ess_tail`, `rhat` and `finite` that it gives for them. Every
lag is summed: the kernel has no input for `maxlag`.

- [`ess_rhat_method`](@ref) is the method on it.
- ReactiveKernels emits it on its own, with `have = (:draws, :counted, :n)` and the four fields as the results of
  `jax_source` or `cpp_source`.
- A state of your own holds it under a name in its equations, `look = ess_rhat_point(draws, counted, n)`, and
  reads `look.rhat` there. `compile_state_transition` of that state needs the hint
  `hints = (; look = (; got = (0.0, 0.0, 0.0, true)))`; without it the method is not built, and the error asks
  for a hint. The numbers are computed again only after `draws`, `counted` or `n` changed and something reads them.
- Why the hint: `got` is the field of this kernel that holds the four results of [`worst_ess_rhat`](@ref). The
  layout of a state is found from its equations without running them, and a call of a function that takes arrays
  tells it nothing, so that field needs an example. The four fields above follow from it.
- A state can also call the function in an equation of its own, as this kernel does:
  `look = worst_ess_rhat(draws, counted, n)`, with `look[1]` to `look[4]` for the results. Its hint is under the
  state's own name, `hints = (; look = (0.0, 0.0, 0.0, true))`, and names nothing of this kernel.
"""
ess_rhat_point
