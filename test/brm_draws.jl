# The draws of an exported method, held in distribution against the model's
# known posterior. Included by test/brm_export.jl, whose sets own the exports;
# test/brm_draws.py fits a bundle and writes its admitted draws.
#
# What is compared, for each case:
#
# - The reference is the model's exact posterior, written here from the
#   model's statement and never from the method: no sampler's draws, so it has
#   no Monte Carlo error of its own. Its hand-written log density must differ
#   from the native target by a constant (`constant_gap`, below 1e-9).
# - The statistic: every draw is whitened by the reference, that is, taken
#   through the reference's own map to independent standard normals. For a
#   Gaussian posterior that is w = L \ (q - mean), with L L' the covariance.
#   For the posterior with a group scale it is the normal score of the log of
#   the scale under its exact distribution, then the other coordinates
#   through their Gaussian given the scale. Under the reference every mean of
#   w_i is 0, every mean of w_i^2 is 1 and every mean of w_i w_j is 0. All of
#   them are compared: 5 for two coordinates, 14 for four. The second case
#   adds two tail shares of the log of its group scale, and the third
#   compares the same 16 quantities as the second.
# - Why not a linear map in the second case: whitened by its mean and
#   covariance alone, that posterior's coordinates have long tails (one of
#   them reaches 16 in 200,000 independent draws of the reference), a mean of
#   their squares is far from normal at any number of draws a test can pay
#   for, and "5 standard errors" would say little about how often a correct
#   sampler fails.
# - The tolerance: `DRAWS_Z` = 5 standard errors, sqrt(v / ESS). v is the
#   variance of the averaged quantity under the reference, exact: 1 for a
#   mean and for a product, 2 for a square, p (1 - p) for a share. ESS is the
#   package's `effective_sample_size` of that quantity over the admitted
#   chains, and at most the number of draws.
# - How often a correct sampler fails: one comparison is outside 5 standard
#   errors with probability 5.7e-7 where the mean of the draws is normal, and
#   up to 1.5e-6 for a square at an ESS of 1000 (a scaled chi-square, by the
#   Wilson-Hilferty approximation; 6.7e-7 at 8000). The 21 comparisons of the
#   first two cases together: about 1.5e-5, one in 70,000. The third case
#   keeps the chains that finish first. Leaving out, every time, the chain
#   with the largest mean moves a kept mean most: by 0.6 of its standard
#   error, and outside 5 standard errors with probability 1.1e-6. No rule
#   gives a comparison more than 2.3e-6, which is the rule that leaves out
#   the chain at whichever end is further: 3.7e-5 for the case's 16
#   comparisons, and about 5.2e-5 for all 37, one in 19,000. The quorum
#   leaves a chain out by its time and not by its values, so nothing says
#   which rule it is nearer to; that number holds whatever it does. It is
#   the chance of the 37 deviations alone, with every ESS taken as known. An
#   estimated ESS has an error of its own, some 4 % to 9 % at 16,000 draws
#   by a rough estimate, which moves the 5 by half of that and raises the
#   chance by a tenth to a half. None of these numbers was counted on a
#   chain's start: they are of draws from the reference, so another start
#   leaves them as they are. Each fit must also end: the first two with
#   every chain admitted, the third with a start from Pathfinder for every
#   chain and with three of its four chains admitted. And each fit's
#   diagnostics must read `ok`, or `unchecked` for a chain that was left
#   out. No number says how often a correct fit does all of that. The seeds
#   are fixed, so a run
#   repeats on one machine, and there the chance is for each change that
#   moves the random stream. No run has shown that two machines give one fit
#   the same draws; where they do not, the chance is for each run.
# - What it can catch: a comparison fails nine times in ten once the truth is
#   5 + 1.28 = 6.28 standard errors from the reference. For a mean that is
#   6.28 / sqrt(ESS) standard deviations, for a variance 6.28 sqrt(2 / ESS) of
#   itself. Each set says what that is for its case. A sampler that is wrong
#   by less passes. Each run prints every ESS, so the smallest fault it would
#   have caught can be read off its log. For a variance and a share the two
#   sides differ, because the fault changes the spread of the estimate too: at
#   an ESS of 2000 a variance 20 % too small is caught 95 times in 100 and one
#   20 % too large 86 times.
# - The first case's posterior has a correlation of -0.78 between its two
#   coefficients, so the entries of the dense metric off its diagonal have
#   work, and a fault in how they are used can move the draws. A metric
#   with other entries than the posterior asks for, used the same way in
#   the momenta and in the energy, still draws from the posterior, more
#   slowly: the log shows more rounds, and perhaps a smaller ESS, and the
#   case fails only below the floor.
# - That the cells of the second case adapted is held chain by chain: each
#   chain ends with both controls away from their start, 0. A count from the
#   model says that a right chain does: under the posterior the candidate 0
#   is the worst of the eleven for either cell, and a selection over 30
#   independent draws of the posterior picked it for a cell in none of
#   666,000 trials. test/brm_export.jl has the numbers and what the count
#   does not cover. Where the controls end is not held: each chain's
#   controls after the warm-up and its count of centring updates are
#   printed.
# - Chains that are copies of one another would pass most of the time, since
#   the ESS counts them as separate chains. `hold_draws` holds that no two
#   chains have the same draws.
# - What a failure shows: a whitened quantity is a score, and no quantity of
#   the model. Where a comparison fails, the run also prints each coordinate's
#   mean and standard deviation over the draws beside the reference's. Those
#   lines are printed and not held.
# - The estimator of the tolerance cannot hide a fault. An ESS estimated too
#   high narrows the tolerance: the test gets stricter. One estimated too low
#   widens it, and no further than `DRAWS_ESS_FLOOR` allows, because every
#   comparison also requires its ESS to be at least that: 5 sqrt(v / 1000).
#   The floor never goes down; where an ESS is below twice the floor (the
#   printed line says so), the number of draws goes up.
#
# The first two cases are a model without centring cells as `:fixed_dense` and a
# model with cells as `:warmuphmc` with adaptive centring. They cover both
# kinds and both sorts of model, on exports that test/brm_export.jl makes
# anyway, and they confound the two: when only the second fails, the first
# thing to run by hand is the first model as `:warmuphmc`, which tells the
# warm-up method from the cells.
#
# Both are fitted with two settings that are not a bundle's defaults: every
# chain must finish, and all start at the export's point. A third case fits
# the second export once more as `WarmupHMCBundle(directory)` does by itself:
# each chain starts at a draw of Pathfinder, and the fit ends once three of
# four chains are admitted. It is held to the second case's reference. When
# only the third fails, the fault is in what those two settings add: the
# start, which chains are kept, or how the draws of three chains are read
# back. The selection alone cannot fail it, by the bound above. The 16
# comparisons read the kept chains alone. A chain that settled somewhere
# else and was left out shows in the fit's diagnostics, which the script
# prints and holds for every fit: their status is `ok`, or `unchecked` where
# a chain that was left out could not be judged. A diagnostics call that
# throws returns the status `error`, and fails there.
using LinearAlgebra, Random

const DRAWS_Z = 5.0
const DRAWS_ESS_FLOOR = 1000.0

"""
The largest minus the smallest of `f(q) - g(q)` over a few points: zero for
two log densities that differ by a constant. Values only.
"""
function constant_gap(f, g, dimension; points=6, scale=0.7, seed=5)
    rng = Xoshiro(seed)
    gaps = map(1:points) do _
        q = scale .* randn(rng, dimension)
        f(q) - g(q)
    end
    maximum(gaps) - minimum(gaps)
end

"""
The posterior of `y ~ Normal(X b, sigma)` with `b[j] ~ Normal(prior_mean[j], prior_sd[j])`
and a known `sigma`: Gaussian, precision `X'X / sigma^2` plus the prior's.
`white(q)` is `L \\ (q - mean)`, standard normal under the posterior. `mean`
and `sd` are each coordinate's, for the lines a failed comparison prints.
"""
function linear_reference(X, y, sigma, prior_mean, prior_sd)
    covariance = Matrix(inv(Symmetric(X' * X ./ sigma^2 + Diagonal(1 ./ prior_sd .^ 2))))
    centre = covariance * (X' * y ./ sigma^2 .+ prior_mean ./ prior_sd .^ 2)
    L = cholesky(Symmetric(covariance)).L
    logdensity = q -> sum(logpdf.(Normal.(X * q, sigma), y)) + sum(logpdf.(Normal.(prior_mean, prior_sd), q))
    (; mean=centre, sd=sqrt.(diag(covariance)), covariance, logdensity, white=q -> L \ (q - centre),
        names=["w$i" for i in eachindex(centre)])
end

"""
The posterior of a model with one group scale,

    y[i] ~ Normal(a + tau z[group[i]], sigma),  a ~ Normal(a_mean, a_sd),
    tau ~ Exponential(1),  z[g] ~ Normal(0, 1),

in the coordinates `(a, log tau, z[1], ..., z[G])`. Given `s = log tau` the
others are jointly Gaussian, with precision `P` and linear term `b`, and `s`
has the density

    p(s | y) ∝ det(P)^(-1/2) exp(b' P^-1 b / 2 - tau) tau.

`white(q)` takes a point through that factorisation to independent standard
normals: first the normal score of `s`, the standard normal's quantile at the
share of the posterior below `s`; then `L \\ ((a, z) - m)` with `m` and `L L'`
the mean and covariance of the Gaussian given `s`, in closed form at the
point's own `s`. The share below `s` is an integral over `s`, taken with the
trapezoid rule on `grid` and read between its points on a straight line: the
density is smooth, and it must be below 1e-12 of its largest value at both
ends of the grid, or this function throws. `tails` are the points of `s` with
10 % of the posterior below and above. `mean` and `sd` are each coordinate's
mean and standard deviation, summed over the same grid, for the lines a
failed comparison prints.

`logdensity` is the same posterior as a function of the coordinates, up to a
constant, written from the model's statement and not from the factors above;
`factored` is the density of `s` times the Gaussian given `s`, from the very
parts that `white` uses. The two must differ by a constant, which holds the
map to the statement.
"""
function group_scale_reference(y, group, sigma, a_mean, a_sd; grid=range(-40.0, 8.0; step=0.002))
    G = maximum(group)
    membership = [Float64(group[i] == g) for i in eachindex(y), g in 1:G]
    prior_precision = Diagonal([1 / a_sd^2; ones(G)])
    prior_mean = [a_mean; zeros(G)]
    others = [1; 3:G + 2]
    # The Gaussian of (a, z) given s, and the log of the density of s up to a constant.
    function given(s)
        tau = exp(s)
        A = hcat(ones(length(y)), tau .* membership)
        P = Symmetric(A' * A ./ sigma^2 + prior_precision)
        b = A' * y ./ sigma^2 + prior_precision * prior_mean
        S = Matrix(inv(P))
        m = S * b
        (; mean=m, covariance=S, log_weight=-logdet(P) / 2 + dot(b, m) / 2 - tau + s)
    end
    parts = [given(s) for s in grid]
    log_weights = [part.log_weight for part in parts]
    weights = exp.(log_weights .- maximum(log_weights))
    max(weights[1], weights[end]) < 1e-12 || error("the grid ends where the density of the log scale is not negligible")
    weights[1] /= 2
    weights[end] /= 2
    weights ./= sum(weights)
    # Each coordinate's first and second moment: those of the Gaussian given s, summed over s.
    moment, square = zeros(G + 2), zeros(G + 2)
    for (weight, s, part) in zip(weights, grid, parts)
        moment[others] .+= weight .* part.mean
        square[others] .+= weight .* (diag(part.covariance) .+ part.mean .^ 2)
        moment[2] += weight * s
        square[2] += weight * s^2
    end
    # The share of the posterior below each grid point: a point's own weight counts half.
    below = cumsum(weights) .- weights ./ 2
    function share(s)
        x = clamp((s - first(grid)) / step(grid), 0.0, length(grid) - 1.0)
        k = min(floor(Int, x) + 1, length(grid) - 1)
        below[k] + (x - (k - 1)) * (below[k + 1] - below[k])
    end
    function point(p)
        k = searchsortedfirst(below, p)
        grid[k - 1] + (p - below[k - 1]) / (below[k] - below[k - 1]) * step(grid)
    end
    white = q -> begin
        part = given(q[2])
        # A share of 0 or 1 has no normal score: a draw that far out stays finite and fails by its square.
        score = quantile(Normal(), clamp(share(q[2]), 1e-300, prevfloat(1.0)))
        [score; cholesky(Symmetric(part.covariance)).L \ (q[others] - part.mean)]
    end
    logdensity = q -> begin
        a, s, z = q[1], q[2], q[3:end]
        tau = exp(s)
        sum(logpdf.(Normal.(a .+ tau .* z[group], sigma), y)) + logpdf(Normal(a_mean, a_sd), a) +
            logpdf(Exponential(1), tau) + s + sum(logpdf.(Normal(0, 1), z))
    end
    factored = q -> begin
        part = given(q[2])
        part.log_weight + logpdf(MvNormal(part.mean, Symmetric(part.covariance)), q[others])
    end
    names = ["score of log tau"; "a given tau"; ["z$g given tau and those before" for g in 1:G]]
    (; logdensity, factored, white, names, tails=(point(0.1), point(0.9)), mean=moment,
        sd=sqrt.(square .- moment .^ 2))
end

"""
Every first and second moment of the draws (coordinates × draws) whitened by
`reference`: the averaged values, what their mean is under the reference, and
their variance there (standard normals: 1 for a mean and a product, 2 for a
square).
"""
function whitened_moments(draws, reference)
    white = reduce(hcat, map(reference.white, eachcol(draws)))
    names = reference.names
    rows = []
    for i in eachindex(names)
        push!(rows, (; name=names[i], values=white[i, :], exact=0.0, variance=1.0))
        for j in i:length(names)
            push!(rows, (; name=i == j ? "square of ($(names[i]))" : "($(names[i])) × ($(names[j]))",
                values=white[i, :] .* white[j, :], exact=Float64(i == j), variance=i == j ? 2.0 : 1.0))
        end
    end
    rows
end

"""
The shares of the draws of one coordinate below the reference's 10 % point
and above its 90 % point: each 0.1 under the reference, an indicator's
variance 0.1 × 0.9. A region of that coordinate that a sampler does not
reach shows here where the second moments may still be within tolerance.
"""
tail_shares(values, name, (low, high)) = [
    (; name="share of $name below its 10 % point", values=Float64.(values .< low), exact=0.1, variance=0.09),
    (; name="share of $name above its 90 % point", values=Float64.(values .> high), exact=0.1, variance=0.09)]

"The coordinates × draws of `fit`, the record that test/brm_draws.py writes, chain after chain."
fit_draws(fit) = reduce(hcat, [Float64.(row) for row in fit["draws"]])

"""
Hold every row of `rows` (`whitened_moments`, `tail_shares`) to the reference:
its mean over the draws within `DRAWS_Z` standard errors of the exact value,
and its effective sample size at least `DRAWS_ESS_FLOOR`. Prints each row, so
a run's log has every ESS and every deviation. Where a row fails, it also
prints the mean and standard deviation of each of the model's coordinates
over the draws beside those of `reference` (`mean`, `sd`): printed, not held.
It also holds that no two chains have the same draws: the ESS would count
copies as separate chains.
"""
function hold_draws(label, fit, rows, reference)
    chains, n = length(fit["lengths"]), Int(fit["lengths"][1])
    @test (label, all(==(n), fit["lengths"])) == (label, true)
    total = chains * n
    all(==(n), fit["lengths"]) && let draws = fit_draws(fit)
        @test (label, :chains_differ, allunique([draws[:, (c - 1) * n + 1:c * n] for c in 1:chains])) ==
            (label, :chains_differ, true)
    end
    println("draws of ", label, ": ", chains, " chains of ", n, ", chains ", fit["statuses"], ", ", fit["rounds"],
            " rounds, seconds ", fit["timing"])
    failed, least, least_name = false, Inf, ""
    for row in rows
        ess = effective_sample_size(row.values, chains, n)
        ess < least && ((least, least_name) = (ess, row.name))
        estimate = sum(row.values) / total
        deviation = (estimate - row.exact) / sqrt(row.variance / min(ess, total))
        println("  ", rpad(row.name, 58), " mean ", rpad(round(estimate; digits=4), 8), " exact ", row.exact,
                "  ESS ", rpad(round(ess; digits=0), 8), " standard errors ", round(deviation; digits=2),
                ess < 2 * DRAWS_ESS_FLOOR ? "  (ESS below twice the floor: raise the draws)" : "")
        @test (label, row.name, :ess, ess >= DRAWS_ESS_FLOOR) == (label, row.name, :ess, true)
        @test (label, row.name, :deviation, abs(deviation) <= DRAWS_Z) == (label, row.name, :deviation, true)
        failed |= !(ess >= DRAWS_ESS_FLOOR && abs(deviation) <= DRAWS_Z)
    end
    isempty(rows) || println("  the least ESS of ", label, ": ", round(least; digits=0), " (", least_name, "), of ", total,
            " draws; the floor is ", DRAWS_ESS_FLOOR, ", and below ", 2 * DRAWS_ESS_FLOOR, " the draws go up")
    failed || return
    println("  a comparison of ", label, " failed. The model's coordinates, the draws beside the reference (not held):")
    draws = fit_draws(fit)
    for (i, name) in enumerate(fit["names"])
        centre = sum(draws[i, :]) / total
        spread = sqrt(sum(abs2, draws[i, :] .- centre) / (total - 1))
        println("  ", rpad(name, 24), " mean ", rpad(round(centre; digits=4), 9), " sd ", rpad(round(spread; digits=4), 9),
                " reference: mean ", rpad(round(reference.mean[i]; digits=4), 9), " sd ", round(reference.sd[i]; digits=4))
    end
end

"""
Fit the export in `dir` with test/brm_draws.py and return its record, or
`nothing` where the fit failed. `rkm_fits` imports `treebars`, which ships in
Treebars.jl's `python` directory. Prints the seconds of the script's whole
process: the start of Python, the compilation and the fit. With `defaults`
the script makes the bundle of a `warmuphmc` export without a setting, so the
fit has Pathfinder's start and ends once all chains but one are admitted.
"""
function exported_draws(python, dir; chains, draws, seed, defaults=false)
    output = mktempdir()
    script = joinpath(@__DIR__, "brm_draws.py")
    treebars = joinpath(pkgdir(ReactiveKernelMethods.Treebars), "python")
    path = join(filter(!isempty, [treebars, get(ENV, "PYTHONPATH", "")]), ':')
    settings = defaults ? ["defaults"] : String[]
    command = addenv(`$python -B $script $dir $output $chains $draws $seed $settings`,
        "JAX_PLATFORMS" => "cpu", "PYTHONPATH" => path)
    seconds = @elapsed passed = success(pipeline(command; stdout, stderr))
    println("test/brm_draws.py, ", chains, " chains of ", draws, " draws", defaults ? ", the bundle's defaults" : "",
            ": ", round(seconds; digits=1),
            " s for its whole process", passed ? "" : ", which failed")
    passed || return nothing
    JSON.parsefile(joinpath(output, "draws.json"))
end
