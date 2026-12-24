# The starts of `pathfinder_start_method` beside those of WarmupHMC's own default `init`, in distribution.
# Usage: julia --startup-file=no --project=test test/warmuphmc_pathfinder.jl
#
# Run by hand, and not by test/runtests.jl: both follow the same rules on random numbers and line searches of their
# own, so only many starts of each say whether they agree. test/pathfinder_start.jl holds the rules one by one. Each
# side gives 200 starts for a target. A bound on a difference is several standard errors of it, and a count of ours
# may exceed WarmupHMC's by three standard errors.
module TestWarmupHMCPathfinder

using Test, LinearAlgebra, Random, ReactiveKernelMethods
import LogDensityProblems as LDP
import WarmupHMC as WH

const STARTS = 200
average(x) = sum(x) / length(x)
middle(x) = (s = sort(vec(x)); n = length(s); (s[(n + 1) ÷ 2] + s[n ÷ 2 + 1]) / 2)
# Three standard errors of the difference of two counts among `STARTS` starts each.
noise(a, b) = (p = (a + b) / 2STARTS; 3 * sqrt(2 * STARTS * p * (1 - p)))

struct Gaussian
    precision::Matrix{Float64}
end
LDP.dimension(g::Gaussian) = size(g.precision, 1)
LDP.capabilities(::Type{Gaussian}) = LDP.LogDensityOrder{1}()
LDP.logdensity(g::Gaussian, x) = -dot(x, g.precision, x) / 2
LDP.logdensity_and_gradient(g::Gaussian, x) = (LDP.logdensity(g, x), -(g.precision * x))

# Groups with a mean and a log standard deviation each, non-centred. The density rises slowly, without a bound, as
# one of the two log scales falls: a path can end in such a tail at -100 and beyond, where there is hardly any mass.
# It is the target of WarmupHMC's own test of its paths, `test/pathfinder_paths.jl`.
struct ScaleEffectPanel
    y::Matrix{Float64}
end
function ScaleEffectPanel(rng::AbstractRNG; groups=37, n=60)
    z, w = randn(rng, groups), randn(rng, groups)
    ScaleEffectPanel([0.7 + 0.3z[j] + exp(-0.5 + 0.4w[j]) * randn(rng) for _ in 1:n, j in 1:groups])
end
LDP.dimension(p::ScaleEffectPanel) = 4 + 2 * size(p.y, 2)
LDP.capabilities(::Type{ScaleEffectPanel}) = LDP.LogDensityOrder{1}()
LDP.logdensity(p::ScaleEffectPanel, x) = first(LDP.logdensity_and_gradient(p, x))
function LDP.logdensity_and_gradient(p::ScaleEffectPanel, x)
    J = size(p.y, 2)
    mean, level, log_between, log_spread = x[1], x[2], x[3], x[4]
    between, spread = exp(log_between), exp(log_spread)
    z, w = view(x, 5:4+J), view(x, 5+J:4+2J)
    value = -mean^2 / 2 - level^2 / (2 * 1.5^2) + (log_between - between) + (log_spread - spread) -
        sum(abs2, z) / 2 - sum(abs2, w) / 2
    gradient = -x
    gradient[2:4] .= (-level / 1.5^2, 1 - between, 1 - spread)
    for j in 1:J
        log_scale = level + spread * w[j]
        for i in axes(p.y, 1)
            r = (p.y[i, j] - mean - between * z[j]) * exp(-log_scale)
            value += -r^2 / 2 - log_scale
            along_mean, along_scale = r * exp(-log_scale), r^2 - 1
            gradient[1] += along_mean
            gradient[2] += along_scale
            gradient[3] += along_mean * between * z[j]
            gradient[4] += along_scale * spread * w[j]
            gradient[4+j] += along_mean * between
            gradient[4+J+j] += along_scale * spread
        end
    end
    value, gradient
end
lost(position) = any(<(-15), position[3:4])

# The method of this package for a target, and its starts: `usable`, `refused`, `evaluations`, the point and the
# metric's diagonal.
start_method(target) = prepare_julia(pathfinder_start_method(; position=zeros(LDP.dimension(target)),
    value_and_gradient=(x, control) -> LDP.logdensity_and_gradient(target, x), rng=random_stream(0)))
function our_starts(prepared; settings...)
    map(1:STARTS) do key
        out = transition!(prepared; rng=random_stream(key), settings...)
        (; out.usable, out.refused, out.evaluations, position=copy(out.position), variances=copy(out.inverse_mass))
    end
end
function their_starts(target; settings...)
    map(1:STARTS) do seed
        start = WH.initialize_mcmc(target, missing; rng=Xoshiro(seed), progress=nothing, settings...)
        (; position=collect(start.position), variances=diag(start.squared_scale))
    end
end
# How often WarmupHMC refuses the Gaussian of one path from a uniform point, by its own functions: no result says it.
# A path whose first line search fails has no Gaussian. WarmupHMC draws another path then, and it is no refusal here.
function their_refusals(target)
    count(1:STARTS) do seed
        rng = Xoshiro(seed)
        problem = WH._PathfinderTarget(target)
        recorder = WH._TrajectoryRecorder(problem)
        fit = WH._pathfinder_or_refit(problem; rng, init=4 .* rand(rng, LDP.dimension(target)) .- 2, recorder,
            callback=WH.pathfinder_callback(nothing), maxiters=100)
        WH._has_pathfinder_fit(fit) || return false
        isnothing(WH._finite_pathfinder_start(problem, fit, WH._pathfinder_path(problem, fit, recorder), rng))
    end
end

@testset "two Gaussians: how far the starts lie, and how far the metric is from the variances" begin
    rng = Xoshiro(3)
    # The standard error of the difference of the two mean distances is 0.06 for 6 coordinates and 0.03 for 20.
    for (d, correlation, bound) in ((6, 0.0, 0.25), (20, 0.5, 0.15))
        scales = exp.(4 .* rand(rng, d) .- 2)
        covariance = [correlation^abs(i - j) * scales[i] * scales[j] for i in 1:d, j in 1:d]
        target = Gaussian(Matrix(inv(Symmetric(covariance))))
        ours, theirs = our_starts(start_method(target)), their_starts(target)
        @test all(start -> start.usable, ours)
        distance(starts) = average([dot(s.position, target.precision, s.position) / d for s in starts])
        error(starts) = middle(reduce(hcat, [log.(s.variances ./ diag(covariance)) for s in starts]))
        println("d = $d: mean squared distance for each coordinate ", (distance(ours), distance(theirs)),
            ", median log(metric / variance) ", (error(ours), error(theirs)), " (this package, WarmupHMC); ",
            average([s.evaluations for s in ours]), " calls of the model for a start of ours")
        @test abs(distance(ours) - distance(theirs)) < bound
        @test abs(error(ours) - error(theirs)) < 0.25
    end
end

@testset "a target with slow tails: lost starts and refused Gaussians" begin
    target = ScaleEffectPanel(Xoshiro(20261213))
    prepared = start_method(target)
    single = our_starts(prepared; n_paths=1)
    for (paths, ours) in ((1, single), (4, our_starts(prepared)))
        ours_lost = count(start -> !start.usable || lost(start.position), ours)
        theirs_lost = count(start -> lost(start.position), their_starts(target; pathfinder_paths=paths))
        println("$paths path(s), lost starts of $STARTS: ", (ours_lost, theirs_lost), " (this package, WarmupHMC); ",
            average([s.evaluations for s in ours]), " calls of the model for a start of ours")
        @test ours_lost - theirs_lost <= noise(ours_lost, theirs_lost)
    end
    # The check of this package asks one of the pairs that a path dropped, and WarmupHMC's asks each. If ours refuses
    # less often, one pair is not enough.
    ours, theirs = count(start -> start.refused > 0, single), their_refusals(target)
    println("refused Gaussians of $STARTS: ", (ours, theirs), " (this package, WarmupHMC)")
    @test theirs - ours <= noise(ours, theirs)
end

@testset "a target whose Gaussians both refuse" begin
    # Without a target on which WarmupHMC refuses, the count above could be zero on both sides and say nothing.
    target = Gaussian(diagm([1e24, 4.0]))
    @test count(start -> start.refused > 0, our_starts(start_method(target); n_paths=1)) > STARTS / 2
    @test their_refusals(target) > STARTS / 2
end

end
