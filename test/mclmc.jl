# MCLMC and its tuning: properties and closed forms, on a correlated Gaussian
# of five coordinates. Nothing here compares digits with another
# implementation. The step and the tuning are compiled on that Gaussian, each
# once more on a target that has no density outside a ball, where some steps
# are not taken, and the tuning on a target that counts its calls. Every other
# check runs a method in the interpreter. The last sets run the methods' JAX
# modules and the tuning's compiled C++ against compiled Julia.
module TestMCLMC

using Test, Random, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelsCpp
using ReactiveKernelMethods: @kernel
using ReactiveKernels: random_normals
import ReactiveKernelMethods as RKM

# The C host that the package's other compiled checks build (random_draws.jl, nuts_advance.jl).
include("portable_c_host.jl")

# ---- The target ----------------------------------------------------------

const D = 5
const SCALES = [0.5, 1.0, 1.0, 2.0, 2.0]
const COVARIANCE = [SCALES[i] * 0.6^abs(i - j) * SCALES[j] for i in 1:D, j in 1:D]
const CURVATURE = Matrix(inv(Symmetric(COVARIANCE)))
const START = [0.3, -0.8, 0.5, 1.2, -1.5]
const DIRECTION = normalize([1.0, -2.0, 0.5, 1.5, -1.0])
const NOISE = [0.4, -1.1, 0.2, 1.7, -0.6]

# The Gaussian with the covariance inv(curvature), as equations, so that every
# form of a method can hold it. The curvature is the target's `control`.
@kernel gaussian(x::Vector{Float64}, curvature::Matrix{Float64}) = begin
    pull = curvature * x
    value = -dot(x, pull) / 2
    score = .-pull
    return value, score
end
# The same as a Julia function, and its gradient alone.
joint(q, curvature) = (-dot(q, curvature * q) / 2, -(curvature * q))
slope(q) = -(CURVATURE * q)

# A standard Gaussian inside the ball of the squared radius `limit`, and no
# density outside it. The gradient outside is zero, so a path that has left
# does not turn back.
walled(q, limit) = dot(q, q) > limit ? (-Inf, zero(q)) : (-dot(q, q) / 2, -q)
# Such a ball as equations, for the forms that print the target with the method. Its gradient goes on outside,
# where the value is not finite all the same.
@kernel ball(x::Vector{Float64}, limit::Float64) = begin
    squared = dot(x, x)
    value = ifelse(squared < limit, -squared / 2, oftype(squared, -Inf))
    score = .-x
    return value, score
end

# The lengths of the three stages that the tuning is built with, and two sets for a call
# that another form runs too: `SHORT`, whose one position gives the scale no variance and the
# decoherence length no effective sample size, and `ESTIMATING`, whose second and third
# stages are long enough for both estimates.
const STAGES = (; n_step_size=2000, n_scale=20_000, n_length=5000)
const SHORT = (; n_step_size=2, n_scale=1, n_length=1)
const ESTIMATING = (; n_step_size=10, n_scale=30, n_length=60)
# At this scale and step size no step on the Gaussian is taken: it ends about 4e154 from its start, where the square
# of the distance is no Float64 number and the log density is -Inf. So a method that is compiled already runs steps
# that are not taken. The step size may fall by ten times and this still holds, for another reason: the log density
# is finite there, and the square of the force overflows in the second kick.
const FAR = (; scale=fill(1e151, D), step_size=1e4)
step_method(; options...) = mclmc_method(; value_and_gradient=gaussian, control=CURVATURE, position=START,
    direction=DIRECTION, rng=random_stream(0), step_size=0.4, decoherence_length=sqrt(D), options...)
tuning_method(; options...) = mclmc_tuning_method(; value_and_gradient=gaussian, control=CURVATURE, position=START,
    rng=random_stream(0), STAGES..., step_size=1.0, options...)

const STEP_OUTPUTS = (:position, :direction, :logdensity, :gradient, :energy_error, :rng)
const NOT_TAKEN = (:n_step_size_failed, :n_scale_failed, :n_length_failed)
const TUNING_OUTPUTS = (:step_size, :decoherence_length, :scale, :position, :direction, :logdensity, :gradient, :rng,
    NOT_TAKEN...)
const STEP = step_method()
const TUNING = tuning_method()
const PREPARED_STEP = prepare_julia(STEP)
const PREPARED_TUNING = prepare_julia(TUNING)

# Two results agree to rounding in every named part; a part without a value (NaN) agrees with one.
alike(names, a, b) = all(n -> isapprox(a[n], b[n]; rtol=1e-9, atol=1e-12, nans=true), names)

# What a tuning returns, copied out of the prepared method's buffers.
kept(out) = (; out.step_size, out.decoherence_length, scale=copy(out.scale), position=copy(out.position),
    direction=copy(out.direction), not_taken=Tuple(out[n] for n in NOT_TAKEN))
tune(key; options...) = kept(transition!(PREPARED_TUNING; rng=random_stream(key), options...))

# `n` steps of the compiled step from a tuning's result, each step with a
# stream of its own: the positions (a coordinate a row), the energy errors and
# how far a direction was from a unit vector.
function chain(from, n; seed)
    position, direction = copy(from.position), copy(from.direction)
    positions, errors, off_unit = zeros(D, n), zeros(n), 0.0
    for t in 1:n
        out = transition!(PREPARED_STEP; position, direction, rng=random_stream(seed, t, 0),
            from.step_size, from.decoherence_length, from.scale)
        position .= out.position
        direction .= out.direction
        positions[:, t] = position
        errors[t] = out.energy_error
        off_unit = max(off_unit, abs(norm(direction) - 1))
    end
    (; positions, errors, off_unit)
end

row_mean(X) = vec(sum(X; dims=2)) ./ size(X, 2)
function covariance(X)
    centered = X .- row_mean(X)
    centered * centered' ./ size(X, 2)
end
# How far a chain's variances are from the target's, as a fraction, on average.
variance_bias(X) = sum(abs.(diag(covariance(X)) ./ diag(COVARIANCE) .- 1)) / D

# ---- The kick, the drift and the refresh ---------------------------------

# The refresh for the time `duration` by equations 27 to 30 of arXiv:2212.08549, as they are printed:
# (u + ν z) / |u + ν z| with ν² = (exp(2 t / L) - 1) / d.
printed_refresh(u, noise, duration, decoherence_length) =
    normalize(u .+ sqrt(expm1(2 * duration / decoherence_length) / length(u)) .* noise)

# One update alone, on the package's phase point.
alone(update!, more; outputs) = compile_state_transition(RKM.microcanonical_phasepoint, update!,
    (; position=START, direction=DIRECTION, kinetic=0.0, scale=ones(D), control=CURVATURE, more...);
    bindings=(; target=joint), hints=(; logdensity=0.0, gradient=START), outputs)
const KICK = alone(RKM.microcanonical_kick!, (; step_size=0.3); outputs=(:direction, :kinetic))
const DRIFT = alone(RKM.microcanonical_drift!, (; step_size=0.3); outputs=(:position,))
const REFRESH = alone(RKM.partial_refresh!, (; duration=0.2, decoherence_length=1.5, noise=NOISE); outputs=(:direction,))

# Equation 16 of arXiv:2212.08549 as it is printed, with d - 1 for d as in
# arXiv:2303.18221, and the kinetic energy it adds: (d - 1) log(cosh δ + c sinh δ).
# cosh δ - 1 is written 2 sinh²(δ/2), which keeps its digits at a small δ.
function printed_kick(u, force, step_size)
    e = force / norm(force)
    delta = step_size * norm(force) / (D - 1)
    c = dot(e, u)
    grown = 2 * sinh(delta / 2)^2 + c * sinh(delta)
    (u + (sinh(delta) + c * 2 * sinh(delta / 2)^2) * e) / (1 + grown), (D - 1) * log1p(grown)
end

@testset "the kick is the flow on the sphere, forwards and backwards" begin
    for scale in (ones(D), SCALES), step_size in (0.3, 2.5, -0.3, -2.5, 1e-9)
        out = run!(KICK; scale, step_size)
        direction, kinetic = printed_kick(DIRECTION, scale .* slope(START), step_size)
        @test out.direction ≈ direction rtol = 1e-12
        @test out.kinetic ≈ kinetic rtol = 1e-10
        @test norm(out.direction) ≈ 1 atol = 1e-14
        # The flow for the time -h undoes the flow for the time h.
        back = run!(KICK; scale, step_size=-step_size, direction=copy(out.direction), kinetic=out.kinetic)
        @test back.direction ≈ DIRECTION atol = 1e-12
        @test back.kinetic ≈ 0 atol = 1e-12
    end
end

@testset "a kick of any strength stays finite" begin
    force = slope(START)
    e, c = normalize(force), dot(normalize(force), DIRECTION)
    # A long kick ends along the gradient: cosh δ + c sinh δ tends to exp(δ) (1 + c) / 2.
    long = run!(KICK; step_size=1e6)
    @test long.direction ≈ e atol = 1e-12
    @test long.kinetic ≈ (D - 1) * (1e6 * norm(force) / (D - 1) + log((1 + c) / 2)) rtol = 1e-12
    # Straight against the gradient the sum cosh δ + c sinh δ is exp(-δ), and with every term over exp(δ) it is zero
    # for a long kick. The direction is a unit vector to rounding alone, so the sum can fall below zero, where no
    # form takes the logarithm. Here the direction is longer than one by 1e-12, which no rounding hides.
    up = normalize(START)
    against = run!(KICK; position=up, direction=(1 + 1e-12) .* up, control=Matrix(1.0I, D, D), step_size=1e3)
    @test against.kinetic == -Inf
    # Where the gradient is zero the direction stays and nothing is gained.
    still = run!(KICK; position=zeros(D))
    @test still.direction == DIRECTION
    @test still.kinetic == 0
end

@testset "the drift moves the position along the direction, in the scale's unit" begin
    for scale in (ones(D), SCALES), step_size in (0.3, -0.3)
        @test run!(DRIFT; scale, step_size).position ≈ START .+ step_size .* scale .* DIRECTION rtol = 1e-14
    end
end

@testset "the refresh is the printed one, and none at an infinite length" begin
    for (duration, decoherence_length) in ((0.2, 1.5), (3.0, 0.5), (1e-9, 1.0))
        out = run!(REFRESH; duration, decoherence_length)
        @test out.direction ≈ printed_refresh(DIRECTION, NOISE, duration, decoherence_length) rtol = 1e-12
        @test norm(out.direction) ≈ 1 atol = 1e-14
    end
    # The printed ν overflows at a short length; the direction is then the noise's.
    @test run!(REFRESH; duration=1.0, decoherence_length=1e-3).direction ≈ normalize(NOISE) rtol = 1e-12
    @test run!(REFRESH; decoherence_length=Inf).direction ≈ DIRECTION rtol = 1e-14
end

# ---- The step ------------------------------------------------------------

@testset "what a step returns" begin
    out = run!(STEP)
    @test keys(out) == STEP_OUTPUTS
    # Two normal vectors were drawn.
    @test out.rng == random_stream(0, 2D)
    @test out.logdensity ≈ joint(out.position, CURVATURE)[1]
    @test out.gradient ≈ slope(out.position)
    @test isfinite(out.energy_error)
    @test out.position != START
    @test norm(out.direction) ≈ 1 atol = 1e-14
end

@testset "the interpreter and compiled Julia take the same step" begin
    names = (:position, :direction, :logdensity, :gradient, :energy_error)
    for key in (7, 831)
        interpreted, compiled = run!(STEP; rng=random_stream(key)), transition!(PREPARED_STEP; rng=random_stream(key))
        @test alike(names, interpreted, compiled)
        @test interpreted.rng == compiled.rng
    end
    # A Julia generator at the call gives the step one key.
    rng, reference = Xoshiro(11), Xoshiro(11)
    out = transition!(PREPARED_STEP, rng)
    @test out.rng == random_stream(rand(reference, Int64), 2D)
    @test rng == reference
    # Another row with as many stages runs in the same compiled step.
    own = (; kicks=[0.25, 0.5, 0.25], drifts=[0.5, 0.5])
    @test alike(names, run!(STEP; own...), transition!(PREPARED_STEP; own...))
end

@testset "a compiled step allocates nothing" begin
    allocated(prepared, rng) = @allocated transition!(prepared; rng)
    allocated(PREPARED_STEP, random_stream(3))
    @test allocated(PREPARED_STEP, random_stream(3)) == 0
end

# The largest change of the energy along `n` steps of a method without the refresh.
function energy_drift(flow, step_size, n)
    position, direction, total, worst = copy(START), copy(DIRECTION), 0.0, 0.0
    for _ in 1:n
        out = run!(flow; position, direction, step_size)
        position, direction = copy(out.position), copy(out.direction)
        total += out.energy_error
        worst = max(worst, abs(total))
    end
    worst
end

@testset "without the refresh a step is its row's kicks and drifts, and conserves the energy to the row's order" begin
    found = Pair{Symbol,NTuple{3,Float64}}[]
    for (name, row) in pairs(SYMMETRIC_SPLITTINGS)
        flow = step_method(; splitting=name, decoherence_length=Inf)
        # Over a fixed time the energy drifts by the order h^order: half the step, 2^order times less.
        coarse, fine = energy_drift(flow, 0.05, 8), energy_drift(flow, 0.025, 16)
        @test coarse < 0.05
        @test row.order - 0.5 < log2(coarse / fine) < row.order + 0.5
        push!(found, name => (energy_drift(flow, 0.4, 1), coarse, fine))
        # A symmetric step goes back the way it came: from its end with the direction turned round.
        out = run!(flow; step_size=0.1)
        back = run!(flow; step_size=0.1, position=copy(out.position), direction=-out.direction)
        @test back.position ≈ START atol = 1e-12
        @test back.direction ≈ -DIRECTION atol = 1e-12
        @test back.energy_error ≈ -out.energy_error atol = 1e-12
        @test norm(out.direction) ≈ 1 atol = 1e-14
        # Without the refresh the step uses none of its stream's numbers.
        other = run!(flow; step_size=0.1, rng=random_stream(99))
        @test other.position == out.position
        @test other.direction == out.direction
        # The splitting takes the kick and the drift as arguments. What it did with them is the row
        # walked by hand, each update called alone: the same position, direction and energy error.
        position, direction, kinetic = copy(START), copy(DIRECTION), 0.0
        for stage in eachindex(row.drifts)
            kicked = run!(KICK; position, direction, kinetic, step_size=row.kicks[stage] * 0.1)
            direction, kinetic = copy(kicked.direction), kicked.kinetic
            position = copy(run!(DRIFT; position, direction, step_size=row.drifts[stage] * 0.1).position)
        end
        ended = run!(KICK; position, direction, kinetic, step_size=row.kicks[end] * 0.1)
        @test out.position ≈ position rtol = 1e-12
        @test out.direction ≈ ended.direction rtol = 1e-12
        @test out.energy_error ≈ ended.kinetic - (joint(position, CURVATURE)[1] - joint(START, CURVATURE)[1]) atol = 1e-11
    end
    # The rows side by side on MCLMC's flow, whose kick depends on the direction: `omelyan` and
    # `extended_forest_ruth` cost the same, and the paper does not say which is the closer one here.
    println("mclmc: the largest change of the energy over the time 0.4 without the refresh, on the Gaussian of test/mclmc.jl")
    println("  ", rpad("row", 22), rpad("gradients", 11), rpad("1 step of 0.4", 24), rpad("8 steps of 0.05", 24), "16 steps of 0.025")
    for (name, errors) in found
        println("  ", rpad(name, 22), rpad(length(SYMMETRIC_SPLITTINGS[name].drifts), 11), join(rpad.(errors, 24)))
    end
end

@testset "a step has one half of its refresh before the splitting's step and the other after it" begin
    step_size, decoherence_length = 0.4, 1.5
    for key in (7, 831)
        # The step draws the noise of the first half and then that of the second.
        before, after = random_normals(key, 0, D), random_normals(key, D, D)
        out = run!(STEP; rng=random_stream(key), step_size, decoherence_length)
        # The splitting's step alone, from the direction that the first half gives. A step without the first half
        # ends at another position.
        flow = run!(STEP; direction=printed_refresh(DIRECTION, before, step_size / 2, decoherence_length), step_size,
            decoherence_length=Inf)
        @test out.position ≈ flow.position rtol = 1e-12
        @test out.energy_error ≈ flow.energy_error atol = 1e-12
        # A step without the second half ends with the direction of the flow.
        @test out.direction ≈ printed_refresh(flow.direction, after, step_size / 2, decoherence_length) rtol = 1e-12
    end
end

@testset "a step whose energy error is not finite is not taken" begin
    start, ahead = [0.6, 0.0, 0.0], [1.0, 0.0, 0.0]
    wall = mclmc_method(; value_and_gradient=walled, control=1.0, position=start, direction=ahead,
        rng=random_stream(3), step_size=20.0, decoherence_length=Inf)
    out = run!(wall)
    @test !isfinite(out.energy_error)
    @test out.position == start
    @test out.logdensity == walled(start, 1.0)[1]
    @test out.gradient == walled(start, 1.0)[2]
    @test out.direction ≈ ahead atol = 1e-14
    # The direction is refreshed all the same, before the step and after it: both halves, one after the other.
    turned = run!(wall; decoherence_length=20.0)
    @test !isfinite(turned.energy_error)
    @test turned.position == start
    before, after = random_normals(3, 0, 3), random_normals(3, 3, 3)
    @test turned.direction ≈ printed_refresh(printed_refresh(ahead, before, 10.0, 20.0), after, 10.0, 20.0) rtol = 1e-12
    @test norm(turned.direction) ≈ 1 atol = 1e-14
    # A step that stays inside is taken.
    inside = run!(wall; step_size=0.1)
    @test isfinite(inside.energy_error)
    @test inside.position != start
    # Compiled Julia takes and leaves the same steps, with the refresh and without it. Where `data` names the
    # splitting's weights, it also walks a row with another number of stages than the build's.
    compiled = prepare_julia(wall; data=(:kicks, :drifts))
    row = SYMMETRIC_SPLITTINGS.leapfrog
    other_row = (; row.kicks, row.drifts)
    names = (:position, :direction, :logdensity, :gradient, :energy_error)
    for call in ((;), (; decoherence_length=20.0), (; step_size=0.1), (; step_size=0.1, decoherence_length=1.0),
            other_row, (; step_size=0.1, other_row...))
        interpreted, out = run!(wall; call...), transition!(compiled; call...)
        @test alike(names, interpreted, out)
        @test interpreted.rng == out.rng
        @test isfinite(out.energy_error) == haskey(call, :step_size)
    end
end

@testset "what a method refuses when it is made" begin
    @test_throws "at least two coordinates" mclmc_method(; value_and_gradient=joint, position=[0.5], direction=[1.0],
        rng=random_stream(0), step_size=0.1, decoherence_length=1.0)
    @test_throws "vector of Float64" step_method(; position=Float32.(START))
    @test_throws "`rng` is a stream made with" step_method(; rng=nothing)
    @test_throws "unknown splitting" step_method(; splitting=:verlet)
    @test_throws ArgumentError step_method(; step_size=0.0)
    @test_throws ArgumentError step_method(; decoherence_length=0.0)
    @test_throws ArgumentError step_method(; direction=zeros(D))
    @test_throws ArgumentError step_method(; scale=[1.0, 1.0, 0.0, 1.0, 1.0])
    @test_throws DimensionMismatch step_method(; direction=ones(D + 1))
    @test_throws "numbers of steps" tuning_method(; n_scale=-1)
    @test_throws "numbers of steps" tuning_method(; n_length=2.5)
    @test_throws "capacity" tuning_method(; capacity=STAGES.n_length - 1)
    @test_throws "n_averaged" tuning_method(; n_averaged=1)
    @test_throws ArgumentError tuning_method(; energy_error_target=0.0)
end

# Every number that a caller writes where a method is made is an input of a call too, and so are the weights of
# the splitting. A call is held to what the constructor asks of them, by the same function, on the interpreter
# and in compiled Julia. A call that is refused runs no step.
@testset "a call is refused what the constructor refuses, in the same words" begin
    names = (:position, :direction, :logdensity, :gradient, :energy_error)
    for call in (updates -> run!(STEP; updates...), updates -> transition!(PREPARED_STEP; updates...))
        # Without the refresh, a step size below zero ran the flow backwards and no word said so.
        @test_throws "step_size must be finite and positive" call((; step_size=-0.1, decoherence_length=Inf))
        for step_size in (-0.1, 0.0, NaN, Inf)
            @test_throws "step_size must be finite and positive" call((; step_size))
        end
        for decoherence_length in (0.0, -1.0, NaN)
            @test_throws "decoherence_length must be positive" call((; decoherence_length))
        end
        for scale in ([1.0, 1.0, 0.0, 1.0, 1.0], -ones(D), fill(NaN, D), fill(Inf, D))
            @test_throws "scale must be finite and positive" call((; scale))
        end
        for direction in (zeros(D), [NaN; DIRECTION[2:end]], fill(Inf, D))
            @test_throws "direction must be finite and not zero" call((; direction))
        end
        @test_throws "vector of Float64" call((; position=Float32.(START)))
        @test_throws "`rng` is a stream made with" call((; rng=nothing))
        @test_throws "`rng` is a stream made with" call((; rng=Xoshiro(1)))
        # The weights of a call are a row, as those of the build are.
        @test_throws "sum to 1" call((; kicks=[0.3, 0.5, 0.3]))
        @test_throws "from both ends" call((; kicks=[0.2, 0.5, 0.3]))
        @test_throws "the weights of a splitting must be finite" call((; drifts=[NaN, 0.5]))
        @test_throws "one kick more" call((; kicks=[0.5, 0.5]))
        @test_throws "each a vector of numbers" call((; kicks=nothing))
        # A position of another length than the build's is refused by name, and so is a vector that does not
        # match the position.
        @test_throws "`position` has the axes (Base.OneTo($(D + 1)),), and the method is built for the axes" call(
            (; position=zeros(D + 1)))
        @test_throws "direction must be a vector matching position" call((; direction=ones(D + 1)))
        @test_throws "scale must be a vector matching position" call((; scale=ones(D - 1)))
        # After the refusals the method takes the step that it took before.
        @test alike(names, call((; rng=random_stream(7))), run!(STEP; rng=random_stream(7)))
        # A number is converted as the constructor converts it: an integer, and a number of single precision.
        @test alike(names, call((; step_size=1, decoherence_length=2)), run!(step_method(; step_size=1, decoherence_length=2)))
        @test alike(names, call((; step_size=0.5f0)), run!(STEP; step_size=0.5))
    end
    # The tuning. Each call has short stages, so that a call that is not refused costs four steps.
    brief(updates) = merge(SHORT, updates)
    for call in (updates -> run!(TUNING; brief(updates)...), updates -> transition!(PREPARED_TUNING; brief(updates)...))
        for counts in ((; n_step_size=-1), (; n_scale=-1), (; n_length=-1), (; n_scale=2.5))
            @test_throws "numbers of steps" call(counts)
        end
        for energy_error_target in (0.0, -5e-4, NaN, Inf)
            @test_throws "energy_error_target must be finite and positive" call((; energy_error_target))
        end
        for n_averaged in (1.0, 0.0, -3.0, NaN, Inf)
            @test_throws "n_averaged is the number of steps" call((; n_averaged))
        end
        for trust in (0.0, -1.5, NaN, Inf)
            @test_throws "trust must be finite and positive" call((; trust))
        end
        @test_throws "step_size must be finite and positive" call((; step_size=-0.4))
        @test_throws "decoherence_length must be positive" call((; decoherence_length=0.0))
        @test_throws "scale must be finite and positive" call((; scale=zeros(D)))
        @test_throws "`rng` is a stream made with" call((; rng=nothing))
        # The row's order is an input of the tuning beside its weights.
        @test_throws "even number" call((; order=3))
        @test_throws "sum to 1" call((; kicks=[0.3, 0.5, 0.3]))
        @test_throws "`position` has the axes (Base.OneTo($(D + 1)),)" call((; position=zeros(D + 1)))
        # After the refusals the tuning runs: a direction, then two normal vectors for each of its four steps. The
        # step size and the numbers of the rule can be integers, as they can where the method is made.
        @test call((; rng=random_stream(4), step_size=1, n_averaged=50, trust=2)).rng == random_stream(4, D * (1 + 2 * 4))
    end
    # A refused call takes no key from a generator.
    rng = Xoshiro(5)
    @test_throws "step_size must be finite and positive" transition!(PREPARED_STEP, rng; step_size=-0.1)
    @test_throws "step_size must be finite and positive" run!(STEP, rng; step_size=-0.1)
    @test_throws "numbers of steps" transition!(PREPARED_TUNING, rng; SHORT..., n_scale=-1)
    @test rng == Xoshiro(5)
    # A generator and a stream in one call are refused: the generator's key would replace the stream. The words
    # are those of every method of `draws_from`.
    together = "a Julia generator and `rng = random_stream(key)` were both given"
    @test_throws together transition!(PREPARED_STEP, rng; rng=random_stream(2))
    @test_throws together run!(STEP, rng; rng=random_stream(2))
    @test_throws together transition!(PREPARED_TUNING, rng; SHORT..., rng=random_stream(2))
    @test_throws together run!(TUNING, rng; SHORT..., rng=random_stream(2))
    @test rng == Xoshiro(5)
end

# The text walks the row it is given, so the interpreter takes one with any number of stages and takes the step of
# a method that is made with it. Compiled Julia holds the arrays of the build and refuses another number of stages.
@testset "a call with a row of another number of stages" begin
    names = (:position, :direction, :logdensity, :gradient, :energy_error)
    for scheme in (:leapfrog, :omelyan)
        (; kicks, drifts) = SYMMETRIC_SPLITTINGS[scheme]
        @test length(drifts) != length(STEP.inputs.drifts)
        @test alike(names, run!(STEP; kicks, drifts), run!(step_method(; splitting=scheme)))
        @test_throws DimensionMismatch transition!(PREPARED_STEP; kicks, drifts)
        @test_throws "`kicks`: an array has the axes" transition!(PREPARED_STEP; kicks, drifts)
    end
end

# A step that is built with `cached` never evaluates the target at the position it is given: it takes the entry's
# `logdensity` and `gradient` as that position's. A call that moved the position and gave neither took its first
# kick by the build's gradient, and no word said so. On the interpreter: the rule stands in the entry of a call,
# which compiled Julia shares.
@testset "a step with a cached target is given the target with the position" begin
    names = (:position, :direction, :logdensity, :gradient, :energy_error)
    other = START .+ 0.1
    value, gradient = joint(other, CURVATURE)
    cached = step_method(; cached=joint(START, CURVATURE))
    @test_throws "supply the cached target for the updated position or control" run!(cached; position=other)
    @test_throws "supply the cached target for the updated position or control" run!(cached; control=CURVATURE ./ 2)
    @test_throws "supply cached logdensity and gradient together" run!(cached; position=other, logdensity=value)
    @test_throws "supply cached logdensity and gradient together" run!(cached; gradient)
    @test_throws DimensionMismatch run!(cached; position=other, logdensity=value, gradient=ones(D + 1))
    # Given the target with the position, the step is the one that evaluates the target there itself.
    @test alike(names, run!(cached; position=other, logdensity=value, gradient), run!(STEP; position=other))
    # A call that gives none of them starts where the method was made, as before.
    @test alike(names, run!(cached), run!(STEP))
end

# From a start where the target or its gradient is not finite no step is ever taken: the energy error of every step
# is NaN or infinite. The chain stood still and the tuning returned numbers like any others, and no word said so.
@testset "a start that is not finite is refused" begin
    names = (:position, :direction, :logdensity, :gradient, :energy_error)
    # A position with an entry that is no finite number, where a method is made and at a call. A tuning without a
    # step in any stage refuses it too.
    still = (; n_step_size=0, n_scale=0, n_length=0)
    for entry in (NaN, Inf, -Inf)
        position = [START[1], entry, START[3:end]...]
        words = "position must be finite, as the chain starts there; position[2] is $entry"
        for refused in (() -> step_method(; position), () -> tuning_method(; position), () -> run!(STEP; position),
                () -> transition!(PREPARED_STEP; position), () -> run!(TUNING; position, SHORT...),
                () -> transition!(PREPARED_TUNING; position, SHORT...), () -> run!(TUNING; position, still...))
            @test_throws ArgumentError refused()
            @test_throws words refused()
        end
    end
    # A finite position at which the target has no finite value. The method finds it when it runs: a build never
    # evaluates a target.
    value = "the log density at the start is not finite"
    far = fill(1e200, D)
    @test !isfinite(joint(far, CURVATURE)[1])
    for refused in (() -> run!(STEP; position=far), () -> transition!(PREPARED_STEP; position=far),
            () -> run!(TUNING; position=far, SHORT...), () -> transition!(PREPARED_TUNING; position=far, SHORT...),
            () -> run!(TUNING; position=far, still...))
        @test_throws ArgumentError refused()
        @test_throws value refused()
    end
    # After the refusals the compiled methods return what they returned before.
    @test alike(names, transition!(PREPARED_STEP; rng=random_stream(7)), run!(STEP; rng=random_stream(7)))
    @test alike((:step_size, :scale, :position), transition!(PREPARED_TUNING; rng=random_stream(7), SHORT...),
        run!(TUNING; rng=random_stream(7), SHORT...))
    # Outside the ball the value is -Inf and the gradient is finite.
    outside, ahead = [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]
    wall = mclmc_method(; value_and_gradient=walled, control=1.0, position=zeros(3), direction=ahead,
        rng=random_stream(3), step_size=0.1, decoherence_length=Inf)
    @test_throws value run!(wall; position=outside)
    @test isfinite(run!(wall).energy_error)
    # A finite value whose gradient is not: -sum(sqrt(abs(x))) at zero.
    cusp(q, control) = (-sum(sqrt.(abs.(q))), .-sign.(q) ./ (2 .* sqrt.(abs.(q))))
    peak = mclmc_method(; value_and_gradient=cusp, position=zeros(3), direction=ahead, rng=random_stream(3),
        step_size=0.1, decoherence_length=1.0)
    @test isfinite(cusp(zeros(3), ())[1]) && !any(isfinite, cusp(zeros(3), ())[2])
    @test_throws "the gradient at the start is not finite" run!(peak)
    @test isfinite(run!(peak; position=ones(3)).energy_error)
    # A cached target is known before the method runs, so it is refused where the method is made too, with its value.
    logdensity, gradient = joint(START, CURVATURE)
    broken = [NaN; gradient[2:end]]
    @test_throws "the log density at the start is not finite: it is -Inf" step_method(; cached=(-Inf, gradient))
    @test_throws "the gradient at the start is not finite: gradient[1] is NaN" step_method(; cached=(logdensity, broken))
    cached = step_method(; cached=(logdensity, gradient))
    @test_throws "the log density at the start is not finite: it is NaN" run!(cached; logdensity=NaN, gradient)
    @test_throws "the gradient at the start is not finite: gradient[1] is NaN" run!(cached; logdensity, gradient=broken)
end

# ---- The tuning ----------------------------------------------------------

@testset "the tuning's rule halves the step size after a step that failed" begin
    # From the origin every step leaves the ball, so the one step of stage 1 fails.
    pit = mclmc_tuning_method(; value_and_gradient=walled, control=1e-6, position=zeros(3), rng=random_stream(2),
        n_step_size=1, n_scale=0, n_length=0, step_size=0.8)
    out = run!(pit)
    @test keys(out) == TUNING_OUTPUTS
    @test out.step_size ≈ 0.4 rtol = 1e-12
    @test out.position == zeros(3)
    # Stages without steps leave the scale, and the decoherence length is the first one, sqrt(d).
    @test out.scale == ones(3)
    @test out.decoherence_length ≈ sqrt(3)
    @test norm(out.direction) ≈ 1 atol = 1e-14
    # A direction, then two normal vectors for the step.
    @test out.rng == random_stream(2, 3 * 3)
    @test kept(out).not_taken == (1, 0, 0)
end

@testset "the tuning counts the steps it did not take, for each stage" begin
    # From the origin, where the gradient is zero, a step goes straight and ends as far out as its step size. The
    # ball has the radius 1e-3 and nine steps bring the step size from 0.8 to no less than 0.006, so none is taken.
    pit = mclmc_tuning_method(; value_and_gradient=walled, control=1e-6, position=zeros(3), rng=random_stream(2),
        n_step_size=3, n_scale=4, n_length=2, step_size=0.8)
    lost = run!(pit)
    @test lost.step_size > 1e-3
    @test lost.position == zeros(3)
    @test kept(lost).not_taken == (3, 4, 2)
    # The third stage counts the steps that it runs, which are no more than it can store.
    @test kept(run!(pit; n_length=10)).not_taken == (3, 4, 2)
    @test kept(run!(pit; n_step_size=0, n_scale=0, n_length=0)).not_taken == (0, 0, 0)
    # On the Gaussian every step from a step size of 1 is taken, in both ways of running.
    @test kept(run!(TUNING; SHORT...)).not_taken == (0, 0, 0)
    @test kept(transition!(PREPARED_TUNING; ESTIMATING...)).not_taken == (0, 0, 0)
end

# The tuning in a ball of the radius 2, from its centre at the step size 8: the first steps are not taken (8 and 4
# are too long), and near the wall more are not. So the first stage takes neither of its two steps, and the second
# and the third have steps of both kinds, with positions enough for their estimates. A path from the centre is a
# straight line, whose kicks are exactly against the direction. At the step size 16 the rounding of that kick decides
# for one direction in some hundreds whether the step is taken; at 8 the kick is too short for it.
const BALL = mclmc_tuning_method(; value_and_gradient=ball, control=4.0, position=zeros(3), rng=random_stream(0),
    n_step_size=2, n_scale=24, n_length=16, step_size=8.0)
const PREPARED_BALL = prepare_julia(BALL)

@testset "the interpreter and compiled Julia run the same tuning where some steps are not taken" begin
    for key in (11, 12)
        interpreted, compiled = run!(BALL; rng=random_stream(key)), transition!(PREPARED_BALL; rng=random_stream(key))
        @test alike((:step_size, :decoherence_length, :scale, :position, :direction, :logdensity, :gradient),
            interpreted, compiled)
        @test interpreted.rng == compiled.rng == random_stream(key, 3 * (1 + 2 * 42))
        not_taken = kept(compiled).not_taken
        @test kept(interpreted).not_taken == not_taken
        @test not_taken[1] == 2 && 2 <= not_taken[2] <= 14 && 1 <= not_taken[3] <= 11
        # Both estimates were made, of the positions that were reached.
        @test all(compiled.scale .!= 1) && all(<(2), compiled.scale)
        @test isfinite(compiled.decoherence_length) && compiled.decoherence_length != sqrt(3)
        @test norm(compiled.position) < 2
    end
end

@testset "one estimate of the rule proposes the step size that its exponent gives" begin
    h, none = 0.4, (; n_step_size=0, n_scale=0, n_length=0)
    # Without a step the tuning returns the direction it drew and the step size it was given.
    drawn = run!(TUNING; rng=random_stream(8), step_size=h, none...)
    @test drawn.rng == random_stream(8, D)
    @test drawn.step_size == h
    # The energy error of the tuning's first step: the step alone, from that direction and that place of the stream.
    energy_error = run!(STEP; direction=copy(drawn.direction), rng=drawn.rng, step_size=h).energy_error
    @test isfinite(energy_error) && energy_error != 0
    # One estimate made at the size h is excess / h^q, with excess = ΔE² / (d target) and q = 2 (order + 1),
    # and alone it proposes h excess^(-1/q), whatever its trust. Two targets a hundred times apart:
    # the excess is far from 1 at one of them at least, where the two exponents give different sizes.
    for order in (2, 4), target in (5e-4, 5e-6)
        out = run!(TUNING; rng=random_stream(8), step_size=h, none..., n_step_size=1, order, energy_error_target=target)
        @test out.step_size ≈ h * (energy_error^2 / (D * target))^(-1 / (2 * (order + 1))) rtol = 1e-10
    end
end

@testset "the second stage carries the step size over into the scale's unit" begin
    # The target with every coordinate doubled, from twice the position, the step size and the
    # decoherence length, is the same chain doubled: the scale comes out doubled, and the step
    # size, which the stage's end states in the scale's unit, comes out the same. Left as it
    # was, it would come out doubled. Every operation is exact under the doubling but the
    # root of the rule, which may round differently in the last place.
    stages = (; n_step_size=10, n_scale=30, n_length=0)
    base = kept(run!(TUNING; rng=random_stream(13), step_size=0.4, stages...))
    wide = kept(run!(TUNING; rng=random_stream(13), step_size=0.8, decoherence_length=2 * sqrt(D),
        position=2 .* START, control=CURVATURE ./ 4, stages...))
    @test wide.position ≈ 2 .* base.position rtol = 1e-6
    @test wide.direction ≈ base.direction rtol = 1e-6
    @test wide.scale ≈ 2 .* base.scale rtol = 1e-6
    @test wide.step_size ≈ base.step_size rtol = 1e-6
    @test wide.decoherence_length == base.decoherence_length == sqrt(D)
    # The stage did set a scale: it is not the ones it began with.
    @test maximum(abs, base.scale .- 1) > 0.05
end

@testset "the second stage tries the step size at the scale it sets" begin
    # One narrow coordinate, tuned from a unit scale without a third stage. The narrow coordinate sets the step size
    # at the old scale and has a fifth of the energy error at the new one. Three texts that this set has to tell
    # apart, by the tuning's text as plain Julia functions with the same draws: a step size divided by the root mean
    # square of new scale over old comes out 7 to 100 times too small, and fails the first bound; one converted by
    # the rule's law alone comes out up to 5.4 times too large, after 100 steps and after 300, and fails the second;
    # with the last fifth of the stage at the new scale it was between 0.47 and 1.5 times the settled one.
    narrow = (; control=Matrix(Diagonal([1e4, 1, 1, 1, 1])), position=[0.01, 0.5, -0.5, 1.0, -1.0])
    for n in (100, 300)
        found = map(1:200) do key
            tuned = kept(transition!(PREPARED_TUNING; narrow..., rng=random_stream(key), step_size=0.005,
                n_step_size=400, n_scale=n, n_length=0))
            # What the rule settles at with that scale.
            settled = kept(transition!(PREPARED_TUNING; narrow.control, tuned.position, tuned.scale, tuned.step_size,
                rng=random_stream(1000 + key), n_step_size=400, n_scale=0, n_length=0))
            tuned.step_size / settled.step_size
        end
        @test minimum(found) > 1 / 4
        @test maximum(found) < 3
    end
end

@testset "a second stage of fewer than fifteen steps leaves the scale" begin
    # Two positions gave each coordinate half of its move from one to the other as a standard deviation.
    given = [0.5, 1.0, 2.0, 1.0, 1.5]
    second(n; rng=random_stream(23)) = run!(TUNING; rng, scale=copy(given), step_size=0.4, n_step_size=0, n_scale=n,
        n_length=0)
    for n in (2, 3, 9, 14)
        out = second(n)
        @test out.scale == given
        @test out.decoherence_length == sqrt(D)
        # The step size stays in the unit of the scale that was left: it is the one that as many steps of the
        # first stage give, which are the same steps.
        first_stage = run!(TUNING; rng=random_stream(23), scale=copy(given), step_size=0.4, n_step_size=n, n_scale=0,
            n_length=0)
        @test out.position == first_stage.position
        @test out.step_size == first_stage.step_size
    end
    # With fifteen the scale is that of the first ten positions, and the last five steps run at it.
    out = second(15)
    @test all(out.scale .!= given)
    @test all(s -> isfinite(s) && s > 0, out.scale)
    # The first steps of the stage are those of a first stage of as many. Each position weighs with the size of its step.
    first_ten = [kept(run!(TUNING; rng=random_stream(23), scale=copy(given), step_size=0.4, n_step_size=t, n_scale=0,
        n_length=0)) for t in 1:10]
    weights = [0.4; [stage.step_size for stage in first_ten[1:9]]]
    centre = sum(w .* stage.position for (w, stage) in zip(weights, first_ten)) ./ sum(weights)
    spread = sum(w .* abs2.(stage.position .- centre) for (w, stage) in zip(weights, first_ten)) ./ sum(weights)
    @test out.scale ≈ sqrt.(spread) rtol = 1e-10
    # A step that was not taken gives no position. From the centre of the ball at the step size 16 the first four
    # are not taken (see "a step of the third stage that is not taken adds no distance"). Up to eighteen steps the
    # first part has thirteen at most, and so nine positions.
    ball = mclmc_tuning_method(; value_and_gradient=walled, control=4.0, position=zeros(3), rng=random_stream(19),
        n_step_size=0, n_scale=0, n_length=0, step_size=16.0)
    for n in 15:18
        stage = run!(ball; n_scale=n)
        @test stage.n_scale_failed >= 4
        @test stage.scale == ones(3)
    end
    # A longer stage has ten positions in its first part and sets the scale, though many more fail near the wall.
    stage = run!(ball; n_scale=300)
    @test 4 <= stage.n_scale_failed <= 290
    @test all(stage.scale .!= 1)
end

@testset "the third stage sets the decoherence length by the mean of the steps for one effective draw" begin
    # The stage's positions and step sizes come from calls that end it after 0 to n steps: a call
    # of t steps returns the position that a longer one stores in its column t, and the step size
    # that the longer one takes its step t + 1 with. The second stage has no step, so the scale
    # stays the call's: 1, and 1e-30 for the first coordinate, whose steps of 1e-30 leave 0.3 as
    # it is.
    n, still = 60, 1
    scale = [i == still ? 1e-30 : 1.0 for i in 1:D]
    ended(t) = kept(transition!(PREPARED_TUNING; rng=random_stream(17), position=copy(START), scale=copy(scale),
        step_size=0.4, decoherence_length=sqrt(D), n_step_size=10, n_scale=0, n_length=t))
    ends = [ended(t) for t in 0:n]
    path = reduce(hcat, [e.position for e in ends])
    positions, step_sizes = path[:, 2:end], [e.step_size for e in ends[1:n]]
    @test all(isfinite, step_sizes) && all(>(0), step_sizes)
    # Every step was taken (a step that is not taken leaves the position), so the time that
    # passed is the sum of the step sizes.
    @test all(path[2, t] != path[2, t+1] for t in 1:n)
    elapsed = sum(step_sizes)
    moved = [maximum(positions[i, :]) > minimum(positions[i, :]) for i in 1:D]
    @test moved == [i != still for i in 1:D]
    @test all(==(START[still]), positions[still, :])
    # The package's estimator on each coordinate's positions, one chain, not split.
    ess = [RKM.effective_sample_size(positions[i, :], 1, n) for i in 1:D]
    @test all(isfinite, ess[moved]) && all(>(0), ess[moved])
    steps_for_a_draw = sum(n ./ ess[moved]) / count(moved)
    expected = 0.4 * (elapsed / n) * steps_for_a_draw
    @test ends[end].decoherence_length ≈ expected rtol = 1e-9
    # The coordinates' sizes are unequal, so eq. 33 of arXiv:2212.08549 as printed, with n over
    # the mean of the sizes, gives another length, the shorter one.
    printed = 0.4 * (elapsed / n) * n / (sum(ess[moved]) / count(moved))
    @test expected > printed * (1 + 1e-6)
    # The coordinate that did not move has no size, though its sixty copies of 0.3 have a mean
    # that rounds, and with it a variance: the estimator asks whether its values change, as the
    # method asks it of the positions, and the coordinate is left out.
    @test isnan(ess[still])
    @test foldl(+, positions[still, :]) / n != START[still]
    # The mean itself, on these positions and where no coordinate moved: there it has no value,
    # and the stage leaves the length as it is.
    @test RKM.mean_inverse_effective_sample_size(positions, n) ≈ steps_for_a_draw / n rtol = 1e-12
    @test isnan(RKM.mean_inverse_effective_sample_size(repeat(START, 1, n), n))
end

@testset "a step of the third stage that is not taken adds no distance" begin
    # From the centre of a ball of the radius 2 the path of a step is a straight line: at its
    # middle the gradient points straight back, and a kick does not turn a direction that lies
    # along the gradient. So a step from the centre ends as far out as its step size, and it is
    # taken below the size 2 and not above it. The stage begins at 16, and after each step that
    # fails the rule proposes 8, then 4.46, 2.65 and 1.64: four steps are not taken, and the
    # fifth is.
    n, forgetting = 20, 49 / 51
    ball = mclmc_tuning_method(; value_and_gradient=walled, control=4.0, position=zeros(3), rng=random_stream(19),
        n_step_size=0, n_scale=0, n_length=n, step_size=16.0)
    # As in the set before: a call of t steps returns the position of the column t and the step
    # size of the step t + 1.
    ends = [kept(run!(ball; position=zeros(3), n_length=t)) for t in 0:n]
    path = reduce(hcat, [e.position for e in ends])
    positions, step_sizes = path[:, 2:end], [e.step_size for e in ends[1:n]]
    @test all(isfinite, step_sizes) && all(>(0), step_sizes)
    # Two estimates of a step size twice too large. The earlier one counts with the weight that
    # forgets, (n_averaged - 1) / (n_averaged + 1), and the two have one confidence.
    @test step_sizes[1:3] ≈ [16, 8, 8 * ((64 + forgetting) / (1 + forgetting))^(-1 / 6)] rtol = 1e-12
    # A step that is not taken leaves the position.
    taken = [path[:, t] != path[:, t+1] for t in 1:n]
    @test !any(taken[1:4]) && taken[5]
    # The tuning counts them: a call of t steps, those among its t.
    @test [e.not_taken for e in ends] == [(0, 0, count(!, taken[1:t])) for t in 0:n]
    @test norm(path[:, 6]) ≈ step_sizes[5] rtol = 1e-12
    elapsed = sum(step_sizes[taken])
    ess = [RKM.effective_sample_size(positions[i, :], 1, n) for i in 1:3]
    @test all(isfinite, ess) && all(>(0), ess)
    @test ends[end].decoherence_length ≈ 0.4 * elapsed * sum(1 ./ ess) / 3 rtol = 1e-9
    # The four steps that failed had the sizes 16, 8, 4.46 and 2.65: counted, they would add
    # 31 to the distance.
    @test sum(step_sizes) > elapsed + 31
end

@testset "the lengths of the stages are values of a call" begin
    # What a caller writes as a keyword is an input of a call under the same name.
    @test issubset((:n_step_size, :n_scale, :n_length, :energy_error_target, :n_averaged, :trust), keys(TUNING.inputs))
    # A direction, then two normal vectors a step.
    drawn(n) = D * (1 + 2n)
    short = (; n_step_size=3, n_scale=5, n_length=7)
    out = kept(transition!(PREPARED_TUNING; rng=random_stream(4), short...))
    @test transition!(PREPARED_TUNING; rng=random_stream(4), short...).rng == random_stream(4, drawn(15))
    @test all(isfinite, out.scale) && all(>(0), out.scale)
    @test isfinite(out.step_size) && out.step_size > 0
    # The interpreter runs the same stages.
    @test alike((:step_size, :decoherence_length, :scale, :position, :direction), run!(TUNING; rng=random_stream(4), short...), out)
    @test transition!(PREPARED_TUNING; rng=random_stream(4), n_step_size=0, n_scale=0, n_length=0).rng ==
        random_stream(4, drawn(0))
    # The third stage stores its positions, in as many columns as the method was built with.
    @test transition!(PREPARED_TUNING; rng=random_stream(4), n_step_size=1, n_scale=1, n_length=STAGES.n_length + 50).rng ==
        random_stream(4, drawn(2 + STAGES.n_length))
end

@testset "the tuning brings the energy error variance per dimension to its target" begin
    target = 5e-4
    tuned = tune(11)
    @test isfinite(tuned.step_size) && tuned.step_size > 0
    @test isfinite(tuned.decoherence_length) && tuned.decoherence_length > 0
    # Stage 3 measured the length: it is no longer the sqrt(d) that stage 2 leaves.
    @test abs(tuned.decoherence_length - sqrt(D)) > 1e-6
    @test norm(tuned.direction) ≈ 1 atol = 1e-12
    # Stage 2 finds each coordinate's standard deviation.
    @test all(abs.(tuned.scale ./ SCALES .- 1) .< 0.3)
    run = chain(tuned, 20_000; seed=5)
    @test all(isfinite, run.errors)
    @test target / 4 < sum(abs2, run.errors) / length(run.errors) / D < 4 * target
    @test run.off_unit < 1e-12
    # A start sixteen times smaller ends at the same step size: 16^6 in the variance of the energy error.
    other = tune(11; step_size=1 / 16)
    @test 1 / 2 < other.step_size / tuned.step_size < 2
end

# The tolerances of the next set against the Monte Carlo error, by an estimate
# made before any run (the set prints what the run found, to hold it against).
#
# - In the scale's coordinates the target has unit variances, and its widest
#   direction the variance 2.6. A coordinate's square is forgotten over a
#   distance of 2 to 6: the decoherence length, about sqrt(5), where the chain
#   swings freely, and 6 along the widest direction, where the swing (of the
#   length 2π sqrt(4 · 2.6)) is damped at the rate 1 / sqrt(5).
# - A step is 0.45 to 1 long: the leapfrog's size at this target and this
#   energy error is about 0.45 (arXiv:2412.08876, lemma 4.1, with a step of
#   the size h sqrt(5) for Hamiltonian Monte Carlo's h), and the two-stage row
#   takes up to about twice that.
# - So 400_000 steps hold 30_000 to 70_000 effective draws of the slowest
#   square, and 10_000 if this is three times too hopeful.
# - A variance from n draws of a Gaussian is in error by sqrt(2 / n) of
#   itself: 0.5% to 0.8% (1.4%). The bias at the target 5e-5 is 2.3% on the
#   docstring's scale. The mean of five such errors around that bias, with
#   neighbours correlated as the target's are, is 2.3% ± 0.5% (2.4% ± 0.8%).
#   The 8% below is eleven standard errors above it (seven).
# - A mean is in error by 1 / sqrt(n) of its scale and an entry of the
#   covariance by at most sqrt(2 / n), both under 1.5%, the latter beside the
#   bias: the 15% below is eight standard errors and more.
#
# What two runs found, both on GitHub's runners with Julia 1.10.14. The set
# prints these numbers; the first three are of the tuning and the chain at the
# target 5e-5.
#
#                                        RKM 0.1.95        RKM 0.1.96
#                                        24 December 2026  25 December 2026
#   step size                            1.0623            1.0544
#   decoherence length                   3.0601            3.0377
#   effective draws of the slowest
#   square in 400_000 steps              97_476            97_290
#   variances off on average, at 5e-5    0.254%            0.256%
#   variances off on average, at 5e-2    2.200%            2.203%
#
# The estimate has 30_000 to 70_000 effective draws, and 2.3% at 5e-5. The
# quarter of a percent found there is no more than the Monte Carlo error,
# sqrt(2 / 97_000) = 0.45% for one variance, so at 5e-5 the bias is below
# what this chain resolves. Both tolerances held in both runs with more room
# than the estimate gives them.
#
# What differs between the two versions:
#
# - The effective sample size. In 0.1.95 it was numpyro's rule on one chain,
#   with Stan's bound; in 0.1.96 `effective_sample_size` is the rule of
#   MCMCDiagnosticTools 0.3.20 on the same one chain (its `ess` with
#   `kind = :basic` and `split_chains = 1`), with every lag summed
#   (src/diagnostics.jl). It counts the effective draws of the slowest
#   square, and in the tuning's third stage it sets the decoherence length of
#   each of the two chains. So every percentage is of a chain that ran with a
#   length that its version's estimator gave.
# - The second stage. In 0.1.95 it set the scale after its last step, divided
#   the step size by the root mean square of new scale over old, and began
#   the rule of the step size again. In 0.1.96 it sets the scale before the
#   last fifth of its steps, carries the step size and the rule's estimates
#   over to it (`carry`, src/mclmc.jl), and those steps try the size at that
#   scale. The step size takes no effective sample size, so its move is not
#   the estimator's. By the two texts it is this stage's: no run has changed
#   the stage and kept the estimator.
#
# A step of a chain draws from the same stream in both runs, and so does the
# tuning. So the second run is no independent measurement of the first one's
# percentages: that the two agree to a hundredth of themselves says less
# than two chains with draws of their own would.
@testset "a correlated Gaussian is recovered, and the bias falls with the energy error target" begin
    tuned = tune(21; energy_error_target=5e-5)
    started = time()
    fine = chain(tuned, 400_000; seed=6)
    seconds = time() - started
    @test all(abs.(row_mean(fine.positions)) .< 0.15 .* SCALES)
    @test all(abs.(covariance(fine.positions) .- COVARIANCE) .< 0.15 .* SCALES .* SCALES')
    @test variance_bias(fine.positions) < 0.08
    # A target a thousand times larger: a step about three times as long (1000^(1/6)).
    coarse = chain(tune(21; energy_error_target=5e-2), 100_000; seed=6)
    @test variance_bias(coarse.positions) > variance_bias(fine.positions)
    n = size(fine.positions, 2)
    squares = abs2.(fine.positions .- row_mean(fine.positions))
    slowest = minimum(RKM.effective_sample_size(squares[i, :], 1, n) for i in 1:D)
    println("mclmc: at the energy error target 5e-5 the step size is ", tuned.step_size, " and the decoherence length ",
        tuned.decoherence_length, "; ", n, " steps hold ", round(slowest), " effective draws of the slowest coordinate's ",
        "square; the variances are off by ", variance_bias(fine.positions), " on average, and by ",
        variance_bias(coarse.positions), " at the target 5e-2; the ", n, " steps took ", round(seconds; digits=2), " seconds")
end

# ---- The target's evaluations, and the size of the tuning's program -------

# The Gaussian as a Julia function that counts its calls, and the calls that `f()` makes.
const CALLS = Ref(0)
counted(q, curvature) = (CALLS[] += 1; joint(q, curvature))
calls(f) = (CALLS[] = 0; f(); CALLS[])

@testset "a step evaluates the target once for each drift, and once more where it starts without a value" begin
    # `minimal_norm` has two drifts.
    for cached in (nothing, joint(START, CURVATURE))
        step = mclmc_method(; value_and_gradient=counted, control=CURVATURE, position=START, direction=DIRECTION,
            rng=random_stream(0), step_size=0.1, decoherence_length=sqrt(D), cached)
        @test calls(() -> run!(step)) == 2 + isnothing(cached)
        # The places at which its program calls the target, by the regions around each. With the value given, the
        # row has two exits, for the log density, which is read after the row and in no round. Every round of the
        # row is the same code, which the program holds once, so the target stands at one place. Without the value
        # the target is called at the start too, and the log density is read off its last result after the row, so
        # the row has one exit. A row of more drifts has the same places.
        sites = filter(site -> site.kernel === :value_and_gradient, resolved_kernel_sites(getfield(step, :program)))
        @test [map(first, site.regions) for site in sites] ==
            (isnothing(cached) ? [(), (:repeat,)] : [(:repeat,)])
    end
end

@testset "the tuning evaluates the target once at its start and once for each drift, and its program holds a step for each stage" begin
    counting = mclmc_tuning_method(; value_and_gradient=counted, control=CURVATURE, position=START, rng=random_stream(0),
        n_step_size=2, n_scale=2, n_length=2, step_size=0.4)
    # The static schedule exists for a target that is a Julia function, which is never called
    # where its result may be current.
    @test resolve_method(counting.method; valid=keys(counting.inputs), outputs=counting.outputs) isa RKM.ResolvedMethod
    prepared = prepare_julia(counting)
    # One evaluation at the start, which a call without a step returns, and two for each step,
    # from the interpreter and from the compiled method alike.
    for (stages, expected) in (((0, 0, 0), 1), ((0, 3, 0), 7), ((2, 2, 2), 13))
        lengths = NamedTuple{(:n_step_size, :n_scale, :n_length)}(stages)
        @test calls(() -> run!(counting; lengths...)) == expected
        @test calls(() -> transition!(prepared; lengths...)) == expected
    end
    # What the text has: a step once in each of the three stages. A step's program calls the
    # target at one place, after the drift in the round of its row. The log density makes the
    # row's two exits differ, and every round of it is the same code, which the program holds
    # once. At the first kick the gradient is at hand, from the step before or from the
    # tuning's start. The text reads the target once before the first stage, to refuse a start
    # that is not finite; without that read the scheduler would compute it there, where every
    # path reads it first. That makes 1 + 3 places. A stage whose first round is set apart, or
    # which is copied into both exits of the stage before, shows here as more places, and each
    # copy of a step is compiled.
    program = getfield(counting, :program)
    places = count(site -> site.kernel === :value_and_gradient, resolved_kernel_sites(program))
    scheduled, in_text = RKM._program_size(program).instructions, RKM._method_size(counting.method.body)
    println("mclmc: the tuning's scheduled program has ", scheduled, " instructions for the ", in_text,
        " of its method, and calls a target that is a Julia function at ", places, " places; with the target as a ",
        "kernel it has ", RKM._program_size(getfield(TUNING, :program)).instructions, " for ",
        RKM._method_size(TUNING.method.body))
    # Each of these places with the loops and branches around it, the outermost first. A region is named as
    # `resolved_kernel_sites` names it, with the value that counts or chooses it: `first`, `body`, `finish` and
    # `empty` are the first round of a loop that is set apart, its later rounds, and what follows the loop after a
    # round and without one; `repeat` is a round that every trip of its loop runs.
    sites = filter(site -> site.kernel === :value_and_gradient, resolved_kernel_sites(program))
    for (i, site) in enumerate(sites)
        println("mclmc:   place ", lpad(i, 2), ": ", isempty(site.regions) ? "outside every loop and branch" :
            join((string(kind, " of ", guard) for (kind, guard) in site.regions), " > "))
    end
    under(kind) = count(site -> any(region -> first(region) === kind, site.regions), sites)
    println("mclmc:   of these places, ", under(:first), " stand in a first round that is set apart, ", under(:finish),
        " in what follows a loop after a round, and ", under(:empty), " in what follows a loop without one")
    @test places == 4
    # The package's own measure of a program grown by copies (`program_notes`, `:larger_than_method`).
    @test scheduled <= 4 * in_text
end

# ---- The forms -----------------------------------------------------------

@testset "both methods resolve, and the JAX and C++ front ends take them as written" begin
    for (name, method) in (:mclmc_step => STEP, :mclmc_tuning => TUNING)
        # The static schedule, with no scratch quantity named.
        @test resolve_method(method.method; valid=keys(method.inputs), outputs=method.outputs) isa RKM.ResolvedMethod
        @test occursin("def ", jax_source(method))
        @test occursin(String(name), cpp_source(method; name))
        @test occursin(String(name), cpp_header(method; name))
    end
    # The third stage writes a column of its positions at each step. In the form that C++ and wasm
    # are printed from, such a write is in place unless ReactiveKernels names the array as one that
    # keeps a copy for each write, with its reason. It names an array that an assignment names, and
    # a value that an update is told and writes is held by an assignment. So the stage fills a
    # matrix that it makes itself, and the list names none of the tuning's arrays.
    copied_at_each_write = RKM.Procedures.slice_copies(resolved_procedure(TUNING).procedure)
    @test isempty(copied_at_each_write)
end

# Every output of a prepared call, copied out of the prepared method's buffers.
copied(out) = map(x -> x isa AbstractArray ? copy(x) : x, out)
# A call of a method for its other forms: what goes in, by name, and what compiled Julia returns.
function call_of(method, prepared; updates...)
    entry = merge(method.inputs, values(updates))
    (; entry, result=copied(transition!(prepared; updates...)))
end
# A value as a line for test/mclmc.py: its name, its kind and its numbers, a matrix column by column.
line(name, x::AbstractMatrix) = iszero(x) ? join(Any[name, "zeros", size(x)...], ' ') :
    join(Any[name, "matrix", size(x)..., x...], ' ')
line(name, x::AbstractVector) = join(Any[name, "vector", x...], ' ')
line(name, x::NamedTuple{(:key, :counter)}) = join(Any[name, "stream", x.key, x.counter], ' ')
line(name, x::Integer) = join(Any[name, "integer", x], ' ')
line(name, x::AbstractFloat) = join(Any[name, "number", x], ' ')
written(call) = join(["case"; ["in " * line(n, call.entry[n]) for n in keys(call.entry)];
    ["out " * line(n, call.result[n]) for n in keys(call.result)]], '\n')

# The three calls of the tuning that its other forms run, from one stream, by compiled Julia.
#
# The stages 2, 1 and 1 are the smallest call that hands the stream down two calls of updates
# and back, a stage after a stage: a direction, then two normal vectors for each of four
# steps. A draw out of its order shows in the position, a lost one in the counter. That call
# holds the stream, the step size after four updates of its rule, the position, the direction,
# the value and the gradient. Its scale and its decoherence length are no estimates: they come
# back as the entry's and as sqrt(d).
#
# The longer call holds those two by a value. It has both estimates, the scale from thirty
# positions and the decoherence length from the effective sample size of sixty, which is the
# `@traceable` function that the third stage calls.
#
# The last call has the short one's stages far out (`FAR`), where no step is taken: each stage counts its own.
#
# What each call has is held here, before another form is compared with it.
function tuning_calls(key)
    short = call_of(TUNING, PREPARED_TUNING; rng=random_stream(key), SHORT...)
    estimating = call_of(TUNING, PREPARED_TUNING; rng=random_stream(key), ESTIMATING...)
    lost = call_of(TUNING, PREPARED_TUNING; rng=random_stream(key), SHORT..., FAR...)
    for (call, stages) in ((short, SHORT), (estimating, ESTIMATING), (lost, SHORT))
        @test call.result.rng == random_stream(key, D * (1 + 2 * sum(stages)))
    end
    @test short.result.scale == short.entry.scale
    @test short.result.decoherence_length == sqrt(D)
    @test all(estimating.result.scale .!= estimating.entry.scale)
    @test all(s -> isfinite(s) && s > 0, estimating.result.scale)
    @test isfinite(estimating.result.decoherence_length) && estimating.result.decoherence_length > 0
    @test estimating.result.decoherence_length != sqrt(D)
    @test Tuple(lost.result[n] for n in NOT_TAKEN) == Tuple(SHORT)
    @test lost.result.position == START
    @test lost.result.scale == FAR.scale
    @test 0 < lost.result.step_size < FAR.step_size / 8
    (; short, estimating, lost)
end

@testset "the JAX modules take the same step and run the same tuning" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON for the JAX checks of MCLMC"
    else
        mktempdir() do dir
            write(joinpath(dir, "mclmc_step.py"), jax_source(STEP))
            write(joinpath(dir, "mclmc_tuning.py"), jax_source(TUNING))
            write(joinpath(dir, "mclmc_ball.py"), jax_source(BALL))
            steps = [call_of(STEP, PREPARED_STEP; rng=random_stream(key)) for key in (7, 831, -3)]
            @test all(call -> call.result.rng.counter == 2D, steps)
            lost_steps = [call_of(STEP, PREPARED_STEP; rng=random_stream(key), FAR..., decoherence_length=FAR.step_size)
                for key in (7, 831, -3)]
            @test all(call -> call.result.energy_error == Inf && call.result.position == START, lost_steps)
            # Two streams, so that each of the tuning's three calls is also two lanes of a batch.
            tunings = [tuning_calls(key) for key in (7, 831)]
            write(joinpath(dir, "mclmc_step.txt"), join(written.(steps), '\n'))
            write(joinpath(dir, "mclmc_step_lost.txt"), join(written.(lost_steps), '\n'))
            write(joinpath(dir, "mclmc_tuning.txt"), join([written(calls.short) for calls in tunings], '\n'))
            write(joinpath(dir, "mclmc_tuning_estimating.txt"), join([written(calls.estimating) for calls in tunings], '\n'))
            write(joinpath(dir, "mclmc_tuning_lost.txt"), join([written(calls.lost) for calls in tunings], '\n'))
            # The ball: two lanes that leave different steps of one stage.
            balls = [call_of(BALL, PREPARED_BALL; rng=random_stream(key)) for key in (11, 12)]
            @test allunique([call.result.n_scale_failed for call in balls])
            write(joinpath(dir, "mclmc_ball.txt"), join(written.(balls), '\n'))
            # One Python process and five compilations: the step's and the tuning's module alone and as lanes of a
            # batch, and the ball's as lanes. The lengths of the stages are arguments, and so are the scale and the
            # step size, so the other calls compile nothing.
            script = joinpath(@__DIR__, "mclmc.py")
            @test success(pipeline(`$python $script $dir`; stdout, stderr))
        end
    end
end

@testset "compiled C++ runs the same tuning" begin
    # One program and one compilation: the short call is case 1, the longer one case 2, the one without a step that
    # is taken case 3, and a call that is refused.
    calls = values(tuning_calls(7))
    decl, body = String[], IOBuffer()
    for (k, call) in enumerate(calls)
        println(body, "static void case_$k(void) {\n  mclmc_tuning_inputs in = {0};\n  mclmc_tuning_outputs out = {0};")
        assign!(body, decl, "in", NamedTuple{TUNING.program.inputs}(map(n -> call.entry[n], TUNING.program.inputs)))
        buffers!(body, decl, "out.rk_result", call.result)
        println(body, "  int status = mclmc_tuning(&in, &out);\n  printf(\"case $k status %d\\n\", status);")
        emit_print(body, "$k out", "out.rk_result", call.result)
        println(body, "}")
    end
    far = merge(first(calls).entry, (; position=fill(1e200, D)))
    refusal!(body, decl, :mclmc_tuning, "refused", 1,
        NamedTuple{TUNING.program.inputs}(map(n -> far[n], TUNING.program.inputs)), first(calls).result)
    host = host_program(decl, String(take!(body)), [["case_$k" for k in eachindex(calls)]; "refused_1"])
    lines = output_lines(compile_and_run(cpp_source(TUNING; name=:mclmc_tuning), cpp_header(TUNING; name=:mclmc_tuning), host))
    for (k, call) in enumerate(calls)
        @test lines[("case", "$k")] == "status 0"
        # The stream after the call has the same bits.
        for n in keys(call.result.rng)
            @test parity(lines, k, "out.rng.$n", call.result.rng[n]; exact=true)
        end
        # Every other output agrees within 1e-9, the bound that test/mclmc.py states for the
        # JAX module, and not to the helper's twelve digits. A normal draw goes through the
        # C library's logarithm and root, and a step's kick and refresh through its
        # exponentials and a further logarithm, which round differently from Julia's in the
        # last place for about one argument in a hundred (test/portable_c_host.jl). Each step
        # carries such a difference on, the rule of the step size takes a power of the energy
        # error, and the longer call is a hundred steps. A fault is larger by many orders: a
        # draw out of its order, or an estimate that was not made.
        for n in (:step_size, :decoherence_length, :scale, :position, :direction, :logdensity, :gradient)
            @test parity(lines, k, "out.$n", call.result[n]; atol=1e-9)
        end
        for n in NOT_TAKEN
            @test parity(lines, k, "out.$n", call.result[n]; exact=true)
        end
    end
    # A start at which the target has no finite value is an `ArgumentError` of the text: the status 1, and nothing
    # is written.
    @test lines[("refused", "1")] == "status 1 unchanged 1"
end

end
