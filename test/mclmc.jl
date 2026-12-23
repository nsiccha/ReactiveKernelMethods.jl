# MCLMC and its tuning: properties and closed forms, on a correlated Gaussian
# of five coordinates. Nothing here compares digits with another
# implementation. Two methods are compiled, the step and the tuning; every
# other check runs a method in the interpreter.
module TestMCLMC

using Test, Random, LinearAlgebra, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernelMethods as RKM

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

const STAGES = (2000, 20_000, 5000)
step_method(; options...) = mclmc_method(; value_and_gradient=gaussian, control=CURVATURE, position=START,
    direction=DIRECTION, rng=random_stream(0), step_size=0.4, decoherence_length=sqrt(D), options...)
tuning_method(; options...) = mclmc_tuning_method(; value_and_gradient=gaussian, control=CURVATURE, position=START,
    rng=random_stream(0), stages=STAGES, step_size=1.0, options...)

const STEP_OUTPUTS = (:position, :direction, :logdensity, :gradient, :energy_error, :rng)
const TUNING_OUTPUTS = (:step_size, :decoherence_length, :scale, :position, :direction, :logdensity, :gradient, :rng)
const STEP = step_method()
const TUNING = tuning_method()
const PREPARED_STEP = prepare_julia(STEP)
const PREPARED_TUNING = prepare_julia(TUNING)

# Two results agree to rounding in every named part; a part without a value (NaN) agrees with one.
alike(names, a, b) = all(n -> isapprox(a[n], b[n]; rtol=1e-9, atol=1e-12, nans=true), names)

# What a tuning returns, copied out of the prepared method's buffers.
kept(out) = (; out.step_size, out.decoherence_length, scale=copy(out.scale), position=copy(out.position),
    direction=copy(out.direction))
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

# ---- The kick and the refresh --------------------------------------------

# One update alone, on the package's phase point.
alone(update!, more; outputs) = compile_state_transition(RKM.microcanonical_phasepoint, update!,
    (; position=START, direction=DIRECTION, kinetic=0.0, scale=ones(D), control=CURVATURE, more...);
    bindings=(; target=joint), hints=(; logdensity=0.0, gradient=START), outputs)
const KICK = alone(RKM.microcanonical_kick!, (; step_size=0.3); outputs=(:direction, :kinetic))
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
    # Where the gradient is zero the direction stays and nothing is gained.
    still = run!(KICK; position=zeros(D))
    @test still.direction == DIRECTION
    @test still.kinetic == 0
end

@testset "the refresh is the printed one, and none at an infinite length" begin
    # Equations 27 to 30 of arXiv:2212.08549: (u + ν z) / |u + ν z| with ν² = (exp(2 t / L) - 1) / d.
    for (duration, decoherence_length) in ((0.2, 1.5), (3.0, 0.5), (1e-9, 1.0))
        nu = sqrt(expm1(2 * duration / decoherence_length) / D)
        out = run!(REFRESH; duration, decoherence_length)
        @test out.direction ≈ normalize(DIRECTION .+ nu .* NOISE) rtol = 1e-12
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

@testset "without the refresh a step conserves the energy to the order of its splitting" begin
    for (name, row) in pairs(SYMMETRIC_SPLITTINGS)
        flow = step_method(; splitting=name, decoherence_length=Inf)
        # Over a fixed time the energy drifts by the order h^order: half the step, 2^order times less.
        coarse, fine = energy_drift(flow, 0.05, 8), energy_drift(flow, 0.025, 16)
        @test coarse < 0.05
        @test row.order - 0.5 < log2(coarse / fine) < row.order + 0.5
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
    # The direction is refreshed all the same, before the step and after it.
    turned = run!(wall; decoherence_length=1.0)
    @test !isfinite(turned.energy_error)
    @test turned.position == start
    @test norm(turned.direction - ahead) > 1e-3
    @test norm(turned.direction) ≈ 1 atol = 1e-14
    # A step that stays inside is taken.
    inside = run!(wall; step_size=0.1)
    @test isfinite(inside.energy_error)
    @test inside.position != start
end

@testset "what a method refuses when it is made" begin
    @test_throws "at least two coordinates" mclmc_method(; value_and_gradient=joint, position=[0.5], direction=[1.0],
        rng=random_stream(0), step_size=0.1, decoherence_length=1.0)
    @test_throws "vector of Float64" step_method(; position=Float32.(START))
    @test_throws "random_stream(key)" step_method(; rng=nothing)
    @test_throws "unknown splitting" step_method(; splitting=:verlet)
    @test_throws ArgumentError step_method(; step_size=0.0)
    @test_throws ArgumentError step_method(; decoherence_length=0.0)
    @test_throws ArgumentError step_method(; direction=zeros(D))
    @test_throws ArgumentError step_method(; scale=[1.0, 1.0, 0.0, 1.0, 1.0])
    @test_throws DimensionMismatch step_method(; direction=ones(D + 1))
    @test_throws "three numbers of steps" tuning_method(; stages=(10, 10))
    @test_throws "capacity" tuning_method(; capacity=STAGES[3] - 1)
    @test_throws ArgumentError tuning_method(; energy_error_target=0.0)
end

# ---- The tuning ----------------------------------------------------------

@testset "the tuning's rule halves the step size after a step that failed" begin
    # From the origin every step leaves the ball, so the one step of stage 1 fails.
    pit = mclmc_tuning_method(; value_and_gradient=walled, control=1e-6, position=zeros(3), rng=random_stream(2),
        stages=(1, 0, 0), step_size=0.8)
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
end

@testset "the lengths of the stages are values of a call" begin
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
    @test transition!(PREPARED_TUNING; rng=random_stream(4), n_step_size=1, n_scale=1, n_length=STAGES[3] + 50).rng ==
        random_stream(4, drawn(2 + STAGES[3]))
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

@testset "a correlated Gaussian is recovered, and the bias falls with the energy error target" begin
    fine = chain(tune(21; energy_error_target=5e-5), 100_000; seed=6)
    @test all(abs.(row_mean(fine.positions)) .< 0.15 .* SCALES)
    @test all(abs.(covariance(fine.positions) .- COVARIANCE) .< 0.15 .* SCALES .* SCALES')
    @test variance_bias(fine.positions) < 0.08
    # A target a thousand times larger: a step about three times as long (1000^(1/6)).
    coarse = chain(tune(21; energy_error_target=5e-2), 100_000; seed=6)
    @test variance_bias(coarse.positions) > variance_bias(fine.positions)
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
end

end
