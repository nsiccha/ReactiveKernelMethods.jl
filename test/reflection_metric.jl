# The same windows go through WarmupHMC's fit and the fit embedded in our
# method. Every comparison uses returned directions only up to sign.
module ReflectionMetric
using Test, LinearAlgebra, Random
import WarmupHMC as WH
import ReactiveKernelMethods as RKM

function window(rng, scales, n)
    d = length(scales)
    basis = Matrix(qr(randn(rng, d, d)).Q)
    z = randn(rng, d, n)
    basis * (z .* scales), -basis * (z ./ scales)
end

function check_frame(P, G, k)
    d, n = size(P)
    old = ones(d)
    f = RKM._adaptive_fit(P, G, n, zeros(d, k), old)
    frame = WH.MatrixFactorization(WH.SuccessiveReflections(d), Diagonal(copy(old)))
    loss = WH.update_loss!(frame, P, G; max_reflections=k)
    # WarmupHMC uses a truncated decomposition for the leading direction.
    @test f.fit.loss ≈ loss rtol=1e-5
    @test f.fit.variance ≈ diag(frame.m2).^2 rtol=1e-6
    @test f.count == length(frame.m1.reflections)
    x = collect(range(-0.2, 0.9; length=d))
    @test RKM._reflect_vector(x, f.H, f.count, true) ≈ frame.m1 * x atol=1e-6
    @test RKM._reflect_vector(x, f.H, f.count, false) ≈ frame.m1 \ x atol=1e-6
    @test all(iszero, f.H[:, f.count+1:end])
    f.count
end

@testset "library singular directions and refitted diagonal" begin
    rng = Xoshiro(2)
    @test check_frame(window(rng, ones(5), 96)..., 4) == 0
    P, G = window(rng, [0.01, 0.1, 1.0, 2.0, 3.0], 96)
    @test check_frame(P, G, 1) == 1
    @test check_frame(P, G, 4) > 1

    # A rank-one block, plus invalid values in the stale suffix of the ring.
    u = normalize([1.0, -0.5, 0.1])
    q = u * transpose(collect(-3.0:3.0))
    g = -q ./ 4
    too_long = [permutedims(q); fill(NaN, 5, 3)]
    @test RKM._window_columns(too_long, 7) == [q zeros(3, 5)]
    check_frame(q, g, 3)
    empty_fit = RKM._frame_proposal(too_long, too_long, 0, ones(3), false, zeros(3, 3), 0, ones(3), nothing)
    @test empty_fit.winner == 1 && empty_fit.condition == 1
    @test empty_fit.diagonal.variance == ones(3)
    @test empty_fit.adaptive.count == 0
end

@testset "window spreads at constant and nearly constant coordinates" begin
    for T in (Float32, Float64)
        # A rounded mean of three copies of 0.1 need not be exactly 0.1.
        constant = fill(T(-0.1), 1, 3)
        varying = T[1 2 3]
        for (P, G) in ((constant, varying), (varying, constant))
            fit = RKM._window_fit(P, G, 3, ones(T, 1))
            @test isinf(fit.loss)
            @test isinf(RKM._frame_summary(P, G, 3, ones(T, 1)).condition)
        end
        # Subtracting the rounded absolute mean loses a significant part
        # of the variance. Neither the shift nor the stale suffix contributes.
        a = T(2)^10
        x = T[a a+eps(a) a+eps(a) NaN]
        m = RKM._window_moments(x, 3)
        @test m.sd[1] ≈ eps(a) / sqrt(T(3))
        @test vec(m.centered) ≈ T[-2, 1, 1, 0] .* (eps(a) / 3)
    end
end

@testset "old frame, candidate scores and the change of shape" begin
    P, G = window(Xoshiro(13), [0.1, 0.2, 1.0, 2.0, 6.0], 96)
    d, n = size(P)
    f = RKM._adaptive_fit(P, G, n, zeros(d, 4), ones(d))
    X = hcat([RKM._reflect_vector(p, f.H, f.count, false) for p in eachcol(P)]...)
    Y = hcat([RKM._reflect_vector(g, f.H, f.count, false) for g in eachcol(G)]...)
    current = RKM._reflection_summary(P, G, n, f.H, f.count, f.fit.variance)
    @test current.condition ≈ 1
    @test current.loss ≈ f.fit.loss
    @test current.worst ≈ f.fit.worst
    @test RKM._frame_summary(X, Y, n, f.fit.variance).loss ≈ current.loss
    # In the original frame all marginal scales already fit. Only a
    # change of shape can call a restart here.
    m = RKM._window_fit(P, G, n, ones(d)).variance
    proposal = RKM._frame_proposal(permutedims(P), permutedims(G), n, m, false, f.H, 0, ones(d), nothing)
    @test proposal.condition ≈ 1
    @test proposal.winner == 3
    @test proposal.improvement > 2
    @test proposal.diagonal.loss > proposal.adaptive.fit.loss

    unit, scale = collect(1.0:d), collect(d:-1.0:1.0)
    a, b = 0.1randn(Xoshiro(4), d, 3), 0.1randn(Xoshiro(6), d, 3)
    gain = 1 .+ vec(sum(a .* b; dims=1))
    w = RKM._pathfinder_window(P, G, unit, scale, a, b, gain)
    @test w.P ≈ hcat([RKM._pf_solve(unit, scale, a, b, gain, p) for p in eachcol(P)]...)
    @test w.G ≈ hcat([RKM._pf_transpose(unit, scale, a, b, g) for g in eachcol(G)]...)
end

@testset "the two matrix-free products of the relative metric" begin
    # Materialize only this small test oracle. The method uses vectors.
    d = 7
    rng = Xoshiro(74)
    x = randn(rng, d)
    H = hcat([normalize(randn(rng, d)) for _ in 1:3]...)
    a = 0.1randn(rng, d, 4)
    b = 0.1randn(rng, d, 4)
    gain = 1 .+ vec(sum(a .* b; dims=1))
    unit, scale = exp.(randn(rng, d)), exp.(randn(rng, d))
    pf = (; unit, scale, along=a, across=b, gain)
    C = Diagonal(unit) * prod([I + a[:, i] * b[:, i]' for i in 4:-1:1]) * Diagonal(scale)
    Q = prod([I - 2h * h' for h in eachcol(H)])
    frames = [(; kind, H, count=3, variance=exp.(randn(rng, d))) for kind in 1:3]
    scale_of(f) = (I, C, Q)[f.kind] * Diagonal(sqrt.(f.variance))
    for A in frames, B in frames
        M = scale_of(A) \ scale_of(B)
        @test RKM._relative_normal(x, A, B, pf) ≈ M' * (M * x)
        @test RKM._shape_change(Inf, A, B, pf) ≈ cond(M) rtol=1e-6
    end
end

include("reflection_shape.jl")

@testset "restart evidence for a ridge with well fitted marginal scales" begin
    P, G = window(Xoshiro(13), [0.1, 0.2, 1.0, 2.0, 6.0], 96)
    d, n = size(P)
    old = RKM._window_fit(P, G, n, ones(d)).variance
    H = zeros(d, 4)
    q = RKM._frame_proposal(permutedims(P), permutedims(G), n, old, false, H, 0, ones(d), nothing)
    A = RKM._metric_frame(1, H, 0, ones(d), old, ones(d))
    B = RKM._metric_frame(q.winner, q.adaptive.H, q.adaptive.count, q.adaptive.fit.variance,
        q.diagonal.variance, q.pathfinder.variance)
    # Use WarmupHMC's own norm estimate as a test oracle for both actions.
    squared(a, b) = WH._largest_singular_value((w, v) -> copyto!(w, RKM._relative_normal(v, a, b, nothing)), d)^2
    shape = RKM._shape_evidence(q.improvement, (squared(A, B), true), (squared(B, A), true))
    options = (; diagonal=Diagonal(sqrt.(old)),
        adaptive=WH.MatrixFactorization(WH.SuccessiveReflections(d), Diagonal(ones(d))))
    oracle = WH._metric_change_condition(options, :diagonal, P, G; max_reflections=4)
    @test shape ≈ oracle rtol=1e-4
    @test RKM._shape_change(q.improvement, A, B, nothing) ≈ oracle rtol=1e-4
    @test q.condition < 2 <= shape
    @test RKM._shape_evidence(q.improvement, (4.0, true), (NaN, false)) == 1
    @test RKM._shape_evidence(q.improvement, (Inf, true), (1.0, true)) == 1
    @test RKM._shape_evidence(q.improvement, (1.0, true), (2.25, true)) == 1.5
end

@testset "later singular directions and a ridge spread across the frame" begin
    # The leading gradient direction has projected loss log(9)^2. Only
    # the second direction fits, even though both coordinates fail.
    z = [1.0 -1.0 0 0; 0 0 1.0 -1.0] .* sqrt(1.5)
    Q = [0.8 -0.6; 0.6 0.8]
    P = Q * z
    G = -Q * Diagonal([9.0, 1.0]) * z
    for T in (Float32, Float64)
        direction(k) = RKM._window_direction(T.(G), T.(P), T.(G), 4, trues(2), k, log(T(2)))
        @test !direction(1).found
        next = direction(2)
        @test next.found
        @test abs.(RKM._reflect(T.(Q[:, 2]), next.v)) ≈ T[0, 1] atol=10eps(T)
    end

    # Only one coordinate fails the marginal screen. Its block cannot
    # supply a reflection. The leading centered position over all axes can.
    u = sqrt.([0.60; fill(0.05, 8)])
    x = randn(Xoshiro(123), 64, 9)
    z = sqrt(63.0) .* Matrix(qr(x .- sum(x; dims=1) ./ 64).Q)'
    P = z + 7 .* u * (u' * z)
    G = -z + (7 / 8) .* u * (u' * z)
    old = ones(9)
    ordinary = RKM._fit_reflections(P, G, 64, zeros(9, 4), old, false)
    @test ordinary.count == 0
    @test check_frame(P, G, 4) == 1
end
end
