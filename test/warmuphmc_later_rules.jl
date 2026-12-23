# The rules WarmupHMC gained after 0.3.14 that the warm-up has, each against
# WarmupHMC's own function on inputs small enough to check by hand, and against
# WarmupHMC's own window code (`test/warmuphmc_oracle.jl`) where a run shows the
# rule acting. The line numbers in `src` are those of WarmupHMC 0.3.54.
module WarmupHMCLaterRules
using Test, Random, LinearAlgebra
using ReactiveKernelMethods
import ReactiveKernelMethods as RKM
import WarmupHMC as WH
const DH = WH.DynamicHMC
import LogDensityProblems as LDP
import DifferentiationInterface as DI
import Enzyme

include(joinpath(@__DIR__, "warmuphmc_targets.jl"))
include(joinpath(@__DIR__, "warmuphmc_oracle.jl"))

# What the halo recorder hands the scale rule for one coordinate: the sums of
# its leaves about the first one, and how many gradients lie on each side of
# zero.
function recorded_sums(q, g)
    dq, dg = q .- q[1], g .- g[1]
    (; shift_g=[g[1]], sum_q=[sum(dq)], sum_qq=[sum(abs2, dq)], sum_g=[sum(dg)], sum_gg=[sum(abs2, dg)],
       above=[count(>(0), g)], below=[count(<(0), g)])
end

# Positions and gradients of four leaves of one coordinate, then whether the
# coordinate gets a scale and whether the slope sets it. By hand, for the
# second case: the gradients' mean is -11.625, so the slope gives
# sqrt(2) / 11.625 = 0.1217, against sqrt(1.291 / 1.377) = 0.968 from the spreads.
const SCALE_CASES = (
    ("gradients on both sides", [-1.0, 0.0, 1.0, 2.0], [1.0, 0.1, -1.0, -2.2], true, false),
    ("one side, the slope gives the smaller scale", [10.0, 11.0, 12.0, 13.0], [-10.0, -11.0, -12.5, -13.0], true, true),
    ("one side, the spreads give the smaller scale", [0.001, 0.002, 0.003, 0.004], [-0.1, -5.0, -10.0, -20.0], true, false),
    ("one side and a zero", [5.0, 6.0, 7.0, 8.0], [0.0, -1.0, -2.0, -3.0], true, true),
    ("one gradient on the other side", [5.0, 6.0, 7.0, 8.0], [0.01, -3.0, -4.0, -5.0], true, false),
    ("constant gradient", [1.0, 2.0, 3.0, 4.0], [-2.0, -2.0, -2.0, -2.0], true, true),
    ("positions at rest", [3.0, 3.0, 3.0, 3.0], [1.0, -1.0, 2.0, -2.0], true, false),
    ("no gradient", [1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0], false, false),
    ("a position that is not finite", [NaN, 1.0, 2.0, 3.0], [1.0, -1.0, 2.0, -2.0], false, false),
)

# `update_loss!(::Diagonal, …)`, `src/MatrixExpressions.jl` lines 489 to 519.
@testset "the diagonal scale is WarmupHMC's, with its one-sided limit" begin
    old = 0.25
    for (name, q, g, usable, limited) in SCALE_CASES
        @testset "$name" begin
            n = length(q)
            theirs, their_limit = Diagonal([old]), [false]
            their_loss = WH.update_loss!(theirs, reshape(q, 1, n), reshape(g, 1, n); tail_limits=their_limit)
            s = recorded_sums(q, g)
            spreads = RKM._halo_spreads(n, s.sum_q, s.sum_qq, s.sum_g, s.sum_gg)
            fit = RKM._diagonal_scale(spreads[1], spreads[2], s.shift_g .+ s.sum_g ./ n, s.above, s.below,
                [old], sqrt(2.0))
            @test fit.scale ≈ [theirs[1, 1]] rtol=1e-10
            @test fit.loss ≈ [their_loss] rtol=1e-10
            @test fit.limited == their_limit == [limited]
            @test fit.usable == [usable]
            @test (only(fit.scale) == old) == !usable
            # The refit the chain binds, from the same sums.
            refit = RKM._halo_refit_value(n, s.sum_q, s.sum_qq, s.sum_g, s.sum_gg, s.shift_g, s.above,
                s.below, [old^2])
            @test refit ≈ [theirs[1, 1]^2] rtol=1e-10
        end
    end
    # The slope's scale by hand.
    s = recorded_sums([10.0, 11.0, 12.0, 13.0], [-10.0, -11.0, -12.5, -13.0])
    spreads = RKM._halo_spreads(4, s.sum_q, s.sum_qq, s.sum_g, s.sum_gg)
    fit = RKM._diagonal_scale(spreads[1], spreads[2], [-11.625], s.above, s.below, [old], sqrt(2.0))
    @test fit.scale ≈ [sqrt(2.0) / 11.625]
    @test s.above == [0] && s.below == [4]
end

# The counts are kept as the sums are: a leaf that takes a row of the ring
# gives the row's old leaf back. They must equal a count over the rows the ring
# holds at any evaluation. The chain starts three standard deviations out, so
# the first windows hold coordinates whose gradients all have one sign.
@testset "the recorder counts its gradients above and below zero" begin
    g = ScaledGaussian(exp.(range(-2, 2; length=5)))
    proto = warmuphmc_prototype(Float64, 5; n_draws=100, segment_evaluations=1, halo=:ring)
    method = warmuphmc_method(; value_and_gradient=gaussian_target(g), prototype=proto)
    state = warmuphmc_state(method, proto; key=UInt64(3), position=3 .* g.scale, inverse_mass=ones(5))
    checks, wrong, one_sided, two_sided = 0, 0, 0, 0
    for round in 1:200_000
        read!(state, :phase) <= 3 || break
        RKM._run!(state, method.method.body)
        RKM._between!(state, method)
        round % 20 == 0 || continue
        n = read!(state, :halo_size)
        rows = read!(state, :halo_gradients)[1:n, :]
        above, below = read!(state, :halo_above_g), read!(state, :halo_below_g)
        checks += 1
        wrong += above != vec(count(>(0), rows; dims=1)) || below != vec(count(<(0), rows; dims=1))
        one_sided += n >= 2 && any(iszero, above .* below)
        two_sided += n >= 2 && !any(iszero, above .* below)
    end
    @test read!(state, :phase) == 4
    @test checks > 50
    @test wrong == 0
    @test one_sided > 0
    @test two_sided > 0
    # Online, the recorder holds no rows: every leaf it took is in one count.
    proto = warmuphmc_prototype(Float64, 5; n_draws=100, segment_evaluations=1)
    @test warmuphmc_halo(proto) === :online
    method = warmuphmc_method(; value_and_gradient=gaussian_target(g), prototype=proto)
    state = warmuphmc_state(method, proto; key=UInt64(3), position=3 .* g.scale, inverse_mass=ones(5))
    checks, wrong = 0, 0
    for round in 1:200_000
        read!(state, :phase) <= 3 || break
        RKM._run!(state, method.method.body)
        RKM._between!(state, method)
        round % 20 == 0 || continue
        checks += 1
        wrong += any(read!(state, :halo_above_g) .+ read!(state, :halo_below_g) .!= read!(state, :halo_size))
    end
    @test read!(state, :phase) == 4
    @test checks > 50
    @test wrong == 0
end

end
