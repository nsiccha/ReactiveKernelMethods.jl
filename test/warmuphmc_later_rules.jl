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

# `_log_density_rise`, `src/adaptive_warmup_mcmc.jl` line 1528.
@testset "the rise of the log density is WarmupHMC's" begin
    mean(x) = sum(x) / length(x)
    # By hand: the halves' means are 0 and 4, and sqrt(8 / 2) is 2.
    @test RKM._log_density_rise(0.0, 4.0, 8) == 2.0 == WH._log_density_rise([0.0, 0.0, 3.0, 5.0], 8)
    # An odd number of draws: the second half holds one more.
    @test RKM._log_density_rise(2.0, 4.0, 2) == 2.0 == WH._log_density_rise([1.0, 3.0, 2.0, 4.0, 6.0], 2)
    for (n, d) in ((4, 1), (5, 3), (300, 17), (301, 1205))
        l = randn(Xoshiro(n), n) .- (1:n) ./ 7
        h = n ÷ 2
        @test RKM._log_density_rise(mean(l[1:h]), mean(l[h+1:n]), d) ≈ WH._log_density_rise(l, d) rtol=1e-12
    end
    @test warmuphmc_prototype(Float64, 2).max_log_density_rise == 50.0
    @test warmuphmc_prototype(Float32, 2; max_log_density_rise=Inf).max_log_density_rise === Inf32
    @test_throws ArgumentError warmuphmc_prototype(Float64, 2; max_log_density_rise=0)
    @test_throws ArgumentError warmuphmc_prototype(Float64, 2; max_log_density_rise=-1.0)
end

# `_rising_gate!`, line 1550, in WarmupHMC's window code. The threshold is so
# low that about every second run of draws counts as rising: over the seeds
# the gate restarts, runs out of restarts and stays quiet.
@testset "the rising log-density gate restarts where WarmupHMC's does" begin
    g = ScaledGaussian(exp.(range(-2, 2; length=5)))
    threshold = 1e-6
    restarts, exhausted = 0, 0
    for seed in 21:25
        proto = warmuphmc_prototype(Float64, 5; n_draws=100, segment_evaluations=1, record_leaves=true,
            halo=:ring, max_log_density_rise=threshold)
        method = warmuphmc_method(; value_and_gradient=gaussian_target(g), prototype=proto)
        q0 = randn(Xoshiro(seed), 5)
        state = warmuphmc_state(method, proto; key=UInt64(seed), position=q0, inverse_mass=ones(5))
        run = recorded_run(method, state; max_rounds=200_000)
        @test read!(state, :phase) == 4
        replay = ReplayNUTS(run.rounds, 1, Float64[], Vector{Float64}[])
        oracle = oracle_state(g, q0, ones(5), run.initial, replay; n_draws=100, max_log_density_rise=threshold)
        windows = oracle_windows!(oracle, 100)
        @test replay.next - 1 == length(run.rounds)
        @test windows == read!(state, :window_index) + 1
        @test oracle.total_evaluation_counter == read!(state, :evaluations)
        @test oracle.rising_gate_restarts == read!(state, :rising_restarts)
        @test size(oracle.recording_lpdf.posterior_position, 2) == read!(state, :draw_index) == 100
        # The rise of the draws the chain returned, from the chain's two sums.
        rise = WH._log_density_rise(oracle.posterior_log_density, 5)
        @test read!(state, :log_density_rise) ≈ rise atol=1e-11
        @test read!(state, :still_rising) == (rise > threshold)
        @test oracle.stepsize ≈ read!(state, :step_size) rtol=1e-12
        @test diag(oracle.scale_options.diagonal) .^ 2 ≈ read!(state, :inverse_mass) rtol=1e-10
        restarts += read!(state, :rising_restarts)
        exhausted += read!(state, :still_rising)
    end
    @test restarts > 0
    @info "rising gate over five seeds" restarts exhausted
end

# `_roundtrip_failure`, `src/Reparametrizations.jl` line 1929.
@testset "the round-trip check is WarmupHMC's" begin
    tolerance = sqrt(eps())
    for (before, after, holds) in (
            ([1.0, -2.0, 0.0], [1.0, -2.0, 0.0], true),
            ([1.0, 2.0], [1.0 + 1e-9, 2.0], true),
            ([1.0, 2.0], [1.0 + 1e-7, 2.0], false),
            ([0.0], [1e-9], true),
            ([0.0], [1e-7], false),
            ([1e10], [1e10 + 10], true),
            ([1e10], [1e10 + 1e3], false),
            ([1.0, NaN], [1.0, NaN], false),
            ([Inf], [Inf], false))
        @test RKM._roundtrip_holds(before, after, tolerance) == holds
        @test isnothing(WH._roundtrip_failure(before, after)) == holds
    end
    # A group effect of 1 at a location of 1e17 rounds away in the centred frame:
    # the vectors agree as wholes, and the first coordinate is lost.
    z, mu, log_tau, c = 1.0, 1e17, 0.0, 1.0
    v = c * mu + z * exp(c * log_tau)
    back = (v - c * mu) * exp(-c * log_tau)
    @test back == 0.0
    @test isapprox([z, mu, log_tau], [back, mu, log_tau]; rtol=tolerance)
    @test !RKM._roundtrip_holds([z, mu, log_tau], [back, mu, log_tau], tolerance)
    @test !isnothing(WH._roundtrip_failure([z, mu, log_tau], [back, mu, log_tau]))
end

using ReactiveKernels: @kernel
# The inverse of `one_cell_map`, off by 0.001 in the cell's coordinate.
@kernel lossy_one_cell_inverse(model_position, control) = begin
    v = control[1] * model_position[2] + model_position[1] * exp(control[1] * model_position[3]) + 1e-3
    position = [v, model_position[2], model_position[3]]
end

# `_pool_roundtrip_rejection` and `_checked_centering_point`, lines 1940 to
# 1986. The moved rows and the moved point are finite here, so nothing but
# the round trip can refuse the update.
@testset "a centring update that does not return the model coordinates is refused" begin
    k = one_cell_kernels()
    lossy = merge(k, (; from_model=PureKernel(lossy_one_cell_inverse; have=(:model_position, :control),
        want=:position, types=(model_position=Vector{Float64}, control=Vector{Float64}))))
    m = OneCellFunnel(1.5, 0.05)
    outcome = map((k, lossy)) do frame
        proto = warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.0], centering=:adapt, indices=[1],
            n_draws=300, segment_evaluations=1)
        method = warmuphmc_method(; value_and_gradient=one_cell_target(m), prototype=proto, centering=frame)
        state = warmuphmc_state(method, proto; key=UInt64(1), position=0.5 .* randn(Xoshiro(1), 3),
            inverse_mass=ones(3))
        for _ in 1:400_000
            read!(state, :phase) <= 3 || break
            read!(state, :centering_updates) + read!(state, :centering_rejections) > 0 && break
            RKM._run!(state, method.method.body)
            RKM._between!(state, method)
        end
        (; control=copy(read!(state, :control)), updates=read!(state, :centering_updates),
           rejections=read!(state, :centering_rejections), evaluations=read!(state, :evaluations),
           moved=read!(state, :moved_above_g) .+ read!(state, :moved_below_g), phase=read!(state, :phase))
    end
    exact, refused = outcome
    @test exact.updates == 1 && exact.rejections == 0
    @test exact.control != [0.0]
    @test refused.updates == 0 && refused.rejections == 1
    @test refused.control == [0.0]
    @test refused.phase <= 3
    # The same chain up to the update: the inverse is read nowhere else.
    @test exact.evaluations == refused.evaluations
    # The moved rows' gradients were counted, every row in one count.
    @test all(>=(2), exact.moved) && allequal(exact.moved)
    @test warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.0], centering=:adapt,
        indices=[1]).roundtrip_tolerance == sqrt(eps())
end

end
