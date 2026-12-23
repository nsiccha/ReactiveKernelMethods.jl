# The rules of WarmupHMC 0.3.14 in the emitted warm-up, against WarmupHMC's own
# code. WarmupHMC starts from a diagonal metric and runs without reflections
# (`max_reflections = 0`), on targets where the rules it gained after 0.3.14 do
# not act. A pass says nothing about those rules.
#
# The oracle drives WarmupHMC's own window code (`run_outer_iteration!` and
# `_finish_outer_iteration!`, WarmupHMC 0.3.14) with this method's NUTS
# transitions: a replay algorithm hands WarmupHMC each recorded transition and
# feeds its leaves to WarmupHMC's halo recorder, with the method's reservoir
# uniforms. Windows, step sizes, the halo, restarts, the refitted metric and the
# retained draws must then agree transition by transition.
module WarmupHMCRules
using Test, Random, LinearAlgebra
using ReactiveKernelMethods
import ReactiveKernelMethods as RKM
import WarmupHMC as WH
const DH = WH.DynamicHMC
import LogDensityProblems as LDP
import DifferentiationInterface as DI
import Enzyme

include(joinpath(@__DIR__, "warmuphmc_targets.jl"))

mean(x) = sum(x) / length(x)
var(x) = sum(abs2, x .- mean(x)) / (length(x) - 1)
row_mean(x) = vec(sum(x; dims=2)) ./ size(x, 2)
row_sd(x) = sqrt.(vec(sum(abs2, x .- row_mean(x); dims=2)) ./ (size(x, 2) - 1))

# One transition of the method as WarmupHMC's NUTS would have reported it.
struct Recorded
    key::UInt64
    leaves_q::Matrix{Float64}
    leaves_g::Matrix{Float64}
    dH::Vector{Float64}
    position::Vector{Float64}
    logdensity::Float64
    gradient::Vector{Float64}
    steps::Int
    depth::Int
    acceptance_rate::Float64
    divergent::Bool
    step_size_after::Float64
end

record_value(state, name) = copy(read!(state, name))

# Rounds of one evaluation: a transition spans several rounds, and its leaves
# are complete in the round where it ends. The transition's end point is the
# one its NUTS returned, before a centring transport moves it between rounds
# (WarmupHMC moves it itself).
function recorded_run(method, state; max_rounds, stop=state -> false)
    rounds = Recorded[]
    initial = nothing
    for _ in 1:max_rounds
        read!(state, :phase) <= 3 && !stop(state) || break
        before = read!(state, :transitions)
        was = read!(state, :in_transition)
        RKM._run!(state, method.method.body)
        initial === nothing && (initial = read!(state, :initial_step))
        ended = !read!(state, :in_transition) && (was || read!(state, :transitions) != before)
        if ended
            n = read!(state, :n_states)
            rows = 1:(n + 1)
            push!(rounds, Recorded(read!(state, :key), Matrix(read!(state, :leaf_positions)[rows, :]'),
                Matrix(read!(state, :leaf_gradients)[rows, :]'), read!(state, :energy_errors)[rows],
                record_value(state, :position), read!(state, :logdensity), record_value(state, :gradient),
                n, read!(state, :num_joined), read!(state, :acceptance_rate), read!(state, :diverged),
                read!(state, :step_size)))
        end
        RKM._between!(state, method)
    end
    (; initial, rounds)
end

# DynamicHMC's sample_tree, replaced by the recorded transitions.
mutable struct ReplayNUTS
    transitions::Vector{Recorded}
    next::Int
    seen_steps::Vector{Float64}
    seen_positions::Vector{Vector{Float64}}
end

# The halo recorder's `rand(p.rng)`, answered with the method's uniform of the
# leaf being recorded.
mutable struct LeafUniform <: Random.AbstractRNG
    value::Float64
end
Random.rand(r::LeafUniform, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}}) = r.value

function DH.sample_tree(rng, alg::ReplayNUTS, H, Q, ϵ)
    t = alg.transitions[alg.next]
    alg.next += 1
    push!(alg.seen_steps, ϵ)
    push!(alg.seen_positions, copy(Q.q))
    recorder = H.ℓ
    for i in eachindex(t.dH)
        recorder.rng.value = RKM._whmc_halo_uniform(t.key, i - 1)
        z = DH.PhasePoint(DH.EvaluatedLogDensity(t.leaves_q[:, i], 0.0, t.leaves_g[:, i]), zeros(length(Q.q)))
        WH.observe_leaf!(recorder, z, t.dH[i], i == 1)
    end
    termination = t.divergent ? DH.InvalidTree(1) : DH.REACHED_MAX_DEPTH
    stats = DH.TreeStatisticsNUTS(0.0, t.depth, termination, t.acceptance_rate, t.steps, DH.Directions(UInt32(0)))
    DH.EvaluatedLogDensity(copy(t.position), t.logdensity, copy(t.gradient)), stats
end

# WarmupHMC's adaptive state at `init = (; position, squared_scale)`, with the
# replay algorithm and the leaf-uniform generator in place of its NUTS and RNG.
function oracle_state(target, position, squared_scale, initial_step, replay; nonlinear_adapt=false,
        nonlinear_evidence=:linear_pool, kwargs...)
    s = WH.init_state(Xoshiro(0), target, nothing; init=(; position, squared_scale),
        n_draws=kwargs[:n_draws], n_evaluations=1000, recording_target=1000,
        stepsize_adaptation_limit=50, target_acceptance_rate=0.8, max_tree_depth=10,
        monitor_ess=false, nonlinear_adapt, nonlinear_evidence,
        nonlinear_trajectory_weighting=:unit, nonlinear_good_leaf_threshold=log(1e-2),
        variance_cond_target=2.0, max_reflections=0)
    rng = LeafUniform(0.0)
    r = s.recording_lpdf
    recording = WH.RecordingPosterior2(r.posterior, r.halo_position, r.halo_gradient,
        r.posterior_position, r.posterior_gradient, r.leaves, r.recorder, rng)
    fields = Any[getfield(s, f) for f in fieldnames(typeof(s))]
    names = fieldnames(typeof(s))
    fields[findfirst(==(:algorithm), names)] = replay
    fields[findfirst(==(:recording_lpdf), names)] = recording
    fields[findfirst(==(:rng), names)] = rng
    state = WH.AWMState(fields...)
    # The method's searched step size, which the search test checks against DynamicHMC.
    state.stepsize = initial_step
    state.stepsize_state = DH.initial_adaptation_state(state.stepsize_adaptation, initial_step)
    state
end

@testset "initial step-size search matches DynamicHMC's" begin
    g = ScaledGaussian(exp.(range(-2, 2; length=5)))
    for seed in 1:8
        proto = warmuphmc_prototype(Float64, 5)
        method = warmuphmc_method(; value_and_gradient=gaussian_target(g), prototype=proto)
        q0 = randn(Xoshiro(seed), 5)
        state = warmuphmc_state(method, proto; key=UInt64(seed), position=q0, inverse_mass=ones(5))
        assign!(state, :segment_evaluations, 1)
        RKM._run!(state, method.method.body)
        momentum = first(RKM._nuts_momentum(RKM._whmc_transition_key(UInt64(seed), 0), q0, ones(5)))
        κ = DH.GaussianKineticEnergy(Diagonal(ones(5)))
        H = DH.Hamiltonian(κ, g)
        z = DH.PhasePoint(DH.evaluate_ℓ(g, q0; strict=true), momentum)
        expected = DH.find_initial_stepsize(DH.InitialStepsizeSearch(), DH.local_log_acceptance_ratio(H, z))
        @test read!(state, :initial_step) == expected
    end
end

# Snag `warmuphmc-lane-h-0f4ab27f`: the ring's two recording_target × d matrices
# per lane (47 MB at d = 3,075) held a 216-lane batch off an 8 GB card.
@testset "the halo is online by default, and the ring under centring adaptation" begin
    proto = warmuphmc_prototype(Float64, 4)
    @test warmuphmc_halo(proto) === :online
    lane_bytes(p) = sum(v -> v isa AbstractArray ? sizeof(v) : 0, values(p))
    @test lane_bytes(warmuphmc_prototype(Float64, 4; recording_target=10)) ==
        lane_bytes(warmuphmc_prototype(Float64, 4; recording_target=1000))
    ring = warmuphmc_prototype(Float64, 4; halo=:ring)
    @test warmuphmc_halo(ring) === :ring
    @test size(ring.halo_positions) == (1000, 4)
    adapt = (; n_cells=1, control=[0.0], centering=:adapt, indices=[1])
    @test warmuphmc_halo(warmuphmc_prototype(Float64, 3; adapt...)) === :ring
    @test_throws ArgumentError warmuphmc_prototype(Float64, 3; adapt..., halo=:online)
end

@testset "windows, step sizes, halo and restarts match WarmupHMC's own code" begin
    for (seed, scales) in ((11, exp.(range(-2, 2; length=5))), (12, exp.(range(-3, 1; length=8))))
        g = ScaledGaussian(scales)
        d = length(scales)
        # WarmupHMC's own halo, whose rows the oracle compares.
        proto = warmuphmc_prototype(Float64, d; n_draws=300, segment_evaluations=1, record_leaves=true,
            halo=:ring)
        method = warmuphmc_method(; value_and_gradient=gaussian_target(g), prototype=proto)
        q0 = randn(Xoshiro(seed), d)
        state = warmuphmc_state(method, proto; key=UInt64(seed), position=q0, inverse_mass=ones(d))
        run = recorded_run(method, state; max_rounds=200_000)
        @test read!(state, :phase) == 4
        replay = ReplayNUTS(run.rounds, 1, Float64[], Vector{Float64}[])
        oracle = oracle_state(g, q0, ones(d), run.initial, replay; n_draws=300)
        windows = 0
        while size(oracle.recording_lpdf.posterior_position, 2) < 300
            WH.run_outer_iteration!(oracle)
            windows += 1
        end
        @test replay.next - 1 == length(run.rounds)
        # The step size each transition ran with, and the chain it started from.
        steps = [run.initial; [r.step_size_after for r in run.rounds[1:end-1]]]
        @test replay.seen_steps ≈ steps rtol=1e-12
        @test oracle.stepsize ≈ read!(state, :step_size) rtol=1e-12
        @test windows == read!(state, :window_index) + 1
        @test oracle.n_evaluations == read!(state, :window_budget)
        @test oracle.total_evaluation_counter == read!(state, :evaluations)
        @test oracle.outer_counter == windows
        # Restarts drop the epoch's draws; the method counts epochs.
        @test size(oracle.recording_lpdf.posterior_position, 2) == read!(state, :draw_index)
        @test oracle.n_divergent_samples == read!(state, :sampling_divergences)
        @test diag(oracle.scale_options.diagonal) .^ 2 ≈ read!(state, :inverse_mass) rtol=1e-10
        halo = size(oracle.recording_lpdf.halo_position, 2)
        @test halo == read!(state, :halo_size)
        @test oracle.recording_lpdf.halo_position ≈ read!(state, :halo_positions)[1:halo, :]'
        # The retained draws are the last ones the method streamed.
        n = read!(state, :trace_count)
        @test oracle.recording_lpdf.posterior_position[:, end-n+1:end] ≈ read!(state, :draws)[:, 1:n]
    end
end

# WarmupHMC's online centring evidence (`record_nonlinear!`, `:all_good_leaves`)
# fed the method's own leaves over its first window gives the method's moments.
@testset "centring evidence matches WarmupHMC's online recorder" begin
    m = OneCellFunnel(1.5, 0.5)
    k = one_cell_kernels()
    c = 0.4
    proto = warmuphmc_prototype(Float64, 3; n_cells=1, control=[c], centering=:adapt, indices=[1],
        n_draws=200, record_leaves=true)
    method = warmuphmc_method(; value_and_gradient=one_cell_target(m), prototype=proto, centering=k)
    state = warmuphmc_state(method, proto; key=UInt64(5), position=[0.1, 0.2, -0.3], inverse_mass=ones(3))
    assign!(state, :segment_evaluations, 1)
    run = recorded_run(method, state; max_rounds=20_000, stop=s -> read!(s, :window_index) > 0)
    @test read!(state, :window_index) == 1
    rp = WH.ReparametrizedProblem(WH.IndexedReparametrization([
        1 => WH.Reparametrization(WH.PartiallyCentered(0.0), WH.PartiallyCentered(c), x -> x[2], x -> x[3])]), m)
    recorder = WH.NonlinearRecorder(rp; mode=:all_good_leaves, trajectory_weighting=:unit,
        good_leaf_threshold=log(1e-2))
    leaves = WH.NUTSLeaves(3)
    for t in run.rounds
        WH.reset!(leaves)
        for i in eachindex(t.dH)
            WH.record_leaf!(leaves, t.leaves_q[:, i], t.leaves_g[:, i], t.dH[i])
        end
        WH.record_nonlinear!(recorder, rp, leaves, t.step_size_after)
    end
    rows = WH.candidate_scoring_losses(recorder)
    acc = read!(state, :centering_acc)
    ours = RKM._candidate_losses(acc, 0.0)
    @test length(rows) == 11
    @test [r.candidate for r in rows] == read!(state, :centering_candidates)
    @test all(r -> r.groups == acc[1, 8], rows)
    @test acc[1, 8] > 2
    @test [r.loss for r in rows] ≈ ours rtol=1e-12
end

# WarmupHMC's own window code with centring adaptation (`nonlinear_adapt`,
# all-good-leaf evidence), replaying the method's transitions: the controls
# selected at each restart, the moved halo's metric refit, the moved current
# point and everything the fixed-control oracle checks agree.
@testset "centring selection and transport match WarmupHMC's own code" begin
    k = one_cell_kernels()
    # A sharper datum gives a stronger funnel: two cases move the control at
    # their restart (non-centred to centred, centred to 0.9), one keeps it.
    for (sigma, seed, c, moves) in ((0.05, 1, 0.0, true), (0.2, 2, 1.0, true), (0.1, 2, 1.0, false))
        m = OneCellFunnel(1.5, sigma)
        proto = warmuphmc_prototype(Float64, 3; n_cells=1, control=[c], centering=:adapt, indices=[1],
            n_draws=300, segment_evaluations=1, record_leaves=true)
        method = warmuphmc_method(; value_and_gradient=one_cell_target(m), prototype=proto, centering=k)
        q0 = 0.5 .* randn(Xoshiro(seed), 3)
        state = warmuphmc_state(method, proto; key=UInt64(seed), position=q0, inverse_mass=ones(3))
        run = recorded_run(method, state; max_rounds=400_000)
        @test read!(state, :phase) == 4
        rp = WH.ReparametrizedProblem(WH.IndexedReparametrization([
            1 => WH.Reparametrization(WH.PartiallyCentered(0.0), WH.PartiallyCentered(c), x -> x[2], x -> x[3])]),
            m, DI.AutoEnzyme())
        replay = ReplayNUTS(run.rounds, 1, Float64[], Vector{Float64}[])
        oracle = oracle_state(rp, q0, ones(3), run.initial, replay; n_draws=300, nonlinear_adapt=true,
            nonlinear_evidence=:all_good_leaves)
        windows = 0
        while size(oracle.recording_lpdf.posterior_position, 2) < 300
            WH.run_outer_iteration!(oracle)
            windows += 1
        end
        @test replay.next - 1 == length(run.rounds)
        @test [getfield(last(only(WH.reparam_sources(rp))), 1)] ≈ read!(state, :control) atol=1e-12
        @test windows == read!(state, :window_index) + 1
        @test oracle.total_evaluation_counter == read!(state, :evaluations)
        @test oracle.stepsize ≈ read!(state, :step_size) rtol=1e-8
        @test diag(oracle.scale_options.diagonal) .^ 2 ≈ read!(state, :inverse_mass) rtol=1e-8
        @test size(oracle.recording_lpdf.posterior_position, 2) == read!(state, :draw_index)
        # Each transition started where WarmupHMC's chain was, moved points included.
        @test all(i -> isapprox(replay.seen_positions[i], run.rounds[i].leaves_q[:, 1]; rtol=1e-10, atol=1e-12),
            eachindex(run.rounds))
        @test read!(state, :restarts) >= 1
        @test (read!(state, :centering_updates) > 0) == moves
        @test read!(state, :centering_rejections) == 0
    end
end

# The streamed score of a finished chain, through the recording kernel the
# methods run, for stationary AR(1) chains on a standard normal: `tau` is the
# integrated autocorrelation time of every coordinate.
function streamed_score(rng, d, n, tau)
    phi = (tau - 1) / (tau + 1)
    draws = randn(rng, d, n)
    for j in 2:n
        draws[:, j] .= phi .* draws[:, j-1] .+ sqrt(1 - phi^2) .* draws[:, j]
    end
    density = [-sum(abs2, x) / 2 for x in eachcol(draws)]
    moments, total, prefix = zeros(d, RKM._STREAM_MOMENTS), 0.0, [0.0]
    for j in 1:n
        recorded = RKM._stream_counted(zeros(1), zeros(1), falses(1), 0, j - 1, n, 0,
            moments, total, draws[:, j], density[j], false)
        moments, total = recorded[7:8]
        push!(prefix, total)
    end
    width = max(1, n ÷ 20)
    endpoints = [b <= n ÷ width ? prefix[b * width + 1] : 0.0 for b in 0:20]
    RKM._stream_log_mass(moments, total, n, n, endpoints, n),
        WH._log_mass_estimate(nothing, draws, density).log_mass
end

@testset "a finished chain's log mass is WarmupHMC's, and slow mixing does not leave it out" begin
    for (d, n, tau) in ((3, 11, 1), (3, 12, 4), (20, 400, 50), (20, 401, 50), (20, 401, 1))
        ours, theirs = streamed_score(Xoshiro(n + d), d, n, tau)
        @test ours[1] ≈ theirs rtol=1e-10
    end
    # Eight effective draws of 1,000 coordinates next to an independent chain on
    # the same distribution. Uncorrected, the slow chain scored 89 nats lower.
    for seed in 1:3
        independent = first(streamed_score(Xoshiro(seed), 1000, 1000, 1))
        slow = first(streamed_score(Xoshiro(100 + seed), 1000, 1000, 125))
        summary = [4 1 0 independent[1] independent[2] 1; 4 1 0 slow[1] slow[2] 1]
        verdict = RKM._admit(summary, [0 NaN NaN NaN; 0 NaN NaN NaN], true, [Inf, 1.0, 25.0])[1]
        @test verdict[:, 1] == [2, 2]
    end
end

# Native WarmupHMC and the method over seeds, each with its own randomness: the
# warm-up's outcome distributions agree (WarmupHMC restricted to a diagonal
# metric by a diagonal start and `max_reflections = 0`). On the logistic target
# the halo's leaves decide the refit, so it also checks the online halo.
function outcome_runs(g, target; halo, seeds=1:24, n_draws=400)
    d = LDP.dimension(g)
    proto = warmuphmc_prototype(Float64, d; n_draws, halo)
    method = warmuphmc_method(; value_and_gradient=target, prototype=proto)
    map(seeds) do seed
        q0 = randn(Xoshiro(1000 + seed), d)
        state = warmuphmc_state(method, proto; key=UInt64(seed), position=q0, inverse_mass=ones(d))
        traces = advance_streaming!(quorum_state([state], method; min_completed=1))[1]
        draws = traces[read!(state, :restarts)]
        (; step=log(read!(state, :step_size)), metric=log.(read!(state, :inverse_mass)) ./ 2,
            evaluations=read!(state, :evaluations), mean=row_mean(draws), sd=row_sd(draws))
    end
end
function warmuphmc_runs(g; seeds=1:24, n_draws=400)
    d = LDP.dimension(g)
    map(seeds) do seed
        q0 = randn(Xoshiro(1000 + seed), d)
        r = WH.adaptive_warmup_mcmc(Xoshiro(seed), g; init=(; position=q0, squared_scale=ones(d)),
            n_draws, max_reflections=0, monitor_ess=false)
        L = r.scale_options[r.active_transformation]
        (; step=log(r.stepsize), metric=log.(abs.(diag(Matrix(L)))),
            evaluations=r.total_evaluation_counter, mean=row_mean(r.posterior_position), sd=row_sd(r.posterior_position))
    end
end
function agree(ours, theirs, f)
    a, b = map(f, ours), map(f, theirs)
    se = sqrt(var(a) / length(a) + var(b) / length(b))
    abs(mean(a) - mean(b)) <= 4se
end

@testset "outcome distributions match native WarmupHMC over seeds" begin
    scales = exp.(range(-2, 2; length=6))
    d = length(scales)
    for (g, target, spread) in ((ScaledGaussian(scales), gaussian_target, 1.0),
                                (ScaledLogistic(scales), logistic_target, π / sqrt(3)))
        theirs = warmuphmc_runs(g)
        for halo in (g isa ScaledGaussian ? (:ring,) : (:ring, :online))
            ours = outcome_runs(g, target(g); halo)
            @test agree(ours, theirs, x -> x.step)
            @test all(i -> agree(ours, theirs, x -> x.metric[i]), 1:d)
            @test agree(ours, theirs, x -> log(x.evaluations))
            @test all(i -> agree(ours, theirs, x -> x.sd[i] / scales[i]), 1:d)
            @test all(x -> all(abs.(x.mean ./ (spread .* scales)) .< 0.5), ours)
        end
    end
end

end
