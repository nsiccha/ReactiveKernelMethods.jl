# WarmupHMC's own window code driven by the warm-up's NUTS transitions: what the
# rule tests compare the method with. A test file includes this in its module,
# after `import WarmupHMC as WH`, `const DH = WH.DynamicHMC` and
# `import ReactiveKernelMethods as RKM`.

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
    epoch_after::Int
    updates_after::Int
end

record_value(state, name) = copy(read!(state, name))

# Rounds of one evaluation: a transition spans several rounds, and its leaves
# are complete in the round where it ends. The transition's end point is the
# one its NUTS returned, before a centring transport moves it between rounds
# (WarmupHMC moves it itself). The method's acceptance rate is `exp` of a
# log-sum over its steps divided by their number, which rounding can leave a
# few units in the last place above 1 when every step is accepted. The method
# limits it to 1, as DynamicHMC does at the same place, and DynamicHMC's dual
# averaging refuses a rate above 1. So the replay is handed the rate as the
# method recorded it, and every recorded run is checked for that limit.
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
                read!(state, :step_size), read!(state, :epoch_transitions), read!(state, :da_m)))
        end
        RKM._between!(state, method)
    end
    @test all(r -> r.acceptance_rate <= 1, rounds)
    limit = read!(state, :stepsize_adaptation_limit)
    @test all(r -> r.updates_after == min(r.epoch_after, max(0, limit - 1)), rounds)
    (; initial, rounds)
end

# DynamicHMC's sample_tree, replaced by the recorded transitions. `after`, if
# given, is called with WarmupHMC's recorder once a replayed transition's
# leaves are in its halo: after the last transition of a window that is the
# halo the window's restart test and refit read.
mutable struct ReplayNUTS
    transitions::Vector{Recorded}
    next::Int
    seen_steps::Vector{Float64}
    seen_positions::Vector{Vector{Float64}}
    after::Any
end
ReplayNUTS(transitions, next, seen_steps, seen_positions) =
    ReplayNUTS(transitions, next, seen_steps, seen_positions, nothing)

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
    alg.after === nothing || alg.after(recorder)
    termination = t.divergent ? DH.InvalidTree(1) : DH.REACHED_MAX_DEPTH
    stats = DH.TreeStatisticsNUTS(0.0, t.depth, termination, t.acceptance_rate, t.steps, DH.Directions(UInt32(0)))
    DH.EvaluatedLogDensity(copy(t.position), t.logdensity, copy(t.gradient)), stats
end

# WarmupHMC's adaptive state at `init = (; position, squared_scale)`, with the
# replay algorithm and the leaf-uniform generator in place of its NUTS and RNG.
# `rules` are WarmupHMC's own keywords for the rules a test sets, such as
# `max_log_density_rise`.
function oracle_state(target, position, squared_scale, initial_step, replay; n_draws, nonlinear_adapt=false,
        nonlinear_evidence=:linear_pool, rules...)
    s = WH.init_state(Xoshiro(0), target, nothing; init=(; position, squared_scale),
        n_draws, n_evaluations=1000, recording_target=1000,
        stepsize_adaptation_limit=50, target_acceptance_rate=0.8, max_tree_depth=10,
        monitor_ess=false, nonlinear_adapt, nonlinear_evidence,
        nonlinear_trajectory_weighting=:unit, nonlinear_good_leaf_threshold=log(1e-2),
        variance_cond_target=2.0, max_reflections=0, rules...)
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
    state.stepsize_state = WH._initial_stepsize_state(initial_step)
    @test !state.legacy_stepsize && state.stepsize_state.m === 1
    @test WH._settled_stepsize(state) === initial_step
    state
end

# Fresh WarmupHMC histories store one plus the update count. Compare at
# every boundary, including the ones that keep adapting across a budget
# and the ones that discard draws and restart from the settled step.
function oracle_windows!(oracle, run, state; rtol=1e-12, first_window=false)
    replay = oracle.algorithm
    windows = 0
    while size(oracle.recording_lpdf.posterior_position, 2) < oracle.n_draws
        WH.run_outer_iteration!(oracle)
        windows += 1
        boundary = run.rounds[replay.next - 1]
        @test !oracle.legacy_stepsize
        @test oracle.current_transition_counter == boundary.epoch_after
        @test oracle.stepsize_state.m == boundary.updates_after + 1
        @test oracle.stepsize ≈ boundary.step_size_after rtol=rtol
        first_window && break
    end
    @test replay.next - 1 == length(run.rounds)
    steps = [run.initial; [r.step_size_after for r in run.rounds[1:end-1]]]
    @test all(isapprox.(replay.seen_steps, steps; rtol))
    @test oracle.stepsize ≈ read!(state, :step_size) rtol=rtol
    a = oracle.stepsize_state
    @test a.m == read!(state, :da_m) + 1
    @test read!(state, :da_t) === Float64(a.m - 1)
    @test a.μ ≈ read!(state, :da_mu) rtol=rtol atol=1e-12
    @test a.H̄ ≈ read!(state, :da_hbar) rtol=rtol atol=1e-12
    @test a.logϵ ≈ read!(state, :da_log_step) rtol=rtol atol=1e-12
    @test a.logϵ̄ ≈ read!(state, :da_log_step_bar) rtol=rtol atol=1e-12
    windows
end
