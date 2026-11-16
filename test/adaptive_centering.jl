using JSON
using Random: Xoshiro
include("../examples/centering_definition.jl")
include("quorum_fixture.jl")

const START = [0.3, 1.2, -0.5]
fixture_state(method, key; kwargs...) = centering_state(method; key, model_position=START,
    control=[0.4], indices=[1], window_length=10, n_draws=20, max_windows=6, kwargs...)
status(state) = CENTERING_STATUSES[Int(read!(state, :verdict)[1]) + 1]
phase(state) = CENTERING_PHASES[read!(state, :phase)]

function brute_sibling_median(values, eligible, i)
    siblings = sort([values[k] for k in eachindex(values) if k != i && eligible[k] > 0])
    isempty(siblings) && return NaN
    m = length(siblings)
    (siblings[(m + 1) ÷ 2] + siblings[m ÷ 2 + 1]) / 2
end

@testset "adaptive window method: fixed schedule" begin
    method = example_method(fixture_bindings())
    @test method isa QuorumMethod
    state = centering_state(method; key=1, model_position=START, control=[0.4],
        indices=[1], schedule=:fixed, max_windows=2, window_length=5, n_draws=4)
    run!(state, method)
    @test START == [0.3, 1.2, -0.5]
    # Two windows, terminal tuning and one 5-transition sampling round.
    @test read!(state, :key) == 21
    @test read!(state, :sampler_state)[2] == 10 # Reset at the last window; continues into sampling.
    @test phase(state) == "completed"
    @test status(state) == "admitted"
    @test !read!(state, :adapting)
    @test read!(state, :draw_index) == 4
    @test read!(state, :window_index) == 2
    @test read!(state, :warmup_divergences) == 0
    @test all(isfinite, read!(state, :draws))
    @test all(c -> c in 0:0.1:1, read!(state, :control_history))
    # The fixed schedule does not test convergence, but records each window's condition.
    @test read!(state, :condition_history)[1] ≈ 3
    @test read!(state, :step_size) == 0.5 # Carried from window 2 into terminal tuning.
    draws = copy(read!(state, :draws))
    assign!(state, :control, [0.3])
    @test !isvalid(state, :sampler_state)
    @test !isvalid(state, :accumulator)
    @test isvalid(state, :draws)
    @test read!(state, :draws) == draws

    for (windows, retained, key) in ((0, 4, 11), (2, 0, 16), (0, 0, 6))
        edge = centering_state(method; key=1, model_position=START, control=[0.4],
            indices=[1], schedule=:fixed, max_windows=windows, window_length=5, n_draws=retained)
        @test read!(edge, :phase) == (windows == 0 ? 2 : 1)
        run!(edge, method)
        @test read!(edge, :key) == key
        @test phase(edge) == "completed"
        @test size(read!(edge, :draws)) == (3, retained)
        @test size(read!(edge, :control_history)) == (1, windows)
        windows == 0 && @test read!(edge, :control) == [0.4]
    end
    @test_throws ArgumentError centering_state(method; key=1, model_position=START, control=[0.4],
        indices=[1], max_windows=0)
    @test_throws ArgumentError centering_state(method; key=1, model_position=START, control=[0.4],
        indices=[1], schedule=:pilot)
end

@testset "quorum: convergence and admission" begin
    method = example_method(fixture_bindings())
    expectations = Dict(
        "stepsize" => ["admitted", "admitted", "stuck_stepsize", "admitted"],
        "divergence" => ["admitted", "stuck_divergence", "admitted"],
        "low_mass" => ["admitted", "stuck_low_mass", "admitted", "admitted"],
        "unfinished" => ["admitted", "admitted", "unfinished"],
        "awaiting" => ["admitted", "unconverged"],
        "single" => ["admitted"],
        "restart" => ["admitted", "admitted", "admitted"])
    records = Dict{String, Any}()
    for case in QUORUM_CASES
        states = [fixture_state(method, k) for k in case.keys]
        run!(states, method; min_completed=case.min_completed)
        @test status.(states) == expectations[case.name]
        for budget in (1, 2, 3)
            paused = quorum_state([fixture_state(method, k) for k in case.keys], method;
                min_completed=case.min_completed)
            while !paused.finished
                old_rounds = paused.rounds
                old_verdicts = [copy(read!(s, :verdict)) for s in paused.states]
                advance!(paused, 0)
                @test paused.rounds == old_rounds
                @test isequal([read!(s, :verdict) for s in paused.states], old_verdicts)
                advance!(paused, budget)
                @test 0 < paused.rounds - old_rounds <= budget
            end
            rounds = paused.rounds
            advance!(paused, 1)
            @test paused.rounds == rounds
            @test isequal([s.values for s in paused.states], [s.values for s in states])
            @test [s.valid for s in paused.states] == [s.valid for s in states]
            @test_throws ArgumentError advance!(paused, -1)
        end
        for s in states
            if status(s) in ("admitted", "stuck_stepsize", "stuck_low_mass", "stuck_divergence") &&
                    read!(s, :restarts) == 0
                # Converged at window 2: window 1 starts from a unit metric, window 2 from the learned one.
                @test read!(s, :window_index) == 2
                @test read!(s, :condition_history)[1:2] ≈ [3, 1]
                @test read!(s, :draw_index) == 20
                @test phase(s) == "completed"
            end
        end
        records[case.name] = Dict(
            "keys" => case.keys, "min_completed" => case.min_completed,
            "statuses" => status.(states),
            "verdicts" => [replace(read!(s, :verdict), NaN => nothing) for s in states],
            "key" => [read!(s, :key) for s in states],
            "window_index" => [read!(s, :window_index) for s in states],
            "draw_index" => [read!(s, :draw_index) for s in states],
            "restarts" => [read!(s, :restarts) for s in states],
            "phase" => [read!(s, :phase) for s in states],
            "warmup_divergences" => [read!(s, :warmup_divergences) for s in states],
            "sampling_divergences" => [read!(s, :sampling_divergences) for s in states],
            "draws" => [collect(eachcol(read!(s, :draws))) for s in states],
            "controls" => [vec(read!(s, :control_history)) for s in states],
            "conditions" => [replace(read!(s, :condition_history), Inf => nothing) for s in states])
    end
    stepsize = records["stepsize"]
    @test stepsize["verdicts"][3][2] == 0.5 # The siblings' median step size.
    @test stepsize["verdicts"][3][3] === nothing # Left out before the mass check.
    low_mass = records["low_mass"]
    @test low_mass["verdicts"][2][3] > -10 # Its reference is the healthy siblings' mass, ~100 nats above.
    @test records["divergence"]["sampling_divergences"][2] == 10
    # Waiting: the first chain finishes while its only sibling still warms up,
    # then is admitted unchecked once that sibling exhausts its budget.
    awaiting = records["awaiting"]
    @test awaiting["window_index"] == [2, 6]
    @test awaiting["verdicts"][1][2] === nothing
    @test awaiting["draw_index"] == [20, 0]
    @test records["unfinished"]["phase"][3] == 1
    @test records["single"]["verdicts"][1][2] === nothing
    # A sampling round the frozen metric fails restarts warm-up: draws dropped,
    # one more centring window, then convergence, terminal tuning and 20 draws.
    restarted = records["restart"]
    @test restarted["restarts"] == [0, 1, 0]
    @test restarted["window_index"] == [2, 4, 2]
    @test restarted["conditions"][2][1:4] ≈ [3, 1, 3, 1]
    @test restarted["draw_index"] == [20, 20, 20]
    @test restarted["key"] == [51, 50081, 250]

    # Thresholds off admit every completed chain (the fixed-schedule setting).
    states = [fixture_state(method, k) for k in (1, 10001, 20001, 30001)]
    run!(states, method; stuck_stepsize_ratio=Inf, max_admitted_divergent_fraction=1,
        max_admitted_log_mass_gap=Inf)
    @test status.(states) == fill("admitted", 4)
    @test_throws ArgumentError run!(states, method; min_completed=5)
    @test_throws ArgumentError run!(states, method; stuck_stepsize_ratio=0.5)

    open(joinpath(@__DIR__, "generated", "quorum_expected.json"), "w") do io
        JSON.print(io, records)
    end
    write(joinpath(@__DIR__, "..", "generated", "adaptive_centering.py"), jax_source(method))
end

@testset "sibling medians and order statistics" begin
    for trial in 1:200
        rng = Xoshiro(trial)
        n = rand(rng, 1:9)
        values = rand(rng, Bool) ? exp.(randn(rng, n)) : exp.(rand(rng, -2:2, n) .* 0.5)
        eligible = Float64.(rand(rng, Bool, n))
        medians = ReactiveKernelMethods._sibling_medians(values, eligible)
        for i in 1:n
            expected = brute_sibling_median(values, eligible, i)
            @test isnan(expected) ? isnan(medians[i]) : isapprox(medians[i], expected; rtol=1e-12)
        end
        if sum(eligible) > 0
            sorted = sort(values[eligible .> 0])
            for k in eachindex(sorted)
                @test ReactiveKernelMethods._kth_smallest(values, eligible, k) ≈ sorted[k] rtol=1e-12
            end
        end
    end
end
