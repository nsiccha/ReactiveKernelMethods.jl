using Random: Xoshiro

# A scripted chain for the quorum: a round advances a clock, and the chain's
# summary row is read off its script. The script holds the round the chain
# completes in, the round it exhausts its warm-up budget in (zero: never, for
# both), its step size, its divergent fraction, its log mass and that mass's
# standard error.
@kernel scripted_tick(clock) = begin
    next_clock = clock + 1
end
@kernel scripted_summary(clock, script) = begin
    completed = (script[1] > 0) & (clock >= script[1])
    exhausted = (script[2] > 0) & (clock >= script[2])
    code = ifelse(completed, 4.0, ifelse(exhausted, 5.0, 1.0))
    summary = [code, script[3], script[4], script[5], script[6], ifelse(completed, 1.0, 0.0)]
end
const SCRIPTED = let
    summary = PureKernel(scripted_summary; have=(:clock, :script), want=:summary,
        types=(clock=Int, script=Vector{Float64}))
    tick = PureKernel(scripted_tick; have=(:clock,), want=:next_clock, types=(clock=Int,))
    graph = MethodGraph([Quantity(:clock), Quantity(:script),
        Quantity(:summary, (:clock, :script), summary), Quantity(:verdict)])
    QuorumMethod(MethodSpec(graph, Transition(:clock, tick, (:clock,))),
        ReactiveKernelMethods._centering_admission(Float64);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
end
scripted_chain(; completes=2, exhausts=0, step_size=0.5, divergent=0.0, log_mass=0.0, error=0.1) =
    MethodState(SCRIPTED.method.graph; clock=0,
        script=Float64[completes, exhausts, step_size, divergent, log_mass, error],
        verdict=[0.0, NaN, NaN, NaN])
status(state) = CENTERING_STATUSES[Int(read!(state, :verdict)[1]) + 1]
phase(state) = CENTERING_PHASES[Int(read!(state, :summary)[1])]

function brute_sibling_median(values, eligible, i)
    siblings = sort([values[k] for k in eachindex(values) if k != i && eligible[k] > 0])
    isempty(siblings) && return NaN
    m = length(siblings)
    (siblings[(m + 1) ÷ 2] + siblings[m ÷ 2 + 1]) / 2
end

# What each chain of a case does, the quorum, and the statuses it ends with.
const QUORUM_CASES = [
    (name="stepsize", min_completed=3, chains=[(;), (;), (; step_size=1e-3), (;)],
        statuses=["admitted", "admitted", "stuck_stepsize", "admitted"]),
    (name="divergence", min_completed=2, chains=[(;), (; divergent=0.5), (;)],
        statuses=["admitted", "stuck_divergence", "admitted"]),
    (name="low_mass", min_completed=3, chains=[(;), (; log_mass=-100.0), (;), (;)],
        statuses=["admitted", "stuck_low_mass", "admitted", "admitted"]),
    (name="unfinished", min_completed=2, chains=[(;), (;), (; completes=0)],
        statuses=["admitted", "admitted", "unfinished"]),
    (name="awaiting", min_completed=2, chains=[(;), (; completes=0, exhausts=5)],
        statuses=["admitted", "unconverged"]),
    (name="single", min_completed=1, chains=[(;)], statuses=["admitted"]),
]

@testset "quorum: admission of scripted chains" begin
    finished = Dict{String,Any}()
    for case in QUORUM_CASES
        start() = [scripted_chain(; chain...) for chain in case.chains]
        states = start()
        @test run!(states, SCRIPTED; min_completed=case.min_completed) === states
        @test status.(states) == case.statuses
        finished[case.name] = states
        # A budget of rounds pauses the quorum without judging or settling it.
        for budget in (1, 2, 3)
            paused = quorum_state(start(), SCRIPTED; min_completed=case.min_completed)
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
    end
    verdicts(name) = [read!(s, :verdict) for s in finished[name]]
    # The stuck chain was compared with its siblings' median step size, and left
    # out before the mass check.
    @test verdicts("stepsize")[3][2] == 0.5
    @test isnan(verdicts("stepsize")[3][3])
    # Its reference is the healthy siblings' mass, 100 nats above its own.
    @test verdicts("low_mass")[2][3:4] == [0.0, 0.1]
    # The quorum was met while the third chain still warmed up.
    @test phase(finished["unfinished"][3]) == "warming"
    @test read!.(finished["unfinished"], :clock) == [2, 2, 2]
    # Waiting: the first chain completes while its only sibling still warms up,
    # and is admitted unchecked once that sibling exhausts its budget.
    waiting = quorum_state([scripted_chain(; chain...) for chain in QUORUM_CASES[5].chains],
        SCRIPTED; min_completed=2)
    advance!(waiting, 4)
    @test status.(waiting.states) == ["awaiting_reference", "running"]
    @test !waiting.finished
    advance!(waiting)
    @test waiting.rounds == 5
    @test phase(waiting.states[2]) == "exhausted"
    @test isnan(verdicts("awaiting")[1][2])
    @test isnan(verdicts("single")[1][2])

    # Thresholds off admit every completed chain.
    states = [scripted_chain(), scripted_chain(; step_size=1e-3), scripted_chain(; divergent=0.5),
        scripted_chain(; log_mass=-100.0)]
    run!(states, SCRIPTED; stuck_stepsize_ratio=Inf, max_admitted_divergent_fraction=1,
        max_admitted_log_mass_gap=Inf)
    @test status.(states) == fill("admitted", 4)
    @test_throws ArgumentError run!(states, SCRIPTED; min_completed=5)
    @test_throws ArgumentError run!(states, SCRIPTED; stuck_stepsize_ratio=0.5)
end

@testset "a quorum counts distinct chain states" begin
    for driver in (quorum_state, run!), repeated in (2, 3)
        a, b = scripted_chain(), scripted_chain()
        states = repeated == 2 ? [a, a] : [a, b, a]
        verdicts = read!.(states, :verdict)
        valid = [copy(s.valid) for s in states]
        @test_throws ArgumentError("chains 1 and $repeated share the same MethodState") driver(states, SCRIPTED)
        for (i, s) in enumerate(states)
            @test s.valid == valid[i]
            @test read!(s, :verdict) === verdicts[i]
            @test read!(s, :clock) == 0
        end
    end
    # Separate chains may hold identical inputs.
    states = [scripted_chain(), scripted_chain()]
    @test run!(states, SCRIPTED) === states
    @test status.(states) == ["admitted", "admitted"]
    @test read!.(states, :clock) == [2, 2]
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

@testset "the emitted JAX admission judges the scripted chains the same" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted admission"
    else
        literal(x) = isnan(x) ? "nan" : isinf(x) ? (x > 0 ? "inf" : "-inf") : repr(x)
        rows(xs) = "[" * join(("[" * join(literal.(x), ", ") * "]" for x in xs), ", ") * "]"
        mktempdir() do dir
            write(joinpath(dir, "scripted.py"), jax_source(SCRIPTED))
            open(joinpath(dir, "cases.py"), "w") do io
                println(io, "from math import inf, nan\nCASES = [")
                for case in QUORUM_CASES
                    states = [scripted_chain(; chain...) for chain in case.chains]
                    scripts = [read!(s, :script) for s in states]
                    run!(states, SCRIPTED; min_completed=case.min_completed)
                    println(io, "    (\"", case.name, "\", ", case.min_completed, ", ", rows(scripts), ", ",
                        rows([read!(s, :verdict) for s in states]), ", ", [read!(s, :clock) for s in states], "),")
                end
                println(io, "]")
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "quorum.py")) $dir`; stdout, stderr))
        end
    end
end
