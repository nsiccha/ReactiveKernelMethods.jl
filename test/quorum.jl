using Random: Xoshiro

# A scripted chain for the quorum: a round advances a clock, and the chain's
# summary row is read off its script. The script holds the round the chain
# completes in, the round it exhausts its warm-up budget in (zero: never, for
# both), its step size, its divergent fraction, its log mass, that mass's
# standard error and ceiling, the step sizes at its last two window ends, and
# the round it starts to keep draws in while it still runs (zero: never).
@kernel scripted_tick(clock) = begin
    next_clock = clock + 1
end
@kernel scripted_summary(clock, script) = begin
    completed = (script[1] > 0) & (clock >= script[1])
    exhausted = (script[2] > 0) & (clock >= script[2])
    sampling = (script[10] > 0) & (clock >= script[10])
    code = ifelse(completed, 4.0, ifelse(exhausted, 5.0, ifelse(sampling, 3.0, 1.0)))
    summary = [code, script[3], script[4], script[5], script[6], ifelse(completed | sampling, 1.0, 0.0),
        script[7], script[8], script[9]]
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
scripted_chain(; clock=0, completes=2, exhausts=0, step_size=0.5, divergent=0.0, log_mass=0.0, error=0.1,
        ceiling=log_mass + 1, window_steps=(NaN, NaN), samples=0) =
    MethodState(SCRIPTED.method.graph; clock,
        script=Float64[completes, exhausts, step_size, divergent, log_mass, error, ceiling,
            window_steps..., samples],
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
    # A chain whose step size collapsed is left out while it warms up, and the
    # fit no longer waits for it.
    (name="collapsed", min_completed=3,
        chains=[(;), (;), (; completes=0, exhausts=9, step_size=1e-6, window_steps=(1e-6, 2e-6))],
        statuses=["admitted", "admitted", "stuck_stepsize"]),
    # One low window end is not enough: the chain recovered at its next one.
    (name="recovered", min_completed=3,
        chains=[(;), (;), (; completes=4, window_steps=(0.4, 1e-6))],
        statuses=["admitted", "admitted", "admitted"]),
    # Without an error a chain is read at its ceiling: far below, it is left out;
    # within reach of the reference, it stays.
    (name="ceiling", min_completed=4,
        chains=[(;), (;), (; log_mass=-500.0, error=NaN, ceiling=-400.0),
            (; log_mass=-500.0, error=NaN, ceiling=-20.0)],
        statuses=["admitted", "admitted", "stuck_low_mass", "admitted"]),
    # No chain has an error: nobody is left out for a score.
    (name="unmeasured", min_completed=2, chains=[(; error=NaN), (; log_mass=-500.0, error=NaN, ceiling=-400.0)],
        statuses=["admitted", "admitted"]),
    # Two collapsed chains that end in the same pass do not shield a third: the
    # second chain passes against a median of 0.5 and is judged again, without
    # the two that were just left out, against a median of 1.
    (name="shielded", min_completed=2,
        chains=[(; step_size=1e-6), (; step_size=0.06), (; step_size=1.0), (; step_size=1.0), (; step_size=1e-6)],
        statuses=["stuck_stepsize", "stuck_stepsize", "admitted", "admitted", "stuck_stepsize"]),
    # The same among chains that still run: the fifth chain's window steps pass
    # against a median of 0.5 and are judged again against a median of 1.
    (name="warming_shielded", min_completed=2,
        chains=[(; step_size=1.0), (; step_size=1.0),
            (; completes=0, exhausts=9, step_size=1e-6, window_steps=(1e-6, 1e-6), samples=2),
            (; completes=0, exhausts=9, step_size=1e-6, window_steps=(1e-6, 1e-6), samples=2),
            (; completes=0, exhausts=9, step_size=0.02, window_steps=(0.008, 0.008), samples=2)],
        statuses=["admitted", "admitted", "stuck_stepsize", "stuck_stepsize", "stuck_stepsize"]),
    # Every chain that waits is left out in the first pass: the third chain
    # ends a round after its siblings were admitted and is judged against
    # their median. The next pass has nobody to judge.
    (name="last_waiting", min_completed=3, chains=[(;), (;), (; completes=3, step_size=1e-3)],
        statuses=["admitted", "admitted", "stuck_stepsize"]),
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
    # The collapsed chain was stopped in the round its siblings finished in,
    # against their median step size, and not at its budget of nine rounds.
    @test phase(finished["collapsed"][3]) == "warming"
    @test read!.(finished["collapsed"], :clock) == [2, 2, 2]
    @test verdicts("collapsed")[3][2] == 0.5
    @test read!.(finished["recovered"], :clock) == [4, 4, 4]
    # Read at its ceiling against the reference four of its errors low.
    @test verdicts("ceiling")[3][3:4] == [0.0, 0.1]
    @test verdicts("unmeasured")[2][3] == 0.0
    @test isnan(verdicts("unmeasured")[2][4])
    # The chain a second pass left out was compared with the healthy siblings alone.
    @test verdicts("shielded")[2][2] == 1.0
    @test verdicts("warming_shielded")[5][2] == 1.0
    @test read!.(finished["warming_shielded"], :clock) == fill(2, 5)
    @test verdicts("last_waiting")[3][2] == 0.5
    @test read!.(finished["last_waiting"], :clock) == [3, 3, 3]
    # With the early stop off, the collapsed chain runs to its budget.
    states = [scripted_chain(; chain...) for chain in QUORUM_CASES[7].chains]
    run!(states, SCRIPTED; min_completed=3, warmup_stepsize_margin=Inf)
    @test status.(states) == ["admitted", "admitted", "unconverged"]
    @test read!.(states, :clock) == [9, 9, 9]

    # Thresholds off admit every completed chain.
    states = [scripted_chain(), scripted_chain(; step_size=1e-3), scripted_chain(; divergent=0.5),
        scripted_chain(; log_mass=-100.0)]
    run!(states, SCRIPTED; stuck_stepsize_ratio=Inf, max_admitted_divergent_fraction=1,
        max_admitted_log_mass_gap=Inf)
    @test status.(states) == fill("admitted", 4)
    @test_throws ArgumentError run!(states, SCRIPTED; min_completed=5)
    @test_throws ArgumentError run!(states, SCRIPTED; stuck_stepsize_ratio=0.5)
    @test_throws ArgumentError run!(states, SCRIPTED; warmup_stepsize_margin=0.5)
    @test_throws ArgumentError run!(states, SCRIPTED; log_mass_gap_standard_errors=-1)
    @test ReactiveKernelMethods._quorum_thresholds(values(CHAIN_VERDICT_DEFAULTS)...) ==
        [10.0, 0.1, 25.0, 4.0, 10.0, 1.0]
end

# A method that was built for a size or a type refuses, at the start of a
# round, a chain whose entries decide that branch the other way. `run!` tests
# this for one state (update_syntax.jl), and a quorum for each of its chains.
@testset "quorum: a round tests what the build of its method decided" begin
    graph = SCRIPTED.method.graph
    conditions = [ReactiveKernelMethods._EntryShape(ReactiveKernelMethods._EntryPath(:script, (), ()), (10,), :summary)]
    sized = QuorumMethod(MethodSpec(MethodGraph(graph.quantities; graph.implicit, graph.seconds, graph.layouts, conditions),
            SCRIPTED.method.body), SCRIPTED.admission;
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
    chain(script) = MethodState(sized.method.graph; clock=0, script, verdict=[0.0, NaN, NaN, NaN])
    script = Float64[2, 0, 0.5, 0.0, 0.0, 0.1, 1.0, NaN, NaN, 0]
    states = [chain(script), chain(copy(script))]
    @test run!(states, sized; min_completed=2) === states
    @test status.(states) == ["admitted", "admitted"]
    # One chain holds a script of eleven entries.
    longer = quorum_state([chain(script), chain(vcat(script, 0.0))], sized; min_completed=2)
    @test_throws DimensionMismatch advance!(longer, 1)
    @test_throws "this method was built for size(script) == (10,): a size of summary, which the method computes, decided a branch" advance!(
        longer, 1)
    # No round ran.
    @test longer.rounds == 0
    @test read!.(longer.states, :clock) == [0, 0]
end

@testset "quorum: a round that throws leaves the last complete round" begin
    calls, fail_at = Ref(0), Ref(0)
    tick = BlackBoxKernel(:tick; native=NativeBinding(clock -> begin
        calls[] += 1
        calls[] == fail_at[] && error("fails once")
        clock + 1
    end))
    summary = PureKernel(scripted_summary; have=(:clock, :script), want=:summary,
        types=(clock=Int, script=Vector{Float64}))
    graph = MethodGraph([Quantity(:clock), Quantity(:script),
        Quantity(:summary, (:clock, :script), summary), Quantity(:verdict)])
    method = QuorumMethod(MethodSpec(graph, Transition(:clock, tick, (:clock,))),
        ReactiveKernelMethods._centering_admission(Float64);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
    chain() = MethodState(graph; clock=0, script=Float64[3, 0, 0.5, 0.0, 0.0, 0.1, 1.0, NaN, NaN, 0],
        verdict=[0.0, NaN, NaN, NaN])
    # Two chains that complete in round 3. `fail` is the call of the tick that throws, once.
    function fit(fail)
        calls[], fail_at[] = 0, fail
        states = [chain(), chain()]
        carry = quorum_state(states, method)
        threw, held = 0, nothing
        while !carry.finished
            try
                advance!(carry)
            catch err
                err isa ErrorException || rethrow()
                threw += 1
                held = (; carry.rounds, carry.finished, clocks=[read!(s, :clock) for s in states])
            end
        end
        (; threw, held, carry.rounds, carry.admitted, clocks=[read!(s, :clock) for s in states],
            verdicts=[copy(read!(s, :verdict)) for s in states])
    end
    whole = fit(0)
    @test whole.threw == 0 && whole.rounds == 3 && whole.clocks == [3, 3]
    # The fourth call is the second chain's in round 2: the first chain has moved by then.
    broken = fit(4)
    @test broken.threw == 1
    @test broken.held == (; rounds=1, finished=false, clocks=[1, 1])
    @test broken.rounds == whole.rounds && broken.admitted == whole.admitted && broken.clocks == whole.clocks
    @test isequal(broken.verdicts, whole.verdicts)
end

@testset "quorum: a streaming call that throws leaves what the call began with" begin
    calls, fail_at = Ref(0), Ref(0)
    # A round moves the clock and streams one draw, the new clock, at the place after the draws before it.
    step = BlackBoxKernel(:step; native=NativeBinding(clock -> begin
        calls[] += 1
        calls[] == fail_at[] && error("fails once")
        clock + 1, fill(Float64(clock + 1), 1, 1), clock
    end))
    summary = PureKernel(scripted_summary; have=(:clock, :script), want=:summary,
        types=(clock=Int, script=Vector{Float64}))
    graph = MethodGraph([Quantity(:clock), Quantity(:script), Quantity(:summary, (:clock, :script), summary),
        Quantity(:verdict), Quantity(:draws), Quantity(:trace_start), Quantity(:trace_count), Quantity(:trace_epoch)])
    method = QuorumMethod(MethodSpec(graph, Transition((:clock, :draws, :trace_start), step, (:clock,))),
        ReactiveKernelMethods._centering_admission(Float64);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
    chain() = MethodState(graph; clock=0, script=Float64[3, 0, 0.5, 0.0, 0.0, 0.1, 1.0, NaN, NaN, 0],
        verdict=[0.0, NaN, NaN, NaN], draws=zeros(1, 1), trace_start=0, trace_count=1, trace_epoch=1)
    whole = advance_streaming!(quorum_state([chain(), chain()], method))
    @test whole == [Dict(1 => [1.0 2.0 3.0]), Dict(1 => [1.0 2.0 3.0])]
    # The fourth step is the second chain's in round 2. Round 1 is complete by then, with a draw of each
    # chain that the call has not returned, and the first chain has made its step of round 2.
    states = [chain(), chain()]
    carry = quorum_state(states, method)
    calls[], fail_at[] = 0, 4
    @test_throws ErrorException advance_streaming!(carry)
    @test carry.rounds == 0 && !carry.finished
    @test [read!(s, :clock) for s in states] == [0, 0] && [read!(s, :trace_start) for s in states] == [0, 0]
    # The same call again streams every draw, those of round 1 too.
    @test advance_streaming!(carry) == whole
    @test carry.finished && carry.rounds == 3
    # An error of `stop` is put back as an error of a kernel is.
    states = [chain(), chain()]
    carry = quorum_state(states, method)
    @test_throws ErrorException advance_streaming!(carry; stop=c -> c.rounds == 2 && error("stops badly"))
    @test carry.rounds == 0 && [read!(s, :clock) for s in states] == [0, 0]
    @test advance_streaming!(carry; stop=c -> c.rounds == 2) == [Dict(1 => [1.0 2.0]), Dict(1 => [1.0 2.0])]
end

# An admission that returns one row of verdicts, whatever the number of chains: the judging fails where it
# writes the second chain's verdict, after it wrote the first chain's.
@kernel short_admission(summaries, verdicts, settle, thresholds) = begin
    next_verdicts = verdicts[1:1, :] .+ 1
    admitted = size(verdicts, 1)
    active = settle
end

@testset "quorum: a throw from inside the judging is put back as well" begin
    reads, fail_at = Ref(0), Ref(0)
    row = PureKernel(scripted_summary; have=(:clock, :script), want=:summary,
        types=(clock=Int, script=Vector{Float64}))
    summary = BlackBoxKernel(:summary; native=NativeBinding((clock, script) -> begin
        reads[] += 1
        reads[] == fail_at[] && error("fails once")
        ReactiveKernelMethods.invoke_kernel(row, clock, script)
    end))
    tick = PureKernel(scripted_tick; have=(:clock,), want=:next_clock, types=(clock=Int,))
    graph = MethodGraph([Quantity(:clock), Quantity(:script),
        Quantity(:summary, (:clock, :script), summary), Quantity(:verdict)])
    round = MethodSpec(graph, Transition(:clock, tick, (:clock,)))
    method = QuorumMethod(round, ReactiveKernelMethods._centering_admission(Float64);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
    given = [0.0, NaN, NaN, NaN]
    chain() = MethodState(graph; clock=0, script=Float64[3, 0, 0.5, 0.0, 0.0, 0.1, 1.0, NaN, NaN, 0], verdict=given)
    states = [chain(), chain()]
    carry = quorum_state(states, method)
    @test reads[] == 2
    # The judging of round 1 reads the summaries when both chains have moved and the round is counted.
    # Its second reading fails.
    fail_at[] = 4
    @test_throws ErrorException advance!(carry, 1)
    @test carry.rounds == 0 && [read!(s, :clock) for s in states] == [0, 0]
    # Each of the four counts of a carry is put back.
    was = (carry.admitted, carry.active, carry.finished, carry.rounds)
    saved = ReactiveKernelMethods._saved(carry)
    carry.admitted, carry.active, carry.finished, carry.rounds = was[1] + 1, !was[2], !was[3], was[4] + 1
    ReactiveKernelMethods._restore!(carry, saved)
    @test (carry.admitted, carry.active, carry.finished, carry.rounds) == was
    # An interrupt is put back as an error is.
    halting = QuorumMethod(MethodSpec(graph, Sequence(Transition(:clock, tick, (:clock,)),
            Transition(:clock, BlackBoxKernel(:halt; native=NativeBinding(clock -> throw(InterruptException()))), (:clock,)))),
        ReactiveKernelMethods._centering_admission(Float64);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
    halted = quorum_state([chain(), chain()], halting)
    @test_throws InterruptException advance!(halted, 1)
    @test halted.rounds == 0 && [read!(s, :clock) for s in halted.states] == [0, 0]
    advance!(carry)
    @test carry.finished && carry.rounds == 3 && [read!(s, :clock) for s in states] == [3, 3]
    # The first judging, in `quorum_state`: it fails after it wrote the first chain's verdict, and both
    # chains hold the verdict they were given.
    short = QuorumMethod(round, PureKernel(short_admission; have=(:summaries, :verdicts, :settle, :thresholds),
            want=(:next_verdicts, :admitted, :active));
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
    states = [chain(), chain()]
    @test_throws BoundsError quorum_state(states, short)
    @test all(s -> read!(s, :verdict) === given, states)
end

@testset "quorum: a score is judged again at every pass" begin
    admit(summary, verdict; settle=false, kwargs...) = ReactiveKernelMethods._admit(summary, verdict, settle,
        ReactiveKernelMethods._quorum_thresholds(values((; CHAIN_VERDICT_DEFAULTS..., kwargs...))...))
    fresh(n) = repeat([0.0 NaN NaN NaN], n)
    # phase, step, divergent, mass, error, keeps, ceiling, window steps
    finished(mass, error; ceiling=mass + 1) = [4.0 0.5 0.0 mass error 1.0 ceiling NaN NaN]
    sampling(mass, error; ceiling=mass + 1) = [3.0 0.5 0.0 mass error 1.0 ceiling 0.5 0.5]
    # A chain left out against a reference comes back once a better reference
    # with a larger error arrives (`_judge_masses!`).
    first_pass = admit(vcat(finished(0.0, 0.1), finished(-30.0, 0.1), sampling(NaN, NaN)), fresh(3))
    @test first_pass[1][:, 1] == [2, 5, 0]
    @test (first_pass[2], first_pass[3]) == (1, true)
    second_pass = admit(vcat(finished(0.0, 0.1), finished(-30.0, 0.1), finished(40.0, 30.0)), first_pass[1])
    @test second_pass[1][:, 1] == [2, 2, 2]
    @test second_pass[1][:, 3] == [40.0, 40.0, 40.0]
    @test (second_pass[2], second_pass[3]) == (3, false)
    # And an admitted chain is left out once a far better sibling finishes.
    third_pass = admit(vcat(finished(0.0, 0.1), finished(-30.0, 0.1), finished(40.0, 0.1)), first_pass[1])
    @test third_pass[1][:, 1] == [5, 5, 2]
    # A chain that still samples is the reference once it has an error, and only
    # with `running_reference`: WarmupHMC compares finished chains.
    rows = vcat(finished(0.0, 0.1), finished(1.0, 0.1), sampling(60.0, 0.1))
    @test admit(rows, fresh(3))[1][:, 1] == [5, 5, 0]
    @test admit(rows, fresh(3); running_reference=false)[1][:, 1] == [2, 2, 0]
    # Without an error the running chain is no reference.
    rows = vcat(finished(0.0, 0.1), finished(1.0, 0.1), sampling(60.0, NaN))
    @test admit(rows, fresh(3))[1][:, 1] == [2, 2, 0]
    # A chain left out for its score still counts as a step-size reference
    # (`_sibling_stepsize`): the late chain's reference is the median of an
    # admitted sibling's small step and the low-mass sibling's.
    late = [4.0 0.01 0.0 0.0 0.1 1.0 1.0 NaN NaN]
    slow = [4.0 0.02 0.0 0.0 0.1 1.0 1.0 NaN NaN]
    judged = [2.0 NaN 0.0 0.1; 5.0 NaN 0.0 0.1; 0.0 NaN NaN NaN]
    verdict = admit(vcat(slow, finished(-30.0, 0.1), late), judged)[1]
    @test verdict[:, 1] == [2, 5, 4]
    @test verdict[3, 2] ≈ 0.26
    # Chains left out for their step size are no reference: the late chain has
    # nobody to be compared with and is admitted at the settling pass.
    stopped = [4.0 0.5 NaN NaN; 4.0 0.5 NaN NaN; 0.0 NaN NaN NaN]
    verdict = admit(vcat(finished(0.0, 0.1), finished(0.0, 0.1), late), stopped; settle=true)[1]
    @test verdict[:, 1] == [4, 4, 2]
    @test isnan(verdict[3, 2])
    # A chain that ended with too many divergent draws is no reference for the
    # early stop, in the pass it ended in.
    divergent = [4.0 0.5 0.5 0.0 0.1 1.0 1.0 NaN NaN]
    collapsed = [1.0 1e-6 0.0 NaN NaN 0.0 NaN 1e-6 1e-6]
    @test admit(vcat(divergent, collapsed), fresh(2))[1][:, 1] == [3, 0]
    # Against a sibling that passed, the collapsed chain is stopped, and that
    # sibling no longer waits for it.
    @test isequal(admit(vcat(finished(0.0, 0.1), collapsed), fresh(2))[1][:, 1:2], [2 NaN; 4 0.5])
end

# WarmupHMC's own settling code (`_settle_admissions!`) on the same chains: a
# chain is running with or without draws and window ends, or has all its draws.
module WarmupHMCVerdicts
using Test, Random
import ReactiveKernelMethods as RKM
import ReactiveKernelsJAX
import WarmupHMC as WH

const CODES = Dict(:divergence => 3, :stepsize => 4, :low_mass => 5)
number(x) = isnothing(x) ? NaN : Float64(x)

# WarmupHMC's verdicts on `chains`: its passes until nothing changes. It judges
# its chains in the order of its slots, and a chain it has just left out is no
# reference of the next, so its verdicts can depend on that order.
function warmuphmc_verdicts(chains, admission; order=eachindex(chains))
    statuses, references = slot_verdicts(chains[order], admission)
    back = invperm(collect(order))
    statuses[back], references[back, :]
end

# The step size a chain is judged on: its own once it has all its draws, the
# larger of its last two window steps while it runs. A running chain with
# fewer than two window ends is not judged, and sorts last.
judged_step(c) = c.finished ? c.step : any(isnan, c.window) ? Inf : maximum(c.window)
ascending(chains) = sortperm(judged_step.(chains))

function slot_verdicts(chains, admission)
    s = WH._CompletionState(length(chains); clock=() -> 0.0, min_completed=length(chains), admission)
    lock(s.changed) do
        for (i, c) in enumerate(chains)
            if c.finished
                s.results[i] = (; stepsize=c.step, n_divergent_samples=c.divergent,
                    posterior_position=zeros(1, 100))
                s.sampling_stepsizes[i] = c.step
                own = isnan(c.mass) ? nothing :
                    (; log_mass=c.mass, se=isnan(c.error) ? nothing : c.error, ceiling=c.ceiling)
                WH._admit!(s, i, own)
            else
                s.statuses[i] = :running
                s.sampling_stepsizes[i] = c.keeps ? c.step : nothing
                s.warming_stepsizes[i] = isnan(c.window[1]) ? nothing : c.window[1]
                s.previous_warming_stepsizes[i] = isnan(c.window[2]) ? nothing : c.window[2]
            end
        end
        for _ in 1:length(chains) + 1
            WH._settle_admissions!(s, 0.0)
        end
    end
    statuses = map(eachindex(chains)) do i
        s.statuses[i] === :completed ? 2 : s.statuses[i] === :awaiting_reference ? 1 :
            s.statuses[i] === :stuck ? CODES[s.admissions[i].stuck_reason] : 0
    end
    references = [number(getproperty(s.admissions[i], f)) for i in eachindex(chains),
        f in (:reference_stepsize, :reference_log_mass, :reference_log_mass_se)]
    statuses, references
end

# The summary row of a chain: phase, step size, divergent fraction, log mass,
# its error, keeps draws, ceiling, and the step sizes at its last two window ends.
row(c) = permutedims(Float64[c.finished ? 4 : c.keeps ? 3 : 1, c.step, c.divergent / 100,
    c.finished ? c.mass : NaN, c.finished ? c.error : NaN, c.finished || c.keeps ? 1 : 0,
    c.finished ? c.ceiling : NaN, c.window[1], c.window[2]])

function rkm_verdicts(chains, thresholds)
    summary = reduce(vcat, row.(chains))
    verdict = repeat([0.0 NaN NaN NaN], length(chains))
    for _ in 1:length(chains) + 1
        verdict = RKM._admit(summary, verdict, false, thresholds)[1]
    end
    Int.(verdict[:, 1]), verdict[:, 2:4]
end

function random_chain(rng)
    finished = rand(rng) < 0.6
    collapsed = rand(rng) < 0.3
    # Healthy step sizes lie within a factor of three of each other, and
    # collapsed ones a million times below, within a factor of two.
    step = collapsed ? 1e-6 * (1 + rand(rng)) : 0.5 * (1 + 2 * rand(rng))
    low = rand(rng) < 0.3
    mass = rand(rng) < 0.1 ? NaN : (low ? -100.0 * (1 + rand(rng)) : randn(rng))
    error = rand(rng) < 0.3 ? NaN : (rand(rng) < 0.2 ? 40.0 : 0.5) * (1 + rand(rng))
    ceiling = mass + (rand(rng) < 0.5 ? 5.0 : 200.0) * rand(rng)
    window = rand(rng) < 0.2 ? (NaN, NaN) : rand(rng) < 0.2 ? (step, NaN) :
        rand(rng) < 0.2 ? (step, 0.5) : (step, step * (1 + rand(rng)))
    (; finished, step, divergent=rand(rng) < 0.15 ? 30 : 0, mass, error, ceiling, keeps=rand(rng) < 0.6, window)
end

@testset "verdicts are WarmupHMC's on chains with finished references" begin
    @test WH._LOG_MASS_GAP_STANDARD_ERRORS == RKM.CHAIN_VERDICT_DEFAULTS.log_mass_gap_standard_errors
    @test WH._WARMUP_STEPSIZE_MARGIN == RKM.CHAIN_VERDICT_DEFAULTS.warmup_stepsize_margin
    thresholds = RKM._quorum_thresholds(10.0, 0.1, 25.0, 4.0, 10.0, false)
    admission = WH._CompletionAdmission(10.0, 0.1, 25.0)
    seen = Set{Int}()
    for trial in 1:400
        rng = Xoshiro(trial)
        chains = [random_chain(rng) for _ in 1:rand(rng, 1:7)]
        # This package judges its chains together and again without the ones
        # just left out, whatever their order. That is WarmupHMC's verdict when
        # its slots come in ascending order of the step size it judges. The
        # generator gives every running chain a window step that is not below
        # its own step size, which the equality needs; with any window steps
        # the two differ in about one set of a hundred.
        theirs, their_references = warmuphmc_verdicts(chains, admission; order=ascending(chains))
        ours, our_references = rkm_verdicts(chains, thresholds)
        @test (trial, ours) == (trial, theirs)
        # The reference of a score. The reference step sizes can differ.
        @test isequal((trial, our_references[:, 2:3]), (trial, their_references[:, 2:3]))
        @test (trial, reverse(rkm_verdicts(reverse(chains), thresholds)[1])) == (trial, ours)
        union!(seen, ours)
    end
    # Every verdict the two can share occurred.
    @test seen == Set(0:5)
    chain(step; finished=true) = (; finished, step, divergent=0, mass=0.0, error=0.5, ceiling=1.0,
        keeps=false, window=(NaN, NaN))
    # Two collapsed finishers shield a chain 16 times below the healthy step
    # size while they still count: against all four siblings its median is
    # 0.5, without the collapsed ones 1. WarmupHMC admits it only when its slot
    # comes before theirs. (`random_chain` cannot draw this: its healthy steps
    # lie within a factor of three.)
    five = chain.([1e-6, 0.06, 1.0, 1.0, 1e-6])
    @test warmuphmc_verdicts(five, admission)[1] == [4, 4, 2, 2, 4]
    @test warmuphmc_verdicts(five, admission; order=5:-1:1)[1] == [4, 4, 2, 2, 4]
    @test warmuphmc_verdicts(five, admission; order=[2, 1, 3, 4, 5])[1] == [4, 2, 2, 2, 4]
    @test rkm_verdicts(five, thresholds)[1] == [4, 4, 2, 2, 4]
    @test rkm_verdicts(five[[2, 1, 3, 4, 5]], thresholds)[1] == [4, 4, 2, 2, 4]
    # A collapsed finisher, a healthy one and a chain that keeps no draws yet.
    # Without the collapsed one the healthy one has nobody to be compared with
    # and waits for the third. WarmupHMC admits it when its slot comes first.
    trio = [chain(1e-6), chain(1.0; finished=false), chain(1.0)]
    @test warmuphmc_verdicts(trio, admission)[1] == [4, 0, 1]
    @test warmuphmc_verdicts(trio, admission; order=3:-1:1)[1] == [4, 0, 2]
    @test rkm_verdicts(trio, thresholds)[1] == [4, 0, 1]
    @test rkm_verdicts(reverse(trio), thresholds)[1] == [1, 0, 4]
    # A running chain whose window steps collapsed while its own step size is
    # healthy still counts as a sibling in the pass that leaves it out. Here the
    # two differ: together, the second running chain is judged against a median
    # that the first one's step size of 0.3 raises; one after the other, the
    # first is gone when the second is judged.
    runs(step, window) = (; finished=false, step, divergent=0, mass=NaN, error=NaN, ceiling=NaN,
        keeps=true, window=(window, window))
    odd = [chain(1e-4), runs(0.3, 1e-5), runs(1e-4, 1e-4), runs(0.003, 0.003)]
    @test rkm_verdicts(odd, thresholds)[1] == [4, 4, 4, 0]
    @test warmuphmc_verdicts(odd, admission; order=ascending(odd))[1] == [4, 4, 0, 0]
end

end # module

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

@testset "sibling medians" begin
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
    end
    # A value that is not eligible does not count, whatever it holds.
    values = [0.5, NaN, 2.0, Inf, 1.0, 0.0]
    eligible = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    @test ReactiveKernelMethods._sibling_medians(values, eligible) == [1.5, 1.0, 0.75, 1.0, 1.25, 1.0]
    @test all(isnan, ReactiveKernelMethods._sibling_medians(values, zeros(6)))
    @test isequal(ReactiveKernelMethods._sibling_medians([3.0], [1.0]), [NaN])
end

@testset "the stored dense module refuses a depth limit above the levels of its state" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to write a depth limit into a state of the stored module"
    else
        said = read(setenv(`$python $(joinpath(@__DIR__, "depth_room.py"))`, merge(ENV, Dict("JAX_PLATFORMS" => "cpu"))), String)
        @test endswith(said, "ok\n")
    end
end

@testset "the emitted JAX admission judges the scripted chains the same" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted admission"
    else
        literal(x) = isnan(x) ? "nan" : isinf(x) ? (x > 0 ? "inf" : "-inf") : repr(x)
        rows(xs) = "[" * join(("[" * join(literal.(x), ", ") * "]" for x in xs), ", ") * "]"
        matrix(m) = rows(collect(eachrow(m)))
        thresholds_of(; kwargs...) =
            ReactiveKernelMethods._quorum_thresholds(values((; CHAIN_VERDICT_DEFAULTS..., kwargs...))...)
        # A case as the native run judges it, under `run!`'s keywords.
        function record(io, name, case; kwargs...)
            states = [scripted_chain(; chain...) for chain in case.chains]
            scripts = [read!(s, :script) for s in states]
            run!(states, SCRIPTED; min_completed=case.min_completed, kwargs...)
            println(io, "    (\"", name, "\", ", case.min_completed, ", ", rows(scripts), ", ",
                rows([read!(s, :verdict) for s in states]), ", ", [read!(s, :clock) for s in states], ", [",
                join(literal.(thresholds_of(; kwargs...)), ", "), "]),")
            states
        end
        case_named(name) = QUORUM_CASES[findfirst(c -> c.name == name, QUORUM_CASES)]
        mktempdir() do dir
            write(joinpath(dir, "scripted.py"), jax_source(SCRIPTED))
            # The admission alone, with the checks `run_fits` compiles it with.
            write(joinpath(dir, "admission.py"),
                jax_kernels((; admit=ReactiveKernelMethods._centering_admission(Float64)); runtime_checks=:checkify))
            open(joinpath(dir, "cases.py"), "w") do io
                println(io, "from math import inf, nan\nCASES = [")
                for case in QUORUM_CASES
                    record(io, case.name, case)
                end
                # A rule that is switched off: both step-size verdicts, then
                # the early stop alone. JAX traces the arm of a rule that is
                # off at every compilation; these cases execute it.
                off = record(io, "stepsize_off", case_named("stepsize"); stuck_stepsize_ratio=Inf)
                @test status.(off) == fill("admitted", 4)
                late = record(io, "collapsed_late", case_named("collapsed"); warmup_stepsize_margin=Inf)
                @test status.(late) == ["admitted", "admitted", "unconverged"]
                println(io, "]")
                # Two fits for one mapped admission, as the chains stand in the
                # round they end in: `shielded`, whose waiting chains take three
                # passes, and five healthy chains, which take one.
                shielded = case_named("shielded").chains
                summaries = map((shielded, [(;) for _ in shielded])) do chains
                    states = [scripted_chain(; chain..., clock=2) for chain in chains]
                    reduce(vcat, permutedims.(read!.(states, :summary)))
                end
                fresh = repeat([0.0 NaN NaN NaN], length(shielded))
                judged = [ReactiveKernelMethods._admit(s, fresh, false, thresholds_of()) for s in summaries]
                settled = [ReactiveKernelMethods._admit(s, j[1], true, thresholds_of())
                    for (s, j) in zip(summaries, judged)]
                @test judged[1][1][:, 1] == [4, 4, 2, 2, 4]
                @test judged[2][1][:, 1] == fill(2, 5)
                pass(results) = "[" * join(("(" * matrix(r[1]) * ", " * string(r[2]) * ", " *
                    (r[3] ? "True" : "False") * ")" for r in results), ", ") * "]"
                println(io, "MAPPED = dict(summaries=[", join(matrix.(summaries), ", "), "], judged=", pass(judged),
                    ", settled=", pass(settled), ")")
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "quorum.py")) $dir`; stdout, stderr))
        end
    end
end

@testset "the Python runtime settles quorums on a host rule and refuses an admission device JAX lacks" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run test/quorum_settling.py"
    else
        # The runtime's own tests of `settle_quorums` and `admission_device`:
        # no emitted module and no GPU.
        pythonpath = joinpath(dirname(@__DIR__), "python") * ":" * get(ENV, "PYTHONPATH", "")
        cmd = `$python $(joinpath(@__DIR__, "quorum_settling.py"))`
        @test success(pipeline(addenv(cmd, "PYTHONPATH" => pythonpath); stdout, stderr))
    end
end
