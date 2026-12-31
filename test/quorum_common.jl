import ReactiveKernelsJAX

# A quorum method names the source quantities that every chain of a batch holds
# with the same value (`common`); here it is the number of steps in a round.
# The native quorum and the emitted JAX drivers refuse a batch that differs in
# one. The JAX drivers give the chains one value, so that under `jax.vmap` the
# round's loop has one count. A method that names none keeps its text and
# accepts the batches it accepted.
@kernel counted_tick(clock) = begin
    next_clock = clock + 1
end
# A summary row as the admission kernel reads it: the chain completes at clock six.
@kernel counted_summary(clock) = begin
    done = clock >= 6
    summary = [ifelse(done, 4.0, 1.0), 0.5, 0.0, 0.0, 0.1, ifelse(done, 1.0, 0.0), 1.0, NaN, NaN]
end
function counted_quorum(; common=())
    summary = PureKernel(counted_summary; have=(:clock,), want=:summary, types=(clock=Int,))
    tick = PureKernel(counted_tick; have=(:clock,), want=:next_clock, types=(clock=Int,))
    graph = MethodGraph([Quantity(:clock), Quantity(:steps), Quantity(:summary, (:clock,), summary),
        Quantity(:verdict)])
    QuorumMethod(MethodSpec(graph, Repeat(:steps, Transition(:clock, tick, (:clock,)))),
        ReactiveKernelMethods._centering_admission(Float64); summary=:summary, verdict=:verdict,
        phases=CENTERING_PHASES, statuses=CENTERING_STATUSES, common,
        prototypes=(clock=0, steps=0, verdict=zeros(4), summary=zeros(9)))
end
counted_chain(method; clock=0, steps=3) =
    MethodState(method.method.graph; clock, steps, verdict=[0.0, NaN, NaN, NaN])
# A step that shortens the round. As the step between rounds, or as the synchronization, it makes the method write
# its own count.
@kernel counted_fewer(steps) = begin
    fewer_steps = steps - 1
end
# The same method with a flag `late`, for a step between rounds or a synchronization that runs where it holds.
function shortened_quorum(; options...)
    summary = PureKernel(counted_summary; have=(:clock,), want=:summary, types=(clock=Int,))
    tick = PureKernel(counted_tick; have=(:clock,), want=:next_clock, types=(clock=Int,))
    graph = MethodGraph([Quantity(:clock), Quantity(:steps), Quantity(:late), Quantity(:summary, (:clock,), summary),
        Quantity(:verdict)])
    QuorumMethod(MethodSpec(graph, Repeat(:steps, Transition(:clock, tick, (:clock,)))),
        ReactiveKernelMethods._centering_admission(Float64); summary=:summary, verdict=:verdict,
        phases=CENTERING_PHASES, statuses=CENTERING_STATUSES, options...)
end

# A method whose step between rounds has work that can be counted: where `late` holds it asks the bound function `shift`
# once, adds what that says to `level` in each of a round's `steps`, and takes the flag back.
@kernel counted_raise(level, by) = begin
    raised = level + by
end
# A synchronization that gives another result before that step than after it.
@kernel counted_gather(level) = begin
    gathered = level .+ maximum(level)
end
const GATHERING = (; synchronize_when=:shared, synchronize=Transition(:level,
    PureKernel(counted_gather; have=(:level,), want=:gathered, types=(level=Vector{Float64},)), (:level,)))
function moving_quorum(; options...)
    summary = PureKernel(counted_summary; have=(:clock,), want=:summary, types=(clock=Int,))
    tick = PureKernel(counted_tick; have=(:clock,), want=:next_clock, types=(clock=Int,))
    shift = BlackBoxKernel(:shift; native=NativeBinding(level -> level / 4))
    raise = PureKernel(counted_raise; have=(:level, :by), want=:raised, types=(level=Float64, by=Float64))
    graph = MethodGraph([Quantity(:clock), Quantity(:steps), Quantity(:late), Quantity(:shared), Quantity(:level),
        Quantity(:by), Quantity(:summary, (:clock,), summary), Quantity(:verdict)])
    between = Sequence(Transition(:by, shift, (:level,)),
        Repeat(:steps, Transition(:level, raise, (:level, :by))), SetValue(:late, false))
    QuorumMethod(MethodSpec(graph, Repeat(:steps, Transition(:clock, tick, (:clock,)))),
        ReactiveKernelMethods._centering_admission(Float64); summary=:summary, verdict=:verdict,
        phases=CENTERING_PHASES, statuses=CENTERING_STATUSES, between, between_when=:late, options...)
end

@testset "a quorum method's common quantities" begin
    counted, plain = counted_quorum(; common=(:steps,)), counted_quorum()
    @test counted.common == [:steps] && isempty(plain.common)

    @testset "what may be named" begin
        # One name stands for itself.
        @test counted_quorum(; common=:steps).common == [:steps]
        @test_throws "method names unknown quantity missing" counted_quorum(; common=(:missing,))
        # A derived quantity is computed for each chain, and the verdict is each chain's own.
        @test_throws "the common quantity summary must be a source quantity" counted_quorum(; common=(:summary,))
        @test_throws "the verdict is each chain's own, not common" counted_quorum(; common=(:verdict,))
        @test_throws "a common quantity is named once" counted_quorum(; common=(:steps, :steps))
    end

    @testset "a quantity that the method writes is not common" begin
        # The chains are asked once, where a quorum begins, whether they agree. Where a text of the method writes
        # the quantity after that, the native round runs each chain on a value of its own, and the emitted round
        # gives every chain the first chain's. So the method is refused where it is made, by the text that writes.
        said(text, name) = "$text writes $name, and a common quantity is one that no text of the method writes"
        @test_throws said("the round", :clock) counted_quorum(; common=(:clock,))
        fewer = Transition(:steps, PureKernel(counted_fewer; have=(:steps,), want=:fewer_steps, types=(steps=Int,)),
            (:steps,))
        @test_throws said("the step between rounds", :steps) shortened_quorum(; common=(:steps,), between=fewer,
            between_when=:late)
        @test_throws said("the synchronization", :steps) shortened_quorum(; common=(:steps,), synchronize=fewer,
            synchronize_when=:late)
        # The round's text comes first where two of them write the name.
        @test_throws said("the round", :clock) shortened_quorum(; common=(:clock,),
            between=Transition(:clock, PureKernel(counted_tick; have=(:clock,), want=:next_clock, types=(clock=Int,)),
                (:clock,)), between_when=:late)
        # The same steps are no fault where each chain has its own count, and a count that is read alone is common.
        @test isempty(shortened_quorum(; between=fewer, between_when=:late).common)
        @test isempty(shortened_quorum(; synchronize=fewer, synchronize_when=:late).common)
        @test shortened_quorum(; common=(:steps,)).common == [:steps]
        # A data quantity is asked the same, in the same words.
        @test_throws "the step between rounds writes steps, and data stays the same for a whole run" shortened_quorum(;
            data=(:steps,), between=fewer, between_when=:late)
    end

    @testset "the warm-up's own count" begin
        # No text of the warm-up writes the count that its method names, so the method is made as before and a
        # batch of one prototype begins. `test/stored_with_extensions.jl` holds the same beside an observer and an
        # added input, and `test/warmuphmc_later_rules.jl` builds the method that has a step between rounds.
        prototype = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
            segment_evaluations=8, segment_length=8)
        target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)))
        method = warmuphmc_method(; value_and_gradient=target, prototype)
        @test method.common == [:segment_evaluations]
        chains = [warmuphmc_state(method, prototype; key=UInt64(k), position=[0.3, -0.2], inverse_mass=ones(2))
            for k in (11, 12)]
        @test !isnothing(quorum_state(chains, method))
    end

    @testset "the native quorum" begin
        states = [counted_chain(counted; clock) for clock in 0:2]
        carry = quorum_state(states, counted)
        advance!(carry, 1)
        @test read!.(states, :clock) == [3, 4, 5]
        run!(states, counted)
        @test all(>=(6), read!.(states, :clock))
        mixed(method) = [counted_chain(method; steps) for steps in (3, 3, 2)]
        error = try
            quorum_state(mixed(counted), counted)
        catch e
            e
        end
        @test error isa ArgumentError && occursin("must hold the same steps", error.msg)
        # Without the statement each chain runs its own count, as before.
        own = mixed(plain)
        advance!(quorum_state(own, plain), 1)
        @test read!.(own, :clock) == [3, 3, 2]
    end

    @testset "the emitted JAX drivers" begin
        carried = (:clock, :steps, :verdict)
        texts = (; counted=jax_source(counted, carried), plain=jax_source(plain, carried),
            cached_counted=jax_source(counted), cached_plain=jax_source(plain))
        # A module's functions stand inside its `bind`, four columns in.
        driver(text) = replace(text, r"^    "m => "")
        # The steps are the second carried value and the second quantity of the graph.
        for text in (texts.counted, texts.cached_counted)
            @test occursin("\n_COMMON = (1,)\n_COMMON_NAMES = ('steps',)\n", driver(text))
            @test occursin("\n    jax.debug.callback(_check_common, *_common_agrees(states))\n", driver(text))
        end
        @test occursin("\ndef _run_batch(states):\n    common = _common(states)\n" *
            "    states = jax.vmap(lambda s: _after_round(run(_with_common(s, common))))(states)\n",
            driver(texts.counted))
        @test occursin("\ndef _run_batch(states):\n    common = _common(states)\n" *
            "    states = jax.vmap(lambda s: run(_with_common(s, common)))(states)\n", driver(texts.cached_counted))
        @test occursin("rkm_checks.lanes(lambda s: _after_round(run(_with_common(s, common))))(states)",
            jax_source(counted, carried; runtime_checks=:checkify))
        # A method that names none has the text it had.
        @test !any(text -> occursin("_COMMON", text) || occursin("_common", text), (texts.plain, texts.cached_plain))
        @test occursin("\ndef _run_batch(states):\n" *
            "    states = jax.vmap(lambda s: _after_round(run(s)))(states)\n\n    return states\n", driver(texts.plain))
        @test occursin("\ndef _run_batch(states):\n    states = jax.vmap(run)(states)\n    return states\n",
            driver(texts.cached_plain))
        # The round reads a common quantity, so the chain's state must carry it.
        @test_throws "the carried state must include the common quantities steps" jax_source(counted, (:clock, :verdict))

        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to run the emitted modules"
        else
            mktempdir() do dir
                for (name, text) in pairs(texts)
                    write(joinpath(dir, "$name.py"), text)
                end
                @test success(pipeline(`$python $(joinpath(@__DIR__, "quorum_common.py")) $dir`; stdout, stderr))
            end
        end
    end
end

# Under `vmap` a chain's own `cond` computes its step in every chain and selects. So the batch asks once whether any of
# its chains is to take the step, and a round in which none is computes nothing of it.
@testset "a batch takes the step between rounds where a chain asks for it" begin
    carried = (:clock, :steps, :late, :shared, :level, :verdict)
    texts = (; moving=jax_source(moving_quorum(; common=(:steps,)), carried),
        moving_plain=jax_source(moving_quorum(), carried),
        moving_checked=jax_source(moving_quorum(; common=(:steps,)), carried; runtime_checks=:checkify),
        moving_synchronized=jax_source(moving_quorum(; common=(:steps,), GATHERING...), carried))
    driver(text) = replace(text, r"^    "m => "")
    batch(run, step) = "\ndef _run_batch(states):\n" * run *
        "    states = jax.lax.cond(jnp.any(states[0][BETWEEN_WHEN]), $step, lambda s: s, states)\n"
    # The step has the round's one count too.
    in_common(map) = batch("    common = _common(states)\n" *
        "    states = $map(lambda s: run(_with_common(s, common)))(states)\n",
        "$map(lambda s: _after_round(_with_common(s, common)))")
    @test occursin(in_common("jax.vmap"), driver(texts.moving))
    @test occursin(in_common("jax.vmap") * "    return jax.lax.cond(jnp.all(states[0][SYNC_WHEN]), synchronize,",
        driver(texts.moving_synchronized))
    @test occursin(in_common("rkm_checks.lanes"), driver(texts.moving_checked))
    @test occursin(batch("    states = jax.vmap(run)(states)\n", "jax.vmap(_after_round)"), driver(texts.moving_plain))

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted modules"
    else
        mktempdir() do dir
            for (name, text) in pairs(texts)
                write(joinpath(dir, "$name.py"), text)
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "quorum_between.py")) $dir`; stdout, stderr))
        end
    end
end

# The flag and the copy's source have no other reader. The copy invalidates both.
@kernel counted_late(clock) = begin
    late = clock >= 3
end
function copying_quorum()
    base = counted_quorum()
    flag, following = Symbol("#late"), Symbol("#following")
    late = PureKernel(counted_late; have=(:clock,), want=:late, types=(clock=Int,))
    tick = PureKernel(counted_tick; have=(:clock,), want=:next_clock, types=(clock=Int,))
    graph = MethodGraph([base.method.graph.quantities; Quantity(flag, (:clock,), late);
        Quantity(following, (:clock,), tick)])
    QuorumMethod(MethodSpec(graph, base.method.body), base.admission; summary=:summary, verdict=:verdict,
        phases=base.phases, statuses=base.statuses, between_when=flag,
        between=ReactiveKernelMethods.CopyFields((:clock,), (following,)))
end

@testset "the stateful JAX quorum takes its step before synchronization" begin
    short = shortened_quorum(; between=SetValue(:late, false), between_when=:late)
    state = MethodState(short.method.graph; clock=0, steps=3, late=true, verdict=[0.0, NaN, NaN, NaN])
    advance!(quorum_state([state], short), 1)
    @test read!(state, :clock) == 3 && !read!(state, :late)

    # The round counts to one in both chains. Only a requested step reads the
    # updated clock as a count, and the first chain's clock is still negative.
    counted = shortened_quorum(; common=:steps, between_when=:late, between=Repeat(:clock, SetValue(:late, false)))
    chains(flags) = [MethodState(counted.method.graph; clock, steps=1, late, verdict=[0.0, NaN, NaN, NaN])
        for (clock, late) in zip((-2, 0), flags)]
    pair = chains((false, true))
    advance!(quorum_state(pair, counted), 1)
    @test read!.(pair, :clock) == [-1, 1] && !any(read!.(pair, :late))
    @test_throws "repeat count must be" advance!(quorum_state(chains((true, false)), counted), 1)

    with_step(q, between) = QuorumMethod(q.method, q.admission; q.summary, q.verdict, q.phases, q.statuses,
        q.between_when, between)
    # No instruction reads this cache. The step writes it after invalidating it.
    following = Symbol("#following")
    writing = with_step(copying_quorum(), Sequence(SetValue(:clock, 4), SetValue(following, 99)))
    pair = [counted_chain(writing; clock, steps=1) for clock in (1, 2)]
    advance!(quorum_state(pair, writing), 1)
    @test read!.(pair, :clock) == [2, 4]
    @test [s.valid[s.graph.index[following]] for s in pair] == [false, true]
    @test read!.(pair, following) == [3, 99]

    moving = moving_quorum()
    reset = with_step(moving, Sequence(moving.between, SetValue(:by, 0.0)))
    together = moving_quorum(; common=:steps, GATHERING...)
    texts = (; short_step=jax_source(short), independent=jax_source(moving; float_type=Float32),
        together=jax_source(together), together_checked=jax_source(together; runtime_checks=:checkify),
        copying=jax_source(copying_quorum()), writing=jax_source(writing), reset_by=jax_source(reset; float_type=Float32),
        clock_count=jax_source(counted), clock_count_checked=jax_source(counted; runtime_checks=:checkify))
    @test occursin("BINDINGS = (\"shift\",)", texts.together)
    @test occursin("rkm_checks.lanes(lambda s: _after_round(_with_common(s, common)))", texts.together_checked)
    @test occursin("def _copy_fields(", texts.copying)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted modules"
    else
        mktempdir() do dir
            for (name, text) in pairs(texts)
                write(joinpath(dir, "$name.py"), text)
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "quorum_stateful.py")) $dir`; stdout, stderr))
        end
    end
end
