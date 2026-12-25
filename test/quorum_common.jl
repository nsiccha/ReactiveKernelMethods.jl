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
