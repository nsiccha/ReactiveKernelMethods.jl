function dense_fixture()
    init = BlackBoxKernel(:sampler_init;
        native=NativeBinding((k, q, c, n, s, m) -> (copy(q), s, copy(m))),
        jax=JAXBinding("rkm_blackjax", "sampler_init"))
    step = BlackBoxKernel(:sampler_step; native=NativeBinding(function(k, state, c, adapting, at_end)
        q = state[1] .+ 0.01 .* [sin(k), cos(k)]
        s = adapting && at_end ? 1.0 / k : state[2]
        m = adapting && at_end ? [Float64(k) 0.2; 0.2 Float64(k + 1)] : state[3]
        (k + 1, (q, s, m), q, -q, -sum(abs2, q) / 2, false)
    end), jax=JAXBinding("rkm_blackjax", "sampler_step"))
    tuning = BlackBoxKernel(:sampler_tuning; native=NativeBinding(s -> (s[2], s[3])),
        jax=JAXBinding("rkm_blackjax", "sampler_tuning"))
    (; sampler_init=init, sampler_step=step, sampler_tuning=tuning)
end

@kernel sync_cached(x) = begin
    y = 2 .* x
    next_x = x .+ 1
    return y, next_x
end
@kernel sync_derived(x::Float64) = begin
    y = 2x
end

@testset "synchronization publishes dependent caches together" begin
    derived = PureKernel(sync_derived; have=(:x,), want=:y)
    sync = PureKernel(sync_cached; have=(:x,), want=(:y, :next_x), types=(x=Vector{Float64},))
    graph = MethodGraph([Quantity(:x), Quantity(:y, (:x,), derived), Quantity(:ready),
        Quantity(:summary), Quantity(:verdict)])
    method = QuorumMethod(MethodSpec(graph, Sequence()), ReactiveKernelMethods._centering_admission(Float64);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES,
        synchronize=Transition((:y, :x), sync, (:x,)), synchronize_when=:ready)
    states = [MethodState(graph; x=Float64(i), ready=true,
        summary=[4., 1, 0, 0, 0, 1], verdict=[0., NaN, NaN, NaN]) for i in 1:2]
    ReactiveKernelMethods._synchronize!(states, method)
    @test all(s -> isvalid(s, :y), states)
    @test read!.(states, :x) == [2., 3.]
    @test read!.(states, :y) == [2., 4.]
    write(joinpath(@__DIR__, "generated", "synchronized.py"), jax_source(method))
end

@testset "fixed dense sharing is within one fit and keeps every chain" begin
    method = fixed_shared_method(; dense_fixture()...)
    states = [fixed_state(method; key=k, sampling_key=100+i, model_position=[0.1, 0.2],
        warmup=7, segment_draws=3, n_draws=5) for (i,k) in enumerate((1,21))]
    carry = quorum_state(states, method)
    advance!(carry, 2)
    @test all(s -> read!(s, :warmup_index) == 6, states)
    @test !carry.finished
    advance!(carry, 1)
    @test all(s -> read!(s, :phase) == 3, states)
    for state in states
        @test read!(state, :step_size) == 1 / 27
        @test read!(state, :inverse_mass) == [17.0 0.2; 0.2 18.0]
    end
    advance!(carry)
    @test status.(states) == ["admitted", "admitted"]
    @test [read!(s, :key) for s in states] == [106,107]
    @test all(s -> read!(s, :draw_index) == 5, states)
    @test all(s -> read!(s, :transitions) == 12, states)
    @test all(s -> read!(s, :trace_count) == 2, states)
    @test all(s -> read!(s, :inverse_mass) == [17.0 0.2; 0.2 18.0], states)
    write(joinpath(@__DIR__, "generated", "fixed_shared.py"), jax_source(method))
    single = fixed_state(method; key=41, sampling_key=201, model_position=[0.1,0.2],
        warmup=7, segment_draws=3, n_draws=0)
    run!(single, method)
    @test status(single) == "admitted"
    @test read!(single, :inverse_mass) == [47.0 0.2; 0.2 48.0]
    @test read!(single, :draw_index) == 0
    @test read!(single, :key) == 201
end
