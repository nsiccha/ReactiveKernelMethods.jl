import ReactiveKernelsJAX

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
        summary=[4., 1, 0, 0, 0, 1, 0, NaN, NaN], verdict=[0., NaN, NaN, NaN]) for i in 1:2]
    ReactiveKernelMethods._synchronize!(states, method)
    @test all(s -> isvalid(s, :y), states)
    @test read!.(states, :x) == [2., 3.]
    @test read!.(states, :y) == [2., 4.]
    source = jax_source(method)
    # jax_parity.py can run on a fresh checkout. Check its input before replacing it.
    fixture = joinpath(@__DIR__, "generated", "synchronized.py")
    @test isfile(fixture) && read(fixture, String) == source
    write(fixture, source)
end
