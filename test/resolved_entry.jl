@testset "specializing a populated method state" begin
    calls = Ref(0)
    twice(x) = (calls[] += 1; 2x)
    kernel = BlackBoxKernel(:twice; native=NativeBinding(twice), jax=JAXBinding("fixture", "twice"))
    graph = MethodGraph([Quantity(:x), Quantity(:a, (:x,), kernel), Quantity(:b, (:x,), kernel)])
    method = MethodSpec(graph, Sequence())
    state = MethodState(graph; x=2, a=99)
    program = ReactiveKernelMethods.resolve_method(method, state; outputs=(:a, :b))
    @test program.inputs == (:x, :a)
    @test resolved_inputs(program, state) == (2, 99)
    @test calls[] == 0
    @test run_resolved(program, resolved_inputs(program, state)...) == (99, 4)
    @test calls[] == 1
    @test !isvalid(state, :b)
    assign!(state, :b, -1)
    @test_throws ArgumentError resolved_inputs(program, state)
    assign!(state, :x, 3)
    @test_throws ArgumentError resolved_inputs(program, state)
    assign!(state, :b, -1) # Same number of valid slots, different names.
    @test_throws ArgumentError resolved_inputs(program, state)
    other = MethodState(MethodGraph(graph.quantities); x=3, a=99)
    @test_throws ArgumentError resolved_inputs(program, other)
    @test_throws ArgumentError ReactiveKernelMethods.resolve_method(method, other; outputs=(:x,))
end

@testset "typed entry templates" begin
    v = [2.0, 1.0]
    template = (; z=3, position=v, logdensity=-2.5)
    q = reverse(v)
    args = resolved_inputs(template, (; logdensity=4.0, position=q))
    @test args === (3, q, 4.0)
    @test resolved_inputs(template, (;)) === (3, v, -2.5)
    @test_throws ArgumentError resolved_inputs(template, (; missing=1))
end
