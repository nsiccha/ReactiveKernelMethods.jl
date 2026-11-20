@testset "one method definition" begin
    @kernel add(x::Float64, increment::Float64) = begin
        y = x + increment
    end
    add_kernel = PureKernel(add; have=(:x, :increment), want=:y)
    graph = MethodGraph([
        Quantity(:x), Quantity(:increment), Quantity(:count), Quantity(:keep),
        Quantity(:next, (:x, :increment), add_kernel),
    ])
    method = MethodSpec(graph, Repeat(:count, Assign(:x, :next)))
    state = MethodState(graph; x=1.0, increment=2.0, count=4, keep=[10.0])
    run!(state, method)
    @test read!(state, :x) == 9
    @test read!(state, :keep) == [10.0]
    @test !isvalid(state, :next)
    assign!(state, :count, 0)
    run!(state, method)
    @test read!(state, :x) == 9
    assign!(state, :count, -1)
    @test_throws ArgumentError run!(state, method)
    source = jax_source(method)
    @test occursin("def run(state):", source)
    @test occursin("state, count = _read_count(state)", source)
    @test !occursin("_instruction_", source)
    mkpath(joinpath(@__DIR__, "generated"))
    write(joinpath(@__DIR__, "generated", "method_fixture.py"), source)
end

@testset "while reads the condition through the reactive state" begin
    binary(name, native, jax) = BlackBoxKernel(name; native=NativeBinding(native),
        jax=JAXBinding("jax.numpy", jax))
    graph = MethodGraph([
        Quantity(:i), Quantity(:limit), Quantity(:one),
        Quantity(:running, (:i, :limit), binary(:less, <, "less")),
        Quantity(:next, (:i, :one), binary(:add, +, "add")),
    ])
    method = MethodSpec(graph, While(:running, Assign(:i, :next)))
    for initial in (0, 3, 5)
        state = MethodState(graph; i=initial, limit=3, one=1)
        run!(state, method)
        @test read!(state, :i) == max(initial, 3)
        @test isvalid(state, :running)
        @test !read!(state, :running)
        @test !isvalid(state, :next)
    end
    @test_throws ArgumentError MethodSpec(graph, While(:absent, Sequence()))
end
