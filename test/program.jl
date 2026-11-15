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
    mkpath(joinpath(@__DIR__, "generated"))
    write(joinpath(@__DIR__, "generated", "method_fixture.py"), source)
end
