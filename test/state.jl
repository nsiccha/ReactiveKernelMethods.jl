@testset "reactive method quantities" begin
    @kernel shift(x, c) = begin
        shifted = x + c
    end
    counts = Dict(:frame => 0, :metric => 0, :step => 0)
    counter(name, f) = BlackBoxKernel(name;
        native=NativeBinding((args...) -> begin
            counts[name] += 1
            f(args...)
        end), jax=JAXBinding("fixture", String(name)))
    graph = MethodGraph([
        Quantity(:control), Quantity(:position), Quantity(:draws),
        Quantity(:frame, (:position, :control), counter(:frame, +)),
        Quantity(:metric, (:frame,), counter(:metric, x -> x * 2)),
        Quantity(:step, (:metric,), counter(:step, sqrt)),
        Quantity(:pure, (:position, :control), PureKernel(shift; have=(:x, :c), want=:shifted)),
    ])
    draws = [3.0, 4.0]
    state = MethodState(graph; control=0.0, position=2.0, draws)
    @test read!(state, :step) == 2
    @test read!(state, :step) == 2
    @test counts == Dict(:frame => 1, :metric => 1, :step => 1)
    @test read!(state, :pure) == 2
    assign!(state, :control, 1.0)
    @test all(!isvalid(state, n) for n in (:frame, :metric, :step, :pure))
    @test isvalid(state, :draws)
    @test read!(state, :draws) === draws
    @test read!(state, :step) == sqrt(6)
    @test read!(state, :pure) == 3
    @test draws == [3, 4]
    assign!(state, :metric, 100.0)
    @test read!(state, :step) == 10
    assign!(state, :control, 2.0)
    @test read!(state, :step) == sqrt(8)
    @test counts == Dict(:frame => 3, :metric => 3, :step => 4)
    @test Set(invalidated_by(graph, :control)) == Set((:frame, :metric, :step, :pure))
    @test isempty(invalidated_by(graph, :draws))
    @test_throws ArgumentError MethodGraph([Quantity(:x), Quantity(:x)])
    @test_throws ArgumentError MethodGraph([Quantity(:x, (:missing,), counter(:frame, identity))])
    @test_throws ArgumentError MethodGraph([
        Quantity(:a, (:b,), counter(:frame, identity)),
        Quantity(:b, (:a,), counter(:frame, identity))])
    @test_throws ArgumentError MethodState(graph; control=0.0)
    @test_throws ArgumentError JAXBinding("bad;module", "run")
end
