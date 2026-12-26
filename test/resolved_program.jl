@testset "resolved instruction execution" begin
    R = ReactiveKernelMethods
    calls = Int[]
    kernel(name, f) = BlackBoxKernel(name; native=NativeBinding(f), jax=JAXBinding("fixture", String(name)))
    under = kernel(:under, (x, limit) -> (push!(calls, x); x < limit))
    advance = kernel(:advance, x -> (x + 1, x))
    graph = MethodGraph([
        Quantity(:x), Quantity(:limit), Quantity(:previous),
        Quantity(:running, (:x, :limit), under),
    ])
    test = R.ResolvedSequence(R.ResolvedCompute(:running))
    step = R.ResolvedSequence(R.ResolvedCall((:x, :previous), advance, (:x,)))
    loop = R.ResolvedWhile(test, :running, step, (:x, :previous, :running))
    program = R.ResolvedMethod(graph, (:x, :previous, :limit), (:running, :previous, :x), R.ResolvedSequence(loop))
    @test run_resolved(program, 1, -1, 3) == (false, 2, 3)
    @test calls == [1, 2, 3]
    empty!(calls)
    @test run_resolved(program, 3, -1, 2) == (false, -1, 3)
    @test calls == [3]
    @test_throws DimensionMismatch run_resolved(program, 3, -1)

    graph = MethodGraph(Quantity.([:x, :y, :count, :i, :take, :pair]))
    swap = R.ResolvedPublish((:x, :y), (:y, :x))
    branch = R.ResolvedIf(:take, R.ResolvedSequence(swap), R.ResolvedSequence(), (:x, :y))
    body = R.ResolvedSequence(branch, R.ResolvedConst(:count, 0))
    repeat = R.ResolvedRepeat(:count, :i, body, (:x, :y, :i, :count))
    pack = R.ResolvedCall((:pair,), kernel(:pack, tuple), (:x, :y))
    program = R.ResolvedMethod(graph, (:count, :x, :y, :take, :i), (:i, :pair, :count), R.ResolvedSequence(repeat, pack))
    x, y = [1], [2]
    for count in 0:3, take in (true, false)
        i, (first, second), count_out = run_resolved(program, count, x, y, take, -1)
        @test i == (count == 0 ? -1 : count)
        @test count_out == 0
        swapped = take && isodd(count)
        @test first === (swapped ? y : x)
        @test second === (swapped ? x : y)
    end
    @test_throws ArgumentError run_resolved(program, -1, x, y, true, 0)
    @test_throws ArgumentError run_resolved(program, 1.5, x, y, true, 0)

    phases = Tuple{Symbol,Int}[]
    visit(phase) = R.ResolvedCall((:x,), kernel(phase, i -> (push!(phases, (phase, i)); i)), (:i,))
    peeled = R.ResolvedPeelRepeat(:count, :i,
        R.ResolvedSequence(visit(:first), R.ResolvedConst(:count, 0)),
        R.ResolvedSequence(visit(:steady)), (:i, :x),
        R.ResolvedSequence(visit(:empty)), R.ResolvedSequence(visit(:finish)), (:i, :x, :count))
    program = R.ResolvedMethod(graph, (:count, :i), (:x, :count), R.ResolvedSequence(peeled))
    for (count, expected) in ((0, [(:empty, -1)]), (1, [(:first, 1), (:finish, 1)]),
                              (3, [(:first, 1), (:steady, 2), (:steady, 3), (:finish, 3)]))
        empty!(phases)
        @test run_resolved(program, count, -1) == (last(expected)[2], 0)
        @test phases == expected
    end
    @test_throws ArgumentError run_resolved(program, -1, 0)
end

@testset "the resolved interpreter keeps its own copy of the arrays a black box returns" begin
    R = ReactiveKernelMethods
    buffer = zeros(2)
    # The box fills and returns one array at every call.
    double = BlackBoxKernel(:double; native=NativeBinding(x -> (buffer .= 2 .* x; buffer)))
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:called), Quantity(:computed, (:y,), double)])
    # A call that the program states, and the declared kernel of a quantity.
    body = R.ResolvedSequence(R.ResolvedCall((:called,), double, (:x,)), R.ResolvedCompute(:computed))
    program = R.ResolvedMethod(graph, (:x, :y), (:called, :computed), body)
    called, computed = run_resolved(program, [1.0, 2.0], [10.0, 20.0])
    @test called == [2, 4] && computed == [20, 40]
    @test called !== buffer && computed !== buffer
    # Another run leaves what the first returned.
    run_resolved(program, [5.0, 5.0], [5.0, 5.0])
    @test called == [2, 4] && computed == [20, 40]
end
