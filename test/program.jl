import ReactiveKernelsJAX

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
    # jax_parity.py can run on a fresh checkout. Check its input before replacing it.
    fixture = joinpath(@__DIR__, "generated", "method_fixture.py")
    @test isfile(fixture) && read(fixture, String) == source
    write(fixture, source)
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

@testset "a call that throws leaves the state as it was" begin
    calls, fail_at = Ref(0), Ref(0)
    step = BlackBoxKernel(:step; native=NativeBinding(x -> begin
        calls[] += 1
        calls[] == fail_at[] && error("fails once")
        x + 1
    end))
    broken = BlackBoxKernel(:broken; native=NativeBinding(x -> error("always fails")))
    interrupted = BlackBoxKernel(:interrupted; native=NativeBinding(x -> throw(InterruptException())))
    graph = MethodGraph([Quantity(:x), Quantity(:count), Quantity(:next, (:x,), step),
        Quantity(:broken, (:x,), broken), Quantity(:interrupted, (:x,), interrupted)])
    method = MethodSpec(graph, Repeat(:count, Assign(:x, :next)))
    state = MethodState(graph; x=1, count=4)
    # The third of four steps fails: two steps have been written by then.
    fail_at[] = 3
    @test_throws ErrorException run!(state, method)
    @test calls[] == 3
    @test read!(state, :x) == 1
    @test !isvalid(state, :next)
    # The same call again goes on from the start, as a state that met no error does.
    run!(state, method)
    @test read!(state, :x) == 5
    # What is current is put back as well, in both directions. Here `next` is current before the call. The
    # call writes `x`, after which `next` is not current, and fails where it computes `next` again.
    written = MethodSpec(graph, Sequence(Assign(:x, :next), Assign(:x, :next)))
    fresh = MethodState(graph; x=1, count=0)
    calls[], fail_at[] = 0, 2
    @test read!(fresh, :next) == 2 && calls[] == 1
    @test_throws ErrorException run!(fresh, written)
    @test read!(fresh, :x) == 1 && isvalid(fresh, :next)
    # The value is the one of before the call, read without another call of the step.
    @test read!(fresh, :next) == 2 && calls[] == 2
    # And here `next` is not current before the call. The call computes it and fails at the name after it,
    # while `next` is current. Afterwards `next` is not current, as before the call.
    computed = MethodSpec(graph, Sequence(Materialize(:next), Materialize(:broken)))
    fresh = MethodState(graph; x=1, count=0)
    calls[], fail_at[] = 0, 0
    @test_throws ErrorException run!(fresh, computed)
    @test calls[] == 1 && !isvalid(fresh, :next) && !isvalid(fresh, :broken)
    # An interrupt is put back as an error is.
    halted = MethodSpec(graph, Sequence(Assign(:x, :next), Materialize(:interrupted)))
    @test_throws InterruptException run!(fresh, halted)
    @test read!(fresh, :x) == 1 && !isvalid(fresh, :next)
end

@testset "a state keeps its own copy of the arrays a black box returns" begin
    buffer = zeros(2)
    double = BlackBoxKernel(:double; native=NativeBinding(x -> (buffer .= 2 .* x; buffer)))
    joint = BlackBoxKernel(:joint; native=NativeBinding(x -> (buffer .= .-x; (sum(x), buffer))))
    graph = MethodGraph([Quantity(:x), Quantity(:kept), Quantity(:total), Quantity(:negative),
        Quantity(:y, (:x,), double)])
    state = MethodState(graph; x=[1.0, 2.0], kept=nothing, total=0.0, negative=nothing)
    # The box fills and returns one array at every call. What the state read first stays what it was.
    first_result = read!(state, :y)
    @test first_result == [2, 4] && first_result !== buffer
    assign!(state, :kept, first_result)
    assign!(state, :x, [10.0, 20.0])
    @test read!(state, :y) == [20, 40]
    @test read!(state, :kept) == [2, 4]
    # The results of a transition, a tuple of a number and an array.
    run!(state, MethodSpec(graph, Transition((:total, :negative), joint, (:x,))))
    negative = read!(state, :negative)
    @test read!(state, :total) == 30 && negative == [-10, -20] && negative !== buffer
    buffer .= 0
    @test read!(state, :negative) == [-10, -20] && read!(state, :kept) == [2, 4]
    # The arrays that the caller gave are kept as they are.
    x = read!(state, :x)
    assign!(state, :x, x)
    @test read!(state, :x) === x
    # A named tuple of results, and the factors of a `Cholesky`: each array is the state's own.
    LA = ReactiveKernelMethods.LinearAlgebra
    square = zeros(2, 2)
    record = BlackBoxKernel(:record; native=NativeBinding(x -> (buffer .= x; (; total=sum(x), filled=buffer))))
    factor = BlackBoxKernel(:factor; native=NativeBinding(x -> (square .= LA.Diagonal(x); LA.Cholesky(square, 'U', 0))))
    # A black box that hands back the array it was given: the state holds that array already, and no copy is made.
    same = BlackBoxKernel(:same; native=NativeBinding((x, changed) -> changed ? 2 .* x : x))
    graph = MethodGraph([Quantity(:x), Quantity(:changed), Quantity(:record, (:x,), record),
        Quantity(:factor, (:x,), factor), Quantity(:same, (:x, :changed), same)])
    state = MethodState(graph; x=[3.0, 4.0], changed=false)
    kept, factors = read!(state, :record), read!(state, :factor)
    @test kept == (; total=7.0, filled=[3.0, 4.0]) && kept.filled !== buffer
    @test factors isa LA.Cholesky && factors.factors == [3.0 0.0; 0.0 4.0] && factors.factors !== square
    buffer .= 0
    square .= 0
    @test read!(state, :record).filled == [3.0, 4.0] && read!(state, :factor).factors == [3.0 0.0; 0.0 4.0]
    @test read!(state, :same) === read!(state, :x)
    assign!(state, :changed, true)
    @test read!(state, :same) == [6.0, 8.0]
end
