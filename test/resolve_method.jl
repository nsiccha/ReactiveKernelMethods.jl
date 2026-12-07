module ResolverTests

using Test, Random, ReactiveKernelMethods
using ReactiveKernels: @kernel
const R = ReactiveKernelMethods

binding(name, f) = BlackBoxKernel(name; native=NativeBinding(f), jax=JAXBinding("fixture", String(name)))
function traced(log, name, f)
    binding(name, (args...) -> begin
        push!(log, (name, args))
        f(args...)
    end)
end

# Construct the exact signature in one publication, including a valid child
# whose parent is invalid. Compare call order and arguments as well as values.
function differential(m, inputs, outputs, log)
    names, args = keys(inputs), values(inputs)
    empty!(log)
    program = resolve_method(m; valid=names, outputs)
    @test isempty(log)
    state = MethodState(m.graph, Any[nothing for _ in m.graph.quantities], falses(length(m.graph.quantities)))
    assign!(state, names, args)
    run!(state, m)
    expected = map(n -> read!(state, n), outputs)
    trace = copy(log)
    empty!(log)
    @test isequal(run_resolved(program, args...), expected)
    @test isequal(log, trace)
    program
end

@testset "ordered reads, entry overrides and guarded effects" begin
    log = []
    g = MethodGraph([Quantity(:x), Quantity(:guard), Quantity(:guard2), Quantity(:draw),
        Quantity(:a, (:x,), traced(log, :a, x -> x + 1)),
        Quantity(:b, (:a,), traced(log, :b, x -> 2x)),
        Quantity(:root, (:x,), traced(log, :sqrt, sqrt)),
        Quantity(:memo, (), traced(log, :memo, () -> length(log)))])
    take = traced(log, :draw, () -> length(log))
    for first in (false, true), last in (false, true)
        inputs = (b=99, x=-1, guard=first, draw=0, guard2=last)
        m = MethodSpec(g, Sequence(Choose(:guard, Materialize(:memo), Sequence()),
            Transition(:draw, take, ()), Choose(:guard2, Materialize(:memo), Sequence())))
        differential(m, inputs, (:draw, :memo, :b, :a, :b), log)
        @test [n for (n, _) in log][1:2] == (first ? [:memo, :draw] : [:draw, :memo])
    end
    m = MethodSpec(g, Sequence(Choose(:guard, Materialize(:root), Sequence()),
        Choose(:guard2, Materialize(:root), Sequence())))
    p = differential(m, (guard=false, x=-1, draw=0, guard2=false), (), log)
    @test isempty(log)
    @test_throws DomainError run_resolved(p, false, -1, 0, true)

    m = MethodSpec(g, Sequence(Materialize(:a), SetValue(:x, 5),
        Publish((:b, :x), (:draw, :a)), Materialize(:a)))
    differential(m, (guard=true, x=1, draw=45, guard2=true), (:b, :a, :b), log)
    @test_throws ArgumentError resolve_method(m; valid=(:guard, :draw), outputs=())
    @test_throws ArgumentError resolve_method(m; valid=(:guard, :guard2, :draw, :x, :x), outputs=())
    @test_throws ArgumentError resolve_method(m; valid=(:guard, :guard2, :draw, :x), outputs=(:absent,))
end

@testset "bound snapshot, index publication, peeled entry and zero-trip exit" begin
    log = []
    g = MethodGraph([Quantity(:n), Quantity(:i), Quantity(:result), Quantity(:x),
        Quantity(:index2, (:i,), traced(log, :index2, x -> 2x)),
        Quantity(:cached, (:x,), traced(log, :cached, x -> x + 1))])
    record = traced(log, :record, (a, i) -> a + i)
    m = MethodSpec(g, Repeat(:n, Sequence(Transition(:result, record, (:cached, :index2)),
        SetValue(:x, 5), SetValue(:n, 0)); index=:i))
    for n in (0, 1, 3)
        p = differential(m, (x=1, i=-5, n=n, cached=99, index2=-999, result=0),
            (:result, :index2, :cached, :i, :n), log)
        loop = only(p.body.instructions)
        @test loop isa R.ResolvedPeelRepeat
        @test Set(loop.merged) == Set((:result, :index2, :cached, :i, :n))
        @test_throws ArgumentError run_resolved(p, 1, -5, -1, 99, -999, 0)
    end

    # The loop is uniform, but a value demanded afterwards is valid only on
    # the zero edge. Do not discard its override or evaluate it speculatively.
    m = MethodSpec(g, Repeat(:n, SetValue(:x, 5)))
    for n in (0, 1, 5)
        differential(m, (x=1, i=0, n=n, result=0, cached=99), (:cached,), log)
        @test length(log) == (n > 0)
    end
end

@testset "pre-test loop and live test witnesses" begin
    log = []
    g = MethodGraph([Quantity(:n), Quantity(:prev), Quantity(:dead),
        Quantity(:witness, (:n,), traced(log, :witness, identity)),
        Quantity(:go, (:witness,), traced(log, :predicate, x -> x > 0)),
        Quantity(:prior, (:n,), traced(log, :prior, x -> x+1))])
    m = MethodSpec(g, While(:go, Sequence(Assign(:prev, :witness), SetValue(:dead, 99),
        Transition(:n, traced(log, :step, x -> x-1), (:n,)))))
    for n in (0, 1, 4)
        p = differential(m, (n=n, prev=-1, dead=0), (:prev, :witness, :go), log)
        loop = only(p.body.instructions)
        @test loop isa R.ResolvedWhile
        @test Set(loop.carried) == Set((:go, :witness, :prev, :n))
        @test [only(args) for (name, args) in log if name == :witness] == collect(n:-1:0)
    end

    # A test function used on the backedge must receive its modified input
    # even when the body blindly overwrites it and the caller never reads it.
    m = MethodSpec(g, While(:go, SetValue(:n, 0)))
    p = differential(m, (n=5, prev=-1, dead=0), (:go,), log)
    @test :n in only(p.body.instructions).carried

    m = MethodSpec(g, While(:go, Sequence(Assign(:prev, :prior),
        Transition(:n, traced(log, :step, x -> x-1), (:n,)))))
    for n in (0, 1, 3)
        differential(m, (n=n, prev=-1, dead=0, prior=91), (:prior, :prev), log)
    end
end

@testset "parallel snapshots and joint value/gradient" begin
    log = []
    g = MethodGraph([Quantity(:q), Quantity(:other), Quantity(:n), Quantity(:pair, (:q,),
        traced(log, :target, q -> (sum(q), 2q))),
        Quantity(:value, (:pair,), traced(log, :value, first)),
        Quantity(:gradient, (:pair,), traced(log, :gradient, last))])
    move = traced(log, :move, (q, grad) -> q + grad)
    m = MethodSpec(g, Repeat(:n, Sequence(Publish((:q, :other, :gradient), (:other, :q, :gradient)),
        Transition(:q, move, (:q, :gradient)), Materialize(:gradient), Materialize(:value))))
    for n in (0, 1, 3)
        input = (q=[1, 2], gradient=[5, 6], n=n, other=[2, 4])
        differential(m, input, (:value, :q, :gradient, :other), log)
        @test count(t -> t[1] == :target, log) == max(1, n)
        @test input.q == [1, 2] && input.other == [2, 4]
    end
end

@kernel double_value(x) = begin
    result = x + x
end

@testset "a pure recipe after conditional updates in a loop" begin
    log = []
    pure = PureKernel(double_value; have=(:x,), want=:result)
    graph = MethodGraph([Quantity(:n), Quantity(:x), Quantity(:change), Quantity(:saved),
        Quantity(:twice, (:x,), pure), Quantity(:go, (:n,), traced(log, :positive, n -> n > 0))])
    updates = While(:go, Sequence(Choose(:change, SetValue(:x, 3), Sequence()),
        Transition(:n, traced(log, :decrement, n -> n - 1), (:n,))))
    method = MethodSpec(graph, Sequence(Materialize(:twice), updates))
    for count in (0, 1, 3), change in (false, true)
        differential(method, (; n=count, x=2, change, saved=91), (:twice,), log)
    end

    # Recomputing an authoritative override would silently turn 91 into 4
    # on a path that never invalidates it. A resolver that specializes this
    # loop further may accept it, but must preserve the authoritative value.
    for (body, given) in ((updates, (; twice=91)),
            (Sequence(Assign(:twice, :saved), updates), (;)))
        overriding = MethodSpec(graph, body)
        inputs = (; n=3, x=2, change=false, saved=91, given...)
        result = try
            program = resolve_method(overriding; valid=keys(inputs), outputs=(:twice,))
            only(run_resolved(program, values(inputs)...))
        catch err
            @test err isa ArgumentError && occursin("validity of twice", sprint(showerror, err))
            continue
        end
        @test result == 91
    end
end

@testset "random small reactive programs" begin
    rng = Xoshiro(0x726573)
    log = []
    g = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:left), Quantity(:right),
        Quantity(:a, (:x,), traced(log, :a, x -> x+1)),
        Quantity(:b, (:y, :a), traced(log, :b, +))])
    names = [:x, :y, :a, :b]
    function instruction(depth)
        kind = rand(rng, 1:(depth > 0 ? 6 : 4))
        kind == 1 && return SetValue(rand(rng, names), rand(rng, -5:5))
        kind == 2 && return Materialize(rand(rng, names))
        kind == 3 && return Assign(rand(rng, names), rand(rng, names))
        kind == 4 && return Publish((:x, :a), (rand(rng, names), rand(rng, names)))
        kind == 5 && return Choose(rand(rng, (:left, :right)), instruction(depth-1), instruction(depth-1))
        Sequence(instruction(depth-1), instruction(depth-1))
    end
    for _ in 1:100
        m = MethodSpec(g, Sequence((instruction(2) for _ in 1:5)...))
        outputs = Tuple(rand(rng, names, 3))
        for l in (false, true), r in (false, true)
            differential(m, (x=1, y=-1, left=l, right=r, b=99), outputs, log)
        end
    end
end

@kernel always_true() = begin
    ok = true
end

@testset "constant Choose folding and cascade dead-publish elimination" begin
    log = []
    const_true = PureKernel(always_true; have=(), want=:ok)
    g = MethodGraph([Quantity(:x), Quantity(:s1), Quantity(:s2), Quantity(:n),
        Quantity(:ok, (), const_true),
        Quantity(:go, (:n,), traced(log, :go, n -> n > 0)),
        Quantity(:dec, (:n,), traced(log, :dec, n -> n - 1)),
        Quantity(:bad, (), traced(log, :bad, () -> error("dead arm evaluated")))])

    m = MethodSpec(g, Sequence(
        Assign(:s1, :x),
        Choose(:ok, Assign(:x, :n), Materialize(:bad)),
        While(:go, Sequence(Assign(:s2, :s1), Assign(:n, :dec)))))
    p = differential(m, (x=7, s1=0, s2=0, n=3), (:x, :n), log)
    # Neither the constant-true Choose nor the cascaded dead copies (s2 <- s1 <- x) remain.
    @test !any(i -> i isa R.ResolvedIf || i isa R.ResolvedCompute, p.body.instructions)
    w = only(filter(i -> i isa R.ResolvedWhile, p.body.instructions))
    @test :s1 ∉ w.carried && :s2 ∉ w.carried

    # An explicit entry override of `ok` in `valid` is authoritative and must NOT fold away `no`.
    m_override = MethodSpec(g, Choose(:ok, SetValue(:x, 1), SetValue(:x, 2)))
    p_override = resolve_method(m_override; valid=(:x, :s1, :s2, :n, :ok), outputs=(:x,))
    @test run_resolved(p_override, 0, 0, 0, 0, false) == (2,)
    @test run_resolved(p_override, 0, 0, 0, 0, true) == (1,)
end

end
