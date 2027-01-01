module ResolverTests

using Test, Random, ReactiveKernelMethods
using ReactiveKernels: @kernel, prepare
const R = ReactiveKernelMethods

binding(name, f) = BlackBoxKernel(name; native=NativeBinding(f), jax=JAXBinding("fixture", String(name)))
function traced(log, name, f)
    binding(name, (args...) -> begin
        push!(log, (name, args))
        f(args...)
    end)
end

# The calls of a run with their arguments, without their order.
unordered_calls(log) = sort!(map(repr, log))

# A pure kernel that writes each evaluation to `log`, as `traced` does for a
# black box. `differential` then also holds a scheduled program to the number
# of evaluations the method makes.
traced_pure(log, name, kernel) = R.PureKernel(kernel.spec, (args...) -> begin
        push!(log, (name, args))
        kernel.prepared(args...)
    end, kernel.have, kernel.want, kernel.types)

# Construct the exact signature in one publication, including a valid child
# whose parent is invalid. A scheduled program makes the calls of the method
# with the same arguments, in an order of its own: compare values, and the
# calls as a collection.
#
# `program` takes a program scheduled before. `evaluated` is the log of a
# `traced_pure` kernel: the program may evaluate it `more` times more than the
# method does, and no more. `statements` names kernels that only statements
# call: the program makes their calls in the order of the method.
function differential(m, inputs, outputs, log; program=nothing, evaluated=nothing, more=0, statements=())
    names, args = keys(inputs), values(inputs)
    empty!(log)
    isnothing(program) && (program = resolve_method(m; valid=names, outputs))
    @test isempty(log)
    isnothing(evaluated) || empty!(evaluated)
    state = MethodState(m.graph, Any[nothing for _ in m.graph.quantities], falses(length(m.graph.quantities)))
    assign!(state, names, args)
    run!(state, m)
    expected = map(n -> read!(state, n), outputs)
    trace = copy(log)
    by_method = isnothing(evaluated) ? 0 : length(evaluated)
    empty!(log)
    @test isequal(run_resolved(program, args...), expected)
    @test unordered_calls(log) == unordered_calls(trace)
    isempty(statements) || @test filter(call -> first(call) in statements, log) == filter(call -> first(call) in statements, trace)
    isnothing(evaluated) || @test length(evaluated) - by_method <= by_method + more
    program
end

# The quantities that the strict check reports as computed where they are current.
strict_faults(program) = try
    check_program(program; strict=true)
    Symbol[]
catch err
    err isa ProgramCheckError || rethrow()
    [q.quantity for q in err.problems if q.rule === :computes_current]
end

@testset "reads on every path, entry overrides and guarded effects" begin
    log = []
    g = MethodGraph([Quantity(:x), Quantity(:guard), Quantity(:guard2), Quantity(:draw),
        Quantity(:a, (:x,), traced(log, :a, x -> x + 1)),
        Quantity(:b, (:a,), traced(log, :b, x -> 2x)),
        Quantity(:root, (:x,), traced(log, :sqrt, sqrt)),
        Quantity(:memo, (), traced(log, :memo, () -> 7))])
    take = traced(log, :draw, () -> 3)
    for early in (false, true), late in (false, true)
        inputs = (b=99, x=-1, guard=early, draw=0, guard2=late)
        m = MethodSpec(g, Sequence(Choose(:guard, Materialize(:memo), Sequence()),
            Transition(:draw, take, ()), Choose(:guard2, Materialize(:memo), Sequence())))
        p = differential(m, inputs, (:draw, :memo, :b, :a, :b), log)
        @test count(==(:memo), first.(log)) == 1 && count(==(:draw), first.(log)) == 1
        # The outputs read `memo` on every path. It is computed once, ahead of
        # the branches, and neither branch nor a copy of the draw remains.
        @test !any(i -> i isa R.ResolvedIf, p.body.instructions)
        @test [s.kernel for s in resolved_kernel_sites(p)] == [:memo, :draw, :a]
    end
    m = MethodSpec(g, Sequence(Choose(:guard, Materialize(:root), Sequence()),
        Choose(:guard2, Materialize(:root), Sequence())))
    p = differential(m, (guard=false, x=-1, draw=0, guard2=false), (), log)
    @test isempty(log)
    @test_throws DomainError run_resolved(p, false, -1, 0, true)

    m = MethodSpec(g, Sequence(Materialize(:a), SetValue(:x, 5),
        Publish((:b, :x), (:draw, :a)), Materialize(:a)))
    differential(m, (guard=true, x=1, draw=45, guard2=true), (:b, :a, :b), log)
    # No entry value for `x`, which the first step reads through `a`. (`guard2`
    # has none either, and nothing reads it.)
    @test_throws "source x is read before it is assigned" resolve_method(m; valid=(:guard, :draw), outputs=())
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
    # `cached` comes in with a value of its own, and every round reads it and
    # then writes `x`. Nothing reads it after the loop: the first round, which
    # reads the value that came in, stands apart from the rounds that compute it.
    for n in (0, 1, 3)
        p = differential(m, (x=1, i=-5, n=n, cached=99, index2=-999, result=0),
            (:result, :index2, :i, :n), log)
        loop = only(p.body.instructions)
        @test loop isa R.ResolvedPeelRepeat
        @test Set(loop.merged) == Set((:result, :index2, :i, :n))
        @test count(t -> first(t) === :cached, log) == max(n - 1, 0)
        @test_throws ArgumentError run_resolved(p, 1, -5, -1, 99, -999, 0)
    end
    # With `cached` read after the loop, every path from the loop's head reads
    # it first: it is computed at the end of a round, and the loop is one loop.
    # The value that came in still serves the first round, and a call without a
    # round returns it.
    for n in (0, 1, 3)
        p = differential(m, (x=1, i=-5, n=n, cached=99, index2=-999, result=0),
            (:result, :index2, :cached, :i, :n), log)
        @test only(p.body.instructions) isa R.ResolvedRepeat
        @test count(t -> first(t) === :cached, log) == n
        @test run_resolved(p, 1, -5, n, 99, -999, 0)[3] == (n == 0 ? 99 : 6)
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
            @test err isa ArgumentError && occursin("the equation `result = x + x`", sprint(showerror, err))
            continue
        end
        @test result == 91
    end
end

@testset "a quantity that every path reads is computed once, ahead of the branches" begin
    # Each of `k` branches computes one term of a sum on one arm only, and the
    # sum is read after them. Every path computes every term, so each has one
    # place in the program. A copy of all that follows in both arms of every
    # branch held 5, 14, 34, 78, 174, 382 instructions for `k` up to 6.
    for k in 1:12
        log = []
        conditions, terms = [Symbol(:c, j) for j in 1:k], [Symbol(:a, j) for j in 1:k]
        g = MethodGraph([Quantity(:x), Quantity.(conditions)...,
            (Quantity(a, (:x,), traced(log, a, x -> x + j)) for (j, a) in enumerate(terms))...,
            Quantity(:b, terms, traced(log, :sum, +))])
        m = MethodSpec(g, Sequence((Choose(c, Materialize(a), Sequence()) for (c, a) in zip(conditions, terms))...,
            Materialize(:b)))
        local program
        for bits in (k <= 6 ? (0:2^k-1) : (0, 2^k - 1, 0x555 % 2^k))
            taken = [isodd(bits >> (j - 1)) for j in 1:k]
            program = differential(m, (; x=1, zip(conditions, taken)...), (:b,), log)
            @test length(log) == k + 1
        end
        instructions = Ref(0)
        R._each_instruction(_ -> instructions[] += 1, program.body)
        @test instructions[] == k + 1
        @test length(resolved_kernel_sites(program)) == k + 1
    end
end

@testset "a quantity that every path reads is computed at one place: an arm's end, after a branch, before a loop" begin
    log = []
    use = traced(log, :use, (y, a) -> y + a)
    other = traced(log, :other, (z, a) -> z - a)
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:z), Quantity(:c), Quantity(:n),
        Quantity(:a, (:x,), traced(log, :a, x -> x + 1))])
    sites(program, kernel) = [s.regions for s in resolved_kernel_sites(program) if s.kernel === kernel]

    # One arm writes what `a` is computed from and the other computes `a`, and
    # every path reads it after the branch. It is computed at the end of the
    # arm that lacks it, and the read after the branch stands once, not in
    # both arms.
    m = MethodSpec(graph, Sequence(
        Choose(:c, Transition(:x, traced(log, :move, x -> x + 2), (:x,)),
            Sequence(Materialize(:a), Transition(:z, other, (:z, :a)))),
        Transition(:y, use, (:y, :a))))
    for c in (false, true)
        program = differential(m, (x=1, y=0, z=0, c=c, n=0), (:y, :z), log)
        @test sites(program, :use) == [()]
        @test sort(map(regions -> first(only(regions)), sites(program, :a))) == [:if_false, :if_true]
    end

    # Both arms compute `a` last: it is computed once, after the branch.
    m = MethodSpec(graph, Choose(:c,
        Sequence(Transition(:y, traced(log, :left, y -> y + 1), (:y,)), Materialize(:a)),
        Sequence(Transition(:y, traced(log, :right, y -> y - 1), (:y,)), Materialize(:a))))
    for c in (false, true)
        program = differential(m, (x=1, y=0, z=0, c=c, n=0), (:y, :a), log)
        @test sites(program, :a) == [()]
    end

    # Every round of a loop reads `a`, the loop leaves what `a` is computed from
    # alone, and `a` is read after the loop: it is computed once, before the loop.
    m = MethodSpec(graph, Sequence(Repeat(:n, Transition(:y, use, (:y, :a))), Transition(:z, other, (:z, :a))))
    for n in 0:3
        program = differential(m, (x=1, y=0, z=0, c=false, n=n), (:y, :z), log)
        @test sites(program, :a) == [()]
        @test count(==(:a), first.(log)) == 1
    end

    # Every round of a counted loop reads `a` and then writes what `a` is
    # computed from, and `a` is read after the loop. It is current on the way
    # into the loop and not after a round, and every path from the loop's head
    # reads it first: it is computed at the end of a round, at one place, and
    # no first round stands apart. That is one evaluation a round, as the method
    # makes them: in each round after the first, and at the read after the loop.
    move = traced(log, :move, (x, a) -> x + a)
    round = Sequence(Transition(:y, use, (:y, :a)), Transition(:x, move, (:x, :a)))
    m = MethodSpec(graph, Sequence(Materialize(:a), Repeat(:n, round), Transition(:z, other, (:z, :a))))
    for n in 0:3
        program = differential(m, (x=1, y=0, z=0, c=false, n=n), (:x, :y, :z), log)
        @test sites(program, :a) == [(), (:repeat => :n,)]
        @test sites(program, :use) == [(:repeat => :n,)]
        @test count(==(:a), first.(log)) == n + 1
    end
    # A round that ends with a read of `a`, as a step does that reads the
    # gradient at its start and has it again at its end. `a` is not current on
    # the way into the loop and is current after a round, and a round reads it
    # first. It is computed before the loop, at one place, which a call without
    # a round needs for the read after the loop, and the loop is one loop.
    closing = Sequence(round, Materialize(:a))
    m = MethodSpec(graph, Sequence(Repeat(:n, closing), Transition(:z, other, (:z, :a))))
    for n in 0:3
        program = differential(m, (x=1, y=0, z=0, c=false, n=n), (:x, :y, :z), log)
        @test sites(program, :a) == [(), (:repeat => :n,)]
        @test sites(program, :use) == [(:repeat => :n,)]
        @test count(==(:a), first.(log)) == n + 1
    end
    # A round that writes what `a` is computed from before it reads `a`, and
    # again after: `a` is computed in the round, and after the loop if a round
    # ran. A computation at the end of a round would be one more for every
    # round, so none stands there.
    shift = traced(log, :shift, x -> x + 1)
    early = Sequence(Transition(:x, shift, (:x,)), Transition(:y, use, (:y, :a)), Transition(:x, shift, (:x,)))
    m = MethodSpec(graph, Sequence(Materialize(:a), Repeat(:n, early), Transition(:z, other, (:z, :a))))
    for n in 0:3
        differential(m, (x=1, y=0, z=0, c=false, n=n), (:x, :y, :z), log)
        @test count(==(:a), first.(log)) == 1 + n + (n > 0)
    end
    # A quantity computed from the round's index: every round reads `b` first
    # and then writes `x`, and `b` is read after the loop. Computed at the end
    # of a round it would not be the next round's, whose index is written
    # first, so it is computed where the method computes it: in each round,
    # and after the loop if a round ran.
    indexed = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:z), Quantity(:n), Quantity(:i),
        Quantity(:b, (:x, :i), traced(log, :b, (x, i) -> x + i))])
    turn = Sequence(Transition(:y, use, (:y, :b)), Transition(:x, shift, (:x,)))
    m = MethodSpec(indexed, Sequence(Materialize(:b), Repeat(:n, turn; index=:i), Transition(:z, other, (:z, :b))))
    for n in 0:3
        differential(m, (x=1, y=0, z=0, n=n, i=0), (:x, :y, :z), log)
        @test count(==(:b), first.(log)) == 1 + n + (n > 0)
    end
    # A round that reads `a` in one arm of a branch only and then writes what
    # `a` is computed from, on both arms. A round on the other arm writes
    # before it has read, so a computation at the end of a round would be one
    # that the method does not make where no round reads: none stands there.
    # The first round, which finds `a` current, stands apart from the later
    # ones, which do not.
    one_arm = Sequence(Choose(:c, Transition(:y, use, (:y, :a)), Sequence()), Transition(:x, shift, (:x,)))
    m = MethodSpec(graph, Sequence(Materialize(:a), Repeat(:n, one_arm), Transition(:z, other, (:z, :a))))
    for n in 0:3, c in (false, true)
        differential(m, (x=1, y=0, z=0, c=c, n=n), (:x, :y, :z), log)
        @test (n, c, count(==(:a), first.(log))) == (n, c, 1 + (c ? max(n - 1, 0) : 0) + (n > 0))
    end
    # The read and the write in the same arm: a round that writes has read
    # first, and a round on the other arm does neither. `a` is computed at the
    # end of the arm that writes, the loop is one loop, and the round's call
    # stands at one place.
    same_arm = Choose(:c, Sequence(Transition(:y, use, (:y, :a)), Transition(:x, shift, (:x,))), Sequence())
    m = MethodSpec(graph, Sequence(Materialize(:a), Repeat(:n, same_arm), Transition(:z, other, (:z, :a))))
    for n in 0:3, c in (false, true)
        program = differential(m, (x=1, y=0, z=0, c=c, n=n), (:x, :y, :z), log)
        @test length(sites(program, :use)) == 1
        @test (n, c, count(==(:a), first.(log))) == (n, c, 1 + (c ? n : 0))
    end
    # A count below zero is refused where the loop is reached, by `run!` and by
    # the program. The program has computed `a` before the loop by then, where
    # `a` was not current on the way in: on a path that ends in an error the
    # equation of a black box has been called that `run!` had not reached.
    m = MethodSpec(graph, Sequence(Repeat(:n, closing), Transition(:z, other, (:z, :a))))
    entry, below_zero = (:x, :y, :z, :c, :n), (1, 0, 0, false, -1)
    stopped = resolve_method(m; valid=entry, outputs=(:x, :y, :z))
    empty!(log)
    @test_throws ArgumentError run_resolved(stopped, below_zero...)
    @test log == [(:a, (1,))]
    state = MethodState(graph, Any[nothing for _ in graph.quantities], falses(length(graph.quantities)))
    assign!(state, entry, below_zero)
    empty!(log)
    @test_throws ArgumentError run!(state, m)
    @test isempty(log)
end

@testset "a counted loop of which the two exits alone differ holds its round at one place" begin
    # `a` is current on the way into the loop. Every round writes what `a` is
    # computed from and none reads it, and `a` is read after the loop: a call
    # without a round has it there and a call with rounds lacks it. So the
    # exits differ, and every round is the same code. The program's text, its
    # size and its places hold the round once. The count is read once, before
    # a round writes it, and the index is 1 in the first round.
    log = []
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:n), Quantity(:i),
        Quantity(:a, (:x,), traced(log, :a, x -> x + 1))])
    round = Sequence(Transition(:x, traced(log, :step, (x, i) -> 10x + i), (:x, :i)), SetValue(:n, 0))
    m = MethodSpec(graph, Sequence(Materialize(:a), Repeat(:n, round; index=:i),
        Transition(:y, traced(log, :use, (y, a) -> y + a), (:y, :a))))
    sites(program, kernel) = [s.regions for s in resolved_kernel_sites(program) if s.kernel === kernel]
    for n in 0:3
        program = differential(m, (x=1, y=0, n=n, i=-5), (:x, :y, :i, :n), log)
        @test run_resolved(program, 1, 0, n, -5) == ((1, 11, 112, 1123)[n+1], (2, 12, 113, 1124)[n+1], n == 0 ? -5 : n, 0)
        loop = only(i for i in program.body.instructions if i isa R.ResolvedPeelRepeat)
        @test R._rounds_alike(loop)
        @test sites(program, :step) == [(:repeat => :n,)]
        @test sites(program, :a) == [(), (:finish => :n,)]
        @test sites(program, :use) == [(:finish => :n,), (:empty => :n,)]
        @test R._program_size(program).instructions == 7
        @test !occursin("the first one apart", program_text(program))
        @test_throws ArgumentError run_resolved(program, 1, 0, -1, -5)
    end
    # One instruction more in the first round, and the text has both again.
    program = resolve_method(m; valid=(:x, :y, :n, :i), outputs=(:x, :y, :i, :n))
    changed = R._rebuild(program.body) do i
        i isa R.ResolvedPeelRepeat || return R.ResolvedInstruction[i]
        first_round = R.ResolvedSequence(R.ResolvedInstruction[R.ResolvedConst(:n, 0); i.first.instructions])
        R.ResolvedInstruction[R.ResolvedPeelRepeat(i.count, i.index, first_round, i.body, i.carried, i.empty, i.finish, i.merged)]
    end
    changed = R.ResolvedMethod(program.graph, program.inputs, program.outputs, changed)
    @test occursin("the first one apart", program_text(changed))
    @test sites(changed, :step) == [(:first => :n,), (:body => :n,)]
    @test [run_resolved(changed, 1, 0, n, -5) for n in 0:3] == [run_resolved(program, 1, 0, n, -5) for n in 0:3]
end

@testset "a copy of fields sees which fields are current" begin
    # Every path reads `t` at the end, and computing `t` computes `a`. Ahead
    # of the copy, on the path that lacks them, `a` would be current there and
    # copied to `a2`, which the method leaves to its own equation on that path.
    log = []
    plus = traced(log, :a, x -> x + 1)
    g = MethodGraph([Quantity(:x), Quantity(:x2), Quantity(:c), Quantity(:a, (:x,), plus),
        Quantity(:a2, (:x2,), plus), Quantity(:t, (:a,), traced(log, :t, a -> 2a))])
    m = MethodSpec(g, Sequence(Choose(:c, Sequence(), Materialize(:t)), R.CopyFields((:a2,), (:a,)), Materialize(:t)))
    for c in (false, true)
        differential(m, (x=1, x2=10, c=c), (:a2, :t), log)
    end
    # A program without cache flags copies only what is current, so the
    # reference interpreter stops at a copy of a quantity that has no value. A
    # program with flags copies such a field with the flag that says so.
    copied = R.ResolvedSequence(R.ResolvedPublish((:a2,), (:a,)))
    @test_throws UndefRefError run_resolved(R.ResolvedMethod(g, (:x, :x2, :c), (:x,), copied), 1, 10, true)
    flag = Symbol("#current#4#a")
    @test run_resolved(R.ResolvedMethod(g, (:x, :x2, :c), (:x,), copied, (flag,)), 1, 10, true) == (1,)
end

@testset "a pure field read in a loop is evaluated as often as the method evaluates it" begin
    log = []
    double = PureKernel(double_value; have=(:x,), want=:result)
    step = traced(log, :step, (y, p) -> y + p)
    evaluations(name) = count(==(name), first.(log))

    # `p` is stale on entry and no round writes what it reads: the method
    # evaluates it in the first round and never again. The first round stands
    # apart from the loop, and the rounds after it find `p` current.
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:n), Quantity(:p, (:x,), traced_pure(log, :p, double))])
    m = MethodSpec(graph, Repeat(:n, Transition(:y, step, (:y, :p))))
    for n in 0:4
        program = differential(m, (x=1, y=0, n=n), (:y,), log)
        @test evaluations(:p) == min(n, 1)
        @test evaluations(:step) == n
        @test only(program.body.instructions) isa R.ResolvedPeelRepeat
    end

    # `v` is current on entry and stale after every round: the method evaluates
    # it in every round but the first. Here too the first round stands apart.
    graph = MethodGraph([Quantity(:x), Quantity(:n), Quantity(:v, (:x,), traced_pure(log, :v, double)),
        Quantity(:go, (:n,), traced(log, :positive, n -> n > 0))])
    loop = While(:go, Sequence(Materialize(:v), Transition(:x, traced(log, :step, (x, v) -> x + v), (:x, :v)),
        Transition(:n, traced(log, :decrement, n -> n - 1), (:n,))))
    m = MethodSpec(graph, Sequence(Materialize(:v), loop))
    for n in (0, 1, 3)
        program = differential(m, (x=1, n=n), (:x,), log)
        @test evaluations(:v) == max(n, 1)
        @test count(s -> s.kernel === :step, resolved_kernel_sites(program)) == 2
    end

    # A branch in a round, of which one arm computes `v`, and a later read in
    # one arm of another: in a loop what follows the first branch is copied
    # into its arms, as before, and no round evaluates `v` a second time.
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:n), Quantity(:c), Quantity(:d),
        Quantity(:v, (:x,), traced_pure(log, :v, double))])
    round = Sequence(Choose(:c, Materialize(:v), Sequence()), Choose(:d, Transition(:y, step, (:y, :v)), Sequence()),
        Transition(:x, traced(log, :move, x -> x + 1), (:x,)))
    m = MethodSpec(graph, Repeat(:n, round))
    for n in 0:3, c in (false, true), d in (false, true)
        differential(m, (x=1, y=0, n=n, c=c, d=d), (:y,), log)
        @test evaluations(:v) == n * (c || d)
    end

    # A loop on a flag whose rounds read `v` in one arm of a branch and leave
    # alone what `v` is computed from: the method evaluates `v` in the first
    # round that takes the arm and never again. The first round stands apart,
    # and its branch is at the level of the method. The rounds after it are
    # copied into both arms of that branch, as before. Computing `v` again in
    # them, as after a branch that no loop follows, would run in every round.
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:k), Quantity(:c), Quantity(:more),
        Quantity(:v, (:x,), traced_pure(log, :v, double)), Quantity(:done, (:k,), traced(log, :done, k -> k <= 0))])
    round = Sequence(Choose(:c, Sequence(), Transition(:y, step, (:y, :v))),
        Transition(:k, traced(log, :countdown, k -> k - 1), (:k,)), Choose(:done, SetValue(:more, false), Sequence()))
    m = MethodSpec(graph, Sequence(SetValue(:more, true), While(:more, round)))
    for k in 1:4, c in (false, true)
        differential(m, (x=1, y=0, k=k, c=c, more=false), (:y,), log)
        @test evaluations(:v) == !c
    end
    # Known defect, from 0.1.91's rule for a remaining loop. In two nested loops
    # the read of `p` after the first outer round is in reach of no split. The
    # rule then marks `p` for the whole method, and every round of the inner
    # loop evaluates it. The method evaluates it once.
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:n), Quantity(:m), Quantity(:p, (:x,), traced_pure(log, :p, double))])
    nested = MethodSpec(graph, Repeat(:n, Repeat(:m, Transition(:y, step, (:y, :p)))))
    program = resolve_method(nested; valid=(:x, :y, :n, :m), outputs=(:y,))
    empty!(log)
    @test run_resolved(program, 1, 0, 2, 3) == (12,)
    @test evaluations(:step) == 6
    @test_broken evaluations(:p) == 1
    # The strict check reports it: a computation of a current field in a loop.
    found = try
        check_program(program; strict=true)
        []
    catch err
        err isa ProgramCheckError || rethrow()
        err.problems
    end
    @test !isempty(found)
    @test all(q -> q.rule === :computes_current && q.quantity === :p && occursin(".body[", q.at), found)
    # The same defect in its plainest shape: a counted loop whose rounds read
    # `p` in one arm of a branch. After the first round `p` is current on some
    # paths only, and no split of the loop sets those paths apart.
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:n), Quantity(:d), Quantity(:p, (:x,), traced_pure(log, :p, double))])
    conditional = MethodSpec(graph, Repeat(:n, Choose(:d, Transition(:y, step, (:y, :p)), Sequence())))
    program = resolve_method(conditional; valid=(:x, :y, :n, :d), outputs=(:y,))
    empty!(log)
    @test run_resolved(program, 1, 0, 3, true) == (6,)
    @test evaluations(:step) == 3
    @test_broken evaluations(:p) == 1
end

@testset "after a branch outside every loop a pure field is computed again in place of a copy" begin
    # One arm computes `v`, and one arm of a later branch reads it: no one
    # place computes it for exactly the paths that read it. The read computes
    # it, also where the first branch did. That is one evaluation more on that
    # path and no copy of the second branch in both arms of the first.
    log, evaluated = [], []
    double = PureKernel(double_value; have=(:x,), want=:result)
    step = traced(log, :step, (y, v) -> y + v)
    reads(v) = Sequence(Choose(:c, Materialize(v), Sequence()), Choose(:d, Transition(:y, step, (:y, v)), Sequence()))
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:c), Quantity(:d),
        Quantity(:v, (:x,), traced_pure(evaluated, :v, double)), Quantity(:w, (:x,), traced(log, :w, x -> 2x))])
    for c in (false, true), d in (false, true)
        empty!(evaluated)
        program = differential(MethodSpec(graph, reads(:v)), (x=1, y=0, c=c, d=d), (:y,), log)
        # The method evaluates `v` once if either arm runs, the program once in each.
        @test length(evaluated) == (c || d) + c + d
        @test count(s -> s.kernel === :step, resolved_kernel_sites(program)) == 1
        @test length(program.body.instructions) == 2
        # The strict check knows this computation: a pure field that holds what
        # its equation gives, in no loop, where a path arrives without it.
        @test check_program(program; strict=true) === program

        # A black box in its place is never called a second time: the second
        # branch stands in both arms of the first.
        program = differential(MethodSpec(graph, reads(:w)), (x=1, y=0, c=c, d=d), (:y,), log)
        @test count(==(:w), first.(log)) == (c || d)
        @test count(s -> s.kernel === :step, resolved_kernel_sites(program)) == 2
        @test check_program(program; strict=true) === program
    end

    # Each later branch that reads `v` in one arm computes it again: the fact
    # after a reading branch is again that some paths hold it. With all three
    # conditions true the method evaluates `v` once and the program three
    # times, in a program that grows by one instruction for each branch. The
    # notes of the program name each of these computations with its place.
    reading(v) = Choose(:e, Transition(:y, step, (:y, v)), Sequence())
    wide = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:c), Quantity(:d), Quantity(:e),
        Quantity(:v, (:x,), traced_pure(evaluated, :v, double))])
    for c in (false, true), d in (false, true), e in (false, true)
        empty!(evaluated)
        program = differential(MethodSpec(wide, Sequence(reads(:v), reading(:v))), (x=1, y=0, c=c, d=d, e=e), (:y,), log)
        @test length(evaluated) == (c || d || e) + c + d + e
        @test length(program.body.instructions) == 3
        @test count(s -> s.kernel === :step, resolved_kernel_sites(program)) == 2
        @test check_program(program; strict=true) === program
        notes = program_notes(program)
        @test [(note.rule, note.quantity, note.at) for note in notes] ==
            [(:computed_again, :v, "program[2].then[1]"), (:computed_again, :v, "program[3].then[1]")]
        @test all(note -> occursin("once at most", note.message), notes)
    end
    # A program without such a computation has no note, and one that is many
    # times the size of its method has one when the method is given.
    plain = resolve_method(MethodSpec(wide, Materialize(:v)); valid=(:x, :y, :c, :d, :e), outputs=(:v,))
    @test isempty(program_notes(plain))
    @test isempty(program_notes(plain; method=MethodSpec(wide, Materialize(:v))))
    @test only(program_notes(plain; method=MethodSpec(wide, Materialize(:v)), factor=0.5)).rule === :larger_than_method
    # The method must be the program's own, and one without an instruction
    # gets no note on size. Where the strict check cannot follow the program to
    # the end, the notes say that instead of what they could not find.
    other = MethodGraph([Quantity(:x), Quantity(:v, (:x,), double)])
    @test_throws ArgumentError program_notes(plain; method=MethodSpec(other, Materialize(:v)))
    @test isempty(program_notes(plain; method=MethodSpec(wide, Sequence()), factor=0))
    branches = resolve_method(MethodSpec(wide, Sequence(reads(:v), reading(:v))); valid=(:x, :y, :c, :d, :e), outputs=(:y,))
    @test_throws ArgumentError check_program(branches; strict=true, limit=1)
    @test only(program_notes(branches; limit=1)).rule === :not_followed
    @test occursin("check_program stopped at", only(program_notes(branches; limit=1)).message)

    # Two branches on one Boolean: every path that reads `v` in the second has
    # computed it in the first, so no path needs it computed again. The
    # scheduler joins the facts of both arms and would grant the repeat; the
    # strict check follows the Boolean and would report it. So the scheduler
    # asks the check and takes the repeat back: the second branch stands in
    # both arms of the first, as in 0.1.91, and `v` is evaluated once.
    twice = Sequence(Choose(:c, Materialize(:v), Sequence()), Choose(:c, Transition(:y, step, (:y, :v)), Sequence()))
    for c in (false, true)
        empty!(evaluated)
        program = differential(MethodSpec(wide, twice), (x=1, y=0, c=c, d=false, e=false), (:y,), log)
        @test length(evaluated) == 2c
        @test check_program(program; strict=true) === program
        @test isempty(program_notes(program))
        @test count(s -> s.kernel === :step, resolved_kernel_sites(program)) == 2
    end
    # A row of `k` such branches on that Boolean is then 0.1.91's program, of
    # 7, 14, 23, 34, 47 and 62 instructions, with no computation made on purpose.
    for (k, size) in enumerate((7, 14, 23, 34, 47, 62))
        row = Sequence(Choose(:c, Materialize(:v), Sequence()),
            (Choose(:c, Transition(:y, step, (:y, :v)), Sequence()) for _ in 1:k)...)
        program = resolve_method(MethodSpec(wide, row); valid=(:x, :y, :c, :d, :e), outputs=(:y,))
        @test R._program_size(program).instructions == size
        @test check_program(program; strict=true) === program
        @test isempty(program_notes(program))
    end

    # What the strict check still reports of a pure field outside every loop.
    compute, copy = R.ResolvedCompute, R.ResolvedPublish
    programmed(inputs, steps...) = R.ResolvedMethod(graph, inputs, (:v,), R.ResolvedSequence(steps...))
    branch = R.ResolvedIf(:c, R.ResolvedSequence(compute(:v)), R.ResolvedSequence(), ())
    @test isempty(strict_faults(programmed((:x, :c), branch, compute(:v))))
    # Every path arrives with it: the kernel runs for nothing.
    @test strict_faults(programmed((:x, :c), compute(:v), compute(:v))) == [:v]
    # A value that was assigned would be replaced: an input, a copy from a
    # stored quantity, and a black box whatever the paths.
    moved = R.ResolvedIf(:c, R.ResolvedSequence(R.ResolvedConst(:x, 3)), R.ResolvedSequence(), (:x,))
    @test strict_faults(programmed((:x, :c, :v), moved, compute(:v))) == [:v]
    assigned = R.ResolvedIf(:c, R.ResolvedSequence(copy((:v,), (:y,))), R.ResolvedSequence(), (:v,))
    @test strict_faults(programmed((:x, :y, :c), assigned, compute(:v))) == [:v]
    opaque = R.ResolvedIf(:c, R.ResolvedSequence(compute(:w)), R.ResolvedSequence(), ())
    @test strict_faults(R.ResolvedMethod(graph, (:x, :c), (:w,), R.ResolvedSequence(opaque, compute(:w)))) == [:w]
    # The same branch and read in a loop, where every round would run it.
    looped = R.ResolvedRepeat(:y, nothing, R.ResolvedSequence(branch, compute(:v), R.ResolvedConst(:x, 3)), (:x,))
    @test strict_faults(programmed((:x, :y, :c), looped, compute(:v))) == [:v]
    # Only the paths that arrive count. A value that is assigned to the field
    # after the computation, as where a sampler restores the state before a
    # rejected proposal, makes it no fault.
    @test isempty(strict_faults(programmed((:x, :y, :c), branch, compute(:v), copy((:v,), (:y,)))))
    # A copy hands `q` the value of `p` and writes `x`, which their shared
    # input `a` is computed from: `q` then holds what the equation gave for the
    # `a` before the copy, and computing it again gives another value.
    below = MethodGraph([Quantity(:x), Quantity(:x0), Quantity(:c), Quantity(:a, (:x,), traced(log, :g, x -> x + 1)),
        Quantity(:p, (:a,), double), Quantity(:q, (:a,), double)])
    handed = R.ResolvedIf(:c, R.ResolvedSequence(compute(:a), compute(:p), copy((:x, :q), (:x0, :p))),
        R.ResolvedSequence(copy((:x,), (:x0,))), (:x, :q))
    @test strict_faults(R.ResolvedMethod(below, (:x, :x0, :c), (:q,),
        R.ResolvedSequence(handed, compute(:a), compute(:q)))) == [:q]
end

@testset "a field copied without what its equation reads keeps the copied value" begin
    # `p2` takes the value of `p`, computed from `x`, while its own equation
    # reads `x2`. Whether `p` is current depends on a join that no copy of the
    # program can split, and computing `p2` again there would give another value.
    log = []
    pure = PureKernel(double_value; have=(:x,), want=:result)
    graph = MethodGraph([Quantity(:x), Quantity(:x2), Quantity(:s), Quantity(:n),
        Quantity(:p, (:x,), pure), Quantity(:p2, (:x2,), pure)])
    loops = Repeat(:n, Repeat(:n, Materialize(:p)))
    inputs(n) = (x=1, x2=10, s=0, n=n)
    alone = MethodSpec(graph, Sequence(loops, R.CopyFields((:p2,), (:p,)), Assign(:s, :p2)))
    # The refusal names the copy as the cause, and the two ways out.
    refusal = try
        resolve_method(alone; valid=keys(inputs(0)), outputs=(:s,))
    catch err
        err
    end
    @test refusal isa ArgumentError
    message = sprint(showerror, refusal)
    @test occursin("the equation `result = x + x` is current depends on the incoming path at method/1 Repeat", message)
    @test occursin("In the compiled method, `p2`", message)
    @test occursin("`p2` takes the value of `p` in a copy of fields that does not copy what the equation of `p2` reads " *
        "(`x2`, where `p` reads `x`)", message)
    @test occursin("Either copy `x2` from `x` in the same instruction, or pass `cache_mode=:auto`", message)
    flagged = resolve_method(alone; valid=keys(inputs(0)), outputs=(:s,), cache_mode=:auto)
    @test !isempty(flagged.cache_flags)
    for n in (0, 1, 2)
        state = MethodState(graph, Any[nothing for _ in graph.quantities], falses(length(graph.quantities)))
        assign!(state, keys(inputs(n)), values(inputs(n)))
        run!(state, alone)
        @test read!(state, :s) == (n == 0 ? 20 : 2)
        @test run_resolved(flagged, values(inputs(n))...) == (read!(state, :s),)
    end
    # Copied with what its equation reads, the copy is the value of the equation.
    whole = MethodSpec(graph, Sequence(loops, R.CopyFields((:x2, :p2), (:x, :p)), Assign(:s, :p2)))
    for n in (0, 1, 2)
        differential(whole, inputs(n), (:s,), log)
    end
    # The same method with a `PureKernel` for each field, both made from the
    # one specification, is refused: two fields have one equation only where
    # both have the same `PureKernel`. The refusal says so and advises the form
    # above, `whole`, which differs from this one in nothing else.
    own() = PureKernel(double_value; have=(:x,), want=:result)
    each = MethodSpec(MethodGraph([Quantity(:x), Quantity(:x2), Quantity(:s), Quantity(:n),
            Quantity(:p, (:x,), own()), Quantity(:p2, (:x2,), own())]),
        Sequence(loops, R.CopyFields((:x2, :p2), (:x, :p)), Assign(:s, :p2)))
    refusal = try
        resolve_method(each; valid=keys(inputs(0)), outputs=(:s,))
    catch err
        err
    end
    @test refusal isa ArgumentError
    @test sprint(showerror, refusal) == "ArgumentError: Whether the result of the equation `result = x + x` is current " *
        "depends on the incoming path at method/1 Repeat/rest. In the compiled method, `p2` takes the value of `p` in a copy of fields, and the two fields do not have the " *
        "same `PureKernel`, so `p2` cannot be computed again on the paths where it is not current. Two " *
        "`PureKernel`s made from one specification count as two equations. Give `p2` and `p` the same `PureKernel` " *
        "if they have one equation, or pass `cache_mode=:auto`, which keeps a flag at run time for whether `p2` is " *
        "current."
    # The other advice: with the flag the method is built, and it gives what
    # the method on a state gives.
    flagged = resolve_method(each; valid=keys(inputs(0)), outputs=(:s,), cache_mode=:auto)
    @test !isempty(flagged.cache_flags)
    for n in (0, 1, 2)
        state = MethodState(each.graph, Any[nothing for _ in each.graph.quantities], falses(length(each.graph.quantities)))
        assign!(state, keys(inputs(n)), values(inputs(n)))
        run!(state, each)
        @test read!(state, :s) == 2
        @test run_resolved(flagged, values(inputs(n))...) == (read!(state, :s),)
    end

    # `p` and `q` have one equation and read the same `x`, and the copy that
    # hands `q` the value of `p` writes `x` too. `q` then holds what the
    # equation gave for the `x` before the copy: 2, where computing it again
    # gives 20.
    shared = MethodGraph([Quantity(:x), Quantity(:x0), Quantity(:c), Quantity(:c2), Quantity(:s),
        Quantity(:p, (:x,), pure), Quantity(:q, (:x,), pure)])
    overwritten = MethodSpec(shared, Sequence(Choose(:c, Materialize(:p), Sequence()),
        R.CopyFields((:x, :q), (:x0, :p)), Choose(:c2, Assign(:s, :q), Sequence())))
    for c in (false, true), c2 in (false, true)
        program = differential(overwritten, (x=1, x0=10, c=c, c2=c2, s=0), (:s,), log)
        @test only(run_resolved(program, 1, 10, c, c2, 0)) == (c2 ? (c ? 2 : 20) : 0)
    end

    # The same one level down, and two: `p` and `q` read `a`, which the copy
    # does not write. It writes `x`, which `a` is computed from, so `a` is not
    # current after the copy while `q` holds what the equation gave for the `a`
    # before it. Computing `q` again there would call the black box behind `a`
    # a second time, with the new `x`, and give another value.
    for deeper in (false, true)
        g, h = traced(log, :g, x -> x + 1), traced(log, :h, a -> 3a)
        between = deeper ? [Quantity(:a0, (:x,), g), Quantity(:a, (:a0,), h)] : [Quantity(:a, (:x,), g)]
        fields = [between; Quantity(:p, (:a,), pure); Quantity(:q, (:a,), pure)]
        copied = R.CopyFields((:x, :q), (:x0, :p))
        stale = MethodSpec(MethodGraph([Quantity(:x); Quantity(:x0); Quantity(:c); Quantity(:c2); Quantity(:s); fields]),
            Sequence(Choose(:c, Materialize(:p), Sequence()), copied, Choose(:c2, Assign(:s, :q), Sequence())))
        value(x) = 2 * (deeper ? 3 * (x + 1) : x + 1)
        for c in (false, true), c2 in (false, true)
            program = differential(stale, (x=1, x0=10, c=c, c2=c2, s=0), (:s,), log)
            # The black boxes run once on every path that reads `q` or `p`.
            @test count(==(:g), first.(log)) == (c || c2)
            @test only(run_resolved(program, 1, 10, c, c2, 0)) == (c2 ? value(c ? 1 : 10) : 0)
        end
        # Where no copy of the program can tell the paths apart, the refusal
        # names the input that the copy makes stale and what it overwrites.
        below = MethodGraph([Quantity(:x); Quantity(:x0); Quantity(:s); Quantity(:n); fields])
        apart = MethodSpec(below, Sequence(Materialize(:a), Repeat(:n, Repeat(:n, Materialize(:p))), copied, Assign(:s, :q)))
        refusal = try
            resolve_method(apart; valid=(:x, :x0, :s, :n), outputs=(:s,))
        catch err
            err
        end
        @test refusal isa ArgumentError
        message = sprint(showerror, refusal)
        @test occursin("`q` takes the value of `p` in a copy of fields that does not copy what the equation of `q` reads " *
            "(`a`, which the same copy makes stale by overwriting `x`)", message)
        @test occursin("Either write `x` in an instruction of its own, or pass `cache_mode=:auto`", message)
        flagged = resolve_method(apart; valid=(:x, :x0, :s, :n), outputs=(:s,), cache_mode=:auto)
        for n in (0, 1, 2)
            state = MethodState(below, Any[nothing for _ in below.quantities], falses(length(below.quantities)))
            assign!(state, (:x, :x0, :s, :n), (1, 10, 0, n))
            run!(state, apart)
            @test read!(state, :s) == value(n == 0 ? 10 : 1)
            @test run_resolved(flagged, 1, 10, 0, n) == (read!(state, :s),)
        end
    end
end

@testset "a copy of fields hands the open question of its source to its destination" begin
    # `a` is current on one path out of the branch only, and on that path alone
    # the copy gives `a2` its value. `a2` itself was current on both paths into
    # the join, so computing it earlier answers nothing: the scheduler asked
    # again without end. What follows the branch is copied into its arms.
    log = []
    k = traced(log, :k, y -> y + 1)
    g = MethodGraph([Quantity(:y), Quantity(:y2), Quantity(:c), Quantity(:a, (:y,), k), Quantity(:a2, (:y2,), k)])
    m = MethodSpec(g, Sequence(Materialize(:a2), Choose(:c, Materialize(:a), Sequence()), Materialize(:a2),
        R.CopyFields((:y2, :a2), (:y, :a)), Materialize(:a2)))
    for c in (false, true)
        program = differential(m, (y=1, y2=10, c=c), (:a2, :y2), log)
        @test length(log) == 2
        @test only(i for i in program.body.instructions if i isa R.ResolvedIf).condition === :c
    end
end

@testset "a loop whose test reads a quantity and then writes what it is computed from" begin
    # The test reads `v` on entry and after every body, then steps `x`, which
    # `v` is computed from. After a body `v` is not current. Both ways into the
    # test need it, so it is computed at one place, the start of the test, and
    # the test with its step stands once.
    log = []
    graph = MethodGraph([Quantity(:x), Quantity(:n), Quantity(:v, (:x,), traced(log, :v, x -> 2x)),
        Quantity(:go, (:n,), traced(log, :positive, n -> n > 0))])
    test = Sequence(Materialize(:v), Transition(:x, traced(log, :step, (x, v) -> x + v), (:x, :v)))
    loop = While(:go, Transition(:n, traced(log, :decrement, n -> n - 1), (:n,)), test)
    m = MethodSpec(graph, Sequence(Materialize(:v), loop))
    for n in (0, 1, 3)
        program = differential(m, (x=1, n=n), (:x,), log)
        @test count(==(:v), first.(log)) == n + 1
        @test count(s -> s.kernel === :step, resolved_kernel_sites(program)) == 1
        @test count(s -> s.kernel === :v, resolved_kernel_sites(program)) == 1
        loops = filter(i -> i isa R.ResolvedWhile, program.body.instructions)
        @test length(loops) == 1
        @test first(only(loops).test.instructions) === R.ResolvedCompute(:v)
    end
end

@testset "a loop that is split computes what its test reads at one place" begin
    # `t` is current on entry and not after a body, and the test reads it. The
    # body writes `p`, which is read after the loop, so the first pass is split
    # off. The passes that remain compute `t` in their test: one call site,
    # where a computation at the end of the body would stand in both copies.
    log = []
    graph = MethodGraph([Quantity(:x), Quantity(:a), Quantity(:more),
        Quantity(:t, (:a, :x), traced(log, :t, (a, x) -> a > x)),
        Quantity(:p, (:x,), traced(log, :p, x -> 10x))])
    body = Sequence(Transition(:x, traced(log, :step, x -> x + 1), (:x,)), Assign(:p, :a))
    m = MethodSpec(graph, Sequence(While(:more, body, Assign(:more, :t)), Materialize(:p)))
    for a in (1, 2, 4)
        program = differential(m, (x=1, a=a, more=true, t=a > 1), (:x, :p), log)
        @test count(==(:t), first.(log)) == a - 1
        @test count(==(:p), first.(log)) == (a == 1)
        @test count(s -> s.kernel === :t, resolved_kernel_sites(program)) == 1
        @test count(s -> s.kernel === :p, resolved_kernel_sites(program)) == 1
    end
end

@testset "a loop whose test computes nothing keeps an empty test" begin
    # A local Boolean runs the loop. `a` is current when the loop is entered,
    # every round reads it and then writes what it is computed from, and it is
    # read after the loop: it is computed before the loop and at the end of the
    # body. A loop with a test has both in its test; here they stay.
    log = []
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:more), Quantity(:a, (:x,), traced(log, :a, x -> x + 1)),
        Quantity(:done, (:x,), traced(log, :done, x -> x >= 3))])
    use = traced(log, :use, (y, a) -> y + a)
    body = Sequence(Transition(:y, use, (:y, :a)), Transition(:x, traced(log, :step, x -> x + 1), (:x,)),
        Choose(:done, SetValue(:more, false), Sequence()))
    m = MethodSpec(graph, Sequence(Materialize(:a), While(:more, body), Transition(:y, use, (:y, :a))))
    for more in (false, true)
        program = differential(m, (x=1, y=0, more=more), (:x, :y), log)
        loop = only(filter(i -> i isa R.ResolvedWhile, program.body.instructions))
        @test isempty(loop.test.instructions)
        @test count(s -> s.kernel === :a, resolved_kernel_sites(program)) == 2
        @test count(==(:a), first.(log)) == 1 + 2more
    end
end

@testset "a loop on a Boolean that is known not to hold is left out" begin
    # The first loop ends only once `more` is false, so the second loop, which
    # the same Boolean runs, makes no round. The program holds one loop, and
    # the second loop's step is called at no place.
    log = []
    graph = MethodGraph([Quantity(:x), Quantity(:more), Quantity(:done, (:x,), traced(log, :done, x -> x >= 3))])
    first_loop = While(:more, Sequence(Transition(:x, traced(log, :step, x -> x + 1), (:x,)),
        Choose(:done, SetValue(:more, false), Sequence())))
    second_loop = While(:more, Transition(:x, traced(log, :other, x -> 10x), (:x,)))
    m = MethodSpec(graph, Sequence(first_loop, second_loop))
    for more in (false, true)
        program = differential(m, (x=1, more=more), (:x,), log)
        @test count(==(:step), first.(log)) == 2more
        @test count(s -> s.kernel === :other, resolved_kernel_sites(program)) == 0
        @test count(i -> i isa R.ResolvedWhile, program.body.instructions) == 1
    end
end

@testset "after a loop on a Boolean that may make no round a pure field is computed again, as in 0.1.91" begin
    # `converged && break` with a field computed at the break, inside a counted
    # loop. Whether the inner loop makes a round is a black box's answer. `v` is
    # stale before the inner loop and only its last round computes it, so after
    # the loop the scheduler counts it as stale: the read by `step` computes it,
    # also where a round ran. That is 0.1.91's rule, kept as it is, and the
    # program is 0.1.91's. Inside the outer loop it is one evaluation more for
    # every outer round in which the inner loop ran. The strict check reports
    # the instruction and the notes list it; the first pass schedules the
    # method, so this is a program of the first pass that the check reports.
    log, evaluated = [], []
    graph = MethodGraph([Quantity(:x), Quantity(:y), Quantity(:k), Quantity(:n), Quantity(:more), Quantity(:done),
        Quantity(:v, (:x,), traced_pure(evaluated, :v, PureKernel(double_value; have=(:x,), want=:result)))])
    inner = While(:more, Sequence(Transition(:k, traced(log, :countdown, k -> k - 1), (:k,)),
        Transition(:done, traced(log, :finished, k -> k <= 0), (:k,)),
        Choose(:done, Sequence(Materialize(:v), SetValue(:more, false)), Sequence())))
    m = MethodSpec(graph, Repeat(:n, Sequence(Transition(:x, traced(log, :update, x -> x + 1), (:x,)),
        Transition(:more, traced(log, :test, isodd), (:x,)), inner,
        Transition(:y, traced(log, :step, (y, v) -> y + v), (:y, :v)))))
    valid, outputs = (:x, :y, :k, :n, :more, :done), (:y,)
    program = resolve_method(m; valid, outputs)
    @test !R._resolve_schedule(m, valid, outputs).copies_alone
    @test program_text(program) ==
        program_text(R._resolve_program(m, valid, outputs, :static, (), R._Scheduling(Set{Symbol}(), true)))
    @test strict_faults(program) == [:v]
    note = only(program_notes(program))
    @test (note.rule, note.quantity) == (:reported_by_strict, :v)
    @test occursin(".body[", note.at)
    for n in 0:4
        differential(m, (x=0, y=0, k=2, n=n, more=false, done=false), outputs, log; program,
            statements=(:update, :test, :countdown, :finished, :step))
        # The method evaluates `v` once in every outer round. `x` is odd in
        # every other round, and there the inner loop runs.
        empty!(evaluated)
        run_resolved(program, 0, 0, 2, n, false, false)
        @test length(evaluated) == n + cld(n, 2)
        n > 0 && @test_broken length(evaluated) == n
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

@testset "random methods with loops, copies of fields and pure fields" begin
    rng = Xoshiro(0x6c6f6f70)
    log, evaluated = [], []
    # Two records with the same equations, so that a copy of fields can hand a
    # field of one to the other, with or without what its equation reads:
    # `a` is a black box of `x`, `p` a pure field of `a`, `t` a black box of `p`,
    # and `w` a pure field of `x` alone: the one that can be computed again
    # where it is current, because no black box stands between it and a source.
    a, t = traced(log, :a, x -> x + 1), traced(log, :t, (p, y) -> p - y)
    p = traced_pure(evaluated, :p, PureKernel(double_value; have=(:x,), want=:result))
    w = traced_pure(evaluated, :w, PureKernel(double_value; have=(:x,), want=:result))
    graph = MethodGraph([Quantity(:x), Quantity(:x2), Quantity(:y), Quantity(:s), Quantity(:n), Quantity(:k),
        Quantity(:c1), Quantity(:c2), Quantity(:more),
        Quantity(:a, (:x,), a), Quantity(:p, (:a,), p), Quantity(:t, (:p, :y), t), Quantity(:w, (:x,), w),
        Quantity(:a2, (:x2,), a), Quantity(:p2, (:a2,), p), Quantity(:t2, (:p2, :y), t), Quantity(:w2, (:x2,), w),
        Quantity(:done, (:k,), traced(log, :done, k -> k <= 0)), Quantity(:go, (:k,), traced(log, :go, k -> k > 0))])
    sources, fields = [:x, :x2, :y, :s], [:a, :p, :t, :w, :a2, :p2, :t2, :w2]
    values = vcat(sources, fields)
    first_record, second_record = [:x, :a, :p, :t, :w], [:x2, :a2, :p2, :t2, :w2]
    # What a method can make stale with no instruction of its program to say
    # so, which is where the strict check reports a computation that is needed
    # (`check_program`). A copy of fields leaves out a field whose source is not
    # current, and its destination is stale then. An assignment of a quantity
    # to itself is left out too. `below` names what is stale with a quantity.
    unseen = Set{Symbol}()
    below(record, i) = i == 1 ? record[2:5] : i == 5 ? record[5:5] : record[i:4]
    below(source) = source === :x ? below(first_record, 1) : source === :x2 ? below(second_record, 1) :
        source === :y ? [:t, :t2] : Symbol[]
    update = traced(log, :update, v -> (3v + 1) % 1000)
    countdown = Transition(:k, traced(log, :countdown, k -> k - 1), (:k,))
    # Every loop counts `k` down and ends when it reaches zero, and no other
    # instruction writes `k` or `more`, so every method ends. One loop on
    # `more` in four does not set it first: it makes no round where `more` is
    # false, which the scheduler cannot know. After such a loop 0.1.91's rule
    # computes a pure field that only a round computes, also where a round
    # ran; `open_loop` says that the method has one.
    open_loop = Ref(false)
    function loop(depth)
        rounds, body = SetValue(:k, rand(rng, 0:2)), instruction(depth - 1)
        rand(rng, Bool) && return Sequence(rounds, While(:go, Sequence(body, countdown)))
        run = While(:more, Sequence(body, countdown, Choose(:done, SetValue(:more, false), Sequence())))
        rand(rng) < 0.25 && return (open_loop[] = true; Sequence(rounds, run))
        Sequence(rounds, SetValue(:more, true), run)
    end
    function instruction(depth)
        r = rand(rng) * (depth > 0 ? 1.0 : 0.6)
        r < 0.20 && return Materialize(rand(rng, fields))
        if r < 0.30
            to, from = rand(rng, sources), rand(rng, values)
            to === from && union!(unseen, below(to))
            return Assign(to, from)
        end
        r < 0.36 && return SetValue(rand(rng, sources), rand(rng, -3:3))
        r < 0.50 && return Transition(rand(rng, sources), update, (rand(rng, values),))
        if r < 0.60
            keep = sort!(randperm(rng, 5)[1:rand(rng, 1:5)])
            from, to = rand(rng, Bool) ? (first_record, second_record) : (second_record, first_record)
            foreach(i -> i > 1 && union!(unseen, below(to, i)), keep)
            return R.CopyFields(Tuple(to[keep]), Tuple(from[keep]))
        end
        r < 0.76 && return Choose(rand(rng, (:c1, :c2)), instruction(depth - 1),
            rand(rng, Bool) ? Sequence() : instruction(depth - 1))
        r < 0.84 && return Repeat(:n, instruction(depth - 1))
        r < 0.94 && return loop(depth)
        Sequence((instruction(depth - 1) for _ in 1:rand(rng, 2:3))...)
    end
    # Without run-time flags some methods cannot be scheduled; that is a
    # refusal with its reason, not a fault. Any other error is one: the limit
    # on replays among them, which no method here may reach.
    function schedule(f)
        try
            f()
        catch err
            err isa ArgumentError && occursin("depends on the incoming path", err.msg) || rethrow()
            nothing
        end
    end
    scheduled = refused = refused_by_copies = noted = marked = unseen_faults = after_loops = opened = 0
    for _ in 1:300
        empty!(unseen)
        open_loop[] = false
        m = MethodSpec(graph, Sequence((instruction(3) for _ in 1:rand(rng, 3:5))...))
        outputs = Tuple(rand(rng, values, 3))
        entry(c1, c2, n, more) = (x=1, x2=5, y=-1, s=0, n=n, k=0, c1=c1, c2=c2, more=more)
        valid = keys(entry(false, false, 0, false))
        program = schedule(() -> resolve_method(m; valid, outputs))
        # The pass with copies alone, which is what 0.1.91 schedules by.
        copies = schedule(() -> R._resolve_program(m, valid, outputs, :static, (), R._Scheduling(Set{Symbol}(), true)))
        refused_by_copies += isnothing(copies)
        # No method is refused that the pass with copies alone schedules.
        @test !isnothing(program) || isnothing(copies)
        if isnothing(program)
            refused += 1
            # The refusal is that of the first schedule. A schedule made anew,
            # with a computation taken back that the strict check reports,
            # never turns a program into a refusal.
            @test isnothing(schedule(() -> R._resolve_schedule(m, valid, outputs)))
            continue
        end
        scheduled += 1
        opened += open_loop[]
        # The scheduler makes no program that its own strict check calls a
        # fault: no computation made on purpose stands where every path
        # arrives with the field, as it would for two branches on one Boolean.
        # Three kinds of program are reported all the same. That of the pass
        # with copies alone is 0.1.91's, whose rule for a loop that no copy
        # sets apart computes a pure field again in the loop. After a loop on
        # a Boolean that may make no round, 0.1.91's other rule computes a pure
        # field again, and the check reports that inside another loop. And the
        # check does not see what the method makes stale with no instruction.
        # What this assertion holds is less than that sentence. It is by field
        # and not by place: a report passes if it names a pure field in a
        # method with such a loop, or a field that some copy or
        # self-assignment of the method can make stale anywhere, whatever
        # made the report. A program with the text of the pass with copies
        # alone passes with any report.
        faults = strict_faults(program)
        like_copies = !isnothing(copies) && program_text(program) == program_text(copies)
        after_loop = open_loop[] ? filter(in((:p, :w, :p2, :w2)), faults) : Symbol[]
        @test like_copies || issubset(setdiff(faults, after_loop), unseen)
        marked += like_copies && !issubset(faults, unseen)
        unseen_faults += !like_copies && !isempty(setdiff(faults, after_loop))
        after_loops += !like_copies && !isempty(after_loop)
        # A program that is not 0.1.91's, or that passes the strict check,
        # evaluates the pure kernels once more at most for each computation
        # made on purpose that its notes name. The rule after a loop has no
        # such bound: inside another loop it is one evaluation more for every
        # round of that loop.
        notes = program_notes(program)
        @test issubset(strict_faults(program), [note.quantity for note in notes if note.rule === :reported_by_strict])
        more = (like_copies && !isempty(faults)) || !isempty(after_loop) ? nothing :
            count(note -> note.rule === :computed_again, notes)
        noted += something(more, 0) > 0
        for _ in 1:4
            inputs = entry(rand(rng, Bool), rand(rng, Bool), rand(rng, 0:2), rand(rng, Bool))
            # Only computations of equations move: the statements are called
            # in the order of the method.
            if isnothing(more)
                differential(m, inputs, outputs, log; program, statements=(:update, :countdown))
            else
                differential(m, inputs, outputs, log; program, evaluated, more, statements=(:update, :countdown))
            end
        end
    end
    @test scheduled + refused == 300
    @test refused <= refused_by_copies
    # The test reaches these kinds: programs with a computation made on
    # purpose, programs with 0.1.91's mark, programs with a fault that the
    # check cannot see through, methods with a loop that may make no round,
    # and refusals. None of these methods has a report after such a loop; the
    # test set above builds one.
    @test noted > 0 && marked > 0 && unseen_faults > 0 && opened > 0 && refused > 0
    @test after_loops == 0
end

@kernel sum_of_six(u1, u2, u3, u4, u5, u6) = begin
    result = u1 + u2 + u3 + u4 + u5 + u6
end

# The loop over a list of parts that a stochastic variational iteration runs,
# as a method has it today: for each part `j` a Boolean `c_j` from the part's
# mask, and under `if c_j` the step of the part's state `x_j` and its
# contribution `e`. Before the row each part's terms `t_j` are computed, and
# after it the shared state `g` takes them. `k` parts give `k` branches after
# one another, which is where a schedule by copies doubles with each part.
# What makes the two arms of a branch differ is an equation, so the shapes
# differ in which equation there is and who reads it.
@testset "a row of k parts that a mask can skip: instructions, and which pass schedules it" begin
    log, evaluated = [], []
    double = traced_pure(evaluated, :double, PureKernel(double_value; have=(:x,), want=:result))
    total = traced_pure(evaluated, :total, PureKernel(sum_of_six; have=(:u1, :u2, :u3, :u4, :u5, :u6), want=:result))
    x(j) = Symbol(:x, j)
    m(j) = Symbol(:m, j)
    t(j) = Symbol(:t, j)
    c(j) = Symbol(:c, j)
    d(j) = Symbol(:d, j)
    z(j) = Symbol(:z, j)
    update(target, sources...) =
        Transition(target, traced(log, Symbol(:to_, target), (args...) -> (3 * sum(args) + 1) % 1000), sources)
    function row(shape, k, looped)
        quantities = Quantity.([:g, :e, :T, :history, :out])
        for j in 1:k
            append!(quantities, Quantity.([x(j), m(j), t(j), c(j)]))
        end
        reads_own = shape in (:own_after, :own_next, :own_guard)
        makes_own = shape in (:step_makes, :step_guard)
        (reads_own || makes_own) && append!(quantities, [Quantity(d(j), (x(j),), double) for j in 1:k])
        shape === :shared_pure && push!(quantities, Quantity(:h, (:g,), double))
        shape === :shared_box && push!(quantities, Quantity(:h, (:g,), traced(log, :shared, g -> g + 1)))
        # One equation over all parts, filled up to six inputs by stored values.
        shape === :holder && append!(quantities, [Quantity.(z.(k+1:6));
            Quantity(:h, (x.(1:k)..., z.(k+1:6)...), total)])
        ahead, parts, after = [], [], []
        shape === :holder && push!(ahead, update(:out, :h, :g))
        for j in 1:k
            push!(ahead, reads_own ? update(t(j), :g, x(j), m(j), d(j)) : update(t(j), :g, x(j), m(j)))
        end
        for j in 1:k
            step = reads_own ? update(x(j), x(j), t(j), d(j)) :
                shape in (:shared_pure, :shared_box) ? update(x(j), x(j), t(j), :h) : update(x(j), x(j), t(j))
            gain = makes_own ? update(:e, :e, d(j)) : update(:e, :e, x(j))
            push!(parts, Transition(c(j), traced(log, c(j), mask -> mask > 0), (m(j),)),
                Choose(c(j), Sequence(step, gain), Sequence()))
        end
        shape in (:own_after, :step_makes) && push!(after, update(:out, d.(1:k)...))
        shape in (:own_guard, :step_guard) && push!(after, Choose(:history, update(:out, d.(1:k)...), Sequence()))
        shape === :holder && push!(after, update(:out, :h, :g))
        push!(after, update(:g, :g, t.(1:k)...))
        iteration = Sequence(ahead..., parts..., after...)
        method = MethodSpec(MethodGraph(quantities), looped ? Repeat(:T, iteration) : iteration)
        valid = (:g, :e, :T, :history, :out, x.(1:k)..., m.(1:k)..., (shape === :holder ? z.(k+1:6) : ())...)
        (; method, valid, outputs=(:g, :e, :out, x.(1:k)...), locals=(t.(1:k)..., c.(1:k)...))
    end
    # The instructions of the scheduled program, and whether the pass that
    # avoids copies made it (`:first`) or the pass with copies alone (`:second`).
    function scheduled(shape, k, looped)
        (; method, valid, outputs, locals) = row(shape, k, looped)
        program = resolve_method(method; valid, outputs, locals)
        pass = R._resolve_schedule(method, valid, outputs).copies_alone ? :second : :first
        (R._program_size(program).instructions, pass)
    end
    sizes(shape, looped) = [scheduled(shape, k, looped) for k in 1:6]
    linear(a, b, pass) = [(a * k + b, pass) for k in 1:6]

    # Stored fields only, which is the text of the iteration as it stands: no
    # read depends on the path, and the program is the method.
    @test sizes(:stored, false) == linear(5, 1, :first)
    @test sizes(:stored, true) == linear(5, 2, :first)
    # Each part has an equation of its state. The terms and the step read it,
    # and a statement after the row reads all of them.
    @test sizes(:own_after, false) == linear(7, 2, :first)
    @test sizes(:own_after, true) == linear(13, 5, :first)
    # The same, read only by the terms of the next iteration.
    @test sizes(:own_next, false) == linear(6, 1, :first)
    @test sizes(:own_next, true) == linear(6, 2, :second)
    # The same, read after the row under a condition.
    @test sizes(:own_guard, false) == linear(7, 3, :first)
    @test sizes(:own_guard, true) == linear(7, 4, :second)
    # The step computes its part's equation after it writes the state, and a
    # statement after the row reads all of them.
    @test sizes(:step_makes, false) == linear(7, 2, :first)
    @test sizes(:step_makes, true) == linear(13, 5, :first)
    # The same, read after the row under a condition.
    @test sizes(:step_guard, false) == linear(7, 3, :first)
    @test sizes(:step_guard, true) == linear(7, 4, :second)
    # An equation of what all parts share, read only inside the steps: a pure
    # one is computed again in each step that runs, a black box is not.
    @test sizes(:shared_pure, false) == linear(6, 1, :first)
    @test sizes(:shared_box, false) == [(2 * (k + 1)^2 - 1, :first) for k in 1:6]
    @test sizes(:shared_box, true) == [(2 * (k + 1)^2, :first) for k in 1:6]
    # An equation of the holder over all parts, read before the row and after it.
    @test sizes(:holder, false) == linear(5, 5, :first)

    # Known limits. Inside a loop a read is never answered by computing a
    # field again, since that would be one evaluation for every round, and two
    # shapes are then scheduled by copies as in 0.1.91: the pure equation that
    # the steps share, and the equation over all parts. The program is not the
    # one of a single iteration with the loop around it. A stored field that a
    # statement updates in place of the equation needs no copy (`:stored`).
    @test sizes(:shared_pure, true) == [(2 * (k + 1)^2, :first) for k in 1:6]
    @test sizes(:holder, true) == tuple.([20, 35, 58, 97, 168, 303], :first)
    @test_broken first(scheduled(:shared_pure, 3, true)) <= first(scheduled(:shared_pure, 3, false)) + 1
    @test_broken first(scheduled(:holder, 3, true)) <= first(scheduled(:holder, 3, false)) + 1

    # Every shape gives the values of the method and calls each black box as
    # often, and a program of the first pass evaluates the pure equations once
    # more at most for each computation that its notes name.
    for shape in (:stored, :own_after, :own_next, :own_guard, :step_makes, :step_guard, :shared_pure, :shared_box, :holder),
            looped in (false, true)
        (; method, valid, outputs, locals) = row(shape, 2, looped)
        program = resolve_method(method; valid, outputs, locals)
        first_pass = !R._resolve_schedule(method, valid, outputs).copies_alone
        more = count(note -> note.rule === :computed_again, program_notes(program))
        for masks in ((1, 1), (1, -1), (-1, 1), (-1, -1)), history in (false, true), rounds in (0, 2)
            given = Dict{Symbol,Any}(:g => 1, :e => 0, :T => rounds, :history => history, :out => 0,
                :x1 => 1, :x2 => 2, :m1 => masks[1], :m2 => masks[2], (z(j) => j for j in 3:6)...)
            inputs = NamedTuple{valid}(map(n -> given[n], valid))
            if first_pass
                differential(method, inputs, outputs, log; program, evaluated, more)
            else
                differential(method, inputs, outputs, log; program)
            end
        end
    end
end

@kernel always_true() = begin
    ok = true
end
@kernel flag_and_parts(k) = begin
    flag = true
    half = div(k, 2)
    parts = divrem(k, 2)
end

@testset "a refusal names a kernel by its results when it takes several equations" begin
    kernel = PureKernel(flag_and_parts; have=(:k,), want=(:half, :parts))
    @test R._read_producer(kernel) == "the kernel returning `(half, parts)` (2 equations)"
end

# One result goes to several quantities, which take its parts, and several results go to one quantity as a tuple. A copy
# of fields makes the scheduler follow the paths, where it asks of each quantity whether its value is a literal. Up to
# 0.1.96, by reading, it asked one result for its second name there: a `BoundsError`.
@testset "a call with another number of results than quantities, where the paths are followed" begin
    graph = MethodGraph(Quantity.([:k, :a, :b, :kept]))
    kernel(want) = PureKernel(flag_and_parts; have=(:k,), want)
    function result(want, places)
        method = MethodSpec(graph, Sequence(Transition(places, kernel(want), (:k,)), R.CopyFields((:kept,), (:a,))))
        run_resolved(resolve_method(method; valid=(:k,), outputs=(places..., :kept)), 7)
    end
    @test result(:parts, (:a, :b)) == result((:parts,), (:a, :b)) == (3, 1, 3)
    @test result((:flag, :half), (:a, :b)) == (true, 3, true)
    @test result((:flag, :half), (:a,)) == ((true, 3), (true, 3))
    # A quantity holds a literal only where each quantity has a result of its own.
    literals(want, count) = Any[R._literal_bool(kernel(want), i, count) for i in 1:count]
    @test literals((:flag, :half), 2) == Any[true, nothing]
    @test all(isnothing, [literals((:flag, :half), 1); literals(:parts, 2); literals((:parts,), 2)])
    # Two branches on one Boolean, as above: no path needs `v` computed again in the second. The scheduler asks the strict
    # check, which has to answer beside such a call too. Up to 0.1.96, by reading, the check stopped at the call, `v` was
    # computed twice and `program_notes` said nothing.
    log, evaluated = [], []
    step = traced(log, :step, (y, v) -> y + v)
    double = traced_pure(evaluated, :v, PureKernel(double_value; have=(:x,), want=:result))
    branched = MethodGraph([Quantity.([:x, :y, :c, :a, :b]); Quantity(:v, (:x,), double)])
    twice = Sequence(Transition((:a, :b), kernel(:parts), (:x,)), Choose(:c, Materialize(:v), Sequence()),
        Choose(:c, Transition(:y, step, (:y, :v)), Sequence()))
    program = differential(MethodSpec(branched, twice), (x=7, y=0, c=true), (:y, :a, :b), log)
    @test length(evaluated) == 2                            # once by the method, once by the program
    @test check_program(program; strict=true) === program
    @test isempty(program_notes(program))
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

# What a refusal says, or what the call gave where it did not refuse.
function refusal(resolve)
    found = try
        resolve()
    catch err
        err
    end
    found isa ArgumentError ? sprint(showerror, found) : found
end
# The refusal of a source without an entry value that some path reads before
# that path has assigned it. Two places raise it, the read itself and the
# place where paths meet, and which of them answers is the scheduler's choice.
function refused(resolve, name)
    message = refusal(resolve)
    @test (message, message isa String && occursin("source $name", message) && occursin("has no entry value", message) &&
        occursin("Give it an entry value in `valid`", message)) == (message, true)
    message
end

@testset "a source without an entry value is the method's scratch" begin
    graph = MethodGraph([Quantity(:guard), Quantity(:n), Quantity(:x), Quantity(:scratch), Quantity(:out)])
    entry = (:guard, :n, :x, :out)
    resolved(body; valid=entry, more...) = resolve_method(MethodSpec(graph, body); valid, outputs=(:out,), more...)

    # Written on one branch and read after the branch: the other path reads it
    # unassigned. A flag at run time is no way out for a value that nothing
    # computes.
    one_arm = Sequence(Choose(:guard, Assign(:scratch, :x), Sequence()), Assign(:out, :scratch))
    refused(() -> resolved(one_arm), :scratch)
    refused(() -> resolved(one_arm; cache_mode=:auto), :scratch)
    # With an entry value it resolves, and the path that does not write it
    # returns that value.
    given = resolved(one_arm; valid=(entry..., :scratch))
    @test run_resolved(given, true, 0, 5, 0, 9) == (5,)
    @test run_resolved(given, false, 0, 5, 0, 9) == (9,)

    # Read in a round before the round assigns it: the first round reads it
    # unassigned.
    first_round = Repeat(:n, Sequence(Assign(:out, :scratch), Assign(:scratch, :x)))
    refused(() -> resolved(first_round), :scratch)
    # Assigned in a loop alone and read after it: the loop may make no round.
    after_loop = Sequence(Repeat(:n, Assign(:scratch, :x)), Assign(:out, :scratch))
    refused(() -> resolved(after_loop), :scratch)
    # An output is read at the end of every path.
    refused(() -> resolved(Sequence(); valid=(:x,)), :out)

    # Written before every read, on both branches or in every round: it
    # resolves with no list, the program takes the entry alone, and the
    # checker, which starts with the inputs and nothing else, finds no read
    # without a value. A call that lists the scratch gets the same program.
    both_arms = Sequence(Choose(:guard, Assign(:scratch, :x), SetValue(:scratch, 3)), Assign(:out, :scratch))
    each_round = Repeat(:n, Sequence(Assign(:scratch, :x), Assign(:out, :scratch)))
    for (body, runs) in ((both_arms, [(true, 0, 5, 0) => (5,), (false, 0, 5, 0) => (3,)]),
                         (each_round, [(false, 0, 5, 7) => (7,), (false, 2, 5, 7) => (5,)]))
        program = resolved(body)
        @test check_program(program) === program
        @test [run_resolved(program, args...) for (args, _) in runs] == last.(runs)
        @test program_text(resolved(body; locals=(:scratch,))) == program_text(program)
    end
    # A source that the method does not touch needs no entry value, and
    # neither does an output that every path assigns.
    straight = Sequence(Assign(:scratch, :x), Assign(:out, :scratch))
    alone = resolved(straight; valid=(:x,))
    @test check_program(alone) === alone
    @test run_resolved(alone, 5) == (5,)
    # `locals` takes the names it took: sources without an entry value.
    @test_throws "local x must be a source without an entry value" resolved(straight; locals=(:x,))
    @test_throws "duplicate local quantity" resolved(straight; locals=(:scratch, :scratch))

    # An entry whose size decided a branch when the method was built is an
    # input also where the method writes it first: the program tests the size
    # on the value it is given, so the resolve asks for it.
    sized = MethodGraph([Quantity(:x), Quantity(:scratch), Quantity(:out)];
        conditions=R._EntryCondition[R._EntryComparison(:(==), R._EntrySize(R._EntryPath(:scratch, (), ()), 0, 2), 2)])
    writes_first = MethodSpec(sized, straight)
    message = refusal(() -> resolve_method(writes_first; valid=(:x,), outputs=(:out,)))
    @test (message, message isa String && occursin("missing source quantity scratch", message)) == (message, true)
    tested = resolve_method(writes_first; valid=(:x, :scratch), outputs=(:out,))
    @test run_resolved(tested, [1, 2], [0, 0]) == ([1, 2],)
    @test_throws DimensionMismatch run_resolved(tested, [1, 2, 3], [0, 0, 0])
    # Listed in `locals` it resolves as it did, and the run refuses it.
    listed = resolve_method(writes_first; valid=(:x,), outputs=(:out,), locals=(:scratch,))
    @test_throws "scratch is no input of this program" run_resolved(listed, [1, 2])
end

@testset "a number out of the range that its method has is refused at entry" begin
    twice = PureKernel(double_value; have=(:x,), want=:result)
    range = R._EntryRange(R._EntryPath(:n, (), ()), 1:3)
    ranged = MethodGraph([Quantity(:n), Quantity(:x)]; conditions=R._EntryCondition[range])
    method = MethodSpec(ranged, Repeat(:n, Transition(:x, twice, (:x,))))
    program = resolve_method(method; valid=(:n, :x), outputs=(:x,))
    @test occursin("\n  holds at entry: n in 1:3\n", program_text(program))
    prepared = prepare_julia(program, (; n=2, x=1.0))
    kernel = prepare(resolved_kernel(program, (; n=2, x=1.0)); want=:result)
    function on_a_state(n, x)
        state = MethodState(ranged; n, x)
        run!(state, method)
        (read!(state, :x),)
    end
    ways = (on_a_state, (n, x) -> run_resolved(program, n, x),
        (n, x) -> transition!(prepared, (nothing,), nothing; inputs=(n, x)), (n, x) -> kernel(n, x))
    for run in ways
        @test only(run(1, 1.5)) == 3.0 && only(run(3, 1.5)) == 12.0
        for n in (0, 4, -1)
            @test_throws ArgumentError run(n, 1.5)
            @test_throws "n must be in 1:3" run(n, 1.5)
        end
    end
    # A value that is no integer is out of the range too.
    @test_throws "n must be in 1:3" run_resolved(program, 2.0, 1.5)
    # The method reads `x` alone here, and the program still takes `n`, to ask it.
    reads_x = MethodSpec(ranged, Transition(:x, twice, (:x,)))
    @test_throws "missing source quantity n: the method asks at entry whether n is in its range" resolve_method(reads_x;
        valid=(:x,), outputs=(:x,))
    asked = resolve_method(reads_x; valid=(:n, :x), outputs=(:x,))
    @test run_resolved(asked, 3, 1.5) == (3.0,)
    @test_throws "n must be in 1:3" run_resolved(asked, 4, 1.5)
end

@testset "an array whose length is an input has room for the number of each call" begin
    twice = PureKernel(double_value; have=(:x,), want=:result)
    for (base, fits, over, needs) in ((0, (-1, 0, 1, 5), (6, 62), ""), (2, (-1, 0, 1, 2), (3, 62, 63, 64, typemax(Int)), "2^"))
        room = R._EntryRoom(R._EntryPath(:n, (), ()), base, :rows)
        sized = MethodGraph([Quantity(:n), Quantity(:x), Quantity(:rows)]; conditions=R._EntryCondition[room])
        method = MethodSpec(sized, Transition(:x, twice, (:x,)))
        given = (; n=2, x=1.5, rows=zeros(5, 2))
        program = resolve_method(method; valid=(:n, :x, :rows), outputs=(:x,))
        @test occursin("\n  holds at entry: size(rows, 1) >= $(needs)n\n", program_text(program))
        prepared = prepare_julia(program, given)
        procedure = resolved_procedure(program, given).procedure
        RK = R.ReactiveKernels
        nonallocating = RK.prepare_nonallocating(RK.Procedures.update_in_place(procedure))
        function on_a_state(n, x, rows)
            state = MethodState(sized; n, x, rows)
            run!(state, method)
            (read!(state, :x),)
        end
        ways = (on_a_state, (args...) -> run_resolved(program, args...),
            (args...) -> transition!(prepared, (nothing,), nothing; inputs=args))
        for n in fits, run in ways
            @test only(run(n, 1.5, given.rows)) == 3.0
        end
        for n in over, run in ways
            @test_throws DimensionMismatch run(n, 1.5, given.rows)
            @test_throws "`n` is $n in this call, which needs $needs$n entries in `rows`, and the array has 5" run(n, 1.5, given.rows)
        end
        # A procedure has the words without the numbers.
        for n in fits
            @test only(nonallocating(n, 1.5, given.rows)) == 3.0
        end
        for n in over
            @test_throws DimensionMismatch nonallocating(n, 1.5, given.rows)
            @test_throws "`n` needs more entries in `rows` than the array has" nonallocating(n, 1.5, given.rows)
        end
        # A program without the array never writes one of its entries, so it asks nothing and takes no input for it.
        without = resolve_method(method; valid=(:n, :x), outputs=(:x,))
        @test run_resolved(without, last(over), 1.5) == (3.0,)
        @test !occursin("holds at entry", program_text(without))
    end
end

@testset "a copy of fields asks for a field without an equation" begin
    # `p` has an equation and takes the value of `scratch`, which has none.
    double = PureKernel(double_value; have=(:x,), want=:result)
    graph = MethodGraph([Quantity(:x), Quantity(:c), Quantity(:scratch), Quantity(:out), Quantity(:p, (:x,), double),
        Quantity(:ok, (), PureKernel(always_true; have=(), want=:ok))])
    copy_and_read = (R.CopyFields((:p,), (:scratch,)), Assign(:out, :p))
    copies = MethodSpec(graph, Sequence(copy_and_read...))
    # With an entry value the program copies it, as the method does on a state.
    given = differential(copies, (x=2, c=true, scratch=7, out=0), (:out,), [])
    @test run_resolved(given, 2, true, 7, 0) == (7,)
    # Without one there is nothing to copy, and the copy is a read. Before,
    # the scheduler left the copy out and the program returned `2x`.
    refused(() -> resolve_method(copies; valid=(:x, :c, :out), outputs=(:out,)), :scratch)
    # Copied where only one branch has assigned it: refused as any such read.
    one_arm = MethodSpec(graph, Sequence(Choose(:c, Assign(:scratch, :x), Sequence()), copy_and_read...))
    refused(() -> resolve_method(one_arm; valid=(:x, :c, :out), outputs=(:out,)), :scratch)
    # The outer condition is known. The block that reads scratch cannot
    # move that read into the arms of the inner branch.
    hidden = MethodSpec(graph, Sequence(
        Choose(:ok, Choose(:c, Assign(:scratch, :x), Sequence()), Sequence()), Assign(:out, :scratch)))
    message = refused(() -> resolve_method(hidden; valid=(:x, :c, :out), outputs=(:out,)), :scratch)
    @test occursin("Only some paths at method/1 Choose/yes/1 Choose assign this value before it is read.", message)
    @test endswith(message, "In the compiled method source scratch has no entry value.")
    # Assigned on both branches, it is copied with no entry value.
    both_arms = MethodSpec(graph, Sequence(Choose(:c, Assign(:scratch, :x), SetValue(:scratch, 3)), copy_and_read...))
    program = resolve_method(both_arms; valid=(:x, :c, :out), outputs=(:out,))
    @test [run_resolved(program, 5, c, 0) for c in (true, false)] == [(5,), (3,)]
end

@testset "a first pass that avoided no copy is not scheduled a second time" begin
    # A branch whose condition is known is scheduled as its one arm, and a join
    # inside that arm is out of reach of the block that reads after it. The
    # pass that avoids copies ends at that read. It has answered no read by
    # then, so up to there it is the pass with copies alone, and that pass goes
    # on from the read. Before, it scheduled the method again from the start:
    # the blocks of the first pass came on top of those counted here.
    log = []
    graph = MethodGraph([Quantity(:x), Quantity(:c), Quantity(:s),
        Quantity(:ok, (), PureKernel(always_true; have=(), want=:ok)),
        Quantity(:p, (:x,), PureKernel(double_value; have=(:x,), want=:result)),
        Quantity(:a, (:x,), traced(log, :a, x -> x + 1))])
    inside(name) = MethodSpec(graph, Sequence(Choose(:ok, Choose(:c, Materialize(name), Sequence()), Sequence()),
        Assign(:s, name)))
    valid, outputs = (:x, :c, :s), (:s,)
    # The program as text, or the refusal, and the blocks scheduled for it.
    function scheduled(m, how, cache_mode=:static)
        found = refusal(() -> R._resolve_program(m, valid, outputs, cache_mode, (), how))
        (found isa String ? found : program_text(found), how.blocks[])
    end
    alone() = R._Scheduling(Set{Symbol}(), true)

    # A pure field: the pass with copies alone marks it at the read and
    # schedules once more. Two schedules, as with copies alone from the start.
    marked = inside(:p)
    @test R._resolve_schedule(marked, valid, outputs).copies_alone
    @test scheduled(marked, R._Scheduling()) == scheduled(marked, alone())
    program = resolve_method(marked; valid, outputs)
    @test [run_resolved(program, 3, c, 0) for c in (true, false)] == [(6,), (6,)]

    # A black box is not marked: the method is refused after one schedule, and
    # with flags it is scheduled once more. The same again.
    boxed = inside(:a)
    message = first(scheduled(boxed, R._Scheduling()))
    @test occursin("the binding `a` is current depends on the incoming path", message)
    @test occursin("Choose", message)
    @test endswith(message, "In the compiled method this quantity is `a`.")
    @test scheduled(boxed, R._Scheduling()) == scheduled(boxed, alone())
    @test scheduled(boxed, R._Scheduling(), :auto) == scheduled(boxed, alone(), :auto)
    flagged = resolve_method(boxed; valid, outputs, cache_mode=:auto)
    for c in (true, false)
        empty!(log)
        @test run_resolved(flagged, 3, c, 0) == (4,)
        @test log == [(:a, (3,))]
    end

    # A field with a second producer in front of such a join. Neither pass can
    # schedule the second producer there, so the first pass notes the field's
    # name and schedules once more, which is no parting, and it ends at the
    # read of the joint result. The pass with copies alone takes the name with
    # it and goes on from that read: three schedules, as with copies alone
    # from the start. Without the name it meets the second producer once more,
    # notes the field for itself and makes a fourth schedule: the same
    # program, and more blocks than copies alone from the start take.
    supplied = MethodGraph([Quantity(:x), Quantity(:c), Quantity(:s),
        Quantity(:ok, (), PureKernel(always_true; have=(), want=:ok)),
        Quantity(:joint, (:x,), PureKernel(double_value; have=(:x,), want=:result)),
        Quantity(:field, (:joint,), PureKernel(double_value; have=(:x,), want=:result)),
        Quantity(:second, (:x,), binding(:second, x -> 4x))])
    handed = MethodSpec(supplied, Sequence(Choose(:ok, Choose(:c, Materialize(:joint), Sequence()), Sequence()),
        R.Supply(:field, :joint, :second), Assign(:s, :field)))
    @test R._resolve_schedule(handed, valid, outputs).copies_alone
    @test scheduled(handed, R._Scheduling()) == scheduled(handed, alone())
    program = resolve_method(handed; valid, outputs)
    @test [run_resolved(program, 3, c, 0) for c in (true, false)] == [(12,), (12,)]
end

@testset "the NUTS forms and the step-size search resolve without a list of their scratch" begin
    target = BlackBoxKernel(:eval; native=NativeBinding((q, c) -> (-sum(abs2, q) / 2, -q)))
    # The search has its entry by name. The rest of its sources is its
    # workspace, which a call had to list before 0.1.94.
    search = nuts_step_size_search_method(; value_and_gradient=target)
    valid, outputs = nuts_step_size_search_inputs(search), nuts_step_size_search_outputs(search)
    workspace = nuts_step_size_search_locals(search)
    @test !isempty(workspace)
    program = resolve_method(search; valid, outputs)
    @test check_program(program) === program
    # The list changes nothing: `resolve_method` checks its names and does not
    # hand it on.
    @test (program_text(resolve_method(search; valid, outputs, locals=workspace)) == program_text(program)) === true

    # The entry of a form: of the values it can be given, those that some path
    # of its program reads before it writes them, read off the schedule that
    # is given them all, and those whose size or type decided a branch when
    # the form was built, which the program tests at every call.
    function read_first(m, every, outputs)
        found = R._resolve_schedule(m, every, outputs)
        flow = R._flow!(IdDict{R.ResolvedInstruction,R._ValueFlow}(), found.storage, found.body)
        live = R._live_in(flow, Set{Symbol}(outputs))
        tested = R._condition_entries(m.graph)
        Tuple(n for n in every if n in live || n in tested)
    end
    forms = ("transition" => (reactive_nuts_method(; value_and_gradient=target), nuts_inputs, nuts_outputs),
        "segment" => (nuts_segment_method(; value_and_gradient=target), nuts_segment_inputs, nuts_segment_outputs),
        "leaf" => (nuts_advance_method(; value_and_gradient=target), nuts_advance_inputs, nuts_advance_outputs))
    for (form, (m, inputs, results)) in forms
        # What a form can be given: its list of inputs, which names every
        # source or the entry alone, and every source.
        sources = Tuple(q.name for q in m.graph.quantities if isnothing(q.kernel))
        every, outputs = Tuple(union(inputs(m), sources)), results(m)
        valid = read_first(m, every, outputs)
        scratch = Tuple(n for n in sources if n ∉ valid)
        # Every form has scratch, and none of it needs a place in the call:
        # the checker starts with the values of `valid` and nothing else.
        @test (form, isempty(scratch)) == (form, false)
        program = resolve_method(m; valid, outputs)
        @test check_program(program) === program
        # The form's own list names what its program reads first.
        @test (form, setdiff(valid, inputs(m))) == (form, Symbol[])
    end
end

@testset "a resolve with a form's list of inputs takes the schedule that the list was read off" begin
    target = BlackBoxKernel(:eval; native=NativeBinding((q, c) -> (-sum(abs2, q) / 2, -q)))
    # The transition under each stopping rule: the first is the default,
    # DynamicHMC's. (A method with an observer and one with a layer are
    # compared in test/extensions.jl, which has the texts of both.)
    forms = ("transition" => (reactive_nuts_method(; value_and_gradient=target), nuts_inputs, nuts_outputs),
        "transition, Stan's rule" => (reactive_nuts_method(; value_and_gradient=target, rule=:stan), nuts_inputs, nuts_outputs),
        "transition, BlackJAX's rule" => (reactive_nuts_method(; value_and_gradient=target, rule=:blackjax), nuts_inputs, nuts_outputs),
        "segment" => (nuts_segment_method(; value_and_gradient=target), nuts_segment_inputs, nuts_segment_outputs),
        "leaf" => (nuts_advance_method(; value_and_gradient=target), nuts_advance_inputs, nuts_advance_outputs))
    for (form, (m, inputs, results)) in forms
        # The list is read off a schedule that is given every source, and that
        # schedule is kept with the list.
        valid, outputs = inputs(m), results(m)
        kept = R._kept_schedule(m, valid, outputs)
        @test (form, kept isa R._KeptSchedule) == (form, true)
        kept isa R._KeptSchedule || continue
        # The program of the kept schedule is the one of a schedule made for the
        # list, and no block is scheduled for it.
        anew, taken = R._Scheduling(), R._Scheduling()
        scheduled = R._resolve_program(m, valid, outputs, :static, (), anew)
        finished = R._resolve_program(m, valid, outputs, :static, (), taken, kept)
        @test (form, anew.blocks[] > 0, taken.blocks[]) == (form, true, 0)
        @test (form, program_text(finished) == program_text(scheduled)) == (form, true)
        @test check_program(finished) === finished
        # `resolve_method` finds it by the method, the list and the outputs.
        @test (form, program_text(resolve_method(m; valid, outputs)) == program_text(scheduled)) == (form, true)
        # Nothing is kept for other outputs, for another list, or for another
        # method of the same text, which is scheduled for itself.
        @test (form, isnothing(R._kept_schedule(m, valid, outputs[1:1]))) == (form, true)
        @test (form, isnothing(R._kept_schedule(m, valid[2:end], outputs))) == (form, true)
        again = form == "transition" ? reactive_nuts_method(; value_and_gradient=target) : nothing
        isnothing(again) || @test isnothing(R._kept_schedule(again, valid, outputs))
    end
end

end
