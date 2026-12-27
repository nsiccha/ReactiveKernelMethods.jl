module TestBankSharing

# A prepared Julia method keeps the values of names whose lifetimes do not
# overlap in one array (`src/julia_banks.jl`; snag prepared-transit-dd609b0c,
# follow-up 1). Every result must still be the interpreter's.
using Test, Random
using ReactiveKernelMethods
using ReactiveKernels: @kernel
import ReactiveKernelMethods as R

box(name, f) = BlackBoxKernel(name; native=NativeBinding(f), jax=JAXBinding("fixture", String(name)))
sequence(xs...) = R.ResolvedSequence(xs...)
sources(names...) = MethodGraph(Quantity[Quantity(s) for s in names])
call(out, k, ins...) = R.ResolvedCall((out,), k, ins)
function warmbytes(ws, out, args::T) where T
    transition!(ws, out, nothing, args...)
    @allocated transition!(ws, out, nothing, args...)
end
# The distinct arrays a workspace's banks hold.
arrays(ws) = unique(objectid, [b for b in values(ws.banks) if b isa Array])
bank(ws, name) = getproperty(ws.banks, Symbol(name, :_buffer))

@kernel shift(a) = begin
    r = a .+ 1.0
end
@kernel twice(a) = begin
    r = a .* 2.0
end
@kernel mix(a, b) = begin
    r = a .* 0.5 .+ b
end
const SHIFT = PureKernel(shift; have=(:a,), want=:r)
const TWICE = PureKernel(twice; have=(:a,), want=:r)
const MIX = PureKernel(mix; have=(:a, :b), want=:r)

@testset "names whose values are never needed at once share one array" begin
    # a = x .+ 1; b = 2a; c = b .+ 1; y = c .* 0.5 .+ x: `a` is dead once `b`
    # is written and `b` once `c` is, so `c` takes `a`'s array and `y` `b`'s.
    names = (:x, :a, :b, :c, :y)
    method = R.ResolvedMethod(sources(names...), (:x,), (:y,), sequence(
        call(:a, SHIFT, :x), call(:b, TWICE, :a), call(:c, SHIFT, :b), call(:y, MIX, :c, :x)))
    x = collect(1.0:6.0)
    ws = prepare_julia(method, (; x, a=x, b=x, c=x, y=x))
    @test bank(ws, :a) === bank(ws, :c)
    @test bank(ws, :b) === bank(ws, :y)
    @test bank(ws, :a) !== bank(ws, :b)
    @test length(arrays(ws)) == 2
    out = (similar(x),)
    @test transition!(ws, out, nothing, x) == run_resolved(method, x) == ((2 .* (x .+ 1) .+ 1) .* 0.5 .+ x,)
    @test x == collect(1.0:6.0)
    @test warmbytes(ws, out, (x,)) == 0
    # A kernel may write its result while it reads its arguments, so a result
    # never shares with what its own instruction reads.
    for (instruction, read) in ((2, :a), (3, :b), (4, :c))
        written = method.body.instructions[instruction].outputs[1]
        @test bank(ws, written) !== bank(ws, read)
    end
end

@testset "a value carried around a loop keeps its array through the body" begin
    # `s` is read at the top of every iteration and written at its end; `t`
    # lives only inside; `u` is dead before the loop starts.
    names = (:x, :n, :i, :u, :s, :t, :y)
    body = sequence(call(:t, TWICE, :s), call(:s, MIX, :t, :x))
    method = R.ResolvedMethod(sources(names...), (:x, :n), (:s, :y), sequence(
        call(:u, SHIFT, :x), call(:s, TWICE, :u),
        R.ResolvedRepeat(:n, :i, body, (:s,)),
        call(:y, SHIFT, :s)))
    x = [0.5, -1.0, 2.0]
    ws = prepare_julia(method, (; x, n=0, i=0, u=x, s=x, t=x, y=x))
    @test bank(ws, :s) !== bank(ws, :t)
    @test bank(ws, :u) !== bank(ws, :s)
    @test bank(ws, :u) === bank(ws, :t)
    out = (similar(x), similar(x))
    for n in 0:3
        @test transition!(ws, out, nothing, x, n) == run_resolved(method, x, n)
        @test warmbytes(ws, out, (x, n)) == 0
    end
end

@testset "the arms of a branch share what neither needs after it" begin
    names = (:x, :flag, :p, :r, :q)
    method = R.ResolvedMethod(sources(names...), (:x, :flag), (:q,), sequence(
        R.ResolvedIf(:flag, sequence(call(:p, SHIFT, :x), call(:q, TWICE, :p)),
            sequence(call(:r, TWICE, :x), call(:q, MIX, :r, :x)), (:q,))))
    x = [1.0, 2.0]
    ws = prepare_julia(method, (; x, flag=true, p=x, r=x, q=x))
    @test bank(ws, :p) === bank(ws, :r)
    @test bank(ws, :q) !== bank(ws, :p)
    out = (similar(x),)
    for flag in (true, false)
        @test transition!(ws, out, nothing, x, flag) == run_resolved(method, x, flag)
        @test warmbytes(ws, out, (x, flag)) == 0
    end
end

@testset "a name updated from itself keeps its spare while it is live" begin
    # `s = 2s` stages in the spare and swaps; the swapped pair stays `s`'s.
    names = (:x, :n, :i, :s, :t, :y)
    method = R.ResolvedMethod(sources(names...), (:x, :n), (:y,), sequence(
        call(:s, SHIFT, :x),
        R.ResolvedRepeat(:n, :i, sequence(R.ResolvedCall((:s,), box(:double, s -> 2s), (:s,))), (:s,)),
        call(:t, SHIFT, :s), call(:y, MIX, :t, :x)))
    x = [1.0, 3.0]
    ws = prepare_julia(method, (; x, n=0, i=0, s=x, t=x, y=x))
    s, spare = bank(ws, :s), ws.banks.s_spare
    @test s !== spare
    # `t` is written as `s` is read for the last time; `y` once `s` is dead.
    @test bank(ws, :t) !== s && bank(ws, :t) !== spare
    @test bank(ws, :y) === s || bank(ws, :y) === spare
    out = (similar(x),)
    for n in 0:3
        @test transition!(ws, out, nothing, x, n) == run_resolved(method, x, n)
    end
end

@kernel flip(a) = begin
    r = reverse(a)
end
const FLIP = PureKernel(flip; have=(:a,), want=:r)
@testset "an entry input updated from its argument needs no spare" begin
    # `s = f(s)` reads the caller's argument, which no bank holds, so `s`'s
    # bank takes the update. Once a write can have reached `s`, an update
    # stages in the spare. (A pointwise kernel such as `TWICE` updates in place
    # and needs no spare either way.)
    double = box(:double, s -> 2s)
    names = (:s, :n, :i, :flag, :y)
    s = [1.0, -2.0, 3.0]
    for kernel in (double, FLIP)
        straight = R.ResolvedMethod(sources(names...), (:s,), (:s,), sequence(R.ResolvedCall((:s,), kernel, (:s,))))
        ws = prepare_julia(straight, (; s))
        @test !haskey(ws.banks, :s_spare)
        out = (similar(s),)
        @test transition!(ws, out, nothing, s) == run_resolved(straight, s) == (invoke_kernel(kernel, s),)
        @test s == [1.0, -2.0, 3.0]
        kernel === FLIP && @test warmbytes(ws, out, (s,)) == 0
    end
    # In a loop the second iteration reads the bank: the spare stays.
    looped = R.ResolvedMethod(sources(names...), (:s, :n), (:s,), sequence(
        R.ResolvedRepeat(:n, :i, sequence(R.ResolvedCall((:s,), double, (:s,))), (:s,))))
    ws = prepare_julia(looped, (; s, n=0, i=0))
    @test haskey(ws.banks, :s_spare)
    out = (similar(s),)
    for n in 0:3
        @test transition!(ws, out, nothing, s, n) == run_resolved(looped, s, n) == (2.0^n .* s,)
    end
    # After a branch that may have written `s`, the next update stages; the
    # branch's own update reads the argument.
    branched = R.ResolvedMethod(sources(names...), (:s, :flag), (:s, :y), sequence(
        R.ResolvedIf(:flag, sequence(R.ResolvedCall((:s,), double, (:s,))), sequence(), (:s,)),
        R.ResolvedCall((:s,), double, (:s,)), call(:y, SHIFT, :s)))
    ws = prepare_julia(branched, (; s, flag=true, y=s))
    @test haskey(ws.banks, :s_spare)
    out = (similar(s), similar(s))
    for flag in (true, false)
        @test transition!(ws, out, nothing, s, flag) == run_resolved(branched, s, flag)
    end
    @test s == [1.0, -2.0, 3.0]
end

# RK's prepared kernel reads its entry argument in its bank's array type.
@kernel shifted(x::Vector{Float64}) = begin
    y::Vector{Float64} = x .+ 1
    return y
end
@testset "an argument converted for a kernel keeps apart from the bank its update writes" begin
    step = PureKernel(shifted; have=(:x,), want=:y)
    method = R.ResolvedMethod(sources(:x, :y), (:x,), (:x,), sequence(R.ResolvedCall((:x,), step, (:x,))))
    x = [1.0, 2.0, 5.0]
    ws = prepare_julia(method, (; x, y=x))
    @test !haskey(ws.banks, :x_spare)
    entry = only(b for b in ws.banks if b isa R._LazyBank)
    out = (similar(x),)
    reversed = view(x, lastindex(x):-1:firstindex(x))
    for arg in (x, reversed)
        # The interpreter's kernel accepts only the declared Vector.
        @test transition!(ws, out, nothing, arg) == run_resolved(method, collect(arg)) == (arg .+ 1,)
        @test warmbytes(ws, out, (arg,)) == 0
    end
    @test entry.value isa Vector{Float64} && entry.value !== ws.banks.x_buffer
    @test x == [1.0, 2.0, 5.0]
end

# An empty method can already have a wide live set. Include one big
# publication, many stores whose values all survive, and a long chain
# of which only the last value is needed, so one copy is left.
function copies(shape, n)
    v = [Symbol(:v, i) for i in 1:n]
    inputs = shape in (:entry, :parallel) ? ntuple(i -> Symbol(:x, i), n) : (:x,)
    outputs = shape === :entry ? inputs : shape === :chain ? (last(v),) : Tuple(v)
    body = if shape === :entry
        sequence()
    elseif shape === :parallel
        sequence(R.ResolvedPublish(outputs, inputs))
    else
        R.ResolvedSequence(R.ResolvedInstruction[R.ResolvedPublish((v[i],),
            (shape === :chain && i > 1 ? v[i-1] : :x,)) for i in 1:n])
    end
    names = shape === :entry ? inputs : (inputs..., v...)
    method = R.ResolvedMethod(sources(names...), inputs, outputs, body)
    method, NamedTuple{names}(ntuple(i -> fill(Float64(i), 3), length(names)))
end
function entrybytes(ws, out, args)
    @allocated transition!(ws, out, nothing; inputs=args)
end
function prepbytes(method, proto)
    prepare_julia(method, proto)
    @allocated prepare_julia(method, proto)
end

@testset "preparing $shape copies" for shape in (:entry, :parallel, :fanout, :chain)
    # Eight times as many names. Leave room for dictionary growth and
    # sorting, but not a table or generated check per pair (64 times).
    small = prepbytes(copies(shape, 16)...)
    large = prepbytes(copies(shape, 128)...)
    @test large < 24small
    method, proto = copies(shape, 40)
    ws = prepare_julia(method, proto)
    @test length(arrays(ws)) == (shape === :entry ? 0 : shape === :chain ? 1 : 40)
    args = map(n -> proto[n], method.inputs)
    out = map(n -> similar(proto[n]), method.outputs)
    @test transition!(ws, out, nothing; inputs=args) == run_resolved(method, args...)
    @test entrybytes(ws, out, args) == 0
    if length(out) > 1
        duplicate = Base.setindex(out, first(out), length(out))
        @test_throws ArgumentError transition!(ws, duplicate, nothing; inputs=args)
        aliases = Base.setindex(out, first(args), length(out))
        @test_throws ArgumentError transition!(ws, aliases, nothing; inputs=args)
        @test transition!(ws, out, nothing; inputs=args) == run_resolved(method, args...)
    end
end

@testset "check overlapping array leaves before writing" begin
    method = R.ResolvedMethod(sources(:x, :y), (:x, :y), (:x, :y), sequence())
    x, y = [1., 2.], [3., 4.]
    ws = prepare_julia(method, (; x, y))
    parent = zeros(4)
    left, right, middle = view(parent, 1:2), view(parent, 3:4), view(parent, 2:3)
    @test_throws ArgumentError transition!(ws, (left, middle), nothing, x, y)
    @test_throws ArgumentError transition!(ws, (x, right), nothing, middle, y)
    @test_throws ArgumentError transition!(ws, (left, right), nothing, x, left)
    @test parent == zeros(4)
    @test transition!(ws, (left, right), nothing, x, y) == (x, y)
    @test warmbytes(ws, (left, right), (x, y)) == 0
    # Inputs can alias one another.
    @test transition!(ws, (left, right), nothing, x, x) == (x, x)
    a, b = Float64[], Float64[]
    emptyws = prepare_julia(method, (; x=a, y=b))
    if Base.mightalias(a, a)
        @test_throws ArgumentError transition!(emptyws, (a, a), nothing, b, b)
    else
        @test transition!(emptyws, (a, a), nothing, b, b) == (b, b)
    end
end

@testset "a value read only at the start of each iteration stays live until the back edge" begin
    names = (:x, :s, :y, :t, :n, :i, :ok)
    # The last static read of s comes before the write to t. The next
    # iteration must see s unchanged, even if it is dead on loop exit.
    iter = sequence(call(:y, SHIFT, :s), call(:t, TWICE, :x))
    start = sequence(call(:s, SHIFT, :x), call(:y, SHIFT, :s))
    test = sequence(call(:ok, box(:less, (<)), :i, :n))
    step = call(:i, box(:inc, i -> i+1), :i)
    programs = (sequence(start, R.ResolvedRepeat(:n, :i, iter, (:y,))),
                sequence(R.ResolvedPeelRepeat(:n, :i, start, iter, (:y,), start, sequence(), (:y,))),
                sequence(start, R.ResolvedWhile(test, :ok, sequence(iter, step), (:i, :y))))
    x = [0.5, 2.0]
    for program in programs
        method = R.ResolvedMethod(sources(names...), (:x, :n, :i), (:y,), program)
        ws = prepare_julia(method, (; x, n=0, i=0, ok=true, s=x, y=x, t=x))
        @test bank(ws, :t) !== bank(ws, :s)
        for n in (0, 1, 3)
            @test transition!(ws, (similar(x),), nothing, x, n, 0) == run_resolved(method, x, n, 0)
        end
    end
end

@testset "a round that every trip runs makes a value that only what follows the loop reads" begin
    # `s` has no value before the loop. Each round makes it anew, and the code
    # after the last round reads it. `t` is read inside its round only.
    # `u` is first written after the round's last read of `s`, while `t` is
    # still needed. Within a round `u` can therefore take the array of `s`, and
    # only the read of `s` after the loop keeps the two apart. The control is
    # the same program without that read, where the two share one array.
    names = (:x, :n, :i, :y, :t, :s, :u, :r)
    round() = sequence(call(:t, TWICE, :y), call(:s, SHIFT, :t), call(:y, MIX, :s, :x), call(:u, TWICE, :y),
        call(:y, MIX, :u, :t))
    x = [0.5, 2.0]
    function prepared(reads_s)
        after = reads_s ? call(:r, MIX, :y, :s) : call(:r, TWICE, :y)
        loop = R.ResolvedPeelRepeat(:n, :i, round(), round(), reads_s ? (:y, :s) : (:y,), sequence(call(:r, TWICE, :y)),
            sequence(after), (:r,))
        # A name of its own: `method` would be the test set's variable below.
        program = R.ResolvedMethod(sources(names...), (:x, :n), (:r,), sequence(call(:y, SHIFT, :x), loop))
        program, prepare_julia(program, (; x, n=0, i=0, y=x, t=x, s=x, u=x, r=x))
    end
    method, ws = prepared(true)
    # The driver assigns `t` at one place: it has the round once.
    @test count(r"\bt = ", string(julia_expr(ws))) == 1
    @test allunique(objectid.([bank(ws, :y), bank(ws, :s), bank(ws, :t)]))
    @test bank(ws, :u) !== bank(ws, :s)
    control, sharing = prepared(false)
    @test bank(sharing, :u) === bank(sharing, :s)
    for (program, driver) in ((method, ws), (control, sharing)), n in (0, 1, 3)
        @test transition!(driver, (similar(x),), nothing, x, n) == run_resolved(program, x, n)
        @test warmbytes(driver, (similar(x),), (x, n)) == 0
    end
end

# `src/forward_copies.jl`: a value that passes through several names is copied
# only where a later write needs it.
published(body) = (n = Ref(0); R._each_instruction(i -> i isa R.ResolvedPublish && (n[] += length(i.destinations)), body); n[])
forwarded(method, protos; data=Set{Symbol}()) = R.ResolvedMethod(method.graph, method.inputs, method.outputs,
    R._without_needless_copies(method.graph, method.body, method.outputs, Dict{Symbol,Any}(pairs(protos)), data))
copy_to(ds::Tuple, ss::Tuple) = R.ResolvedPublish(ds, ss)
copy_to(d, s) = copy_to((d,), (s,))
@testset "a needless copy is not made" begin
    x = [1.0, -2.0]
    names = (:x, :n, :i, :flag, :a, :b, :c, :s, :y)
    protos = (; x, n=2, i=0, flag=true, a=x, b=x, c=x, s=x, y=x)
    resolved(outputs, steps...) = R.ResolvedMethod(sources(names...), (:x, :flag, :n), outputs, sequence(steps...))
    function left(method, protos=protos; data=Set{Symbol}())
        next = forwarded(method, protos; data)
        for flag in (true, false), n in 0:3
            @test run_resolved(next, x, flag, n) == run_resolved(method, x, flag, n)
        end
        published(next.body)
    end
    # Through the argument and the result of a function.
    @test left(resolved((:y,), copy_to(:a, :x), call(:s, SHIFT, :a), copy_to(:b, :s), copy_to(:c, :b), call(:y, TWICE, :c))) == 0
    # The copy keeps a value that is replaced before its last use.
    @test left(resolved((:y,), call(:s, SHIFT, :x), copy_to(:a, :s), call(:s, TWICE, :s), call(:y, MIX, :a, :s))) == 1
    # Both names are written at once: `a` and `b` trade values.
    @test left(resolved((:a, :b), call(:a, SHIFT, :x), call(:b, TWICE, :x), copy_to((:a, :b), (:b, :a)), call(:a, SHIFT, :a))) == 2
    # One arm replaces the original, so the read after the branch needs the copy.
    replaced = R.ResolvedIf(:flag, sequence(call(:s, TWICE, :s)), sequence(), (:s,))
    @test left(resolved((:y,), call(:s, SHIFT, :x), copy_to(:a, :s), replaced, call(:y, MIX, :a, :s))) == 1
    # Both arms make the same copy.
    either = R.ResolvedIf(:flag, sequence(copy_to(:a, :x)), sequence(copy_to(:a, :x)), (:a,))
    @test left(resolved((:y,), either, call(:y, SHIFT, :a))) == 0
    # From the second pass on, `a` is not `x`. What no pass writes stays known.
    step = sequence(call(:y, MIX, :a, :b), call(:a, TWICE, :a))
    @test left(resolved((:y,), call(:y, SHIFT, :x), copy_to(:a, :x), copy_to(:b, :x), R.ResolvedRepeat(:n, :i, step, ()))) == 1
    # A loop that hands a value to itself only looks as if it wrote it.
    same = sequence(copy_to(:b, :a), call(:y, MIX, :b, :y), copy_to(:a, :b))
    @test left(resolved((:y,), call(:y, SHIFT, :x), copy_to(:a, :x), R.ResolvedRepeat(:n, :i, same, ()))) == 0
    # A round that every trip runs stays one round. On the first trip `a` is
    # `x`, and reading `x` there would make the first round other code. The
    # copy that stands inside the round goes.
    every() = sequence(call(:y, MIX, :a, :y), copy_to(:b, :y), call(:a, TWICE, :b))
    exits = resolved((:y,), call(:y, SHIFT, :x), copy_to(:a, :x),
        R.ResolvedPeelRepeat(:n, :i, every(), every(), (:y, :a), sequence(), sequence(call(:y, SHIFT, :y)), (:y,)))
    @test left(exits) == 1
    @test R._rounds_alike(only(i for i in forwarded(exits, protos).body.instructions if i isa R.ResolvedPeelRepeat))
    # A name of another type or shape keeps its own storage, and a data input
    # is borrowed, not copied.
    plain = resolved((:y,), copy_to(:a, :x), call(:y, SHIFT, :a))
    @test left(plain) == 0
    @test left(plain, merge(protos, (; a=view(x, 1:2)))) == 1
    @test left(plain; data=Set((:x,))) == 1
    # Without a copy to remove, the program is the same object.
    busy = resolved((:y,), call(:s, SHIFT, :x), call(:y, TWICE, :s))
    @test forwarded(busy, protos).body === busy.body
end
@testset "an array that takes entries is updated where it is" begin
    # `rows` starts as a copy, which the first arm fills by columns.
    rows, x = [1.0 2.0; 3.0 4.0], [5.0, 6.0]
    write_column = R.ResolvedCall((:rows,), R._ReplaceSlice{2}(1), (:rows, :i, :x))
    method = R.ResolvedMethod(sources(:start, :x, :flag, :i, :rows), (:start, :x, :flag, :i), (:rows,), sequence(
        copy_to(:rows, :start), R.ResolvedIf(:flag, sequence(write_column), sequence(), (:rows,))))
    protos = (; start=rows, x, flag=true, i=1, rows)
    next = forwarded(method, protos)
    @test only(last(next.body.instructions).yes.instructions).inputs == (:rows, :i, :x)
    ws = prepare_julia(method, protos)
    for flag in (true, false), i in 1:2
        @test transition!(ws, (similar(rows),), nothing, rows, x, flag, i) == run_resolved(method, rows, x, flag, i)
    end
end

# Random programs over vectors: calls through inlined arithmetic and through
# black boxes, copies, branches, three kinds of loop and self-updates. Each defines a
# name before reading it on every path. The prepared driver must agree with the
# interpreter on every input.
const BOX_MIX = box(:boxmix, (a, b) -> a .* 0.25 .- b)
const BOX_NEG = box(:boxneg, a -> 1.0 .- a)
function random_program(rng, temporaries=8, depth=2)
    vectors = Symbol[Symbol(:t, k) for k in 1:temporaries]
    names = (:x1, :x2, :flag, :n, :i, :go, :pass0, :pass1, vectors...)
    pick(available) = rand(rng, collect(available))
    function block(available::Set{Symbol}, level, length)
        instructions = R.ResolvedInstruction[]
        for _ in 1:length
            r = rand(rng)
            out = rand(rng, vectors)
            if level < depth && r < 0.15
                yes, ydef = block(copy(available), level + 1, rand(rng, 1:3))
                no, ndef = block(copy(available), level + 1, rand(rng, 1:3))
                push!(instructions, R.ResolvedIf(:flag, yes, no, Tuple(union(ydef, ndef))))
                union!(available, intersect(ydef, ndef))
            elseif level < depth && r < 0.3
                pass, _ = block(copy(available), level + 1, rand(rng, 1:3))
                form = rand(rng, 1:3)
                if form == 1
                    push!(instructions, R.ResolvedRepeat(:n, :i, pass, ()))
                elseif form == 2
                    counter = Symbol(:pass, level)
                    push!(instructions, R.ResolvedConst(counter, 0), R.ResolvedWhile(
                        sequence(call(:go, box(:less, <), counter, :n)), :go,
                        sequence(pass, call(counter, box(:inc, k -> k + 1), counter)), ()))
                else
                    first_pass, _ = block(copy(available), level + 1, rand(rng, 1:2))
                    empty, _ = block(copy(available), level + 1, rand(rng, 1:2))
                    finish, _ = block(copy(available), level + 1, rand(rng, 1:2))
                    push!(instructions, R.ResolvedPeelRepeat(:n, :i, first_pass, pass, (), empty, finish, ()))
                end
            elseif r < 0.4
                pair = Tuple(unique((out, rand(rng, vectors))))
                push!(instructions, R.ResolvedPublish(pair, map(_ -> pick(available), pair)))
                union!(available, pair)
            elseif r < 0.45
                push!(instructions, R.ResolvedPublish((out,), (pick(available),)))
                push!(available, out)
            elseif r < 0.55 && out in available
                push!(instructions, R.ResolvedCall((out,), BOX_NEG, (out,)))
            else
                kernel = rand(rng, (SHIFT, TWICE, MIX, BOX_MIX, BOX_NEG))
                arity = kernel === MIX || kernel === BOX_MIX ? 2 : 1
                push!(instructions, R.ResolvedCall((out,), kernel, Tuple(pick(available) for _ in 1:arity)))
                push!(available, out)
            end
        end
        defined = Set{Symbol}(n for n in available if n in vectors)
        R.ResolvedSequence(instructions), defined
    end
    available = Set{Symbol}((:x1, :x2))
    body, _ = block(available, 0, rand(rng, 4:12))
    readable = filter(n -> n in vectors, collect(available))
    outputs = isempty(readable) ? (:x1,) : Tuple(unique(rand(rng, readable, rand(rng, 1:3))))
    R.ResolvedMethod(sources(names...), (:x1, :x2, :flag, :n), outputs, body)
end

program_protos(x1, x2) =
    (; x1, x2, flag=true, n=0, i=0, go=true, pass0=0, pass1=0, (Symbol(:t, k) => x1 for k in 1:8)...)

@testset "random programs keep their values without the needless copies" begin
    rng = Xoshiro(20261223)
    removed = 0
    for trial in 1:3000
        method = random_program(rng, 5, 2)
        x1, x2 = randn(rng, 3), randn(rng, 3)
        next = forwarded(method, program_protos(x1, x2))
        removed += published(method.body) - published(next.body)
        same = all(run_resolved(next, x1, x2, flag, n) == run_resolved(method, x1, x2, flag, n)
            for flag in (true, false), n in (0, 1, 3))
        same || @test (trial, same) == (trial, true)
    end
    @test removed > 1000
end

@testset "random programs agree with the interpreter" begin
    rng = Xoshiro(20261215)
    shared = 0
    for trial in 1:150
        method = random_program(rng)
        x1, x2 = randn(rng, 4), randn(rng, 4)
        protos = program_protos(x1, x2)
        ws = prepare_julia(method, protos)
        banks = [b for b in values(ws.banks) if b isa Array]
        shared += length(banks) - length(unique(objectid, banks))
        for flag in (true, false), n in (0, 1, 3)
            args = (copy(x1), copy(x2), flag, n)
            out = map(_ -> similar(x1), method.outputs)
            @test transition!(ws, out, nothing, args...) == run_resolved(method, args...)
            @test args[1] == x1 && args[2] == x2
        end
    end
    # The programs exercise sharing, not only the rule's refusals.
    @test shared > 100
end

@testset "random programs whose loops run one round on every trip agree with the interpreter" begin
    # The programs above, with the later rounds in the place of the first one.
    # A round reads only what the way into its loop has, so each stays defined.
    alike(method) = R.ResolvedMethod(method.graph, method.inputs, method.outputs, R._rebuild(method.body) do i
        i isa R.ResolvedPeelRepeat || return R.ResolvedInstruction[i]
        first_round = R.ResolvedSequence(copy(i.body.instructions))
        R.ResolvedInstruction[R.ResolvedPeelRepeat(i.count, i.index, first_round, i.body, i.carried, i.empty, i.finish, i.merged)]
    end)
    rng = Xoshiro(20261224)
    tried = 0
    while tried < 40
        method = random_program(rng)
        loops = Ref(0)
        R._each_instruction(i -> loops[] += i isa R.ResolvedPeelRepeat, method.body)
        loops[] > 0 || continue
        tried += 1
        method = alike(method)
        x1, x2 = randn(rng, 4), randn(rng, 4)
        ws = prepare_julia(method, program_protos(x1, x2))
        for flag in (true, false), n in (0, 1, 3)
            args = (copy(x1), copy(x2), flag, n)
            out = map(_ -> similar(x1), method.outputs)
            @test transition!(ws, out, nothing, args...) == run_resolved(method, args...)
            @test args[1] == x1 && args[2] == x2
        end
    end
end

end
