module TestWideRecords

# Records at and past the lengths where Base stops unrolling: a `map` over 32
# elements, and the splat that makes a tuple of a named tuple of 33 (snag
# native-store-map-a0252da8). A transition stores, checks and returns a record
# of any length without allocating and with a type known when compiling.

using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernelMethods as R

sequence(xs...) = R.ResolvedSequence(xs...)
sources(names...) = MethodGraph(Quantity[Quantity(s) for s in names])
box(name, f; kwargs...) = BlackBoxKernel(name; native=NativeBinding(f; kwargs...))
function warmbytes(ws, out, args::T) where T
    transition!(ws, out, nothing; inputs=args)
    @allocated transition!(ws, out, nothing; inputs=args)
end
warmbytes(p) = (transition!(p); @allocated transition!(p))

fieldnames_(n) = ntuple(i -> Symbol(:f, i), n)
# Arrays beside scalars of three types, as in the state of a sampler.
field(i, x) = i % 4 == 0 ? fill(x + i, 3) : i % 4 == 1 ? i : i % 4 == 2 ? x + i : isodd(i ÷ 4)
wide(n, x=0.5) = Tuple(Any[field(i, x) for i in 1:n])
named(n, x=0.5) = NamedTuple{fieldnames_(n)}(wide(n, x))
destination(x) = x isa AbstractArray ? similar(x) : x isa Union{Tuple,NamedTuple} ? map(destination, x) : nothing
arrays(x) = filter(v -> v isa AbstractArray, collect(Any, values(x)))

@testset "the unrolled map equals Base's" begin
    for n in (3, 33), x in (wide(n), named(n))
        y = x isa NamedTuple ? named(n, 1.5) : wide(n, 1.5)
        @test @inferred(R._julia_map(identity, x)) === x
        @test R._julia_map(isequal, x, y) === map(isequal, x, y)
        @test R._julia_map(tuple, x, y, x) === map(tuple, x, y, x)
    end
    @test R._julia_map(+, (1, 2), (3, 4, 5)) === map(+, (1, 2), (3, 4, 5))
    @test R._julia_map(-, ((a=1, b=(2, 3.0)), 4)) === ((a=-1, b=(-2, -3.0)), -4)
    @test_throws ArgumentError R._julia_map(+, (; a=1), (; b=1))
    # A field whose type inference does not know keeps `map`'s inferred type.
    @test Base.promote_op(R._julia_map, typeof(identity), Tuple{Int,Real}) === Tuple{Int,Real}
end

# Nested records are unrolled to their leaves: a call per level boxed short ones.
record(kind, n, x) = kind === :tuple ? wide(n, x) : kind === :named ? named(n, x) :
    (a=x, b=(wide(n, x), (c=named(n, x), d=(x, named(n, x)))))
@testset "a record of $n fields passes through a transition, $kind" for (kind, n) in
        ((:tuple, 32), (:named, 33), (:nested, 3), (:nested, 33))
    tree, next = record(kind, n, 0.5), record(kind, n, 1.5)
    call = R.ResolvedCall((:tree,), box(:advance, (t, s) -> s), (:tree, :next))
    ws = prepare_julia(R.ResolvedMethod(sources(:tree, :next), (:tree, :next), (:tree,), sequence(call)), (; tree, next))
    out = (destination(tree),)
    @test transition!(ws, out, nothing; inputs=(tree, next)) == (next,)
    @test @inferred(transition!(ws, out, nothing; inputs=(tree, next))) isa Tuple{typeof(tree)}
    @test tree == record(kind, n, 0.5)
    @test warmbytes(ws, out, (tree, next)) == 0
    # The same record beside declared data, which the result checks and stores read.
    method = R.ResolvedMethod(sources(:tree, :next, :data), (:tree, :next, :data), (:tree,), sequence(
        R.ResolvedCall((:tree,), box(:advance, (t, s, d) -> s), (:tree, :next, :data))))
    ws = prepare_julia(method, (; tree, next, data=zeros(2)); data=:data)
    @test transition!(ws, out, nothing; inputs=(tree, next, zeros(5))) == (next,)
    @test warmbytes(ws, out, (tree, next, zeros(5))) == 0
end

@testset "a long record is checked" begin
    tree = named(40)
    ws = prepare_julia(R.ResolvedMethod(sources(:tree), (:tree,), (:tree,), sequence()), (; tree))
    out = (destination(tree),)
    run(x) = transition!(ws, out, nothing; inputs=(x,))
    @test run(tree) == (tree,)
    @test_throws ArgumentError run(values(tree))
    @test_throws ArgumentError run(NamedTuple{reverse(keys(tree))}(values(tree)))
    @test_throws ArgumentError run(merge(tree, (; f1=1.0)))
    @test_throws DimensionMismatch run(merge(tree, (; f28=zeros(4))))
end

@testset "one call with 40 results" begin
    names = fieldnames_(40)
    p, q = named(40), named(40, 1.5)
    call = R.ResolvedCall(names, box(:many, (s, xs...) -> values(s)), (:next, names...))
    ws = prepare_julia(R.ResolvedMethod(sources(:next, names...), (:next, names...), names, sequence(call)),
        (; next=q, p...))
    out, args = destination(values(p)), (q, values(p)...)
    @test transition!(ws, out, nothing; inputs=args) == values(q)
    # The binding itself splats its named tuple, which allocates past 32.
    @test R._julia_results!(out, values(q)) == values(q)
    stored(out, v) = (R._julia_results!(out, v); @allocated R._julia_results!(out, v))
    @test stored(out, values(q)) == 0
end

@testset "a long gradient argument converts its arrays" begin
    q, c = [2.0, 3.0], named(40)
    other = merge(c, (; f4=view(c.f4, 3:-1:1)))
    program = R.ResolvedMethod(sources(:q, :c, :v, :g), (:q, :c), (:v, :g),
        sequence(R.ResolvedCall((:v, :g), box(:eval, identity), (:q, :c))))
    ws = prepare_julia(program, (; q, c, v=0.0, g=q); gradient=:eval)
    bound = bind_julia_oracle(ws, (g, x, c) -> (g .= x .* c.f4[1]; c.f2))
    out = (nothing, similar(q))
    run(c) = transition!(ws, out, bound; inputs=(q, c))
    bytes(c) = (run(c); @allocated run(c))
    @test run(c) == (c.f2, q .* c.f4[1]) && run(other) == (c.f2, q .* c.f4[3])
    @test bytes(c) == 0 && bytes(other) == 0
end

const FIELDS = fieldnames_(36)
shift(tree) = R._julia_map(x -> x isa AbstractArray ? x : x isa Bool ? !x : x + one(x), tree)
@eval @kernel wide_state(tree, $(FIELDS...)) = begin
    total = f1 + f36
end
@kernel wide_step!(s) = begin
    s.tree = shift(s.tree)
    s.f1 = s.total .+ 0.5
end

@testset "a prepared sampler with 37 entries computes a record in its buffers" begin
    tree = named(40)
    entry = (; tree, NamedTuple{FIELDS}(ntuple(float, 36))...)
    s = compile_state_transition(wide_state, wide_step!, entry; bindings=(; shift), outputs=(:tree, :f1))
    p = prepare_julia(s)
    r = transition!(p)
    @test r == run!(s) == (; tree=shift(tree), f1=37.5)
    @test all(map(===, arrays(r.tree), arrays(p.previous[1])))
    @test !any(haskey.(Ref(p.workspace.banks), (:tree_buffer,)))
    @test transition!(p; r...) == run!(s; tree=shift(tree), f1=37.5)
    @test warmbytes(p) == 0
end

end
