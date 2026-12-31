module TestJuliaData

# `prepare_julia(...; data)`: one native preparation serves every dataset of a
# model. The declared data are the same for every call of a run, but another
# dataset gives their arrays other lengths.

using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
import ReactiveKernels
using ReactiveKernels: @kernel, @traceable
using LinearAlgebra: dot
import ReactiveKernelMethods as R

sequence(xs...) = R.ResolvedSequence(xs...)
sources(names...) = MethodGraph(Quantity[Quantity(s) for s in names])
box(name, f; kwargs...) = BlackBoxKernel(name; native=NativeBinding(f; kwargs...),
    jax=JAXBinding("fixture", String(name)))
function warmbytes(ws, out, oracle::F, args::T) where {F,T}
    transition!(ws, out, oracle; inputs=args)
    @allocated transition!(ws, out, oracle; inputs=args)
end
# The calls of the function `name` in the driver that was emitted for `ws`.
function driver_calls(ws, name::Symbol)
    found = Expr[]
    walk(x) = if x isa Expr
        x.head === :call && first(x.args) === name && push!(found, x)
        foreach(walk, x.args)
    end
    walk(R.RuntimeGeneratedFunctions.get_expression(ws.driver))
    found
end

# The model reads its data through a record that also holds a per-call value,
# as PreWarmupHMC's frame control `(; control, ..., data)` does.
@kernel data_field(fc) = begin
    z = fc.data.z
end
# Without temporaries, so that a warm call allocates nothing.
@kernel data_density(x, fc) = begin
    lp = -(dot(fc.data.z, fc.data.z) - 2 * x[1] * sum(fc.data.z) + length(fc.data.z) * x[1]^2) / 2 -
        fc.control[1] * sum(fc.data.y)
end
@kernel doubled_data(fc) = begin
    w = 2 .* fc.data.z
end
@kernel pure_frame(control, data) = begin
    fc = (; control, data)
end

dataset(z, y) = (; z, y, n=length(y))
const zA, yA = [0.3, -0.2, 1.1], [1, 2, 3, 4, 5]
const zB, yB = [0.5, 0.1, -0.4, 2.0, 0.9, -1.3, 0.2, 0.7], [3, 0, 7, 1, 2]
const dataA, dataB = dataset(zA, yA), dataset(zB, yB)

function frame_method(frame)
    names = (:x, :control, :data, :fc, :kept, :z, :lp)
    R.ResolvedMethod(sources(names...), (:x, :control, :data), (:lp, :z), sequence(
        R.ResolvedCall((:fc,), frame, (:control, :data)),
        R.ResolvedPublish((:kept,), (:fc,)),
        R.ResolvedCall((:z,), PureKernel(data_field; have=(:fc,), want=:z), (:kept,)),
        R.ResolvedCall((:lp,), PureKernel(data_density; have=(:x, :fc), want=:lp), (:x, :kept))))
end
prototypes(data) = (; x=zeros(2), control=[0.5], data, fc=(control=[0.5], data), kept=(control=[0.5], data),
    z=data.z, lp=0.0)

@testset "one native preparation serves another dataset's data" begin
    x, control = [0.25, -1.0], [0.75]
    for frame in (box(:frame, (control, data) -> (; control, data)),
                  PureKernel(pure_frame; have=(:control, :data), want=:fc))
        m = frame_method(frame)
        density(data) = -sum(abs2, data.z .- x[1]) / 2 - control[1] * sum(data.y)

        # Without a declaration the entry keeps the prototype's axes.
        fixed = prepare_julia(m, prototypes(dataA))
        @test transition!(fixed, (nothing, similar(zA)), nothing, x, control, dataA)[1] ≈ density(dataA)
        @test_throws DimensionMismatch transition!(fixed, (nothing, similar(zA)), nothing, x, control, dataB)

        wsA = prepare_julia(m, prototypes(dataA); data=(:data,))
        wsB = prepare_julia(m, prototypes(dataB); data=:data)
        out = (nothing, similar(zA))
        rA = transition!(wsA, out, nothing, x, control, dataA)
        rAB = transition!(wsA, out, nothing, x, control, dataB)
        rBB = transition!(wsB, (nothing, similar(zB)), nothing, x, control, dataB)
        @test isequal(rAB, rBB) && rAB[1] ≈ density(dataB) && rAB[2] == zB
        @test rA[1] ≈ density(dataA) && rA[2] == zA && !isequal(rA[1], rAB[1])
        # A result holding a data array returns that array, not a copy.
        @test rAB[2] === dataB.z
        @test isequal(transition!(wsA, out, nothing, x, control, dataA), rA)
        @test isequal(rAB, run_resolved(m, x, control, dataB))
        @test warmbytes(wsA, out, nothing, (x, control, dataB)) == 0
        @test warmbytes(wsA, out, nothing, (x, control, dataA)) == 0
        @test dataB == dataset(zB, yB) && control == [0.75]

        # The structure, element types and dimensions are still checked.
        @test_throws ArgumentError transition!(wsA, out, nothing, x, control, dataset(Float32.(zB), yB))
        @test_throws ArgumentError transition!(wsA, out, nothing, x, control, dataset(reshape(zB, 2, 4), yB))
        @test_throws ArgumentError transition!(wsA, out, nothing, x, control, (; z=zB, y=yB))
        # Other inputs keep their axes.
        @test_throws DimensionMismatch transition!(wsA, out, nothing, zeros(3), control, dataB)
        # Destinations keep the prototype's axes and stay disjoint from the data.
        @test_throws DimensionMismatch transition!(wsA, (nothing, similar(zB)), nothing, x, control, dataB)
        @test_throws ArgumentError transition!(wsA, (nothing, dataA.z), nothing, x, control, dataA)
    end
end

@testset "declared data of another array type and computed data-shaped arrays" begin
    x, control = [0.25, -1.0], [0.75]
    m = frame_method(PureKernel(pure_frame; have=(:control, :data), want=:fc))
    wsA = prepare_julia(m, prototypes(dataA); data=(:data,))
    wsB = prepare_julia(m, prototypes(dataB); data=(:data,))
    # A view is copied into storage of its own length, as other entry inputs are.
    long = [zB; 9.0; 9.0]
    viewB = (; z=view(long, 1:8), y=yB, n=5)
    rV = transition!(wsA, (nothing, similar(zA)), nothing, x, control, viewB)
    rB = transition!(wsB, (nothing, similar(zB)), nothing, x, control, dataB)
    @test isequal(rV[1], rB[1]) && rV[2] == zB
    @test long == [zB; 9.0; 9.0]

    # An array the method computes from data in its own update keeps the
    # prototype's shape: compute it inside a kernel binding instead.
    names = (:control, :data, :fc, :w)
    doubled = R.ResolvedMethod(sources(names...), (:control, :data), (:w,), sequence(
        R.ResolvedCall((:fc,), PureKernel(pure_frame; have=(:control, :data), want=:fc), (:control, :data)),
        R.ResolvedCall((:w,), PureKernel(doubled_data; have=(:fc,), want=:w), (:fc,))))
    ws = prepare_julia(doubled, (; control, data=dataA, fc=(; control, data=dataA), w=zA); data=(:data,))
    @test only(transition!(ws, (similar(zA),), nothing, control, dataA)) == 2 .* zA
    @test_throws DimensionMismatch transition!(ws, (similar(zA),), nothing, control, dataB)

    # Declarations name entry inputs that the method does not assign.
    @test_throws r"not an entry input" prepare_julia(m, prototypes(dataA); data=(:fc,))
    overwrite = R.ResolvedMethod(sources(:data, :other), (:data, :other), (:data,),
        sequence(R.ResolvedPublish((:data,), (:other,))))
    @test_throws r"assigned by the method" prepare_julia(overwrite, (; data=zA, other=zA); data=(:data,))
    # A JAX module is held to the same rule.
    @test_throws r"assigned by the method" jax_source(overwrite; data=(:data,))
end

# A resolved kernel's port has the concrete type of its example, all the
# way down to the array inside the record.
@kernel read_y(data) = begin
    total = sum(data.y)
end
function sum_method(k)
    call = R.ResolvedCall((:total,), PureKernel(k; have=(:data,), want=:total), (:data,))
    R.ResolvedMethod(sources(:data, :total), (:data,), (:total,), sequence(call))
end
const view_data = (; y=view([1.0, 9.0, 3.0], [1, 3]))
const view_examples = (; data=view_data, total=0.0)
const closed_sum = resolved_kernel(sum_method(read_y), view_examples)
@kernel nested_sum(data) = begin
    total = closed_sum(data)
end
const DenseData = @NamedTuple{y::Vector{Float64}}
@kernel dense_only(data::DenseData) = begin
    total = sum(data.y)
end
@kernel dense_sum(data) = begin
    total = dense_only(data)
end

# Both results of the inner call are read. That path used to bypass the
# declared argument type, even when the caller passed a view.
@kernel dense_pair(y::Vector{Float64}) = begin
    first_entry = y[1]
    last_entry = y[end]
end
@kernel sum_pair(data) = begin
    pair = dense_pair(data.y)
    total = pair.first_entry + pair.last_entry
end

@testset "a view in declared data reaches a nested resolved kernel" begin
    longer = (; y=view([2., 4., 8., 16.], [4, 1, 3]))
    dense = (; y=collect(longer.y))
    for k in (read_y, nested_sum)
        ws = prepare_julia(sum_method(k), view_examples; data=(:data,))
        args = (ws, (nothing,), nothing, view_data)
        @test transition!(args...) == (4.0,)
        @test Base.invokelatest(transition!, args...) == (4.0,)
        @test transition!(ws, (nothing,), nothing, longer) == (26.0,)
        @test warmbytes(ws, (nothing,), nothing, (longer,)) == 0
        @test_throws ArgumentError transition!(ws, (nothing,), nothing, (; y=Float32[1, 3]))
        if k === read_y
            @test transition!(ws, (nothing,), nothing, dense) == (26.0,)
        else
            @test_throws MethodError transition!(ws, (nothing,), nothing, dense)
        end
    end
    # An authored annotation is still checked, even when the bank would fit.
    typed = prepare_julia(sum_method(dense_sum), view_examples; data=:data)
    @test_throws MethodError transition!(typed, (nothing,), nothing, view_data)
    @test transition!(typed, (nothing,), nothing, dense) == (26.0,)

    pair = prepare_julia(sum_method(sum_pair), view_examples; data=:data)
    @test_throws MethodError transition!(pair, (nothing,), nothing, view_data)
    @test transition!(pair, (nothing,), nothing, dense) == (first(dense.y) + last(dense.y),)

    # Only one of two views is replaced with a dense array on a later call.
    both = (; y=view_data.y, z=longer.y)
    mixed = prepare_julia(sum_method(read_y), (; data=both, total=0.0); data=:data)
    @test transition!(mixed, (nothing,), nothing, (; y=longer.y, z=dense.y)) == (26.0,)
    @test transition!(mixed, (nothing,), nothing, both) == (4.0,)

    # A record built by the method, a copy of it and a field read all keep
    # the borrowed array, also when the new dataset has a different length.
    a = dataset(view_data.y, yA)
    b = dataset(longer.y, yB)
    m = frame_method(PureKernel(pure_frame; have=(:control, :data), want=:fc))
    ws = prepare_julia(m, prototypes(a); data=:data)
    result = transition!(ws, (nothing, zeros(2)), nothing, zeros(2), [0.5], b)
    @test result[2] === b.z
    @test result[1] ≈ -sum(abs2, b.z) / 2 - 0.5 * sum(b.y)
end

# A kernel can call functions that write into their argument. ReactiveKernels
# copies the argument first, so the caller's arrays stay as they were, also
# where a declared array reaches the kernel as the caller's own.
@traceable raised(x) = (x[1] += 1.0; x)
@traceable raised_field(data) = (data.y[1] += 1.0; sum(data.y))
@kernel write_view(data) = begin
    first_total = sum(raised(data.y))
    second_total = raised_field(data)
    total = first_total + second_total + sum(data.y)
end
@kernel write_array(data) = begin
    first_total = sum(raised(data))
    total = first_total + sum(data)
end
const closed_write = resolved_kernel(sum_method(write_view), view_examples)
@kernel nested_write(data) = begin
    total = closed_write(data)
end

@testset "a kernel that writes into declared data leaves the caller's arrays" begin
    own = [1.0, 9.0, 3.0]
    @test raised(view(own, [1, 3])) == [2.0, 3.0] && own == [2.0, 9.0, 3.0]
    # `make` gives the data on a fresh parent, which is compared as well: a view shows only its own
    # entries. `path` is the part of the prepared kernel that takes data of this type.
    function leaves(k, make, total, examples, path)
        ws = prepare_julia(sum_method(k), examples; data=:data)
        parent = [2.0, 7.0, 4.0]
        data = make(parent)
        @test R.run_resolved(sum_method(k), data) == (total,)
        @test path(ws.kernels.compute_total, Tuple{typeof(data)})
        for _ in 1:2
            @test transition!(ws, (nothing,), nothing, data) == (total,)
            @test parent == [2.0, 7.0, 4.0]
        end
    end
    of_types(::R._JuliaDataKernel{A}) where A = A
    exact(k, T) = k isa R._JuliaDataKernel && T <: of_types(k)
    bank(k, T) = !exact(k, T) && exact(k.other, T)
    ordinary(k, T) = !exact(k, T) && !bank(k, T)
    lent(parent) = view(parent, [3, 1])
    both, bare = (; data=(; y=view_data.y, z=view_data.y), total=0.0), (; data=view_data.y, total=0.0)
    leaves(write_view, x -> (; y=lent(x)), 20.0, view_examples, exact)
    leaves(write_view, x -> (; y=x), 41.0, view_examples, bank)
    leaves(write_view, x -> (; y=lent(x), z=lent(x)), 20.0, both, exact)
    leaves(write_view, x -> (; y=lent(x), z=x), 20.0, both, ordinary)
    leaves(write_view, x -> (; y=x, z=lent(x)), 41.0, both, ordinary)
    leaves(write_array, lent, 13.0, bare, exact)
    leaves(write_array, identity, 27.0, bare, bank)
    leaves(nested_write, x -> (; y=lent(x)), 20.0, view_examples, exact)
end

# Declared data stays the same for every call of a run, so no instruction of a
# method writes an input that is declared data. The Julia driver and a JAX
# module refuse such a method, and they ask one check for it: the same methods
# are refused, with the same words.
#
# The cases stand against what `prepare_julia` and `jax_source` give and name
# no function of either. They are meant to outlive the JAX printer that this
# package has today: whatever writes the module is held to them.
@testset "a declared input that the method writes is refused by both routes, with the same words" begin
    # What a build says when it refuses, and `nothing` when it builds.
    refusal(build) = try
        build()
        nothing
    catch err
        err isa ArgumentError || rethrow()
        err.msg
    end
    said = "data input data is assigned by the method; data stays the same for every call of a run"
    copied = R.ResolvedPublish((:data,), (:other,))
    writers = (
        # A copy into the input.
        R.ResolvedMethod(sources(:data, :other), (:data, :other), (:data,), sequence(copied)),
        # The same copy in an arm of a branch, which a call need not take.
        R.ResolvedMethod(sources(:flag, :data, :other), (:flag, :data, :other), (:data,),
            sequence(R.ResolvedIf(:flag, sequence(copied), sequence(), (:data,)))),
        # The result of a kernel.
        R.ResolvedMethod(sources(:data, :other), (:data, :other), (:data,),
            sequence(R.ResolvedCall((:data,), box(:twice, x -> 2 .* x), (:other,)))),
    )
    for m in writers
        examples = NamedTuple{m.inputs}(map(n -> n === :flag ? true : zA, m.inputs))
        @test refusal(() -> prepare_julia(m, examples; data=(:data,))) == said
        @test refusal(() -> jax_source(m; data=(:data,))) == said
        # Beside another declared input, the refusal names the one that is written.
        @test refusal(() -> prepare_julia(m, examples; data=(:other, :data))) == said
        @test refusal(() -> jax_source(m; data=(:other, :data))) == said
        # The rule is about declared inputs alone: a module of the same method
        # is written without the declaration, and with the input declared
        # that the method reads. (The sets above build the driver of a method
        # that reads its declared data.)
        @test jax_source(m) isa String
        @test jax_source(m; data=(:other,)) isa String
    end

    # One form is built by the Julia driver and refused for a JAX module: the method assigns the declared
    # input only by a copy that nothing needs. `data` is no output. It is read before the copy and after
    # it, and the later read can read `other` in its place: `other` is not declared, the two examples have
    # one type and the same axes, neither is assigned in between, and the copy has run on every way to the
    # read. The driver drops such a copy before it asks. A JAX module is asked with the copy.
    twice(to) = R.ResolvedCall((to,), box(:twice, x -> 2 .* x), (:data,))
    needless = R.ResolvedMethod(sources(:data, :other, :before, :after), (:data, :other), (:before, :after),
        sequence(twice(:before), copied, twice(:after)))
    examples = (; data=zA, other=zA, before=zA, after=zA)
    @test refusal(() -> prepare_julia(needless, examples; data=(:data,))) === nothing
    @test refusal(() -> jax_source(needless; data=(:data,))) == said
    # The driver reads the caller's `data` before the copy and `other` after it.
    other = [3.0, 4.0, 5.0]
    ws = prepare_julia(needless, examples; data=(:data,))
    @test Tuple(transition!(ws, (similar(zA), similar(zA)), nothing, zA, other)) == (2 .* zA, 2 .* other)
    # The same copy in one arm of a branch has not run on every way to the read after the branch. The read
    # stays a read of `data`, so the copy stays, and both routes refuse the method.
    branched = R.ResolvedMethod(sources(:flag, :data, :other, :after), (:flag, :data, :other), (:after,),
        sequence(R.ResolvedIf(:flag, sequence(copied), sequence(), (:data,)), twice(:after)))
    examples = (; flag=true, data=zA, other=zA, after=zA)
    @test refusal(() -> prepare_julia(branched, examples; data=(:data,))) == said
    @test refusal(() -> jax_source(branched; data=(:data,))) == said
end

value_of(x, fc) = -sum(abs2, fc.data.z .- x[1]) / 2 - fc.control[1] * x[2]^2
gradient_of(x, fc) = [sum(fc.data.z .- x[1]), -2 * fc.control[1] * x[2]]
# The same target without temporaries, for the allocation check.
function oracle!(g, x, fc)
    value, slope = 0.0, 0.0
    for v in fc.data.z
        value -= abs2(v - x[1]) / 2
        slope += v - x[1]
    end
    g[1], g[2] = slope, -2 * fc.control[1] * x[2]
    value - fc.control[1] * x[2]^2
end

@testset "a gradient oracle reads data of another length" begin
    names = (:x, :control, :data, :fc, :pair, :value, :gradient)
    eval_box = box(:eval, (x, fc) -> (value_of(x, fc), gradient_of(x, fc)))
    m = R.ResolvedMethod(sources(names...), (:x, :control, :data), (:value, :gradient), sequence(
        R.ResolvedCall((:fc,), box(:frame, (control, data) -> (; control, data)), (:control, :data)),
        R.ResolvedCall((:value, :gradient), eval_box, (:x, :fc))))
    proto(data) = (; x=zeros(2), control=[0.5], data, fc=(control=[0.5], data), value=0.0, gradient=zeros(2))
    wsA = prepare_julia(m, proto(dataA); gradient=:eval, data=(:data,))
    wsB = prepare_julia(m, proto(dataB); gradient=:eval, data=(:data,))
    x, control = [0.25, -1.0], [0.75]
    out = (nothing, zeros(2))
    for oracle in (oracle!, bind_julia_oracle(wsA, oracle!))
        rAB = transition!(wsA, out, oracle, x, control, dataB)
        rBB = transition!(wsB, (nothing, zeros(2)), oracle, x, control, dataB)
        @test isequal(rAB, rBB) && rAB[1] ≈ value_of(x, (; control, data=dataB))
        @test rAB[2] ≈ gradient_of(x, (; control, data=dataB))
        @test transition!(wsA, out, oracle, x, control, dataA)[1] ≈ value_of(x, (; control, data=dataA))
    end
    bound = bind_julia_oracle(wsA, oracle!)
    @test warmbytes(wsA, out, bound, (x, control, dataB)) == 0
    # The oracle writes the gradient into its storage, so the store of its two results asks no input
    # for it and has the three arguments it has without such inputs. The store of `fc` asks: `control`
    # is an input that nothing writes.
    @test !isempty(driver_calls(wsA, :_julia_keep!))
    results = driver_calls(wsA, :_julia_results!)
    @test !isempty(results) && all(call -> length(call.args) == 4, results)
end

# A sampler authored as a free update, as PreWarmupHMC writes its entries: the
# update builds the frame record from a per-call control and the run's data,
# keeps a copy of it, and hands it to a model binding.
module DataEntryExample
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable
@traceable frame_control(control, data) = (; control, data)
@kernel data_phase(x) = begin
    d = length(x)
end
@kernel data_start!(s, control, data) = begin
    fc = frame_control(control, data)
    kept = fc
    at = model(s.x, kept)
    lp = at[1]
    g = at[2]
    return lp, g
end
end

@testset "a prepared sampler transition takes another dataset" begin
    E = DataEntryExample
    model(x, fc) = (-sum(abs2, fc.data.z .- x[1]) / 2 - fc.control[1] * x[2]^2,
        [sum(fc.data.z .- x[1]), -2 * fc.control[1] * x[2]])
    x, control = [0.25, -1.0], [0.75]
    function entry(data)
        fc = E.frame_control(control, data)
        compile_state_transition(E.data_phase, E.data_start!, (; x, control, data);
            bindings=(; model), hints=(; fc, kept=fc, at=model(x, fc), lp=0.0, g=zeros(2)), outputs=(:lp, :g))
    end
    sA, sB = entry(dataA), entry(dataB)
    @test_throws DimensionMismatch transition!(prepare_julia(sA); data=dataB)
    pA = prepare_julia(sA; data=(:data,))
    pB = prepare_julia(sB; data=(:data,))
    rAB = transition!(pA; data=dataB)
    @test isequal(rAB, transition!(pB)) && isequal(rAB, run!(sB))
    @test isequal(transition!(pA; data=dataA), run!(sA))
    @test !isequal(rAB.lp, run!(sA).lp)
end

@testset "a model binding reads ragged run-fixed data through a frame" begin
    E = DataEntryExample
    a = (; rows=[[1.0], [2.0, 3.0]], blocks=[ones(1, 2)], pairs=[(1, [4.0])])
    b = (; rows=[Float64[], [5.0, 6.0, 7.0], [8.0]], blocks=[ones(2, 1), ones(1, 3)],
        pairs=[(2, [9.0, 10.0])])
    before = deepcopy(b)
    x, control = [0.25, -1.0], [0.75]
    function model(x, fc)
        d = fc.data
        score = sum(sum, d.rows) + sum(sum, d.blocks) + sum(p -> p[1] * sum(p[2]), d.pairs)
        (score * fc.control[1], x)
    end
    fc = E.frame_control(control, a)
    sampler = compile_state_transition(E.data_phase, E.data_start!, (; x, control, data=a);
        bindings=(; model), hints=(; fc, kept=fc, at=model(x, fc), lp=0.0, g=zeros(2)), outputs=(:lp, :g))
    # Only declared data can borrow arrays with reference-valued elements.
    @test_throws r"require isbits elements" prepare_julia(sampler)
    p = prepare_julia(sampler; data=(:data,))
    for data in (a, b, a)
        result = transition!(p; data)
        @test result == run!(sampler; data)
        @test result.lp == first(model(x, (; control, data)))
    end
    @test b == before
    @test_throws ArgumentError transition!(p; data=merge(b, (; rows=[Float32[1]])))
    @test_throws ArgumentError transition!(p; data=merge(b, (; rows=reshape(b.rows, 1, :))))
end

@testset "destinations stay disjoint from arrays inside data" begin
    x, y = [1., 2.], [3., 4.]
    data = (; rows=[[5., 6.]], records=[(; pair=(1, [7., 8.]))], views=[view(zeros(2), :)])
    before = deepcopy(data)
    borrowed = box(:borrowed, d -> d === data)
    for outputs in ((:x, :borrowed), (:x, :y, :borrowed))
        m = R.ResolvedMethod(sources(:data, :x, :y, :borrowed), (:data, :x, :y), outputs,
            sequence(R.ResolvedCall((:borrowed,), borrowed, (:data,))))
        ws = prepare_julia(m, (; data=deepcopy(data), x, y, borrowed=false); data=:data)
        out = map(n -> n == :borrowed ? nothing : zeros(2), outputs)
        for row in (only(data.rows), only(data.records).pair[2], parent(only(data.views)))
            # Cover a dense destination as well as a view of the same storage.
            for dest in (row, view(row, :))
                @test_throws ArgumentError transition!(ws, Base.setindex(out, dest, 1), nothing, data, x, y)
            end
        end
        @test data == before
        result = transition!(ws, out, nothing, data, x, y)
        @test last(result) && result == run_resolved(m, data, x, y)
        @test warmbytes(ws, out, nothing, (data, x, y)) == 0
    end
end

# ---- An entry input that no instruction writes -------------------------------
#
# Without a declaration too, a store keeps the array of an input that the
# method reads and never writes, where it would copy it into the storage of
# the name that takes it: a record of the input, a field read of that record, a
# copy. The input keeps the axes of its prototype, and a result owns its array.

# `held` is a record of two inputs, `again` its first field, `kept` a copy of
# that field which then takes a column. Nothing writes `rows`. The record is
# read by a function that the driver answers for (`R._READS_ONLY`):
# `_nuts_injected_momentum` returns the first field of its first argument, and
# that argument. So the record is handed over with the input's own arrays.
function held_method()
    names = (:rows, :x, :i, :held, :again, :whole, :kept)
    R.ResolvedMethod(sources(names...), (:rows, :x, :i), (:kept, :again), sequence(
        R.ResolvedCall((:held,), box(:hold, (rows, x) -> (; rows, x)), (:rows, :x)),
        R.ResolvedCall((:again, :whole), box(:first_of, R._nuts_injected_momentum), (:held, :x, :rows)),
        R.ResolvedPublish((:kept,), (:again,)),
        R.ResolvedCall((:kept,), R._ReplaceSlice{2}(1), (:kept, :i, :x))))
end
# The same record, given to a binding that breaks the contract of a binding and
# writes the array of its argument, and read back after it.
function scribbled_method()
    names = (:rows, :x, :held, :total, :again)
    R.ResolvedMethod(sources(names...), (:rows, :x), (:total, :again), sequence(
        R.ResolvedCall((:held,), box(:hold, (rows, x) -> (; rows, x)), (:rows, :x)),
        R.ResolvedCall((:total,), box(:scribble, held -> (held.rows[1] = -1.0; sum(held.rows))), (:held,)),
        R.ResolvedCall((:again,), box(:rows_of, held -> held.rows), (:held,))))
end
# The same binding, given a record that is the record of the inputs by one arm
# of a branch only. By the other arm it is a record that `make` builds from a
# number, which holds no array of an input. `kept_first` says which arm is which.
function scribbled_after_branch(kept_first::Bool)
    names = (:rows, :x, :n, :flag, :held, :total, :again)
    kept = sequence(R.ResolvedCall((:held,), box(:hold, (rows, x) -> (; rows, x)), (:rows, :x)))
    made = sequence(R.ResolvedCall((:held,), box(:make, n -> (; rows=fill(n, 2, 2), x=fill(n, 2))), (:n,)))
    R.ResolvedMethod(sources(names...), (:rows, :x, :n, :flag), (:total, :again), sequence(
        kept_first ? R.ResolvedIf(:flag, kept, made, (:held,)) : R.ResolvedIf(:flag, made, kept, (:held,)),
        R.ResolvedCall((:total,), box(:scribble, held -> (held.rows[1] = -1.0; sum(held.rows))), (:held,)),
        R.ResolvedCall((:again,), box(:rows_of, held -> held.rows), (:held,))))
end
# The first field of the record is read into `part` by a function that the
# driver answers for (`_nuts_injected_momentum`, as in `held_method`), so
# `part` is the caller's array under a third name. The binding that writes is
# given `part`, and the record is read after it.
function scribbled_part_method()
    names = (:rows, :x, :held, :part, :whole, :total, :again)
    R.ResolvedMethod(sources(names...), (:rows, :x), (:total, :part, :again), sequence(
        R.ResolvedCall((:held,), box(:hold, (rows, x) -> (; rows, x)), (:rows, :x)),
        R.ResolvedCall((:part, :whole), box(:first_of, R._nuts_injected_momentum), (:held, :x, :rows)),
        R.ResolvedCall((:total,), box(:scribble_array, part -> (part[1] = -1.0; sum(part))), (:part,)),
        R.ResolvedCall((:again,), box(:rows_of, held -> held.rows), (:held,))))
end

@testset "a store keeps the array of an input that no instruction writes" begin
    # The store itself: the input's own array is kept, and any other array is stored as before.
    rows, x = [1.0 2.0; 3.0 4.0], [5.0, 6.0]
    bank, other = zeros(2, 2), [7.0 8.0; 9.0 0.5]
    @test R._julia_keep!(bank, rows, (rows, x), ()) === rows && iszero(bank)
    @test R._julia_keep!(bank, other, (rows, x), ()) === bank && bank == other
    @test R._julia_keep!((; rows=bank, x=zeros(2), n=nothing), (; rows, x, n=3), (rows, x), ()) === (; rows, x, n=3)
    # Unlike a data array, it is kept only with the axes of the storage it stands for.
    @test_throws DimensionMismatch R._julia_keep!(zeros(3, 2), rows, (rows, x), ())
    # An array of another type than the storage is never the storage's value.
    @test R._julia_keep!(zeros(2), view(x, 1:2), (view(x, 1:2),), ()) == x
    # With declared data as well: the data's array with any axes, the input's with its own.
    long = [1.0, 2.0, 3.0]
    @test R._julia_keep!(zeros(2), long, (x,), (long,)) === long
    @test R._julia_keep!(zeros(2), x, (x,), (long,)) === x

    @test R._reads_only(R._nuts_injected_momentum)
    m = held_method()
    protos = (; rows, x, i=1, held=(; rows, x), again=rows, whole=(; rows, x), kept=rows)
    ws = prepare_julia(m, protos)
    out = (similar(rows), similar(rows))
    for (given, column, i) in ((rows, x, 2), ([0.5 1.5; 2.5 3.5], [9.0, 8.0], 1), (rows, x, 1))
        before = (copy(given), copy(column))
        result = transition!(ws, out, nothing, given, column, i)
        @test result == run_resolved(m, given, column, i)
        @test result[1][:, i] == column && result[2] == given
        # No input is changed, and a result is the caller's destination, not the input's array.
        @test (given, column) == before
        @test result[1] === out[1] && result[2] === out[2]
    end
    # The slice write fills the storage of `kept` itself, so its store asks no input: the value of a
    # store that asks is what a binding returned or what another name holds.
    fills(call) = Meta.isexpr(call.args[3], :block) && last(call.args[3].args) === call.args[2]
    @test !isempty(driver_calls(ws, :_julia_keep!)) && !any(fills, driver_calls(ws, :_julia_keep!))
    @test any(fills, driver_calls(ws, :_julia_store!))
    # No call of this method is given a copy: `hold` reads the inputs themselves, and the driver
    # answers for the two that read a name which holds them.
    @test isempty(driver_calls(ws, :_julia_own!))
    # The storage of `again` was never filled: its value was the input's own array throughout.
    stored = getproperty(ws.banks, :again_buffer)
    fill!(stored, -1.0)
    transition!(ws, out, nothing, rows, x, 2)
    @test all(==(-1.0), stored)
    # The input keeps the axes of its prototype.
    @test_throws DimensionMismatch transition!(ws, out, nothing, zeros(3, 2), x, 1)
    # A destination stays apart from an input that is read.
    @test_throws ArgumentError transition!(ws, (rows, similar(rows)), nothing, rows, x, 1)
    # An input that the method writes is stored as before, and its argument is left as it was.
    names = (:rows, :x, :i, :held)
    writing = R.ResolvedMethod(sources(names...), (:rows, :x, :i), (:rows, :held), sequence(
        R.ResolvedCall((:held,), box(:hold, (rows, x) -> (; rows, x)), (:rows, :x)),
        R.ResolvedCall((:rows,), R._ReplaceSlice{2}(1), (:rows, :i, :x))))
    written = prepare_julia(writing, (; rows, x, i=1, held=(; rows, x)))
    target = (similar(rows), (; rows=similar(rows), x=similar(x)))
    result = transition!(written, target, nothing, rows, x, 2)
    @test result == run_resolved(writing, rows, x, 2)
    @test result[2].rows == rows && result[1] == [1.0 5.0; 3.0 6.0] && rows == [1.0 2.0; 3.0 4.0]
end

# A kernel is handed the values of its arguments as they are, and whoever
# writes a binding is asked to write none of them. Nothing checks that. So a
# kernel that the driver does not answer for is given a name that holds an
# input's array in the name's own storage, which is filled before the call: it
# cannot write the caller's array through that name. This is what a caller had
# at 0.1.93, where the store of the record made the copy. The input itself,
# and a plain copy of it, was the caller's array for a kernel then as now.
@testset "a binding that writes its argument does not write the caller's array through another name" begin
    rows, x = [1.0 2.0; 3.0 4.0], [5.0, 6.0]
    m = scribbled_method()
    ws = prepare_julia(m, (; rows, x, held=(; rows, x), total=0.0, again=rows))
    scribbled = copy(rows)
    scribbled[1] = -1.0
    out = (nothing, similar(rows))
    for _ in 1:2
        before = (copy(rows), copy(x))
        total, again = transition!(ws, out, nothing, rows, x)
        # The caller's arrays are as they were.
        @test (rows, x) == before
        # The binding wrote the storage of `held`, and the next reader of `held` reads that storage.
        @test total == sum(scribbled) && again == scribbled && again === out[2]
    end
    # One copy, before the first of the two calls that are given `held`: from there on `held` is in
    # its own storage, so the second call needs none, and the store of what it returns asks no input.
    # None before `hold`, which is given the inputs themselves.
    @test length(driver_calls(ws, :_julia_own!)) == 1
    @test length(driver_calls(ws, :_julia_keep!)) == 1
    @test any(call -> call.args[2] === :again_buffer, driver_calls(ws, :_julia_store!))
end

# The copy before such a call is the one place where the driver may not be
# wrong about a name (julia_lent.jl): dropped for a name that holds the
# caller's array, it lets the binding write that array. The two tests of the
# stores cannot see that, and the one above has the record in a straight line.
# Here the record reaches the binding by one arm of a branch only, and by a
# field that is read into another name.
@testset "a binding that writes is given a copy where its argument may be the caller's array by one path" begin
    rows, x = [1.0 2.0; 3.0 4.0], [5.0, 6.0]
    scribbled = copy(rows)
    scribbled[1] = -1.0
    made = fill(2.0, 2, 2)
    made[1] = -1.0
    for kept_first in (true, false)
        m = scribbled_after_branch(kept_first)
        ws = prepare_julia(m, (; rows, x, n=2.0, flag=true, held=(; rows, x), total=0.0, again=rows))
        out = (nothing, similar(rows))
        for flag in (true, false, true)
            before = (copy(rows), copy(x))
            total, again = transition!(ws, out, nothing, rows, x, 2.0, flag)
            # The caller's arrays are as they were, by whichever arm the record came.
            @test (rows, x) == before
            # The binding wrote the storage of `held`: the copy of the inputs, or the record that `make` built.
            expected = flag == kept_first ? scribbled : made
            @test total == sum(expected) && again == expected && again === out[2]
        end
        # The store of the arm with the inputs asks and the other does not. After the branch `held`
        # may hold the caller's arrays, so the copy before the first call that is given it stays.
        @test length(driver_calls(ws, :_julia_keep!)) == 1
        @test any(call -> call.args[2] === :held_buffer, driver_calls(ws, :_julia_own!))
    end

    m = scribbled_part_method()
    ws = prepare_julia(m, (; rows, x, held=(; rows, x), part=rows, whole=(; rows, x), total=0.0, again=rows))
    out = (nothing, similar(rows), similar(rows))
    for _ in 1:2
        before = (copy(rows), copy(x))
        total, part, again = transition!(ws, out, nothing, rows, x)
        @test (rows, x) == before
        # The binding wrote the storage of `part`. The record never held that storage: it is read
        # after the call and has the rows as the caller gave them.
        @test total == sum(scribbled) && part == scribbled && part === out[2]
        @test again == rows && again === out[3]
    end
    # `part` is given its copy before the call that writes, and the record its own before `rows_of`.
    @test any(call -> call.args[2] === :part_buffer, driver_calls(ws, :_julia_own!))
    @test any(call -> call.args[2] === :held_buffer, driver_calls(ws, :_julia_own!))
end

# A store asks for an input only where its value may be one of the lent arrays
# (julia_lent.jl): where a name that may hold one stands in the value. Every
# other store is the store of 0.1.94, from before an input was lent: a copy
# into the quantity's storage, or with declared data the data's own array. So
# a store that does not ask is right whatever its value is, and a kernel that
# returns the caller's array without an argument that holds it by name has it
# copied.

# The code of a driver as the emitter writes it, and what remains of it.
function asked_less(code, lent...)
    asks = R._julia_lent_only!(code, Set{Symbol}(lent), :input_leaves)
    R._julia_compact(code), asks
end
compact(code) = R._julia_compact(code)

@testset "a store asks for an input only where a name that may hold one stands in its value" begin
    # By name: a call that is given a lent input, a field of what it returned, a copy. Anything else
    # is stored, with the declared data if there are any.
    @test asked_less(quote
        held = _julia_keep!(held_buffer, ws.kernels.hold(rows), input_leaves, ())
        other = _julia_keep!(other_buffer, ws.kernels.make(n), input_leaves, ())
        again = _julia_keep!(again_buffer, held.rows, input_leaves, ())
        copied = _julia_keep!(copied_buffer, other, input_leaves, data_leaves)
        total = _julia_keep!(nothing, sum(again), input_leaves, ())
    end, :rows) == (compact(quote
        held = _julia_keep!(held_buffer, ws.kernels.hold(rows), input_leaves, ())
        other = _julia_store!(other_buffer, ws.kernels.make(n))
        again = _julia_keep!(again_buffer, held.rows, input_leaves, ())
        copied = _julia_store!(copied_buffer, other, data_leaves)
        total = _julia_store!(nothing, sum(again))
    end), true)
    # A fill is its destination. After the copy before a call the name holds its own storage, and a
    # name that holds no lent array is given no copy.
    @test asked_less(quote
        a = _julia_keep!(a_buffer, ws.kernels.f(rows), input_leaves, ())
        b = (b_buffer .= a .+ 1)
        c = _julia_gather_last!(c_buffer, a, index)
        d = LinearAlgebra.mul!(d_buffer, a, b)
        a = _julia_own!(a_buffer, a, input_leaves)
        b = _julia_own!(b_buffer, b, input_leaves)
        e = _julia_keep!(e_buffer, ws.kernels.g(a, b, c, d), input_leaves, ())
    end, :rows) == (compact(quote
        a = _julia_keep!(a_buffer, ws.kernels.f(rows), input_leaves, ())
        b = (b_buffer .= a .+ 1)
        c = _julia_gather_last!(c_buffer, a, index)
        d = LinearAlgebra.mul!(d_buffer, a, b)
        a = _julia_own!(a_buffer, a, input_leaves)
        e = _julia_store!(e_buffer, ws.kernels.g(a, b, c, d))
    end), true)
    # Several results: one with a slot is in its slot unless the store asks.
    @test asked_less(quote
        (p, q, r) = _julia_results!((p_buffer, nothing, r_buffer), ws.kernels.three(rows), input_leaves, ())
        (u, v) = _julia_results!((u_buffer, v_buffer), ws.kernels.two(n), input_leaves, data_leaves)
        (s, t) = (_julia_keep!(s_buffer, v, input_leaves, ()), _julia_keep!(t_buffer, r, input_leaves, ()))
    end, :rows) == (compact(quote
        (p, q, r) = _julia_results!((p_buffer, nothing, r_buffer), ws.kernels.three(rows), input_leaves, ())
        (u, v) = _julia_results!((u_buffer, v_buffer), ws.kernels.two(n), data_leaves)
        (s, t) = (_julia_store!(s_buffer, v), _julia_keep!(t_buffer, r, input_leaves, ()))
    end), true)
    # A store without a slot keeps nothing and does not ask; it gives its value as it is, so its name
    # holds what the value held (`same`, and `v` of several results). Several results ask where one
    # of them has a slot. The emitter puts the value `nothing` into the code where a quantity has no
    # storage (`_julia_store_expr`, and the `_julia_results!` of `_julia_publish`); the code above is
    # written out and has the name `nothing`. Here the slot is put in as the emitter puts it.
    none = nothing
    @test asked_less(quote
        held = _julia_keep!(held_buffer, ws.kernels.hold(rows), input_leaves, ())
        total = _julia_keep!($none, sum(held), input_leaves, ())
        (count, flag) = _julia_results!(($none, $none), ws.kernels.two(held), input_leaves, ())
        (p, q) = _julia_results!((p_buffer, $none), ws.kernels.two(held), input_leaves, ())
        same = _julia_store!($none, held)
        (u, v) = _julia_results!((u_buffer, $none), ws.kernels.two(held))
        c = _julia_keep!(c_buffer, same, input_leaves, ())
        d = _julia_keep!(d_buffer, v, input_leaves, ())
        e = _julia_keep!(e_buffer, u, input_leaves, ())
    end, :rows) == (compact(quote
        held = _julia_keep!(held_buffer, ws.kernels.hold(rows), input_leaves, ())
        total = _julia_store!($none, sum(held))
        (count, flag) = _julia_results!(($none, $none), ws.kernels.two(held))
        (p, q) = _julia_results!((p_buffer, $none), ws.kernels.two(held), input_leaves, ())
        same = _julia_store!($none, held)
        (u, v) = _julia_results!((u_buffer, $none), ws.kernels.two(held))
        c = _julia_keep!(c_buffer, same, input_leaves, ())
        d = _julia_keep!(d_buffer, v, input_leaves, ())
        e = _julia_store!(e_buffer, u)
    end), true)
    # Where no other store asks, the driver asks nowhere.
    @test asked_less(:(total = _julia_keep!($none, sum(rows), input_leaves, ())), :rows) ==
        (compact(:(total = _julia_store!($none, sum(rows)))), false)
    # A branch gives the union of its arms. A loop gives the union over its passes: `c` holds an
    # input from the second pass on, and `d` where the loop is left.
    @test asked_less(quote
        if flag
            a = _julia_keep!(a_buffer, ws.kernels.f(rows), input_leaves, ())
        else
            a = (a_buffer .= x)
        end
        b = _julia_keep!(b_buffer, a, input_leaves, ())
        c = (c_buffer .= x)
        d = (d_buffer .= x)
        while true
            go = check(c)
            go || break
            d = _julia_keep!(d_buffer, c, input_leaves, ())
            c = _julia_keep!(c_buffer, ws.kernels.f(rows), input_leaves, ())
            f = _julia_keep!(f_buffer, ws.kernels.g(x), input_leaves, ())
        end
        e = _julia_keep!(e_buffer, d, input_leaves, ())
        for i in 1:n
            g = _julia_keep!(g_buffer, f, input_leaves, ())
        end
    end, :rows) == (compact(quote
        if flag
            a = _julia_keep!(a_buffer, ws.kernels.f(rows), input_leaves, ())
        else
            a = (a_buffer .= x)
        end
        b = _julia_keep!(b_buffer, a, input_leaves, ())
        c = (c_buffer .= x)
        d = (d_buffer .= x)
        while true
            go = check(c)
            go || break
            d = _julia_keep!(d_buffer, c, input_leaves, ())
            c = _julia_keep!(c_buffer, ws.kernels.f(rows), input_leaves, ())
            f = _julia_store!(f_buffer, ws.kernels.g(x))
        end
        e = _julia_keep!(e_buffer, d, input_leaves, ())
        for i in 1:n
            g = _julia_store!(g_buffer, f)
        end
    end), true)
    # The copy before a call stays wherever its name may hold a lent array by some path: behind a
    # branch of which one arm keeps (`a`), for a name that takes a field of one of several kept
    # results (`d`), at the top of a loop whose end keeps (`e`), and behind a loop that is left
    # after a keep (`g`). Once made it is not made again (`a` at the end).
    @test asked_less(quote
        if flag
            a = _julia_keep!(a_buffer, ws.kernels.f(rows), input_leaves, ())
        else
            a = _julia_keep!(a_buffer, ws.kernels.make(n), input_leaves, ())
        end
        a = _julia_own!(a_buffer, a, input_leaves)
        (b, c) = _julia_results!((b_buffer, c_buffer), ws.kernels.two(rows), input_leaves, ())
        d = _julia_keep!(d_buffer, b.rows, input_leaves, ())
        d = _julia_own!(d_buffer, d, input_leaves)
        e = _julia_keep!(e_buffer, ws.kernels.make(n), input_leaves, ())
        g = _julia_keep!(g_buffer, ws.kernels.make(n), input_leaves, ())
        while true
            e = _julia_own!(e_buffer, e, input_leaves)
            go = ws.kernels.check(e)
            g = _julia_keep!(g_buffer, c, input_leaves, ())
            go || break
            e = _julia_keep!(e_buffer, ws.kernels.f(rows), input_leaves, ())
            g = _julia_keep!(g_buffer, ws.kernels.make(n), input_leaves, ())
        end
        g = _julia_own!(g_buffer, g, input_leaves)
        a = _julia_own!(a_buffer, a, input_leaves)
    end, :rows) == (compact(quote
        if flag
            a = _julia_keep!(a_buffer, ws.kernels.f(rows), input_leaves, ())
        else
            a = _julia_store!(a_buffer, ws.kernels.make(n))
        end
        a = _julia_own!(a_buffer, a, input_leaves)
        (b, c) = _julia_results!((b_buffer, c_buffer), ws.kernels.two(rows), input_leaves, ())
        d = _julia_keep!(d_buffer, b.rows, input_leaves, ())
        d = _julia_own!(d_buffer, d, input_leaves)
        e = _julia_store!(e_buffer, ws.kernels.make(n))
        g = _julia_store!(g_buffer, ws.kernels.make(n))
        while true
            e = _julia_own!(e_buffer, e, input_leaves)
            go = ws.kernels.check(e)
            g = _julia_keep!(g_buffer, c, input_leaves, ())
            go || break
            e = _julia_keep!(e_buffer, ws.kernels.f(rows), input_leaves, ())
            g = _julia_store!(g_buffer, ws.kernels.make(n))
        end
        g = _julia_own!(g_buffer, g, input_leaves)
    end), true)
    # The locals of written-out arithmetic end with their `let`.
    @test asked_less(quote
        a = let t = rows .* 2
            a_buffer .= t .+ 1
        end
        let s = ws.kernels.f(rows)
            b = _julia_keep!(b_buffer, s, input_leaves, ())
        end
        c = _julia_keep!(c_buffer, a, input_leaves, ())
    end, :rows) == (compact(quote
        a = let t = rows .* 2
            a_buffer .= t .+ 1
        end
        let s = ws.kernels.f(rows)
            b = _julia_keep!(b_buffer, s, input_leaves, ())
        end
        c = _julia_store!(c_buffer, a)
    end), true)
    # Where no place asks, the driver needs no list of the lent arrays.
    @test asked_less(quote
        other = _julia_keep!(other_buffer, ws.kernels.make(n), input_leaves, ())
        other = _julia_own!(other_buffer, other, input_leaves)
    end, :rows) == (compact(quote
        other = _julia_store!(other_buffer, ws.kernels.make(n))
    end), false)
    # Code with a form that the pass does not read is left as it is: every store asks, as the
    # emitter wrote it. The last form is a loop over something else than a range of numbers. Its
    # own name could be one of the lent arrays, and the copy before a call of it has to stay.
    for unread in (:(i == 2 && continue), :(local late = 1), :(make = n -> n), :(n += 1), :((other[1], n) = (1, 2)),
            :(for a in (rows, x); a = _julia_own!(a_buffer, a, input_leaves); end))
        code = quote
            other = _julia_keep!(other_buffer, ws.kernels.make(n), input_leaves, ())
            for i in 1:3
                $unread
                other = _julia_own!(other_buffer, other, input_leaves)
            end
        end
        @test asked_less(code, :rows) == (compact(quote
            other = _julia_keep!(other_buffer, ws.kernels.make(n), input_leaves, ())
            for i in 1:3
                $unread
                other = _julia_own!(other_buffer, other, input_leaves)
            end
        end), true)
    end
    # A store that asks, in a place where the pass does not decide it, may keep what no name holds.
    @test asked_less(quote
        other = wrap(_julia_keep!(other_buffer, ws.kernels.make(n), input_leaves, ()))
        other = _julia_own!(other_buffer, other, input_leaves)
    end, :rows) == (compact(quote
        other = wrap(_julia_keep!(other_buffer, ws.kernels.make(n), input_leaves, ()))
        other = _julia_own!(other_buffer, other, input_leaves)
    end), true)
end

@testset "a kernel that returns the caller's array without an argument that holds it has it copied" begin
    rows, x = [1.0 2.0; 3.0 4.0], [5.0, 6.0]
    # `borrow` has the caller's array from elsewhere: its one argument is a number. `hold` is given it.
    names = (:rows, :x, :n, :taken, :held)
    m = R.ResolvedMethod(sources(names...), (:rows, :x, :n), (:taken, :held), sequence(
        R.ResolvedCall((:taken,), box(:borrow, n -> rows), (:n,)),
        R.ResolvedCall((:held,), box(:hold, (rows, x) -> (; rows, x)), (:rows, :x))))
    ws = prepare_julia(m, (; rows, x, n=1, taken=rows, held=(; rows, x)))
    # The store of `held` asks and the store of `taken` does not.
    kept = driver_calls(ws, :_julia_keep!)
    @test length(kept) == 1 && only(kept).args[2] === :held_buffer
    @test any(call -> call.args[2] === :taken_buffer, driver_calls(ws, :_julia_store!))
    out = (similar(rows), (; rows=similar(rows), x=similar(x)))
    taken, held = getproperty(ws.banks, :taken_buffer), getproperty(ws.banks, :held_buffer)
    for _ in 1:2
        fill!(taken, -1.0)
        fill!(held.rows, -1.0)
        before = (copy(rows), copy(x))
        result = transition!(ws, out, nothing, rows, x, 1)
        @test result == run_resolved(m, rows, x, 1) && result[1] == rows && result[1] === out[1]
        @test (rows, x) == before
        # The copy was made into the storage of `taken`. The storage of `held` was not filled: its
        # value was the caller's own array.
        @test taken == rows && all(==(-1.0), held.rows)
    end
end

# ---- The kernels that the driver answers for ---------------------------------
#
# `R._READS_ONLY` (filled in src/nuts_segment.jl) holds the kernels and
# functions that are handed a caller's own array under another name. An entry
# promises that no function its call runs writes an argument. Each entry is
# called here on fresh arrays, in every form in which a method calls it, and
# every argument is then compared with its copy bit for bit. An entry without a
# call fails the first assertion.

same_bits(a, b) = a === b
same_bits(a::AbstractArray, b::AbstractArray) =
    typeof(a) === typeof(b) && axes(a) == axes(b) && all(i -> a[i] === b[i], eachindex(a))
same_bits(a::Union{Tuple,NamedTuple}, b::Union{Tuple,NamedTuple}) =
    typeof(a) === typeof(b) && all(i -> same_bits(a[i], b[i]), 1:length(a))

# Variates of a segment of 4 transitions at 3 dimensions and depth 2 (normals, directions, leaf
# uniforms, doubling uniforms, one column a transition), and of one transition.
segment_variates() = (reshape(collect(1.0:12.0), 3, 4) ./ 8, [true false true false; false true false true],
    reshape(collect(1.0:12.0), 3, 4) ./ 16, reshape(collect(1.0:8.0), 2, 4) ./ 16)
transition_variates() = ([0.5, -1.5, 2.5], [true, false], [0.125, 0.5, 0.75], [0.25, 0.625])
lowrank_metric() = ([1.5, 0.5, 2.0], reshape([1.0, 0.0, 0.0], 3, 1), [4.0])
momentum_ports = (; have=(:key, :position, :inverse_mass), want=(:momentum, :tree_key))
doubling_ports = (; have=(:key, :depth), want=(:forward, :subtree_key, :choice_key))
leaf_ports = (; have=(:key, :leaf, :probability), want=:take)
# An entry, the ports a method gives it (a function has none), and fresh arguments.
const READS_ONLY_CALLS = (
    (R._segment_key, (; have=(:variates, :transition), want=:key), () -> (segment_variates(), 2)),
    (R._segment_momentum, momentum_ports, () -> ((segment_variates(), 2), [0.1, 0.2, 0.3], [1.0, 4.0, 0.25])),
    (R._segment_lowrank_momentum, momentum_ports, () -> ((segment_variates(), 2), [0.1, 0.2, 0.3], lowrank_metric())),
    (R._segment_doubling, doubling_ports, () -> ((segment_variates(), 2), 1)),
    (R._segment_leaf, leaf_ports, () -> ((segment_variates()[3], 2, 2), 1, 0.5)),
    (R._nuts_graph_momentum, momentum_ports, () -> (transition_variates(), [0.1, 0.2, 0.3], [1.0, 4.0, 0.25])),
    (R._nuts_graph_doubling, doubling_ports, () -> (transition_variates(), 1)),
    (R._nuts_graph_leaf, leaf_ports, () -> ((transition_variates()[3], 1), 1, 0.5)),
    (R._nuts_injected_momentum, nothing, () -> (transition_variates(), [0.1, 0.2, 0.3], [1.0, 4.0, 0.25])),
    (R._nuts_injected_doubling, nothing, () -> (transition_variates(), 1)),
    (R._nuts_injected_leaf, nothing, () -> ((transition_variates()[3], 1), 1, 0.5)),
)
# The forms in which a method calls an entry. A function of a black box is called as it is. A
# kernel is called by the interpreter as it was prepared, and by the Julia driver as ReactiveKernels'
# kernel for the arguments' types (`_julia_call!`). The driver's code calls that kernel as an ordinary
# function (`ws.kernels.<name>(args...)`), so the test prepares it and calls it so, in one function.
function call_forms(entry, ports)
    isnothing(ports) && return (; called=entry)
    kernel = R.PureKernel(entry; ports...)
    plan = R._julia_source_plan(kernel)
    (; interpreted=(args...) -> R.invoke_kernel(kernel, args...),
       driven=(args...) -> ReactiveKernels.prepare_nonallocating(plan, args...)(args...))
end

@testset "a kernel that the driver answers for writes no argument" begin
    without_call = [i for (i, entry) in enumerate(R._READS_ONLY) if !any(c -> first(c) === entry, READS_ONLY_CALLS)]
    @test without_call == []
    @test all(c -> R._reads_only(first(c)), READS_ONLY_CALLS)
    @test !R._reads_only(sum) && !R._reads_only(R._nuts_momentum)
    # A stream has eight draws. Six are held here: the five of a transition, and for the warm-ups the halo's
    # uniform number. Five of them are left off the list because they are given no array: keys, counts and a
    # probability. A further draw, or one that gains an array argument, is to be read again for the list. The
    # sixth is the momentum's, which the list's comment speaks of. The other two are the momentum of a dense
    # and of a low-rank metric, which the comment names as not read for the list: a third is to be named there.
    stream = R._WHMC_STREAM_DRAWS
    @test keys(stream) == (:momentum_and_tree, :doubling, :choose_leaf, :choose_doubling, :transition_key, :halo_uniform)
    @test keys(R._STREAM_MOMENTA) == (:dense, :lowrank)
    @test all(name -> all(isbitstype, values(stream[name].types(Float64))), filter(!=(:momentum_and_tree), keys(stream)))
    # The probe tells a written argument from one that was left alone.
    probe = ([1.0, NaN], (; n=2, flags=[true, false]))
    @test same_bits(probe, deepcopy(probe))
    @test !same_bits(([1.0, NaN], 2), ([1.0, 0.0], 2)) && !same_bits(([0.0],), ([-0.0],))
    for (i, (entry, ports, fresh)) in enumerate(READS_ONLY_CALLS), (form, call) in pairs(call_forms(entry, ports))
        args = fresh()
        kept = deepcopy(args)
        call(args...)
        @test (i, form, same_bits(args, kept)) == (i, form, true)
    end
end

end
