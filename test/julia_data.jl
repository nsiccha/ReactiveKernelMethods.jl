module TestJuliaData

# `prepare_julia(...; data)`: one native preparation serves every dataset of a
# model. The declared data are the same for every call of a run, but another
# dataset gives their arrays other lengths (snag native-prepare-j-a77784f0).

using Test
using ReactiveKernelMethods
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

end
