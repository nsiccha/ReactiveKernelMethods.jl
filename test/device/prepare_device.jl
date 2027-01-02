module PrepareDeviceEntry

# The entry for many chains on a device: `prepare_device` of a resolved method,
# `transition!`, `keep!`, `kept` and `device_failure`.
#
# It stands outside `test/runtests.jl` and runs in the project of this directory, as
# README.md here says:
#
#   julia --startup-file=no --project=test/device test/device/prepare_device.jl
#
# It needs ReactiveKernels 0.2.354 or later. `keep!`, `kept`, `storage_bound`
# and a `launch!` that takes a backend are there from 0.2.289 on. From 0.2.322
# on, an error that a chain throws on a back end ends that chain alone, with
# the number -9, and a function that is only for a `Vector` runs on ordinary
# arrays. From 0.2.354 on, a gradient of `ad_value_and_gradient_kernel` is taken
# inside the kernel, and ReactiveKernels sets its storage aside by itself. It
# needs Enzyme for that gradient, and KernelAbstractions, whose `CPU()` is PoCL
# from 0.10 on: the kernel is then compiled as for a graphics card and runs on
# the host.
#
# The references are the interpreter `run_resolved` for a small method, and for
# the one-step NUTS compiled Julia and the route by hand of `nuts_advance.jl`.

using Test, Random, LinearAlgebra
using ReactiveKernelMethods
using ReactiveKernels: ReactiveKernels, @kernel, ad_value_and_gradient_kernel
using ReactiveKernels.ProceduresDevice: Shared, storage_needed, launch!, keep!, kept
using KernelAbstractions: CPU
using DifferentiationInterface: AutoEnzyme
import Enzyme

include("chains.jl")
include("launches.jl")

# The example of the docstring, which README.md has as well.
@kernel pulled(x, centre, rate) = begin
    moved = x .+ rate .* (centre .- x)
end

@testset "the example of the docstring" begin
    pull = PureKernel(pulled; have=(:x, :centre, :rate), want=:moved)
    graph = MethodGraph([Quantity(:x), Quantity(:centre), Quantity(:rate), Quantity(:steps)])
    method = MethodSpec(graph, Repeat(:steps, Transition(:x, pull, (:x, :centre, :rate))))
    program = resolve_method(method; valid=(:x, :centre, :rate, :steps), outputs=(:x,))

    device = prepare_device(program, (; x=zeros(2), centre=ones(2), rate=0.1, steps=5);
        chains=4, shared=:centre, keep=:x, backend=CPU())
    x = [0.0 1.0 2.0 3.0; 3.0 2.0 1.0 0.0]
    keep!(device, :x, x)
    failures = transition!(device, (;), (; centre=ones(2), rate=[0.1, 0.2, 0.3, 0.4], steps=[5, 3, 1, 0]))
    @test all(iszero, failures)
    # Each step takes the distance to the centre times `1 - rate`.
    @test kept(device, :x) ≈ 1 .+ (x .- 1) .* [0.9^5 0.8^3 0.7 1.0]
end

const PLAIN = Launch("a plain loop", (;), identity)
const ON_CPU = Launch("the CPU backend", (; backend=CPU()), identity)

for test in (test_answers, test_derived_gradient, test_streams), l in (PLAIN, ON_CPU)
    test(l)
end
# Stands in for the arrays of a card: a type of its own, which `similar` keeps.
# ReactiveKernels takes the form for a card where `to` gives no `Array`.
struct CardArray{T,N} <: AbstractArray{T,N}
    held::Array{T,N}
end
Base.size(x::CardArray) = size(x.held)
Base.IndexStyle(::Type{<:CardArray}) = IndexLinear()
Base.getindex(x::CardArray, i::Int) = x.held[i]
Base.setindex!(x::CardArray, v, i::Int) = (x.held[i] = v)
Base.similar(::CardArray, ::Type{T}, dims::Dims) where {T} = CardArray(Array{T}(undef, dims))

# Not on the CPU backend: without a `to` that names a card, ReactiveKernels gives this
# method Julia's own arrays, and a backend that compiles the kernel refuses those.
test_parts_in_a_list(PLAIN)

@testset "the storage is worked out for the device that `to` names" begin
    on_processor, on_card = gatherer(PLAIN), gatherer(PLAIN; to=CardArray)
    # The copy of a part of 200 numbers.
    @test on_card.storage[Float64] >= on_processor.storage[Float64] + 200
    # Launched as a plain loop, which ordinary arrays for the numbers of the chains choose.
    chains = stacked([Base.structdiff(c, (; total=0)) for c in GATHERERS])
    inputs = map(n -> chains[n], gathering().inputs)
    function launched(device)
        failures, total = fill(7, CHAINS), fill(NaN, CHAINS)
        launch!(device.method, failures, (total,), inputs)
        failures, total
    end
    @test launched(on_card) == (zeros(Int, CHAINS), [200.0 * s + 200 + s for s in 1:CHAINS])
    # With the storage of a processor no chain finds room for the copy.
    short = gatherer(PLAIN; to=CardArray, storage=on_processor.storage)
    failures, _ = launched(short)
    @test all(!=(0), failures)
    @test occursin("storage ran out", device_failure(short, first(failures)))
end

@testset "only waiting chains need an answer between kernels on $(l.name)" for l in (PLAIN, ON_CPU)
    program = climb(target())
    # The sizing run must reach the target. Chain one has zero steps.
    example = last(CLIMBERS)
    device = prepare_device(program, example; chains=CHAINS, gradient=:eval, shared=:control, l.options...)
    inputs = climbing()
    results = arrays(example, POINT, CHAINS)
    masks = Vector{Bool}[]
    function supply!((values, gradients), (positions, controls), waiting)
        push!(masks, copy(waiting))
        # Poison inactive columns. They must never reach the results.
        fill!(values, NaN)
        fill!(gradients, NaN)
        for s in findall(waiting)
            values[s], gradients[:, s] = gaussian(positions[:, s], controls[:, s])
        end
    end
    @test_throws "supply!" transition!(device, results, inputs)
    @test_throws "supply!" transition!(device, results, nothing, inputs)
    @test_throws "supply!" transition!(prepare_device(program, example; chains=CHAINS, gradient=:eval => TARGET),
        results, supply!, stacked(CLIMBERS))
    # An exception from the host callback reaches the caller. A fresh call
    # must work even after the host left the first request unanswered.
    @test_throws "target failed" transition!(device, results, (args...) -> error("target failed"), inputs)
    function interrupt!(supplied, request, waiting)
        isempty(masks) && return supply!(supplied, request, waiting)
        push!(masks, copy(waiting))
        first(supplied)[findfirst(waiting)] = NaN
        error("partial answer")
    end
    @test_throws "partial answer" transition!(device, results, interrupt!, inputs)
    @test masks == [inputs.steps .>= i for i in 1:2]
    for steps in (reverse(inputs.steps), inputs.steps)
        empty!(masks)
        foreach(x -> fill!(x, NaN), results)
        @test all(iszero, transition!(device, results, supply!, merge(inputs, (; steps))))
        @test masks == [steps .>= i for i in 1:maximum(steps)]
        expected = [interpreted(program, merge(c, (; steps=steps[s]))) for (s, c) in enumerate(CLIMBERS)]
        @test [(s, n) for s in 1:CHAINS for n in differing(part(results, s), expected[s])] == []
    end
    # A failed chain is absent from the requests. Its failure number belongs
    # to the cut procedure, whose steps differ from the original's.
    empty!(masks)
    steps = [0, -1, 2, 3]
    failures = transition!(device, results, supply!, merge(inputs, (; steps)))
    @test findall(!iszero, failures) == [2]
    @test occursin("repeat count", device_failure(device, failures[2]))
    @test masks == [steps .>= i for i in 1:maximum(steps)]
    @test [(s, n) for s in (1, 3, 4) for n in differing(part(results, s), interpreted(program, CLIMBERS[s]))] == []
end

# The first two gradients stay live until the subtraction. Reusing the
# second gradient for both would send zero to the third call during sizing.
function difference(a, b)
    x, y = a isa Tuple ? (last(a), last(b)) : (a, b)
    z = similar(x)
    z[1] = x[1] - y[1]
    z
end

@testset "sizing owns each gradient, with a pair under one name: $paired" for paired in (false, true)
    scratch = zeros(1)
    function slope(x, g)
        x[1] > 0 || error("expected a positive position")
        g[1] = -x[1]
        (-x[1]^2 / 2, g)
    end
    allocating(x) = slope(x, zeros(1))
    reusing(x) = slope(x, scratch)
    # Both the default phase name and the first alternative are inputs here.
    example = (; phase=[1.0], phase_2=[2.0], position=zeros(1), a=0.0, b=0.0, c=0.0,
        ga=zeros(1), gb=zeros(1), gc=zeros(1), first_pair=(0.0, zeros(1)),
        second_pair=(0.0, zeros(1)), third_pair=(0.0, zeros(1)))
    first_out, second_out, outputs = paired ? ((:first_pair,), (:second_pair,), (:third_pair,)) :
        ((:a, :ga), (:b, :gb), (:c, :gc))
    function three_calls(f, other=f)
        graph = MethodGraph(Quantity[Quantity(n) for n in keys(example)])
        target = BlackBoxKernel(:eval; native=NativeBinding(f))
        final = BlackBoxKernel(:eval; native=NativeBinding(other))
        subtract = BlackBoxKernel(:difference; native=NativeBinding(difference))
        body = Sequence(Transition(first_out, target, (:phase,)), Transition(second_out, target, (:phase_2,)),
            Transition(:position, subtract, (last(first_out), last(second_out))), Transition(outputs, final, (:position,)))
        resolve_method(MethodSpec(graph, body); valid=(:phase, :phase_2), outputs)
    end
    bindings = (; difference)
    @test_throws "different native functions" prepare_device(three_calls(allocating, reusing), example;
        chains=1, gradient=:eval, bindings)
    @test_throws "`difference`" prepare_device(three_calls(allocating), example; chains=1, gradient=:eval)
    expected = interpreted(three_calls(allocating), example)
    for f in (allocating, reusing)
        program = three_calls(f)
        @test interpreted(program, example) == expected
        device = prepare_device(program, example; chains=1, gradient=:eval, bindings)
        results = arrays(example, outputs, 1)
        function supply!(supplied, (x,), waiting)
            values, gradients = paired ? only(supplied) : supplied
            values[1], gradients[:, 1] = allocating(x[:, 1])
        end
        @test all(iszero, transition!(device, results, supply!, stacked([NamedTuple{program.inputs}(example)])))
        @test part(results, 1) == expected
    end
end

@testset "a kept input that the method leaves alone keeps its value" begin
    names = (POINT..., :step_size)
    program = climb(target(); outputs=names)
    device = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, keep=names, gradient=:eval => TARGET)
    foreach(n -> keep!(device, n, climbing()[n]), names)
    for _ in 1:2
        @test all(iszero, transition!(device, (;), (; control=CONTROL, steps=climbing().steps)))
    end
    @test kept(device, :step_size) == climbing().step_size
    expected = map(c -> foldl((c, _) -> merge(c, interpreted(program, c)), 1:2; init=c), CLIMBERS)
    @test [(s, n) for s in 1:CHAINS for n in POINT if !same(part(kept(device, n), s), expected[s][n])] == []
end

@testset "a chain that fails says where, and leaves the others alone" begin
    program = climb(target())
    expected = [interpreted(program, c) for c in CLIMBERS]
    device = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, gradient=:eval => TARGET)
    results = map(x -> fill!(x, 7.0), arrays(first(CLIMBERS), POINT, CHAINS))
    failures = transition!(device, results, merge(climbing(), (; steps=[0, -1, 2, 3])))
    @test findall(!iszero, failures) == [2]
    @test occursin("repeat count", device_failure(device, failures[2]))
    # A failed chain writes no result.
    @test all(x -> all(==(7.0), part(x, 2)), results)
    @test all(s -> isempty(differing(part(results, s), expected[s])), (1, 3, 4))

    # Too little storage is a number as well, and the message says what to do.
    # The position is copied before the first pass, and finds no place.
    short = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, gradient=:eval => TARGET,
        storage=[Float64 => 1, Int => 0, Bool => 0])
    failures = transition!(short, results, merge(climbing(), (; steps=[1, 1, 2, 3])))
    @test failures == fill(-1, CHAINS)
    # The numbers of the arrays' own failures, which `ProceduresDevice.status` lists,
    # and -9 of a chain that an error ended on a back end.
    for (number, words) in (0 => "succeeded", -1 => "storage", -2 => "out of range", -3 => "different sizes",
            -4 => "no entries", -8 => "quantile", -9 => "threw an error")
        @test occursin(words, device_failure(short, number))
    end
    # -9 can stand for storage that ran out before the error, so its words name the storage too.
    @test occursin("storage", device_failure(short, -9))
    # -5 to -7 are a mapped call's own, and such a call reports a place in the
    # method. -10 is no number of the device form.
    @test_throws ArgumentError device_failure(short, -5)
    @test_throws ArgumentError device_failure(short, -10)
end

# The plain loop hands the error to the caller. `CPU()` of KernelAbstractions
# 0.10 compiles the kernel as for a graphics card, where the error ends its
# chain alone.
@testset "an error thrown in the target ends a call on the plain loop, and `NaN` is a result" begin
    program = climb(target())
    expected = [interpreted(program, c) for c in CLIMBERS]
    prepare(f; options...) = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control,
        bindings=(; eval=f), options...)
    storage = prepare(inside).storage

    results = arrays(first(CLIMBERS), POINT, CHAINS)
    @test all(iszero, transition!(prepare(careful; storage), results, far()))
    @test isnan(results.logdensity[3])
    @test all(s -> isempty(differing(part(results, s), expected[s])), (1, 2, 4))

    device = prepare(strict; storage)
    foreach(x -> fill!(x, 7.0), results)
    @test_throws DomainError transition!(device, results, far())
    # The chains before it have their results, and those after it have not run.
    @test all(s -> isempty(differing(part(results, s), expected[s])), 1:2)
    @test all(x -> all(==(7.0), part(x, 3)) && all(==(7.0), part(x, 4)), results)
    # Nothing of it is left in the next call.
    @test all(iszero, transition!(device, results, climbing()))
    @test all(s -> isempty(differing(part(results, s), expected[s])), 1:CHAINS)
end
test_thrown_error(ON_CPU)

# The target for Julia's own arrays alone: the device form's arrays are no `Vector`.
vectors_only(q::Vector{Float64}, c::Vector{Float64}) = inside(q, c)

@testset "a function that is only for a `Vector` runs on the plain loop, with copies" begin
    program = climb(target())
    expected = [interpreted(program, c) for c in CLIMBERS]
    prepare(; options...) = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control,
        bindings=(; eval=vectors_only), options...)

    # The first call finds the need, and its chain starts again.
    device = prepare()
    results = arrays(first(CLIMBERS), POINT, CHAINS)
    @test all(iszero, transition!(device, results, climbing()))
    @test all(s -> isempty(differing(part(results, s), expected[s])), 1:CHAINS)

    # So does a chain that keeps its point: this method gives the point a new
    # array at every pass and writes into none, so the first run has changed
    # nothing that the chain keeps.
    staying = prepare(; keep=POINT)
    foreach(n -> keep!(staying, n, climbing()[n]), POINT)
    moving_only = (; control=CONTROL, step_size=climbing().step_size, steps=climbing().steps)
    @test all(iszero, transition!(staying, (;), moving_only))
    @test [(s, n) for s in 1:CHAINS for n in POINT if !same(part(kept(staying, n), s), expected[s][n])] == []
end

@kernel incremented(position, index, value) = begin
    updated = position[index] + value
end

@testset "reset kept slices after the plain loop discovers it needs copies" begin
    # Write a kept entry before calling the Vector-only target. Replaying a
    # partly written chain could apply an update twice, so transition! must
    # report KeptChanged and let the caller restore the state.
    names = (POINT..., :control, :index, :value, :updated)
    graph = MethodGraph(Quantity[Quantity(n) for n in names])
    add = PureKernel(incremented; have=(:position, :index, :value), want=:updated)
    increment = Transition(:updated, add, (:position, :index, :value))
    write = Transition(:position, ReactiveKernelMethods._ReplaceSlice{1}(1), (:position, :index, :updated))
    evaluate = Transition((:logdensity, :gradient), target(), (:position, :control))
    program = resolve_method(MethodSpec(graph, Sequence(increment, write, evaluate));
        valid=(:position, :index, :value, :control), outputs=POINT)
    examples = [merge(c, (; index=mod1(s, DIMENSION), value=2.0 * s)) for (s, c) in enumerate(CLIMBERS)]
    device = prepare_device(program, first(examples); chains=CHAINS, keep=:position, bindings=(; eval=vectors_only))
    inputs = stacked([NamedTuple{(:index, :value, :control)}(c) for c in examples])
    results = arrays(first(examples), (:logdensity, :gradient), CHAINS)
    keep!(device, :position, climbing().position)
    @test_throws ReactiveKernels.ProceduresDevice.KeptChanged transition!(device, results, inputs)
    # Change the start so the retry has to use the restored values.
    restored = [merge(c, (; position=c.position .+ 1)) for c in examples]
    keep!(device, :position, stacked([c.position for c in restored]))
    @test all(iszero, transition!(device, results, inputs))
    got = merge(results, (; position=kept(device, :position)))
    @test [(s, n) for s in 1:CHAINS for n in differing(part(got, s), interpreted(program, restored[s]))] == []
end

@noinline entry_bytes(device, results, inputs) = @allocated transition!(device, results, inputs)
@noinline launch_bytes(method, failures, results, inputs) = @allocated launch!(method, failures, results, inputs)

@testset "a warm call allocates no more than ReactiveKernels' own launch" begin
    program = climb(target())
    device = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, gradient=:eval => TARGET)
    results, inputs = arrays(first(CLIMBERS), POINT, CHAINS), climbing()
    by_position = map(n -> n === :control ? Shared(CONTROL) : inputs[n], program.inputs)
    entry_bytes(device, results, inputs)
    launch_bytes(device.method, device.failures, Tuple(results), by_position)
    @test entry_bytes(device, results, inputs) <=
        launch_bytes(device.method, device.failures, Tuple(results), by_position)
end

# Each refusal below is a sentence of the docstrings of `prepare_device` and
# `transition!`: what a call cannot do is said when it is asked for, by the
# name of the value, and not as a number per chain or a result that is wrong.
@testset "what cannot run is refused by name" begin
    program, example = climb(target()), first(CLIMBERS)
    prepare(; options...) = prepare_device(program, example; chains=CHAINS, options...)
    # Only an explicit gradient name selects a cut. The target must have one
    # answer, and a cut cannot keep state between calls.
    @test_throws "`eval`" prepare()
    @test_throws "`other`" prepare(; bindings=(; eval=TARGET, other=TARGET))
    @test_throws "`gradient`" prepare(; gradient=42)
    @test_throws "`other`" prepare(; gradient=:other)
    @test_throws "both answer" prepare(; gradient=:eval, bindings=(; eval=inside))
    @test_throws "`keep`" prepare(; gradient=:eval, keep=:position)
    @test_throws "`bindings`" prepare(; gradient=:eval => inside)
    answered = (; gradient=:eval => TARGET)
    @test_throws "`shared`" prepare(; shared=:absent, answered...)
    @test_throws "`keep`" prepare(; keep=:absent, answered...)
    @test_throws "`control`" prepare(; shared=:control, keep=:control, answered...)
    @test_throws "both answer" prepare(; bindings=(; eval=TARGET), answered...)
    # Each call would start from the value that `keep!` set, whatever the last one did.
    @test_throws "`step_size`" prepare(; keep=(:position, :step_size), answered...)
    @test_throws "`steps`" prepare_device(program, Base.structdiff(example, (; steps=0)); chains=CHAINS, answered...)
    @test_throws "`step_size`" prepare_device(program, merge(example, (; step_size="0.1")); chains=CHAINS, answered...)
    @test_throws "at least one chain" prepare_device(program, example; chains=0, answered...)

    device = prepare(; shared=:control, keep=:position, answered...)
    results, inputs = arrays(example, (:logdensity, :gradient), CHAINS), Base.structdiff(climbing(), (; position=0))
    # What a chain keeps has to be set once, and is then neither passed nor received.
    @test_throws "`position`" transition!(device, results, inputs)
    keep!(device, :position, climbing().position)
    @test all(iszero, transition!(device, results, inputs))
    @test_throws "`position`" transition!(device, results, climbing())
    @test_throws "`position`" transition!(device, merge(results, (; position=climbing().position)), inputs)
    # Every other value is passed, with the chains on its last axis unless it is shared.
    @test_throws "`steps`" transition!(device, results, Base.structdiff(inputs, (; steps=0)))
    @test_throws "`gradient`" transition!(device, (; logdensity=results.logdensity), inputs)
    @test_throws "`other`" transition!(device, merge(results, (; other=zeros(CHAINS))), inputs)
    @test_throws DimensionMismatch transition!(device, results, merge(inputs, (; steps=zeros(Int, CHAINS + 1))))
    @test_throws DimensionMismatch transition!(device, results, merge(inputs, (; control=repeat(CONTROL, 1, CHAINS))))
    @test_throws "`step_size`" transition!(device, results, merge(inputs, (; step_size=zeros(Float32, CHAINS))))
    @test_throws "`gradient`" keep!(device, :gradient, results.gradient)
    @test_throws "`gradient`" kept(device, :gradient)
end

# ---- The one-step NUTS -------------------------------------------------------

@testset "the one-step NUTS through the entry, $rule" for rule in RULES
    setup = one_step(rule)
    (; chains, steps, reference, outputs, program, prototypes) = setup
    ends = [r for chain in reference for r in chain.gave if !r.in_transition]
    @test any(at_limit, ends) && any(divergent, ends)

    # The same launch written by hand, as `nuts_advance.jl` drives it, gives the
    # same bits: the entry adds names and checks, and no arithmetic.
    example, seconds = first(prototypes), Pair{String,Float64}[]
    common = NamedTuple{COMMON}(example)
    device = timed(() -> prepare_device(program, example; chains, gradient=:eval => TARGET, shared=COMMON), seconds, "to prepare")
    procedure = Procedures.update_in_place(resolved_procedure(program, example; bindings=(; eval=TARGET)).procedure)
    by_hand = prepare_device(procedure, chains; storage=device.storage)
    for step in (1, steps)
        inputs = merge(stacked([NamedTuple{program.inputs}(reference[s].called[step]) for s in 1:chains]), common)
        by_position = map(n -> n in COMMON && inputs[n] isa AbstractArray ? Shared(inputs[n]) : inputs[n], program.inputs)
        got, wanted = arrays(example, outputs, chains), arrays(example, outputs, chains)
        @test all(iszero, timed(() -> transition!(device, got, inputs), seconds, "call $step"))
        @test all(iszero, launch!(by_hand, fill(-1, chains), Tuple(wanted), by_position))
        @test isequal(got, wanted)
    end
    report("The one-step NUTS of $chains chains on a plain loop", seconds)
    test_one_step(ON_CPU, setup)
end

test_stream_step(PLAIN)
test_stream_step(ON_CPU)

end
