module PrepareDeviceEntry

# The entry for many chains on a device: `prepare_device` of a resolved method,
# `transition!`, `keep!`, `kept` and `device_failure`.
#
# It ran on 27 December 2026, on a CPU and on no card (143 checks). It stands outside `test/runtests.jl` and runs in
# the project of this directory, as README.md here says:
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

# ---- A small method ----------------------------------------------------------

# Steps along the target's gradient. Every chain makes as many passes as its
# own `steps` says, none among them.
@kernel climbed(position, gradient, step_size) = begin
    moved = position .+ step_size .* gradient
end
const CLIMB = PureKernel(climbed; have=(:position, :gradient, :step_size), want=:moved)
const POINT = (:position, :logdensity, :gradient)

function climb(value_and_gradient; outputs=POINT)
    names = (POINT..., :control, :step_size, :steps)
    graph = MethodGraph(Quantity[Quantity(n) for n in names])
    pass = Sequence(Transition(:position, CLIMB, (:position, :gradient, :step_size)),
        Transition((:logdensity, :gradient), value_and_gradient, (:position, :control)))
    resolve_method(MethodSpec(graph, Repeat(:steps, pass)); valid=names, outputs)
end

function climber(s)
    position, control = [0.2, -0.5, 0.7] .+ 0.1 * s, [0.5, 1.0, 1.5]
    logdensity, gradient = gaussian(position, control)
    (; position, logdensity, gradient, control, step_size=0.05 * s, steps=s - 1)
end

const CHAINS = 4
const CLIMBERS = [climber(s) for s in 1:CHAINS]
const CONTROL = first(CLIMBERS).control

# One chain by the interpreter, from the values `c`.
interpreted(program, c) = NamedTuple{program.outputs}(run_resolved(program, map(n -> c[n], program.inputs)...))
# One array over the chains for each of `names`, like the example's value.
arrays(example, names, chains) = NamedTuple{names}(map(n -> destination(example[n], chains), names))
# The chains' values as `transition!` takes them, the target's data once for all.
climbing() = merge(stacked(CLIMBERS), (; control=CONTROL))

# The target answered inside the kernel, by a kernel that is inlined and by a
# function of the chain's own arrays.
const ANSWERS = (("a kernel", (; gradient=:eval => TARGET)), ("a function", (; bindings=(; eval=inside))))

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

const LAUNCHES = (("a plain loop", nothing), ("the CPU backend", CPU()))

@testset "$launch gives what the interpreter gives, the target $answer" for (launch, backend) in LAUNCHES, (answer, answered) in ANSWERS
    program = climb(target())
    expected = [interpreted(program, c) for c in CLIMBERS]

    device = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, backend, answered...)
    results = arrays(first(CLIMBERS), POINT, CHAINS)
    @test transition!(device, results, climbing()) == zeros(Int, CHAINS)
    @test [(s, n) for s in 1:CHAINS for n in differing(part(results, s), expected[s])] == []

    # The point stays on the device: three calls continue each other, and the
    # host passes and receives nothing of it.
    staying = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, keep=POINT, backend, answered...)
    foreach(n -> keep!(staying, n, climbing()[n]), POINT)
    moving_only = (; control=CONTROL, step_size=climbing().step_size, steps=climbing().steps)
    for _ in 1:3
        @test all(iszero, transition!(staying, (;), moving_only))
    end
    expected = map(c -> foldl((c, _) -> merge(c, interpreted(program, c)), 1:3; init=c), CLIMBERS)
    @test [(s, n) for s in 1:CHAINS for n in POINT if !same(part(kept(staying, n), s), expected[s][n])] == []
end

# The target with a gradient that nobody writes: ReactiveKernels derives it from
# the log density. The kernel around it takes the pair apart as the one does that
# a warm-up makes of a model's `logdensity` (`_density_target`). The density has
# products of entries alone, because `CPU()` of KernelAbstractions 0.10 cannot
# compile the derivative of `exp`, of a matrix product, or of a branch over data
# that is bound to the kernel.
@kernel gaussian_density(position::Vector{Float64}, control::Vector{Float64}) = begin
    logdensity = -sum(control .* position .* position) / 2
end
const SLOPE = ad_value_and_gradient_kernel(gaussian_density, AutoEnzyme(); active=:position, want=:logdensity)
@kernel derived_gaussian(position, control) = begin
    pair = SLOPE(position, control)
    logdensity = pair[1]
    gradient = pair[2]
end
const DERIVED = PureKernel(derived_gaussian; have=(:position, :control), want=(:logdensity, :gradient))

# The three places where a method can have it, each with the target that the
# method is built on and what `prepare_device` is given. In the last one no black
# box is left, so nothing that the caller gives tells of a derivative.
const DERIVED_AT = (("in the kernel that answers the target", target(), (; gradient=:eval => DERIVED)),
    ("as the target's answer itself", target(), (; bindings=(; eval=SLOPE))),
    ("in a kernel of the method", DERIVED, (;)))

# Without storage for its derivative every chain would end with the number -1.
@testset "$launch gives a derived gradient what the written one gives, $place" for
        (launch, backend) in LAUNCHES, (place, value_and_gradient, answered) in DERIVED_AT
    written = climb(TARGET)
    expected = [interpreted(written, c) for c in CLIMBERS]
    device = prepare_device(climb(value_and_gradient), first(CLIMBERS);
        chains=CHAINS, shared=:control, backend, answered...)
    results = arrays(first(CLIMBERS), POINT, CHAINS)
    # The second call finds the storage as the first one left it.
    for _ in 1:2
        foreach(x -> fill!(x, NaN), results)
        @test transition!(device, results, climbing()) == zeros(Int, CHAINS)
        @test [(s, n) for s in 1:CHAINS for n in differing(part(results, s), expected[s])] == []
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

# A method draws inside the kernel where its draws are kernels: a number is a
# function of the stream's key and counter, and a chain has a stream of its own.
@kernel jittered(position, rng) = begin
    moved = position .+ ReactiveKernels.random_normals(rng.key, rng.counter, length(position))
end
@kernel scaled(position, settings) = begin
    moved = position .+ settings.scale .* ReactiveKernels.random_normals(settings.rng.key, settings.rng.counter, length(position))
end

@testset "a chain draws from its stream what the interpreter draws, on $launch" for (launch, backend) in LAUNCHES
    names = (:position, :rng)
    move = PureKernel(jittered; have=names, want=:moved)
    drawn = MethodSpec(MethodGraph(Quantity[Quantity(n) for n in names]), Transition(:position, move, names))
    program = resolve_method(drawn; valid=names, outputs=(:position,))
    drawing = [(; position=[0.2, -0.5, 0.7], rng=random_stream(key, 4)) for key in (7, -8, 2^40 + 9)]
    expected = [interpreted(program, c) for c in drawing]
    @test !same(expected[1].position, expected[2].position)

    device = prepare_device(program, first(drawing); chains=3, backend)
    results = arrays(first(drawing), (:position,), 3)
    @test all(iszero, transition!(device, results, stacked(drawing)))
    @test [s for s in 1:3 if !isempty(differing(part(results, s), expected[s]))] == []

    # With one stream for all, every chain would draw the same numbers: by itself, in a record, and kept.
    @test_throws "the stream `rng`" prepare_device(program, first(drawing); chains=3, shared=:rng, backend)
    names = (:position, :settings)
    move = PureKernel(scaled; have=names, want=:moved)
    method = MethodSpec(MethodGraph(Quantity[Quantity(n) for n in names]), Transition(:position, move, names))
    example = (; position=[0.2, -0.5, 0.7], settings=(; scale=0.5, rng=random_stream(7, 4)))
    @test_throws "the stream `settings.rng`" prepare_device(
        resolve_method(method; valid=names, outputs=(:position,)), example; chains=3, shared=:settings, backend)
    keeping = prepare_device(resolve_method(drawn; valid=keys(first(drawing)), outputs=(:position, :rng)),
        first(drawing); chains=3, keep=:rng, backend)
    @test_throws "the stream `rng`" keep!(keeping, :rng, random_stream(7, 4))
    # One counter for all is no such stream: the keys differ.
    keep!(keeping, :rng, (; key=[c.rng.key for c in drawing], counter=4))
    # New arrays: `results` holds the right numbers already.
    fresh = arrays(first(drawing), (:position,), 3)
    @test all(iszero, transition!(keeping, fresh, (; position=stacked(drawing).position)))
    @test [s for s in 1:3 if !isempty(differing(part(fresh, s), expected[s]))] == []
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

# Two targets without a value where the first coordinate is above 1. One throws
# there, as `log(-1.0)` does, and the other returns `NaN`.
strict(q, c) = q[1] > 1 ? throw(DomainError(q[1])) : inside(q, c)
careful(q, c) = ((value, gradient) = inside(q, c); (q[1] > 1 ? oftype(value, NaN) : value, gradient))

# The plain loop hands the error to the caller. `CPU()` of KernelAbstractions
# 0.10 compiles the kernel as for a graphics card, where the error ends its
# chain alone.
@testset "an error thrown in the target ends a call on the plain loop and one chain on the CPU backend, and `NaN` is a result" begin
    program = climb(target())
    expected = [interpreted(program, c) for c in CLIMBERS]
    prepare(f; options...) = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control,
        bindings=(; eval=f), options...)
    storage = prepare(inside).storage
    position = copy(climbing().position)
    position[1, 3] = 50.0
    far = merge(climbing(), (; position))

    results = arrays(first(CLIMBERS), POINT, CHAINS)
    @test all(iszero, transition!(prepare(careful; storage), results, far))
    @test isnan(results.logdensity[3])
    @test all(s -> isempty(differing(part(results, s), expected[s])), (1, 2, 4))

    device = prepare(strict; storage)
    foreach(x -> fill!(x, 7.0), results)
    @test_throws DomainError transition!(device, results, far)
    # The chains before it have their results, and those after it have not run.
    @test all(s -> isempty(differing(part(results, s), expected[s])), 1:2)
    @test all(x -> all(==(7.0), part(x, 3)) && all(==(7.0), part(x, 4)), results)
    # Nothing of it is left in the next call.
    @test all(iszero, transition!(device, results, climbing()))
    @test all(s -> isempty(differing(part(results, s), expected[s])), 1:CHAINS)

    # On the back end the chain that throws has the number -9, and the others have their results.
    device = prepare(strict; storage, backend=CPU())
    failures = transition!(device, results, far)
    @test failures == [0, 0, -9, 0]
    @test occursin("threw an error", device_failure(device, failures[3]))
    @test all(s -> isempty(differing(part(results, s), expected[s])), (1, 2, 4))
    # Nothing of it is left in the next call.
    @test all(iszero, transition!(device, results, climbing()))
    @test all(s -> isempty(differing(part(results, s), expected[s])), 1:CHAINS)
end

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
    # nothing that the chain keeps. A method that updates a kept array in place,
    # slice by slice, ends its first call with `KeptChanged` instead. No method
    # of this file is one, and that sentence of `transition!` has no test yet.
    staying = prepare(; keep=POINT)
    foreach(n -> keep!(staying, n, climbing()[n]), POINT)
    moving_only = (; control=CONTROL, step_size=climbing().step_size, steps=climbing().steps)
    @test all(iszero, transition!(staying, (;), moving_only))
    @test [(s, n) for s in 1:CHAINS for n in POINT if !same(part(kept(staying, n), s), expected[s][n])] == []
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
    # Every black box needs an answer inside the kernel, and none is left between kernels unasked.
    @test_throws "`eval`" prepare()
    @test_throws "`other`" prepare(; bindings=(; eval=TARGET, other=TARGET))
    @test_throws "`gradient`" prepare(; gradient=:eval)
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

# The values every chain of `chains.jl` has in common.
const COMMON = (:inverse_mass, :control, :max_depth)

@testset "the one-step NUTS through the entry, $rule" for rule in RULES
    chains, steps = 8, 40
    # A diverging chain ends a transition at every call, so `steps` calls can use
    # `steps` columns, and the last call may move on to one more.
    examples = [chain(s, steps + 1) for s in 1:chains]
    reference = compiled_julia(rule, examples, steps)
    ends = [r for chain in reference for r in chain.gave if !r.in_transition]
    @test any(at_limit, ends) && any(divergent, ends)

    method = nuts_advance_method(; value_and_gradient=target(), rule)
    outputs = nuts_advance_outputs(method)
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs)
    prototypes = [nuts_advance_prototypes(method; a...) for a in examples]
    example = first(prototypes)
    common = NamedTuple{COMMON}(example)
    answered = (; gradient=:eval => TARGET, shared=COMMON)
    seconds = Pair{String,Float64}[]
    function timed(f, what)
        local value
        push!(seconds, what => @elapsed(value = f()))
        value
    end

    # The same launch written by hand, as `nuts_advance.jl` drives it, gives the
    # same bits: the entry adds names and checks, and no arithmetic.
    device = timed(() -> prepare_device(program, example; chains, answered...), "to prepare")
    procedure = Procedures.update_in_place(resolved_procedure(program, example; bindings=(; eval=TARGET)).procedure)
    by_hand = prepare_device(procedure, chains; storage=device.storage)
    for step in (1, steps)
        inputs = merge(stacked([NamedTuple{program.inputs}(reference[s].called[step]) for s in 1:chains]), common)
        by_position = map(n -> n in COMMON && inputs[n] isa AbstractArray ? Shared(inputs[n]) : inputs[n], program.inputs)
        got, wanted = arrays(example, outputs, chains), arrays(example, outputs, chains)
        @test all(iszero, timed(() -> transition!(device, got, inputs), "the plain loop at call $step"))
        @test all(iszero, launch!(by_hand, fill(-1, chains), Tuple(wanted), by_position))
        @test isequal(got, wanted)
    end

    # The point and the tree stay on the device for all calls. The host moves a
    # chain to the next column of its tapes when a call has ended a transition.
    carried = moving(method, first(examples))
    returned = filter(n -> !(n in carried), outputs)
    passed = filter(n -> !(n in carried), program.inputs)
    device = timed(() -> prepare_device(program, example; chains, keep=carried, backend=CPU(), answered...),
        "to prepare with the state kept")
    start = stacked([NamedTuple{carried}(p) for p in prototypes])
    foreach(n -> keep!(device, n, start[n]), carried)
    inputs = merge(stacked([NamedTuple{passed}(p) for p in prototypes]), common)
    results = arrays(example, returned, chains)
    failed, differences = Tuple{Int,Int,String}[], Tuple{Int,Int,Symbol}[]
    for step in 1:steps
        launched = () -> transition!(device, results, inputs)
        failures = step in (1, steps) ? timed(launched, "the kernel at call $step") : launched()
        got = merge(results, NamedTuple{carried}(map(n -> kept(device, n), carried)))
        for s in 1:chains
            failures[s] == 0 || push!(failed, (step, s, device_failure(device, failures[s])))
            append!(differences, [(step, s, n) for n in differing(part(got, s), reference[s].gave[step])])
        end
        inputs.transition .+= .!got.in_transition
        # A chain that left the reference's path would only add noise from here on.
        isempty(failed) && isempty(differences) || break
    end
    # (call, chain, message)
    @test failed == []
    # (call, chain, result) of every result outside the tolerance of `chains.jl`.
    @test differences == []
    @info "The one-step NUTS of $chains chains through `prepare_device`, seconds: " *
        join((string(what, " ", round(spent; sigdigits=3)) for (what, spent) in seconds), ", ")
end

# ---- The one-step NUTS from a stream -----------------------------------------

# With `nuts_randomness(:stream)` the step draws inside the kernel. A chain has
# one integer for a key, and the caller gives the number of its transition,
# which counts from 1. The prototypes refuse a number below 1 by name. A device
# method that is prepared takes the numbers of a call as they are, and the
# program itself refuses such a number, by an error that its kernel throws. On
# the plain loop that error ends the call, as an error of the target does above.
@testset "the one-step NUTS from a stream refuses a transition number below 1 on the plain loop" begin
    chains = 3
    method = nuts_advance_method(; value_and_gradient=target(), randomness=nuts_randomness(:stream))
    outputs = nuts_advance_outputs(method)
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs)
    # The chains of `chains.jl` without their tapes, each with a key of its own.
    keyed(s) = (given = chain(s, 1);
        merge(NamedTuple{filter(!=(:variates), keys(given))}(given), (; chain_key=40 + s)))
    prototypes = [nuts_advance_prototypes(method; keyed(s)...) for s in 1:chains]
    example = first(prototypes)
    device = prepare_device(program, example; chains, gradient=:eval => TARGET, shared=COMMON)
    inputs = merge(stacked([NamedTuple{program.inputs}(p) for p in prototypes]), NamedTuple{COMMON}(example))
    results = arrays(example, outputs, chains)

    @test inputs.transition == fill(1, chains)
    @test all(iszero, transition!(device, results, inputs))
    # The count stays while a tree grows and moves on by one with it.
    @test results.transition == inputs.transition .+ .!results.in_transition
    for number in (0, -3)
        numbered = merge(inputs, (; transition=[1, number, 1]))
        @test_throws "counts a chain's transitions from 1" transition!(device, results, numbered)
    end
    # Nothing of it is left in the next call.
    @test all(iszero, transition!(device, results, inputs))
    @test results.transition == inputs.transition .+ .!results.in_transition
end

end
