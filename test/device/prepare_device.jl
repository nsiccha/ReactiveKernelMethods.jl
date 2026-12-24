module PrepareDeviceEntry

# The entry for many chains on a device: `prepare_device` of a resolved method,
# `transition!`, `keep!`, `kept` and `device_failure`.
#
# This file has not been run. It stands outside `test/runtests.jl` and runs in
# the project of this directory, as README.md here says:
#
#   julia --startup-file=no --project=test/device test/device/prepare_device.jl
#
# It needs ReactiveKernels 0.2.289 or later, the first version with `keep!`,
# `kept`, `storage_bound` and a `launch!` that takes a backend, and
# KernelAbstractions, whose `CPU()` is PoCL from 0.10 on: the kernel is then
# compiled as for a graphics card and runs on the host.
#
# The references are the interpreter `run_resolved` for a small method, and for
# the one-step NUTS compiled Julia and the route by hand of `nuts_advance.jl`.

using Test, Random, LinearAlgebra
using ReactiveKernelMethods
using ReactiveKernels: ReactiveKernels, @kernel
using ReactiveKernels.ProceduresDevice: Shared, storage_needed, launch!, keep!, kept
using KernelAbstractions: CPU

include("chains.jl")

# ---- A small method ----------------------------------------------------------

# Steps along the target's gradient. Every chain makes as many passes as its
# own `steps` says, none among them.
@kernel climbed(position, gradient, step_size) = begin
    moved = position .+ step_size .* gradient
end
const CLIMB = PureKernel(climbed; have=(:position, :gradient, :step_size), want=:moved)
const POINT = (:position, :logdensity, :gradient)

function climb(value_and_gradient)
    names = (POINT..., :control, :step_size, :steps)
    graph = MethodGraph(Quantity[Quantity(n) for n in names])
    pass = Sequence(Transition(:position, CLIMB, (:position, :gradient, :step_size)),
        Transition((:logdensity, :gradient), value_and_gradient, (:position, :control)))
    resolve_method(MethodSpec(graph, Repeat(:steps, pass)); valid=names, outputs=POINT)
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
    short = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, gradient=:eval => TARGET,
        storage=[Float64 => 1, Int => 0, Bool => 0])
    # Every chain makes a pass here, which needs more than one number.
    failures = transition!(short, results, merge(climbing(), (; steps=[1, 1, 2, 3])))
    @test all(!iszero, failures)
    @test all(f -> occursin("storage", device_failure(short, f)), failures)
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
    @test_throws "`steps`" prepare_device(program, Base.structdiff(example, (; steps=0)); chains=CHAINS, answered...)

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

end
