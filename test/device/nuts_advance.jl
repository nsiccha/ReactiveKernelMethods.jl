module NUTSAdvanceDevice

# Many chains of the one-step NUTS as one kernel of ReactiveKernels' device form,
# launched on KernelAbstractions' CPU backend, against the same chains run one by
# one in compiled Julia (`prepare_julia`).
#
# This file has not been run. It stands outside `test/runtests.jl` and runs in
# the project of this directory, as README.md here says:
#
#   julia --startup-file=no --project=test/device test/device/nuts_advance.jl
#
# It needs:
#   - ReactiveKernels 0.2.289 or later. Its device form takes a method with
#     more than 32 inputs since 0.2.281 (the one-step NUTS by DynamicHMC's rule
#     takes 49: its arguments, the fields of its tree and three values more),
#     and 0.2.289 is the first version whose `launch!` takes a backend;
#   - KernelAbstractions, which loads ReactiveKernels' extension.
# The last test set also needs `cut_at` and `prepare_device` of a cut method as
# that version has them.
#
# What the CPU backend is depends on the version of KernelAbstractions. In 0.9
# it runs the kernel as ordinary Julia code. From 0.10 on it is PoCL: the kernel
# is compiled to OpenCL, as for a graphics card, and runs on the host. With
# 0.10, which the project here asks for, this file therefore also shows that
# the device function compiles for a device, without a card.
#
# Every chain's state is restacked before each launch and read back after it.
# That is the plainest driver and fits a test. It is not how a sampler should
# move its state.

using Test, Random, LinearAlgebra
using ReactiveKernelMethods
using ReactiveKernels: ReactiveKernels, @kernel
using ReactiveKernels.ProceduresDevice: ProceduresDevice, prepare_device, storage_needed, launch!
using KernelAbstractions: KernelAbstractions

const Procedures = ReactiveKernels.Procedures

include("../portable_gaussian.jl")

# One rule keeps the first run short. The other rule, `:blackjax`, has its own
# program and its own device function to compile.
const RULES = (:dynamichmc,)

# ---- The chains ----------------------------------------------------------

const DIMENSION = 3
const MAX_DEPTH = 4
const LEAVES = (1 << MAX_DEPTH) - 1

# Four kinds of chain, by step size: one that always reaches the depth limit, two
# that turn earlier, and one whose first step diverges (its threshold is zero).
# `columns` is the number of transitions its tapes hold.
function chain(s::Int, columns::Int; max_depth=MAX_DEPTH)
    rng = Xoshiro(40 + s)
    kind = mod1(s, 4)
    position = [0.2, -0.5, 0.7] .+ 0.05 * s
    control = [0.5, 1.0, 1.5]
    logdensity, gradient = gaussian(position, control)
    variates = (randn(rng, DIMENSION, columns), rand(rng, Bool, max_depth, columns),
        rand(rng, (1 << max_depth) - 1, columns), rand(rng, max_depth, columns))
    (; variates, position, logdensity, gradient, step_size=(0.01, 1.1, 0.2, 9.0)[kind],
        inverse_mass=[1.0, 0.8, 1.2], control, max_depth, divergence_threshold=kind == 4 ? 0.0 : 1000.0)
end

# The target as an open call of the method.
joint(q, c) = gaussian(q, c)
target() = BlackBoxKernel(:eval; native=NativeBinding(joint))
# Compiled Julia fills the gradient and returns the value.
oracle!(g, q, c) = ((value, gradient) = gaussian(q, c); g .= gradient; value)
# The device kernel calls this with a chain's own arrays. The result takes its
# storage from the argument, and nothing is allocated.
function inside(q, c)
    gradient = similar(q)
    value = zero(eltype(q))
    for i in 1:length(q)
        gradient[i] = -c[i] * q[i]
        value += q[i] * gradient[i] / 2
    end
    (value, gradient)
end

# ---- Arrays over chains --------------------------------------------------

# The device form takes every value of a chain as an array whose last axis is
# the chains: a number becomes a vector, a record a record of such arrays.
stacked(xs::AbstractVector{<:Number}) = collect(xs)
stacked(xs::AbstractVector{<:AbstractArray}) = cat(xs...; dims=ndims(first(xs)) + 1)
stacked(xs::AbstractVector{<:Tuple}) = ntuple(i -> stacked([x[i] for x in xs]), length(first(xs)))
stacked(xs::AbstractVector{<:NamedTuple}) =
    NamedTuple{keys(first(xs))}(ntuple(i -> stacked([x[i] for x in xs]), length(first(xs))))
# One chain's inputs for every chain, input by input.
over_chains(inputs::AbstractVector{<:Tuple}) = ntuple(i -> stacked([x[i] for x in inputs]), length(first(inputs)))

destination(x::Number, chains) = zeros(typeof(x), chains)
destination(x::AbstractArray, chains) = zeros(eltype(x), size(x)..., chains)
destination(x::Union{Tuple,NamedTuple}, chains) = map(y -> destination(y, chains), x)

part(x::AbstractVector, s) = x[s]
part(x::AbstractArray, s) = Array(selectdim(x, ndims(x), s))
part(x::Union{Tuple,NamedTuple}, s) = map(y -> part(y, s), x)

# ---- The comparison ------------------------------------------------------

# The two routes compute the same expressions in the same order, except inside
# a reduction over the dimension (the kinetic energy's `dot`, the target's sum):
# compiled Julia may take BLAS there, the device form a plain loop. One such
# reduction differs by at most `DIMENSION * eps` relative to the sum of the
# sizes of its terms. It enters an energy, and energies enter the weights that
# a tree adds up over at most `LEAVES + 1` leaves. Energies matter up to the
# divergence threshold, 1000. Positions and momenta come from elementwise
# arithmetic, which these two routes round alike, so they carry nothing of
# this from one transition to the next. Counts and flags are equal.
#
# A kernel that another compiler builds (PoCL, from KernelAbstractions 0.10 on)
# may also round a product and a sum as one operation. That reaches the
# elementwise arithmetic too: a position or a momentum then differs by about
# `eps` relative after a call, and a chain that the device carries by itself
# keeps the difference. Over the 40 calls below it stays near 1e-14, far inside
# the tolerance. A count or a flag differs only where so small a difference
# decides a comparison the other way.
const TOLERANCE = (LEAVES + 1) * DIMENSION * eps(Float64) * 1000

same(x::AbstractFloat, y::AbstractFloat) = isequal(x, y) || isapprox(x, y; rtol=TOLERANCE, atol=TOLERANCE)
same(x::AbstractArray, y::AbstractArray) = size(x) == size(y) && all(i -> same(x[i], y[i]), eachindex(x, y))
same(x::Union{Tuple,NamedTuple}, y::Union{Tuple,NamedTuple}) = all(map(same, Tuple(x), Tuple(y)))
same(x, y) = isequal(x, y)
# The names of the results that differ.
differing(got::NamedTuple, want::NamedTuple) = [n for n in keys(want) if !same(got[n], want[n])]

# ---- The launch on KernelAbstractions' CPU backend -------------------------

# Without a backend ReactiveKernels chooses one from the arrays, and ordinary
# arrays run a plain loop. With the backend named, the same arrays go through
# the kernel of its KernelAbstractions extension (from ReactiveKernels 0.2.289).
function launch_on_cpu_backend!(device, failures, results, inputs)
    launch!(KernelAbstractions.CPU(), device, failures, results, inputs)
end

# ---- What a chain carries from call to call --------------------------------

# What a call's results replace in the inputs of the next call: the point and
# the fields of the tree, whose names the method's own start tree gives. Besides
# these only `transition` moves, the column of the chain's tapes, which the
# caller counts up after a call that ends a transition. Every other input has
# the prototypes' value at every call. That holds for `depth` and
# `acceptance_rate` too, although a call returns them: `nuts_advance_inputs`
# says to take them from the prototypes unchanged.
moving(method, example) = (:position, :logdensity, :gradient,
    keys(nuts_advance_state(method, example.position, example.max_depth))...)
# `values` with the named ones replaced by those of `from`.
replaced(values::NamedTuple, from::NamedTuple, names) =
    merge(values, NamedTuple{names}(map(n -> from[n], names)))

# ---- The same chains in compiled Julia -------------------------------------

# Every chain, one leapfrog step per call, `steps` calls each, with the target
# as an open call that `oracle!` answers: the documented native route. For each
# chain and call: the values it was called with and the results it gave, both by
# name. A call that ends a transition moves the chain to the next column of its
# tapes.
function compiled_julia(rule, examples, steps)
    method = nuts_advance_method(; value_and_gradient=target(), rule)
    outputs = nuts_advance_outputs(method)
    carried = moving(method, first(examples))
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs)
    prototypes = [nuts_advance_prototypes(method; a...) for a in examples]
    workspace = prepare_julia(program, first(prototypes); gradient=:eval)
    map(prototypes) do prototype
        buffer() = map(n -> prototype[n] isa AbstractArray ? similar(prototype[n]) : nothing, outputs)
        buffers, turn, values = (buffer(), buffer()), 1, prototype
        called, gave = NamedTuple[], NamedTuple[]
        for _ in 1:steps
            push!(called, deepcopy(values))
            turn = 3 - turn
            result = NamedTuple{outputs}(transition!(workspace, buffers[turn], oracle!;
                inputs=map(n -> values[n], program.inputs)))
            push!(gave, deepcopy(result))
            values = replaced(values, result, carried)
            result.in_transition || (values = merge(values, (; transition=values.transition + 1)))
        end
        (; called, gave)
    end
end

# A call that ends a transition at the depth limit, and one that ends it by a
# divergence. A tree that turns at its last doubling also has `LEAVES` states,
# so the depth is asked too.
at_limit(r) = !r.in_transition && r.n_states == LEAVES && r.depth == MAX_DEPTH
divergent(r) = !r.in_transition && r.diverged

# Three calls of the reference whose storage is measured, as (chain, call): the
# first call of a chain that reaches the depth limit, the call that ends that
# transition (the last leaf of a doubling completes a subtree of every size),
# and a call that diverges.
function measured_calls(reference)
    deep = findfirst(chain -> any(at_limit, chain.gave), reference)
    diverging = findfirst(chain -> any(divergent, chain.gave), reference)
    [(deep, 1), (deep, findfirst(at_limit, reference[deep].gave)),
        (diverging, findfirst(divergent, reference[diverging].gave))]
end

# The storage a chain gets: the largest that the given calls need, doubled, and
# a little more for an element type those calls did not use. `storage_needed`
# measures one call of one chain, and NUTS takes another path at almost every
# call, so a few calls that cover the paths are measured and a margin is added.
# From ReactiveKernels 0.2.281 on a measurement compiles nothing of its own: it
# runs the device function that `prepare_device` uses. Too little storage cannot
# give a wrong pass: such a chain reports -1 and writes no result.
function storage_with_margin(procedure, calls; externals)
    needed = Dict{Type,Int}()
    for inputs in calls, (T, entries) in storage_needed(procedure, inputs...; externals)
        needed[T] = max(get(needed, T, 0), entries)
    end
    [T => 2 * entries + 64 for (T, entries) in needed]
end

@testset "many chains of the one-step NUTS as one kernel, $rule" for rule in RULES
    chains, steps = 8, 40
    # A diverging chain ends a transition at every call, so `steps` calls can use
    # `steps` columns, and the last call may move on to one more.
    examples = [chain(s, steps + 1) for s in 1:chains]
    reference = compiled_julia(rule, examples, steps)

    # The chains cover the cases: the depth limit, an earlier end, a divergence.
    ends = [r for chain in reference for r in chain.gave if !r.in_transition]
    @test any(at_limit, ends)
    @test any(r -> r.n_states < LEAVES && !r.diverged, ends)
    @test any(divergent, ends)
    @test all(chain -> count(r -> !r.in_transition, chain.gave) >= 2, reference)
    measured = measured_calls(reference)

    # Two ways for the gradient to be inside the kernel: the target a kernel of
    # the method, and the target an open call that a function answers there.
    @testset "$label" for (label, value_and_gradient, externals) in (
            ("the target inlined", TARGET, (;)), ("the target an open call", target(), (; eval=inside)))
        method = nuts_advance_method(; value_and_gradient, rule)
        outputs = nuts_advance_outputs(method)
        carried = moving(method, first(examples))
        program = resolve_method(method; valid=nuts_advance_inputs(method), outputs)
        prototypes = [nuts_advance_prototypes(method; a...) for a in examples]
        entry(values) = map(n -> values[n], program.inputs)
        # This method's inputs at call `step` of chain `s` of the reference: its
        # own example values, with what the chain carried and the column of its
        # tapes taken from the reference.
        at(s, step) = entry(replaced(prototypes[s], reference[s].called[step], (carried..., :transition)))
        blank() = map(n -> destination(first(prototypes)[n], chains), outputs)

        procedure = Procedures.update_in_place(resolved_procedure(program, first(prototypes)).procedure)
        storage = storage_with_margin(procedure, [at(s, step) for (s, step) in measured]; externals)
        # Prepared once, for every launch below.
        device = prepare_device(procedure, chains; storage, externals)

        # The device carries its own chains from here on.
        values = collect(NamedTuple, prototypes)
        failed, differences = Tuple{Int,Int,Int}[], Tuple{Int,Int,Symbol}[]
        for step in 1:steps
            failures, results = fill(-1, chains), blank()
            launch_on_cpu_backend!(device, failures, results, over_chains(map(entry, values)))
            for s in 1:chains
                failures[s] == 0 || push!(failed, (step, s, failures[s]))
                result = NamedTuple{outputs}(map(x -> part(x, s), results))
                append!(differences, [(step, s, n) for n in differing(result, reference[s].gave[step])])
                values[s] = replaced(values[s], result, carried)
                result.in_transition || (values[s] = merge(values[s], (; transition=values[s].transition + 1)))
            end
            # A chain that left the reference's path would only add noise from here on.
            isempty(failed) && isempty(differences) || break
        end
        # (step, chain, failure number): -1 says that the storage ran out.
        @test failed == []
        # (step, chain, result) of every result outside the tolerance, at the first step that has one.
        @test differences == []

        # The plain loop over the chains, which `launch!` runs for ordinary arrays,
        # gives what the kernel gives: counts and flags equal, floating-point
        # results within `TOLERANCE`, 1.1e-11, relative and absolute. Not to the
        # last bit: from KernelAbstractions 0.10 on two compilers build the two
        # sides, Julia's the loop and PoCL's the kernel, and they need not round
        # alike. By the sizes of the numbers here, rounding stays near 1e-14.
        # Anything above the tolerance is a fault: the smallest numbers that a
        # wrong step could change are the energy errors of the chains with the
        # step size 0.01, about 1e-5, and a position or a momentum moves by
        # 1e-3 or more in a step. These sizes are estimates, not measurements.
        for step in (1, steps)
            inputs = over_chains([at(s, step) for s in 1:chains])
            looped, kernel = blank(), blank()
            @test all(iszero, launch!(device, fill(-1, chains), looped, inputs))
            @test all(iszero, launch_on_cpu_backend!(device, fill(-1, chains), kernel, inputs))
            @test same(looped, kernel)
        end
    end
end

# A method that is cut at the target's call returns at every gradient request
# and is entered again with the answer. That is what the one-step entry above
# does by hand (`src/nuts_advance.jl`). Here a segment of transitions is cut and
# runs for many chains, with the gradients supplied between the kernels for all
# waiting chains at once. It gives what the segment gives, and the number of
# gradients supplied to a chain is its number of leaves.
#
# ReactiveKernels measures the storage on the first chain's run, which reaches
# the depth limit. With ordinary arrays this launch is a plain loop over the
# chains. A backend can be named for a cut method as well; this test set names
# none and holds the cut to the segment through the plain loop only.
@testset "a segment cut at its gradient, for many chains, $rule" for rule in RULES
    chains, transitions, max_depth = 6, 3, 3
    examples = [chain(s, transitions; max_depth) for s in 1:chains]
    method = nuts_segment_method(; value_and_gradient=target(), rule, metric=:diagonal)
    outputs = nuts_segment_outputs(method)
    program = resolve_method(method; valid=nuts_segment_inputs(method), outputs)
    prototypes = map(examples) do a
        adaptation = (; dual_averaging_state(a.step_size)..., adapting=false)
        nuts_segment_prototypes(method; a..., adaptation, n_transitions=transitions)
    end
    entry(values) = map(n -> values[n], program.inputs)
    wanted = [NamedTuple{outputs}(run_resolved(program, entry(values)...)) for values in prototypes]
    @test any(w -> any(w.divergences), wanted) && any(w -> !any(w.divergences), wanted)

    cut = Procedures.cut_at(resolved_procedure(program, first(prototypes)).procedure, :eval)
    # The cut comes first. After it, writes into a slice update their array in place.
    cut = Procedures.Cut(cut, Procedures.update_in_place(cut.procedure))
    device = prepare_device(cut, chains, joint, entry(first(prototypes))...)
    supplied = zeros(Int, chains)
    supply!((values, gradients), (positions, controls), waiting) = for s in findall(waiting)
        supplied[s] += 1
        values[s], gradients[:, s] = gaussian(positions[:, s], controls[:, s])
    end
    results = map(n -> destination(first(prototypes)[n], chains), outputs)
    failures = launch!(device, supply!, fill(-1, chains), results, over_chains(map(entry, prototypes)))
    @test all(iszero, failures)
    got = [NamedTuple{outputs}(map(x -> part(x, s), results)) for s in 1:chains]
    @test [(s, n) for s in 1:chains for n in differing(got[s], wanted[s])] == []
    @test supplied == [sum(w.gradient_counts) for w in wanted]
end

end
