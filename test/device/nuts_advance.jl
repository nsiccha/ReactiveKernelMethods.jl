module NUTSAdvanceDevice

# Many chains of the one-step NUTS as one kernel of ReactiveKernels' device form,
# launched on KernelAbstractions' CPU backend, against the same chains run one by
# one in compiled Julia (`prepare_julia`).
#
# It stands outside `test/runtests.jl` and runs in the project of this directory, as
# README.md here says:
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

include("chains.jl")

# ---- The launch on KernelAbstractions' CPU backend -------------------------

# Without a backend ReactiveKernels chooses one from the arrays, and ordinary
# arrays run a plain loop. With the backend named, the same arrays go through
# the kernel of its KernelAbstractions extension (from ReactiveKernels 0.2.289).
function launch_on_cpu_backend!(device, failures, results, inputs)
    launch!(KernelAbstractions.CPU(), device, failures, results, inputs)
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
    # `supply!` gets one entry for each name that the call returns. The target is an open
    # call, whose value and gradient are one name that holds the pair.
    supply!(((values, gradients),), (positions, controls), waiting) = for s in findall(waiting)
        supplied[s] += 1
        values[s], gradients[:, s] = gaussian(positions[:, s], controls[:, s])
    end
    results = map(n -> destination(first(prototypes)[n], chains), outputs)
    failures = launch!(device, supply!, fill(-1, chains), results, over_chains(map(entry, prototypes)))
    @test all(iszero, failures)
    got = [NamedTuple{outputs}(map(x -> part(x, s), results)) for s in 1:chains]
    @test [(s, n) for s in 1:chains for n in differing(got[s], wanted[s])] == []
    @test supplied == [sum(w.gradient_counts) for w in wanted]

    # The same cut through the public entry, with the method's own names.
    # Use empty destinations and count the waiting chains afresh.
    named = prepare_device(program, first(prototypes); chains, gradient=:eval)
    inputs = NamedTuple{program.inputs}(over_chains(map(entry, prototypes)))
    answers = NamedTuple{outputs}(map(n -> destination(first(prototypes)[n], chains), outputs))
    fill!(supplied, 0)
    @test all(iszero, transition!(named, answers, supply!, inputs))
    @test isequal(Tuple(answers), results)
    @test supplied == [sum(w.gradient_counts) for w in wanted]
end

end
