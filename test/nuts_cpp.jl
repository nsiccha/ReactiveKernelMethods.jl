# One fixed-metric NUTS transition, emitted to portable C++ and called from a
# generated C11 host through the RK record header. Deterministic synthetic
# inputs and supplied variates only: no chain, fit or inference comparison.
module PortableNUTS
using Test, Random
using ReactiveKernelMethods
using ReactiveKernels: prepare
const RKM = ReactiveKernelMethods
include("nuts_cpp_fixtures.jl")

# Interpreter with the established black-box injected randomness.
function interpreted(m, args)
    s = reactive_nuts_state(m; args...)
    run!(s, m)
    NamedTuple{nuts_outputs(m)}(map(n -> read!(s, n), nuts_outputs(m)))
end

# Runs without a C++ compiler: the lowering and the portable entry, executed
# natively by RK, against the resolved schedule and the established bindings.
@testset "portable NUTS lowering, native: $name, $rule, $metric" for (name, rule, metric) in MODEL_VARIANTS
    model = MODELS[name]
    graph = method(rule, metric, :injected_graph; model)
    reference = method(rule, metric, :injected; model)
    program = resolve_method(graph; valid=nuts_inputs(graph), outputs=nuts_outputs(graph))
    all_cases = cases(metric; model)
    exemplar = reactive_nuts_prototypes(graph; all_cases[end]...)
    lowered = prepare(resolved_kernel(program, exemplar); want=:result)
    # The target's value and gradient are two results of one call, which the
    # method keeps under one name and reads through its fields. The kernel is
    # built from a form that has them as two names, without a tuple.
    made = RKM.resolved_procedure(program, exemplar)
    form = made.procedure
    @test !any(c -> startswith(String(RKM.Procedures.callee_name(c)), "tuple_of"), RKM.Procedures.callees(form))
    # The form takes the inputs of the program, in its order, and no other,
    # whatever the program is. Every source of NUTS is an input of this
    # resolve; one that is none would be a name the form computes, and its
    # example value would be held as `test/resolved_procedure.jl` shows.
    @test form.inputs == Symbol[made.names[n] for n in program.inputs]
    # The public kernel of the portable entry, as another closed method binds it.
    kernel = nuts_transition_kernel(graph; all_cases[end]...)
    @test kernel isa PureKernel && kernel.have == ENTRY && kernel.want === :result
    @test nuts_transition_kernel(graph; cached=false, all_cases[end]...).have ==
        filter(n -> !(n in (:logdensity, :gradient)), ENTRY)
    entry = (args...) -> invoke_kernel(kernel, args...)
    for args in all_cases
        expected = native(graph, args)
        # Graph randomness reads the supplied variates exactly as the
        # established black-box bindings do.
        ref = interpreted(reference, args)
        @test all(n -> isequal(expected[n], ref[n]), keys(expected))
        values = reactive_nuts_prototypes(graph; args...)
        got = lowered(map(n -> values[n], nuts_inputs(graph))...)
        @test keys(got) == nuts_outputs(graph)
        @test all(n -> isequal(got[n], expected[n]), keys(expected))
        # The entry creates every workspace inside the call.
        e = entry(map(n -> args[n], ENTRY)...)
        @test all(n -> isequal(e[n], expected[n]), keys(expected))
    end
    # At rest Stan's rule stops at the first join and DynamicHMC's fills the tree.
    if model === GAUSSIAN && rule !== :blackjax
        still = native(graph, all_cases[1])
        @test (still.n_states, still.depth, still.turning) == (rule === :stan ? (1, 1, true) : (7, 3, false))
    end
    last_case = all_cases[end]
    for f in vcat(failures(last_case, native(graph, last_case), metric),
                  model.failures(last_case, native(graph, last_case)))
        f.exception === nothing || @test_throws f.exception entry(map(n -> f.args[n], ENTRY)...)
    end
end

# The AD target's value and gradient against their closed forms.
@testset "AD target: value and gradient" begin
    rng = Xoshiro(20261207)
    evaluate = prepare(student_target; want=(:logdensity, :gradient))
    for d in (1, 3, 5)
        q, c = randn(rng, d), student_control(rng, d)
        lp, g = student(q, c)
        got_lp, got_g = evaluate(q, c)
        @test got_lp ≈ lp rtol = 1e-14
        @test got_g ≈ g rtol = 1e-13
    end
end

# Needs ReactiveKernels 0.1.533 (snag portable-c-if-ar-4082ee78): it declares
# a local assigned in both arms of an `if` (the trajectory endpoints
# `old_far`/`old_near`) for the read after it, and copies a supplied vector
# into a workspace that receives it.
@testset "portable NUTS transition, compiled: $name, $rule, $metric" for (name, rule, metric) in filter(!enzyme_variant, MODEL_VARIANTS)
    check_compiled(emitted(name, rule, metric))
end

# The AD target's source calls static Enzyme. Its text is checked here;
# `nuts_cpp_enzyme.jl` builds and runs it.
@testset "portable NUTS transition, emitted: $name, $rule, $metric" for (name, rule, metric) in filter(enzyme_variant, MODEL_VARIANTS)
    emitted(name, rule, metric)
end
end
