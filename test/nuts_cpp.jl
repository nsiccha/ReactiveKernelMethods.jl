# One fixed-metric NUTS transition, emitted to portable C++ and called from a
# generated C11 host through the RK record header. Deterministic synthetic
# inputs, with supplied variates or a stream's key: no chain, fit or inference
# comparison.
module PortableNUTS
using Test, Random
using ReactiveKernelMethods
using ReactiveKernelsCpp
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

# With a stream an entry takes the chain's key and the number of a transition
# in place of the tapes, and draws inside the call. A normal number takes the
# C library's logarithm, which can differ from Julia's in the last bit
# (`portable_c_host.jl`). A transition carries that to a coordinate next to
# zero, so a value has an allowance of its own there.
const DRAWN_ATOL = 1e-12
# Every value that a call returned, and the status of each call it must refuse.
function drawn_parity(source, header, name, all_cases, expected, refused; entry)
    broken = [(; args, outputs=expected[end], spare=Dict{Symbol,Int}()) for args in refused]
    lines = output_lines(compile_and_run(source, header,
        host_source(name, all_cases, expected; failures=broken, entry)))
    check(k, path, value) = @test parity(lines, k, path, value; atol=DRAWN_ATOL)
    check(k, path, value::NamedTuple) = foreach(n -> check(k, "$path.$n", value[n]), keys(value))
    for (k, out) in enumerate(expected)
        @test lines[("case", "$k")] == "status 0"
        foreach(n -> check(k, "$n", out[n]), keys(out))
    end
    for k in eachindex(broken)
        @test lines[("failure", "$k")] == "status 1 unchanged 1"
    end
end

@testset "portable NUTS transition from a stream, compiled: $metric" for metric in (:diagonal, :dense)
    graph = method(:dynamichmc, metric, :stream)
    entry = (:chain_key, :transition, ENTRY[2:end]...)
    # Another chain and another transition in every case, and a key below zero.
    all_cases = [(; chain_key=Int64((-1)^k * 1_000_003k), transition=2k - 1, a[ENTRY[2:end]]...)
                 for (k, a) in enumerate(cases(metric))]
    expected = map(args -> native(graph, args), all_cases)
    @test all(((args, out),) -> out.transition == args.transition + 1, zip(all_cases, expected))
    a = all_cases[end]
    refused = [merge(a, (; transition=0)), merge(a, (; max_depth=-1)), merge(a, (; gradient=a.gradient[1:end-1]))]
    source = nuts_cpp_source(graph; all_cases[1]...)
    # Neither a key nor a number is in the emitted text.
    @test source == nuts_cpp_source(graph; a...)
    drawn_parity(source, nuts_cpp_header(graph; a...), :nuts_transition, all_cases, expected, refused; entry)
end

@testset "portable NUTS segment from a stream, compiled" begin
    graph = nuts_segment_method(; value_and_gradient=TARGET, randomness=nuts_randomness(:stream))
    program = resolve_method(graph; valid=nuts_segment_inputs(graph), outputs=nuts_segment_outputs(graph))
    function made(args)
        values = nuts_segment_prototypes(graph; args...)
        NamedTuple{program.outputs}(run_resolved(program, map(n -> values[n], program.inputs)...))
    end
    entry = (:chain_key, :first_transition, :position, :logdensity, :gradient, :step_size, :inverse_mass,
        :adaptation, :control, :n_transitions, :max_depth, :divergence_threshold)
    a = case(Xoshiro(20261224), 3, 4, :diagonal)
    whole = (; chain_key=Int64(17), first_transition=1, a.position, a.logdensity, a.gradient, step_size=0.4,
        a.inverse_mass, adaptation=(; dual_averaging_state(0.4)..., adapting=true), a.control, n_transitions=6,
        a.max_depth, a.divergence_threshold)
    # The whole segment, its first part, and the rest from the state that the first part returned.
    part = merge(whole, (; n_transitions=2))
    rest = merge(whole, made(part)[(:position, :logdensity, :gradient, :step_size, :adaptation, :first_transition)],
        (; n_transitions=4))
    all_cases = [whole, part, rest]
    expected = map(made, all_cases)
    @test expected[3].position == expected[1].position && expected[3].first_transition == 7
    drawn_parity(nuts_segment_cpp_source(graph; whole...), nuts_segment_cpp_header(graph; whole...), :nuts_segment,
        all_cases, expected, [merge(whole, (; first_transition=0))]; entry)
end

# Which entries need the headers of Eigen, as README.md says it under "Portable C++ and C": for a matrix product,
# unless RK_CPP_MATVEC_LOOP is set as in `compile_and_run`, and for a Cholesky factor in any case.
@testset "which portable NUTS entries need Eigen" begin
    needs(source) = (; products=occursin("#include <Eigen/Core>", source), factor=calls_eigen(source))
    d, n, depth = 3, 5, 4
    drawn = (; chain_key=Int64(1))
    for metric in (:diagonal, :dense), randomness in (:injected_graph, :stream)
        a = case(Xoshiro(5), d, depth, metric)
        start = randomness === :stream ? (; drawn..., transition=1) : (; a.key)
        source = nuts_cpp_source(method(:dynamichmc, metric, randomness); start..., Base.structdiff(a, (; key=0))...)
        @test (metric, randomness, needs(source)) ==
            (metric, randomness, (; products=metric === :dense, factor=metric === :dense && randomness === :stream))
    end
    a = case(Xoshiro(5), d, depth, :diagonal)
    supplied = (; variates=(ones(d, n), trues(depth, n) |> Matrix, fill(0.5, (1 << depth) - 1, n), fill(0.5, depth, n)))
    lowrank = (; metric_directions=[1.0 0.0; 0.0 1.0; 0.0 0.0], metric_variances=[2.0, 0.5])
    for metric in (:diagonal, :lowrank), stream in (false, true)
        m = nuts_segment_method(; value_and_gradient=TARGET, metric, (stream ? (; randomness=nuts_randomness(:stream)) : (;))...)
        source = nuts_segment_cpp_source(m; (stream ? (; drawn..., first_transition=1) : supplied)..., a.position,
            a.logdensity, a.gradient, step_size=0.4, a.inverse_mass, (metric === :lowrank ? lowrank : (;))...,
            adaptation=(; dual_averaging_state(0.4)..., adapting=true), a.control, n_transitions=n, max_depth=depth,
            a.divergence_threshold)
        @test (metric, stream, needs(source)) == (metric, stream, (; products=metric === :lowrank, factor=false))
    end
end
end
