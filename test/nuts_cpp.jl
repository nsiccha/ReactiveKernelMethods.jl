# One fixed-metric NUTS transition, emitted to portable C++ and called from a
# generated C11 host through the RK record header. Deterministic synthetic
# inputs, with supplied variates or a stream's key: no chain, fit or inference
# comparison.
module PortableNUTS
using Test, Random
using LinearAlgebra: dot, Diagonal
using ReactiveKernelMethods
using ReactiveKernels: @kernel, prepare
const RKM = ReactiveKernelMethods
include("portable_c_host.jl")
include("ad_target.jl")

include("portable_gaussian.jl")

# The model's own failures, made by changing one argument of a valid case `a`
# with native outputs `out`: the Student-t's location shorter than the position
# (an index out of bounds, status 3) and negative degrees of freedom (the log
# of a negative number, status 4). Each fails in the target, inside the
# differentiated sub-kernel, at the first leapfrog step.
student_failures(a, out) = [
    (; args=merge(a, (; control=merge(a.control, (; location=a.control.location[1:end-1])))), outputs=out,
       spare=Dict{Symbol,Int}(), status=3, exception=BoundsError),
    (; args=merge(a, (; control=merge(a.control, (; dof=-1e-3)))), outputs=out,
       spare=Dict{Symbol,Int}(), status=4, exception=DomainError)]

# A target, how a case draws its `control`, its closed-form value and gradient,
# and its own failures. The Student-t target's gradient is AD's (`ad_target.jl`).
const GAUSSIAN = (target=TARGET, control=(rng, d) -> 0.5 .+ rand(rng, d), value_and_gradient=gaussian,
    failures=(a, out) -> [])
const STUDENT = (target=AD_TARGET, control=student_control, value_and_gradient=student,
    failures=student_failures)

method(rule, metric, randomness; model=GAUSSIAN) = reactive_nuts_method(; value_and_gradient=model.target,
    rule, metric, randomness=nuts_randomness(randomness))

function case(rng, d, max_depth, metric; model=GAUSSIAN)
    position = randn(rng, d)
    control = model.control(rng, d)
    logdensity, gradient = model.value_and_gradient(position, control)
    S = (A = randn(rng, d, d); A * A')
    # S + S' is bitwise symmetric because addition commutes.
    inverse_mass = metric === :diagonal ? 0.5 .+ rand(rng, d) : (S + S') / 2d + Diagonal(ones(d))
    key = (randn(rng, d), rand(rng, Bool, max_depth), rand(rng, (1 << max_depth) - 1), rand(rng, max_depth))
    (; key, position, logdensity, gradient, step_size=0.1 + rand(rng), inverse_mass, control,
       max_depth, divergence_threshold=1000.0)
end

const ENTRY = (:key, :position, :logdensity, :gradient, :step_size, :inverse_mass,
    :control, :max_depth, :divergence_threshold)

# Native reference: the resolved schedule of the same closed method.
function native(m, args)
    program = resolve_method(m; valid=nuts_inputs(m), outputs=nuts_outputs(m))
    values = reactive_nuts_prototypes(m; args...)
    NamedTuple{nuts_outputs(m)}(run_resolved(program, map(n -> values[n], nuts_inputs(m))...))
end
# Interpreter with the established black-box injected randomness.
function interpreted(m, args)
    s = reactive_nuts_state(m; args...)
    run!(s, m)
    NamedTuple{nuts_outputs(m)}(map(n -> read!(s, n), nuts_outputs(m)))
end

# Entry shape errors are status 1 (DimensionMismatch, or ArgumentError for the
# depth), each made by changing one argument of a valid case `a`. A too-short
# output buffer, first or last of the array outputs, is status 6.
function failures(a, out, metric)
    d, k = length(a.position), a.key
    mass = metric === :diagonal ? ones(d + 1) : ones(d, d + 1)
    shapes = (
        (; position=Float64[]) => DimensionMismatch,
        (; max_depth=-1) => ArgumentError,
        (; max_depth=63) => ArgumentError,
        (; inverse_mass=mass) => DimensionMismatch,
        (; key=(k[1][1:end-1], k[2], k[3], k[4])) => DimensionMismatch,
        (; key=(k[1], k[2][1:end-1], k[3], k[4])) => DimensionMismatch,
        (; key=(k[1], k[2], k[3][1:end-1], k[4])) => DimensionMismatch,
        (; key=(k[1], k[2], k[3], k[4][1:end-1])) => DimensionMismatch,
        (; gradient=a.gradient[1:end-1]) => DimensionMismatch)
    arrays = [n for n in keys(out) if out[n] isa AbstractArray]
    vcat([(; args=merge(a, change), outputs=out, spare=Dict{Symbol,Int}(), status=1, exception)
          for (change, exception) in shapes],
         [(; args=a, outputs=out, spare=Dict(n => -1), status=6, exception=nothing)
          for n in (first(arrays), last(arrays))])
end

# One C11 program: every parity case, then every failure. A failure prints its
# status and whether the call left the output record and every buffer exactly
# as they were.
function host_source(name, cases, expected; failures=(), entry=ENTRY)
    decl, body = String[], IOBuffer()
    for (k, (args, out)) in enumerate(zip(cases, expected))
        println(body, "static void case_$k(void) {\n  $(name)_inputs in;\n  $(name)_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", args[n]), entry)
        foreach(n -> buffers!(body, decl, "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "  int status = $name(&in, &out);\n  printf(\"case $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k $n", "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "}")
    end
    for (k, f) in enumerate(failures)
        refusal!(body, decl, name, "failure", k, NamedTuple{entry}(f.args), f.outputs; f.spare)
    end
    calls = vcat(["case_$k" for k in eachindex(cases)], ["failure_$k" for k in eachindex(failures)])
    host_program(decl, String(take!(body)), calls)
end

const CASES = (d=(1, 3, 5), max_depth=(0, 1, 4, 7))
cases(metric; model=GAUSSIAN) = (rng = Xoshiro(20261204);
    [case(rng, d, depth, metric; model) for d in CASES.d for depth in CASES.max_depth])

const MODELS = (gaussian=GAUSSIAN, student=STUDENT)
# The AD target in one diagonal and one dense variant: its gradient binding is
# the same code in every rule and metric.
const MODEL_VARIANTS = vcat([(:gaussian, rule, metric) for rule in (:dynamichmc, :blackjax) for metric in (:diagonal, :dense)],
    [(:student, :dynamichmc, :diagonal), (:student, :blackjax, :dense)])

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
# into a workspace that receives it. The AD target's source calls static
# Enzyme and needs RKM_ENZYME_PLUGIN (`portable_c_host.jl`), else its compiled
# check is skipped.
@testset "portable NUTS transition, compiled: $name, $rule, $metric" for (name, rule, metric) in MODEL_VARIANTS
    model = MODELS[name]
    graph = method(rule, metric, :injected_graph; model)
    exemplar = case(Xoshiro(1), 2, 3, metric; model)
    source = nuts_cpp_source(graph; exemplar...)
    header = nuts_cpp_header(graph; exemplar...)
    # Exemplar values and dimensions never change the emitted bytes.
    @test source == nuts_cpp_source(graph; case(Xoshiro(2), 6, 9, metric; model)...)
    # Only the AD target's source differentiates: its sub-kernel is a function
    # of its own with a static Enzyme entry.
    @test calls_enzyme(source) == (model === STUDENT)
    if calls_enzyme(source) && !enzyme_available()
        @test_skip "the AD target's compiled check needs RKM_ENZYME_PLUGIN"
    else
        all_cases = cases(metric; model)
        expected = map(args -> native(graph, args), all_cases)
        broken = vcat(failures(all_cases[end], expected[end], metric),
                      model.failures(all_cases[end], expected[end]))
        lines = output_lines(compile_and_run(source, header,
            host_source(:nuts_transition, all_cases, expected; failures=broken)))
        for (k, (args, out)) in enumerate(zip(all_cases, expected))
            @test lines[("case", "$k")] == "status 0"
            for n in keys(out)
                @test parity(lines, k, "$n", out[n])
            end
        end
        # A failed call returns its status and writes no output.
        for (k, f) in enumerate(broken)
            @test lines[("failure", "$k")] == "status $(f.status) unchanged 1"
        end
    end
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
end
