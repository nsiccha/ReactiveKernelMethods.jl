# One fixed-metric NUTS transition, emitted to portable C++ and called from a
# generated C11 host through the RK record header. Deterministic synthetic
# inputs and supplied variates only: no chain, fit or inference comparison.
module PortableNUTS
using Test, Random
using LinearAlgebra: dot, Diagonal
using ReactiveKernelMethods
using ReactiveKernels: @kernel, prepare
const RKM = ReactiveKernelMethods
include("portable_c_host.jl")

# A synthetic anisotropic Gaussian; `control` holds its diagonal precision.
@kernel cpp_gaussian(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end
const TARGET = PureKernel(cpp_gaussian; have=(:position, :control), want=(:logdensity, :gradient))
gaussian(q, c) = (-dot(q, c .* q) / 2, -(c .* q))

method(rule, metric, randomness) = reactive_nuts_method(; value_and_gradient=TARGET, rule, metric,
    randomness=nuts_randomness(randomness))

function case(rng, d, max_depth, metric)
    position = randn(rng, d)
    control = 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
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
function host_source(name, cases, expected; failures=())
    decl, body = String[], IOBuffer()
    for (k, (args, out)) in enumerate(zip(cases, expected))
        println(body, "static void case_$k(void) {\n  $(name)_inputs in;\n  $(name)_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", args[n]), ENTRY)
        foreach(n -> buffers!(body, decl, "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "  int status = $name(&in, &out);\n  printf(\"case $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k $n", "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "}")
    end
    for (k, f) in enumerate(failures)
        refusal!(body, decl, name, "failure", k, NamedTuple{ENTRY}(f.args), f.outputs; f.spare)
    end
    calls = vcat(["case_$k" for k in eachindex(cases)], ["failure_$k" for k in eachindex(failures)])
    host_program(decl, String(take!(body)), calls)
end

const CASES = (d=(1, 3, 5), max_depth=(0, 1, 4, 7))
cases(metric) = (rng = Xoshiro(20261204);
    [case(rng, d, depth, metric) for d in CASES.d for depth in CASES.max_depth])

# Runs without a C++ compiler: the lowering and the portable entry, executed
# natively by RK, against the resolved schedule and the established bindings.
@testset "portable NUTS lowering, native: $rule, $metric" for rule in (:dynamichmc, :blackjax), metric in (:diagonal, :dense)
    graph = method(rule, metric, :injected_graph)
    reference = method(rule, metric, :injected)
    program = resolve_method(graph; valid=nuts_inputs(graph), outputs=nuts_outputs(graph))
    all_cases = cases(metric)
    exemplar = reactive_nuts_prototypes(graph; all_cases[end]...)
    lowered = prepare(resolved_kernel(program, exemplar); want=:result)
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
    for f in failures(all_cases[end], native(graph, all_cases[end]), metric)
        f.exception === nothing || @test_throws f.exception entry(map(n -> f.args[n], ENTRY)...)
    end
end

# Needs ReactiveKernels 0.1.533 (snag portable-c-if-ar-4082ee78): it declares
# a local assigned in both arms of an `if` (the trajectory endpoints
# `old_far`/`old_near`) for the read after it, and copies a supplied vector
# into a workspace that receives it.
@testset "portable NUTS transition, compiled: $rule, $metric" for rule in (:dynamichmc, :blackjax), metric in (:diagonal, :dense)
    graph = method(rule, metric, :injected_graph)
    all_cases = cases(metric)
    expected = map(args -> native(graph, args), all_cases)
    exemplar = case(Xoshiro(1), 2, 3, metric)
    source = nuts_cpp_source(graph; exemplar...)
    header = nuts_cpp_header(graph; exemplar...)
    # Exemplar values and dimensions never change the emitted bytes.
    @test source == nuts_cpp_source(graph; case(Xoshiro(2), 6, 9, metric)...)
    broken = failures(all_cases[end], expected[end], metric)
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
