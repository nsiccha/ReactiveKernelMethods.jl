# What test/nuts_cpp.jl and test/nuts_cpp_enzyme.jl both read, so that both
# targets are held to the same cases: the targets, the cases, their native
# reference and their failures, the generated C11 host, the variants, and the
# checks of an emitted and of a compiled entry. Each of the two files includes
# this one in its own module. It holds no test set.
using Test, Random
using LinearAlgebra: dot, Diagonal
using ReactiveKernelMethods
using ReactiveKernelsCpp
using ReactiveKernels: @kernel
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

# Entry shape errors are status 1 (DimensionMismatch, or ArgumentError for the
# depth), each made by changing one argument of a valid case `a`. A too-short
# output buffer, first or last of the array outputs, is status 6.
function failures(a, out, metric)
    d, k = length(a.position), a.key
    mass = metric === :diagonal ? ones(d + 1) : ones(d, d + 1)
    shapes = (
        (; position=Float64[]) => DimensionMismatch,
        (; max_depth=-1) => ArgumentError,
        (; max_depth=0) => ArgumentError,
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

# A chain at rest on a flat target, which is the Gaussian with a precision of zero. It stays at rest, so every
# dot product of a turn test is exactly zero. Stan's rule counts that as a turn and DynamicHMC's does not.
function at_rest(metric; d=2, max_depth=3)
    position, control = ones(d), zeros(d)
    logdensity, gradient = gaussian(position, control)
    key = (zeros(d), fill(true, max_depth), fill(0.5, (1 << max_depth) - 1), fill(0.5, max_depth))
    (; key, position, logdensity, gradient, step_size=0.4,
       inverse_mass=metric === :diagonal ? ones(d) : Matrix(Diagonal(ones(d))), control,
       max_depth, divergence_threshold=1000.0)
end

# An entry refuses a depth limit of 0 (`failures`). One generator draws all cases in turn, so those with that
# limit are drawn and left out, and the others keep their numbers. The first case of the Gaussian is the one at rest.
const CASES = (d=(1, 3, 5), max_depth=(0, 1, 4, 7))
function cases(metric; model=GAUSSIAN)
    rng = Xoshiro(20261204)
    drawn = [case(rng, d, depth, metric; model) for d in CASES.d for depth in CASES.max_depth]
    allowed = filter(a -> a.max_depth > 0, drawn)
    model === GAUSSIAN ? [at_rest(metric); allowed] : allowed
end

const MODELS = (gaussian=GAUSSIAN, student=STUDENT)
# Stan's rule in one variant: its text is DynamicHMC's but for the test of a
# turn, which is the same code in every metric. The AD target in one diagonal
# and one dense variant: its gradient binding is the same code in every rule
# and metric.
const MODEL_VARIANTS = vcat([(:gaussian, rule, metric) for rule in (:dynamichmc, :blackjax) for metric in (:diagonal, :dense)],
    [(:gaussian, :stan, :diagonal), (:student, :dynamichmc, :diagonal), (:student, :blackjax, :dense)])
# The variants whose source calls static Enzyme, which only a clang with the
# plugin compiles (`portable_c_host.jl`).
enzyme_variant((name, rule, metric)) = MODELS[name] === STUDENT

# The C++ of a variant, with the checks of its text, which need no compiler.
function emitted(name, rule, metric)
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
    (; model, metric, graph, source, header)
end

# The variant built and run: every case against native, then every failure.
function check_compiled((; model, metric, graph, source, header))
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
