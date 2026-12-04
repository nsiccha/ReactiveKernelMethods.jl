# One fixed-metric NUTS transition, emitted to portable C++ and called from a
# generated C11 host through the RK record header. Deterministic synthetic
# inputs and supplied variates only: no chain, fit or inference comparison.
module PortableNUTS
using Test, Printf, Random
using LinearAlgebra: dot, Diagonal
using ReactiveKernelMethods
using ReactiveKernels: @kernel, prepare
const RKM = ReactiveKernelMethods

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

ctype(::Type{Float64}) = "double"
ctype(::Type{Int64}) = "int64_t"
ctype(::Type{Bool}) = "bool"
cvalue(x::Bool) = x ? "true" : "false"
cvalue(x::Integer) = string(x, "LL")
cvalue(x::AbstractFloat) = isnan(x) ? "NAN" : isinf(x) ? (x > 0 ? "INFINITY" : "-INFINITY") : @sprintf("%a", x)

# Assign an input value at a C record path; arrays become static storage.
function assign!(io, decl, path, x::AbstractArray{T}) where T
    name = "data_$(length(decl))"
    push!(decl, "static $(ctype(T)) $name[] = {$(join(isempty(x) ? [cvalue(zero(T))] : cvalue.(vec(x)), ", "))};")
    println(io, "  $path.data = $name;")
    if x isa AbstractVector
        println(io, "  $path.length = $(length(x));")
    else
        println(io, "  $path.rows = $(size(x, 1));\n  $path.cols = $(size(x, 2));")
    end
end
assign!(io, decl, path, x::Tuple) = foreach(i -> assign!(io, decl, "$path.item_$i", x[i]), eachindex(x))
assign!(io, decl, path, x) = println(io, "  $path = $(cvalue(x));")

# Give each array output a buffer with `spare` extra capacity (negative: too
# short), filled with a pattern so that a failed call can be checked for writes.
function buffers!(io, decl, path, x::AbstractArray{T}; spare=2) where T
    name, capacity = "out_$(length(decl))", length(x) + spare
    push!(decl, "static $(ctype(T)) $name[$(max(capacity, 1))];")
    println(io, "  for (int64_t i = 0; i < $(max(capacity, 1)); ++i) $name[i] = ($(ctype(T)))(-(i % 5) - 1);")
    println(io, "  $path.data = $name;\n  $path.capacity = $capacity;")
    name
end
buffers!(io, decl, path, x; spare=2) = nothing

# NaN and infinities print as Julia's `%a` does, whatever their sign bit.
printer(T) = T <: AbstractFloat ? "print_double" : T === Bool ? "print_bool" : "print_int"
function emit_print(io, label, path, x::AbstractArray{T}) where T
    println(io, "  printf(\"$label %lld\", (long long)$path.length);")
    println(io, "  for (int64_t i = 0; i < $path.length; ++i) $(printer(T))($path.data[i]);")
    println(io, "  printf(\"\\n\");")
end
function emit_print(io, label, path, x::T) where T
    println(io, "  printf(\"$label\");\n  $(printer(T))($path);\n  printf(\"\\n\");")
end

# Native `dot` and matrix-vector products call BLAS, while RK's C++ sums them in
# index order from zero (ReactiveKernels `docs/src/cpp-translations.md`), so
# values agree to rounding. With one coordinate each is a single product, so
# d = 1 must be bitwise. Counts, flags, lengths and statuses are always exact.
const PARITY_RTOL = 1e-12
parse_float(w) = w == "NaN" ? NaN : w == "Inf" ? Inf : w == "-Inf" ? -Inf : parse(Float64, w)
close_to(got, want, exact) = isequal(got, want) ||
    (!exact && isfinite(want) && abs(got - want) <= PARITY_RTOL * abs(want))
function agrees(words, want::AbstractArray, exact)
    parse(Int, words[1]) == length(want) == length(words) - 1 || return false
    eltype(want) <: AbstractFloat ?
        all(close_to(parse_float(w), v, exact) for (w, v) in zip(words[2:end], vec(want))) :
        all(parse(Int, w) == Int(v) for (w, v) in zip(words[2:end], vec(want)))
end
agrees(words, want::AbstractFloat, exact) = close_to(parse_float(only(words)), want, exact)
agrees(words, want, exact) = parse(Int, only(words)) == Int(want)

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
        println(body, "static void failure_$k(void) {\n  $(name)_inputs in;\n  $(name)_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", f.args[n]), ENTRY)
        filled = filter(!isnothing, [buffers!(body, decl, "out.rk_result.rk_$n", f.outputs[n];
            spare=get(f.spare, n, 2)) for n in keys(f.outputs)])
        println(body, "  $(name)_outputs before = out;")
        for b in filled
            push!(decl, "static unsigned char saved_$b[sizeof($b)];")
            println(body, "  memcpy(saved_$b, $b, sizeof($b));")
        end
        same = join(["memcmp(&out, &before, sizeof(out)) == 0";
            ["memcmp(saved_$b, $b, sizeof($b)) == 0" for b in filled]], " && ")
        println(body, "  int status = $name(&in, &out);")
        println(body, "  printf(\"failure $k status %d unchanged %d\\n\", status, ($same) ? 1 : 0);\n}")
    end
    calls = join(vcat(["  case_$k();" for k in eachindex(cases)],
        ["  failure_$k();" for k in eachindex(failures)]), "\n")
    """
    #include "nuts.h"
    #include <math.h>
    #include <stdbool.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <string.h>
    static inline void print_double(double v) {
      if (isnan(v)) printf(" NaN");
      else if (isinf(v)) printf(v > 0 ? " Inf" : " -Inf");
      else printf(" %a", v);
    }
    static inline void print_bool(bool v) { printf(" %d", (int)v); }
    static inline void print_int(int64_t v) { printf(" %lld", (long long)v); }
    $(join(decl, "\n"))
    $(String(take!(body)))
    int main(void) {
    $calls
      return 0;
    }
    """
end

function compile_and_run(source, header, host)
    cxx = something(Sys.which("clang++-21"), Sys.which("c++"))
    cc = something(Sys.which("clang-21"), Sys.which("cc"))
    mktempdir() do dir
        write(joinpath(dir, "nuts.cpp"), source)
        write(joinpath(dir, "nuts.h"), header)
        write(joinpath(dir, "host.c"), host)
        # No floating-point contraction: Julia evaluates the same expressions unfused.
        run(`$cc -std=c11 -Wall -Werror -ffp-contract=off -I$dir -c $dir/host.c -o $dir/host.o`)
        run(`$cxx -std=c++17 -O1 -fno-exceptions -ffp-contract=off -c $dir/nuts.cpp -o $dir/nuts.o`)
        run(`$cxx $dir/host.o $dir/nuts.o -o $dir/check`)
        read(`$dir/check`, String)
    end
end

# `(kind, k) => rest of the line` for every printed line.
output_lines(output) = Dict(begin
    words = split(line; limit=3)
    (words[1], words[2]) => words[3]
end for line in split(output, '\n'; keepempty=false))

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
    entry = prepare(RKM._nuts_cpp_spec(graph; all_cases[end]...); want=:result)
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

# Needs ReactiveKernels snag portable-c-if-ar-4082ee78: a local assigned in
# both arms of an `if` (the trajectory endpoints `old_far`/`old_near`) must be
# declared for the read after it, and a workspace that receives a supplied
# vector must accept it. Until then emission raises CppEmissionError.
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
        exact = length(args.position) == 1
        for n in keys(out)
            @test agrees(split(lines[("$k", "$n")]), out[n], exact)
        end
    end
    # A failed call returns its status and writes no output.
    for (k, f) in enumerate(broken)
        @test lines[("failure", "$k")] == "status $(f.status) unchanged 1"
    end
end
end
