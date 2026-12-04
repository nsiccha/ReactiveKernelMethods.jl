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

# Give each array output a buffer with spare capacity, then print every value.
function buffers!(io, decl, path, x::AbstractArray{T}; spare=2) where T
    name = "out_$(length(decl))"
    push!(decl, "static $(ctype(T)) $name[$(length(x) + spare)];")
    println(io, "  $path.data = $name;\n  $path.capacity = $(length(x) + spare);")
end
buffers!(io, decl, path, x; spare=2) = nothing
printer(T) = T <: AbstractFloat ? ("%a", "") : T === Bool ? ("%d", "(int)") : ("%lld", "(long long)")
function emit_print(io, label, path, x::AbstractArray{T}) where T
    fmt, cast = printer(T)
    println(io, "  printf(\"$label %lld\", (long long)$path.length);")
    println(io, "  for (int64_t i = 0; i < $path.length; ++i) printf(\" $fmt\", $cast$path.data[i]);")
    println(io, "  printf(\"\\n\");")
end
function emit_print(io, label, path, x::T) where T
    fmt, cast = printer(T)
    println(io, "  printf(\"$label $fmt\\n\", $cast$path);")
end

formatted(x::AbstractArray) = join([string(length(x)); [x isa AbstractArray{<:AbstractFloat} ? @sprintf("%a", v) : string(Int(v)) for v in vec(x)]], " ")
formatted(x::AbstractFloat) = @sprintf("%a", x)
formatted(x) = string(Int(x))

function host_source(name, cases, expected)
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
    calls = join(("  case_$k();" for k in eachindex(cases)), "\n")
    """
    #include "nuts.h"
    #include <math.h>
    #include <stdbool.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <string.h>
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
    a = all_cases[end]
    short_gradient = merge(a, (; gradient=a.gradient[1:end-1]))
    short_tape = merge(a, (; key=(a.key[1], a.key[2][1:end-1], a.key[3], a.key[4])))
    @test_throws DimensionMismatch entry(map(n -> short_gradient[n], ENTRY)...)
    @test_throws DimensionMismatch entry(map(n -> short_tape[n], ENTRY)...)
end

# Needs RK portable C++ translations for dot, <<, oftype, div, isodd,
# logaddexp and a row-vector product (ReactiveKernels snag
# portable-c-scala-40b8158e); until then emission raises CppEmissionError.
@testset "portable NUTS transition, compiled: $rule, $metric" for rule in (:dynamichmc, :blackjax), metric in (:diagonal, :dense)
    graph = method(rule, metric, :injected_graph)
    all_cases = cases(metric)
    expected = map(args -> native(graph, args), all_cases)
    exemplar = case(Xoshiro(1), 2, 3, metric)
    source = nuts_cpp_source(graph; exemplar...)
    header = nuts_cpp_header(graph; exemplar...)
    # Exemplar values and dimensions never change the emitted bytes.
    @test source == nuts_cpp_source(graph; case(Xoshiro(2), 6, 9, metric)...)
    output = compile_and_run(source, header, host_source(:nuts_transition, all_cases, expected))
    lines = Dict(begin
        words = split(line; limit=3)
        (words[1], words[2]) => words[3]
    end for line in split(output, '\n'; keepempty=false))
    for (k, out) in enumerate(expected)
        @test lines[("case", "$k")] == "status 0"
        for n in keys(out)
            @test lines[("$k", "$n")] == formatted(out[n])
        end
    end
end
end
