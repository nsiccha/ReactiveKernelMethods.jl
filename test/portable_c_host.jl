# A generated C11 host for an entry emitted through RK's portable C++ record
# ABI: inputs as static storage at record paths, outputs into patterned
# buffers, every value printed as one line, and the C++ built and run. The
# portable-entry tests include this file in their own modules, through
# `nuts_cpp_fixtures.jl` and `nuts_segment_fixtures.jl`; the plain-C scripts in
# `benchmark/c_emission` reuse it through them. The host includes the emitted
# header as "kernel.h", the name RK's `export.py` gives it.
using Printf
import Eigen_jll, ReactiveKernels

ctype(::Type{Float64}) = "double"
ctype(::Type{Int64}) = "int64_t"
ctype(::Type{Bool}) = "bool"
cvalue(x::Bool) = x ? "true" : "false"
cvalue(x::Integer) = string(x, "LL")
cvalue(x::AbstractFloat) = isnan(x) ? "NAN" : isinf(x) ? (x > 0 ? "INFINITY" : "-INFINITY") : @sprintf("%a", x)

# Assign an input value at a C record path; arrays become static storage.
# Named tuples are records of `rk_` fields, tuples records of `item_` fields.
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
assign!(io, decl, path, x::NamedTuple) = foreach(k -> assign!(io, decl, "$path.rk_$k", x[k]), keys(x))
assign!(io, decl, path, x) = println(io, "  $path = $(cvalue(x));")

# Give each array output a buffer with `spare` extra capacity (negative: too
# short), filled with a pattern so that a failed call can be checked for
# writes, and return the buffers' names. In a record, `spare` may be a
# dictionary by field (name or position); absent fields get 2.
function buffers!(io, decl, path, x::AbstractArray{T}; spare=2) where T
    name, capacity = "out_$(length(decl))", length(x) + spare
    push!(decl, "static $(ctype(T)) $name[$(max(capacity, 1))];")
    println(io, "  for (int64_t i = 0; i < $(max(capacity, 1)); ++i) $name[i] = ($(ctype(T)))(-(i % 5) - 1);")
    println(io, "  $path.data = $name;\n  $path.capacity = $capacity;")
    [name]
end
field_spare(spare::Integer, field) = spare
field_spare(spare::AbstractDict, field) = get(spare, field, 2)
buffers!(io, decl, path, x::NamedTuple; spare=2) = reduce(vcat,
    (buffers!(io, decl, "$path.rk_$k", x[k]; spare=field_spare(spare, k)) for k in keys(x)); init=String[])
buffers!(io, decl, path, x::Tuple; spare=2) = reduce(vcat,
    (buffers!(io, decl, "$path.item_$i", x[i]; spare=field_spare(spare, i)) for i in eachindex(x)); init=String[])
buffers!(io, decl, path, x; spare=2) = String[]

# One line per value: a label, the shape of an array, then the values. NaN and
# infinities print as Julia's `%a` does, whatever their sign bit.
printer(T) = T <: AbstractFloat ? "print_double" : T === Bool ? "print_bool" : "print_int"
function emit_print(io, label, path, x::AbstractMatrix{T}) where T
    println(io, "  printf(\"$label %lld %lld\", (long long)$path.rows, (long long)$path.cols);")
    println(io, "  for (int64_t i = 0; i < $path.rows * $path.cols; ++i) $(printer(T))($path.data[i]);")
    println(io, "  printf(\"\\n\");")
end
function emit_print(io, label, path, x::AbstractVector{T}) where T
    println(io, "  printf(\"$label %lld\", (long long)$path.length);")
    println(io, "  for (int64_t i = 0; i < $path.length; ++i) $(printer(T))($path.data[i]);")
    println(io, "  printf(\"\\n\");")
end
emit_print(io, label, path, x::NamedTuple) = foreach(k -> emit_print(io, "$label.$k", "$path.rk_$k", x[k]), keys(x))
emit_print(io, label, path, x::Tuple) = foreach(i -> emit_print(io, "$label.$i", "$path.item_$i", x[i]), eachindex(x))
function emit_print(io, label, path, x::T) where T
    println(io, "  printf(\"$label\");\n  $(printer(T))($path);\n  printf(\"\\n\");")
end

# A call the entry must refuse: it prints `kind k status S unchanged U`, U
# being 1 when the call left the output record and every buffer as they were.
function refusal!(io, decl, name, kind, k, inputs::NamedTuple, outputs; spare=2)
    println(io, "static void $(kind)_$k(void) {\n  $(name)_inputs in;\n  $(name)_outputs out;")
    println(io, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
    assign!(io, decl, "in", inputs)
    filled = buffers!(io, decl, "out.rk_result", outputs; spare)
    println(io, "  $(name)_outputs before = out;")
    for b in filled
        push!(decl, "static unsigned char saved_$b[sizeof($b)];")
        println(io, "  memcpy(saved_$b, $b, sizeof($b));")
    end
    same = join(["memcmp(&out, &before, sizeof(out)) == 0"; ["memcmp(saved_$b, $b, sizeof($b)) == 0" for b in filled]],
        " && ")
    println(io, "  int status = $name(&in, &out);")
    println(io, "  printf(\"$kind $k status %d unchanged %d\\n\", status, ($same) ? 1 : 0);\n}")
end

# The C11 program around generated declarations, functions and their calls.
function host_program(decl, functions, calls)
    """
    #include "kernel.h"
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
    $functions
    int main(void) {
      (void)print_double; (void)print_bool; (void)print_int;
    $(join(["  $c();" for c in calls], "\n"))
      return 0;
    }
    """
end

# A tool from an environment variable, else the first fallback on PATH or on disk.
function tool(variable, fallbacks...)
    path = get(ENV, variable, "")
    isempty(path) || return path
    for f in fallbacks
        found = Sys.which(f)
        found === nothing || return found
        isfile(f) && return f
    end
    error("set $variable: no fallback among $(fallbacks) exists")
end
required(variable) = (p = get(ENV, variable, ""); isfile(p) ? p :
    error("set $variable to an existing file (see test/portable_c_host.jl)"))

# A source that calls static Enzyme, such as a target whose gradient comes from
# ReactiveKernels' `ad_value_and_gradient_kernel` (`ad_target.jl`), compiles only
# through the Enzyme pass. Its tools have the names that ReactiveKernels reads
# (`cpp_library_tools`), or those that the scripts of `benchmark/c_emission` name.
# Where both are set, the second holds:
#
#   RK_CPP_ENZYME_PLUGIN, RKM_ENZYME_PLUGIN  LLVMEnzyme-<llvm>.so for the clang/opt
#                                            below, libEnzyme cb5597b1 or later
#                                            (required for such a source)
#   RK_CPP_ENZYME_CLANG, RKM_CLANG           clang++ (default: clang++-21 on PATH)
#   RK_CPP_ENZYME_OPT, RKM_OPT               opt (default: opt-21, else
#                                            /usr/lib/llvm-21/bin/opt)
#
# Tests of such a source skip their compiled checks while neither name of the
# plugin is set. A name that is set and names no file is an error.
calls_enzyme(source) = occursin("__enzyme_autodiff", source)
either(theirs, ours) = isempty(get(ENV, ours, "")) ? theirs : ours
enzyme_available() = !isempty(get(ENV, either("RK_CPP_ENZYME_PLUGIN", "RKM_ENZYME_PLUGIN"), "")) && isfile(enzyme_plugin())
enzyme_plugin() = required(either("RK_CPP_ENZYME_PLUGIN", "RKM_ENZYME_PLUGIN"))
llvm_clang() = tool(either("RK_CPP_ENZYME_CLANG", "RKM_CLANG"), "clang++-21", "/usr/lib/llvm-21/bin/clang++")
llvm_opt() = tool(either("RK_CPP_ENZYME_OPT", "RKM_OPT"), "opt-21", "/usr/lib/llvm-21/bin/opt")

# ReactiveKernels writes a Cholesky factor and a solve with it as calls of Eigen, a library of C++ headers. Only
# a source with one of these is compiled with the headers, those of Eigen_jll. Every other is compiled without
# them, which shows that a caller needs none where RK_CPP_MATVEC_LOOP is set. Without that macro a matrix product
# includes <Eigen/Core>.
calls_eigen(source) = occursin("#include <Eigen/Cholesky>", source)
eigen_flags(source) = calls_eigen(source) ? ["-isystem", joinpath(Eigen_jll.artifact_dir, "include", "eigen3")] : String[]

function compile_and_run(source, header, host)
    cxx = calls_enzyme(source) ? llvm_clang() : something(Sys.which("clang++-21"), Sys.which("c++"))
    cc = something(Sys.which("clang-21"), Sys.which("cc"))
    mktempdir() do dir
        write(joinpath(dir, "kernel.h"), header)
        write(joinpath(dir, "host.c"), host)
        # Match the plain C exporter's matrix-vector loops, without Eigen's products.
        # Julia evaluates the same expressions without floating-point contraction.
        flags = ["-ffp-contract=off", "-DRK_CPP_MATVEC_LOOP", eigen_flags(source)...]
        run(`$cc -std=c11 -Wall -Werror -ffp-contract=off -I$dir -c $dir/host.c -o $dir/host.o`)
        kernel = if calls_enzyme(source)
            # ReactiveKernels has the recipe: clang++ to LLVM IR, the Enzyme pass, the optimizer, a shared library.
            tools = (; clang=llvm_clang(), opt=llvm_opt(), plugin=enzyme_plugin())
            ReactiveKernels.cpp_library(source; dir, flags, tools)
        else
            write(joinpath(dir, "kernel.cpp"), source)
            run(`$cxx -std=c++17 -O1 -fno-exceptions $flags -c $dir/kernel.cpp -o $dir/kernel.o`)
            joinpath(dir, "kernel.o")
        end
        run(`$cxx $dir/host.o $kernel -o $dir/check`)
        read(`$dir/check`, String)
    end
end

# `(kind, k) => rest of the line` for every printed line.
output_lines(output) = Dict(begin
    words = split(line; limit=3)
    (words[1], words[2]) => words[3]
end for line in split(output, '\n'; keepempty=false))

# Floats agree to 1e-12 relative, not bit for bit, even with one coordinate:
# RK's C++ sums in index order where native `dot` calls BLAS, and it calls the
# C library's `exp` and `log`, which round differently from Julia's own in the
# last bit for about 1% of arguments (9,849 of 10^6 `exp` arguments in [-8, 0],
# glibc 2.43). `exact` asks for bitwise floats where the arithmetic is integer
# (counter-based uniforms). A test can also supply an absolute roundoff
# allowance near zero. Counts, flags, shapes and statuses are always exact.
const PARITY_RTOL = 1e-12
# A NUTS log-weight, and a probability made from one, comes from differences of energies. Its rounding error is some
# steps of 2^-53 for energies of order 1, however near zero it is itself. On a Xeon 8573C native Julia was two
# steps from the C, 3.6e-8 of a log-weight of 6.1e-9. So `parity` gives these fields an absolute allowance.
const ENERGY_ATOL = 1e-14
const FROM_ENERGIES = ("energy_errors", "weight", "half_weight", "half_accept", "sum_log_accept", "leaf_weights")
energy_atol(label) = last(split(label, '.')) in FROM_ENERGIES ? ENERGY_ATOL : 0.0
parse_float(w) = w == "NaN" ? NaN : w == "Inf" ? Inf : w == "-Inf" ? -Inf : parse(Float64, w)
close_to(got, want, exact, atol=0.0) = isequal(got, want) ||
    (!exact && isfinite(want) && abs(got - want) <= max(atol, PARITY_RTOL * abs(want)))
function agrees(words, want::AbstractArray, exact, atol=0.0)
    dims = want isa AbstractMatrix ? 2 : 1
    Tuple(parse.(Int, words[1:dims])) == size(want) && length(words) == dims + length(want) || return false
    values = words[dims+1:end]
    if eltype(want) <: AbstractFloat
        got = reshape(parse_float.(values), size(want))
        return all(close_to.(got, want, exact, atol))
    end
    all(parse(Int, w) == Int(v) for (w, v) in zip(values, vec(want)))
end
agrees(words, want::AbstractFloat, exact, atol=0.0) = close_to(parse_float(only(words)), want, exact, atol)
agrees(words, want, exact, atol=0.0) = parse(Int, only(words)) == Int(want)

# `agrees` for the printed line `(k, label)`, naming both sides when it fails.
function parity(lines, k, label, want; exact=false, atol=energy_atol(label))
    got = lines[("$k", label)]
    ok = agrees(split(got), want, exact, atol)
    ok || @error "case $k $label: C differs from native" exact atol got want
    ok
end
