# A segment of NUTS transitions with dual-averaged step sizes, native and
# emitted to portable C++ called from a generated C11 host. Deterministic
# synthetic inputs and supplied variates only: no chain, fit or inference
# comparison.
module PortableNUTSSegment
using Test, Printf, Random
using LinearAlgebra: dot
using ReactiveKernelMethods
using ReactiveKernels: @kernel, prepare
const RKM = ReactiveKernelMethods

# A synthetic anisotropic Gaussian; `control` holds its diagonal precision.
@kernel segment_gaussian(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end
const TARGET = PureKernel(segment_gaussian; have=(:position, :control), want=(:logdensity, :gradient))
gaussian(q, c) = (-dot(q, c .* q) / 2, -(c .* q))

segment(rule) = nuts_segment_method(; value_and_gradient=TARGET, rule)
single(rule) = reactive_nuts_method(; value_and_gradient=TARGET, rule,
    randomness=nuts_randomness(:injected_graph))

function case(rng, d, max_depth, n; adapting=true)
    position = randn(rng, d)
    control = 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    D = max_depth
    variates = (randn(rng, d, n), rand(rng, Bool, D, n), rand(rng, (1 << D) - 1, n), rand(rng, D, n))
    step_size = 0.1 + rand(rng)
    (; variates, position, logdensity, gradient, step_size, inverse_mass=0.5 .+ rand(rng, d),
       adaptation=merge(dual_averaging_state(step_size), (; adapting)), control, n_transitions=n, max_depth,
       divergence_threshold=1000.0)
end
# Two of every five runs keep a fixed step size, as after the caller has ended
# adaptation.
const CASES = [(d, D, n, adapting) for (i, (d, D)) in enumerate(Iterators.product((1, 3, 5), (0, 1, 4, 7)))
    for (n, adapting) in ((0, true), (1, true), (2, false), (5, true), (8, false))[mod1(i, 5):mod1(i, 5)]]
cases() = (rng = Xoshiro(20261205); [case(rng, d, D, n; adapting) for (d, D, n, adapting) in CASES])

# The segment as a resolved program, run natively.
function native(m, args)
    inputs = nuts_segment_inputs(m)
    program = resolve_method(m; valid=inputs, outputs=nuts_segment_outputs(m))
    values = nuts_segment_prototypes(m; args...)
    NamedTuple{nuts_segment_outputs(m)}(run_resolved(program, map(n -> values[n], inputs)...))
end

# WarmupHMC's dual averaging (`warmuphmc_method`'s `transition_end!`), in Julia,
# while the state adapts; a state that does not adapt keeps the step size.
function dual_averaging(a, step_size, acceptance)
    a.adapting || return step_size, a
    m = a.m + 1
    hbar = a.hbar + (a.target_acceptance - acceptance - a.hbar) / (m + a.t0)
    log_step = a.mu - sqrt(Float64(m)) / a.gamma * hbar
    log_step_bar = a.log_step_bar + Float64(m)^(-a.kappa) * (log_step - a.log_step_bar)
    exp(log_step), merge(a, (; m, hbar, log_step, log_step_bar, averaged_step_size=exp(log_step_bar)))
end

# Reference: the established single reactive transition, once per column of
# the tapes, with the momentum scaled by the metric, then the rule above.
function reference(rule, args)
    m = single(rule)
    program = resolve_method(m; valid=nuts_inputs(m), outputs=nuts_outputs(m))
    q, lp, g, eps, a = args.position, args.logdensity, args.gradient, args.step_size, args.adaptation
    n, v = args.n_transitions, args.variates
    trace = (positions=zeros(length(q), n), logdensities=zeros(n), acceptance_rates=zeros(n),
        depths=zeros(Int, n), gradient_counts=zeros(Int, n), divergences=zeros(Bool, n))
    for t in 1:n
        key = (v[1][:, t] ./ sqrt.(args.inverse_mass), v[2][:, t], v[3][:, t], v[4][:, t])
        # A depth limit of 0 takes no step, so the acceptance and the adapted
        # step size are NaN; the validating constructor refuses that step size.
        values = merge(reactive_nuts_prototypes(m; key, position=q, control=args.control, step_size=1.0,
            inverse_mass=args.inverse_mass, max_depth=args.max_depth,
            divergence_threshold=args.divergence_threshold, logdensity=lp, gradient=g), (; step_size=eps))
        o = NamedTuple{nuts_outputs(m)}(run_resolved(program, map(n -> values[n], nuts_inputs(m))...))
        q, lp, g = o.position, o.logdensity, o.gradient
        trace.positions[:, t] = q
        trace.logdensities[t], trace.acceptance_rates[t] = lp, o.acceptance_rate
        trace.depths[t], trace.gradient_counts[t], trace.divergences[t] = o.depth, o.n_states, o.diverged
        eps, a = dual_averaging(a, eps, o.acceptance_rate)
    end
    (; trace..., position=q, logdensity=lp, gradient=g, step_size=eps, adaptation=a)
end

halves(args) = (h = args.n_transitions ÷ 2; n = args.n_transitions;
    (merge(args, (; n_transitions=h, variates=map(x -> x[:, 1:h], args.variates))),
     s1 -> merge(args, (; n_transitions=n - h, variates=map(x -> x[:, h+1:n], args.variates),
        position=s1.position, logdensity=s1.logdensity, gradient=s1.gradient,
        step_size=s1.step_size, adaptation=s1.adaptation))))

const TRACE = (:positions, :logdensities, :acceptance_rates, :depths, :gradient_counts, :divergences)
const ENTRY = (:variates, :position, :logdensity, :gradient, :step_size, :inverse_mass,
    :adaptation, :control, :n_transitions, :max_depth, :divergence_threshold)

# Entry shape errors are status 1, each made by changing one argument of a
# valid case `a`. A too-short output buffer, first or last array output, is 6.
function failures(a, out)
    d, v, n, D = length(a.position), a.variates, a.n_transitions, a.max_depth
    shorter(i, dims) = ntuple(k -> k == i ? v[k][dims...] : v[k], 4)
    shapes = (
        (; position=Float64[]) => DimensionMismatch,
        (; max_depth=-1) => ArgumentError,
        (; max_depth=63) => ArgumentError,
        (; n_transitions=-1) => ArgumentError,
        (; inverse_mass=ones(d + 1)) => DimensionMismatch,
        (; variates=shorter(1, (1:d-1, :))) => DimensionMismatch,
        (; variates=shorter(2, (1:D-1, :))) => DimensionMismatch,
        (; variates=shorter(3, (1:(1 << D) - 2, :))) => DimensionMismatch,
        (; variates=shorter(4, (1:D-1, :))) => DimensionMismatch,
        (; variates=shorter(3, (:, 1:n-1))) => DimensionMismatch,
        (; gradient=a.gradient[1:end-1]) => DimensionMismatch)
    arrays = [k for k in keys(out) if out[k] isa AbstractArray]
    vcat([(; args=merge(a, change), outputs=out, spare=Dict{Symbol,Int}(), status=1, exception)
          for (change, exception) in shapes],
         [(; args=a, outputs=out, spare=Dict(k => -1), status=6, exception=nothing)
          for k in (first(arrays), last(arrays))])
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
assign!(io, decl, path, x::NamedTuple) = foreach(k -> assign!(io, decl, "$path.rk_$k", x[k]), keys(x))
assign!(io, decl, path, x) = println(io, "  $path = $(cvalue(x));")

# Each array output gets a buffer with `spare` extra capacity (negative: too
# short), filled with a pattern so that a failed call can be checked for writes.
function buffers!(io, decl, path, x::AbstractArray{T}; spare=2) where T
    name, capacity = "out_$(length(decl))", length(x) + spare
    push!(decl, "static $(ctype(T)) $name[$(max(capacity, 1))];")
    println(io, "  for (int64_t i = 0; i < $(max(capacity, 1)); ++i) $name[i] = ($(ctype(T)))(-(i % 5) - 1);")
    println(io, "  $path.data = $name;\n  $path.capacity = $capacity;")
    name
end
buffers!(io, decl, path, x; spare=2) = nothing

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
function emit_print(io, label, path, x::T) where T
    println(io, "  printf(\"$label\");\n  $(printer(T))($path);\n  printf(\"\\n\");")
end

# The continuation in C: the second call reads the first call's returned state
# and the tapes' remaining columns in place.
function continue!(io, h, args)
    for (i, x) in enumerate(args.variates)
        p = "in.rk_variates.item_$i"
        println(io, "  $p.data = first_in.rk_variates.item_$i.data + $(size(x, 1) * h);")
        println(io, "  $p.cols = $(args.n_transitions - h);")
    end
    println(io, "  in.rk_n_transitions = $(args.n_transitions - h);")
    for k in (:position, :gradient)
        println(io, "  in.rk_$k.data = out.rk_result.rk_$k.data;\n  in.rk_$k.length = out.rk_result.rk_$k.length;")
    end
    println(io, "  in.rk_logdensity = out.rk_result.rk_logdensity;\n  in.rk_step_size = out.rk_result.rk_step_size;")
    foreach(k -> println(io, "  in.rk_adaptation.rk_$k = out.rk_result.rk_adaptation.rk_$k;"), keys(args.adaptation))
end

# NaN and infinities print as Julia's `%a` does, whatever their sign bit.
const PARITY_RTOL = 1e-12
parse_float(w) = w == "NaN" ? NaN : w == "Inf" ? Inf : w == "-Inf" ? -Inf : parse(Float64, w)
close_to(got, want, exact) = isequal(got, want) ||
    (!exact && isfinite(want) && abs(got - want) <= PARITY_RTOL * abs(want))
function agrees(words, want::AbstractArray, exact)
    dims = want isa AbstractMatrix ? 2 : 1
    Tuple(parse.(Int, words[1:dims])) == size(want) && length(words) == dims + length(want) || return false
    values = words[dims+1:end]
    eltype(want) <: AbstractFloat ?
        all(close_to(parse_float(w), v, exact) for (w, v) in zip(values, vec(want))) :
        all(parse(Int, w) == Int(v) for (w, v) in zip(values, vec(want)))
end
agrees(words, want::AbstractFloat, exact) = close_to(parse_float(only(words)), want, exact)
agrees(words, want, exact) = parse(Int, only(words)) == Int(want)

# One C11 program: every case as one call and as two calls continued in C,
# then every failure, which prints its status and whether the call left the
# output record and every buffer exactly as they were.
function host_source(name, cases, expected; failures=())
    decl, body = String[], IOBuffer()
    for (k, (args, out)) in enumerate(zip(cases, expected))
        h = args.n_transitions ÷ 2
        first_args, _ = halves(args)
        println(body, "static void case_$k(void) {\n  $(name)_inputs in, first_in;\n  $(name)_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", args[n]), ENTRY)
        foreach(n -> buffers!(body, decl, "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "  first_in = in;")
        println(body, "  int status = $name(&in, &out);\n  printf(\"case $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k full.$n", "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "  in = first_in;\n  in.rk_n_transitions = $h;")
        foreach(n -> buffers!(body, decl, "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "  status = $name(&in, &out);\n  printf(\"first $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k first.$n", "out.rk_result.rk_$n", out[n]), TRACE)
        # The second call reads the first call's buffers and writes fresh ones.
        continue!(body, h, args)
        foreach(n -> buffers!(body, decl, "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "  status = $name(&in, &out);\n  printf(\"second $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k second.$n", "out.rk_result.rk_$n", out[n]), keys(out))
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
    calls = vcat(["case_$k" for k in eachindex(cases)], ["failure_$k" for k in eachindex(failures)])
    host_program(decl, String(take!(body)), calls)
end

# The C11 program around generated declarations, functions and their calls.
function host_program(decl, functions, calls)
    """
    #include "segment.h"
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
    $(join(["  $c();" for c in calls], "\n"))
      return 0;
    }
    """
end

function compile_and_run(source, header, host)
    cxx = something(Sys.which("clang++-21"), Sys.which("c++"))
    cc = something(Sys.which("clang-21"), Sys.which("cc"))
    mktempdir() do dir
        write(joinpath(dir, "segment.cpp"), source)
        write(joinpath(dir, "segment.h"), header)
        write(joinpath(dir, "host.c"), host)
        # No floating-point contraction: Julia evaluates the same expressions unfused.
        run(`$cc -std=c11 -Wall -Werror -ffp-contract=off -I$dir -c $dir/host.c -o $dir/host.o`)
        run(`$cxx -std=c++17 -O1 -fno-exceptions -ffp-contract=off -c $dir/segment.cpp -o $dir/segment.o`)
        run(`$cxx $dir/host.o $dir/segment.o -o $dir/check`)
        read(`$dir/check`, String)
    end
end

# `(kind, k) => rest of the line` for every printed line.
output_lines(output) = Dict(begin
    words = split(line; limit=3)
    (words[1], words[2]) => words[3]
end for line in split(output, '\n'; keepempty=false))

@testset "NUTS segment, native: $rule" for rule in (:dynamichmc, :blackjax)
    m = segment(rule)
    all_cases = cases()
    entry = prepare(RKM._nuts_segment_cpp_spec(m; all_cases[end]...); want=:result)
    for args in all_cases
        got = native(m, args)
        @test keys(got) == nuts_segment_outputs(m)
        # Bitwise equal to the single transition run once per column.
        want = reference(rule, args)
        @test all(k -> isequal(got[k], want[k]), keys(want))
        # Two calls from the returned state continue exactly.
        first_args, rest = halves(args)
        s1 = native(m, first_args)
        s2 = native(m, rest(s1))
        @test all(k -> isequal(cat(s1[k], s2[k]; dims=ndims(got[k])), got[k]), TRACE)
        @test all(k -> isequal(s2[k], got[k]), (:position, :logdensity, :gradient, :step_size, :adaptation))
        # The portable entry, run natively, creates every workspace itself.
        e = entry(map(n -> args[n], ENTRY)...)
        @test all(k -> isequal(e[k], got[k]), keys(got))
    end
    for f in failures(all_cases[end], native(m, all_cases[end]))
        f.exception === nothing || @test_throws f.exception entry(map(n -> f.args[n], ENTRY)...)
    end
end

@testset "NUTS segment, compiled: $rule" for rule in (:dynamichmc, :blackjax)
    m = segment(rule)
    all_cases = cases()
    expected = map(args -> native(m, args), all_cases)
    exemplar = case(Xoshiro(1), 2, 3, 4)
    source = nuts_segment_cpp_source(m; exemplar...)
    header = nuts_segment_cpp_header(m; exemplar...)
    # Exemplar values and dimensions never change the emitted bytes.
    @test source == nuts_segment_cpp_source(m; case(Xoshiro(2), 6, 9, 3)...)
    broken = failures(all_cases[end], expected[end])
    lines = output_lines(compile_and_run(source, header,
        host_source(:nuts_segment, all_cases, expected; failures=broken)))
    for (k, (args, out)) in enumerate(zip(all_cases, expected))
        @test lines[("case", "$k")] == "status 0"
        @test lines[("first", "$k")] == "status 0"
        @test lines[("second", "$k")] == "status 0"
        exact = length(args.position) == 1
        for n in keys(out)
            if out[n] isa NamedTuple
                for f in keys(out[n])
                    @test agrees(split(lines[("$k", "full.$n.$f")]), out[n][f], exact)
                    @test lines[("$k", "second.$n.$f")] == lines[("$k", "full.$n.$f")]
                end
            else
                @test agrees(split(lines[("$k", "full.$n")]), out[n], exact)
            end
        end
        # The continued run prints the one-call run byte for byte.
        h = args.n_transitions ÷ 2
        for n in TRACE
            full, first_half, second_half = (split(lines[("$k", "$p.$n")]) for p in ("full", "first", "second"))
            dims = n === :positions ? 2 : 1
            @test full[dims+1:end] == vcat(first_half[dims+1:end], second_half[dims+1:end])
        end
        for n in (:position, :logdensity, :gradient, :step_size)
            @test lines[("$k", "second.$n")] == lines[("$k", "full.$n")]
        end
    end
    for (k, f) in enumerate(broken)
        @test lines[("failure", "$k")] == "status $(f.status) unchanged 1"
    end
end

# The initial step-size search, against DynamicHMC's `find_initial_stepsize(
# InitialStepsizeSearch(), local_log_acceptance_ratio(H, z))` written out in
# Julia for a diagonal metric.
search_method() = nuts_step_size_search_method(; value_and_gradient=TARGET)

function search_case(rng, d; initial_step_size=0.1, max_iterations=400, target_acceptance=0.8)
    position = randn(rng, d)
    control = 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    (; normals=randn(rng, d), position, logdensity, gradient, inverse_mass=0.5 .+ rand(rng, d), control,
       settings=dual_averaging_settings(; target_acceptance), initial_step_size, log_threshold=log(0.8), max_iterations)
end
# Doubling from below, halving from above, and searches stopped before crossing.
const SEARCH_CASES = ((1, 0.1, 400), (3, 0.1, 400), (5, 0.1, 400), (1, 20.0, 400), (3, 20.0, 400),
    (5, 1e-4, 400), (3, 1e-4, 2), (3, 0.1, 0))
search_cases() = (rng = Xoshiro(20261206); [search_case(rng, d; initial_step_size, max_iterations)
    for (d, initial_step_size, max_iterations) in SEARCH_CASES])
const SEARCH_ENTRY = (:normals, :position, :logdensity, :gradient, :inverse_mass, :control, :settings,
    :initial_step_size, :log_threshold, :max_iterations)

function search_native(m, args)
    values = nuts_step_size_search_prototypes(m; args...)
    outputs = nuts_step_size_search_outputs(m)
    program = RKM._resolve_step_size_search(m)
    NamedTuple{outputs}(run_resolved(program, map(n -> values[n], nuts_step_size_search_inputs(m))...))
end

function search_reference(args)
    M, c = args.inverse_mass, args.control
    hamiltonian(lp, p) = lp - dot(M .* p, p) / 2
    p0 = args.normals ./ sqrt.(M)
    target = hamiltonian(args.logdensity, p0)
    function A(step)
        p = p0 .+ (step / 2) .* args.gradient
        q = args.position .+ step .* (M .* p)
        lp, g = gaussian(q, c)
        p = p .+ (step / 2) .* g
        delta = hamiltonian(lp, p) - target
        isfinite(delta) ? delta : oftype(delta, -Inf)
    end
    step, threshold = args.initial_step_size, args.log_threshold
    doubles = A(step) > threshold
    crossed, iterations = false, 0
    while !crossed && iterations < args.max_iterations
        step = doubles ? 2 * step : step / 2
        crossed = doubles ? A(step) < threshold : A(step) > threshold
        iterations += 1
    end
    (; step_size=step, adaptation=dual_averaging_state(step; pairs(args.settings)...), crossed,
       search_iterations=iterations)
end

function search_failures(a)
    d = length(a.position)
    [(; args=merge(a, change), exception) for (change, exception) in (
        (; position=Float64[]) => DimensionMismatch,
        (; normals=ones(d + 1)) => DimensionMismatch,
        (; inverse_mass=ones(d - 1)) => DimensionMismatch,
        (; gradient=a.gradient[1:end-1]) => DimensionMismatch,
        (; max_iterations=-1) => ArgumentError,
        (; initial_step_size=0.0) => ArgumentError,
        (; initial_step_size=Inf) => ArgumentError,
        (; log_threshold=0.0) => ArgumentError)]
end

# Every case, then every failure, which prints its status and whether the
# call left the output record as it was.
function search_host_source(cases, expected; failures=())
    decl, body = String[], IOBuffer()
    for (k, (args, out)) in enumerate(zip(cases, expected))
        println(body, "static void search_$k(void) {\n  nuts_step_size_search_inputs in;\n  nuts_step_size_search_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", args[n]), SEARCH_ENTRY)
        println(body, "  int status = nuts_step_size_search(&in, &out);\n  printf(\"search $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k search.$n", "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "}")
    end
    for (k, f) in enumerate(failures)
        println(body, "static void refused_$k(void) {\n  nuts_step_size_search_inputs in;\n  nuts_step_size_search_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0xA5, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", f.args[n]), SEARCH_ENTRY)
        println(body, "  nuts_step_size_search_outputs before = out;")
        println(body, "  int status = nuts_step_size_search(&in, &out);")
        println(body, "  printf(\"refused $k status %d unchanged %d\\n\", status, memcmp(&out, &before, sizeof(out)) == 0);\n}")
    end
    calls = vcat(["search_$k" for k in eachindex(cases)], ["refused_$k" for k in eachindex(failures)])
    host_program(decl, String(take!(body)), calls)
end

@testset "NUTS step-size search, native" begin
    m = search_method()
    all_cases = search_cases()
    entry = prepare(RKM._nuts_step_size_search_cpp_spec(m; all_cases[1]...); want=:result)
    for args in all_cases
        got = search_native(m, args)
        @test keys(got) == nuts_step_size_search_outputs(m)
        want = search_reference(args)
        @test all(k -> isequal(got[k], want[k]), keys(want))
        e = entry(map(n -> args[n], SEARCH_ENTRY)...)
        @test all(k -> isequal(e[k], got[k]), keys(got))
    end
    # Both directions and both endings occur.
    outcomes = map(args -> search_reference(args), all_cases)
    @test any(o -> o.crossed && o.step_size > 0.1, outcomes) && any(o -> o.crossed && o.step_size < 20, outcomes)
    @test count(o -> !o.crossed, outcomes) == 2
    for f in search_failures(all_cases[2])
        @test_throws f.exception entry(map(n -> f.args[n], SEARCH_ENTRY)...)
    end
end

@testset "NUTS step-size search, compiled" begin
    m = search_method()
    all_cases = search_cases()
    expected = map(args -> search_native(m, args), all_cases)
    exemplar = search_case(Xoshiro(1), 2)
    source = nuts_step_size_search_cpp_source(m; exemplar...)
    header = nuts_step_size_search_cpp_header(m; exemplar...)
    @test source == nuts_step_size_search_cpp_source(m; search_case(Xoshiro(2), 7; max_iterations=3)...)
    broken = search_failures(all_cases[2])
    lines = output_lines(compile_and_run(source, header, search_host_source(all_cases, expected; failures=broken)))
    for (k, (args, out)) in enumerate(zip(all_cases, expected))
        @test lines[("search", "$k")] == "status 0"
        exact = length(args.position) == 1
        for n in keys(out)
            if out[n] isa NamedTuple
                foreach(f -> @test(agrees(split(lines[("$k", "search.$n.$f")]), out[n][f], exact)), keys(out[n]))
            else
                @test agrees(split(lines[("$k", "search.$n")]), out[n], exact)
            end
        end
    end
    for k in eachindex(broken)
        @test lines[("refused", "$k")] == "status 1 unchanged 1"
    end
end
end
