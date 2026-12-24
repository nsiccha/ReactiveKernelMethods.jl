# A segment of NUTS transitions with dual-averaged step sizes, native and
# emitted to portable C++ called from a generated C11 host. Deterministic
# synthetic inputs and supplied variates only: no chain, fit or inference
# comparison.
module PortableNUTSSegment
using Test, Random
using LinearAlgebra: dot, qr, Diagonal, I
using ReactiveKernelMethods
using ReactiveKernels: @kernel, prepare, random_fold, random_normal, random_uniform, random_bool
import JSON
const RKM = ReactiveKernelMethods
include("portable_c_host.jl")
include("ad_target.jl")

include("portable_gaussian.jl")

# A target, how a case draws its `control`, and its closed-form value and
# gradient. The Student-t target's gradient is AD's (`ad_target.jl`).
const GAUSSIAN = (target=TARGET, control=(rng, d) -> 0.5 .+ rand(rng, d), value_and_gradient=gaussian)
const STUDENT = (target=AD_TARGET, control=student_control, value_and_gradient=student)

segment(rule; model=GAUSSIAN) = nuts_segment_method(; value_and_gradient=model.target, rule)
single(rule) = reactive_nuts_method(; value_and_gradient=TARGET, rule,
    randomness=nuts_randomness(:injected_graph))

function case(rng, d, max_depth, n; adapting=true, model=GAUSSIAN)
    position = randn(rng, d)
    control = model.control(rng, d)
    logdensity, gradient = model.value_and_gradient(position, control)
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
cases(; model=GAUSSIAN) = (rng = Xoshiro(20261205);
    [case(rng, d, D, n; adapting, model) for (d, D, n, adapting) in CASES])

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
# the tapes, with the momentum scaled by the metric, then the rule above. The
# low-rank tests pass a dense transition, its inverse mass and their momentum map.
function reference(rule, args; m=single(rule), inverse_mass=args.inverse_mass,
        momentum=z -> z ./ sqrt.(args.inverse_mass))
    program = resolve_method(m; valid=nuts_inputs(m), outputs=nuts_outputs(m))
    q, lp, g, eps, a = args.position, args.logdensity, args.gradient, args.step_size, args.adaptation
    n, v = args.n_transitions, args.variates
    trace = (positions=zeros(length(q), n), gradients=zeros(length(q), n), logdensities=zeros(n),
        acceptance_rates=zeros(n),
        depths=zeros(Int, n), gradient_counts=zeros(Int, n), divergences=zeros(Bool, n))
    for t in 1:n
        key = (momentum(v[1][:, t]), v[2][:, t], v[3][:, t], v[4][:, t])
        # A depth limit of 0 takes no step, so the acceptance and the adapted
        # step size are NaN; the validating constructor refuses that step size.
        values = merge(reactive_nuts_prototypes(m; key, position=q, control=args.control, step_size=1.0,
            inverse_mass, max_depth=args.max_depth,
            divergence_threshold=args.divergence_threshold, logdensity=lp, gradient=g), (; step_size=eps))
        o = NamedTuple{nuts_outputs(m)}(run_resolved(program, map(n -> values[n], nuts_inputs(m))...))
        q, lp, g = o.position, o.logdensity, o.gradient
        trace.positions[:, t], trace.gradients[:, t] = q, g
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

const TRACE = (:positions, :gradients, :logdensities, :acceptance_rates, :depths, :gradient_counts, :divergences)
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
# One C11 program: every case as one call and as two calls continued in C,
# then every failure, which prints its status and whether the call left the
# output record and every buffer exactly as they were.
function host_source(name, cases, expected; failures=(), entry=ENTRY)
    decl, body = String[], IOBuffer()
    for (k, (args, out)) in enumerate(zip(cases, expected))
        h = args.n_transitions ÷ 2
        first_args, _ = halves(args)
        println(body, "static void case_$k(void) {\n  $(name)_inputs in, first_in;\n  $(name)_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", args[n]), entry)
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
        refusal!(body, decl, name, "failure", k, NamedTuple{entry}(f.args), f.outputs; f.spare)
    end
    calls = vcat(["case_$k" for k in eachindex(cases)], ["failure_$k" for k in eachindex(failures)])
    host_program(decl, String(take!(body)), calls)
end

@testset "NUTS segment, native: $rule" for rule in (:dynamichmc, :blackjax)
    m = segment(rule)
    all_cases = cases()
    # The public kernel of the portable entry, as another closed method binds it.
    kernel = nuts_segment_kernel(m; all_cases[end]...)
    @test kernel isa PureKernel && kernel.have == ENTRY && kernel.want === :result
    @test nuts_segment_kernel(m; cached=false, all_cases[end]...).have ==
        filter(n -> !(n in (:logdensity, :gradient)), ENTRY)
    entry = (args...) -> invoke_kernel(kernel, args...)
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

# A drift can cancel nearly all of a coordinate. Rounding from earlier kicks
# (including fused multiply-adds in the AD gradient) survives that cancellation.
# For these short Student-t fixtures budget one Float64 epsilon per visited
# leapfrog in units of each marginal's scale, 1/sqrt(precision). Count only
# work through the draw, including leaves used to adapt the step size.
function student_position_atol(control, counts, field)
    steps = field === :positions ? transpose(cumsum(counts)) : sum(counts)
    eps(Float64) .* steps ./ sqrt.(control.precision)
end

@testset "Student-t position roundoff near zero" begin
    control = (; precision=[1.0, 4.0])
    counts = [1, 3]
    trace = student_position_atol(control, counts, :positions)
    final = student_position_atol(control, counts, :position)
    @test trace == eps(Float64) .* [1 4; 0.5 2]
    @test final == trace[:, end]
    @test iszero(student_position_atol(control, Int[], :position))
    # The second coordinate has half the scale. The same error that fits
    # after four leaves is too large on the first draw or in exact mode.
    delta = cvalue(2eps(Float64))
    @test agrees(split("2 2 0 0 0 $delta"), zeros(2, 2), false, trace)
    @test !agrees(split("2 2 0 $delta 0 0"), zeros(2, 2), false, trace)
    @test !agrees(split("2 0 $delta"), zeros(2), true, final)
    @test !agrees(split("2 0 $delta"), zeros(2), false)
    @test !agrees(split("2 0 $(cvalue(3eps(Float64)))"), zeros(2), false, final)
    @test !agrees(split("2 0 NaN"), zeros(2), false, final)
end

# The compiled cases against native: statuses, outputs within RKM's parity
# rule, and the run continued in C equal to the whole, byte for byte.
function segment_parity(lines, all_cases, expected)
    for (k, (args, out)) in enumerate(zip(all_cases, expected))
        @test lines[("case", "$k")] == "status 0"
        @test lines[("first", "$k")] == "status 0"
        @test lines[("second", "$k")] == "status 0"
        for n in keys(out)
            if out[n] isa NamedTuple
                for f in keys(out[n])
                    @test parity(lines, k, "full.$n.$f", out[n][f])
                    @test lines[("$k", "second.$n.$f")] == lines[("$k", "full.$n.$f")]
                end
            elseif args.control isa StudentControl && n in (:positions, :position)
                atol = student_position_atol(args.control, out.gradient_counts, n)
                @test parity(lines, k, "full.$n", out[n]; atol)
            else
                @test parity(lines, k, "full.$n", out[n])
            end
        end
        # The continued run prints the one-call run byte for byte.
        h = args.n_transitions ÷ 2
        for n in TRACE
            full, first_half, second_half = (split(lines[("$k", "$p.$n")]) for p in ("full", "first", "second"))
            dims = n in (:positions, :gradients) ? 2 : 1
            @test full[dims+1:end] == vcat(first_half[dims+1:end], second_half[dims+1:end])
        end
        for n in (:position, :logdensity, :gradient, :step_size)
            @test lines[("$k", "second.$n")] == lines[("$k", "full.$n")]
        end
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
    segment_parity(lines, all_cases, expected)
    for (k, f) in enumerate(broken)
        @test lines[("failure", "$k")] == "status $(f.status) unchanged 1"
    end
end

# The Student-t target, whose gradient is AD's (`ad_target.jl`), through the
# segment: the portable entry run natively equals the resolved segment, and
# the compiled entry, built through static Enzyme (RKM_ENZYME_PLUGIN,
# `portable_c_host.jl`; skipped while it is unset), agrees with native.
@testset "NUTS segment, AD target: $rule" for rule in (:dynamichmc, :blackjax)
    m = segment(rule; model=STUDENT)
    all_cases = cases(; model=STUDENT)
    expected = map(args -> native(m, args), all_cases)
    entry = prepare(RKM._nuts_segment_cpp_spec(m; all_cases[end]...); want=:result)
    for (args, want) in zip(all_cases, expected)
        e = entry(map(n -> args[n], ENTRY)...)
        @test all(k -> isequal(e[k], want[k]), keys(want))
    end
    exemplar = case(Xoshiro(1), 2, 3, 4; model=STUDENT)
    source = nuts_segment_cpp_source(m; exemplar...)
    @test calls_enzyme(source)
    if enzyme_available()
        header = nuts_segment_cpp_header(m; exemplar...)
        lines = output_lines(compile_and_run(source, header, host_source(:nuts_segment, all_cases, expected)))
        segment_parity(lines, all_cases, expected)
    else
        @test_skip "the AD target's compiled segment needs RKM_ENZYME_PLUGIN"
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

# The search resolved with its workspace local to the call, interpreted.
function search_native(m, args)
    values = nuts_step_size_search_prototypes(m; args...)
    inputs, outputs = nuts_step_size_search_inputs(m), nuts_step_size_search_outputs(m)
    program = resolve_method(m; valid=inputs, outputs, locals=nuts_step_size_search_locals(m))
    NamedTuple{outputs}(run_resolved(program, map(n -> values[n], inputs)...))
end

function search_reference(args; velocity=p -> args.inverse_mass .* p,
        momentum=z -> z ./ sqrt.(args.inverse_mass))
    c = args.control
    hamiltonian(lp, p) = lp - dot(velocity(p), p) / 2
    p0 = momentum(args.normals)
    target = hamiltonian(args.logdensity, p0)
    function A(step)
        p = p0 .+ (step / 2) .* args.gradient
        q = args.position .+ step .* velocity(p)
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
function search_host_source(cases, expected; name=:nuts_step_size_search, failures=(), entry=SEARCH_ENTRY)
    decl, body = String[], IOBuffer()
    for (k, (args, out)) in enumerate(zip(cases, expected))
        println(body, "static void search_$k(void) {\n  $(name)_inputs in;\n  $(name)_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", args[n]), entry)
        println(body, "  int status = $name(&in, &out);\n  printf(\"search $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k search.$n", "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "}")
    end
    for (k, f) in enumerate(failures)
        refusal!(body, decl, name, "refused", k, NamedTuple{entry}(f.args), (;))
    end
    calls = vcat(["search_$k" for k in eachindex(cases)], ["refused_$k" for k in eachindex(failures)])
    host_program(decl, String(take!(body)), calls)
end

function check_compiled_search(source, header, cases, expected, failures; kwargs...)
    host = search_host_source(cases, expected; failures, kwargs...)
    lines = output_lines(compile_and_run(source, header, host))
    for (k, out) in enumerate(expected)
        @test lines[("search", "$k")] == "status 0"
        for n in keys(out)
            if out[n] isa NamedTuple
                foreach(f -> @test(parity(lines, k, "search.$n.$f", out[n][f])), keys(out[n]))
            else
                @test parity(lines, k, "search.$n", out[n])
            end
        end
    end
    for k in eachindex(failures)
        @test lines[("refused", "$k")] == "status 1 unchanged 1"
    end
end

@testset "NUTS step-size search, native" begin
    m = search_method()
    all_cases = search_cases()
    kernel = nuts_step_size_search_kernel(m; all_cases[1]...)
    @test kernel isa PureKernel && kernel.have == SEARCH_ENTRY && kernel.want === :result
    @test nuts_step_size_search_kernel(m; cached=false, all_cases[1]...).have ==
        filter(n -> !(n in (:logdensity, :gradient)), SEARCH_ENTRY)
    entry = (args...) -> invoke_kernel(kernel, args...)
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

# A start rule of the caller's own: its state is the step size and the
# acceptance it aims for, and nothing else.
@kernel own_start(step_size, settings) = begin
    adaptation = (; step_size=step_size, target_acceptance=settings.target_acceptance)
end
own_state(step_size, settings) = (; step_size, target_acceptance=settings.target_acceptance)

@testset "NUTS step-size search, a start rule of the caller's own" begin
    # The search computes `adaptation`, and its form holds the value to its
    # example. The example is the state of dual averaging unless the caller
    # gives one, so a start rule with another state needs `adaptation=` with a
    # value of that state's type. Without it the form is refused by name.
    start = PureKernel(own_start; have=(:step_size, :settings), want=:adaptation,
        types=(; step_size=Float64, settings=typeof(dual_averaging_settings(Float64))))
    m = nuts_step_size_search_method(; value_and_gradient=TARGET, step_size_start=start)
    case = first(search_cases())
    @test_throws "`adaptation` is declared" nuts_step_size_search_kernel(m; case...)
    adaptation = own_state(case.initial_step_size, case.settings)
    @test nuts_step_size_search_kernel(m; case..., adaptation) isa PureKernel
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
    check_compiled_search(source, header, all_cases, expected, broken)
end

# With a stream the entry takes the chain's key and draws the momentum itself.
# The step sizes are the first one times a power of 2, so the last bit of a
# logarithm (`portable_c_host.jl`) moves none of the results.
@testset "NUTS step-size search from a stream, compiled" begin
    m = nuts_step_size_search_method(; value_and_gradient=TARGET, randomness=nuts_randomness(:stream))
    entry = nuts_step_size_search_inputs(m)
    @test entry == (:chain_key, SEARCH_ENTRY[2:end]...)
    all_cases = [(; chain_key=Int64(k), a[SEARCH_ENTRY[2:end]]...) for (k, a) in enumerate(search_cases())]
    expected = map(args -> search_native(m, args), all_cases)
    broken = [(; args=merge(all_cases[2], change)) for change in
        ((; position=Float64[]), (; inverse_mass=ones(2)), (; max_iterations=-1), (; log_threshold=0.0))]
    check_compiled_search(nuts_step_size_search_cpp_source(m; all_cases[1]...),
        nuts_step_size_search_cpp_header(m; all_cases[1]...), all_cases, expected, broken; entry)
end

# PreWarmupHMC's first-step heuristic, `rule=:prewarmuphmc`, against
# `first_step_size` (PreWarmupHMC `src/online/stepsize.jl` at `c43b1af`)
# written out in Julia for one chain, with RKM's energy arithmetic so that
# native results are bitwise equal.
first_step_method(target=TARGET) = nuts_step_size_search_method(; value_and_gradient=target, rule=:prewarmuphmc)
const FIRST_STEP_ENTRY = (:normals, :position, :logdensity, :gradient, :inverse_mass, :control, :settings,
    :initial_step_size, :acceptance_threshold, :max_iterations, :max_step_size, :min_step_size, :step_size_floor)
const FIRST_STEP_SETTINGS = (; acceptance_threshold=0.8, max_iterations=220, max_step_size=1e6,
    min_step_size=1e-250, step_size_floor=1e-290)

# A Gaussian that is -Inf or NaN (`control.outside`) outside a ball of squared
# radius `control.radius`, so that long trial steps leave its support.
@kernel bounded_gaussian(position, control) = begin
    inside = dot(position, position) < control.radius
    logdensity = ifelse(inside, -dot(position, control.precision .* position) / 2, control.outside)
    gradient = -(control.precision .* position)
end
const BOUNDED = PureKernel(bounded_gaussian; have=(:position, :control), want=(:logdensity, :gradient))
bounded(q, c) = (dot(q, q) < c.radius ? -dot(q, c.precision .* q) / 2 : c.outside, -(c.precision .* q))

function first_step_case(rng, d; initial_step_size=0.1, outside=nothing, rule_settings...)
    position = randn(rng, d)
    precision = 0.5 .+ rand(rng, d)
    control = outside === nothing ? precision :
        (; precision, radius=dot(position, position) + 0.5, outside=Float64(outside))
    logdensity, gradient = (outside === nothing ? gaussian : bounded)(position, control)
    (; normals=randn(rng, d), position, logdensity, gradient, inverse_mass=0.5 .+ rand(rng, d), control,
       settings=dual_averaging_settings(), initial_step_size, merge(FIRST_STEP_SETTINGS, (; rule_settings...))...)
end
# Doubling from below and halving from above until the test turns, each
# stopped at its bound, out of rounds (2 and 0), floored, and on a target
# whose long trial steps reach -Inf or NaN.
const FIRST_STEP_CASES = ((1, 0.1, (;)), (3, 0.1, (;)), (5, 0.1, (;)), (1, 20.0, (;)), (3, 20.0, (;)),
    (3, 0.1, (; max_step_size=0.15)), (3, 20.0, (; min_step_size=5.0)), (5, 1e-4, (; max_iterations=2)),
    (3, 0.1, (; max_iterations=0)), (3, 20.0, (; step_size_floor=3.0)))
const BOUNDED_CASES = ((3, 0.1, (; outside=-Inf)), (3, 20.0, (; outside=NaN)), (2, 0.1, (; outside=NaN)))
first_step_cases() = (rng = Xoshiro(20261207);
    [first_step_case(rng, d; initial_step_size, c...) for (d, initial_step_size, c) in FIRST_STEP_CASES])
bounded_cases() = (rng = Xoshiro(20261208);
    [first_step_case(rng, d; initial_step_size, c...) for (d, initial_step_size, c) in BOUNDED_CASES])

# `first_step_size` for one chain. It also says why it stopped and how many
# trials reached a non-finite log density.
function first_step_reference(args; value_and_gradient=gaussian, velocity=p -> args.inverse_mass .* p,
        momentum=z -> z ./ sqrt.(args.inverse_mass))
    hamiltonian(lp, p) = lp - dot(velocity(p), p) / 2
    p0 = momentum(args.normals)
    target = hamiltonian(args.logdensity, p0)
    nonfinite = 0
    function accepted(e)
        p = p0 .+ (e / 2) .* args.gradient
        q = args.position .+ e .* velocity(p)
        lp, g = value_and_gradient(q, args.control)
        nonfinite += !isfinite(lp)
        p = p .+ (e / 2) .* g
        a = exp(min(0.0, hamiltonian(lp, p) - target))
        (isfinite(a) ? a : 0.0) >= args.acceptance_threshold
    end
    step = args.initial_step_size
    ok = accepted(step)
    up, down = ok, !ok
    doubled, rounds, stop = ok, 0, :rounds
    for _ in 1:args.max_iterations
        up || down || break
        trial = up ? 2 * step : step / 2
        ok = accepted(trial)
        step = (up & ok) | down ? trial : step
        stop = up ? (ok ? :max_step_size : :turned) : (ok ? :turned : :min_step_size)
        up, down = up & ok & (trial < args.max_step_size), down & !ok & (trial > args.min_step_size)
        rounds += 1
    end
    stop = up | down ? :rounds : stop
    floored = step < args.step_size_floor
    step = max(step, args.step_size_floor)
    (; step_size=step, adaptation=dual_averaging_state(step; pairs(args.settings)...), crossed=!(up | down),
       search_iterations=rounds), (; stop, doubled, floored, nonfinite)
end

function first_step_failures(a)
    d = length(a.position)
    [(; args=merge(a, change), exception) for (change, exception) in (
        (; position=Float64[]) => DimensionMismatch,
        (; normals=ones(d + 1)) => DimensionMismatch,
        (; gradient=a.gradient[1:end-1]) => DimensionMismatch,
        (; max_iterations=-1) => ArgumentError,
        (; initial_step_size=0.0) => ArgumentError,
        (; acceptance_threshold=0.0) => ArgumentError,
        (; acceptance_threshold=1.0) => ArgumentError,
        (; min_step_size=0.0) => ArgumentError,
        (; min_step_size=2e6) => ArgumentError,
        (; step_size_floor=0.0) => ArgumentError,
        (; step_size_floor=Inf) => ArgumentError)]
end

@testset "NUTS step-size search, PreWarmupHMC's rule, native" begin
    for (m, all_cases, vg) in ((first_step_method(), first_step_cases(), gaussian),
                               (first_step_method(BOUNDED), bounded_cases(), bounded))
        @test nuts_step_size_search_inputs(m) == FIRST_STEP_ENTRY
        @test nuts_step_size_search_outputs(m) == nuts_step_size_search_outputs(search_method())
        kernel = nuts_step_size_search_kernel(m; all_cases[1]...)
        @test kernel isa PureKernel && kernel.have == FIRST_STEP_ENTRY && kernel.want === :result
        @test nuts_step_size_search_kernel(m; cached=false, all_cases[1]...).have ==
            filter(n -> !(n in (:logdensity, :gradient)), FIRST_STEP_ENTRY)
        entry = (args...) -> invoke_kernel(kernel, args...)
        for args in all_cases
            got = search_native(m, args)
            want, _ = first_step_reference(args; value_and_gradient=vg)
            @test all(k -> isequal(got[k], want[k]), keys(want))
            e = entry(map(n -> args[n], FIRST_STEP_ENTRY)...)
            @test all(k -> isequal(e[k], got[k]), keys(got))
        end
        for f in first_step_failures(all_cases[2])
            @test_throws f.exception entry(map(n -> f.args[n], FIRST_STEP_ENTRY)...)
        end
    end
    # Every way to stop occurs, as the cases above say.
    how = map(args -> first_step_reference(args)[2], first_step_cases())
    @test [h.stop for h in how] == [:turned, :turned, :turned, :turned, :turned, :max_step_size, :min_step_size,
        :rounds, :rounds, :turned]
    @test all(h -> h.doubled, how[1:3]) && !any(h -> h.doubled, how[4:5])
    @test count(h -> h.floored, how) == 1 && how[10].floored
    bounded_how = map(args -> first_step_reference(args; value_and_gradient=bounded)[2], bounded_cases())
    @test all(h -> h.nonfinite > 0 && h.stop === :turned, bounded_how)
    # Doubling keeps the last step size that passed, where DynamicHMC's search
    # returns the first that fails: half as large from the same start.
    a = first_step_cases()[2]
    dhmc = search_native(search_method(), NamedTuple{SEARCH_ENTRY}(merge(a, (; log_threshold=log(0.8),
        max_iterations=400))))
    @test dhmc.step_size == 2 * search_native(first_step_method(), a).step_size
    # Each rule refuses the other's settings.
    @test_throws ArgumentError nuts_step_size_search_prototypes(first_step_method(); a..., log_threshold=-0.2)
    @test_throws ArgumentError nuts_step_size_search_prototypes(search_method(); search_cases()[1]...,
        acceptance_threshold=0.8)
    @test_throws ArgumentError nuts_step_size_search_method(; value_and_gradient=TARGET, rule=:stan)
end

# Both searches natively on a black-box target, the model's own Julia function
# (`NativeBinding`), as a consumer without an RK graph of its model runs them:
# resolved with the workspace local to the call, prepared, and called through
# `transition!` with an oracle. Bitwise the closed target's interpreted search.
@testset "NUTS step-size search on a native target" begin
    native_target(f) = BlackBoxKernel(:eval; native=NativeBinding(f))
    for (closed, all_cases, vg) in ((search_method(), search_cases(), gaussian),
                                    (first_step_method(), first_step_cases(), gaussian),
                                    (first_step_method(BOUNDED), bounded_cases(), bounded))
        rule = haskey(all_cases[1], :log_threshold) ? :dynamichmc : :prewarmuphmc
        m = nuts_step_size_search_method(; value_and_gradient=native_target(vg), rule)
        oracle!(g, q, c) = (v = vg(q, c); g .= v[2]; v[1])
        outputs = nuts_step_size_search_outputs(m)
        @test nuts_step_size_search_locals(m) == nuts_step_size_search_locals(closed)
        @test isempty(intersect(nuts_step_size_search_locals(m), nuts_step_size_search_inputs(m)))
        for cached in (true, false)
            inputs = nuts_step_size_search_inputs(m; cached)
            program = resolve_method(m; valid=inputs, outputs, locals=nuts_step_size_search_locals(m))
            # One workspace per dimension, reused across its cases: it carries
            # nothing from one call to the next.
            workspaces = Dict{Int,Any}()
            for args in all_cases
                ws = get!(workspaces, length(args.position)) do
                    prepare_julia(program, nuts_step_size_search_prototypes(m; args...); gradient=:eval)
                end
                dest = (nothing, map(_ -> nothing, dual_averaging_state(1.0)), nothing, nothing)
                got = NamedTuple{outputs}(transition!(ws, dest, oracle!; inputs=map(n -> args[n], inputs)))
                want = search_native(closed, args)
                @test all(k -> isequal(got[k], want[k]), outputs)
            end
            @test length(workspaces) < length(all_cases)
        end
    end
end

@testset "NUTS step-size search, PreWarmupHMC's rule, compiled" begin
    for (m, all_cases, name) in ((first_step_method(), first_step_cases(), :first_step_size),
                                 (first_step_method(BOUNDED), bounded_cases(), :bounded_first_step_size))
        expected = map(args -> search_native(m, args), all_cases)
        source = nuts_step_size_search_cpp_source(m; name, all_cases[1]...)
        header = nuts_step_size_search_cpp_header(m; name, all_cases[1]...)
        @test source == nuts_step_size_search_cpp_source(m; name, all_cases[end]...)
        broken = first_step_failures(all_cases[2])
        check_compiled_search(source, header, all_cases, expected, broken; name, entry=FIRST_STEP_ENTRY)
    end
end

# ---------------------------------------------------------------- the segment bound in another closed method

# An update that calls the segment's public kernel by its binding name with the
# entry's eleven arguments, as a warm-up entry does, and reads the result by
# position (`nuts_segment_outputs` order): the position and step size to
# continue from, the acceptance rates and the positions' trace.
module BoundSegment
using ReactiveKernelMethods: @kernel
@kernel chain(position0, step0, rates0, trace0) = begin
    position = position0
    step = step0
    rates = rates0
    trace = trace0
end
@kernel advance!(s; variates, logdensity, gradient, inverse_mass, adaptation, control, n_transitions, max_depth,
        divergence_threshold) = begin
    seg = segment(variates, s.position, logdensity, gradient, s.step, inverse_mass, adaptation, control,
        n_transitions, max_depth, divergence_threshold)
    s.position = seg[8]
    s.step = seg[11]
    s.rates = seg[4]
    s.trace = seg[1]
    return seg
end
end
const BOUND_KEYWORDS = (:variates, :logdensity, :gradient, :inverse_mass, :adaptation, :control, :n_transitions,
    :max_depth, :divergence_threshold)
bound_inputs(a, keywords=BOUND_KEYWORDS) = (; position0=a.position, step0=a.step_size, rates0=zeros(a.n_transitions),
    trace0=zeros(length(a.position), a.n_transitions), (n => a[n] for n in keywords)...)
bound_expected(out) = (; position=out.position, step=out.step_size, rates=out.acceptance_rates, trace=out.positions)
const BOUND_CASES = ((2, 0, 1, true), (5, 6, 2, false), (3, 4, 5, true), (1, 7, 8, true))
bound_cases() = (rng = Xoshiro(20261207); [case(rng, d, D, n; adapting) for (d, D, n, adapting) in BOUND_CASES])

# The composed method, built from one case's values: the binding's result
# layout is a hint, a result of the kernel for that case.
function bound_segment(rule, a; outputs=(:position, :step, :rates, :trace))
    m = segment(rule)
    kernel = nuts_segment_kernel(m; a...)
    seg = invoke_kernel(kernel, map(n -> a[n], ENTRY)...)
    @test nuts_segment_outputs(m)[[8, 11, 4, 1]] == (:position, :step_size, :acceptance_rates, :positions)
    compile_state_transition(BoundSegment.chain, BoundSegment.advance!, bound_inputs(a);
        bindings=(; segment=kernel), hints=(; seg), outputs)
end
bound_args(t, a, keywords=BOUND_KEYWORDS) = (values = merge(t.prototypes, bound_inputs(a, keywords));
    map(n -> values[n], t.program.inputs))

@testset "NUTS segment bound in a closed method: $rule" for rule in (:dynamichmc, :blackjax)
    m = segment(rule)
    all_cases = bound_cases()
    t = bound_segment(rule, all_cases[3])
    # RKM's native driver of the composed method runs the segment it binds.
    got = transition!(prepare_julia(t))
    want = bound_expected(native(m, all_cases[3]))
    @test all(n -> isequal(got[n], want[n]), keys(want))
    # Lowered to one kernel, the method runs every case: other dimensions,
    # depth limits and counts than the case it was built from.
    lowered = prepare(resolved_kernel(t.program, t.prototypes); want=:result)
    for a in all_cases
        got, want = lowered(bound_args(t, a)...), bound_expected(native(m, a))
        @test all(n -> isequal(got[n], want[n]), keys(want))
    end
    @test_throws DimensionMismatch lowered(bound_args(t, merge(all_cases[2], (; inverse_mass=ones(6))))...)
end

@testset "NUTS segment bound in a closed method, compiled: $rule" for rule in (:dynamichmc, :blackjax)
    m = segment(rule)
    all_cases = bound_cases()
    t = bound_segment(rule, all_cases[3])
    source, header = cpp_source(t.program, t.prototypes; name=:bound_segment),
        cpp_header(t.program, t.prototypes; name=:bound_segment)
    expected = map(a -> bound_expected(native(m, a)), all_cases)
    named(a) = NamedTuple{t.program.inputs}(bound_args(t, a))
    decl, body = String[], IOBuffer()
    for (k, (a, out)) in enumerate(zip(all_cases, expected))
        println(body, "static void bound_$k(void) {\n  bound_segment_inputs in;\n  bound_segment_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        assign!(body, decl, "in", named(a))
        foreach(n -> buffers!(body, decl, "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "  int status = bound_segment(&in, &out);\n  printf(\"bound $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k bound.$n", "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "}")
    end
    # The segment's own shape check, inside the composed entry: an inverse
    # mass of the wrong length is status 1 and writes no output.
    refusal!(body, decl, :bound_segment, "refused", 1, named(merge(all_cases[2], (; inverse_mass=ones(6)))),
        expected[2])
    calls = vcat(["bound_$k" for k in eachindex(all_cases)], ["refused_1"])
    lines = output_lines(compile_and_run(source, header, host_program(decl, String(take!(body)), calls)))
    for (k, out) in enumerate(expected)
        @test lines[("bound", "$k")] == "status 0"
        for n in keys(out)
            if n === :rates
                # A rate is exp of an energy error, so a rounding difference in
                # that error moves a rate near zero by as much relative: the
                # tolerance grows with |log rate|.
                words = split(lines[("$k", "bound.$n")])
                @test parse(Int, words[1]) == length(out[n]) && length(words) == 1 + length(out[n])
                @test all(zip(parse_float.(words[2:end]), out[n])) do (got, want)
                    isequal(got, want) || abs(got - want) <= PARITY_RTOL * max(1, abs(log(want))) * want
                end
            else
                @test parity(lines, k, "bound.$n", out[n])
            end
        end
    end
    @test lines[("refused", "1")] == "status 1 unchanged 1"
end

# The variates drawn from a seed: each tape is its own key's counters, so the
# columns are Threefry2x32 draws written out here one by one.
const VARIATE_CASES = ((20261206, 1, 3, 3, 3), (-7, 0, 1, 4, 0), (typemax(Int64), 5, 4, 2, 5), (11, 1, 0, 1, 2),
    (20261206, 3, 1, 3, 3))
const VARIATE_ENTRY = (:seed, :first_transition, :n_transitions, :dimension, :max_depth)
variate_args(c) = NamedTuple{VARIATE_ENTRY}(c)

function variates_reference(seed, first, n, d, D)
    key(tape, t) = random_fold(random_fold(seed, tape), t)
    ts = first:first+n-1
    ([random_normal(key(1, t), i - 1) for i in 1:d, t in ts], Bool[random_bool(key(2, t), i - 1) for i in 1:D, t in ts],
     [random_uniform(key(3, t), i - 1) for i in 1:(1 << D)-1, t in ts], [random_uniform(key(4, t), i - 1) for i in 1:D, t in ts])
end

variate_failures(a) = [merge(a, change) for change in ((; n_transitions=-1), (; first_transition=-1),
    (; dimension=0), (; max_depth=-1), (; max_depth=63))]
# Each refused call (status 1), then a leaf-uniform buffer one short (status 6).
variate_refusals(a, out) = [[(; args, outputs=out, spare=Dict{Int,Int}(), status=1) for args in variate_failures(a)];
    (; args=a, outputs=out, spare=Dict(3 => -1), status=6)]

function variates_host_source(cases, expected; refusals=())
    decl, body = String[], IOBuffer()
    for (k, (args, out)) in enumerate(zip(cases, expected))
        println(body, "static void variates_$k(void) {\n  nuts_variates_inputs in;\n  nuts_variates_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", args[n]), VARIATE_ENTRY)
        foreach(i -> buffers!(body, decl, "out.rk_result.item_$i", out[i]), eachindex(out))
        println(body, "  int status = nuts_variates(&in, &out);\n  printf(\"variates $k status %d\\n\", status);")
        emit_print(body, "$k variates", "out.rk_result", out)
        println(body, "}")
    end
    for (k, f) in enumerate(refusals)
        refusal!(body, decl, :nuts_variates, "refused", k, f.args, f.outputs; f.spare)
    end
    calls = vcat(["variates_$k" for k in eachindex(cases)], ["refused_$k" for k in eachindex(refusals)])
    host_program(decl, String(take!(body)), calls)
end

@testset "NUTS variates from a seed, native" begin
    for c in VARIATE_CASES
        got = nuts_variates(c...)
        want = variates_reference(c...)
        @test typeof(got) == typeof(case(Xoshiro(1), 2, 3, 4).variates)
        @test all(i -> size(got[i]) == size(want[i]) && isequal(got[i], want[i]), 1:4)
    end
    # A run is the same whatever calls it is split into.
    whole = nuts_variates(20261206, 1, 3, 3, 3)
    @test all(i -> isequal(nuts_variates(20261206, 3, 1, 3, 3)[i], whole[i][:, 3:3]), 1:4)
    @test all(i -> isequal(nuts_variates(20261206, 2, 2, 3, 3)[i], whole[i][:, 2:3]), 1:4)
    # Different tapes, transitions and seeds do not repeat draws.
    @test whole[1][:, 1] != whole[1][:, 2] && whole[3][1:3, 1] != whole[4][:, 1]
    @test nuts_variates(20261207, 1, 3, 3, 3)[1] != whole[1]
    # The segment runs on them.
    args = case(Xoshiro(3), 3, 3, 3)
    run = native(segment(:dynamichmc), merge(args, (; variates=whole)))
    @test size(run.positions) == (3, 3) && all(isfinite, run.positions)
    for args in variate_failures(variate_args(VARIATE_CASES[1]))
        @test_throws ArgumentError nuts_variates(args...)
    end
end

@testset "NUTS variates from a seed, compiled" begin
    source, header = nuts_variates_cpp_source(), nuts_variates_cpp_header()
    all_cases = map(variate_args, VARIATE_CASES)
    expected = map(a -> nuts_variates(a...), all_cases)
    refusals = variate_refusals(all_cases[1], expected[1])
    lines = output_lines(compile_and_run(source, header, variates_host_source(all_cases, expected; refusals)))
    for (k, out) in enumerate(expected)
        @test lines[("variates", "$k")] == "status 0"
        # Uniforms and Bools bit for bit, normals to rounding (AS 241's tails call log and sqrt).
        foreach(i -> @test(parity(lines, k, "variates.$i", out[i]; exact=i != 1)), 1:4)
    end
    for (k, f) in enumerate(refusals)
        @test lines[("refused", "$k")] == "status $(f.status) unchanged 1"
    end
end

# ---------------------------------------------------------------- the variates bound in a closed method

# One closed entry that draws a segment's variates from a seed and runs the
# segment: `nuts_variates_kernel()` bound beside the segment's portable entry
# and emitted inline with it, so no host sequences the draws.
const DRAWN_ENTRY = (VARIATE_ENTRY..., :position, :logdensity, :gradient, :step_size, :inverse_mass,
    :adaptation, :control, :divergence_threshold)
drawn_inputs(a) = NamedTuple{DRAWN_ENTRY}(map(n -> a[n], DRAWN_ENTRY))
drawn_case(rng, seed, first_transition, d, D, n; adapting=true) =
    merge(case(rng, d, D, n; adapting), (; seed, first_transition, dimension=d))
const DRAWN_CASES = ((20261207, 1, 1, 0, 2, true), (20261207, 4, 3, 4, 5, true), (-3, 9, 5, 7, 3, false),
    (11, 1, 2, 2, 0, true))
drawn_cases() = (rng = Xoshiro(20261207); [drawn_case(rng, c[1:5]...; adapting=c[6]) for c in DRAWN_CASES])

function drawn_segment(rule)
    exemplar = drawn_case(Xoshiro(1), 1, 1, 2, 3, 4)
    entry = PureKernel(RKM._nuts_segment_cpp_spec(segment(rule); NamedTuple{ENTRY}(exemplar)...); have=ENTRY,
        want=:result)
    graph = MethodGraph(Quantity[Quantity(n) for n in (DRAWN_ENTRY..., :variates, :segment)])
    body = RKM.ResolvedSequence(RKM.ResolvedCall((:variates,), nuts_variates_kernel(), VARIATE_ENTRY),
        RKM.ResolvedCall((:segment,), entry, ENTRY))
    RKM.ResolvedMethod(graph, DRAWN_ENTRY, (:segment,), body), drawn_inputs(exemplar)
end
drawn_expected(rule, a) = native(segment(rule),
    NamedTuple{ENTRY}(merge(a, (; variates=nuts_variates(map(n -> a[n], VARIATE_ENTRY)...)))))

function drawn_host_source(cases, expected; refusals=())
    decl, body = String[], IOBuffer()
    for (k, (args, out)) in enumerate(zip(cases, expected))
        println(body, "static void drawn_$k(void) {\n  drawn_segment_inputs in;\n  drawn_segment_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", args[n]), DRAWN_ENTRY)
        foreach(n -> buffers!(body, decl, "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "  int status = drawn_segment(&in, &out);\n  printf(\"drawn $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k drawn.$n", "out.rk_result.rk_$n", out[n]), keys(out))
        println(body, "}")
    end
    for (k, f) in enumerate(refusals)
        refusal!(body, decl, :drawn_segment, "refused", k, drawn_inputs(f.args), f.outputs)
    end
    calls = vcat(["drawn_$k" for k in eachindex(cases)], ["refused_$k" for k in eachindex(refusals)])
    host_program(decl, String(take!(body)), calls)
end

@testset "NUTS variates as a kernel" begin
    k = nuts_variates_kernel()
    @test k isa PureKernel && k.have == VARIATE_ENTRY && k.want === :result
    for c in VARIATE_CASES
        @test all(i -> isequal(invoke_kernel(k, c...)[i], nuts_variates(c...)[i]), 1:4)
    end
    for args in variate_failures(variate_args(VARIATE_CASES[1]))
        @test_throws ArgumentError invoke_kernel(k, args...)
    end
end

@testset "NUTS variates bound in a closed method: $rule" for rule in (:dynamichmc, :blackjax)
    p, proto = drawn_segment(rule)
    f = prepare(resolved_kernel(p, proto); want=:result)
    for a in drawn_cases()
        got, want = f(drawn_inputs(a)...), drawn_expected(rule, a)
        @test all(n -> isequal(got[n], want[n]), keys(want))
        # Continuing from the returned state at the next transition's number
        # repeats the one-call run.
        h = a.n_transitions ÷ 2
        s1 = f(drawn_inputs(merge(a, (; n_transitions=h)))...)
        s2 = f(drawn_inputs(merge(a, (; first_transition=a.first_transition + h, n_transitions=a.n_transitions - h,
            position=s1.position, logdensity=s1.logdensity, gradient=s1.gradient, step_size=s1.step_size,
            adaptation=s1.adaptation)))...)
        @test all(n -> isequal(cat(s1[n], s2[n]; dims=ndims(want[n])), want[n]), TRACE)
        @test all(n -> isequal(s2[n], want[n]), (:position, :logdensity, :gradient, :step_size, :adaptation))
    end
    @test_throws ArgumentError f(drawn_inputs(merge(drawn_cases()[2], (; first_transition=-1)))...)
end

@testset "NUTS variates bound in a closed method, compiled: $rule" for rule in (:dynamichmc, :blackjax)
    p, proto = drawn_segment(rule)
    source, header = cpp_source(p, proto; name=:drawn_segment), cpp_header(p, proto; name=:drawn_segment)
    all_cases = drawn_cases()
    expected = map(a -> drawn_expected(rule, a), all_cases)
    # A negative first transition (the generator's check) and a dimension that
    # is not the position's (the segment's) are status 1.
    a = all_cases[2]
    refusals = [(; args=merge(a, change), outputs=expected[2]) for change in
        ((; first_transition=-1), (; dimension=a.dimension + 1))]
    lines = output_lines(compile_and_run(source, header, drawn_host_source(all_cases, expected; refusals)))
    for (k, out) in enumerate(expected)
        @test lines[("drawn", "$k")] == "status 0"
        for n in keys(out)
            if out[n] isa NamedTuple
                foreach(f -> @test(parity(lines, k, "drawn.$n.$f", out[n][f])), keys(out[n]))
            elseif n === :acceptance_rates
                # A rate is exp of an energy error, and a rounding difference
                # in that error moves the rate by as much relative: case 2's
                # third rate is exp(-204.5), where native and C differ by
                # 1.1e-12. So a rate's tolerance grows with |log rate|.
                words = split(lines[("$k", "drawn.$n")])
                @test parse(Int, words[1]) == length(out[n]) && length(words) == 1 + length(out[n])
                @test all(zip(parse_float.(words[2:end]), out[n])) do (got, want)
                    isequal(got, want) || abs(got - want) <= PARITY_RTOL * max(1, abs(log(want))) * want
                end
            else
                @test parity(lines, k, "drawn.$n", out[n])
            end
        end
    end
    for k in eachindex(refusals)
        @test lines[("refused", "$k")] == "status 1 unchanged 1"
    end
end

# ---------------------------------------------------------------- the low-rank metric

# A diagonal plus a few directions, M⁻¹ = D^½ (I + U (S - 1) Uᵀ) D^½, in the
# segment and both searches: against a dense metric with the same M⁻¹ and the
# same momentum map, to rounding; with every column unused, equal to the
# diagonal metric bit for bit; compiled; bound in a closed method; in JAX.
lowrank_segment(rule) = nuts_segment_method(; value_and_gradient=TARGET, rule, metric=:lowrank)
lowrank_search(rule) = nuts_step_size_search_method(; value_and_gradient=TARGET, rule, metric=:lowrank)
const LOWRANK = (:metric_directions, :metric_variances)
after_inverse_mass(entry) = (i = findfirst(==(:inverse_mass), entry); (entry[1:i]..., LOWRANK..., entry[i+1:end]...))
const LOWRANK_ENTRY = after_inverse_mass(ENTRY)

# `k` columns: the first `used` (at most d) orthonormal, with variances spread
# over a factor of about 7 either way, the others zero with variance 1.
function with_directions(rng, args, k; used=k)
    d = length(args.position)
    used = min(used, d, k)
    U, S = zeros(d, k), ones(k)
    if used > 0
        U[:, 1:used] = Matrix(qr(randn(rng, d, used)).Q)[:, 1:used]
        S[1:used] = exp.(4 .* (rand(rng, used) .- 0.5))
    end
    merge(args, (; metric_directions=U, metric_variances=S))
end
lowrank_cases(k; used=k) = (rng = Xoshiro(20261211); [with_directions(rng, a, k; used) for a in cases()])

# The dense inverse mass with the same M⁻¹, its action, and the momentum map
# both metrics use.
function dense_inverse(a)
    r, U, S = sqrt.(a.inverse_mass), a.metric_directions, a.metric_variances
    A = r .* (I + U * Diagonal(S .- 1) * U') .* r'
    (A + A') / 2
end
dense_velocity(a) = (A = dense_inverse(a); p -> A * p)
lowrank_momentum(a) = z -> (z .+ a.metric_directions * ((1 ./ sqrt.(a.metric_variances) .- 1) .*
    (a.metric_directions' * z))) ./ sqrt.(a.inverse_mass)
dense_single(rule) = reactive_nuts_method(; value_and_gradient=TARGET, rule, metric=:dense,
    randomness=nuts_randomness(:injected_graph))
dense_reference(rule, a) = reference(rule, a; m=dense_single(rule), inverse_mass=dense_inverse(a),
    momentum=lowrank_momentum(a))

# Equal to rounding: floats within a relative 1e-9 or an absolute 1e-12, NaN
# equal to NaN; counts and flags exactly.
rounding_equal(got::AbstractArray{<:AbstractFloat}, want) =
    size(got) == size(want) && all(isapprox.(got, want; rtol=1e-9, atol=1e-12, nans=true))
rounding_equal(got::AbstractFloat, want) = isapprox(got, want; rtol=1e-9, atol=1e-12, nans=true)
rounding_equal(got::NamedTuple, want::NamedTuple) =
    keys(got) == keys(want) && all(k -> rounding_equal(got[k], want[k]), keys(want))
rounding_equal(got, want) = isequal(got, want)

@testset "NUTS segment, low-rank metric, native: $rule" for rule in (:dynamichmc, :blackjax)
    m, diagonal = lowrank_segment(rule), segment(rule)
    # The low-rank method takes two more inputs, after the diagonal part, and
    # has the same workspace. A value the compiler names itself is numbered by
    # where its call stands, so those names differ between the two texts.
    named(entry) = filter(n -> !startswith(String(n), "#"), entry)
    # The workspace is every source of the method; what a resolve does not
    # take at entry is its scratch.
    workspace(x) = Tuple(q.name for q in x.graph.quantities if q.kernel === nothing)
    scratch(x) = filter(n -> n ∉ nuts_segment_inputs(x), workspace(x))
    @test nuts_segment_inputs(m) == after_inverse_mass(nuts_segment_inputs(diagonal))
    @test named(scratch(m)) == named(scratch(diagonal))
    @test length(scratch(m)) == length(scratch(diagonal))
    # The phase point takes its velocity from the low-rank metric.
    @test :lowrank_metric in dependencies(m.graph, :velocity)
    kernel = nuts_segment_kernel(m; lowrank_cases(3)[end]...)
    @test kernel.have == LOWRANK_ENTRY
    @test nuts_segment_kernel(m; cached=false, lowrank_cases(3)[end]...).have ==
        filter(n -> !(n in (:logdensity, :gradient)), LOWRANK_ENTRY)
    entry = (a) -> invoke_kernel(kernel, map(n -> a[n], LOWRANK_ENTRY)...)
    for k in (1, 3), a in lowrank_cases(k)
        got = native(m, a)
        @test keys(got) == nuts_segment_outputs(m)
        # The dense metric with the same M⁻¹ and momentum: the same draws,
        # acceptance, depths, gradient counts and divergences, to rounding.
        want = dense_reference(rule, a)
        @test all(n -> rounding_equal(got[n], want[n]), keys(want))
        # Two calls from the returned state continue exactly.
        first_args, rest = halves(a)
        s1 = native(m, first_args)
        s2 = native(m, rest(s1))
        @test all(n -> isequal(cat(s1[n], s2[n]; dims=ndims(got[n])), got[n]), TRACE)
        # The portable entry, run natively.
        e = entry(a)
        @test all(n -> isequal(e[n], got[n]), keys(got))
    end
    # Every column unused, and no columns at all: the diagonal segment bit for bit.
    for k in (0, 1, 3), (a, b) in zip(cases(), lowrank_cases(k; used=0))
        want = native(diagonal, a)
        got, e = native(m, b), entry(b)
        @test all(n -> isequal(got[n], want[n]) && isequal(e[n], want[n]), keys(want))
    end
    # `keep_velocities`: the waiting runs keep the velocities at their ends.
    # A caller sees the same segment: the same arguments of its kernel, the
    # same outputs and state to continue from, and the same results to
    # rounding. Only the workspace that `nuts_segment_prototypes` makes
    # differs: it has the velocities at the two ends of the four runs of the
    # text. Those of the runs that wait are arrays that the method fills one
    # height at a time, so a resolve takes them at entry.
    keeping(metric) = nuts_segment_method(; value_and_gradient=TARGET, rule, metric, keep_velocities=true)
    if rule === :blackjax
        @test_throws ArgumentError keeping(:lowrank)
    else
        kept = keeping(:lowrank)
        velocities = Tuple(Symbol(run, :_v_, at) for run in (:path, :pending, :half, :waiting), at in (:first, :last))
        @test nuts_segment_outputs(kept) == nuts_segment_outputs(m)
        @test nuts_segment_kernel(kept; lowrank_cases(3)[end]...).have == LOWRANK_ENTRY
        @test isdisjoint(velocities, workspace(m))
        @test issubset(named(workspace(m)), named(workspace(kept)))
        @test Set(setdiff(named(workspace(kept)), named(workspace(m)))) == Set(velocities)
        @test Tuple(setdiff(nuts_segment_inputs(kept), nuts_segment_inputs(m))) == (:pending_v_first, :pending_v_last)
        for a in lowrank_cases(3)
            got, want = native(kept, a), native(m, a)
            @test keys(got) == keys(want) && all(n -> rounding_equal(got[n], want[n]), keys(want))
            # One form continues from the state the other returned.
            first_args, rest = halves(a)
            for (one, other) in ((kept, m), (m, kept))
                s1 = native(one, first_args)
                s2 = native(other, rest(s1))
                @test all(n -> rounding_equal(cat(s1[n], s2[n]; dims=ndims(want[n])), want[n]), TRACE)
            end
        end
        # The default is the form without them, and says so when asked.
        @test nuts_segment_inputs(nuts_segment_method(; value_and_gradient=TARGET, rule, metric=:lowrank,
            keep_velocities=false)) == nuts_segment_inputs(m)
    end
    # With a diagonal metric there is nothing to save.
    @test_throws ArgumentError keeping(:diagonal)
    # Arguments a metric does not take, and shapes that do not fit.
    a = lowrank_cases(2)[end]
    d = length(a.position)
    @test_throws ArgumentError nuts_segment_method(; value_and_gradient=TARGET, metric=:dense)
    @test_throws ArgumentError nuts_segment_prototypes(diagonal; a...)
    @test_throws ArgumentError nuts_segment_prototypes(m; a..., metric_directions=nothing)
    @test_throws DimensionMismatch nuts_segment_prototypes(m; a..., metric_variances=ones(3))
    @test_throws DimensionMismatch nuts_segment_prototypes(m; a..., metric_directions=zeros(d + 1, 2))
    @test_throws ArgumentError nuts_segment_prototypes(m; a..., metric_variances=[1.0, 0.0])
    @test_throws DimensionMismatch entry(merge(a, (; metric_variances=ones(3))))
    @test_throws DimensionMismatch entry(merge(a, (; metric_directions=zeros(d + 1, 2))))
end

@testset "NUTS segment, low-rank metric, compiled: $rule" for rule in (:dynamichmc, :blackjax)
    m = lowrank_segment(rule)
    all_cases = lowrank_cases(3)
    expected = map(a -> native(m, a), all_cases)
    exemplar = with_directions(Xoshiro(1), case(Xoshiro(1), 2, 3, 4), 2)
    source = nuts_segment_cpp_source(m; exemplar...)
    header = nuts_segment_cpp_header(m; exemplar...)
    # Neither the dimension nor the number of directions changes the bytes.
    @test source == nuts_segment_cpp_source(m; with_directions(Xoshiro(2), case(Xoshiro(2), 6, 9, 3), 5)...)
    a = all_cases[end]
    broken = [(; args=merge(a, change), outputs=expected[end], spare=Dict{Symbol,Int}(), status=1,
        exception=DimensionMismatch)
        for change in ((; metric_variances=ones(4)), (; metric_directions=zeros(length(a.position) + 1, 3)))]
    lines = output_lines(compile_and_run(source, header,
        host_source(:nuts_segment, all_cases, expected; failures=broken, entry=LOWRANK_ENTRY)))
    segment_parity(lines, all_cases, expected)
    for k in eachindex(broken)
        @test lines[("failure", "$k")] == "status 1 unchanged 1"
    end
end

# Both searches: against their Julia references with the dense metric's action
# and the low-rank momentum, and with every column unused, the diagonal search
# bit for bit.
const LOWRANK_SEARCHES = (
    (rule=:dynamichmc, diagonal=search_method, cases=search_cases, entry=after_inverse_mass(SEARCH_ENTRY),
     reference=(a; kw...) -> search_reference(a; kw...)),
    (rule=:prewarmuphmc, diagonal=first_step_method, cases=first_step_cases,
     entry=after_inverse_mass(FIRST_STEP_ENTRY), reference=(a; kw...) -> first(first_step_reference(a; kw...))))

@testset "NUTS step-size search, low-rank metric, native: $(s.rule)" for s in LOWRANK_SEARCHES
    m, diagonal = lowrank_search(s.rule), s.diagonal()
    @test nuts_step_size_search_inputs(m) == s.entry
    @test nuts_step_size_search_locals(m) == nuts_step_size_search_locals(diagonal)
    rng = Xoshiro(20261212)
    all_cases = s.cases()
    kernel = nuts_step_size_search_kernel(m; with_directions(rng, all_cases[1], 2)...)
    @test kernel.have == s.entry
    for a in all_cases, k in (1, 3)
        b = with_directions(rng, a, k)
        got = search_native(m, b)
        want = s.reference(b; velocity=dense_velocity(b), momentum=lowrank_momentum(b))
        @test got.step_size == want.step_size && got.crossed == want.crossed &&
            got.search_iterations == want.search_iterations
        @test rounding_equal(got.adaptation, want.adaptation)
        e = invoke_kernel(kernel, map(n -> b[n], s.entry)...)
        @test all(n -> isequal(e[n], got[n]), keys(got))
        z = with_directions(rng, a, k; used=0)
        want = search_native(diagonal, a)
        unused = search_native(m, z)
        @test isequal(unused, want)
    end
    b = with_directions(rng, all_cases[2], 2)
    @test_throws ArgumentError nuts_step_size_search_method(; value_and_gradient=TARGET, metric=:dense)
    @test_throws ArgumentError nuts_step_size_search_prototypes(diagonal; b...)
    @test_throws DimensionMismatch invoke_kernel(kernel, map(n -> merge(b, (; metric_variances=ones(3)))[n], s.entry)...)
end

@testset "NUTS step-size search, low-rank metric, compiled: $(s.rule)" for s in LOWRANK_SEARCHES
    m = lowrank_search(s.rule)
    rng = Xoshiro(20261213)
    all_cases = [with_directions(rng, a, 3) for a in s.cases()]
    expected = map(a -> search_native(m, a), all_cases)
    name = Symbol(:lowrank_search_, s.rule)
    source = nuts_step_size_search_cpp_source(m; name, all_cases[1]...)
    header = nuts_step_size_search_cpp_header(m; name, all_cases[1]...)
    @test source == nuts_step_size_search_cpp_source(m; name, all_cases[end]...)
    broken = [(; args=merge(all_cases[2], (; metric_variances=ones(4))))]
    check_compiled_search(source, header, all_cases, expected, broken; name, entry=s.entry)
end

# The low-rank segment bound in a closed method, as PreWarmupHMC's entries bind
# it: run natively, lowered, compiled, and emitted to JAX, where with every
# column unused it equals the diagonal segment bit for bit.
module BoundLowRank
using ReactiveKernelMethods: @kernel
@kernel advance!(s; variates, logdensity, gradient, inverse_mass, metric_directions, metric_variances, adaptation,
        control, n_transitions, max_depth, divergence_threshold) = begin
    seg = segment(variates, s.position, logdensity, gradient, s.step, inverse_mass, metric_directions,
        metric_variances, adaptation, control, n_transitions, max_depth, divergence_threshold)
    s.position = seg[8]
    s.step = seg[11]
    s.rates = seg[4]
    s.trace = seg[1]
    return seg
end
end
const LOWRANK_BOUND_KEYWORDS = after_inverse_mass(BOUND_KEYWORDS)
lowrank_bound_cases(k; used=k) = (rng = Xoshiro(20261214); [with_directions(rng, a, k; used) for a in bound_cases()])

function bound_lowrank(rule, a; outputs=(:position, :step, :rates, :trace))
    m = lowrank_segment(rule)
    kernel = nuts_segment_kernel(m; a...)
    seg = invoke_kernel(kernel, map(n -> a[n], LOWRANK_ENTRY)...)
    compile_state_transition(BoundSegment.chain, BoundLowRank.advance!, bound_inputs(a, LOWRANK_BOUND_KEYWORDS);
        bindings=(; segment=kernel), hints=(; seg), outputs)
end

@testset "NUTS segment, low-rank metric, bound in a closed method: $rule" for rule in (:dynamichmc, :blackjax)
    m = lowrank_segment(rule)
    all_cases = lowrank_bound_cases(3)
    t = bound_lowrank(rule, all_cases[3])
    got = transition!(prepare_julia(t))
    want = bound_expected(native(m, all_cases[3]))
    @test all(n -> isequal(got[n], want[n]), keys(want))
    lowered = prepare(resolved_kernel(t.program, t.prototypes); want=:result)
    for a in all_cases
        got, want = lowered(bound_args(t, a, LOWRANK_BOUND_KEYWORDS)...), bound_expected(native(m, a))
        @test all(n -> isequal(got[n], want[n]), keys(want))
    end
    a = all_cases[2]
    @test_throws DimensionMismatch lowered(bound_args(t, merge(a, (; metric_variances=ones(4))),
        LOWRANK_BOUND_KEYWORDS)...)
end

# Write matrices by row and keep the field order of each record. JAX
# represents a Julia NamedTuple by its tuple of values.
jsonable(x::AbstractMatrix) = [jsonable(collect(x[i, :])) for i in axes(x, 1)]
jsonable(x::AbstractVector) = map(jsonable, x)
jsonable(x::Tuple) = map(jsonable, x)
jsonable(x::NamedTuple) = map(jsonable, x)
jsonable(x) = x

@testset "NUTS segment, low-rank metric, bound in a closed method, JAX: $rule" for rule in (:dynamichmc, :blackjax)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the low-rank segment in JAX"
    else
        m = lowrank_segment(rule)
        # Depth limits of at least 1, so every expected value is finite.
        all_cases = filter(a -> a.max_depth > 0, lowrank_bound_cases(3))
        unused = filter(a -> a.max_depth > 0, lowrank_bound_cases(3; used=0))
        lowrank = bound_lowrank(rule, all_cases[1]; outputs=(:seg,))
        diagonal = bound_segment(rule, NamedTuple{ENTRY}(all_cases[1]); outputs=(:seg,))
        data = (:n_transitions, :max_depth)
        mktempdir() do dir
            write(joinpath(dir, "bound_lowrank.py"), jax_source(lowrank; data))
            write(joinpath(dir, "bound_diagonal.py"), jax_source(diagonal; data))
            named(t, a, keywords) = Dict(String(n) => jsonable(v) for (n, v) in
                zip(t.program.inputs, bound_args(t, a, keywords)))
            values = Dict(
                "data" => collect(String.(data)),
                "cases" => [Dict("inputs" => named(lowrank, a, LOWRANK_BOUND_KEYWORDS),
                    "expected" => jsonable((; seg=native(m, a)))) for a in all_cases],
                "unused" => [Dict("lowrank" => named(lowrank, a, LOWRANK_BOUND_KEYWORDS),
                    "diagonal" => named(diagonal, a, BOUND_KEYWORDS)) for a in unused])
            write(joinpath(dir, "values.json"), JSON.json(values))
            command = `$python $(joinpath(@__DIR__, "nuts_lowrank.py")) $dir`
            @test success(pipeline(command; stdout, stderr))
        end
    end
end

@testset "NUTS step-size search, low-rank metric, JAX: $(s.rule)" for s in LOWRANK_SEARCHES
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the low-rank search in JAX"
    else
        # Direct JAX emission needs the target's concrete input types.
        # The closed segment above gets them from its enclosing call.
        target = PureKernel(portable_gaussian; have=(:position, :control), want=(:logdensity, :gradient),
            types=(; position=Vector{Float64}, control=Vector{Float64}))
        lowrank = nuts_step_size_search_method(; value_and_gradient=target, rule=s.rule, metric=:lowrank)
        diagonal = nuts_step_size_search_method(; value_and_gradient=target, rule=s.rule)
        rng = Xoshiro(20261215)
        cases = s.cases()[[2, 5]]
        active = [with_directions(rng, a, 3) for a in cases]
        unused = [with_directions(rng, a, 3; used=0) for a in cases]
        mktempdir() do dir
            for (method, name, args) in ((lowrank, "bound_lowrank", first(active)),
                                         (diagonal, "bound_diagonal", first(cases)))
                program = resolve_method(method; valid=nuts_step_size_search_inputs(method),
                    outputs=nuts_step_size_search_outputs(method), locals=nuts_step_size_search_locals(method))
                prototypes = nuts_step_size_search_prototypes(method; args...)
                write(joinpath(dir, "$name.py"), jax_source(program; prototypes))
            end
            values = Dict(
                "data" => String[],
                "cases" => [Dict("inputs" => jsonable(a), "expected" => jsonable(search_native(lowrank, a)))
                    for a in active],
                "unused" => [Dict("lowrank" => jsonable(a), "diagonal" => jsonable(b)) for (a, b) in zip(unused, cases)])
            write(joinpath(dir, "values.json"), JSON.json(values))
            command = `$python $(joinpath(@__DIR__, "nuts_lowrank.py")) $dir`
            @test success(pipeline(command; stdout, stderr))
        end
    end
end
end
