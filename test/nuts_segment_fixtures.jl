# What test/nuts_segment.jl and test/nuts_segment_enzyme.jl both read, so that
# both targets are held to the same cases: the targets, the segment, its cases
# and their native run, the generated C11 host, and the check of the compiled
# lines. Each of the two files includes this one in its own module. It holds no
# test set.
using Test, Random
using LinearAlgebra: dot
using ReactiveKernelMethods
using ReactiveKernelsCpp
using ReactiveKernels: @kernel
include("portable_c_host.jl")
include("ad_target.jl")

include("portable_gaussian.jl")

# A target, how a case draws its `control`, and its closed-form value and
# gradient. The Student-t target's gradient is AD's (`ad_target.jl`).
const GAUSSIAN = (target=TARGET, control=(rng, d) -> 0.5 .+ rand(rng, d), value_and_gradient=gaussian)
const STUDENT = (target=AD_TARGET, control=student_control, value_and_gradient=student)

segment(rule; model=GAUSSIAN) = nuts_segment_method(; value_and_gradient=model.target, rule)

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
# An entry refuses a depth limit of 0. One generator draws all cases in turn, so those with that limit are
# drawn (`every_case`) and left out, and the others keep their numbers.
allowed(cases) = filter(a -> a.max_depth > 0, cases)
every_case(; model=GAUSSIAN) = (rng = Xoshiro(20261205);
    [case(rng, d, D, n; adapting, model) for (d, D, n, adapting) in CASES])
cases(; model=GAUSSIAN) = allowed(every_case(; model))

# The segment as a resolved program, run natively.
function native(m, args)
    inputs = nuts_segment_inputs(m)
    program = resolve_method(m; valid=inputs, outputs=nuts_segment_outputs(m))
    values = nuts_segment_prototypes(m; args...)
    NamedTuple{nuts_segment_outputs(m)}(run_resolved(program, map(n -> values[n], inputs)...))
end

halves(args) = (h = args.n_transitions ÷ 2; n = args.n_transitions;
    (merge(args, (; n_transitions=h, variates=map(x -> x[:, 1:h], args.variates))),
     s1 -> merge(args, (; n_transitions=n - h, variates=map(x -> x[:, h+1:n], args.variates),
        position=s1.position, logdensity=s1.logdensity, gradient=s1.gradient,
        step_size=s1.step_size, adaptation=s1.adaptation))))

const TRACE = (:positions, :gradients, :logdensities, :acceptance_rates, :depths, :gradient_counts, :divergences)
const ENTRY = (:variates, :position, :logdensity, :gradient, :step_size, :inverse_mass,
    :adaptation, :control, :n_transitions, :max_depth, :divergence_threshold)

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

# A drift can cancel nearly all of a coordinate. Rounding from earlier kicks
# (including fused multiply-adds in the AD gradient) survives that cancellation.
# For these short Student-t fixtures budget one Float64 epsilon per visited
# leapfrog in units of each marginal's scale, 1/sqrt(precision). Count only
# work through the draw, including leaves used to adapt the step size.
function student_position_atol(control, counts, field)
    steps = field === :positions ? transpose(cumsum(counts)) : sum(counts)
    eps(Float64) .* steps ./ sqrt.(control.precision)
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
