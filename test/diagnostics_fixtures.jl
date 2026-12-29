# What test/diagnostics.jl and test/diagnostics_wasm.jl both read, so that each target is held to the same numbers on
# the same cases: the recorded values and their tolerances, the cases that an emitted program runs, the C11 host that
# runs them and prints every output, the checks of what it printed, and the entries that both C++ and wasm32 run.
# Each of the two files includes this one in its own module. It holds no test set.
using Test
using ReactiveKernelMethods
using ReactiveKernelsCpp
using ReactiveKernelMethods: ess_rhat_point             # not exported
import ReactiveKernels
using ReactiveKernels: @kernel, prepare

include("portable_c_host.jl")
include("diagnostics_reference.jl")
include("diagnostics_reference_values.jl")
include("diagnostics_reference_values_more.jl")
include("psis_reference.jl")
include("psis_ties_reference.jl")

# The fixtures' tolerances. ESS and R-hat: a NaN or an infinity must be itself; else 1e-9, relative to the larger of
# 1 and the value. PSIS: 1e-12 on the Pareto shape and on every log weight.
# `distance` is 0 for the same NaN or infinity, infinite for a NaN or an infinity against anything else.
distance(got, want) = isequal(got, want) ? 0.0 :
    isfinite(got) && isfinite(want) ? abs(got - want) / max(1.0, abs(want)) : Inf
# The library's values as this package is held to them: every case, with the draws that `reference_draws` makes.
#   bulk, tail            both ESS with every lag summed, this package's default
#   bulk_250, tail_250    the library's own default, lags to 250 at most
#   basic                 the ESS of the values, each chain cut in two, lags to 250 at most
#   basic_whole           the same on the chains as given, every lag summed
# Two answers are not the library's. `still` is four chains of sixty copies of 0.3, whose mean is not exact, and the
# library's last two numbers for it come from that rounding (`STILL_IN_THE_LIBRARY` in diagnostics.jl, 8.66 and 4.15
# on the processor that recorded them). The package asks whether the values change before any arithmetic and gives
# NaN. The other is the upper tail where the 95% quantile of all draws is one of them: `DIAGNOSTICS_TAIL_AT_A_DRAW`,
# in a test set of its own in diagnostics.jl. No case of this table has it: its one case with such a total,
# `tail at a draw` with 81 draws, is one where Julia's `quantile` gives the draw, and there the two agree.
# `DIAGNOSTICS_LONG_CHAIN`, of the second record, has the same seven numbers for one chain of 2000 draws: the sum on
# one chain as given with lags beyond 250, which is the call of MCLMC's third stage.
const DIAGNOSTICS_ALL = map(vcat(DIAGNOSTICS_LIBRARY, DIAGNOSTICS_LONG_CHAIN)) do case
    coordinates = map(case.coordinates) do c
        still = c.kind === :still
        (; c.kind, c.seed, bulk=c.bulk_all, tail=c.tail_all, c.rhat, bulk_250=c.bulk, tail_250=c.tail,
            basic=still ? NaN : c.basic, basic_whole=still ? NaN : c.basic_whole)
    end
    (; case.name, case.chains, case.draws, coordinates)
end
# The cases that the emitted programs and the method run: every one of at most 257 draws a chain. `slow`, four
# chains of 2000 draws, and `one long chain` are held natively. JAX compiles a program for one shape of its
# arguments, so every case would
# run in the shape of that one, and its sums are the text that the other cases run.
const DIAGNOSTICS_HELD = filter(case -> case.draws <= 257, DIAGNOSTICS_ALL)

psis_held(lw, k, ref; tolerance=1e-12) =
    abs(k - ref.k) <= tolerance && maximum(abs.(lw[1:length(ref.lw)] .- ref.lw)) <= tolerance
const PSIS_RECORDED = [PSIS_REFERENCE; [PSIS_TIES_REFERENCE]]
# Two draws share the largest ratio, a zero, with the two signs: `0.0` at draw 7 and `-0.0` at draw 41. No library
# records such a case, so it holds each target to Julia, where the two are equal ratios and the earlier draw has the
# smaller weight. An order that puts `-0.0` first gives that weight to draw 41. The ratios are exact as `Float32`.
const PSIS_SIGNED_ZEROS = let lr = [-0.5 - 0.125 * i for i in 1:60]
    lr[7], lr[41] = 0.0, -0.0
    lw, k = psis_log_weights(lr, 60)
    (; name="n60_signed_zeros", k, lr, lw)
end
# numpy's min (NaN if any is) and nanmax over the coordinates, as `worst_ess_rhat` reports them
lowest(x) = any(isnan, x) ? NaN : minimum(x)
highest(x) = all(isnan, x) ? NaN : maximum(filter(!isnan, x))

# The draws of several coordinates (`rows`, each `m` chains of `n` draws, chain by chain) as `worst_ess_rhat` takes
# them: `chains` chains of `capacity` columns, of which the second does not count. That chain and the room past
# the draws are NaN: reading either would make `finite` false.
function saved_draws(rows, m, n; capacity=n + 3, chains=m + 1)
    counted = fill(false, chains)
    counted[[1; 3:chains][1:m]] .= true
    draws = fill(NaN, length(rows), capacity * chains)
    for (k, c) in enumerate(findall(counted)), (j, v) in enumerate(rows)
        draws[j, (c-1)*capacity+1:(c-1)*capacity+n] .= view(v, (k-1)*n+1:k*n)
    end
    (; draws, counted, n)
end

# PSIS as a kernel, for emission: the package has the function, which a caller's own kernel calls.
@kernel psis_point(lr, n) = begin
    log_weights, shape = psis_log_weights(lr, n)
end

const ESS_HAVE = (:draws, :counted, :n)
const ESS_WANT = (:ess_bulk, :ess_tail, :rhat, :finite)
const ESS_TYPES = (; draws=Matrix{Float64}, counted=Vector{Bool}, n=Int64)
const PSIS_HAVE = (:lr, :n)
const PSIS_WANT = (:log_weights, :shape)
const PSIS_TYPES = (; lr=Vector{Float64}, n=Int64)
const ESS_NATIVE = prepare(ess_rhat_point; want=ESS_WANT)
const PSIS_NATIVE = prepare(psis_point; want=PSIS_WANT)

# What the emitted programs are run on: `inputs` in the kernel's order, and the recorded values. For the ESS point
# every reference case, then each of its coordinates alone, and last one case with a value that is not finite.
function ess_cases(; shape...)
    cases = []
    for case in DIAGNOSTICS_HELD
        m, n, coordinates = case.chains, case.draws, case.coordinates
        V = [reference_draws(c.kind, m, n, c.seed) for c in coordinates]
        push!(cases, (; inputs=saved_draws(V, m, n; shape...), want=(lowest([c.bulk for c in coordinates]),
            lowest([c.tail for c in coordinates]), highest([c.rhat for c in coordinates]), true)))
        for (v, c) in zip(V, coordinates)
            push!(cases, (; inputs=saved_draws([v], m, n; shape...), want=(c.bulk, c.tail, c.rhat, true)))
        end
    end
    case = first(DIAGNOSTICS_HELD)
    V = [reference_draws(c.kind, case.chains, case.draws, c.seed) for c in case.coordinates]
    broken = saved_draws(V, case.chains, case.draws; shape...)
    broken.draws[2, 7] = Inf
    before = first(case.coordinates)
    push!(cases, (; inputs=broken, want=(before.bulk, before.tail, before.rhat, false)))
    cases
end
# `padded`: the length of `lr`, the draws included.
psis_cases(padded=n -> n + 5) =
    [(; inputs=(; lr=[ref.lr; zeros(padded(length(ref.lr)) - length(ref.lr))], n=length(ref.lr)), ref)
     for ref in [PSIS_RECORDED; [PSIS_SIGNED_ZEROS]]]

# JAX compiles a program for each shape of its arguments, and a method is for the sizes of its examples. These are
# the cases in the largest case's shape: more room past the draws, more chains that do not count, and the last
# coordinate again.
function ess_cases_of_one_shape()
    cases = ess_cases(; capacity=maximum(c.draws for c in DIAGNOSTICS_HELD) + 3,
        chains=maximum(c.chains for c in DIAGNOSTICS_HELD) + 1)
    widest = maximum(size(c.inputs.draws, 1) for c in cases)
    widened(draws) = draws[[axes(draws, 1); fill(size(draws, 1), widest - size(draws, 1))], :]
    [merge(c, (; inputs=merge(c.inputs, (; draws=widened(c.inputs.draws))))) for c in cases]
end
const ESS_SHAPED = ess_cases_of_one_shape()

# The method for that shape and an element type of the draws, built by the first test that needs it. If building
# it fails, each of those tests fails with the error, and the tests of the functions and of the kernel still run.
const LOOKS = Dict{DataType,Any}()
function look(T=Float64)
    get!(LOOKS, T) do
        example = first(ESS_SHAPED).inputs
        ess_rhat_method(; draws=T.(example.draws), counted=example.counted)
    end
end

# A target that does not translate a kernel today refuses it when its source is asked for, with ReactiveKernels'
# emission error. Such a pair of kernel and target is listed in `NOT_TRANSLATED` of the file that runs the target,
# with the row that tracks it, and the values are then not held; any other refusal fails. None is known for
# ReactiveKernels 0.2.258, the first that translates the `sortperm` of `prefix_sortperm` to JAX.
const REFUSED = Dict{Tuple{Symbol,Symbol},String}()
function emitted(emit, kernel, target)
    try
        emit()
    catch err
        err isa Union{ReactiveKernels.JAXEmissionError,ReactiveKernels.CppEmissionError} || rethrow()
        REFUSED[(kernel, target)] = sprint(showerror, err)
        @error "$target does not translate $kernel" exception = (err, catch_backtrace())
        nothing
    end
end

# The lines an emitted program printed, `k name values...` for output `name` of case `k` (portable_c_host.jl).
number(lines, k, name) = parse_float(only(split(lines[("$k", "$name")])))
function numbers(lines, k, name)
    words = split(lines[("$k", "$name")])
    parse(Int, words[1]) == length(words) - 1 ||
        error("case $k $name: $(words[1]) values announced, $(length(words) - 1) printed")
    parse_float.(words[2:end])
end
# `tolerance`: 1e-9 and 1e-12 as above unless given. `report` names a program whose largest distances are logged.
function hold_ess(lines, cases; tolerance=1e-9, report=nothing)
    worst = zeros(3)
    for (k, c) in enumerate(cases)
        apart = collect(distance.(number.(Ref(lines), k, ESS_WANT[1:3]), c.want[1:3]))
        worst .= max.(worst, apart)
        @test all(apart .<= tolerance)
        @test strip(lines[("$k", "finite")]) == (c.want[4] ? "1" : "0")
    end
    report === nothing ||
        @info "$report: largest distance over $(length(cases)) cases" ess_bulk = worst[1] ess_tail = worst[2] rhat = worst[3]
end
function hold_psis(lines, cases; tolerance=1e-12, report=nothing)
    worst = [0.0, 0.0]
    for (k, c) in enumerate(cases)
        lw, n = numbers(lines, k, :log_weights), c.inputs.n
        shape = number(lines, k, :shape)
        @test length(lw) == length(c.inputs.lr)
        @test psis_held(lw, shape, c.ref; tolerance)
        @test all(==(-Inf), lw[n+1:end])
        length(lw) >= n && (worst .= max.(worst, [abs(shape - c.ref.k), maximum(abs.(lw[1:n] .- c.ref.lw))]))
    end
    report === nothing ||
        @info "$report: largest distance over $(length(cases)) cases" shape = worst[1] log_weights = worst[2]
end

# One C11 program for the cases of one portable entry: each case's status, then its outputs. `record` is where the
# entry puts them: a kernel's are fields of `out`, a method's of its one result, `out.rk_result`.
function host_source(name, cases, outputs; record="out")
    decl, body = String[], IOBuffer()
    for (k, (c, out)) in enumerate(zip(cases, outputs))
        println(body, "static void case_$k(void) {\n  $(name)_inputs in;\n  $(name)_outputs out;")
        println(body, "  memset(&in, 0, sizeof(in));\n  memset(&out, 0, sizeof(out));")
        foreach(n -> assign!(body, decl, "in.rk_$n", c.inputs[n]), keys(c.inputs))
        foreach(n -> buffers!(body, decl, "$record.rk_$n", out[n]), keys(out))
        println(body, "  int status = $name(&in, &out);\n  printf(\"case $k status %d\\n\", status);")
        foreach(n -> emit_print(body, "$k $n", "$record.rk_$n", out[n]), keys(out))
        println(body, "}")
    end
    host_program(decl, String(take!(body)), ["case_$k" for k in eachindex(cases)])
end

# The portable entries, through ReactiveKernels' record interface: the two kernels, and the method. The method's
# C++ takes arrays of any size, so it runs on the kernel's cases, which have their own shapes. Their native
# outputs size the host's buffers.
function kernel_code(kernel, name, have, want, types)
    options = (; have, want, types, name, runtime=:portable)
    (; source=cpp_source(kernel; options...), header=cpp_header(kernel; options...))
end
method_code(name) = (; source=cpp_source(look(); name), header=cpp_header(look(); name))
const ENTRIES = (
    (; name=:ess_rhat_point, code=() -> kernel_code(ess_rhat_point, :ess_rhat_point, ESS_HAVE, ESS_WANT, ESS_TYPES),
       record="out", want=ESS_WANT, native=ESS_NATIVE, cases=ess_cases(), hold=hold_ess),
    (; name=:psis_point, code=() -> kernel_code(psis_point, :psis_point, PSIS_HAVE, PSIS_WANT, PSIS_TYPES),
       record="out", want=PSIS_WANT, native=PSIS_NATIVE, cases=psis_cases(), hold=hold_psis),
    (; name=:ess_rhat_method, code=() -> method_code(:ess_rhat_method),
       record="out.rk_result", want=ESS_WANT, native=ESS_NATIVE, cases=ess_cases(), hold=hold_ess))
native_outputs(e) = [NamedTuple{e.want}(Tuple(e.native(c.inputs...))) for c in e.cases]
portable(e, target) = emitted(e.code, e.name, target)
