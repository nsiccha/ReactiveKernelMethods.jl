# Bulk and tail ESS, rank-normalized split R-hat (src/diagnostics.jl) and Pareto smoothing (src/psis.jl) against the
# recorded values of MCMCDiagnosticTools (diagnostics_reference_values.jl and diagnostics_reference_values_more.jl,
# on the draws of diagnostics_reference.jl)
# and arviz-stats (psis_reference.jl, and psis_ties_reference.jl for ratios with ties): natively, and as the JAX,
# portable C++ and wasm32 programs ReactiveKernels emits. The ESS is the library's with every lag summed
# (`DIAGNOSTICS_ALL`, below), and the emitted programs run the cases of at most 257 draws a chain
# (`DIAGNOSTICS_HELD`). Where arviz-stats gives another number for the same draws is a table of six causes
# (`ARVIZ_DIFFERS`). The method on the ESS and R-hat kernel
# (`ess_rhat_method`, src/diagnostics_method.jl) is held to the same values interpreted, as compiled Julia and as its
# own JAX, C++ and wasm32 programs. `Float32` values are held to this package's `Float64` result for the same
# values: natively, as C++, and as JAX with 64-bit mode. A JAX module emitted for `Float32` is held at a
# single-precision tolerance: the PSIS kernel's and the method's in a process without 64-bit mode, and the method's
# with that mode on too. Needs no model, and of Python only JAX.
#
# The emitted programs run where their tools are, and are skipped with a message where not:
#
#   JAX     RK_JAX_PYTHON, a Python with JAX (test/diagnostics.py runs the modules)
#   C++     a C++17 and a C11 compiler on PATH (portable_c_host.jl)
#   wasm32  RKM_ENZYME_PLUGIN and RKM_ISYSTEM, with the other variables of benchmark/c_emission/wasm_bundle.jl
module DiagnosticsTests
using Test
using ReactiveKernelMethods
# The parts and the kernel are not exported.
using ReactiveKernelMethods: prefix_sortperm, average_ranks, rank_normal_scores, normal_quantile, linear_quantile,
    values_change, chain_halves, chain_variances, chain_autocovariance, chain_autocovariances, psis_tail_length,
    generalized_pareto_fit, normalized_log_weights, ess_rhat_point
import ReactiveKernels
using ReactiveKernels: @kernel, prepare
using SpecialFunctions: erfcinv

include("portable_c_host.jl")
# This module's own method of the host helper's function: a `Float32` array is C's `float`.
ctype(::Type{Float32}) = "float"
include("diagnostics_reference.jl")
include("diagnostics_reference_values.jl")
include("diagnostics_reference_values_more.jl")
include("psis_reference.jl")
include("psis_ties_reference.jl")

const WASM_READY = isfile(get(ENV, "RKM_ENZYME_PLUGIN", "")) && !isempty(get(ENV, "RKM_ISYSTEM", ""))
WASM_READY && include(joinpath(pkgdir(ReactiveKernelMethods), "benchmark", "c_emission", "wasm_bundle.jl"))

# The public names, and the parts: documented, and reached as `ReactiveKernelMethods.<name>`.
const EXPORTED = (:effective_sample_size, :split_rhat, :coordinate_ess_rhat, :worst_ess_rhat, :psis_log_weights,
    :kish_effective_size, :ess_rhat_method)
const PARTS = (:prefix_sortperm, :average_ranks, :rank_normal_scores, :normal_quantile, :linear_quantile,
    :values_change, :chain_halves, :chain_variances, :chain_autocovariance, :chain_autocovariances,
    :psis_tail_length, :generalized_pareto_fit, :normalized_log_weights, :ess_rhat_point)
documented(name) = haskey(Base.Docs.meta(ReactiveKernelMethods), Base.Docs.Binding(ReactiveKernelMethods, name))

# Something a test makes that an error must not stop the file for: the error is logged, the result is `nothing`,
# and the test that asks for it fails or says so.
function attempted(make, what)
    try
        make()
    catch err
        @error "$what was not made" exception = (err, catch_backtrace())
        nothing
    end
end

# The fixtures' tolerances. ESS and R-hat: a NaN or an infinity must be itself; else 1e-9, relative to the larger of
# 1 and the value. PSIS: 1e-12 on the Pareto shape and on every log weight.
# `distance` is 0 for the same NaN or infinity, infinite for a NaN or an infinity against anything else.
distance(got, want) = isequal(got, want) ? 0.0 :
    isfinite(got) && isfinite(want) ? abs(got - want) / max(1.0, abs(want)) : Inf
held(got, want) = distance(got, want) <= 1e-9
# Two results, each a number, a tuple or an array, entry by entry within a tolerance.
near(a, b; tolerance=1e-9) = length(a) == length(b) && all(distance(x, y) <= tolerance for (x, y) in zip(a, b))
# The library's values as this package is held to them: every case, with the draws that `reference_draws` makes.
#   bulk, tail            both ESS with every lag summed, this package's default
#   bulk_250, tail_250    the library's own default, lags to 250 at most
#   basic                 the ESS of the values, each chain cut in two, lags to 250 at most
#   basic_whole           the same on the chains as given, every lag summed
# Two answers are not the library's. `still` is four chains of sixty copies of 0.3, whose mean is not exact, and the
# library's last two numbers for it come from that rounding (`STILL_IN_THE_LIBRARY`, 8.66 and 4.15 on the processor
# that recorded them). The package asks whether the values change before any arithmetic and gives NaN. The other
# is the upper tail where the 95% quantile of all draws is one of them: `DIAGNOSTICS_TAIL_AT_A_DRAW`, in a test set
# of its own below. No case of this table has it: its one case with such a total, `tail at a draw` with 81 draws,
# is one where Julia's `quantile` gives the draw, and there the two agree.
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
const STILL_IN_THE_LIBRARY =
    let c = only(only(case for case in DIAGNOSTICS_LIBRARY if case.name == "still").coordinates)
        (; c.basic, c.basic_whole)
    end
# The cases that the emitted programs and the method run: every one of at most 257 draws a chain. `slow`, four
# chains of 2000 draws, and `one long chain` are held natively. JAX compiles a program for one shape of its
# arguments, so every case would
# run in the shape of that one, and its sums are the text that the other cases run.
const DIAGNOSTICS_HELD = filter(case -> case.draws <= 257, DIAGNOSTICS_ALL)

# Where arviz-stats 1.3.3 gives another number than the library for the same draws, by cause: the case, the
# coordinate's seed and the pair of columns, the library's first. `basic` stands beside ArviZ's `mean` (its ESS of
# the values with each chain cut in two) and `basic_whole` beside its `identity` (the same on the chains as given).
# Every other pair of the two files agrees within the tolerance of `held`.
const ARVIZ_PAIRS = (:bulk => :bulk, :tail => :tail, :rhat => :rhat, :basic => :mean, :basic_whole => :identity)
const ARVIZ_DIFFERS = [
    # The library gives no number, and for `still` a number from rounding; ArviZ gives the number of draws.
    (cause="a coordinate that never changes", pairs=[(name, seed, column)
        for (name, seed) in (("constant", 801), ("still", 1701)) for column in (:bulk, :tail, :basic, :basic_whole)]),
    # The library wants more than 4 draws in a half; ArviZ wants 4 draws a chain and gives its largest result.
    (cause="fewer than ten draws a chain", pairs=[(name, seed, column)
        for (name, seed) in (("shortest", 601), ("shortest", 602), ("odd", 701)) for column in (:bulk, :tail, :basic)]),
    # ArviZ gives no R-hat for fewer than two chains; the library cuts the one chain in two.
    (cause="one chain", pairs=[("one chain", 501, :rhat), ("one chain", 502, :rhat)]),
    # The library's last lag is the length of a half less 4; ArviZ sums two lags further, one with halves of 5.
    (cause="the sum's last lag", pairs=[("one chain", 501, :bulk), ("one chain", 501, :basic),
        ("ten", 1401, :bulk), ("ten", 1401, :tail), ("ten", 1401, :basic),
        ("eleven", 1501, :basic), ("eleven", 1502, :basic), ("eleven", 1502, :basic_whole),
        ("eleven", 1501, :bulk), ("eleven", 1502, :bulk)]),          # the last two also by the odd number of draws
    # The library's default sums lags to 250 at most; ArviZ has no such number.
    (cause="the library's 250 lags", pairs=[("slow", 1201, :bulk), ("slow", 1202, :bulk), ("slow", 1202, :tail),
        ("slow", 1201, :basic), ("slow", 1202, :basic)]),
    # The library ranks all draws and then leaves the middle draw of a chain out; ArviZ leaves it out first.
    (cause="an odd number of draws a chain", pairs=[("autocorrelated", 201, :bulk), ("autocorrelated", 202, :bulk),
        ("autocorrelated", 201, :rhat), ("autocorrelated", 202, :rhat), ("tail at a draw", 1302, :bulk),
        ("tail at a draw", 1301, :rhat), ("tail at a draw", 1302, :rhat), ("odd", 701, :rhat),
        ("eleven", 1501, :rhat), ("eleven", 1502, :rhat)]),
]
psis_held(lw, k, ref; tolerance=1e-12) =
    abs(k - ref.k) <= tolerance && maximum(abs.(lw[1:length(ref.lw)] .- ref.lw)) <= tolerance
# A JAX module emitted for `Float32` computes in single precision. Its ESS, R-hat, log weights and Pareto shape are
# held to the `Float64` values at this distance.
const SINGLE_TOLERANCE = 1e-3
# The groups of draws with equal ratios. The case with ties is held draw by draw as the others are: the order is
# stable, so of equal ratios the earlier draw has the smaller weight, which is what its file records.
tie_groups(lr) = [findall(==(x), lr) for x in unique(lr) if count(==(x), lr) > 1]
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

# A matrix that hands out one entry at a time and counts the reads, as a host's view over a longer history.
struct LazyDraws <: AbstractMatrix{Float64}
    values::Matrix{Float64}
    reads::Matrix{Int}
end
Base.size(A::LazyDraws) = size(A.values)
Base.getindex(A::LazyDraws, i::Int, j::Int) = (A.reads[i, j] += 1; A.values[i, j])

# The ranks of scipy's `rankdata`, method "average", by counting.
function tied_ranks(v)
    r = zeros(length(v))
    for x in unique(v)
        at = findall(==(x), v)
        r[at] .= count(<(x), v) + (length(at) + 1) / 2
    end
    r
end

# PSIS as a kernel, for emission: the package has the function, which a caller's own kernel calls.
@kernel psis_point(lr, n) = begin
    log_weights, shape = psis_log_weights(lr, n)
end

# A state of a caller's own that holds the kernel, with this package's `@kernel`: its equations read the look's
# numbers, and an update that lets more draws count makes them stale. An error of the definition is kept for the
# test that uses it, so that the other tests run.
const HOLDER_ERROR = try
    @eval module Holder
    using ReactiveKernelMethods: @kernel, ess_rhat_point
    @kernel stream(draws, counted, n, target) = begin
        look = ess_rhat_point(draws, counted, n)
        bulk = look.ess_bulk + 0.0
        tail = look.ess_tail + 0.0
        rhat = look.rhat + 0.0
        finite = look.finite & true
        reached = (bulk >= target) & (tail >= target)
        # Fifty more draws of each chain count.
        extend!() = begin
            n += 50
        end
    end
    end
    nothing
catch err
    err
end

const ESS_HAVE = (:draws, :counted, :n)
const ESS_WANT = (:ess_bulk, :ess_tail, :rhat, :finite)
const ESS_TYPES = (; draws=Matrix{Float64}, counted=Vector{Bool}, n=Int64)
const PSIS_HAVE = (:lr, :n)
const PSIS_WANT = (:log_weights, :shape)
const PSIS_TYPES = (; lr=Vector{Float64}, n=Int64)
const ESS_TYPES_FLOAT32 = (; draws=Matrix{Float32}, counted=Vector{Bool}, n=Int64)
const PSIS_TYPES_FLOAT32 = (; lr=Vector{Float32}, n=Int64)
const ESS_NATIVE = prepare(ess_rhat_point; want=ESS_WANT)
const PSIS_NATIVE = prepare(psis_point; want=PSIS_WANT)

@testset "ESS, R-hat and PSIS: exported and documented" begin
    for name in EXPORTED
        @test Base.isexported(ReactiveKernelMethods, name) && documented(name)
    end
    for name in PARTS
        @test !Base.isexported(ReactiveKernelMethods, name) && documented(name)
    end
end

@testset "ESS and R-hat: the library's R-hat is numpyro's on the nine cases recorded for both" begin
    for (recorded, case) in zip(DIAGNOSTICS_REFERENCE, DIAGNOSTICS_LIBRARY)
        @test recorded.name == case.name
        @test all(held(c.rhat, r.rhat) for (r, c) in zip(recorded.coordinates, case.coordinates))
    end
end

@testset "ESS and R-hat: where arviz-stats gives another number than the library, by cause" begin
    arviz = Dict((case.name, c.seed) => c for case in DIAGNOSTICS_ARVIZ for c in case.coordinates)
    differing = [(case.name, c.seed, ours) for case in DIAGNOSTICS_LIBRARY for c in case.coordinates
                 for (ours, theirs) in ARVIZ_PAIRS
                 if !held(getfield(arviz[(case.name, c.seed)], theirs), getfield(c, ours))]
    listed = reduce(vcat, [cause.pairs for cause in ARVIZ_DIFFERS])
    @test length(ARVIZ_DIFFERS) == 6 && allunique(listed)
    @test sort(differing) == sort(listed)
    # With every lag summed, as this package sums them, the two agree on the slow chains.
    for c in only(case for case in DIAGNOSTICS_LIBRARY if case.name == "slow").coordinates
        @test held(arviz[("slow", c.seed)].bulk, c.bulk_all) && held(arviz[("slow", c.seed)].tail, c.tail_all)
    end
end

@testset "ESS and R-hat, native: $(case.name)" for case in DIAGNOSTICS_ALL
    m, n, coordinates = case.chains, case.draws, case.coordinates
    N = m * n
    h = n ÷ 2
    V = [reference_draws(c.kind, m, n, c.seed) for c in coordinates]
    for (v, c) in zip(V, coordinates)
        @test all(held.(coordinate_ess_rhat(v, m, n), (c.bulk, c.tail, c.rhat)))
        # The library's own default, and a last lag beyond the library's own bound, which changes nothing.
        @test all(held.(coordinate_ess_rhat(v, m, n; maxlag=250), (c.bulk_250, c.tail_250, c.rhat)))
        @test isequal(coordinate_ess_rhat(v, m, n; maxlag=10 * n), coordinate_ess_rhat(v, m, n))
        # The sum by itself, of the values: with each chain cut in two, and on the chains as given.
        @test held(effective_sample_size(chain_halves(v, m, n), 2 * m, h; maxlag=250), c.basic)
        @test held(effective_sample_size(v, m, n), c.basic_whole)
        # Each part, put together as the library puts the three numbers together.
        o = prefix_sortperm(v, N)
        @test isperm(o) && issorted(v[o])
        @test o == sortperm(v .+ 0.0)                       # equal values in the order of the draws
        @test average_ranks(v, o, N) == tied_ranks(v)
        z = rank_normal_scores(v, o, N)
        @test held(effective_sample_size(chain_halves(z, m, n), 2 * m, h), c.bulk)
        lo, hi = linear_quantile(v, o, 0.05, N), linear_quantile(v, o, 0.95, N)
        @test held(lowest([effective_sample_size(chain_halves(Float64.(v .<= lo), m, n), 2 * m, h),
                effective_sample_size(chain_halves(Float64.(v .<= hi), m, n), 2 * m, h)]), c.tail)
        sorted = v[o]
        middle = iseven(N) ? (sorted[N÷2] + sorted[N÷2+1]) / 2 : sorted[N÷2+1]
        folded = abs.(v .- middle)
        zf = rank_normal_scores(folded, prefix_sortperm(folded, N), N)
        rhats = [split_rhat(z, m, n), split_rhat(zf, m, n)]
        @test held(any(isnan, rhats) ? NaN : maximum(rhats), c.rhat)
    end
    # Every coordinate at once, from saved draws with a chain that does not count and room past the draws.
    saved = saved_draws(V, m, n)
    bulk, tail, rhat, finite = worst_ess_rhat(saved.draws, saved.counted, n)
    @test finite
    @test held(bulk, lowest([c.bulk for c in coordinates])) && held(tail, lowest([c.tail for c in coordinates]))
    @test held(rhat, highest([c.rhat for c in coordinates]))
    # The same through a matrix read one entry at a time: only the draws that count are read, once each.
    lazy = LazyDraws(saved.draws, zeros(Int, size(saved.draws)))
    @test isequal(worst_ess_rhat(lazy, saved.counted, n), (bulk, tail, rhat, finite))
    @test lazy.reads == .!isnan.(saved.draws)
    # The kernel gives the function's numbers.
    point_bulk, point_tail, point_rhat, point_finite = ESS_NATIVE(saved.draws, saved.counted, n)
    @test all(held.((point_bulk, point_tail, point_rhat), (bulk, tail, rhat))) && point_finite == finite
end

# The upper tail where the 95% quantile of all draws is one of them, which is where their number less one is a
# multiple of 20. The package marks that draw: it is at or below the quantile. The library asks Julia's `quantile`,
# whose position comes out a last place below the whole number at these totals in Julia 1.10, and whose value is
# then just below the draw (`quantile`, `draw`): the library leaves the draw out (`marked`, `at_draw`).
#   tail                         the library's tail ESS: the other answer, which the package does not give
#   lower, upper                 the library's ESS of the values for the two indicators with the draw marked: the
#                                package's tail ESS is held to the smaller of them
#   lower_library, upper_library the same for the indicators that the library makes
@testset "ESS, native: the upper tail at a draw: $(case.name)" for case in DIAGNOSTICS_TAIL_AT_A_DRAW
    m, n = case.chains, case.draws
    N = m * n
    h = n ÷ 2
    for c in case.coordinates
        v = reference_draws(c.kind, m, n, c.seed)
        o = prefix_sortperm(v, N)
        lo, hi = linear_quantile(v, o, 0.05, N), linear_quantile(v, o, 0.95, N)
        # What the record says of the library: its quantile is below the draw, and one draw fewer is marked.
        @test hi == c.draw == sort(v)[1+19*(N-1)÷20]
        @test c.quantile < c.draw && count(v .<= c.quantile) == c.marked == c.at_draw - 1
        @test count(v .<= hi) == c.at_draw
        @test held(c.tail, min(c.lower_library, c.upper_library)) && held(c.lower, c.lower_library)
        # The package's answer: the smaller ESS of the two indicators with the draw marked. It is not the library's.
        bulk, tail, rhat = coordinate_ess_rhat(v, m, n)
        @test held(tail, min(c.lower, c.upper))
        @test !held(tail, c.tail)
        @test held(effective_sample_size(chain_halves(Float64.(v .<= lo), m, n), 2 * m, h), c.lower)
        @test held(effective_sample_size(chain_halves(Float64.(v .<= hi), m, n), 2 * m, h), c.upper)
        # With the draw left out, the package's sum gives the library's number for the library's indicator.
        @test held(effective_sample_size(chain_halves(Float64.(v .< hi), m, n), 2 * m, h), c.upper_library)
        # Everything else is the library's here too.
        @test held(bulk, c.bulk) && held(rhat, c.rhat)
        @test held(effective_sample_size(chain_halves(v, m, n), 2 * m, h; maxlag=250), c.basic)
        @test held(effective_sample_size(v, m, n), c.basic_whole)
    end
end

@testset "ESS and R-hat, native: a run-time number of draws, and input that is not finite" begin
    case = first(DIAGNOSTICS_HELD)
    m, n = case.chains, case.draws
    V = [reference_draws(c.kind, m, n, c.seed) for c in case.coordinates]
    saved = saved_draws(V, m, n)
    # The first 50 draws of each chain, from the same matrix.
    prefix = [reduce(vcat, [v[(k-1)*n+1:(k-1)*n+50] for k in 1:m]) for v in V]
    parts = [coordinate_ess_rhat(v, m, 50) for v in prefix]
    @test isequal(worst_ess_rhat(saved.draws, saved.counted, 50),
        (lowest(getindex.(parts, 1)), lowest(getindex.(parts, 2)), highest(getindex.(parts, 3)), true))
    # A value that is not finite is reported, and the coordinates before it keep their numbers.
    first_only = coordinate_ess_rhat(V[1], m, n)
    for bad in (NaN, Inf, -Inf)
        broken = copy(saved.draws)
        broken[2, 7] = bad
        @test isequal(worst_ess_rhat(broken, saved.counted, n), (first_only..., false))
        broken[1, 7] = bad
        @test isequal(worst_ess_rhat(broken, saved.counted, n), (Inf, Inf, NaN, false))
    end
end

@testset "ESS, native: the bound, on three series worked by hand" begin
    most(N) = N * log10(N)
    # One chain of six draws with mean 0. The sums of products at lags 0 to 2 are 12, -9 and 6, each divided by the
    # six draws for the autocovariance. The variance within the chain is 12 / 5 and the variance estimator 5/6 of
    # it, 2, so the autocorrelations at lags 1 and 2 are 1 - (2.4 + 1.5) / 2 = -0.95 and 1 - (2.4 - 1) / 2 = 0.3.
    # The last lag is 6 - 4 = 2: the first pair, 0.05, is the only one, and the autocorrelation at lag 2 is added.
    # tau = 2 * 0.05 + 0.3 - 1 = -0.6, and without the bound the result would be 6 / (-0.6) = -10.
    @test effective_sample_size([1.0, -2.0, 1.0, -1.0, 2.0, -1.0], 1, 6) ≈ most(6) rtol = 1e-12
    # One chain of eight draws that alternate. The autocovariance at lag t is (-1)^t (8 - t) / 8, the variance
    # within is 8/7 and the estimator 1, so the autocorrelation at lag t is (-1)^t (8 - t) / 8 - 1/7: the first
    # pair is -1/56. The last lag is 4, so the pair at lags 2 and 3 is looked at: 34/56 - 43/56 is below 0 and ends
    # the sum. The autocorrelation at lag 2 is added, and tau = -2/56 + 34/56 - 1 = -3/7.
    alternating = [isodd(i) ? 1.0 : -1.0 for i in 1:8]
    @test effective_sample_size(alternating, 1, 8) ≈ most(8) rtol = 1e-12
    # Two such chains have the same variance within, and their means are equal, so the estimator and tau are the
    # same.
    @test effective_sample_size([alternating; alternating], 2, 8) ≈ most(16) rtol = 1e-12
    # The bound is the largest result, and it is below the number of draws for fewer than ten: 4.67 for the six
    # draws above and 7.22 for the eight, and 19.27 for the sixteen.
    # The package's largest results on recorded draws are at the bound too: the coordinates of the case whose draws
    # go back and forth, four chains of twenty. The library's record has the bound there for the bulk, for the sum
    # on halves and for the sum on the chains as given, and the set of the cases above holds the package to them.
    back = only(case for case in DIAGNOSTICS_ALL if case.name == "back and forth")
    for c in back.coordinates
        v = reference_draws(c.kind, back.chains, back.draws, c.seed)
        @test held(effective_sample_size(v, back.chains, back.draws), most(back.chains * back.draws))
    end
end

@testset "ESS, native: the sum's parts, from the autocorrelations" begin
    # The autocorrelations of the halves of a coordinate's scores, as the sum takes them.
    function halves_of_scores(name, seed)
        case = only(case for case in DIAGNOSTICS_ALL if case.name == name)
        m, n = case.chains, case.draws
        v = reference_draws(only(c for c in case.coordinates if c.seed == seed).kind, m, n, seed)
        S = chain_halves(rank_normal_scores(v, prefix_sortperm(v, m * n), m * n), m, n)
        within, estimator, means = chain_variances(S, 2 * m, n ÷ 2)
        rho(t) = 1 - (within - chain_autocovariance(S, 2 * m, n ÷ 2, means, t)) / estimator
        (; S, chains=2 * m, draws=n ÷ 2, rho, bound=1 / log10(m * (n - isodd(n))))
    end
    size_for(x, tau) = x.chains * x.draws / max(tau, x.bound)
    # A chain with long memory: every pair is above 0 and below the one before it, and no result is at the bound.
    long = halves_of_scores("autocorrelated", 202)
    first_pair, second_pair = 1 + long.rho(1), long.rho(2) + long.rho(3)
    @test 0 < second_pair < first_pair && long.rho(4) > 0 && 2 * first_pair - 1 > long.bound
    sized(x, maxlag) = effective_sample_size(x.S, x.chains, x.draws; maxlag)
    # A last lag of 1: the first pair alone, and nothing after it.
    @test sized(long, 1) ≈ size_for(long, 2 * first_pair - 1) rtol = 1e-12
    # A last lag of 2 or 3: no second pair, and the autocorrelation at lag 2 once.
    @test sized(long, 2) ≈ size_for(long, 2 * first_pair + long.rho(2) - 1) rtol = 1e-12
    @test sized(long, 3) == sized(long, 2)
    # A last lag of 4: the second pair, and the autocorrelation at lag 4 once.
    @test sized(long, 4) ≈ size_for(long, 2 * (first_pair + second_pair) + long.rho(4) - 1) rtol = 1e-12
    # A pattern of period five: the second pair is above the first, and counts for no more than the first. The
    # autocorrelation at lag 4 is below 0 and is not added.
    five = halves_of_scores("period five", 1601)
    first_pair, second_pair = 1 + five.rho(1), five.rho(2) + five.rho(3)
    @test second_pair > first_pair > 0 && five.rho(4) < 0 && 4 * first_pair - 1 > five.bound
    @test sized(five, 4) ≈ size_for(five, 4 * first_pair - 1) rtol = 1e-12
    # A last lag at or beyond the library's own, the draws of a chain less 4, is that one; below 1 there is none.
    every = effective_sample_size(long.S, long.chains, long.draws)
    @test sized(long, long.draws - 4) == sized(long, long.draws) == every
    @test isnan(sized(long, 0)) && isnan(sized(long, -3))
end

@testset "ESS and R-hat, native: no number" begin
    # Fewer than five draws a chain, as the library gives none; five give one.
    @test isnan(effective_sample_size([1.0, 3.0, 2.0, 5.0], 1, 4))
    @test effective_sample_size([1.0, 3.0, 2.0, 5.0, 4.0], 1, 5) ≈ 5 * log10(5) rtol = 1e-12
    # Values that never change, asked of the values: also where their mean is not exact. The library's arithmetic
    # gave these two numbers for sixty copies of 0.3 in each of four chains, cut in two and as given.
    @test !values_change(fill(1.5, 8), 8) && !values_change(fill(0.3, 240), 240) && !values_change(Float64[], 0)
    @test values_change([0.3, 0.3, 0.30000000000000004], 3) && !values_change([0.3, 0.3, 0.30000000000000004], 2)
    @test isnan(effective_sample_size(fill(1.5, 8), 1, 8))
    @test isfinite(STILL_IN_THE_LIBRARY.basic) && isfinite(STILL_IN_THE_LIBRARY.basic_whole)
    still = fill(0.3, 240)
    @test foldl(+, still) / 240 != 0.3                  # added in order, as the estimators add
    @test isnan(effective_sample_size(chain_halves(still, 4, 60), 8, 30; maxlag=250))
    @test isnan(effective_sample_size(still, 4, 60))
    @test isnan(split_rhat(still, 4, 60))
    @test all(isnan, coordinate_ess_rhat(still, 4, 60))
    # Chains that are each constant and differ from one another are not such values. Every autocorrelation is 1,
    # the sum runs to the last lag, 25 - 4 = 21, with ten pairs of 2 and the autocorrelation at lag 20: tau is 40,
    # and 200 draws give 5. The upper tail's indicator is 1 for every draw, so there is no tail ESS. The variance
    # within a chain is 0 or rounding, so the R-hat is an infinity or very large.
    stuck = repeat([0.3, 0.5, 0.7, 0.9]; inner=50)
    @test effective_sample_size(chain_halves(stuck, 4, 50), 8, 25) ≈ 5 rtol = 1e-9
    bulk, tail, rhat = coordinate_ess_rhat(stuck, 4, 50)
    @test bulk ≈ 5 rtol = 1e-9
    @test isnan(tail) && rhat > 1e6
end

@testset "ESS and R-hat, native: the normal quantile and the autocovariances" begin
    # Wichura's three branches, against the inverse complementary error function.
    for p in (0.5, 0.3, 0.9, 0.075, 0.01, 0.999, 1e-10, 1e-20, 1e-300)
        @test normal_quantile(p, 1 - p) ≈ -sqrt(2) * erfcinv(2p) rtol = 1e-13 atol = 1e-16
    end
    @test normal_quantile(0.5, 0.5) == 0.0
    # The upper tail is read from `upper`, where 1 - p would round to 1.
    @test normal_quantile(1.0, 1e-20) == -normal_quantile(1e-20, 1.0)
    # The Fourier transform against the direct products, at every lag, for an odd length of each size.
    for (m, n, kind, seed) in ((4, 257, :long_memory, 202), (5, 9, :normal, 701))
        z = reference_draws(kind, m, n, seed)
        means = chain_variances(z, m, n)[3]
        together = chain_autocovariances(z, m, n, means)
        @test all(abs(together[t+1] - chain_autocovariance(z, m, n, means, t)) <= 1e-12 * max(1.0, together[1])
                  for t in 0:n-1)
    end
end

@testset "PSIS, native: $(ref.name)" for ref in PSIS_REFERENCE
    n = length(ref.lr)
    lr = [ref.lr; zeros(5)]                                 # five entries past the draws, not read
    lw, k = psis_log_weights(lr, n)
    @test psis_held(lw, k, ref)
    @test all(==(-Inf), lw[n+1:end])
    # The parts. The tail's fit, on the excess of the largest ratios over the largest below them.
    M = psis_tail_length(n)
    a = sort(ref.lr .- maximum(ref.lr))
    fit = generalized_pareto_fit([exp.(a[n-M+1:n]) .- exp(a[n-M]); zeros(5)], M)
    @test abs(fit[1] - ref.k) <= 1e-12 && fit[2] > 0
    normalized = normalized_log_weights(lr, n)
    @test abs(sum(exp, normalized[1:n]) - 1) <= 1e-12 && all(==(-Inf), normalized[n+1:end])
    @test maximum(abs.((normalized[1:n] .- ref.lr) .- (normalized[1] - ref.lr[1]))) <= 1e-12
    @test kish_effective_size(lw, n) ≈ 1 / sum(abs2, exp.(lw[1:n])) rtol = 1e-13
    # The kernel gives the function's numbers.
    point_lw, point_k = PSIS_NATIVE(lr, n)
    @test psis_held(point_lw, point_k, ref) && all(==(-Inf), point_lw[n+1:end])
end

@testset "PSIS, native: ratios with ties" begin
    ref = PSIS_TIES_REFERENCE
    n = length(ref.lr)
    # The case shows the order of ties: draws with equal ratios have different recorded weights, in the tail's
    # first values, above them and at the largest ratio.
    groups = tie_groups(ref.lr)
    @test count(g -> !allequal(ref.lw[g]), groups) >= 3 && any(allequal(ref.lw[g]) for g in groups)
    @test all(issorted(ref.lw[g]) for g in groups)          # the recorded rule: the earlier draw has the smaller weight
    lr = [ref.lr; zeros(5)]
    lw, k = psis_log_weights(lr, n)
    @test psis_held(lw, k, ref)
    @test all(==(-Inf), lw[n+1:end])
    @test kish_effective_size(lw, n) ≈ 1 / sum(abs2, exp.(ref.lw)) rtol = 1e-12
    point_lw, point_k = PSIS_NATIVE(lr, n)
    @test psis_held(point_lw, point_k, ref) && all(==(-Inf), point_lw[n+1:end])
end

@testset "The stable order of the first n values" begin
    # Entries after `n` take no part, whatever they are, and their indices follow.
    v = [3.0, 1.0, 2.0, 1.0, -Inf, NaN, 0.5]
    @test prefix_sortperm(v, 4) == [2, 4, 3, 1, 5, 6, 7]
    @test prefix_sortperm(v, 0) == 1:7
    @test prefix_sortperm(v, 5)[1:5] == [5, 2, 4, 3, 1]
    # `-0.0` and `0.0` are equal values here and keep their order; `sortperm` alone puts `-0.0` first.
    zeros_first = [0.0, -0.0, 1.0, -0.0, -1.0]
    @test prefix_sortperm(zeros_first, 5) == [5, 1, 2, 4, 3]
    @test sortperm(zeros_first) == [5, 2, 4, 1, 3]
    # The ratios with ties: the order of the draws within each group of equal ratios.
    lr = PSIS_TIES_REFERENCE.lr
    o = prefix_sortperm([lr; fill(-1e9, 3)], length(lr))[1:length(lr)]
    @test issorted(lr[o]) && all(issorted(filter(in(g), o)) for g in tie_groups(lr))
    @test Float64.(Float32.(lr)) == lr && prefix_sortperm(Float32.(lr), length(lr)) == o
    # Zeros of the two signs as the largest ratios are equal ratios: the earlier draw has the smaller weight, and
    # exchanging the two signs changes nothing.
    z = PSIS_SIGNED_ZEROS
    @test isfinite(z.k) && z.lw[7] < z.lw[41] - 0.05 && Float64.(Float32.(z.lr)) == z.lr
    exchanged = copy(z.lr)
    exchanged[7], exchanged[41] = -0.0, 0.0
    @test signbit(exchanged[7]) && !signbit(exchanged[41]) && psis_log_weights(exchanged, 60) == (z.lw, z.k)
end

@testset "PSIS, native: the tail's length" begin
    @test psis_tail_length.((50, 200, 225, 226, 300)) == (10, 40, 45, 45, 51)
end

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

# A case with its values as `Float32`. It is held to this package's own `Float64` result for those values, which
# the tests of the `Float64` cases hold to the recorded ones.
function float32_ess(c)
    draws = Float32.(c.inputs.draws)
    merge(c, (; inputs=merge(c.inputs, (; draws)), want=worst_ess_rhat(Float64.(draws), c.inputs.counted, c.inputs.n)))
end
function float32_psis(c)
    lr, n = Float32.(c.inputs.lr), c.inputs.n
    lw, k = psis_log_weights(Float64.(lr), n)
    merge(c, (; inputs=(; lr, n), ref=(; c.ref.name, k, lr=Float64.(lr[1:n]), lw=lw[1:n])))
end
# The method's result for a case: its outputs by name and in order, and the case's values.
look_held(got, want) = keys(got) == ESS_WANT && all(held.(Tuple(got)[1:3], want[1:3])) && got.finite == want[4]

@testset "ESS and R-hat as a method: interpreted and as compiled Julia" begin
    method = look()
    @test method isa SamplerTransition
    # An input that a call leaves out has its example's value: here every column of a chain, the NaN past the draws
    # included, which the method reports as the function does.
    example = first(ESS_SHAPED).inputs
    columns = size(example.draws, 2) ÷ length(example.counted)
    @test near(Tuple(run!(method)), worst_ess_rhat(example.draws, example.counted, columns))
    # One method for every case of the shape: the draws, the chains that count and `n` are values of a call.
    prepared = prepare_julia(method)
    for c in ESS_SHAPED
        @test look_held(run!(method; c.inputs...), c.want)
        @test look_held(transition!(prepared; c.inputs...), c.want)
    end
    # Examples that do not fit together are refused when the method is built.
    @test_throws DimensionMismatch ess_rhat_method(; draws=zeros(2, 7), counted=[true, true])
    @test_throws ArgumentError ess_rhat_method(; draws=zeros(2, 8), counted=Bool[])
    @test_throws ArgumentError ess_rhat_method(; draws=zeros(2, 8), counted=[true, true], n=5)
end

@testset "ESS and R-hat held by a state of the caller's own" begin
    HOLDER_ERROR === nothing || throw(HOLDER_ERROR)
    case = DIAGNOSTICS_HELD[2]             # four chains of 257 draws
    V = [reference_draws(c.kind, case.chains, case.draws, c.seed) for c in case.coordinates]
    saved = saved_draws(V, case.chains, case.draws)
    target = 40.0
    inputs = (; draws=saved.draws, counted=saved.counted, n=50, target)
    outputs = (:n, :reached, :bulk, :tail, :rhat, :finite)
    # The hint is an example of what the held kernel's `got` holds, as `ess_rhat_method` gives one for its own.
    # Without it the method is not built today: the layout of the look's fields is not inferred, and the error
    # asks for the hint.
    hint = (; look=(; got=(0.0, 0.0, 0.0, true)))
    stream = compile_state_transition(Holder.stream, :extend!, inputs; outputs, hints=hint)
    prepared = prepare_julia(stream)
    # The update lets 50 more draws count, and the look's numbers are those of the draws that count after it.
    for before in (50, 100)
        want = worst_ess_rhat(saved.draws, saved.counted, before + 50)
        for got in (run!(stream; n=before), transition!(prepared; n=before))
            @test got.n == before + 50
            @test all(held.((got.bulk, got.tail, got.rhat), want[1:3]))
            @test got.finite == want[4]
            @test got.reached == ((want[1] >= target) & (want[2] >= target))
        end
    end
    # The two targets on either side of the smaller ESS give both answers.
    least = min(worst_ess_rhat(saved.draws, saved.counted, 100)[1:2]...)
    @test run!(stream; n=50, target=least - 1).reached && !run!(stream; n=50, target=least + 1).reached
end

@testset "Float32 values, native: the functions give the result of the same values as Float64" begin
    for case in DIAGNOSTICS_HELD
        m, n = case.chains, case.draws
        N = m * n
        V = [Float32.(reference_draws(c.kind, m, n, c.seed)) for c in case.coordinates]
        for v in V
            w = Float64.(v)
            @test near(coordinate_ess_rhat(v, m, n), coordinate_ess_rhat(w, m, n))
            o = prefix_sortperm(w, N)
            @test prefix_sortperm(v, N) == o
            @test near(average_ranks(v, o, N), average_ranks(w, o, N))
            @test near(rank_normal_scores(v, o, N), rank_normal_scores(w, o, N))
            @test all(near(linear_quantile(v, o, q, N), linear_quantile(w, o, q, N)) for q in (0.05, 0.5, 0.95))
            # The functions of the normal scores, given scores in single precision.
            z = Float32.(rank_normal_scores(w, o, N))
            @test near(effective_sample_size(z, m, n), effective_sample_size(Float64.(z), m, n))
            @test near(split_rhat(z, m, n), split_rhat(Float64.(z), m, n))
        end
        saved = saved_draws(V, m, n)
        @test saved.draws isa Matrix{Float64}
        draws = Float32.(saved.draws)
        @test near(worst_ess_rhat(draws, saved.counted, n), worst_ess_rhat(saved.draws, saved.counted, n))
    end
    for ref in PSIS_RECORDED
        n = length(ref.lr)
        lr = Float32.([ref.lr; zeros(5)])
        want_lw, want_k = psis_log_weights(Float64.(lr), n)
        lw, k = psis_log_weights(lr, n)
        @test near(lw, want_lw; tolerance=1e-12) && near(k, want_k; tolerance=1e-12)
        @test near(normalized_log_weights(lr, n), normalized_log_weights(Float64.(lr), n); tolerance=1e-12)
        single = Float32.(want_lw)
        @test near(kish_effective_size(single, n), kish_effective_size(Float64.(single), n))
        # The tail's fit, on an excess in single precision.
        M = psis_tail_length(n)
        a = sort(Float64.(lr[1:n]))
        x = Float32.([exp.(a[n-M+1:n] .- a[n]) .- exp(a[n-M] - a[n]); zeros(5)])
        @test near(generalized_pareto_fit(x, M), generalized_pareto_fit(Float64.(x), M); tolerance=1e-12)
    end
end

@testset "Float32 values, native: the kernels, as ReactiveKernels prepares them" begin
    c = float32_ess(first(ESS_SHAPED))
    got = Tuple(ESS_NATIVE(c.inputs.draws, c.inputs.counted, c.inputs.n))
    @test all(held.(got[1:3], c.want[1:3])) && got[4] == c.want[4]
    for p in float32_psis.(psis_cases())
        lw, k = PSIS_NATIVE(p.inputs.lr, p.inputs.n)
        @test psis_held(lw, k, p.ref)
    end
end

@testset "Float32 values, native: the method, interpreted and as compiled Julia" begin
    method = look(Float32)
    @test method.inputs.draws isa Matrix{Float32}
    prepared = prepare_julia(method)
    for c in float32_ess.(ESS_SHAPED)
        @test look_held(run!(method; c.inputs...), c.want)
        @test look_held(transition!(prepared; c.inputs...), c.want)
    end
    # Other element types are refused when the method is built.
    @test_throws ArgumentError ess_rhat_method(; draws=zeros(Int, 2, 8), counted=[true, true])
end

# A target that does not translate a kernel today refuses it when its source is asked for, with ReactiveKernels'
# emission error. Such a pair of kernel and target is listed here, with the row that tracks it, and the values are
# then not held; any other refusal fails. None is known for ReactiveKernels 0.2.258, the first that translates the
# `sortperm` of `prefix_sortperm` to JAX.
const NOT_TRANSLATED = Set{Tuple{Symbol,Symbol}}()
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

# The cases as a Python module: floats as text that `float.fromhex` reads back bit for bit.
python_floats(x) = join((isnan(v) ? "nan" : isinf(v) ? (v > 0 ? "inf" : "-inf") : @sprintf("%a", v) for v in x), ' ')
function python_cases(ess, psis)
    io = IOBuffer()
    println(io, "ESS = [")
    for c in ess
        println(io, "    (", size(c.inputs.draws, 1), ", ", size(c.inputs.draws, 2), ", \"", python_floats(c.inputs.draws),
            "\", \"", join(Int.(c.inputs.counted), ' '), "\", ", c.inputs.n, "),")
    end
    println(io, "]\nPSIS = [")
    for c in psis
        println(io, "    (\"", python_floats(c.inputs.lr), "\", ", c.inputs.n, "),")
    end
    println(io, "]")
    String(take!(io))
end

# Run test/diagnostics.py on the modules of `sources` (a name and its source, or `nothing`) with the cases, in a
# process with JAX's 64-bit mode, or without it for `mode = "single"`. Gives whether the runner succeeded, for
# each module that ran its lines and the runner's note on its floats, and for each that raised its error's line.
function run_jax(python, sources, ess, psis, mode...)
    mktempdir() do dir
        for (name, source) in sources
            source === nothing || write(joinpath(dir, "diagnostics_$name.py"), source)
        end
        write(joinpath(dir, "diagnostics_cases.py"), python_cases(ess, psis))
        ok = success(pipeline(`$python $(joinpath(@__DIR__, "diagnostics.py")) $dir $mode`; stdout, stderr))
        ran = Dict(name => (; lines=output_lines(read(joinpath(dir, "$name.out"), String)),
                              floats=strip(read(joinpath(dir, "$name.floats"), String)))
                   for (name, source) in sources if source !== nothing && isfile(joinpath(dir, "$name.out")))
        raised = Dict(name => strip(read(joinpath(dir, "$name.error"), String))
                      for (name, source) in sources if isfile(joinpath(dir, "$name.error")))
        (; ok, ran, raised)
    end
end

@testset "ESS, R-hat and PSIS, JAX" begin
    ess = emitted(:ess_rhat_point, :jax) do
        jax_source(ess_rhat_point; have=ESS_HAVE, functions=(; ess_rhat=ESS_WANT), types=ESS_TYPES)
    end
    psis = emitted(:psis_point, :jax) do
        jax_source(psis_point; have=PSIS_HAVE, functions=(; psis=PSIS_WANT), types=PSIS_TYPES)
    end
    # The method's module comes from this package's emitter. An error there fails one test here and leaves the
    # kernels' modules to run.
    method = attempted(() -> jax_source(look()), "the JAX module of ess_rhat_method")
    @test method !== nothing
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted modules"
    else
        # Every case in one shape (`ESS_SHAPED`), so that JAX compiles each program once.
        longest = maximum(length(ref.lr) for ref in PSIS_REFERENCE) + 5
        psis_inputs = psis_cases(n -> longest)
        # The runner writes the lines of each module that ran, also when another one raised.
        got = run_jax(python, ("ess" => ess, "psis" => psis, "method" => method), ESS_SHAPED, psis_inputs)
        @test got.ok
        for (name, source, hold, cases) in (("ess", ess, hold_ess, ESS_SHAPED),
                ("psis", psis, hold_psis, psis_inputs), ("method", method, hold_ess, ESS_SHAPED))
            source === nothing && continue
            @test haskey(got.ran, name)
            haskey(got.ran, name) && hold(got.ran[name].lines, cases)
        end
    end
end

@testset "Float32 values, JAX" begin
    # `Float32` values in a module for `Float64`: Julia makes each a `Float64` where it is read, and the module is
    # held to the same.
    ess = attempted("the JAX module of ess_rhat_point for Float32 draws") do
        jax_source(ess_rhat_point; have=ESS_HAVE, functions=(; ess_rhat=ESS_WANT), types=ESS_TYPES_FLOAT32)
    end
    psis = attempted("the JAX module of psis_point for Float32 ratios") do
        jax_source(psis_point; have=PSIS_HAVE, functions=(; psis=PSIS_WANT), types=PSIS_TYPES_FLOAT32)
    end
    # Modules for `Float32`, as for a device whose float64 is slow: the method's, which takes the element type of
    # its example draws, and the kernel's when asked. Every float in them is single precision.
    method_single = attempted(() -> jax_source(look(Float32)), "the JAX module of ess_rhat_method for Float32")
    psis_single = attempted("the JAX module of psis_point for Float32") do
        jax_source(psis_point; have=PSIS_HAVE, functions=(; psis=PSIS_WANT), types=PSIS_TYPES_FLOAT32,
            float_type=Float32)
    end
    @test ess !== nothing
    @test psis !== nothing
    @test method_single !== nothing
    @test psis_single !== nothing
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted modules"
    else
        ess_inputs = float32_ess.(ESS_SHAPED)
        longest = maximum(length(ref.lr) for ref in PSIS_REFERENCE) + 5
        psis_inputs = float32_psis.(psis_cases(n -> longest))
        # With the 64-bit mode on: the modules for `Float64`, and the method's module for `Float32`, whose floats
        # stay single precision there.
        got = run_jax(python, ("ess_float32" => ess, "psis_float32" => psis, "method_single" => method_single),
            ess_inputs, psis_inputs)
        @test got.ok
        for (name, source, hold, cases) in (("ess_float32", ess, hold_ess, ess_inputs),
                ("psis_float32", psis, hold_psis, psis_inputs))
            source === nothing && continue
            @test haskey(got.ran, name)
            haskey(got.ran, name) || continue
            @test got.ran[name].floats == "float64 x64=True"
            hold(got.ran[name].lines, cases; report="JAX for Float64 on Float32 values, $name")
        end
        if method_single !== nothing
            @test haskey(got.ran, "method_single")
            if haskey(got.ran, "method_single")
                @test got.ran["method_single"].floats == "float32 x64=True"
                hold_ess(got.ran["method_single"].lines, ess_inputs; tolerance=SINGLE_TOLERANCE,
                    report="JAX for Float32 with the 64-bit mode on, method_single")
            end
        end
        # A process of its own, in which nothing has turned on JAX's 64-bit mode. An integer is 32 bits wide there,
        # and no module may raise: a failure shows the error's line of each that did.
        got = run_jax(python, ("method_single" => method_single, "psis_single" => psis_single), ess_inputs,
            psis_inputs, "single")
        @test got.ok
        @test isempty(got.raised)
        for (name, source, hold, cases) in (("method_single", method_single, hold_ess, ess_inputs),
                ("psis_single", psis_single, hold_psis, psis_inputs))
            source === nothing && continue
            @test haskey(got.ran, name)
            haskey(got.ran, name) || continue
            @test got.ran[name].floats == "float32 x64=False"
            hold(got.ran[name].lines, cases; tolerance=SINGLE_TOLERANCE, report="JAX for Float32, $name")
        end
    end
end

# The portable entries, through ReactiveKernels' record interface: the two kernels, and the method. The method's
# C++ takes arrays of any size, so it runs on the kernel's cases, which have their own shapes. Their native
# outputs size the host's buffers.
function kernel_code(kernel, name, have, want, types)
    options = (; have, want, types, name, runtime=:portable)
    (; source=cpp_source(kernel; options...), header=cpp_header(kernel; options...))
end
method_code(name) = (; source=cpp_source(look(); name), header=cpp_header(look(); name))
# The kernels are emitted once more for `Float32` values, as C++ only: the wasm32 module is the same C++.
const ENTRIES = (
    (; name=:ess_rhat_point, code=() -> kernel_code(ess_rhat_point, :ess_rhat_point, ESS_HAVE, ESS_WANT, ESS_TYPES),
       record="out", want=ESS_WANT, native=ESS_NATIVE, cases=ess_cases(), hold=hold_ess, wasm=true),
    (; name=:psis_point, code=() -> kernel_code(psis_point, :psis_point, PSIS_HAVE, PSIS_WANT, PSIS_TYPES),
       record="out", want=PSIS_WANT, native=PSIS_NATIVE, cases=psis_cases(), hold=hold_psis, wasm=true),
    (; name=:ess_rhat_method, code=() -> method_code(:ess_rhat_method),
       record="out.rk_result", want=ESS_WANT, native=ESS_NATIVE, cases=ess_cases(), hold=hold_ess, wasm=true),
    (; name=:ess_rhat_point_float32,
       code=() -> kernel_code(ess_rhat_point, :ess_rhat_point_float32, ESS_HAVE, ESS_WANT, ESS_TYPES_FLOAT32),
       record="out", want=ESS_WANT, native=(draws, counted, n) -> ESS_NATIVE(Float64.(draws), counted, n),
       cases=float32_ess.(ess_cases()), hold=hold_ess, wasm=false),
    (; name=:psis_point_float32,
       code=() -> kernel_code(psis_point, :psis_point_float32, PSIS_HAVE, PSIS_WANT, PSIS_TYPES_FLOAT32),
       record="out", want=PSIS_WANT, native=(lr, n) -> PSIS_NATIVE(Float64.(lr), n),
       cases=float32_psis.(psis_cases()), hold=hold_psis, wasm=false))
native_outputs(e) = [NamedTuple{e.want}(Tuple(e.native(c.inputs...))) for c in e.cases]
portable(e, target) = emitted(e.code, e.name, target)

@testset "ESS, R-hat and PSIS, C++: $(e.name)" for e in ENTRIES
    code = portable(e, :cpp)
    if code !== nothing
        host = host_source(e.name, e.cases, native_outputs(e); e.record)
        lines = output_lines(compile_and_run(code.source, code.header, host))
        @test all(lines[("case", "$k")] == "status 0" for k in eachindex(e.cases))
        e.hold(lines, e.cases)
    end
end

@testset "ESS, R-hat and PSIS, wasm32: $(e.name)" for e in filter(e -> e.wasm, ENTRIES)
    if !WASM_READY
        @test_skip "set RKM_ENZYME_PLUGIN and RKM_ISYSTEM to build the module (benchmark/c_emission/wasm_bundle.jl)"
    else
        code = portable(e, :wasm)
        if code !== nothing
            mktempdir() do dir
                host = host_source(e.name, e.cases, native_outputs(e); e.record)
                built = wasm_host_bundle(dir, code.source, code.header, host; wasm_toolchain()...)
                @test built.header_same
                # The module's own lines, from Node: held to the recorded values, not to the native build's bits.
                lines = output_lines(read(joinpath(dir, "wasm.out"), String))
                @test all(lines[("case", "$k")] == "status 0" for k in eachindex(e.cases))
                e.hold(lines, e.cases)
            end
        end
    end
end

@testset "ESS, R-hat and PSIS: what the targets translate" begin
    @test Set(keys(REFUSED)) == NOT_TRANSLATED
end
end
