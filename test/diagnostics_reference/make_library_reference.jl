# Records what MCMCDiagnosticTools gives for the ESS and R-hat of seventeen small cases, as Julia literals: the
# reference values that the rules of ReactiveKernelMethods' src/diagnostics.jl are to be held to.
#
#   julia --startup-file=no --project=REPO/test make_library_reference.jl REPO OUT
#
# REPO is a checkout of ReactiveKernelMethods. Its test environment names MCMCDiagnosticTools 0.3.20, and its
# test/diagnostics_reference.jl makes the draws of every case and holds numpyro's values for the first nine. OUT is
# a directory, made if it is not there; two files are written into it and nothing is written anywhere else:
#
#   diagnostics_library_reference.jl   the literals, with the library's version and the processor in the header
#   draws.tsv                          every coordinate's draws, a line each, for a second process: ArviZ's column
#                                      (arviz_column.py), which adds its own versions to the header of the literals
#                                      and writes diagnostics_reference_values.jl, the file that test/ keeps
#
# On the terminal it prints, for the nine recorded cases, numpyro's recorded numbers beside the library's. For chains
# of 8 and 9 draws the library warns that it gives no ESS; those warnings are expected.
# One process, seconds. ReactiveKernelMethods itself is not loaded.
#
# When it wrote the literals, on 24 December 2026, this script made the draws of the eight later cases itself. That
# generator is part of `reference_draws` now, value for value, and the one sentence of the literals' header that
# named it was changed by hand. It computes nothing else than it did then.
using Dates
using MCMCDiagnosticTools

length(ARGS) == 2 || error("usage: julia --project=REPO/test make_library_reference.jl REPO OUT")
const REPO = abspath(ARGS[1])
const OUT = abspath(ARGS[2])
mkpath(OUT)
const LIBRARY = pkgversion(MCMCDiagnosticTools)
LIBRARY == v"0.3.20" || error("MCMCDiagnosticTools is $LIBRARY here, and the values are to be those of 0.3.20")

# `reference_draws` and the nine cases with numpyro's values, `DIAGNOSTICS_REFERENCE`.
include(joinpath(REPO, "test", "diagnostics_reference.jl"))

# Eight more cases, each for one thing in the library's rule that the nine do not reach.
#   moving mean      the split of each chain in two: the two halves of every chain disagree
#   back and forth   the first autocorrelation is far below 0: the cap, `S log10(S)`
#   slow             autocorrelation beyond lag 250, so that the library's default and `maxlag = draws` differ
#   tail at a draw   81 draws: the 95% quantile is one of them, and the upper tail's indicator counts it or not
#   ten, eleven      the shortest chains for which the library gives an ESS, the second with an odd length. The
#                    library's own last lag is 1 there: the sum has the first autocorrelation and no pair after it
#   period five      the second pair of autocorrelations is above the first, which bounds it: the first pair in
#                    the falling sequence, under the cap. The first coordinate is made to show it in the bulk ESS
#                    and the second in the ESS of the values
#   still            sixty copies of 0.3 in each chain: a coordinate that never changes and whose mean is not exact
const MORE_CASES = [
    (name = "moving mean", chains = 4, draws = 100,
     coordinates = [(kind = :moving, seed = 1001), (kind = :moving, seed = 1002)]),
    (name = "back and forth", chains = 4, draws = 20,
     coordinates = [(kind = :alternating, seed = 1101), (kind = :alternating, seed = 1102)]),
    (name = "slow", chains = 4, draws = 2000,
     coordinates = [(kind = :slower, seed = 1201), (kind = :slowest, seed = 1202)]),
    (name = "tail at a draw", chains = 3, draws = 27,
     coordinates = [(kind = :normal, seed = 1301), (kind = :normal, seed = 1302)]),
    (name = "ten", chains = 4, draws = 10,
     coordinates = [(kind = :normal, seed = 1401), (kind = :normal, seed = 1402)]),
    (name = "eleven", chains = 4, draws = 11,
     coordinates = [(kind = :normal, seed = 1501), (kind = :normal, seed = 1502)]),
    (name = "period five", chains = 4, draws = 100,
     coordinates = [(kind = :five_tight, seed = 1601), (kind = :five_loose, seed = 1602)]),
    (name = "still", chains = 4, draws = 60,
     coordinates = [(kind = :still, seed = 1701)]),
]

# The library's numbers for one coordinate `v` of `m` chains of `n` draws, chain by chain. Its layout is draws by
# chains by parameters. `bulk`, `tail` and `rhat` are its defaults: each chain in two, and lags to 250 at most.
# The library has a last lag of its own besides, the length of a chain as it is summed less 4 (`ess_rhat.jl:482`
# of 0.3.20, `maxlag = min(maxlag, niter - 4)`). So `maxlag = n` does not ask for every lag: `bulk_all` and
# `tail_all` lift the 250 to `n ÷ 2 - 4`. The last two are of the values themselves, with no scores and no
# indicator: `basic` by the library's defaults, and `basic_whole` on the chains as they are given, with lags to
# `n - 4`, which is what `effective_sample_size` by itself is held to.
function library_values(v, m, n)
    x = reshape(v, n, m, 1)
    number(result) = Float64(only(result))
    (bulk = number(MCMCDiagnosticTools.ess(x; kind = :bulk)),
     tail = number(MCMCDiagnosticTools.ess(x; kind = :tail)),
     rhat = number(MCMCDiagnosticTools.rhat(x; kind = :rank)),
     bulk_all = number(MCMCDiagnosticTools.ess(x; kind = :bulk, maxlag = n)),
     tail_all = number(MCMCDiagnosticTools.ess(x; kind = :tail, maxlag = n)),
     basic = number(MCMCDiagnosticTools.ess(x; kind = :basic)),
     basic_whole = number(MCMCDiagnosticTools.ess(x; kind = :basic, split_chains = 1, maxlag = n)))
end

# Every case, every coordinate: the case, what makes its draws, numpyro's recorded values where there are any, the
# draws and the library's values.
rows = []
for (cases, recorded) in ((DIAGNOSTICS_REFERENCE, true), (MORE_CASES, false)), case in cases, c in case.coordinates
    v = reference_draws(c.kind, case.chains, case.draws, c.seed)
    push!(rows, (; case, kind = c.kind, seed = c.seed, numpyro = recorded ? c : nothing, v,
        library = library_values(v, case.chains, case.draws)))
end

open(joinpath(OUT, "diagnostics_library_reference.jl"), "w") do io
    for line in (
        "Reference values for the ESS and R-hat of src/diagnostics.jl: `ess` and `rhat` of MCMCDiagnosticTools $LIBRARY,",
        "recorded on $(Dates.today()) with Julia $VERSION in 64-bit arithmetic, on a processor that Julia names",
        "`$(Sys.CPU_NAME)`. For one coordinate of `chains` chains of `draws` draws, as an array `x` of draws by chains",
        "by one parameter:",
        "",
        "  bulk        = ess(x; kind = :bulk)             bulk_all = ess(x; kind = :bulk, maxlag = draws)",
        "  tail        = ess(x; kind = :tail)             tail_all = ess(x; kind = :tail, maxlag = draws)",
        "  rhat        = rhat(x; kind = :rank)",
        "  basic       = ess(x; kind = :basic)",
        "  basic_whole = ess(x; kind = :basic, split_chains = 1, maxlag = draws)",
        "",
        "`bulk`, `tail`, `rhat` and `basic` are the library's defaults: each chain in two, and lags to 250 at most.",
        "The library has a last lag of its own besides: the length of a chain as it is summed, less 4",
        "(`ess_rhat.jl:482`). So the two with `_all` lift the 250 to `draws ÷ 2 - 4`, and `basic_whole`, which is of",
        "the values themselves on the chains as given, has lags to `draws - 4`. With 10 or 11 draws a chain that last",
        "lag is 1: the sum has the first autocorrelation and no pair after it.",
        "NaN is the library's answer where it gives none: with each chain in two that is fewer than 10 draws a chain,",
        "and it is a coordinate that never changes. For such a coordinate `basic` and `basic_whole` can depend on the",
        "processor: where the mean of the draws is not exact, as for the sixty copies of 0.3 of the case `still`, the",
        "order of its additions decides whether the draws equal it.",
        "The draws of every case are made by `reference_draws` of test/diagnostics_reference.jl.")
        println(io, rstrip("# " * line))
    end
    println(io, "const DIAGNOSTICS_LIBRARY = [")
    name = nothing
    for row in rows
        if row.case.name != name
            isnothing(name) || println(io, "    ]),")
            name = row.case.name
            println(io, "    (name = ", repr(name), ", chains = ", row.case.chains, ", draws = ", row.case.draws,
                ", coordinates = [")
        end
        r = row.library
        println(io, "     (kind = ", repr(row.kind), ", seed = ", row.seed, ", bulk = ", repr(r.bulk),
            ", tail = ", repr(r.tail), ",")
        println(io, "      rhat = ", repr(r.rhat), ", bulk_all = ", repr(r.bulk_all), ", tail_all = ", repr(r.tail_all), ",")
        println(io, "      basic = ", repr(r.basic), ", basic_whole = ", repr(r.basic_whole), "),")
    end
    println(io, "    ]),")
    println(io, "]")
end

# A line a coordinate: the case, the kind, the seed, the chains, the draws a chain, and the draws chain by chain.
open(joinpath(OUT, "draws.tsv"), "w") do io
    for row in rows
        fields = (row.case.name, row.kind, row.seed, row.case.chains, row.case.draws, join(repr.(row.v), ' '))
        println(io, join(fields, '\t'))
    end
end

# What moves: numpyro's recorded numbers beside the library's, for the nine cases that have them.
short(x) = isnan(x) ? "NaN" : string(round(x; sigdigits = 5))
println("MCMCDiagnosticTools $LIBRARY, Julia $VERSION, processor $(Sys.CPU_NAME).")
println("Bulk and tail ESS: numpyro's recorded value, then the library's.")
println("R-hat: the library's less numpyro's.")
for row in rows
    isnothing(row.numpyro) && continue
    n, r = row.numpyro, row.library
    println(rpad(row.case.name, 16), rpad(string(row.kind), 14), lpad(row.seed, 5),
        "   bulk ", lpad(short(n.bulk), 8), " -> ", rpad(short(r.bulk), 8),
        "   tail ", lpad(short(n.tail), 8), " -> ", rpad(short(r.tail), 8),
        "   rhat ", isnan(n.rhat) || isnan(r.rhat) ? "$(short(n.rhat)) -> $(short(r.rhat))" : string(r.rhat - n.rhat))
end
println("With `maxlag` at the chain's length, where it differs from the default:")
for row in rows
    r = row.library
    isequal(r.bulk, r.bulk_all) && isequal(r.tail, r.tail_all) && continue
    println(rpad(row.case.name, 16), rpad(string(row.kind), 14), lpad(row.seed, 5),
        "   bulk ", short(r.bulk), " -> ", short(r.bulk_all), "   tail ", short(r.tail), " -> ", short(r.tail_all))
end
println("wrote ", joinpath(OUT, "diagnostics_library_reference.jl"), " and ", joinpath(OUT, "draws.tsv"))
