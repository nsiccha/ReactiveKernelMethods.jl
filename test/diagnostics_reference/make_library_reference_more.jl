# A second record of MCMCDiagnosticTools, for two things that the first (make_library_reference.jl) does not have.
#
#   julia --startup-file=no --project=REPO/test make_library_reference_more.jl REPO OUT
#
# REPO is a checkout of ReactiveKernelMethods, as for the first. One file is written into the directory OUT,
# diagnostics_reference_values_more.jl, and nothing anywhere else. One process, seconds. ReactiveKernelMethods
# itself is not loaded.
#
# 1. One long chain, for the sum on the chains as given with every lag: the first record has a single chain of 50
#    draws only, and lags beyond 250 for four chains only.
#
# 2. The upper tail where the 95% quantile of all draws is one of the draws and Julia's `quantile` falls just below
#    it: the one place, besides values that never change, where the tail ESS of ReactiveKernelMethods'
#    src/diagnostics.jl is not the library's.
#
# The library marks a draw for the upper tail with `x .≤ quantile(x, 0.95)`. With `N` draws in all, Julia 1.10's
# `quantile` takes the position `N * 0.95 + (1 - 0.95)`. Where `N - 1` is a multiple of 20 that is a whole number,
# and the quantile is the draw there. In Float64 it comes out a last place below the whole number for 55 of the
# 100 such totals up to 2001 (41, 61, 101, 121, 541 to 1061 and 1541 to 2001). The quantile is then mixed from the
# draw and the one below it, mostly comes out just below the draw, and the draw is not marked. A later `quantile`
# takes the position in one rounding (`fma`, Statistics 1.11.5), which gives the whole number at every such total,
# so the difference is that of Julia 1.10: this script stops under another Julia.
using Dates
using Statistics
using MCMCDiagnosticTools

length(ARGS) == 2 || error("usage: julia --project=REPO/test make_library_reference_more.jl REPO OUT")
const REPO = abspath(ARGS[1])
const OUT = abspath(ARGS[2])
mkpath(OUT)
const LIBRARY = pkgversion(MCMCDiagnosticTools)
LIBRARY == v"0.3.20" || error("MCMCDiagnosticTools is $LIBRARY here, and the values are to be those of 0.3.20")
v"1.10" <= VERSION < v"1.11" || error("Julia is $VERSION here, and the position that `quantile` takes is to be 1.10's")

const STATISTICS = pkgversion(Statistics)

# `reference_draws`.
include(joinpath(REPO, "test", "diagnostics_reference.jl"))

# One chain of 2000 draws whose autocorrelation reaches beyond lag 250.
const LONG = [
    (name = "one long chain", chains = 1, draws = 2000,
     coordinates = [(kind = :slower, seed = 1901), (kind = :slower, seed = 1902)]),
]

# The seven numbers of the first record for one coordinate `v` of `m` chains of `n` draws, as its script takes them.
function seven_values(v, m, n)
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

# Totals at which Julia's position is below the whole number. Every such total is odd, so every chain has an odd
# number of draws, and the cut of a chain in two leaves out its middle draw, in the library and in the package.
const CASES = [
    (name = "upper tail, 41 draws", chains = 1, draws = 41,
     coordinates = [(kind = :normal, seed = 1806), (kind = :normal, seed = 1812)]),
    (name = "upper tail, 61 draws", chains = 1, draws = 61,
     coordinates = [(kind = :normal, seed = 1826), (kind = :normal, seed = 1831)]),
    (name = "upper tail, 561 draws", chains = 3, draws = 187,
     coordinates = [(kind = :normal, seed = 1843), (kind = :normal, seed = 1852)]),
]

# The library's numbers for one coordinate `v` of `m` chains of `n` draws, chain by chain.
#   draw, quantile   the draw at the 95% position, and what Julia's `quantile` gives there
#   marked           how many draws are at or below that quantile; `at_draw` how many are at or below the draw
#   bulk ... rhat    the library's defaults, as in make_library_reference.jl. No chain here reaches lag 250
#   lower, upper     its ESS of the values (`kind = :basic`) for the indicators as the definition has them: a
#                    draw at or below the draw at the 5% and at the 95% position
#   lower_library, upper_library   the same for the indicators that the library makes, with Julia's quantiles;
#                    its `tail` is the smaller of these two
function library_values(v, m, n)
    N = m * n
    mod(N - 1, 20) == 0 || error("the 95% position of $N draws is no whole number")
    x = reshape(v, n, m, 1)
    number(result) = Float64(only(result))
    basic(marked) = number(MCMCDiagnosticTools.ess(reshape(Float64.(marked), n, m, 1); kind = :basic))
    sorted = sort(v)
    low, high = sorted[1 + div(N - 1, 20)], sorted[1 + div(19 * (N - 1), 20)]
    (draw = high, quantile = quantile(v, 0.95), marked = count(v .<= quantile(v, 0.95)), at_draw = count(v .<= high),
     bulk = number(MCMCDiagnosticTools.ess(x; kind = :bulk)),
     tail = number(MCMCDiagnosticTools.ess(x; kind = :tail)),
     rhat = number(MCMCDiagnosticTools.rhat(x; kind = :rank)),
     basic = number(MCMCDiagnosticTools.ess(x; kind = :basic)),
     basic_whole = number(MCMCDiagnosticTools.ess(x; kind = :basic, split_chains = 1, maxlag = n)),
     lower = basic(v .<= low), upper = basic(v .<= high),
     lower_library = basic(v .<= quantile(v, 0.05)), upper_library = basic(v .<= quantile(v, 0.95)))
end

draws_of(case, c) = reference_draws(c.kind, case.chains, case.draws, c.seed)
long = [(; case, c.kind, c.seed, library = seven_values(draws_of(case, c), case.chains, case.draws))
        for case in LONG for c in case.coordinates]
rows = [(; case, c.kind, c.seed, library = library_values(draws_of(case, c), case.chains, case.draws))
        for case in CASES for c in case.coordinates]

target = joinpath(OUT, "diagnostics_reference_values_more.jl")
open(target, "w") do io
    for line in (
        "A second record of `ess` and `rhat` of MCMCDiagnosticTools $LIBRARY, with Julia $VERSION and its",
        "Statistics $STATISTICS, recorded on $(Dates.today()) in 64-bit arithmetic, on a processor that Julia names",
        "`$(Sys.CPU_NAME)`. Written by test/diagnostics_reference/make_library_reference_more.jl, which says what",
        "each field is. The draws are made by `reference_draws` of test/diagnostics_reference.jl.",
        "",
        "`DIAGNOSTICS_LONG_CHAIN`: one chain of 2000 draws, with the seven numbers of",
        "test/diagnostics_reference_values.jl.")
        println(io, rstrip("# " * line))
    end
    println(io, "const DIAGNOSTICS_LONG_CHAIN = [")
    for case in LONG
        println(io, "    (name = ", repr(case.name), ", chains = ", case.chains, ", draws = ", case.draws,
            ", coordinates = [")
        for row in long
            row.case === case || continue
            r = row.library
            println(io, "     (kind = ", repr(row.kind), ", seed = ", row.seed, ", bulk = ", repr(r.bulk),
                ", tail = ", repr(r.tail), ",")
            println(io, "      rhat = ", repr(r.rhat), ", bulk_all = ", repr(r.bulk_all),
                ", tail_all = ", repr(r.tail_all), ",")
            println(io, "      basic = ", repr(r.basic), ", basic_whole = ", repr(r.basic_whole), "),")
        end
        println(io, "    ]),")
    end
    println(io, "]")
    println(io)
    for line in (
        "`DIAGNOSTICS_TAIL_AT_A_DRAW`: where the 95% quantile of all draws is one of them and the `quantile` of",
        "Julia 1.10 falls just below it.",
        "`tail` is the library's tail ESS, and `upper_library` and `lower_library` are its ESS of the values for the",
        "two indicators that it makes: `tail` is the smaller of them. `upper` and `lower` are its ESS of the values",
        "for the indicators as the definition has them, with the draw at the 95% position marked. The tail ESS of",
        "src/diagnostics.jl is the smaller of those two, and is not the library's `tail` where `marked` is one",
        "below `at_draw`.")
        println(io, rstrip("# " * line))
    end
    println(io, "const DIAGNOSTICS_TAIL_AT_A_DRAW = [")
    name = nothing
    for row in rows
        if row.case.name != name
            isnothing(name) || println(io, "    ]),")
            name = row.case.name
            println(io, "    (name = ", repr(name), ", chains = ", row.case.chains, ", draws = ", row.case.draws,
                ", coordinates = [")
        end
        r = row.library
        println(io, "     (kind = ", repr(row.kind), ", seed = ", row.seed, ", draw = ", repr(r.draw),
            ", quantile = ", repr(r.quantile), ",")
        println(io, "      marked = ", r.marked, ", at_draw = ", r.at_draw, ", bulk = ", repr(r.bulk),
            ", tail = ", repr(r.tail), ",")
        println(io, "      rhat = ", repr(r.rhat), ", basic = ", repr(r.basic),
            ", basic_whole = ", repr(r.basic_whole), ",")
        println(io, "      lower = ", repr(r.lower), ", upper = ", repr(r.upper), ",")
        println(io, "      lower_library = ", repr(r.lower_library), ", upper_library = ", repr(r.upper_library), "),")
    end
    println(io, "    ]),")
    println(io, "]")
end

# On the terminal: the long chain's numbers, and for each coordinate of the tail whether the library leaves the
# draw out, its tail ESS, and the smaller ESS of the two indicators of the definition.
println("MCMCDiagnosticTools $LIBRARY, Julia $VERSION, Statistics $STATISTICS, processor $(Sys.CPU_NAME).")
for row in long
    r = row.library
    println(rpad(row.case.name, 23), row.case.chains, " x ", rpad(row.case.draws, 4), lpad(row.seed, 5),
        "   the values, chains as given: ", r.basic_whole, "   each chain in two, lags to 250: ", r.basic,
        "   bulk ", r.bulk, " and ", r.bulk_all, " with every lag   tail ", r.tail, " and ", r.tail_all)
end
for row in rows
    r = row.library
    place = r.quantile == r.draw ? "the draw" : r.quantile < r.draw ? "below the draw" : "above the draw"
    own = min(r.lower_library, r.upper_library)
    println(rpad(row.case.name, 23), row.case.chains, " x ", rpad(row.case.draws, 4), lpad(row.seed, 5),
        "   the quantile is ", place, ", marked ", r.marked, " of ", r.at_draw,
        "   the library's tail ", r.tail, r.tail == own ? " (the smaller of its two)" : " (NOT the smaller, $own)",
        "   by the definition's indicators ", min(r.lower, r.upper))
end
println("wrote ", target)
