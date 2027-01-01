# Times the diagnostics of saved draws: `ess_rhat_method` as compiled Julia, beside MCMCDiagnosticTools on the same
# draws, and writes what the JAX part (time_jax.py) reads.
#
#   julia --startup-file=no -t1 --project=test benchmark/diagnostics/time.jl [directory]
#   $PYTHON benchmark/diagnostics/time_jax.py directory
#
# One process, one thread, BLAS on one thread. 4 chains of 1,000 draws in 100 coordinates, `Float64`. Coordinates
# 1 to 50 are independent standard normal draws and 51 to 100 an AR(1) process with coefficient 0.9, so that both
# ways of the autocovariances run: the direct products of a sequence that ends early, and the FFT.
#
# It prints one Markdown table. For the method: the time to build it, to prepare it, of its first call, and of a
# later call the smallest time out of five with that call's bytes and allocations. Then the first and a later call
# of `worst_ess_rhat` as a plain function, and of MCMCDiagnosticTools' `ess` (bulk and tail) and `rhat`.
#
# Nothing is held to a recorded value here; test/diagnostics.jl does that. The ESS of this package is the library's
# rule with every lag summed, where the library's default ends at lag 250. So the library's `ess` is called both
# ways: with its default, and with `maxlag = DRAWS`. The library then ends at a last lag of its own, four below the
# length of a half chain (`DRAWS ÷ 2 - 4`), which is this package's last lag too. That is what the table calls
# every lag, and it is the pair to this package's numbers. These calls come after the default ones, so their first
# call compiles only what is left.
#
# With a directory it also emits the method's JAX modules for `Float64` and for `Float32`, times the emission, and
# writes them there with the draws. time_jax.py then times them on the device its JAX uses.
using LinearAlgebra, Printf, Random
using ReactiveKernelMethods
import ReactiveKernels, MCMCDiagnosticTools

LinearAlgebra.BLAS.set_num_threads(1)

const COORDINATES, CHAINS, DRAWS = 100, 4, 1000

# A coordinate a row and the chains side by side, as `worst_ess_rhat` takes them.
function benchmark_draws(d, chains, n; coefficient=0.9, seed=20261223)
    rng = Xoshiro(seed)
    draws = Matrix{Float64}(undef, d, chains * n)
    for j in 1:d, c in 1:chains
        x = randn(rng)
        for i in 1:n
            x = j <= d ÷ 2 ? randn(rng) : coefficient * x + sqrt(1 - coefficient^2) * randn(rng)
            draws[j, (c - 1) * n + i] = x
        end
    end
    draws
end

# Of five later calls the fastest: its time, bytes and number of allocations.
function later(f; repeats=5)
    GC.gc()
    best = (; time=Inf, bytes=0, allocations=0)
    for _ in 1:repeats
        s = @timed f()
        s.time < best.time && (best = (; s.time, s.bytes, allocations=Base.gc_alloc_count(s.gcstats)))
    end
    best
end

seconds(t) = @sprintf("%.3f", t)
milliseconds(t) = @sprintf("%.3f", 1000 * t)
row(what, build, prepare, first, l) = println("| ", what, " | ", build, " | ", prepare, " | ", seconds(first), " | ",
    milliseconds(l.time), " | ", l.bytes, " | ", l.allocations, " |")

draws = benchmark_draws(COORDINATES, CHAINS, DRAWS)
counted = fill(true, CHAINS)

println("Julia ", VERSION, ", ", Threads.nthreads(), " thread, BLAS threads ", LinearAlgebra.BLAS.get_num_threads(),
    ", ", Sys.CPU_NAME)
println("ReactiveKernelMethods ", pkgversion(ReactiveKernelMethods), ", ReactiveKernels ", pkgversion(ReactiveKernels),
    ", MutatingFunctions ", pkgversion(ReactiveKernelMethods.MutatingFunctions), ", MCMCDiagnosticTools ",
    pkgversion(MCMCDiagnosticTools))
println(CHAINS, " chains of ", DRAWS, " draws in ", COORDINATES, " coordinates, Float64")
println()

build = @elapsed look = ess_rhat_method(; draws, counted)
prepare = @elapsed prepared = prepare_julia(look)
first_call = @elapsed result = transition!(prepared; draws, n=DRAWS)
method_later = later(() -> transition!(prepared; draws, n=DRAWS))

plain_first = @elapsed plain = worst_ess_rhat(draws, counted, DRAWS)
plain_later = later(() -> worst_ess_rhat(draws, counted, DRAWS))

# MCMCDiagnosticTools takes draws x chains x coordinates.
x = permutedims(reshape(draws, COORDINATES, DRAWS, CHAINS), (2, 3, 1))
bulk_first = @elapsed bulk = MCMCDiagnosticTools.ess(x)
bulk_later = later(() -> MCMCDiagnosticTools.ess(x))
tail_first = @elapsed tail = MCMCDiagnosticTools.ess(x; kind=:tail)
tail_later = later(() -> MCMCDiagnosticTools.ess(x; kind=:tail))
# Every lag: the library bounds `maxlag` by four below the length of a half chain, as this package does.
bulk_all_first = @elapsed bulk_all = MCMCDiagnosticTools.ess(x; maxlag=DRAWS)
bulk_all_later = later(() -> MCMCDiagnosticTools.ess(x; maxlag=DRAWS))
tail_all_first = @elapsed tail_all = MCMCDiagnosticTools.ess(x; kind=:tail, maxlag=DRAWS)
tail_all_later = later(() -> MCMCDiagnosticTools.ess(x; kind=:tail, maxlag=DRAWS))
rhat_first = @elapsed rhat = MCMCDiagnosticTools.rhat(x)
rhat_later = later(() -> MCMCDiagnosticTools.rhat(x))

println("| what | build (s) | prepare (s) | first call (s) | later call (ms) | bytes of a later call | allocations |")
println("|---|---|---|---|---|---|---|")
row("`ess_rhat_method`, compiled Julia", seconds(build), seconds(prepare), first_call, method_later)
row("`worst_ess_rhat`, the plain function", "", "", plain_first, plain_later)
row("MCMCDiagnosticTools `ess`, bulk", "", "", bulk_first, bulk_later)
row("MCMCDiagnosticTools `ess`, tail", "", "", tail_first, tail_later)
row("MCMCDiagnosticTools `ess`, bulk, every lag", "", "", bulk_all_first, bulk_all_later)
row("MCMCDiagnosticTools `ess`, tail, every lag", "", "", tail_all_first, tail_all_later)
row("MCMCDiagnosticTools `rhat`", "", "", rhat_first, rhat_later)
println()
println("Time to the method's first result (build, prepare, first call): ", seconds(build + prepare + first_call), " s")
println("MCMCDiagnosticTools, the three later calls together: ",
    milliseconds(bulk_later.time + tail_later.time + rhat_later.time), " ms; with every lag: ",
    milliseconds(bulk_all_later.time + tail_all_later.time + rhat_later.time), " ms")
println()
println("Results. The method: bulk ", result.ess_bulk, ", tail ", result.ess_tail, ", R-hat ", result.rhat,
    ", finite ", result.finite)
println("         The plain function: ", plain)
println("         MCMCDiagnosticTools, chains split, lags to 250: smallest bulk ", minimum(bulk), ", smallest tail ",
    minimum(tail), ", largest R-hat ", maximum(rhat))
println("         MCMCDiagnosticTools, chains split, every lag: smallest bulk ", minimum(bulk_all), ", smallest tail ",
    minimum(tail_all))

if !isempty(ARGS)
    import ReactiveKernelsJAX
    directory = mkpath(ARGS[1])
    emit64 = @elapsed source64 = jax_source(look)
    single = ess_rhat_method(; draws=Float32.(draws), counted)
    emit32 = @elapsed source32 = jax_source(single)
    write(joinpath(directory, "diagnostics_method.py"), source64)
    write(joinpath(directory, "diagnostics_method_single.py"), source32)
    write(joinpath(directory, "draws.f64"), draws)          # column by column, little-endian Float64
    write(joinpath(directory, "case.json"),
        "{\"coordinates\": $COORDINATES, \"chains\": $CHAINS, \"draws\": $DRAWS}\n")
    println()
    println("JAX modules emitted: Float64 in ", seconds(emit64), " s, Float32 in ", seconds(emit32), " s, written to ",
        directory)
end
