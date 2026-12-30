# What Julia's GPU sampler says of a fit's diagnostics, without a card and
# without a fit: `python/rkm_diagnostics.py` judges written draws, and the
# extension reads its report. Needs PythonCall with a Python that has JAX and
# the packages of python/requirements-fits.txt.
module GPUDiagnosticsTests
using Test, PythonCall, Random, ReactiveKernelMethods, BayesianRegressionModels

const EXT = Base.get_extension(ReactiveKernelMethods, :ReactiveKernelMethodsBRMPythonCallExt)
const NAMES = ["a", "b"]

# A trace of `retained_trace`: draws × coordinates of the chains one after another.
trace(np, chains, draws; density=0) = pydict(; draws=np.array(reduce(vcat, draws)), chains=pylist(chains),
    log_density=np.array(vec(-sum(abs2, reduce(vcat, draws); dims=2) ./ 2) .+ density), lengths=pylist(size.(draws, 1)))

# The R-hat threshold with which the runner judges this sampler's fits, by the runner's own signature.
function threshold(sampler)
    signature = pyimport("inspect").signature(pyimport("rkm_bundle").WarmupHMCBundle)
    bound = EXT._bundle((; bundle=(; WarmupHMCBundle=signature.bind)), "export", sampler)
    bound.apply_defaults()
    pyconvert(Float64, bound.arguments["rhat_threshold"])
end

# The runner's attempt for `kept` chains 0, 1, ... and then the chains `left`, all of `status`, with a log density
# that is off by `density`.
function attempt(kept, left...; finite=true, status="unfinished", density=0, sampler=WarmupHMCGPU())
    np, diagnostics = pyimport("numpy"), pyimport("rkm_diagnostics")
    all_draws = trace(np, 0:length(kept)-1, kept)
    all_draws["left_out"] = pylist([pydict(; chain=c, status, draws=size(draws, 1), divergences=0,
        trace=status == "unfinished" ? trace(np, [c], [draws]; density) : nothing)
        for (c, draws) in zip(length(kept):length(kept)+length(left)-1, left)])
    patch = pyimport("unittest.mock").patch.object(diagnostics, "retained_trace",
        return_value=pytuple((all_draws, finite, 0)))
    patch.start()
    try
        pydict(; diagnostics=diagnostics.diagnose_retained(nothing, "fit", pydict(), pylist(NAMES),
            threshold(sampler)))
    finally
        patch.stop()
    end
end

# The report that the sampler returns, and the lines of its warning (none without one).
function judge(attempt)
    logs, report = Test.collect_test_logs(() -> EXT._diagnostics(attempt))
    @test length(logs) <= 1 && all(log -> log.level == Base.CoreLogging.Warn, logs)
    report, isempty(logs) ? String[] : split(only(logs).message, "\n")
end
first_line(status) =
    "The diagnostics of this fit read `$status`. The result's `diagnostics` has the whole report."
const KEEP_ALL = "- With `min_completed` equal to `chains`, no chain is left out, but a single chain that " *
    "fails then fails the fit."

@testset "Julia's GPU sampler warns of diagnostics that do not read ok" begin
    @test EXT !== nothing
    EXT._python_path(joinpath(pkgdir(ReactiveKernelMethods), "python"))
    rng = Xoshiro(1)
    kept = [randn(rng, 400, 2) for _ in 1:3]
    left = randn(rng, 200, 2)

    report, lines = judge(attempt(kept, left))
    @test isempty(lines) && report["status"] == "ok" && report["max_rhat"] isa Float64
    @test report["admitted_chains"] == [1, 2, 3]
    @test only(report["left_out"])["chain"] == 4 && only(report["left_out"])["result"] == "agrees"

    # The left-out chain is in another mode of `b`.
    report, lines = judge(attempt(kept, left .+ [0 6]))
    @test report["status"] == "disagree" && only(report["left_out"])["worst"]["coordinate"] == "b"
    shift = round(only(report["left_out"])["worst"]["shift"]; sigdigits=3)
    @test shift > 1.5 && lines == [first_line("disagree"),
        "- Chain 4, left out unfinished with 200 draws, disagrees with the kept chains. " *
        "Its largest shift is $shift, in the location of `b`.", KEEP_ALL]

    # Too few draws to compare.
    report, lines = judge(attempt(kept, left[1:5, :]))
    @test report["status"] == "unchecked" && lines == [first_line("unchecked"),
        "- Chain 4, left out unfinished with 5 draws, neither clearly agrees nor clearly disagrees " *
        "with the kept chains.", KEEP_ALL]

    # Two chains are left out, and one is in another mode that only the log density shows.
    report, lines = judge(attempt(kept, left, left[1:5, :]; density=20))
    @test [entry["chain"] for entry in report["left_out"]] == [4, 5] && length(lines) == 4
    @test startswith(lines[2], "- Chain 4, left out unfinished with 200 draws, disagrees") &&
        endswith(lines[2], ", in the location of the log density.")
    @test startswith(lines[3], "- Chain 5, left out unfinished with 5 draws, neither") && lines[4] == KEEP_ALL

    # The kept chains disagree. The runner writes an infinite R-hat as a text.
    chains = [kept[1], kept[2], kept[3] .+ [1.5 0]]
    apart = attempt(chains, left; status="stuck_stepsize")
    report, lines = judge(apart)
    @test only(report["left_out"])["result"] === nothing
    rhat, default = round(report["max_rhat"]; digits=4), threshold(WarmupHMCGPU())
    @test report["rhat_threshold"] == default && rhat > default
    @test lines == [first_line("disagree"), "- R-hat of the kept chains is $rhat for `a`, above $default."]
    # A looser threshold judges the same draws `ok`, and a stricter one is named in the warning.
    report, lines = judge(attempt(chains, left; status="stuck_stepsize", sampler=WarmupHMCGPU(; rhat_threshold=2)))
    @test isempty(lines) && report["status"] == "ok" && report["rhat_threshold"] == 2
    @test round(report["max_rhat"]; digits=4) == rhat
    _, lines = judge(attempt(chains, left; status="stuck_stepsize", sampler=WarmupHMCGPU(; rhat_threshold=1.01)))
    @test lines[2] == "- R-hat of the kept chains is $rhat for `a`, above 1.01."
    @test_throws ArgumentError WarmupHMCGPU(; rhat_threshold=0.9)
    apart["diagnostics"]["max_rhat"] = "Infinity"
    report, lines = judge(apart)
    @test report["max_rhat"] == Inf && lines[2] == "- R-hat of the kept chains is Inf for `a`, above $default."

    _, lines = judge(attempt(kept[1:1], left))
    @test lines[1] == first_line("unavailable") &&
        startswith(lines[2], "- No R-hat of the returned draws: requires at least two admitted chains")
    still = [hcat(ones(400), draws[:, 2]) for draws in kept]
    _, lines = judge(attempt(still, hcat(ones(200), left[:, 2])))
    @test lines[1] == first_line("unavailable") && "- `max_rhat` is undefined for `a`, the first of 1." in lines
    _, lines = judge(attempt(kept, left; finite=false))
    @test lines == [first_line("nonfinite"), "- A recorded draw of some chain is not finite."]
    broken = [kept[1], kept[2], vcat([NaN 0], kept[3][2:end, :])]
    _, lines = judge(attempt(broken, left; status="stuck_stepsize", finite=false))
    @test lines == [first_line("nonfinite"), "- A recorded draw of some chain is not finite.",
        "- No R-hat of the returned draws: nonfinite retained draws."]
    failed = pydict(; status="error", error_type="ValueError", error="no draws")
    report, lines = judge(pydict(; diagnostics=failed))
    @test lines == [first_line("error"), "- The report failed with ValueError: no draws"]
    @test keys(report) == Set(["status", "error_type", "error"])
    failed["error"] = "chain 2 of fit 'x': invalid trace count 9"
    @test endswith(judge(pydict(; diagnostics=failed))[2][2], "invalid trace count 9 (chains counted from 0)")
end

@testset "A fit whose chains disagree gives a Julia user one warning" begin
    py = EXT._python()
    EXT._python_path(@__DIR__)
    unittest, warnings, written = pyimport("unittest"), pyimport("warnings"), pyimport("fit_draws_report")
    tests = unittest.defaultTestLoader.loadTestsFromModule(written)
    @test pyconvert(Int, tests.countTestCases()) >= 6
    @test pyconvert(Bool, unittest.TextTestRunner().run(tests).wasSuccessful())
    mktempdir() do dir
        output = joinpath(dir, "fits")
        written.write_fits(output)
        ledger = py.fits.finalize_fit_diagnostics(output)
        # How many warnings of Python's `read` raises.
        count_warnings(read) = pywith(warnings.catch_warnings(; record=true)) do caught
            warnings.simplefilter("always")
            read()
            pylen(caught)
        end
        @test count_warnings(() -> py.fits.admitted_draws(output, "apart")) == 1
        @test count_warnings(() -> EXT._read_gpu_draws(py, output, "apart", ledger)) == 0
        report, lines = judge(ledger["attempts"]["apart"])
        @test report["status"] == "disagree" && lines[1] == first_line("disagree")
    end
end

@testset "Julia's GPU sampler names the packages that its Python lacks" begin
    fits = EXT._python().fits
    @test EXT._check_packages(fits) === nothing
    # The tests compare with BlackJAX. A fit runs without it.
    @test !pyin("blackjax", fits._runner_packages())
    # What the check throws if Python raises `failure` where it looks up a package's version.
    function thrown(failure)
        patch = pyimport("unittest.mock").patch("importlib.metadata.version", side_effect=failure)
        patch.start()
        try
            EXT._check_packages(fits)
            nothing
        catch err
            err
        finally
            patch.stop()
        end
    end
    err = thrown(pyimport("importlib.metadata").PackageNotFoundError("arviz-stats"))
    @test err isa ArgumentError && occursin("No package metadata was found for arviz-stats", err.msg)
    @test occursin("`$(pyimport("sys").executable) -m pip install -r ", err.msg)
    # Any other failure keeps Python's own words.
    @test thrown(pybuiltins.OSError("no such device")) isa PyException
end
end
