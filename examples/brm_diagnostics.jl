# julia --project=test examples/brm_diagnostics.jl <brm_sample.py output>
# Public API and array convention:
# https://turinglang.org/MCMCDiagnosticTools.jl/stable/#MCMCDiagnosticTools.ess_rhat
using JSON, MCMCDiagnosticTools, SHA

json_number(x) = isfinite(x) ? x : string(x)

function diagnose_brm_runs(directory)
    directory = abspath(directory)
    runs = JSON.parsefile(joinpath(directory, "runs.json"))
    reports = map(runs) do run
        draws, chains, dimension = Int.(run["shape"])
        path = joinpath(directory, "draws-$(run["seed"]).f64")
        filesize(path) == 8draws * chains * dimension || error("draw file size differs from its recorded shape")
        # NumPy wrote C-order (draw, chain, coordinate); Julia reads coordinate first.
        raw = Array{Float64}(undef, dimension, chains, draws)
        read!(path, raw)
        samples = permutedims(raw, (3, 2, 1))
        all(isfinite, samples) || error("nonfinite samples")
        diagnostics = ess_rhat(samples; kind=:rank)
        tail = ess(samples; kind=:tail)
        warmup_divergences = get(run, "warmup_divergences", nothing)
        sampling_divergences = get(run, "sampling_divergences", nothing)
        if sampling_divergences !== nothing
            length(sampling_divergences) == chains || error("one divergence total per chain is required")
            all(n -> n isa Integer && 0 <= n <= draws, sampling_divergences) ||
                error("invalid sampling divergence total")
        end
        report = (; seed=run["seed"], shape=run["shape"],
            draws_sha256=bytes2hex(open(sha256, path)), provenance=run["provenance"],
            max_rhat=json_number(maximum(diagnostics.rhat)),
            min_bulk_ess=json_number(minimum(diagnostics.ess)),
            min_tail_ess=json_number(minimum(tail)),
            warmup_divergences, sampling_divergences,
            sampling_divergent_fraction=sampling_divergences === nothing ? nothing :
                sum(sampling_divergences) / (draws * chains),
            nonfinite_diagnostics=count(!isfinite, diagnostics.rhat),
            rhat=json_number.(diagnostics.rhat), bulk_ess=json_number.(diagnostics.ess),
            tail_ess=json_number.(tail))
        println("seed ", report.seed, ": max rank R-hat ", report.max_rhat,
            ", min bulk ESS ", report.min_bulk_ess, ", min tail ESS ", report.min_tail_ess)
        report
    end
    open(joinpath(directory, "diagnostics.json"), "w") do io
        JSON.print(io, reports)
    end
    reports
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: brm_diagnostics.jl <sampling-output>")
    diagnose_brm_runs(only(ARGS))
end
