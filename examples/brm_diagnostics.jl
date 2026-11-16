# julia --project=test examples/brm_diagnostics.jl <brm_sample.py output>
# Public API and array convention:
# https://turinglang.org/MCMCDiagnosticTools.jl/stable/#MCMCDiagnosticTools.ess_rhat
using JSON, MCMCDiagnosticTools, SHA

json_number(x) = isfinite(x) ? x : string(x)

# NumPy wrote C-order (draw, chain, coordinate); Julia reads coordinate first.
function read_draws(path, shape)
    draws, chains, dimension = Int.(shape)
    filesize(path) == 8draws * chains * dimension || error("draw file size differs from its recorded shape")
    raw = Array{Float64}(undef, dimension, chains, draws)
    read!(path, raw)
    permutedims(raw, (3, 2, 1))
end

# The draw file holds the admitted chains of a quorum run (all chains of a run
# without a quorum record). Per-chain totals are selected to match it.
admitted_values(run, key) = begin
    values = get(run, key, nothing)
    values === nothing || !haskey(run, "admitted_chains") ? values : values[Int.(run["admitted_chains"])]
end

# Reported, never judged: rank R-hat over every chain that retained all its
# draws, admitted or left out.
function all_full_chains(directory, run, samples)
    haskey(run, "left_out_chains") && !isempty(run["left_out_chains"]) || return nothing
    draws = size(samples, 1)
    apart = read_draws(joinpath(directory, "left-out-draws-$(run["seed"]).f64"), run["left_out_shape"])
    full = [j for (j, i) in enumerate(Int.(run["left_out_chains"]))
            if run["chains"][i]["retained_draws"] == draws]
    isempty(full) && return (; chains=size(samples, 2), max_rhat=nothing)
    combined = cat(samples, apart[:, full, :]; dims=2)
    (; chains=size(combined, 2), left_out=Int.(run["left_out_chains"])[full],
       max_rhat=json_number(maximum(ess_rhat(combined; kind=:rank).rhat)))
end

function diagnose_brm_runs(directory)
    directory = abspath(directory)
    runs = JSON.parsefile(joinpath(directory, "runs.json"))
    reports = map(runs) do run
        draws, chains, dimension = Int.(run["shape"])
        path = joinpath(directory, "draws-$(run["seed"]).f64")
        samples = read_draws(path, run["shape"])
        all(isfinite, samples) || error("nonfinite samples")
        diagnostics = ess_rhat(samples; kind=:rank)
        tail = ess(samples; kind=:tail)
        warmup_divergences = admitted_values(run, "warmup_divergences")
        sampling_divergences = admitted_values(run, "sampling_divergences")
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
            admitted_chains=get(run, "admitted_chains", nothing),
            left_out_chains=get(run, "left_out_chains", nothing),
            all_full_chains=all_full_chains(directory, run, samples),
            rhat=json_number.(diagnostics.rhat), bulk_ess=json_number.(diagnostics.ess),
            tail_ess=json_number.(tail))
        println("seed ", report.seed, ": max rank R-hat ", report.max_rhat,
            ", min bulk ESS ", report.min_bulk_ess, ", min tail ESS ", report.min_tail_ess,
            report.all_full_chains === nothing ? "" :
                ", all-full-chain max R-hat $(report.all_full_chains.max_rhat) over $(report.all_full_chains.chains) chains")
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
