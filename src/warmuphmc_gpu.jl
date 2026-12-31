"""
    WarmupHMCGPU(; chains=4, min_completed=3, seed=nothing, output=nothing, lanes=nothing,
        float_type=Float64, rhat_threshold=nothing, settings...)

A GPU sampler for BayesianRegressionModels' fixed-hyperparameter MCMC,
`brm_fixed_hyper_fit(WarmupHMCGPU(...), rk, start; ad_backend, device=:gpu)`.
It runs RKM's emitted WarmupHMC warm-up (`warmuphmc_method`) with its
completion quorum through `rkm_fits.run_fits`, on the free coordinates of the
problem, from the Julia process. Loading BayesianRegressionModels and
PythonCall activates the extension. Load the printer with
`using ReactiveKernelsJAX` before fitting. PythonCall must run a Python with JAX on the
accelerator: start Julia with `JULIA_CONDAPKG_BACKEND=Null`,
`JULIA_PYTHONCALL_EXE` set to that Python, and `JAX_PLATFORMS=cuda,cpu`.
RKM's Python driver also imports `treebars`: install Treebars.jl in the
Julia environment, whose `python` directory is then added to `sys.path`, or
put that directory on `PYTHONPATH`.

`settings` are `warmuphmc_prototype`'s keywords (`n_draws`, `segment_length`,
`segment_evaluations`, ...). Every chain starts at the problem's `position`
with a unit metric. `seed = nothing` draws the fit's seed from the `rng` BRM
passes. `output` is `run_fits`' checkpoint directory, a fresh temporary
directory by default, removed when the call returns; a named `output` is kept.
`lanes` is the number of concurrent chain lanes (default `chains`). The
sampler raises an error with the admitted and required counts if fewer than
`min_completed` chains pass admission. For a fit that meets its quorum, the
returned draws are the admitted chains' retained draws, one chain after
another; the result also carries every chain's outcome (see
`rkm_fits.SELECTION_WARNING`).

The result's `diagnostics` is the fit's report as the README describes it under
"What a fit's diagnostics say", with every chain counted from 1 as in `chains`.
If its `"status"` is not `"ok"`, the sampler warns and says why. One reason is an
R-hat above `rhat_threshold`, the runner's setting of that name; `nothing` keeps
the runner's default. Short chains can need a looser one: at an autocorrelation
of 0.5, 3 healthy chains with 20 coordinates were above 1.02 in 80 % of 200
simulated fits with 250 draws each, and in none with 1000. PythonCall's Python
needs the packages of `python/requirements-fits.txt`; without them no fit starts.
"""
struct WarmupHMCGPU
    chains::Int
    min_completed::Int
    seed::Union{Nothing,UInt32}
    output::Union{Nothing,String}
    lanes::Union{Nothing,Int}
    float_type::DataType
    rhat_threshold::Union{Nothing,Float64}
    settings::NamedTuple
    function WarmupHMCGPU(; chains::Integer=4, min_completed::Integer=3, seed=nothing,
            output=nothing, lanes=nothing, float_type::Type{<:Union{Float32,Float64}}=Float64,
            rhat_threshold::Union{Nothing,Real}=nothing, settings...)
        1 <= min_completed <= chains || throw(ArgumentError(
            "WarmupHMCGPU: need 1 <= min_completed <= chains, got $min_completed of $chains"))
        lanes === nothing || lanes >= 1 || throw(ArgumentError("WarmupHMCGPU: lanes must be positive"))
        rhat_threshold === nothing || 1 <= rhat_threshold < Inf || throw(ArgumentError(
            "WarmupHMCGPU: rhat_threshold must be finite and at least 1, got $rhat_threshold"))
        new(chains, min_completed, seed === nothing ? nothing : UInt32(seed),
            output === nothing ? nothing : String(output), lanes, float_type,
            rhat_threshold === nothing ? nothing : Float64(rhat_threshold), NamedTuple(settings))
    end
end

# Why the diagnostics of a fit do not read `ok`, or `nothing` if they do.
# `report` is the runner's (`python/rkm_diagnostics.py`), chains counted from 1.
function _diagnostics_warning(report)
    status = report["status"]
    status == "ok" && return nothing
    place(w) = haskey(w, "coordinate") ? "`$(w["coordinate"])`" : "the log density"
    number(x) = string(round(x; sigdigits=3))
    left_out = [left for left in get(report, "left_out", ()) if left["result"] in ("disagrees", "unchecked")]
    reasons = String[]
    if status == "error"
        text = "The report failed with $(report["error_type"]): $(report["error"])"
        # The runner's own text, as it stands.
        push!(reasons, occursin("chain", report["error"]) ? text * " (chains counted from 0)" : text)
    end
    status == "nonfinite" && push!(reasons, "A recorded draw of some chain is not finite.")
    rhat = get(report, "max_rhat", nothing)
    rhat === nothing || rhat <= report["rhat_threshold"] || push!(reasons,
        "R-hat of the kept chains is $(round(rhat; digits=4)) for $(place(report["worst"]["max_rhat"])), " *
        "above $(report["rhat_threshold"]).")
    haskey(report, "reason") && push!(reasons, "No R-hat of the returned draws: $(report["reason"]).")
    for (name, undefined) in sort!(collect(get(report, "undefined", ())); by=first)
        push!(reasons, "`$name` is undefined for $(place(undefined["first"])), the first of $(undefined["count"]).")
    end
    for left in left_out
        verdict = left["result"] == "disagrees" ? "disagrees" : "neither clearly agrees nor clearly disagrees"
        worst = left["worst"]
        shift = worst === nothing ? "." :
            ". Its largest shift is $(number(worst["shift"])), in the $(worst["measure"]) of $(place(worst))."
        push!(reasons, "Chain $(left["chain"]), left out unfinished with $(left["draws"]) draws, " *
            verdict * " with the kept chains" * shift)
    end
    isempty(left_out) || push!(reasons, "With `min_completed` equal to `chains`, no chain is left out, " *
        "but a single chain that fails then fails the fit.")
    string("The diagnostics of this fit read `", status, "`. The result's `diagnostics` has the whole report.",
        ("\n- " * reason for reason in reasons)...)
end
