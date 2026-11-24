"""
    WarmupHMCGPU(; chains=4, min_completed=3, seed=nothing, output=nothing, lanes=nothing,
        float_type=Float64, settings...)

A GPU sampler for BayesianRegressionModels' fixed-hyperparameter MCMC,
`brm_fixed_hyper_fit(WarmupHMCGPU(...), rk, start; ad_backend, device=:gpu)`.
It runs RKM's emitted WarmupHMC warm-up (`warmuphmc_method`) with its
completion quorum through `rkm_fits.run_fits`, on the free coordinates of the
problem, from the Julia process. Loading BayesianRegressionModels and
PythonCall activates it. PythonCall must run a Python with JAX on the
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
"""
struct WarmupHMCGPU
    chains::Int
    min_completed::Int
    seed::Union{Nothing,UInt32}
    output::Union{Nothing,String}
    lanes::Union{Nothing,Int}
    float_type::DataType
    settings::NamedTuple
    function WarmupHMCGPU(; chains::Integer=4, min_completed::Integer=3, seed=nothing,
            output=nothing, lanes=nothing, float_type::Type{<:Union{Float32,Float64}}=Float64,
            settings...)
        1 <= min_completed <= chains || throw(ArgumentError(
            "WarmupHMCGPU: need 1 <= min_completed <= chains, got $min_completed of $chains"))
        lanes === nothing || lanes >= 1 || throw(ArgumentError("WarmupHMCGPU: lanes must be positive"))
        new(chains, min_completed, seed === nothing ? nothing : UInt32(seed),
            output === nothing ? nothing : String(output), lanes, float_type, NamedTuple(settings))
    end
end
