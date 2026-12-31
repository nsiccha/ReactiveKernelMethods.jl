# Same model/data as BRM research/adaptive_centering/rk_panel.jl,
# landed as 82ee820c (candidate 9fc34fb9). Original script SHA256:
# 49c1384893ecb2d749da49505cb7fcf8cc3c8c3a2183988b01888b38775317ca.
# julia --project=test examples/panel_export.jl [--native-only] <new-output-dir>
# `export_brm_method` is the package's function. Its methods are there once
# BayesianRegressionModels, ReactiveKernelsPPL, WarmupHMC, Enzyme and
# LogDensityProblems are loaded.
# If including this file, load ReactiveKernelsJAX before calling export_panel with emit=true.
using BayesianRegressionModels, ReactiveKernelsPPL, ReactiveKernels
using ReactiveKernelMethods, WarmupHMC, LogDensityProblems, Random, Enzyme
using DifferentiationInterface: AutoEnzyme
using JSON
using Treebars: with_progress, snapshot_progress
using CategoricalArrays, Distributions, SHA
const PANEL_DEFINITION_SHA256 = bytes2hex(open(sha256, @__FILE__))

function panel(; G=12, n=30, seed=1)
    rng = Xoshiro(seed)
    level = 60 .+ 70 .* rand(rng, G)
    slope = 0.5 .* randn(rng, G, 3)
    g = repeat(1:G; inner=n)
    t = repeat(collect(range(-1.0, 1.0; length=n)), G)
    c1 = randn(rng, G * n); c2 = randn(rng, G * n)
    se = 0.3 .+ 0.3 .* rand(rng, G * n)
    y = level[g] .+ (1.0 .+ slope[g, 1]) .* t .+ (0.5 .+ slope[g, 2]) .* c1 .+
        (-0.3 .+ slope[g, 3]) .* c2 .+ se .* randn(rng, G * n)
    (; y, t, c1, c2, se, g=categorical(string.("g", lpad.(g, 2, '0'))))
end

function panel_model(df; intercept_scale=30.0, slope_scale=1.0,
        population_mean=0.0, population_scale=1.0)
    inputs = merge(df, (; intercept_scale, slope_scale, population_mean, population_scale))
    @brm inputs begin
        mu ~ 1 + t + c1 + c2 + (1 + t + c1 + c2 || g)
        effect(mu, :) ~ Normal(population_mean, population_scale)
        sd(mu, g, Intercept) ~ Exponential(intercept_scale)
        sd(mu, g, t) ~ Exponential(slope_scale)
        sd(mu, g, c1) ~ Exponential(slope_scale)
        sd(mu, g, c2) ~ Exponential(slope_scale)
        y .~ Normal.(mu, se)
    end
end

function export_panel(output; emit=true)
    ispath(output) && error("output already exists: $output")
    data = panel(; seed=1)
    fingerprint = (; sum_y=sum(data.y), first_y=first(data.y),
        sum_c1=sum(data.c1), sum_c2=sum(data.c2), sum_se=sum(data.se))
    expected = (33313.685919, 64.002679, 35.449970, 19.590428, 162.991494)
    all(isapprox(a, b; atol=5e-7, rtol=0) for (a, b) in zip(fingerprint, expected)) ||
        error("panel data differ from the recovered benchmark")
    rk = RKBRMI(panel_model(data))
    # The fixed tuning and start in benchmark/nuts use per-level coordinates.
    export_brm_method(output, rk; emit, kind=:warmuphmc, block_means=false,
        warmuphmc=(; centering=:adapt, n_draws=400))
    reference = (;
        benchmark="BRM research/adaptive_centering/rk_panel.jl", benchmark_commit="82ee820c",
        original_script_sha256="49c1384893ecb2d749da49505cb7fcf8cc3c8c3a2183988b01888b38775317ca",
        definition_sha256=PANEL_DEFINITION_SHA256, fingerprint,
        data_seed=1, seeds=collect(51:56), chains=4, draws=400,
        acceptance=(; max_rank_rhat=1.02, seeds=collect(51:56), chains="admitted (quorum 3 of 4)",
            draws=400, coordinates="all", decision="1dkj2yq",
            bound_decision="1lg10z2", delegated_by="0s2zkhm",
            earlier=(; seeds=[51, 52], chains="all four", schedule="fixed centering windows")),
        population_prior="Normal(0, 1), including the intercept",
        prior_inputs=(; intercept_scale=30.0, slope_scale=1.0,
            population_mean=0.0, population_scale=1.0),
        native_initialization="Uniform(-2,2) followed by WarmupHMC Pathfinder; initial control 0",
        native_completion="completion_warmup_mcmc, min_completed=3",
        method="WarmupHMCBundle with adaptive centring",
        historical_jax_initialization="Shared BRM prior-median point, independent chain keys 1000seed+i, initial control 0",
        historical_jax_completion="Per-chain convergence by WarmupHMC's marginal-scale test (at most 16 windows), terminal linear tuning, sampling rounds tested as WarmupHMC; quorum 3 of 4 with WarmupHMC's admission checks",
        historical=(; brm="0.2.263", warmuphmc="8e1d45a", reactivekernels="2971142",
            plain_rhat=[1.625, 1.719], wrapper_rhat=[1.010, 1.008], wrapper_bulk_ess=[622, 834]),
        current_native=(; brm="0.2.312", warmuphmc="68a6cc2", reactivekernels="c373b09",
            plain_rhat=[1.280, 1.574], wrapper_rhat=[1.015, 1.011], wrapper_bulk_ess=[1034, 1037]),
        exported_environment=(; julia=string(VERSION),
            brm=string(pkgversion(BayesianRegressionModels)),
            reactivekernels=string(pkgversion(ReactiveKernels)),
            warmuphmc=string(pkgversion(WarmupHMC)), enzyme=string(pkgversion(Enzyme))),
        note="The data and model match. Initialization, linear adaptation, evidence stream and completion policy differ. No native numeric acceptance threshold is waived by this export.")
    open(joinpath(output, "reference.json"), "w") do io
        JSON.print(io, reference)
    end
    println("Exact panel export: ", output)
    reference
end

if abspath(PROGRAM_FILE) == @__FILE__
    native_only = !isempty(ARGS) && first(ARGS) == "--native-only"
    if !native_only
        import ReactiveKernelsJAX
    end
    arguments = native_only ? ARGS[2:end] : ARGS
    length(arguments) == 1 || error("usage: panel_export.jl [--native-only] <new-output-dir>")
    export_panel(abspath(only(arguments)); emit=!native_only)
end
