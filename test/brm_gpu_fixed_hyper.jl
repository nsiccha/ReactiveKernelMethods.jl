# BRM's fixed-hyperparameter MCMC on a GPU from Julia (`WarmupHMCGPU`), through
# the BayesianRegressionModels + PythonCall extension. Runs only when
# RKM_GPU_TESTS is set: PythonCall must host a Python with JAX on a GPU
# (JULIA_CONDAPKG_BACKEND=Null, JULIA_PYTHONCALL_EXE), under a GPU slot.
using Test, Distributions, CategoricalArrays, LogDensityProblems, Random
using BayesianRegressionModels, ReactiveKernelMethods, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
import ReactiveKernelsJAX
using DifferentiationInterface: AutoEnzyme
import Enzyme

if !haskey(ENV, "RKM_GPU_TESTS")
    @testset "BRM fixed-hyper GPU sampler" begin
        @test_skip "set RKM_GPU_TESTS (with PythonCall on a JAX GPU Python) to run"
    end
else
    using PythonCall
    @testset "BRM fixed-hyper GPU sampler" begin
        rng = Xoshiro(11)
        groups = repeat(["a", "b", "c", "d", "e"], inner=6)
        level = Dict("a" => 0.5, "b" => 1.0, "c" => 1.4, "d" => 2.1, "e" => 2.6)
        data = (; y=[level[g] + 0.3randn(rng) for g in groups], g=categorical(groups))
        rk = RKBRMI(@brm data begin
            mu ~ 1 + (1 | g)
            effect(mu, Intercept) ~ Normal(1.5, 2)
            sd(:, g) ~ Exponential(1)
            y .~ Normal.(mu, 0.3)
        end)
        ad_backend = AutoEnzyme(; mode=Enzyme.Reverse)
        start = brm_start(rk, (;); base=:prior_median)
        sampler = WarmupHMCGPU(; chains=4, min_completed=3, n_draws=64, segment_length=16,
            segment_evaluations=256, max_tree_depth=6, rhat_threshold=1.2)
        for fixed in (brm_hyperparameters(rk), ())
            fit = brm_fixed_hyper_fit(sampler, rk, start; ad_backend, device=:gpu, fixed, rng=Xoshiro(3))
            p = fit.problem
            @test fit.execution.device === :gpu && fit.execution.backend === :jax
            @test !isempty(fit.execution.device_name)
            @test fit.execution.compile_seconds >= 0 && fit.execution.compute_seconds > 0
            @test length(fit.execution.chains) >= 3
            # 64 draws a chain are few: the report need not read `ok`, and then the fit warns.
            @test fit.execution.diagnostics["admitted_chains"] == fit.execution.chains
            @test fit.execution.diagnostics["rhat_threshold"] == 1.2
            @test fit.execution.diagnostics["status"] in ("ok", "disagree", "unchecked")
            @test size(fit.draws) == (length(p.point), sum(fit.execution.lengths))
            @test all(fit.draws[p.fixed, :] .== p.point[p.fixed])
            @test all(isfinite, fit.draws) && any(fit.draws[p.free, 2:end] .!= fit.draws[p.free, 1:end-1])
            native = [LogDensityProblems.logdensity(p.target, u) for u in eachcol(fit.draws)]
            @test maximum(abs.(native .- fit.execution.log_density)) <= 1e-9 * max(1.0, maximum(abs, native))
            println("fixed=", length(p.fixed), " free=", length(p.free), " chains=", fit.execution.chains,
                " draws=", size(fit.draws, 2), " on ", fit.execution.device_name,
                ", compile seconds ", fit.execution.compile_seconds, ", device seconds ", fit.execution.compute_seconds,
                ", largest density difference ", maximum(abs.(native .- fit.execution.log_density)))
        end
    end
end
