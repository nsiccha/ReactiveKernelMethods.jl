# Run in the BRM + PythonCall test environment with a CUDA-enabled JAX Python.
module BRMGPUStationTests
using Test, Random, Distributions
using DifferentiationInterface: AutoEnzyme
import Enzyme
using BayesianRegressionModels, ReactiveKernelMethods, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels, PythonCall
const BRM = BayesianRegressionModels

# Recurse through checkpoints, including the compact low-rank operators, whose
# matrix interface deliberately does not materialize their precision or root.
function compare_state(actual, reference)
    @test typeof(actual) === typeof(reference)
    if reference isa Union{BRM._BRMSVIUnitRoot, BRM._BRMSVIUnitPrecision}
        compare_state(actual.factor, reference.factor)
    elseif reference isa AbstractArray{<:AbstractFloat} || reference isa AbstractFloat
        @test size(actual) == size(reference)
        @test all(isapprox.(actual, reference; atol=1e-9, rtol=1e-9, nans=true))
    elseif reference isa AbstractArray
        @test axes(actual) == axes(reference)
        foreach(compare_state, actual, reference)
    elseif reference isa Union{AbstractString,Symbol,Number,Type,Function} || fieldcount(typeof(reference)) == 0
        @test isequal(actual, reference)
    else
        for name in fieldnames(typeof(reference))
            @testset "$name" begin
                compare_state(getfield(actual, name), getfield(reference, name))
            end
        end
    end
end

function check()
    g = repeat(1:5, inner=6)
    data = (; g, y=repeat([-0.5, 0.4, 0.7, 1.6, 2.0], inner=6) + 0.2randn(Xoshiro(17), 30))
    rk = RKBRMI(@brm data begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(0, 2)
        sd(:, g) ~ Exponential(1)
        y .~ Normal.(mu, 0.3)
    end)
    ad_backend = AutoEnzyme(; mode=Enzyme.Reverse)
    for dense_limit in (64, 0)
        prefix = brm_svi_fit(rk; device=:cpu, ad_backend, subject_group=:g,
            unit_dense_limit=dense_limit, unit_rank=1, family=BRM.LowRankGlobal(1),
            batch_size=3, rng=Xoshiro(42), stop_after=2, ndraws=0, threads=1)
        model = prefix.diagnostics.model
        checkpoint = brm_svi_optimizer_checkpoint(prefix)
        @test (first(checkpoint.run.q.unit_opt) === nothing) == (dense_limit == 64)
        function resume(device)
            saved = typeof(checkpoint)[]
            result = brm_svi_resume(model, checkpoint; device, stop_after=3,
                checkpoint_every=1, ndraws=0, threads=1) do value
                push!(saved, value)
            end
            @test result.diagnostics.execution.device === device
            @test [s.run.iteration for s in saved] == [3, 4, 5]
            saved
        end
        native, gpu = resume(:cpu), resume(:gpu)
        for (actual, expected) in zip(gpu, native)
            @testset "dense limit $dense_limit, iteration $(actual.run.iteration)" begin
                compare_state(actual.run, expected.run)
                @test rand(copy(actual.run.rng), UInt64, 64) == rand(copy(expected.run.rng), UInt64, 64)
            end
        end
    end
end

@testset "BRM station GPU optimizer checkpoints and Julia callbacks" begin
    if haskey(ENV, "RKM_GPU_TESTS")
        check()
    else
        @test_skip "set RKM_GPU_TESTS to run on CUDA"
    end
end
end
