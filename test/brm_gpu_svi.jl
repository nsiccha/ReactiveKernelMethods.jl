# Run in the BRM + PythonCall test environment with a CUDA-enabled JAX Python.
module BRMGPUStationTests
using Test, Random, Distributions
using DifferentiationInterface: AutoEnzyme
import Enzyme
using BayesianRegressionModels, ReactiveKernelMethods, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels, PythonCall
import ReactiveKernelsJAX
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

function sparse_fit(model, promoted, device; stop_after=9, unit_reoptimize=0)
    # Short windows reach the scale-relative steps before the resume.
    brm_svi_fit(model; device, global_coordinates=promoted, unit_reoptimize,
        family=BRM.LowRankGlobal(1), unit_sampling=:work, batch_size=3,
        centering=BRM.LearnedCentering(; delay=false), stationarity=false,
        window=2, min_windows=2, patience=1, trend_windows=0, restore_best=false,
        settle_windows=2, polish_windows=16, rng=Xoshiro(42), stop_after, ndraws=0, threads=1)
end

function check_sparse(model, units; unit_reoptimize=0)
    # Promote two random intercepts. Each now has just one reader, while
    # the remaining stations retain their local factors.
    promoted = vcat(units[1:2]...)
    fit(device) = sparse_fit(model, promoted, device; unit_reoptimize)
    cpu, gpu = fit(:cpu), fit(:gpu)
    @test gpu.diagnostics.execution.device === :gpu
    @test gpu.diagnostics.execution.backend === :jax
    @test !isempty(gpu.diagnostics.execution.device_name)
    @test sort(gpu.diagnostics.sparse_globals.coordinates) == sort(promoted)
    reference, checkpoint = brm_svi_optimizer_checkpoint.((cpu, gpu))
    @test checkpoint.controls.unit_reoptimize == unit_reoptimize
    if unit_reoptimize > 0
        @test checkpoint.controls.reoptimize_newton
        @test checkpoint.run.unit_gradient_calls > 2sum(checkpoint.run.sampling.visits)
    end
    q, a = checkpoint.run.q, checkpoint.run.adam
    @test length(a.m) == length(a.v) == 2length(q.μ) + length(q.Β) + size(q.Β, 2)
    @test any(checkpoint.run.sites.seen)
    @test any(!iszero, checkpoint.run.sites.pull_sum)
    compare_state(checkpoint.run, reference.run)
    function resume(device, start)
        saved = []
        brm_svi_resume(model, start; device, stop_after=3, checkpoint_every=1,
                       ndraws=0, threads=1) do value
            push!(saved, value.run)
        end
        @test [r.iteration for r in saved] == [10, 11, 12]
        saved
    end
    native, resumed = resume(:cpu, reference), resume(:gpu, checkpoint)
    for (actual, expected) in zip(resumed, native)
        compare_state(actual, expected)
        @test rand(copy(actual.rng), UInt64, 64) == rand(copy(expected.rng), UInt64, 64)
    end
end

function station_model(data)
    @brm data begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(0, 2)
        sd(:, g) ~ Exponential(1)
        y .~ Normal.(mu, 0.3)
    end
end

function check_streaming(prefix, ad_backend)
    prior = brm_svi_checkpoint(prefix)
    # Units 5 and 2 return in a different order. Unit 6 has no saved factor.
    @test haskey(prior.units, 5) && haskey(prior.units, 2) && !haskey(prior.units, 6)
    @test any(isfinite, prior.units[5].centering)
    data = (; g=repeat([5, 2, 6], inner=4), y=randn(Xoshiro(72), 12))
    fit(device) = brm_svi_fit(prior, station_model(data); device, ad_backend, subject_group=:g,
        batch_size=2, rng=Xoshiro(77), stop_after=4, ndraws=0, threads=1)
    cpu, gpu = fit(:cpu), fit(:gpu)
    @test gpu.diagnostics.execution.device === :gpu
    @test length(gpu.diagnostics.units) == 3
    native, saved = brm_svi_optimizer_checkpoint.((cpu, gpu))
    @test saved.previous !== nothing
    compare_state(saved.run, native.run)
    resume(device, checkpoint) = brm_svi_resume(cpu.diagnostics.model, checkpoint; device,
        stop_after=2, ndraws=0, threads=1)
    native, saved = brm_svi_optimizer_checkpoint.((resume(:cpu, native), resume(:gpu, saved)))
    @test saved.run.iteration == 6
    compare_state(saved.run, native.run)
    @test rand(copy(saved.run.rng), UInt64, 64) == rand(copy(native.run.rng), UInt64, 64)
end

# Two correlated coefficients per subject, so that centering moves a block of
# two cells by a learned correlation. The second window brings four subjects
# back with their saved conditionals and controls, and one that is new.
function correlated_model(data)
    @brm data begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 + x | p | subject)
        y .~ Normal.(mu, sigma)
    end
end

function check_correlated(ad_backend)
    rng = Xoshiro(1)
    data = (; subject=repeat(["s$i" for i in 1:5], inner=4), x=randn(rng, 20), y=randn(rng, 20))
    options = (; ad_backend, subject_group=:subject, batch_size=3, stop_after=4, ndraws=0, threads=1)
    function compare(cpu, gpu)
        @test gpu.diagnostics.execution.device === :gpu
        native, saved = brm_svi_optimizer_checkpoint.((cpu, gpu))
        @test saved.run.iteration == 4
        compare_state(saved.run, native.run)
    end
    fit(device) = brm_svi_fit(RKBRMI(correlated_model(data)); device, options...,
        centering=BRM.LearnedCentering(; delay=false), rng=Xoshiro(3))
    cpu = fit(:cpu)
    compare(cpu, fit(:gpu))
    prior = brm_svi_checkpoint(cpu)
    @test all(u -> count(isfinite, u.centering) == 2, values(prior.units))
    later = merge(data, (; subject=replace(data.subject, "s1" => "s9")))
    @test haskey(prior.units, "s2") && !haskey(prior.units, "s9")
    window(device) = brm_svi_fit(prior, correlated_model(later); device, options..., rng=Xoshiro(4))
    compare(window(:cpu), window(:gpu))
end

# Two co-located stations share the states at times 0 and 1. Their
# remaining states and those of the other stations are local.
function field_model(seed=502; omit=nothing)
    rng = Xoshiro(seed)
    site = repeat(1:4; inner=3)
    east = [0., 0., 0.3, 0.7][site]
    north = [0., 0., 0.1, 0.6][site]
    time = [0.,1.,2., 0.,1.,3., 0.,2.,3., 1.,2.,3.]
    keep = findall(!=(omit), site)
    data = (; site=site[keep], east=east[keep], north=north[keep], time=time[keep],
        x=randn(rng, length(keep)), y=randn(rng, length(keep)), state=collect(eachindex(keep)), nb=2)
    @brm data begin
        sigma ~ Exponential(1)
        field ~ 0 + gmrf((east, north), time; neighbors=nb)
        sd(field, gmrf((east, north), time)) ~ Exponential(1)
        length_scale(field, gmrf((east, north), time), space) ~ LogNormal(log(0.5), 0.7)
        length_scale(field, gmrf((east, north), time), time) ~ LogNormal(log(2.0), 0.7)
        mu ~ 1 + (0 + x | site)
        @plate for i in eachindex(state)
            y[i] ~ Normal(mu[i] .+ field[state[i]], sigma)
        end
    end
end

function check_fields(ad_backend; learned=false)
    m = brm_nlme_model(RKBRMI(field_model()); ad_backend, subject_group=:site, unit_partition=:connected)
    target = BRM._brm_svi_target(m; field_states=:units, separator=:none)
    @test length(only(target.fields.fields).global_states) == 2
    @test any(!isempty, target.fields.blanket)
    # Mix dense Newton copies and structured readers in the same batch.
    fit(device) = brm_svi_fit(m; device, field_states=:units, separator=:none,
        unit_dense_limit=2, unit_rank=1, unit_reoptimize=learned ? 2 : 1, unit_sampling=:work,
        centering=BRM.LearnedCentering(; fields=learned, delay=!learned), coupling=BRM.LinearCoupling(),
        batch_size=3, stop_after=3, rng=Xoshiro(7), ndraws=0, threads=1)
    cpu, gpu = fit(:cpu), fit(:gpu)
    @test gpu.diagnostics.execution.device === :gpu
    @test gpu.diagnostics.execution.backend === :jax
    native, saved = brm_svi_optimizer_checkpoint.((cpu, gpu))
    @test saved.identity.field_states === :units
    if learned
        @test sum(saved.run.sampling.field_neighbor_calls) > 0
    end
    @test any(isnothing, saved.run.q.unit_opt) && any(!isnothing, saved.run.q.unit_opt)
    compare_state(saved.run, native.run)
    resume(device, start) = brm_svi_resume(m, start; device, stop_after=2, ndraws=0, threads=1)
    native, saved = brm_svi_optimizer_checkpoint.((resume(:cpu, native), resume(:gpu, saved)))
    @test saved.run.iteration == 5
    compare_state(saved.run, native.run)
    @test rand(copy(saved.run.rng), UInt64, 64) == rand(copy(native.run.rng), UInt64, 64)

    # The Gaussian replaces the field law. Learned observations still read
    # mapped states, including the saved conditional of an absent owner.
    prior = brm_svi_checkpoint(cpu)
    if learned
        prior.units[(3,)].coupling.W .= 0.08
    end
    window(device) = brm_svi_fit(prior, field_model(503; omit=learned ? 3 : nothing);
        device, ad_backend, batch_size=3,
        unit_dense_limit=2, unit_rank=1, rng=Xoshiro(8), stop_after=2, ndraws=0, threads=1)
    next_cpu, next_gpu = window(:cpu), window(:gpu)
    @test next_gpu.diagnostics.execution.device === :gpu
    @test hasproperty(next_gpu.diagnostics.sampling, :field_neighbor_calls) == learned
    if learned
        @test (3,) ∉ next_gpu.diagnostics.unit_levels
        @test brm_svi_checkpoint(next_gpu).units[(3,)].M == prior.units[(3,)].M
    end
    native, saved = brm_svi_optimizer_checkpoint.((next_cpu, next_gpu))
    @test saved.previous !== nothing && saved.identity.field_states === :units
    compare_state(saved.run, native.run)
    @test rand(copy(saved.run.rng), UInt64, 64) == rand(copy(native.run.rng), UInt64, 64)
end

# The fits with the hand-written station term, which a fit takes by default, or
# with the generated one. A learned field sweep has the hand-written term only.
function check(; generated=false)
    chosen = Base.get_extension(ReactiveKernelMethods, :ReactiveKernelMethodsBRMPythonCallExt)._SVI_GENERATED_TERMS
    before = chosen[]
    chosen[] = generated
    try
        check_fits(; learned_fields=!generated)
    finally
        chosen[] = before
    end
end

function check_fits(; learned_fields)
    g = repeat(1:5, inner=6)
    data = (; g, y=repeat([-0.5, 0.4, 0.7, 1.6, 2.0], inner=6) + 0.2randn(Xoshiro(17), 30))
    rk = RKBRMI(station_model(data))
    ad_backend = AutoEnzyme(; mode=Enzyme.Reverse)
    @testset "GPU packed field draws, fit and resume" begin
        check_fields(ad_backend)
    end
    learned_fields && @testset "GPU learned field centering, neighbors and retained owner" begin
        check_fields(ad_backend; learned=true)
    end
    @testset "GPU correlated coefficients and a second window" begin
        check_correlated(ad_backend)
    end
    for dense_limit in (64, 0)
        prefix = brm_svi_fit(rk; device=:cpu, ad_backend, subject_group=:g,
            unit_dense_limit=dense_limit, unit_rank=1, family=BRM.LowRankGlobal(1),
            # The dense fit carries nontrivial centering into its next window.
            centering=BRM.LearnedCentering(; delay=(dense_limit != 64)),
            batch_size=3, rng=Xoshiro(42), stop_after=2, ndraws=0, threads=1)
        model = prefix.diagnostics.model
        if dense_limit == 64
            @testset "GPU reader sites, fit and resume" begin
                check_sparse(model, prefix.diagnostics.units)
            end
            @testset "GPU dense re-optimization, fit and resume" begin
                check_sparse(model, prefix.diagnostics.units; unit_reoptimize=2)
            end
            @testset "GPU streaming prior with returning and new units" begin
                check_streaming(prefix, ad_backend)
            end
        end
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
        @testset "$(generated ? "generated" : "hand-written") station term" for generated in (false, true)
            check(; generated)
        end
    else
        @test_skip "set RKM_GPU_TESTS to run on CUDA"
    end
end
end
