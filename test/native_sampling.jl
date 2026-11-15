using ReactiveKernelMethods, WarmupHMC, LogDensityProblems, Random, Test
include("../examples/centering_definition.jl")

include("../examples/triangular_gaussian.jl")

@testset "native NUTS triangular method" begin
    method = example_method(native_adaptive_nuts(c -> TriangularGaussian(c[1])))
    draws = Matrix{Float64}[]
    for seed in (31, 97)
        state = centering_state(method; key=Xoshiro(seed), model_position=[0.3, 1.2, -0.5],
            control=[0.4], indices=[1], n_windows=2, window_length=100, n_draws=400)
        run!(state, method)
        samples = read!(state, :draws)
        @test all(isfinite, samples)
        @test !read!(state, :adapting)
        push!(draws, samples)
        println("native seed ", seed, " controls ", read!(state, :control_history))
    end
    samples = hcat(draws...)
    means = vec(sum(samples; dims=2) / size(samples, 2))
    variances = vec(sum(abs2, samples .- means; dims=2) / size(samples, 2))
    @test maximum(abs, means) < 0.3
    @test all(x -> 0.6 < x < 1.5, variances)
    println("native mean ", means, " variance ", variances)
end
