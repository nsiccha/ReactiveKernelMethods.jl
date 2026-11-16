using ReactiveKernelMethods, WarmupHMC, LogDensityProblems, Random, Test
include("../examples/centering_definition.jl")

include("../examples/triangular_gaussian.jl")

@testset "native NUTS triangular method, quorum of 3 of 4" begin
    method = example_method(native_adaptive_nuts(c -> TriangularGaussian(c[1])))
    draws = Matrix{Float64}[]
    for seed in (31, 97)
        states = [centering_state(method; key=Xoshiro(1000seed + i), model_position=[0.3, 1.2, -0.5],
            control=[0.4], indices=[1], window_length=100, n_draws=400) for i in 1:4]
        run!(states, method; min_completed=3)
        statuses = [CENTERING_STATUSES[Int(read!(s, :verdict)[1]) + 1] for s in states]
        admitted = states[statuses .== "admitted"]
        @test length(admitted) >= 3
        for s in admitted
            samples = read!(s, :draws)
            @test all(isfinite, samples)
            @test read!(s, :draw_index) == 400
            @test !read!(s, :adapting)
            push!(draws, samples)
        end
        println("native seed ", seed, " statuses ", statuses,
            " windows ", [read!(s, :window_index) for s in states],
            " conditions ", [read!(s, :condition_history)[1:read!(s, :window_index)] for s in states],
            " controls ", [read!(s, :control) for s in states])
    end
    samples = hcat(draws...)
    means = vec(sum(samples; dims=2) / size(samples, 2))
    variances = vec(sum(abs2, samples .- means; dims=2) / size(samples, 2))
    @test maximum(abs, means) < 0.3
    @test all(x -> 0.6 < x < 1.5, variances)
    println("native mean ", means, " variance ", variances)
end
