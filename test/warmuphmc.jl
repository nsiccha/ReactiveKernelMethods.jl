using WarmupHMC, LogDensityProblems, Random

struct StandardGaussian
    dimension::Int
end
LogDensityProblems.dimension(p::StandardGaussian) = p.dimension
LogDensityProblems.capabilities(::Type{StandardGaussian}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(p::StandardGaussian, x) = -sum(abs2, x) / 2
LogDensityProblems.logdensity_and_gradient(p::StandardGaussian, x) = (-sum(abs2, x) / 2, -x)

@testset "native adaptive NUTS black box" begin
    bindings = native_adaptive_nuts(c -> StandardGaussian(2))
    rng = Xoshiro(19)
    q = [0.3, 0.5]
    initial = invoke_kernel(bindings.init, rng, q, [0.0], 20, 1.0, [4.0, 0.25])
    # Warm start: the window begins with the metric it is handed.
    @test invoke_kernel(bindings.tuning, initial)[2] ≈ [4.0, 0.25]
    previous = initial
    for i in 1:20
        rng, previous, position, gradient, density, divergent = invoke_kernel(
            bindings.step, rng, previous, [0.0], true, i == 20)
        @test gradient == -position
        @test density == -sum(abs2, position) / 2
    end
    @test initial.n_transitions == 0
    @test previous.n_transitions == 20
    @test q == [0.3, 0.5]
    step_size, inverse_mass = invoke_kernel(bindings.tuning, previous)
    @test step_size == previous.stepsize
    @test inverse_mass ≈ abs2.(previous.scale.diag)
    frozen_scale, frozen_stepsize = copy(previous.scale), previous.stepsize
    _, frozen, _, _, _, _ = invoke_kernel(bindings.step, rng, previous, [0.0], false, false)
    @test frozen.scale == frozen_scale
    @test frozen.stepsize == frozen_stepsize
    @test previous.n_transitions == 20
end

@testset "WarmupHMC scoring oracle" begin
    p = centering_primitives()
    current = 0.4
    rp = WarmupHMC.ReparametrizedProblem(
        WarmupHMC.IndexedReparametrization([
            1 => WarmupHMC.Reparametrization(
                WarmupHMC.PartiallyCentered(0.0), WarmupHMC.PartiallyCentered(current),
                x -> x[2], x -> x[3]),
        ]), StandardGaussian(3))
    positions = [0.3 1.4 -0.2 2.1 -0.7; 0.1 0.9 -0.3 1.0 0.4; -1.2 0.3 -0.1 1.1 -0.8]
    gradients = [-1.0 0.3 -0.2 1.3 -2.1; 0.7 -0.8 1.2 0.3 -0.4; 0.2 0.5 -0.4 0.9 1.2]
    weights = [1.0, 0.5, 2.0, 1.5, 3.0]
    rows = WarmupHMC.candidate_scoring_losses(rp, positions, gradients; weights)
    grid = collect(0.0:0.1:1.0)
    acc = zeros(length(grid), 8)
    for j in axes(positions, 2)
        q, g, lj = invoke_kernel(p.candidates,
            fill(positions[1, j], 11), fill(gradients[1, j], 11), fill(current, 11), grid,
            fill(positions[2, j], 11), fill(positions[3, j], 11))
        acc = invoke_kernel(p.observe, acc, q, g, lj, fill(weights[j], 11), 1.0)
    end
    losses = invoke_kernel(p.losses, acc, 0.0)
    @test length(rows) == 11
    for row in rows
        idx = findfirst(x -> isapprox(x, row.candidate), grid)
        @test losses[idx] ≈ row.loss atol=1e-12
        @test row.groups == 5
    end
end

@testset "native NUTS black box" begin
    binding = native_nuts(c -> StandardGaussian(2))
    rng = Xoshiro(71)
    q = [1.2, -0.3]
    rng_before, q_before = copy(rng), copy(q)
    result = invoke_kernel(binding, rng, q, 0.3, ones(2), [0.0])
    rng_next, next_q, next_g, acceptance, divergent = result
    @test q == q_before
    @test rand(copy(rng)) == rand(copy(rng_before))
    @test rand(copy(rng_next)) != rand(copy(rng))
    @test next_g == -next_q
    @test 0 <= acceptance <= 1
    @test divergent isa Bool
    @test next_q != q
end
