@testset "centering primitives" begin
    p = centering_primitives()
    v = [2.0, -4.0, 1.2]
    c = [0.0, 0.4, 1.0]
    loc = [10.0, 3.0, -1.0]
    logscale = log.([0.3, 2.0, 5.0])
    u, lj = invoke_kernel(p.to_model, v, c, loc, logscale)
    @test invoke_kernel(p.from_model, u, c, loc, logscale) ≈ v
    @test lj ≈ -sum(c .* logscale)
    @test u[1] == v[1]
    g = [0.3, -0.7, 1.2]
    t = [0.9, 0.0, 0.3]
    qt, gt, dlj = invoke_kernel(p.candidates, v, g, c, t, loc, logscale)
    @test qt ≈ invoke_kernel(p.from_model, u, t, loc, logscale)
    @test gt ≈ g .* exp.((c .- t) .* logscale)
    @test dlj ≈ (t .- c) .* logscale

    acc = zeros(3, 8)
    left = copy(acc)
    right = copy(acc)
    qs = [1e8 .+ [1., 2., 3., 4., 5.], [-2., 0., 4., 3., 8.], [2., 2., 2., 2., 2.]]
    gs = [[4., 2., -1., 1., -3.], [1., 5., 2., 8., 4.], [2., 3., 1., 2., 4.]]
    weights = [1., 0.5, 2., 1.5, 3.]
    for i in 1:5
        q = [x[i] for x in qs]
        g = [x[i] for x in gs]
        w = fill(weights[i], 3)
        acc = invoke_kernel(p.observe, acc, q, g, zeros(3), w, 1.0)
        if i <= 2
            left = invoke_kernel(p.observe, left, q, g, zeros(3), w, 1.0)
        else
            right = invoke_kernel(p.observe, right, q, g, zeros(3), w, 1.0)
        end
    end
    @test invoke_kernel(p.merge, left, right) ≈ acc
    losses = invoke_kernel(p.losses, acc, 0.0)
    for i in 1:2
        q, g = qs[i], gs[i]
        mq = sum(weights .* q) / sum(weights)
        mg = sum(weights .* g) / sum(weights)
        expected = sum(weights .* (q .- mq) .* (g .- mg)) /
            sqrt(sum(weights .* (q .- mq).^2) * sum(weights .* (g .- mg).^2))
        @test losses[i] ≈ expected atol=1e-8
    end
    @test isnan(losses[3])
    @test all(isnan, invoke_kernel(p.losses, zeros(3, 8), 0.0))
    @test invoke_kernel(p.observe, acc, fill(NaN, 3), zeros(3), zeros(3), zeros(3), 1.0) == acc
    @test_throws ArgumentError invoke_kernel(p.observe, acc, zeros(3), zeros(3), zeros(3), -ones(3), 1.0)
    selected = invoke_kernel(p.select, [NaN Inf -Inf; 0.3 -0.2 -0.2; Inf 0.2 0.4], [0., 0.5, 1.], [0.7, 0.8, 0.9])
    @test selected == [0.7, 0.5, 0.5]
end
