# Included by warmuphmc_reflections.jl. Build the state just before its
# between-round step, including the stale part of a previous window.
function pending(method, p, X, G; fields...)
    n = size(X, 1)
    function padded(x)
        rows = fill(NaN, size(p.halo_positions))
        rows[1:n, :] = x
        rows
    end
    RKM._whmc_start(method, merge(RKM._whmc_workspace(method), p,
        (; phase=1, window_pending=true, window_evaluations=p.window_budget, halo_size=n,
           halo_positions=padded(X), halo_gradients=padded(G), chain_key=UInt64(17), fields...)))
end

@testset "the marginal restart uses only live rows" begin
    p = warmuphmc_prototype(Float64, 2; settings..., max_reflections=2, variance_cond_target=2.0)
    q = warmuphmc_method(; prototype=p, value_and_gradient=gaussian_target(ScaledGaussian(ones(2))))
    stats() = WH.OnlineStatsBase.Group([WH.OnlineStatsBase.Variance() for _ in 1:2])
    varying = [1., 2., 3.]
    constant = fill(-0.1, 3)
    offset = 2.0^40 .+ varying ./ 64
    for (x, g, restart) in ((varying, constant, true), (constant, varying, true),
            (offset, -offset, false), (offset, -varying, true), (varying, [1., NaN, 3.], true))
        X, G = hcat(x, varying), hcat(g, -varying)
        s = pending(q, p, X, G)
        RKM._between!(s, q)
        scales = WH._halo_restart_scales!(zeros(2), stats(), stats(), zeros(2),
            Diagonal(ones(2)), X', G')
        @test (WH._linear_restart_condition(scales) >= p.variance_cond_target) == restart
        @test read!(s, :restarts) == Int(restart)
        @test !read!(s, :window_pending)
        @test all(isfinite, read!(s, :inverse_mass))
    end
    # One unit in the last place. Compute the sample spreads of the stored
    # Float64s at higher precision, independent of either variance algorithm.
    a = 2.0^40
    u = eps(a)
    X = hcat([a, a + u, a + u], varying)
    G = hcat([0., -u/3, -u/3], -varying)
    function spread(v)
        z = BigFloat.(v)
        Float64(sqrt(sum(abs2, z .- sum(z)/3) / 2))
    end
    sx, sg = spread(X[:, 1]), spread(G[:, 1])
    @test sx ≈ u / sqrt(3) && sg ≈ u / (3sqrt(3))
    shifted = RKM._frame_summary(permutedims(X), permutedims(G), 3, ones(2)).condition
    @test shifted ≈ sqrt(sx / sg) ≈ sqrt(3)
    scales = WH._halo_restart_scales!(zeros(2), stats(), stats(), zeros(2), Diagonal(ones(2)), X', G')
    online = WH._linear_restart_condition(scales)
    @test online ≈ sqrt(3sqrt(3))
    for (limit, restart, reference) in ((1.5, true, true), (2., false, true), (2.5, false, false))
        s = pending(q, p, X, G; variance_cond_target=limit)
        RKM._between!(s, q)
        @test read!(s, :restarts) == Int(restart)
        @test (online >= limit) == reference
    end
    # An unmeasurable forced refit keeps the frame kind but no old vector.
    for n in 0:1
        X = ones(n, 2)
        s = pending(q, p, X, -X; variance_cond_target=1.0, reflection_active=true,
            reflection_count=1, reflections=[1.0 0; 0 0])
        RKM._between!(s, q)
        @test read!(s, :restarts) == 1 && read!(s, :reflection_active)
        @test read!(s, :reflection_count) == 0
    end
end

@testset "a better shape alone restarts a window" begin
    z = [1. 1.; 1. -1.; -1. 1.; -1. -1.; 0. 0.]
    u = normalize([3., -2.])
    along = (z * u) * u'
    X, G = z + 23along, -z + (23/24)along
    # Match the marginal scales exactly. The covariance has a ridge
    # of width 24, invisible to the first restart test.
    old = vec(sqrt.(sum(abs2, X; dims=1) ./ sum(abs2, G; dims=1)))
    @test RKM._frame_summary(X', G', 5, old).condition ≈ 1
    options = (; diagonal=Diagonal(sqrt.(old)),
        adaptive=WH.MatrixFactorization(WH.SuccessiveReflections(2), Diagonal(ones(2))))
    oracle = WH._metric_change_condition(options, :diagonal, Matrix(X'), Matrix(G'); max_reflections=2)
    @test 2 < oracle < 100
    for metric in (:diagonal, :pathfinder)
        p = warmuphmc_prototype(Float64, 2; settings..., metric, max_reflections=2, recording_target=5)
        q = warmuphmc_method(; prototype=p, value_and_gradient=gaussian_target(ScaledGaussian(ones(2))))
        # Represent the same old metric in a different coordinate system.
        unit = [2., 0.5]
        fields = metric === :diagonal ? (; inverse_mass=old) :
            (; pf_active=true, pf_unit=unit, pf_variance=old ./ unit.^2)
        state(t) = pending(q, p, X, G; fields..., variance_cond_target=t)
        names = warmuphmc_carried(q)
        between = compiled(q, q.between, names, values_of(state(2.), q), nothing)
        for (limit, restart) in ((2., true), (100., false))
            s = state(limit)
            after = between(values_of(s, q))
            RKM._between!(s, q)
            @test isempty(disagreeing(names, after, values_of(s, q)))
            @test read!(s, :variance_cond) ≈ oracle rtol=1e-5
            @test read!(s, :restarts) == Int(restart)
            @test read!(s, :reflection_active) == restart
            @test read!(s, :halo_size) == (restart ? 0 : 5)
            @test !read!(s, :window_pending)
            if restart
                @test read!(s, :reflection_variance) ≈ [24.0^2, 1.]
            end
        end
    end
end

@testset "the search after a restart draws momentum in the new frame" begin
    # At zero on a standard Gaussian one leapfrog step increases the energy
    # by z²(24h)⁴/8 for noise (z, 0). The first passing h from 0.1 is
    # 0.025 for z = 1. Drawing with the plain scale 6 instead of 24 would
    # quadruple the momentum, which the second case reproduces explicitly.
    for (z, trials, step) in ((1.0, 2, 0.025), (4.0, 3, 0.0125))
        tape = warmuphmc_replay_tapes(Xoshiro(17), Float64, 2, 2; max_tree_depth=1)
        tape[1][2, :] .= (z, 0.0) # first restart, no previous transitions
        p = warmuphmc_prototype(Float64, 2; key=RKM._whmc_replay_key(tape, 0), chain_key=tape,
            inverse_mass=[36., 16.], max_reflections=1, n_draws=8, recording_target=5,
            n_evaluations=8, segment_evaluations=1, max_tree_depth=1, stepsize_adaptation_limit=0)
        q = warmuphmc_method(; prototype=p, value_and_gradient=gaussian_target(ScaledGaussian(ones(2))),
            randomness=warmuphmc_randomness(:replay))
        s = RKM._whmc_start(q, merge(RKM._whmc_workspace(q), p, (; phase=2, restarts=1,
            reflection_active=true, reflections=reshape(normalize([1., 1.]), 2, 1),
            reflection_count=1, reflection_variance=[576., 1.])))
        run!(s, q.method)
        @test read!(s, :search_iterations) == trials
        @test read!(s, :initial_step) == read!(s, :window_step) == step
    end
end

# Two noncommuting Householders. Replay one forward step per transition
# and always take the new half. All expected quantities use dense matrices
# and the analytic gradient, independent of the method's product bindings.
function dense_draws(active)
    a, b = normalize([1., 2., -1.]), normalize([2., 1., 3.])
    H = hcat(a, b)
    Q = (I - 2a*a') * (I - 2b*b')
    @test Q != Q'
    B = active ? Q : I
    diagonal, rotated = [0.8, 1.4, 0.6], [1.1, 0.5, 1.7]
    mass = active ? rotated : diagonal
    step = 0.125
    x = copy(initial.position)
    gradient(x) = -x ./ [0.75, 1.25, 2.0].^2
    tape = warmuphmc_replay_tapes(Xoshiro(75), Float64, 3, 32; max_tree_depth=1)
    tape[2] .= true
    tape[4] .= 0
    # First step crosses a turn. A later one does not.
    tape[1][2, :] = (-2step/3) .* (B' * gradient(x)) .* sqrt.(mass)
    p = warmuphmc_prototype(Float64, 3; key=RKM._whmc_replay_key(tape, 0), chain_key=tape,
        max_reflections=2, n_draws=32, n_evaluations=32, recording_target=17, segment_evaluations=1,
        max_tree_depth=1, segment_length=8, stepsize_adaptation_limit=0, max_log_density_rise=Inf)
    q = warmuphmc_method(; prototype=p, value_and_gradient=target, randomness=warmuphmc_randomness(:replay))
    s = RKM._whmc_start(q, merge(RKM._whmc_workspace(q), p, (; phase=3, position=x, step_size=step,
        inverse_mass=diagonal, reflection_active=active, reflections=H, reflection_count=2,
        reflection_variance=rotated)))
    expected = zeros(3, 32)
    turns = Bool[]
    for i in 1:32
        w = tape[1][i+1, :] ./ sqrt.(mass)
        mid = w .+ (step/2) .* (B' * gradient(x))
        x = x .+ step .* (B * (mass .* mid))
        last = mid .+ (step/2) .* (B' * gradient(x))
        rho = w + last
        push!(turns, min(dot(mass .* w, rho), dot(mass .* last, rho)) < 0)
        expected[:, i] = x
        run!(s, q.method)
        @test read!(s, :momentum0) ≈ w
        @test read!(s, :momentum) ≈ last
        @test read!(s, :turning) == turns[end]
        @test read!(s, :trace_count) == 1 && read!(s, :draws)[:, 1] ≈ x
        @test read!(s, :window_pending) == (i == 32)
    end
    @test first(turns) && !all(turns)
    @test read!(s, :halo_slot) == 16 && read!(s, :halo_size) == 17
    rows = expected[:, [18:32; 16:17]]
    gradients = gradient(rows)
    @test read!(s, :halo_positions) ≈ rows'
    @test read!(s, :halo_gradients) ≈ gradients'

    # Fork at this boundary. With more draws to go, install a refit on the
    # wrapped ring and discard the epoch that supplied it.
    carried = NamedTuple{warmuphmc_carried(q)}(values_of(s, q))
    t = RKM._whmc_start(q, merge(RKM._whmc_workspace(q), p, carried, (; n_draws=64, variance_cond_target=1.0)))
    fit = RKM._frame_proposal(permutedims(rows), permutedims(gradients), 17, diagonal, active, H, 2,
        rotated, nothing)
    RKM._between!(t, q)
    @test read!(t, :restarts) == 1 && read!(t, :halo_size) == read!(t, :draw_index) == 0
    @test read!(t, :inverse_mass) ≈ fit.diagonal.variance
    @test read!(t, :reflection_variance) ≈ fit.adaptive.fit.variance
    @test read!(t, :reflection_count) == fit.adaptive.count
    @test read!(t, :reflection_active) == (fit.winner == 3)
    @test iszero(read!(t, :block_means)) && iszero(read!(t, :block_squares))

    # Draw 31 is already in the last block. Adding draw 32 twice would
    # change both its mean and its sum of squared deviations.
    @test expected[:, 31] != expected[:, 32]
    @test read!(s, :block_means)[:, end] ≈ expected[:, 31]
    @test iszero(read!(s, :block_squares)[:, end])
    RKM._between!(s, q)
    @test read!(s, :phase) == 4 && read!(s, :restarts) == 0
    @test read!(s, :reflection_active) == active && read!(s, :reflections) == H
    @test read!(s, :reflection_variance) == rotated && read!(s, :inverse_mass) == diagonal
    odd, even = expected[:, 1:2:end], expected[:, 2:2:end]
    @test read!(s, :block_means) ≈ (odd + even) ./ 2
    @test read!(s, :block_squares) ≈ (odd - even).^2 ./ 2
    done = values_of(s, q)
    RKM._between!(s, q)
    @test isequal(done, values_of(s, q))
end

@testset "active and losing frames through a wrapped ring and final draw" begin
    dense_draws(true)
    dense_draws(false)
end

function white(n)
    z = randn(Xoshiro(42), n, 3)
    Matrix(qr(z .- sum(z; dims=1) ./ n).Q) .* sqrt(n - 1)
end

@testset "a factor can lose and return, a fallback cannot" begin
    p = warmuphmc_prototype(Float64, 3; settings..., metric=:pathfinder, max_reflections=3,
        variance_cond_target=1.0)
    q = warmuphmc_method(; prototype=p, value_and_gradient=target)
    Z = white(p.recording_target)
    u = normalize([3., -2., 1.])
    L = I + 1.5u*u'
    along, across, gain = zero(p.pf_along), zero(p.pf_across), ones(length(p.pf_gain))
    along[:, 1], across[:, 1], gain[1] = 1.5u, u, 2.5
    for available in (true, false)
        # Even with identical factor arrays an ineligible start may never
        # install the factor. The second window is spherical in its frame.
        start = (; usable=true, position=initial.position, inverse_mass=diag(L * L'),
            pf_active=available, pf_unit=ones(3), pf_scale=ones(3), pf_along=along,
            pf_across=across, pf_gain=gain)
        s = warmuphmc_state(q, p; start, key=initial.key)
        assign!(s, :phase, 1)
        for (i, (X, G)) in enumerate(((Z, -Z), (Z * L', -Z / L)))
            assign!(s, :window_pending, true)
            assign!(s, :window_evaluations, read!(s, :window_budget))
            assign!(s, :halo_size, size(Z, 1))
            assign!(s, :halo_positions, X)
            assign!(s, :halo_gradients, G)
            RKM._between!(s, q)
            @test read!(s, :restarts) == i
            @test read!(s, :pf_available) == available
            @test read!(s, :pf_active) == (available && i == 2)
            @test read!(s, :halo_size) == 0
        end
    end
end

@testset "the accepted move refits the new rows and a failed round trip keeps the old fit" begin
    p = warmuphmc_prototype(Float64, 3; settings..., max_reflections=3, metric=:pathfinder,
        n_cells=1, control=[0.0], centering=:adapt, indices=[1], variance_cond_target=1.0)
    model = OneCellFunnel(1.5, 0.05)
    q = warmuphmc_method(; prototype=p, value_and_gradient=one_cell_target(model),
        centering=one_cell_kernels(), ad_backend=DI.AutoEnzyme())
    names = warmuphmc_carried(q)
    @test isempty(intersect(names, (:moved_positions, :moved_gradients)))
    @test [x.name for x in warmuphmc_state_spec(q, p)] == String.(collect(names))

    # Uncorrelated original rows. Moving from control 0 to 1 couples
    # coordinates one and two. Compute the new rows and gradients by hand.
    n = 24
    Z = white(n)
    scales = [0.1 1.0 0.25]
    X, G = Z .* scales, -Z ./ scales
    first = G[:, 1] .* exp.(-X[:, 3])
    moved = hcat(X[:, 2] .+ X[:, 1] .* exp.(X[:, 3]), X[:, 2:3])
    gradient = hcat(first, G[:, 2] .- first, G[:, 3] .- X[:, 1] .* G[:, 1] .- 1)
    fit(x, g) = RKM._frame_proposal(x, g, n, ones(3), false, zeros(3, 3), 0, ones(3), nothing)
    before, after = fit(X, G), fit(moved, gradient)
    @test before.winner == 1 && after.winner == 3
    # Only the last candidate has three groups and a finite score.
    acc = zero(p.centering_acc)
    acc[end, :] = [3., 0., 0., 1., 1., -1., 0., 3.]
    for accepted in (true, false)
        # Adding 1 to 2^54 loses the first coordinate in the inverse map.
        x = accepted ? initial.position : [1., 2.0^54, 0.]
        s = pending(q, p, X, G; position=x, centering_acc=acc)
        RKM._between!(s, q)
        c = Float64(accepted)
        expect = accepted ? after : before
        y = accepted ? [x[2] + x[1] * exp(x[3]), x[2], x[3]] : x
        value, g = _one_cell_sampler(model, y, c)
        @test read!(s, :restarts) == 1
        @test read!(s, :centering_updates) == accepted
        @test read!(s, :centering_rejections) == !accepted
        @test read!(s, :control) == [c] && read!(s, :position) ≈ y
        @test read!(s, :gradient) ≈ g && read!(s, :logdensity) ≈ value
        @test read!(s, :reflection_active) == accepted
        @test read!(s, :inverse_mass) ≈ expect.diagonal.variance
        @test read!(s, :reflection_variance) ≈ expect.adaptive.fit.variance
        @test read!(s, :reflection_count) == expect.adaptive.count
        @test abs.(read!(s, :reflections)) ≈ abs.(expect.adaptive.H)
    end
end
