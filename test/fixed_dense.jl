using ReactiveKernelMethods, Test, LinearAlgebra
import ReactiveKernelMethods as RKM

# Dual averaging, the window schedule and the running covariance are states
# with their own updates. Each is driven here inside a small state, as the
# warm-ups hold them.
module DenseWindowPieces
using ReactiveKernelMethods: @kernel, dual_averaging, stan_windows, welford
@kernel step_size_rule(acceptance, target, gamma, t0, kappa, actual_step) = begin
    da = dual_averaging(; target, gamma, t0, kappa)
    step_size = da.step
    again!() = begin
        kept = ifelse(da.m == 0, actual_step, da.average)
        restart!(da, kept)
    end
    adapt!() = begin
        fit!(da, acceptance)
    end
    adapt_used!() = begin
        fit_used!(da, acceptance)
    end
end
@kernel windows(total, index, stop, count) = begin
    schedule = stan_windows(total, index, stop)
    step!() = begin
        refit = schedule.refit
        if schedule.slow
            count += 1
        end
        if refit
            next!(schedule, count)
            count = 0
        end
    end
end
@kernel covariance(samples, center, m2, x, eye) = begin
    moments = welford(samples, center, m2; eye)
    metric = moments.regularized
    take!() = begin
        fit!(moments, x)
    end
end
end

@testset "dual averaging is written once" begin
    for T in (Float32, Float64)
        settings = (; target=T(0.8), gamma=T(0.05), t0=10, kappa=T(0.75))
        fields = (:mu, :m, :hbar, :log_step, :log_step_bar)
        state = map(n -> Symbol(:da_, n), fields)
        held(record) = NamedTuple{state}(values(record))
        # Drive the held rule and the shared functions from the same
        # start. Compute the reference separately from the equations.
        start = dual_averaging_restart(T(0.3))
        @test keys(start) == fields
        @test values(start) === (log(T(10)) + log(T(0.3)), 0, zero(T), log(T(0.3)), zero(T))
        build(update) = compile_state_transition(DenseWindowPieces.step_size_rule, update,
            (; acceptance=T(0.5), actual_step=T(0.3), settings..., held(start)...);
            outputs=(state..., update === :again! ? :kept : :step_size))
        again, adapt, adapt_used = build(:again!), build(:adapt!), build(:adapt_used!)
        restarted = run!(again; held(start)..., da_m=1, da_log_step_bar=log(T(0.7)))
        @test values(restarted)[1:5] === values(dual_averaging_restart(exp(log(T(0.7)))))
        half = T(0.3) / 2
        unmoved = run!(again; held(start)..., actual_step=half)
        @test unmoved.kept === half
        @test values(unmoved)[1:5] === values(dual_averaging_restart(half))
        # The proposal average starts with the first update.
        ours, theirs = held(start), start
        mu, m, hbar, log_step, log_step_bar = values(start)
        for acceptance in T[0.95, 0.2, 0.81, 1.0, 0.0, 0.6]
            m += 1
            t = T(m)
            hbar += (settings.target - acceptance - hbar) / (t + 10)
            log_step = mu - sqrt(t) / T(0.05) * hbar
            log_step_bar += t^T(-0.75) * (log_step - log_step_bar)
            theirs = dual_averaging_update(theirs, acceptance, values(settings)...)
            @test values(theirs) === (mu, m, hbar, log_step, log_step_bar)
            result = run!(adapt; ours..., acceptance)
            ours = NamedTuple{state}(values(result)[1:5])
            @test values(ours) === values(theirs)
            @test result.step_size === exp(theirs.log_step)
        end
        # BlackJAX's update: the first one is iteration one, and the average
        # takes the step the transition used.
        ours, theirs = held(start), start
        mu, m, hbar, log_step, log_step_bar = values(start)
        for acceptance in T[0.95, 0.2, 0.81, 1.0, 0.0, 0.6]
            m += 1
            t = T(m)
            hbar += (settings.target - acceptance - hbar) / (t + 10)
            log_step_bar += t^T(-0.75) * (log_step - log_step_bar)
            log_step = mu - sqrt(t) / T(0.05) * hbar
            theirs = dual_averaging_update_used(theirs, acceptance, values(settings)...)
            @test values(theirs) === (mu, m, hbar, log_step, log_step_bar)
            ours = NamedTuple{state}(values(run!(adapt_used; ours..., acceptance))[1:5])
            @test values(ours) === values(theirs)
        end
    end
end

@testset "BlackJAX slow windows" begin
    windows = compile_state_transition(DenseWindowPieces.windows, :step!, (; total=20, index=1, stop=0, count=0);
        outputs=(:refit, :stop, :count))
    for (n, expected) in [(19, Int[]), (20, [18]), (149, [135]), (150, [100]),
            (151, [101]), (199, [149]), (200, [100, 150]), (1000, [100, 150, 250, 450, 950])]
        edges = Int[]
        stop, count = 0, 0
        for i in 1:n+3
            refit, stop, count = run!(windows; total=n, index=i, stop, count)
            refit && push!(edges, i)
        end
        @test edges == expected
        @test count == 0
    end
end

@testset "dense covariance and momentum transform" begin
    for T in (Float32, Float64)
        eye = Matrix{T}(I,2,2)
        points = T[2 1 4; 4 2 3]
        moments = compile_state_transition(DenseWindowPieces.covariance, :take!,
            (; samples=0, center=zeros(T,2), m2=zeros(T,2,2), x=zeros(T,2), eye);
            outputs=(:samples, :center, :m2, :metric))
        count, center, m2, metric = 0, zeros(T,2), zeros(T,2,2), eye
        for q in eachcol(points)
            count, center, m2, metric = run!(moments; samples=count, center, m2, x=collect(q))
        end
        centered = points .- sum(points, dims=2) ./ count
        @test count == 3
        @test center ≈ vec(sum(points, dims=2)) ./ 3
        @test metric ≈ (3 * centered * centered' / 2 + T(0.005) * eye) / 8
        @test eltype(metric) == T
        factor = RKM._refresh_factor(metric, eye, true)
        @test eltype(factor) == T
        @test factor * factor' * metric ≈ eye
        @test RKM._refresh_factor(metric, factor, false) === factor
    end
end

@testset "a partial first dense tree keeps the actual step" begin
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, c) -> (-sum(abs2, q)/2, -q)))
    p = fixed_dense_prototype(Float64, 2; segment_evaluations=1, warmup=20, max_tree_depth=3)
    method = fixed_dense_method(; value_and_gradient=target, prototype=p)
    step = nextfloat(0.001) / 2
    state = fixed_dense_state(method, p; key=UInt64(2), sampling_key=UInt64(3), step_size=step)
    @test read!(state, :average_step) === step
    run!(state, method.method)
    @test read!(state, :in_transition)
    @test (read!(state, :da_m), read!(state, :da_t)) === (0, 0.0)
    @test read!(state, :average_step) === read!(state, :step_size) === step
end

@testset "dense warm-up against one leapfrog step per transition" begin
    # At depth one the tree proposes its only leaf with the Metropolis
    # probability. Replay the chain with the same noise, a triangular solve
    # for the momentum and a batch covariance for the slow window.
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, c) -> (-sum(abs2, q)/2, -q)))
    proto = fixed_dense_prototype(Float64, 2; segment_evaluations=1, warmup=20, n_draws=0, max_tree_depth=1)
    method = fixed_dense_method(; value_and_gradient=target, prototype=proto)
    key, q, step = UInt64(2), [0.1, -0.2], 0.25
    metric = [1.0 0.3; 0.3 1.5]
    state = fixed_dense_state(method, proto; key, sampling_key=UInt64(3), position=q,
        step_size=step, inverse_mass=metric)
    @test read!(state, :average_step) === step
    @test read!(state, :da_m) === 0
    da = dual_averaging_restart(step)
    window = zeros(2, 15)
    for i in 1:20
        noise, tree = RKM._nuts_momentum(RKM._whmc_transition_key(key, i), q, ones(2))
        forward, _, choice = RKM._nuts_doubling(tree, 0)
        h = forward ? step : -step
        p = cholesky(Symmetric(metric)).U \ noise
        half = p - (h/2) * q
        proposal = q + h * (metric * half)
        final = half - (h/2) * proposal
        initial_energy = (dot(q, q) + dot(p, metric * p)) / 2
        final_energy = (dot(proposal, proposal) + dot(final, metric * final)) / 2
        acceptance = exp(min(0.0, initial_energy - final_energy))
        RKM._nuts_choice(choice, acceptance) && (q = proposal)

        # The scalar update is checked against its equations above. At the
        # end of the window, restart from the average of the steps used.
        da = dual_averaging_update_used(da, acceptance, proto.target_acceptance, 0.05, 10, 0.75)
        step, average = exp(da.log_step), exp(da.log_step_bar)
        if i in 4:18
            window[:, i-3] = q
            if i == 18
                centered = window .- sum(window, dims=2) ./ 15
                metric = ((15/14) * (centered * centered') + 0.005I) / 20
                step = average
                da = dual_averaging_restart(step)
            end
        end

        run!(state, method.method)
        @test read!(state, :warmup_index) == i
        @test read!(state, :da_m) == da.m == (i < 18 ? i : i - 18)
        @test read!(state, :da_t) === Float64(da.m)
        if i == 18
            @test read!(state, :step_size) === read!(state, :average_step)
        end
        @test read!(state, :position) ≈ q
        @test read!(state, :step_size) ≈ step
        @test read!(state, :average_step) ≈ average
        @test read!(state, :inverse_mass) ≈ metric
        @test read!(state, :ready) == (i == 20)
    end
end

@testset "dense windows and independent trees" begin
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, c) -> (-sum(abs2,q)/2, -q)))
    p = fixed_dense_prototype(Float64, 2; segment_evaluations=3, warmup=40, n_draws=12, max_tree_depth=5)
    m = fixed_dense_method(; value_and_gradient=target, prototype=p)
    states = [fixed_dense_state(m, p; key=UInt64(i), sampling_key=UInt64(20+i),
        position=[0.1,0.2], step_size=0.1i) for i in 1:3]
    c = quorum_state(states, m)
    extra = false
    while all(s -> read!(s, :phase) == 1, states)
        for s in states
            run!(s, m.method)
            @test read!(s, :evaluations) == 3 * (c.rounds + 1)
            @test read!(s, :draw_index) == 0
            # The only slow window of 40 transitions ends after transition 36.
            @test read!(s, :window_stop) == (read!(s, :warmup_index) < 36 ? 0 : 36)
        end
        ready = read!.(states, :ready)
        extra |= any(ready) && !all(ready)
        if all(ready)
            steps = read!.(states, :average_step)
            metric = sum(read!.(states, :inverse_mass)) ./ length(states)
            positions = read!.(states, :model_position)
            RKM._synchronize!(states, m)
            @test read!.(states, :phase) == fill(3,3)
            @test all(s -> read!(s,:step_size) == minimum(steps), states)
            @test all(s -> read!(s,:inverse_mass) ≈ metric, states)
            @test !any(read!.(states, :in_transition))
            @test read!.(states,:position) == positions
            @test read!.(states,:gradient) == [-q for q in positions]
        end
        c.rounds += 1
        c.rounds <= 500 || error("warm-up did not finish")
    end
    @test extra
    @test minimum(read!.(states,:warmup_index)) >= 40
    @test maximum(read!.(states,:warmup_index)) > 40
    @test all(read!.(states,:metric_changed))
    frozen = read!.(states,:inverse_mass)
    traces = advance_streaming!(c)
    @test c.admitted == 3
    @test all(t -> size(t[0]) == (2,12), traces)
    @test read!.(states,:inverse_mass) == frozen
    @test read!.(states,:transitions) == read!.(states,:warmup_index) .+ 12
    @test !any(read!.(states,:metric_changed))
    @test all(s -> read!(s, :momentum_factor) ≈ RKM._refresh_factor(frozen[1], nothing, true), states)

    zero_draws = merge(p, (; n_draws=0))
    single = fixed_dense_state(m, zero_draws; key=UInt64(1), sampling_key=UInt64(10))
    run!(single, m)
    @test read!(single,:phase) == 4 && read!(single,:draw_index) == 0
    @test_throws ArgumentError fixed_dense_state(m, p; key=UInt64(1), sampling_key=UInt64(2),
        inverse_mass=[1.0 0; 0 -1.0])
end
