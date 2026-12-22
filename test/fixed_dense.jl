using ReactiveKernelMethods, Test, LinearAlgebra
import ReactiveKernelMethods as RKM

# The window schedule and the running covariance are states with their own
# updates. Each is driven here inside a small state, as the warm-up holds them.
module DenseWindowPieces
using ReactiveKernelMethods: @kernel, stan_windows, welford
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
