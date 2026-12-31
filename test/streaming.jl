# A chain's blocks, and the score, error and ceiling read from them, against two
# passes over the same draws and against WarmupHMC's own code
# (`_log_mass_estimate`, `_mass_jackknife`).
module ChainScoreTests
using Test, Random
using ReactiveKernelMethods
import ReactiveKernelsJAX
import ReactiveKernelMethods as RKM
import WarmupHMC as WH

include(joinpath(@__DIR__, "warmuphmc_targets.jl"))

const SCORE = RKM.CHAIN_SCORE_DEFAULTS

average(x) = sum(x) / length(x)
spread(x) = sum(abs2, x .- average(x))

# A chain's blocks after its first `count` draws went through a recording buffer
# of `capacity` columns, one round at a time. Unused columns hold NaN: no sum
# may read them.
function blocks_of(draws::Matrix{T}, density::Vector{T}, limit; count=size(draws, 2), capacity=7,
        blocks=SCORE.blocks) where {T}
    d = size(draws, 1)
    state = (zeros(T, d, blocks), zeros(T, d, blocks), zeros(T, d, 2), zeros(T, blocks), zeros(T, blocks),
        zero(T))
    start = 0
    while start < count
        used = min(capacity, count - start)
        buffer, densities = fill(T(NaN), d, capacity), fill(T(NaN), capacity)
        buffer[:, 1:used] = draws[:, start+1:start+used]
        densities[1:used] = density[start+1:start+used]
        state = RKM._stream_block_update(state..., buffer, densities, used, start, limit, true)
        start += used
    end
    state
end

# The draws of block `b` of `blocks` among the first `count` of `limit`.
block_columns(b, blocks, count, limit) = div((b - 1) * limit, blocks)+1:min(div(b * limit, blocks), count)

# The same blocks in two passes over the draws.
function two_pass_blocks(draws::Matrix{T}, density, limit; count=size(draws, 2), blocks=SCORE.blocks) where {T}
    d = size(draws, 1)
    means, squares = zeros(T, d, blocks), zeros(T, d, blocks)
    lp_means, lp_squares = zeros(T, blocks), zeros(T, blocks)
    for b in 1:blocks
        columns = block_columns(b, blocks, count, limit)
        isempty(columns) && continue
        means[:, b] = [average(draws[k, columns]) for k in 1:d]
        squares[:, b] = [spread(draws[k, columns]) for k in 1:d]
        lp_means[b], lp_squares[b] = average(density[columns]), spread(density[columns])
    end
    range = count == 0 ? zeros(T, d, 2) :
        hcat([minimum(draws[k, 1:count]) for k in 1:d], [maximum(draws[k, 1:count]) for k in 1:d])
    means, squares, range, lp_means, lp_squares, count == 0 ? zero(T) : maximum(density[1:count])
end

# Score and ceiling in two passes: WarmupHMC's `_log_mass_estimate` with the
# halves this package takes, the first `count ÷ 2` draws and all the others. For
# an odd count WarmupHMC leaves the middle draw out of both.
function two_pass_score(draws, density, limit; count=size(draws, 2))
    d = size(draws, 1)
    count > 10 || return (NaN, NaN)
    x, lp = draws[:, 1:count], density[1:count]
    squares = [spread(x[k, :]) for k in 1:d]
    all(>(0), squares) || return (NaN, NaN)
    score = average(lp) + sum(log.(squares ./ (count - 1))) / 2
    if count == limit
        m = count ÷ 2
        first_half = [spread(x[k, 1:m]) for k in 1:d]
        last_half = [spread(x[k, m+1:count]) for k in 1:d]
        growth = log.(squares ./ (count - 1)) .-
            (log.(first_half ./ (m - 1)) .+ log.(last_half ./ (count - m - 1))) ./ 2
        score += sum(min.(growth, SCORE.growth_cap)) / 2
    end
    ranges = [maximum(x[k, :]) - minimum(x[k, :]) for k in 1:d]
    score, max(score, maximum(lp) + sum(log.(ranges ./ 2)) + d * log(count / (count - 1)) / 2)
end

# WarmupHMC's block jackknife (`_mass_jackknife`) with given groups of draws in
# place of its own block width: every group is deleted from the draws, about
# the mean of all of them. Also the correlation time of the log density that
# the groups' means imply, in draws.
function two_pass_jackknife(draws, density, groups)
    d, n = size(draws, 1), sum(length, groups)
    columns = reduce(vcat, groups)
    x, lp = draws[:, columns], density[columns]
    mu = [average(x[k, :]) for k in 1:d]
    m2 = [spread(x[k, :]) for k in 1:d]
    pseudovalues, usable = zeros(length(groups)), true
    for (g, rows) in enumerate(groups)
        count, remaining = length(rows), n - length(rows)
        delta = -sum(density[rows] .- average(lp)) / remaining
        for k in 1:d
            z = draws[k, rows] .- mu[k]
            removed = (sum(abs2, z) + sum(z)^2 / remaining) / m2[k]
            removed < 1 || (usable = false; break)
            delta += (log1p(-removed) + log1p(count / (remaining - 1))) / 2
        end
        pseudovalues[g] = -remaining / count * delta
    end
    weights = length.(groups) ./ n
    center = sum(weights .* pseudovalues)
    se = sqrt(sum(weights .* abs2.(pseudovalues .- center)) / (length(groups) - 1))
    group_means = [average(density[rows]) for rows in groups]
    between = sum(weights .* abs2.(group_means .- average(lp))) * length(groups) / (length(groups) - 1)
    variance = spread(lp) / (n - 1)
    time = variance > 0 ? max(1.0, n / length(groups) * between / variance) : 1.0
    (; se=usable ? se : NaN, time, width=n / length(groups))
end

# The error this package reports, in two passes: the larger of the jackknives on
# single blocks and on pairs, each only with at least `min_blocks` groups that
# are on average `block_ratio` correlation times and the square root of the
# number of draws wide.
function two_pass_error(draws, density, limit; count=size(draws, 2), blocks=SCORE.blocks)
    filled = filter(!isempty, [block_columns(b, blocks, count, limit) for b in 1:blocks])
    pairs = [vcat(collect(block_columns(b - 1, blocks, count, limit)), collect(block_columns(b, blocks, count, limit)))
        for b in 2:2:blocks]
    errors = Float64[]
    for groups in (collect.(filled), filter(!isempty, pairs))
        length(groups) >= SCORE.min_blocks || continue
        j = two_pass_jackknife(draws, density, groups)
        isfinite(j.se) && j.width >= SCORE.block_ratio * j.time && j.width^2 >= sum(length, groups) &&
            push!(errors, j.se)
    end
    isempty(errors) ? NaN : maximum(errors)
end

score_of(state, count, limit) = RKM._block_score(state..., count, limit, SCORE.min_blocks,
    oftype(state[6], SCORE.block_ratio), oftype(state[6], SCORE.growth_cap))

# Stationary AR(1) chains on a standard normal: `tau` is the integrated
# autocorrelation time of every coordinate.
function ar1(rng, d, n, tau)
    phi = (tau - 1) / (tau + 1)
    draws = randn(rng, d, n)
    for j in 2:n
        draws[:, j] .= phi .* draws[:, j-1] .+ sqrt(1 - phi^2) .* draws[:, j]
    end
    draws, [-sum(abs2, x) / 2 for x in eachcol(draws)]
end

@testset "a chain's blocks are the sums of its draws, whatever the rounds" begin
    for (d, n, limit) in ((3, 0, 16), (3, 5, 16), (3, 113, 113), (2, 1000, 1000), (4, 333, 1001), (5, 40, 24))
        draws, density = ar1(Xoshiro(d + n), d, max(n, 1), 3)
        draws .+= 100 .* (1:d)       # a mean far from zero costs the sums no digits
        expected = two_pass_blocks(draws, density, limit; count=min(n, limit))
        for capacity in (1, 7, 64, max(n, 1))
            actual = blocks_of(draws, density, limit; count=min(n, limit), capacity)
            for (a, e) in zip(actual, expected)
                @test a ≈ e rtol=1e-10 atol=1e-9
            end
        end
    end
    # A restart during the round empties the blocks; the dropped round's draws do not count.
    draws, density = ar1(Xoshiro(1), 3, 60, 1)
    state = blocks_of(draws, density, 60; count=40)
    emptied = RKM._stream_block_update(state..., draws[:, 41:47], density[41:47], 7, 40, 60, false)
    @test all(iszero, emptied[1]) && all(iszero, emptied[2]) && all(iszero, emptied[3])
    @test all(iszero, emptied[4]) && all(iszero, emptied[5]) && iszero(emptied[6])
    # The next epoch then starts as a new chain does.
    again = RKM._stream_block_update(emptied..., draws[:, 1:7], density[1:7], 7, 0, 60, true)
    @test all(isequal.(again, blocks_of(draws, density, 60; count=7)))
    # A round without draws changes nothing.
    idle = RKM._stream_block_update(state..., fill(NaN, 3, 7), fill(NaN, 7), 0, 40, 60, true)
    @test all(isequal.(idle, state))
end

@testset "score and ceiling are WarmupHMC's on the same draws" begin
    for (d, n, tau) in ((3, 11, 1), (3, 12, 4), (20, 400, 50), (20, 400, 1), (20, 401, 50), (20, 401, 1),
            (1000, 1000, 125), (1000, 1001, 1), (1000, 1001, 125))
        draws, density = ar1(Xoshiro(n + d), d, n, tau)
        ours = score_of(blocks_of(draws, density, n; capacity=128), n, n)
        score, ceiling = two_pass_score(draws, density, n)
        @test ours[1] ≈ score rtol=1e-10
        @test ours[3] ≈ ceiling rtol=1e-10
        @test ours[3] >= ours[1]
        theirs = WH._log_mass_estimate(nothing, draws, density)
        if iseven(n)
            @test ours[1] ≈ theirs.log_mass rtol=1e-10
            @test ours[3] ≈ theirs.ceiling rtol=1e-10
        elseif n > 100
            # The middle draw of an odd count is in this package's second half and
            # in neither of WarmupHMC's. One coordinate's score differs by about
            # (z^2 - 1) / (2n), where z is the middle draw's distance from the
            # mean of the second half in its standard deviations: there is no
            # bound for a single coordinate. Over d coordinates of independent
            # draws the differences add up to about sqrt(2d) / (2n) nats, either
            # way. A slow chain's second half starts at the middle draw, which
            # then lies further out than its other draws, z^2 = 2 on average for
            # a random walk, so its score is lower here by d / (2n) on average.
            # What is held here is that average and six of those standard
            # deviations, at 20 and at 1,000 coordinates.
            tolerance = 3 * sqrt(2d) / n + (tau == 1 ? 0 : d / (2n))
            @test abs(ours[1] - theirs.log_mass) < tolerance
            @test abs(ours[3] - theirs.ceiling) < tolerance
            tau == 1 || @test ours[1] < theirs.log_mass
        end
    end
    # A chain that still samples has no complete last half and is not corrected.
    draws, density = ar1(Xoshiro(7), 5, 1000, 20)
    for count in (11, 200, 437, 999)
        ours = score_of(blocks_of(draws, density, 1000; count), count, 1000)
        score, ceiling = two_pass_score(draws, density, 1000; count)
        @test ours[1] ≈ score rtol=1e-10
        @test ours[3] ≈ ceiling rtol=1e-10
    end
    # No estimate at ten draws or fewer (`_MIN_LOG_MASS_DRAWS`), nor with a
    # coordinate that never moved, as in WarmupHMC.
    for count in (0, 1, 10)
        @test all(isnan, score_of(blocks_of(draws, density, 1000; count), count, 1000))
    end
    @test WH._MIN_LOG_MASS_DRAWS == 10
    @test isnothing(WH._log_mass_estimate(nothing, draws[:, 1:10], density[1:10]))
    still = copy(draws)
    still[2, :] .= 0.25
    @test all(isnan, score_of(blocks_of(still, density, 1000), 1000, 1000))
    @test isnothing(WH._log_mass_estimate(nothing, still, density))
    # Single precision agrees with double precision on the same draws.
    single = score_of(blocks_of(Float32.(draws), Float32.(density), 1000), 1000, 1000)
    double = score_of(blocks_of(draws, density, 1000), 1000, 1000)
    @test single isa Vector{Float32}
    @test single[1] ≈ double[1] atol=2e-3
    @test single[3] ≈ double[3] atol=2e-3
end

@testset "the error is the block jackknife's on 16 and on 8 blocks" begin
    for (d, n, tau, count) in ((3, 1000, 1, 1000), (20, 1000, 4, 1000), (20, 1001, 1, 1001), (5, 1000, 1, 600),
            (5, 1000, 1, 960), (1000, 1000, 1, 1000), (5, 1000, 60, 1000))
        draws, density = ar1(Xoshiro(3n + d + count), d, n, tau)
        ours = score_of(blocks_of(draws, density, n; count), count, n)
        expected = two_pass_error(draws, density, n; count)
        @test isnan(expected) ? isnan(ours[2]) : isapprox(ours[2], expected; rtol=1e-8)
    end
    # Fewer than eight blocks with draws: no error, but a score and a ceiling.
    draws, density = ar1(Xoshiro(11), 5, 1000, 1)
    early = score_of(blocks_of(draws, density, 1000; count=430), 430, 1000)
    @test isfinite(early[1]) && isnan(early[2]) && isfinite(early[3])
    # The eighth block holds 3 of 440 draws. The width that is tested is the
    # average of the blocks that hold draws, so this chain has an error.
    @test isfinite(score_of(blocks_of(draws, density, 1000; count=440), 440, 1000)[2])
    # A log density that drifts over all draws has no block wide enough.
    drifting = density .+ (1:1000) ./ 10
    @test isnan(score_of(blocks_of(draws, drifting, 1000), 1000, 1000)[2])
    @test isnothing(WH._log_mass_estimate(nothing, draws, drifting).se)
    # A constant log density constrains no block width (`_mass_correlation_time`).
    @test isfinite(score_of(blocks_of(draws, zero(density), 1000), 1000, 1000)[2])
    # A finished chain's blocks are at least the square root of the number of
    # draws wide, as in WarmupHMC: no error below 64 draws, from the 8 pairs up
    # to 255 and from the 16 blocks too from 256.
    for n in (40, 63, 64, 100, 255, 256)
        few, few_density = ar1(Xoshiro(n), 3, n, 1)
        ours = score_of(blocks_of(few, few_density, n), n, n)
        @test isfinite(ours[1]) && isfinite(ours[3])
        @test isnan(ours[2]) == (n < 64)
        n < 64 && @test isnothing(WH._log_mass_estimate(nothing, few, few_density).se)
        pairs = [vcat(collect.(block_columns.((b - 1, b), SCORE.blocks, n, n))...) for b in 2:2:SCORE.blocks]
        single = [collect(block_columns(b, SCORE.blocks, n, n)) for b in 1:SCORE.blocks]
        levels = n < 64 ? () : n < 256 ? (pairs,) : (pairs, single)
        candidates = [j.se for j in (two_pass_jackknife(few, few_density, g) for g in levels)
            if isfinite(j.se) && j.width >= SCORE.block_ratio * j.time]
        n >= 64 && @test ours[2] ≈ maximum(candidates) rtol=1e-8
    end
    # Where the two differ: the block width is tested against the correlation
    # time of the log density alone. WarmupHMC also takes the time of the
    # volume's fluctuation, which the blocks do not hold. One coordinate with a
    # correlation time of 400 draws and a constant log density has an error
    # here, from blocks that are far too narrow, and none in WarmupHMC.
    slow, _ = ar1(Xoshiro(400), 1, 1000, 400)
    @test isfinite(score_of(blocks_of(slow, zeros(1000), 1000), 1000, 1000)[2])
    @test isnothing(WH._log_mass_estimate(nothing, slow, zeros(1000)).se)
    # Where WarmupHMC has an error too, the two agree within a factor of three:
    # WarmupHMC sizes its blocks from an effective sample size, here about 31 of
    # them, and this package takes the larger of 16 and of 8.
    for seed in 1:6, (d, tau) in ((3, 1), (50, 1), (50, 4))
        draws, density = ar1(Xoshiro(100seed + d), d, 1000, tau)
        ours = score_of(blocks_of(draws, density, 1000), 1000, 1000)[2]
        theirs = WH._log_mass_estimate(nothing, draws, density).se
        @test isfinite(ours) && !isnothing(theirs)
        @test theirs / 3 < ours < 3 * theirs
    end
end

@testset "slow mixing does not leave a chain out" begin
    # Eight effective draws of 1,000 coordinates next to an independent chain on
    # the same distribution. Uncorrected, the slow chain scored 89 nats lower.
    thresholds = RKM._quorum_thresholds(values(CHAIN_VERDICT_DEFAULTS)...)
    for seed in 1:3
        rows = map(((seed, 1), (100 + seed, 125))) do (s, tau)
            draws, density = ar1(Xoshiro(s), 1000, 1000, tau)
            mass = score_of(blocks_of(draws, density, 1000; capacity=128), 1000, 1000)
            [4.0 1.0 0.0 mass[1] mass[2] 1.0 mass[3] NaN NaN]
        end
        verdict = RKM._admit(vcat(rows...), [0 NaN NaN NaN; 0 NaN NaN NaN], true, thresholds)[1]
        @test verdict[:, 1] == [2, 2]
    end
end

@testset "the warm-up keeps a chain's blocks in step with its draws" begin
    g = ScaledGaussian([0.5, 1.0, 3.0])
    proto = warmuphmc_prototype(Float64, 3; n_draws=200)
    method = warmuphmc_method(; value_and_gradient=gaussian_target(g), prototype=proto)
    start(seed) = warmuphmc_state(method, proto; key=UInt64(seed), position=randn(Xoshiro(seed), 3),
        inverse_mass=ones(3))
    names = (:block_means, :block_squares, :block_range, :density_means, :density_squares, :density_max)
    for seed in 1:2
        state = start(seed)
        @test all(isnan, read!(state, :summary)[[4, 5, 7, 8, 9]])
        traces = advance_streaming!(quorum_state([state], method; min_completed=1))[1]
        # The blocks hold the draws of the epoch the chain ended in, and of no other.
        draws = traces[read!(state, :restarts)]
        @test size(draws, 2) == read!(state, :draw_index) == 200
        density = [LDP.logdensity(g, x) for x in eachcol(draws)]
        for (name, expected) in zip(names, two_pass_blocks(draws, density, 200))
            @test read!(state, name) ≈ expected rtol=1e-9 atol=1e-9
        end
        mass = read!(state, :mass)
        score, ceiling = two_pass_score(draws, density, 200)
        @test mass[1] ≈ score rtol=1e-9
        @test mass[3] ≈ ceiling rtol=1e-9
        @test mass[1] ≈ WH._log_mass_estimate(nothing, draws, density).log_mass rtol=1e-9
        expected_error = two_pass_error(draws, density, 200)
        @test isnan(expected_error) ? isnan(mass[2]) : isapprox(mass[2], expected_error; rtol=1e-6)
        summary = read!(state, :summary)
        @test length(summary) == 9
        @test isequal(summary[[4, 5, 7]], mass)
        @test isequal(summary[8:9], [read!(state, :window_step), read!(state, :previous_window_step)])
        @test summary[8] > 0
    end
    # A chain that restarts with all its draws recorded. Its rising gate is set
    # to fire whenever it is read, so the chain restarts twice, each time after
    # `n_draws` draws. The blocks hold the last epoch's draws and none of those
    # that the two restarts dropped.
    state = start(3)
    assign!(state, :max_log_density_rise, -Inf)
    traces = advance_streaming!(quorum_state([state], method; min_completed=1))[1]
    restarts = read!(state, :restarts)
    @test read!(state, :rising_restarts) == 2 && restarts >= 2
    @test count(epoch -> epoch != restarts && size(traces[epoch], 2) == 200, keys(traces)) == 2
    draws = traces[restarts]
    @test size(draws, 2) == read!(state, :draw_index) == 200
    density = [LDP.logdensity(g, x) for x in eachcol(draws)]
    for (name, expected) in zip(names, two_pass_blocks(draws, density, 200))
        @test read!(state, name) ≈ expected rtol=1e-9 atol=1e-9
    end
    # A chain the quorum left out while it ran evaluates nothing more.
    state = start(9)
    RKM._run!(state, method.method.body)
    evaluations = read!(state, :evaluations)
    @test evaluations > 0 && read!(state, :phase) <= 3
    assign!(state, :verdict, [4.0, 0.5, NaN, NaN])
    RKM._run!(state, method.method.body)
    @test read!(state, :evaluations) == evaluations
end

@testset "the typed kernels and a prototype's blocks" begin
    for T in (Float32, Float64)
        kernels = RKM._stream_kernels(T)
        @test keys(kernels) == (:record, :record_counts, :blocks, :mass)
        initial = RKM._score_initial(T, 3)
        @test size(initial.block_means) == size(initial.block_squares) == (3, SCORE.blocks)
        @test size(initial.block_range) == (3, 2)
        @test length(initial.density_means) == length(initial.density_squares) == SCORE.blocks
        @test initial.mass_min_blocks == SCORE.min_blocks
        @test initial.mass_block_ratio isa T && initial.mass_growth_cap isa T
    end
    @test_throws ArgumentError RKM._score_initial(Float64, 3; score=(; SCORE..., blocks=15))
    @test_throws ArgumentError RKM._score_initial(Float64, 3; score=(; SCORE..., min_blocks=17))
end

@testset "the blocks, the score and the verdict are emitted for JAX" begin
    for T in (Float32, Float64)
        stream = RKM._stream_kernels(T)
        source = jax_kernels((; stream.blocks, stream.mass))
        @test occursin("\nblocks = ", source) && occursin("\nmass = ", source)
    end
    proto = warmuphmc_prototype(Float64, 3; n_draws=200)
    method = warmuphmc_method(; value_and_gradient=gaussian_target(ScaledGaussian([0.5, 1.0, 3.0])),
        prototype=proto)
    # A chain carries its blocks and its window steps from one round to the next.
    carried = warmuphmc_carried(method)
    @test issubset((:block_means, :block_squares, :block_range, :density_means, :density_squares,
        :density_max, :window_step, :previous_window_step), carried)
    source = jax_source(method, carried)
    @test occursin("def judge_quorum", source)
end

# The verdict's numbers in JAX are test/quorum.jl's: its scripted chains run
# through the emitted quorum and every verdict is compared with the native one.
@testset "the emitted blocks and score give the native numbers in JAX" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted blocks and score"
    else
        literal(x) = isnan(x) ? "nan" : isinf(x) ? (x > 0 ? "inf" : "-inf") : repr(x)
        list(x::Real) = literal(x)
        list(x::AbstractVector) = "[" * join(literal.(x), ", ") * "]"
        list(x::AbstractMatrix) = "[" * join((list(row) for row in eachrow(x)), ", ") * "]"
        # Coordinates, the chain's `n_draws`, how many of them it has, their
        # correlation time and the round's capacity: a finished chain with an
        # error, a running chain, an odd count, a chain below 64 draws and one
        # that has no score yet.
        sizes = ((3, 300, 300, 5, 64), (3, 300, 120, 5, 7), (20, 401, 401, 1, 128), (2, 40, 40, 1, 40),
            (3, 16, 8, 1, 8))
        mktempdir() do dir
            stream = RKM._stream_kernels(Float64)
            write(joinpath(dir, "score_kernels.py"), jax_kernels((; stream.blocks, stream.mass)))
            scores = Vector{Float64}[]
            open(joinpath(dir, "cases.py"), "w") do io
                println(io, "from math import inf, nan")
                println(io, "BLOCKS, MIN_BLOCKS = ", SCORE.blocks, ", ", SCORE.min_blocks)
                println(io, "BLOCK_RATIO, GROWTH_CAP = ", repr(Float64(SCORE.block_ratio)), ", ",
                    repr(Float64(SCORE.growth_cap)))
                println(io, "CASES = [")
                for (d, limit, count, tau, capacity) in sizes
                    draws, density = ar1(Xoshiro(d + limit + count), d, limit, tau)
                    draws .+= 100 .* (1:d)
                    state = blocks_of(draws, density, limit; count, capacity)
                    push!(scores, score_of(state, count, limit))
                    println(io, "    (\"", count, " of ", limit, " draws of ", d, " coordinates\", ", list(draws), ", ",
                        list(density), ", ", limit, ", ", count, ", ", capacity, ", [", join(list.(state), ", "),
                        "], ", list(scores[end]), "),")
                end
                println(io, "]")
            end
            # The cases are what they are said to be.
            @test isfinite.(getindex.(scores, 2)) == [true, false, true, false, false]
            @test isfinite.(getindex.(scores, 1)) == [true, true, true, true, false]
            @test success(pipeline(`$python $(joinpath(@__DIR__, "streaming.py")) $dir`; stdout, stderr))
        end
    end
end

end # module
