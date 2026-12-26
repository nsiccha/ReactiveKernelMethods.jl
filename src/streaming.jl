# Bounded sampling output and the score of a chain's retained draws. The host
# persists each round before the buffers are reused. A chain sums its draws up
# in blocks once per round. Score, error and ceiling follow from the blocks, so
# no host keeps running sums and judging a chain again reads no draws.

"""
    CHAIN_SCORE_DEFAULTS

The constants of a chain's score and its error, by name:

- `blocks = 16`: how many equal blocks of its `n_draws` draws a chain sums up.
- `min_blocks = 8`: the fewest blocks an error is estimated from, as in
  WarmupHMC's `_mass_jackknife`. The blocks are also at least the square root
  of the number of draws wide on average, so a chain has no error below 64
  draws. In a finished chain every block has that width, as in WarmupHMC; the
  last block of a chain that still samples can be narrower.
- `block_ratio = 2`: a block must be at least this many correlation times of
  the log density wide.
- `growth_cap = log(2)`: the most one coordinate's log variance may grow from
  the halves of the draws to all of them (`_volume_bias`).

A prototype carries the last three as `mass_min_blocks`, `mass_block_ratio`
and `mass_growth_cap`, and the first as the width of its block arrays.
"""
const CHAIN_SCORE_DEFAULTS = (; blocks=16, min_blocks=8, block_ratio=2.0, growth_cap=log(2.0))

# One retained draw's bookkeeping: its density, its divergence flag and the
# counts. The blocks are not updated here: under `vmap` a branch's outputs are
# selected whole, and this branch is reached at every evaluation.
@traceable function _stream_counted(densities, divergent_flags, used, count, limit, divergences,
        density, divergent)
    next_densities = copy(densities)
    next_flags = copy(divergent_flags)
    next_used, next_count, next_divergences = used, count, divergences
    if count < limit
        next_used = used + 1
        next_count = count + 1
        next_divergences = divergences + divergent
        next_densities[next_used] = density
        next_flags[next_used] = divergent
    end
    return next_densities, next_flags, next_used, next_count, next_divergences
end

@traceable function _stream_retained(draws, densities, divergent_flags, used, count, limit,
        divergences, column, density, divergent)
    counted = _stream_counted(densities, divergent_flags, used, count, limit, divergences,
        density, divergent)
    next_draws = copy(draws)
    if count < limit
        next_draws[:, counted[3]] = column
    end
    return next_draws, counted[1], counted[2], counted[3], counted[4], counted[5]
end

@kernel _stream_draw(draws, densities, flags, used, count, limit, divergences,
        model_position, logdensity, log_jacobian, divergent) = begin
    recorded = _stream_retained(draws, densities, flags, used, count, limit, divergences,
        model_position, logdensity - log_jacobian, divergent)
    new_draws = recorded[1]
    new_densities = recorded[2]
    new_flags = recorded[3]
    new_used = recorded[4]
    new_count = recorded[5]
    new_divergences = recorded[6]
    return new_draws, new_densities, new_flags, new_used, new_count, new_divergences
end

# The retained draw's bookkeeping alone; the caller stores its column.
@kernel _stream_count(densities, flags, used, count, limit, divergences,
        logdensity, log_jacobian, divergent) = begin
    counted = _stream_counted(densities, flags, used, count, limit, divergences,
        logdensity - log_jacobian, divergent)
    new_densities = counted[1]
    new_flags = counted[2]
    new_used = counted[3]
    new_count = counted[4]
    new_divergences = counted[5]
    return new_densities, new_flags, new_used, new_count, new_divergences
end

# A chain's blocks after one round. Block `b` of `blocks` holds the draws
# `div((b - 1) * limit, blocks) + 1` to `div(b * limit, blocks)` of the `limit`
# a chain keeps, which are WarmupHMC's offsets (`_mass_jackknife`), and for an
# odd `limit` the middle draw lies in the second half of the blocks.
# `block_means` and `block_squares` hold every coordinate's mean and sum of
# squared deviations within each block, `block_range` its smallest and largest
# value, `density_means` and `density_squares` the same two moments of the
# model-frame log density and `density_max` its largest value. A block without
# draws holds zeros.
#
# The round's buffer holds `used` new draws of one epoch in its first columns,
# after `start` earlier draws of that epoch. With `same_epoch` false a restart
# dropped the epoch during the round: the blocks are emptied and the buffer's
# draws, which were dropped too, are not added.
#
# Every statement works on whole arrays: there is no loop over the blocks, no
# comprehension and no write into a slice. ReactiveKernels then gives each
# statement a buffer it keeps from one call to the next, and writes JAX a text
# without a loop.
@traceable function _stream_block_update(block_means, block_squares, block_range, density_means,
        density_squares, density_max, draws, densities, used, start, limit, same_epoch)
    nil = zero(eltype(block_means))
    unit = one(eltype(block_means))
    huge = convert(eltype(block_means), Inf)
    blocks = length(density_means)
    means = ifelse.(same_epoch, block_means, nil)
    squares = ifelse.(same_epoch, block_squares, nil)
    lp_means = permutedims(ifelse.(same_epoch, density_means, nil))
    lp_squares = permutedims(ifelse.(same_epoch, density_squares, nil))
    fresh = ifelse(same_epoch, used, 0)
    before = ifelse(same_epoch, start, 0)
    n = max(limit, 1)
    # Column `j` of the round's buffer is draw `before + j` of the epoch, and
    # block `b` holds the epoch's draws after `lo[b]` up to `hi[b]`. `weights`
    # has a row for every column of the buffer and a column for every block:
    # 1 where the draw lies in the block. What follows it up to `divisor` is a
    # row with one entry for every block.
    column = eachindex(densities)
    block = eachindex(density_means)
    valid = column .<= fresh
    row = permutedims(valid)
    lo = div.((block .- 1) .* n, blocks)
    hi = div.(block .* n, blocks)
    place = before .+ column
    weights = ifelse.(valid .& (place .> permutedims(lo)) .& (place .<= permutedims(hi)), unit, nil)
    added = sum(weights; dims=1)
    had = permutedims(unit .* min.(max.(before .- lo, 0), hi .- lo))
    # A block none of the round's draws lies in keeps its numbers as they are,
    # also where the buffer's unused columns hold no number.
    touched = added .> 0
    # Merge a block's earlier draws with the round's: `share` of the merged
    # block is new, and `had * share` weighs the two means' distance.
    share = added ./ max.(had .+ added, unit)
    divisor = max.(added, unit)
    # Sums are taken about the round's first draw, so that their difference of
    # squares loses no digits to a mean far from zero.
    shift = draws[:, 1]
    centered = ifelse.(row, draws .- shift, nil)
    squared = centered .* centered
    sums = centered * weights
    sum_squares = squared * weights
    delta = shift .+ sums ./ divisor .- means
    # Rounding can leave the spread of equal values just below zero.
    new_squares = ifelse.(touched, squares .+ max.(sum_squares .- sums .* sums ./ divisor, nil) .+
        delta .* delta .* (had .* share), squares)
    new_means = ifelse.(touched, means .+ delta .* share, means)
    lp_shift = densities[1]
    lp_centered = ifelse.(valid, densities .- lp_shift, nil)
    lp_sum = sum(weights .* lp_centered; dims=1)
    lp_sum_squares = sum(weights .* lp_centered .* lp_centered; dims=1)
    lp_delta = lp_shift .+ lp_sum ./ divisor .- lp_means
    new_density_squares = vec(ifelse.(touched, lp_squares .+
        max.(lp_sum_squares .- lp_sum .* lp_sum ./ divisor, nil) .+ lp_delta .* lp_delta .* (had .* share),
        lp_squares))
    new_density_means = vec(ifelse.(touched, lp_means .+ lp_delta .* share, lp_means))
    kept = same_epoch & (start > 0)
    any_draw = before + fresh > 0
    low = min.(ifelse.(kept, block_range[:, 1], huge), vec(minimum(ifelse.(row, draws, huge); dims=2)))
    high = max.(ifelse.(kept, block_range[:, 2], -huge), vec(maximum(ifelse.(row, draws, -huge); dims=2)))
    new_range = hcat(ifelse.(any_draw, low, nil), ifelse.(any_draw, high, nil))
    lp_max = max(ifelse(kept, density_max, -huge), maximum(ifelse.(valid, densities, -huge)))
    new_density_max = ifelse(any_draw, lp_max, nil)
    return new_means, new_squares, new_range, new_density_means, new_density_squares, new_density_max
end

@kernel _stream_blocks(block_means, block_squares, block_range, density_means, density_squares,
        density_max, draws, densities, used, start, limit, same_epoch) = begin
    updated = _stream_block_update(block_means, block_squares, block_range, density_means,
        density_squares, density_max, draws, densities, used, start, limit, same_epoch)
    new_means = updated[1]
    new_squares = updated[2]
    new_range = updated[3]
    new_density_means = updated[4]
    new_density_squares = updated[5]
    new_density_max = updated[6]
    return new_means, new_squares, new_range, new_density_means, new_density_squares, new_density_max
end

# How many of a chain's first `count` draws lie in each block.
@traceable function _block_counts(density_means, count, limit)
    T = eltype(density_means)
    blocks = length(density_means)
    n = max(limit, 1)
    [convert(T, min(max(count - div((b - 1) * n, blocks), 0),
        div(b * n, blocks) - div((b - 1) * n, blocks))) for b in eachindex(density_means)]
end

# The draws of the blocks with a positive `member` entry as one set: their
# number, and every coordinate's mean and sum of squared deviations.
@traceable function _merged_blocks(block_means, block_squares, counts, member)
    T = eltype(block_means)
    total = sum(counts .* member)
    average = zeros(T, size(block_means, 1))
    for b in eachindex(counts)
        average = average .+ block_means[:, b] .* (counts[b] * member[b] / max(total, one(T)))
    end
    squares = zeros(T, size(block_means, 1))
    for b in eachindex(counts)
        deviation = block_means[:, b] .- average
        squares = squares .+ (block_squares[:, b] .+ counts[b] .* deviation .* deviation) .* member[b]
    end
    return total, average, squares
end

# How far slow mixing biases the log volume low (WarmupHMC's `_volume_bias`):
# half the growth of every coordinate's log variance from the halves of the
# draws to all of them, capped at `cap`, a random walk's growth of log 2. The
# bias falls as 1 / n, so this growth estimates what is still missing from all
# the draws. `squares` holds every coordinate's sum of squared deviations over
# all `count` draws, `first_half` and `last_half` over the `first_count` and
# `last_count` draws at either end.
@traceable function _volume_bias(squares, first_half, last_half, count, first_count, last_count, cap)
    growth = log.(squares ./ (count - 1)) .-
        (log.(first_half ./ (first_count - 1)) .+ log.(last_half ./ (last_count - 1))) ./ 2
    sum(min.(growth, cap)) / 2
end

# The standard error of the score from deleting one group of `group`
# neighbouring blocks at a time: WarmupHMC's block jackknife
# (`_mass_jackknife`), which deletes a group's draws from the whole score, log
# density and log volume together, about the mean of all draws. A group is
# weighted by its share of the draws, so the unfinished last block of a chain
# that still samples counts for what it holds.
#
# There is no error (NaN) with fewer than `min_blocks` groups, when deleting a
# group leaves a coordinate without variance, when the groups are narrower
# than the square root of the number of draws (WarmupHMC's `width =
# max(sqrt(n), 2tau)`: no error below `min_blocks^2` draws), or narrower than
# `block_ratio` correlation times of the log density. That time is the
# groups' width times the variance of the group means over the variance of the
# draws, and 1 for a constant log density.
#
# The width in both tests is the average: the number of draws over the number
# of groups that hold draws. In a finished chain every group has it, and
# WarmupHMC scores finished chains only. The last group of a chain that still
# samples can be far narrower: with `n_draws = 1000` and 440 draws the eighth
# block holds 3 draws, and the chain has an error from eight groups. That
# group counts as one of the `min_blocks`, and by its share of the draws it
# adds little to the error.
#
# WarmupHMC takes the largest of three correlation times: the log density's,
# that of the volume's fluctuation at each draw, and that of their sum. The
# blocks hold every group's mean of the last two, but not their variance over
# the draws, which needs fourth moments of the coordinates. So a chain whose
# log density mixes quickly while its coordinates mix slowly has an error here
# and none in WarmupHMC (`test/streaming.jl` has one).
@traceable function _block_jackknife(block_means, block_squares, density_means, counts, average, squares,
        density_mean, density_spread, group, min_blocks, block_ratio)
    T = eltype(block_means)
    d = convert(T, size(block_means, 1))
    k = sum(counts)
    pseudovalues = zeros(T, length(counts))
    weights = zeros(T, length(counts))
    between = zero(T)
    groups = zero(T)
    usable = true
    c = zero(T)
    e = zero(T)
    a = zeros(T, size(block_means, 1))
    q = zeros(T, size(block_means, 1))
    for b in eachindex(counts)
        deviation = block_means[:, b] .- average
        c = c + counts[b]
        e = e + counts[b] * (density_means[b] - density_mean)
        a = a .+ counts[b] .* deviation
        q = q .+ block_squares[:, b] .+ counts[b] .* deviation .* deviation
        if rem(b, group) == 0
            if c > 0
                remaining = k - c
                removed = (q .+ a .* a ./ remaining) ./ squares
                if maximum(removed) < 1
                    delta = -e / remaining + sum(log1p.(-removed)) / 2 + d * log1p(c / (remaining - 1)) / 2
                    # The whole score is the same constant in every pseudovalue.
                    pseudovalues[b] = -remaining / c * delta
                else
                    usable = false
                end
                weights[b] = c / k
                between = between + (c / k) * (e / c) * (e / c)
                groups = groups + 1
            end
            c = zero(T)
            e = zero(T)
            a = zeros(T, size(block_means, 1))
            q = zeros(T, size(block_means, 1))
        end
    end
    standard_error = convert(T, NaN)
    if usable & (groups >= min_blocks)
        width = k / groups
        variance = density_spread / (k - 1)
        correlation_time = one(T)
        if variance > 0
            correlation_time = max(one(T), width * between * groups / (groups - 1) / variance)
        end
        # `k >= groups^2`: the groups are `sqrt(k)` draws wide on average.
        if (width >= block_ratio * correlation_time) & (k >= groups * groups)
            center = sum(weights .* pseudovalues)
            standard_error = sqrt(sum(weights .* (pseudovalues .- center) .* (pseudovalues .- center)) /
                (groups - 1))
        end
    end
    standard_error
end

# WarmupHMC's log-mass estimate (`_log_mass_estimate`) from a chain's blocks:
# score, standard error and ceiling.
#
# The score is the mean model-frame log density of the retained draws plus the
# sum of their coordinates' log standard deviations, corrected for slow mixing
# once the chain has all its `limit` draws. A chain still sampling has no
# complete last half. Its uncorrected score errs low, so it leaves no sibling
# out by mistake. There is no estimate at ten draws or fewer.
#
# The error is the block jackknife's on all blocks and on pairs of neighbours:
# the larger of the two where both have one, and NaN where neither has. With
# 16 blocks a finished chain has one from the pairs from 64 draws and from the
# single blocks from 256.
#
# The ceiling is the highest score any weighting of these draws can reach: no
# weighted mean of the log densities exceeds their maximum, and no weighted
# standard deviation of a coordinate exceeds half its range. It is never below
# the score, and stands in for the error of a chain that has none.
@traceable function _block_score(block_means, block_squares, block_range, density_means, density_squares,
        density_max, count, limit, min_blocks, block_ratio, growth_cap)
    T = eltype(block_means)
    score = convert(T, NaN)
    standard_error = convert(T, NaN)
    ceiling = convert(T, NaN)
    # Values for the comprehension below, as in `_stream_block_update`.
    member = one(T)
    other = zero(T)
    if count > 10
        half = div(length(density_means), 2)
        d = convert(T, size(block_means, 1))
        counts = _block_counts(density_means, count, limit)
        everything = ones(T, length(density_means))
        whole = _merged_blocks(block_means, block_squares, counts, everything)
        k = whole[1]
        half_ranges = (block_range[:, 2] .- block_range[:, 1]) ./ 2
        # A coordinate that never moved has no volume, and the chain no score
        # (WarmupHMC's `all(>(0), m2)`). The range tells exactly: sums of
        # squares merged from blocks can round to just above zero.
        if (minimum(half_ranges) > 0) & (minimum(whole[3]) > 0)
            density_mean = sum(counts .* density_means) / k
            estimate = density_mean + sum(log.(whole[3] ./ (k - 1))) / 2
            if count == limit
                first_member = [ifelse(b <= half, member, other) for b in eachindex(density_means)]
                first_half = _merged_blocks(block_means, block_squares, counts, first_member)
                last_half = _merged_blocks(block_means, block_squares, counts, everything .- first_member)
                estimate = estimate + _volume_bias(whole[3], first_half[3], last_half[3], k, first_half[1],
                    last_half[1], growth_cap)
            end
            if isfinite(estimate)
                score = estimate
                ceiling = max(score, density_max + sum(log.(half_ranges)) + d * log(k / (k - 1)) / 2)
                density_spread = sum(density_squares .+
                    counts .* (density_means .- density_mean) .* (density_means .- density_mean))
                single = _block_jackknife(block_means, block_squares, density_means, counts, whole[2],
                    whole[3], density_mean, density_spread, 1, min_blocks, block_ratio)
                paired = _block_jackknife(block_means, block_squares, density_means, counts, whole[2],
                    whole[3], density_mean, density_spread, 2, min_blocks, block_ratio)
                if isfinite(single)
                    standard_error = single
                end
                if isfinite(paired)
                    # Also where the single blocks have no error: NaN is not at least `paired`.
                    if !(standard_error >= paired)
                        standard_error = paired
                    end
                end
            end
        end
    end
    [score, standard_error, ceiling]
end

@kernel _stream_mass(block_means, block_squares, block_range, density_means, density_squares,
        density_max, count, limit, min_blocks, block_ratio, growth_cap) = begin
    estimate = _block_score(block_means, block_squares, block_range, density_means, density_squares,
        density_max, count, limit, min_blocks, block_ratio, growth_cap)
end

# Summary row for the quorum: phase, step size, divergent fraction of the
# retained draws, log mass, its standard error, whether the chain keeps draws,
# the ceiling of the log mass, and the step size at the chain's latest window
# end and at the one before (`_admit` reads the columns by number).
@traceable function _chain_summary_value(phase, step_size, divergences, count, estimate, window_step,
        previous_window_step)
    T = eltype(estimate)
    keeps = ifelse((phase == 4) | ((phase == 3) & (count > 0)), one(T), zero(T))
    fraction = ifelse(count > 0, convert(T, divergences) / convert(T, max(count, 1)), zero(T))
    [convert(T, phase), convert(T, step_size), fraction, estimate[1], estimate[2], keeps, estimate[3],
        convert(T, window_step), convert(T, previous_window_step)]
end
@kernel _chain_summary(phase, step_size, divergences, count, estimate, window_step,
        previous_window_step) = begin
    summary = _chain_summary_value(phase, step_size, divergences, count, estimate, window_step,
        previous_window_step)
end

function _stream_kernels(::Type{T}) where {T}
    vector, matrix = Vector{T}, Matrix{T}
    kernel = _typed_kernel
    record = kernel(_stream_draw, (:new_draws, :new_densities, :new_flags, :new_used, :new_count,
        :new_divergences),
        (draws=matrix, densities=vector, flags=Vector{Bool}, used=Int, count=Int, limit=Int,
         divergences=Int, model_position=vector, logdensity=T, log_jacobian=T, divergent=Bool))
    record_counts = kernel(_stream_count, (:new_densities, :new_flags, :new_used, :new_count,
        :new_divergences),
        (densities=vector, flags=Vector{Bool}, used=Int, count=Int, limit=Int, divergences=Int,
         logdensity=T, log_jacobian=T, divergent=Bool))
    block_types = (block_means=matrix, block_squares=matrix, block_range=matrix, density_means=vector,
        density_squares=vector, density_max=T)
    blocks = kernel(_stream_blocks, (:new_means, :new_squares, :new_range, :new_density_means,
        :new_density_squares, :new_density_max),
        (; block_types..., draws=matrix, densities=vector, used=Int, start=Int, limit=Int, same_epoch=Bool))
    mass = kernel(_stream_mass, :estimate,
        (; block_types..., count=Int, limit=Int, min_blocks=Int, block_ratio=T, growth_cap=T))
    (; record, record_counts, blocks, mass)
end

function _stream_initial(::Type{T}, dimension, capacity) where {T}
    # A `Vector{Bool}`, as the record kernel is typed for; `falses` is a `BitVector`.
    (; trace_divergent=fill(false, capacity), trace_count=0, trace_epoch=0, trace_start=0,
        trace_transition_start=0, transitions=0)
end

# The empty blocks of one chain and the score's constants (`CHAIN_SCORE_DEFAULTS`).
function _score_initial(::Type{T}, dimension; score=CHAIN_SCORE_DEFAULTS) where {T}
    blocks = Int(score.blocks)
    blocks >= 2 && iseven(blocks) || throw(ArgumentError("a chain's score needs an even number of blocks"))
    2 <= score.min_blocks <= blocks || throw(ArgumentError("min_blocks must lie in 2:$blocks"))
    score.block_ratio > 0 && score.growth_cap > 0 ||
        throw(ArgumentError("block_ratio and growth_cap must be positive"))
    (; block_means=zeros(T, dimension, blocks), block_squares=zeros(T, dimension, blocks),
        block_range=zeros(T, dimension, 2), density_means=zeros(T, blocks), density_squares=zeros(T, blocks),
        density_max=zero(T), mass_min_blocks=Int(score.min_blocks), mass_block_ratio=T(score.block_ratio),
        mass_growth_cap=T(score.growth_cap))
end

"""
    advance_streaming!(carry::QuorumState)

Run a streaming quorum to completion (or until `stop(carry)` holds after a
round) natively, as `run_fits` does on JAX: after every round, each chain's
streamed draws join its epoch's host record, which must continue where the
round before ended. Once all chains are ready, the method shares tuning before
judging the round. Returns, per chain, every streamed draw by epoch
(`Dict(epoch => coordinates × draws)`).

A call that throws, by an error of a kernel or of `stop`, by a trace that does
not continue or by an interrupt, leaves the carry and every chain as they were
before the call. The draws are returned only at the end, so the rounds that
the call completed are put back with the round that threw: nothing has moved
past a draw that the caller did not get, and the same call again streams
every draw again.
"""
function advance_streaming!(carry::QuorumState; stop=carry -> false)
    _or_as_it_was(() -> _advance_streaming!(carry, stop), carry)
end

# The rounds of `advance_streaming!`. test/streaming_host_isolated.jl loads this file from the line of that
# function on, by its text, and runs both functions on a carry of its own.
function _advance_streaming!(carry::QuorumState, stop)
    states = carry.states
    T = eltype(read!(first(states), :draws))
    recorded = [Dict{Int,Int}() for _ in states]
    traces = [Dict{Int,Vector{Matrix{T}}}() for _ in states]
    while !carry.finished
        for (i, state) in enumerate(states)
            run!(state, carry.method.method)
            _between!(state, carry.method)
            n, epoch = read!(state, :trace_count), read!(state, :trace_epoch)
            if n > 0
                get(recorded[i], epoch, 0) == read!(state, :trace_start) ||
                    throw(ArgumentError("chain $i streamed a non-contiguous trace"))
                recorded[i][epoch] = read!(state, :trace_start) + n
                draws = read!(state, :draws)
                # Retain an owned snapshot before the next round can reuse the
                # buffer. Assemble once at return, without recopying earlier rounds.
                block = draws[:, 1:n]
                blocks = get!(Vector{Matrix{T}}, traces[i], epoch)
                if !isempty(blocks) && size(first(blocks), 1) != size(block, 1)
                    throw(DimensionMismatch("number of rows of each array must match (got ($(size(first(blocks), 1)), $(size(block, 1))))"))
                end
                push!(blocks, block)
            end
        end
        _finish_round!(carry)
        stop(carry) && break
    end
    [Dict{Int,Matrix{T}}(epoch => reduce(hcat, blocks) for (epoch, blocks) in trace)
        for trace in traces]
end
