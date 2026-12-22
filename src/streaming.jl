# Bounded sampling output. The host persists each round before reusing the
# buffers, and supplies density prefix endpoints for the current batch means.
# Prefix accumulation, moments and the log-mass calculation remain RK kernels.
# One retained draw's bookkeeping, without its column: densities, prefixes,
# divergence flags, counts and moments.
@traceable function _stream_counted(densities, prefixes, divergent_flags, used, count, limit,
        divergences, moments, density_sum, column, density, divergent)
    next_densities = copy(densities)
    next_prefixes, next_flags = copy(prefixes), copy(divergent_flags)
    next_moments = copy(moments)
    next_used, next_count, next_divergences = used, count, divergences
    next_sum = density_sum
    if count < limit
        next_used = used + 1
        next_count = count + 1
        next_divergences = divergences + divergent
        next_sum = density_sum + density
        # Whole columns: a loop over coordinates would emit a JAX loop of
        # `d` iterations at every recorded draw.
        delta = column .- moments[:, 1]
        mean = moments[:, 1] .+ delta ./ next_count
        next_moments[:, 1] = mean
        next_moments[:, 2] = moments[:, 2] .+ delta .* (column .- mean)
        next_densities[next_used] = density
        next_prefixes[next_used] = next_sum
        next_flags[next_used] = divergent
    end
    return next_densities, next_prefixes, next_flags, next_used, next_count, next_divergences,
        next_moments, next_sum
end

@traceable function _stream_retained(draws, densities, prefixes, divergent_flags, used,
        count, limit, divergences, moments, density_sum, column, density, divergent)
    counted = _stream_counted(densities, prefixes, divergent_flags, used, count, limit,
        divergences, moments, density_sum, column, density, divergent)
    next_draws = copy(draws)
    if count < limit
        next_draws[:, counted[4]] = column
    end
    return next_draws, counted[1], counted[2], counted[3], counted[4], counted[5], counted[6],
        counted[7], counted[8]
end

@kernel _stream_draw(draws, densities, prefixes, flags, used, count, limit, divergences,
        moments, density_sum, model_position, logdensity, log_jacobian, divergent) = begin
    recorded = _stream_retained(draws, densities, prefixes, flags, used, count, limit,
        divergences, moments, density_sum, model_position, logdensity - log_jacobian, divergent)
    new_draws = recorded[1]
    new_densities = recorded[2]
    new_prefixes = recorded[3]
    new_flags = recorded[4]
    new_used = recorded[5]
    new_count = recorded[6]
    new_divergences = recorded[7]
    new_moments = recorded[8]
    new_sum = recorded[9]
    return new_draws, new_densities, new_prefixes, new_flags, new_used, new_count,
        new_divergences, new_moments, new_sum
end

# The retained draw's bookkeeping alone; the caller stores its column.
@kernel _stream_count(densities, prefixes, flags, used, count, limit, divergences,
        moments, density_sum, model_position, logdensity, log_jacobian, divergent) = begin
    counted = _stream_counted(densities, prefixes, flags, used, count, limit,
        divergences, moments, density_sum, model_position, logdensity - log_jacobian, divergent)
    new_densities = counted[1]
    new_prefixes = counted[2]
    new_flags = counted[3]
    new_used = counted[4]
    new_count = counted[5]
    new_divergences = counted[6]
    new_moments = counted[7]
    new_sum = counted[8]
    return new_densities, new_prefixes, new_flags, new_used, new_count, new_divergences,
        new_moments, new_sum
end

@traceable function _stream_log_mass(moments, density_sum, count, prefix, prefix_count)
    T = eltype(moments)
    mass, error = convert(T, NaN), convert(T, NaN)
    if count > 10
        count == prefix_count || throw(ArgumentError("publish current density prefix endpoints before judging"))
        k = convert(T, count)
        mass = density_sum / k + sum(log(moments[i, 2] / (k - 1)) for i in axes(moments, 1)) / 2
        batch_size = max(1, div(count, 20))
        batches = min(20, div(count, batch_size))
        batch_means = [(prefix[b + 1] - prefix[b]) / batch_size for b in 1:20]
        nb = convert(T, batches)
        mean_batch = sum(batch_means[b] for b in 1:20 if b <= batches) / nb
        spread = sum((batch_means[b] - mean_batch)^2 for b in 1:20 if b <= batches) / (nb - 1)
        error = sqrt(spread / nb)
    end
    [mass, error]
end

@kernel _stream_mass(moments, density_sum, count, prefix, prefix_count) = begin
    estimate = _stream_log_mass(moments, density_sum, count, prefix, prefix_count)
end

@kernel _reset_stream(moments, density_sum) = begin
    new_moments = zeros(eltype(moments), size(moments, 1), 2)
    new_sum = zero(density_sum)
    return new_moments, new_sum
end

@kernel _increment(count) = begin
    next = count + 1
end

function _stream_kernels(::Type{T}) where {T}
    vector, matrix = Vector{T}, Matrix{T}
    kernel(spec, want, types) = PureKernel(spec; have=Tuple(keys(types)), want, types)
    record = kernel(_stream_draw, (:new_draws, :new_densities, :new_prefixes, :new_flags,
        :new_used, :new_count, :new_divergences, :new_moments, :new_sum),
        (draws=matrix, densities=vector, prefixes=vector, flags=Vector{Bool}, used=Int,
         count=Int, limit=Int, divergences=Int, moments=matrix, density_sum=T,
         model_position=vector, logdensity=T, log_jacobian=T, divergent=Bool))
    record_counts = kernel(_stream_count, (:new_densities, :new_prefixes, :new_flags,
        :new_used, :new_count, :new_divergences, :new_moments, :new_sum),
        (densities=vector, prefixes=vector, flags=Vector{Bool}, used=Int,
         count=Int, limit=Int, divergences=Int, moments=matrix, density_sum=T,
         model_position=vector, logdensity=T, log_jacobian=T, divergent=Bool))
    mass = kernel(_stream_mass, :estimate,
        (moments=matrix, density_sum=T, count=Int, prefix=vector, prefix_count=Int))
    reset = kernel(_reset_stream, (:new_moments, :new_sum), (moments=matrix, density_sum=T))
    increment = kernel(_increment, :next, (count=Int,))
    (; record, record_counts, mass, reset, increment)
end

const STREAM_SOURCES = (:trace_prefix, :trace_divergent, :trace_count, :trace_epoch,
    :trace_start, :trace_transition_start, :transitions, :sample_moments, :density_sum,
    :mass_prefix, :mass_prefix_count)

function _stream_initial(::Type{T}, dimension, capacity) where {T}
    # A `Vector{Bool}`, as the record kernel is typed for; `falses` is a `BitVector`.
    (; trace_prefix=zeros(T, capacity), trace_divergent=fill(false, capacity), trace_count=0,
        trace_epoch=0, trace_start=0, trace_transition_start=0, transitions=0,
        sample_moments=zeros(T, dimension, 2), density_sum=zero(T),
        mass_prefix=zeros(T, 21), mass_prefix_count=0)
end

"""
    advance_streaming!(carry::QuorumState)

Run a streaming quorum to completion (or until `stop(carry)` holds after a
round) natively, as `run_fits` does on JAX: after
every round, each chain's streamed density prefixes join its epoch's host
record and the batch-means endpoints of the current epoch are published. Once
all chains are ready, the method shares tuning before judging the round.
Returns, per chain, every streamed draw by epoch
(`Dict(epoch => coordinates × draws)`).
"""
function advance_streaming!(carry::QuorumState; stop=carry -> false)
    states = carry.states
    T = eltype(read!(first(states), :trace_prefix))
    prefixes = [Dict{Int,Vector{T}}() for _ in states]
    traces = [Dict{Int,Vector{Matrix{T}}}() for _ in states]
    while !carry.finished
        for (i, state) in enumerate(states)
            run!(state, carry.method.method)
            _between!(state, carry.method)
            n, epoch = read!(state, :trace_count), read!(state, :trace_epoch)
            if n > 0
                prefix = get!(prefixes[i], epoch, [zero(T)])
                length(prefix) - 1 == read!(state, :trace_start) ||
                    throw(ArgumentError("chain $i streamed a non-contiguous trace"))
                append!(prefix, read!(state, :trace_prefix)[1:n])
                draws = read!(state, :draws)
                # Retain an owned snapshot before the next round can reuse the
                # buffer. Assemble once at return, without recopying the prefix.
                block = draws[:, 1:n]
                blocks = get!(Vector{Matrix{T}}, traces[i], epoch)
                if !isempty(blocks) && size(first(blocks), 1) != size(block, 1)
                    throw(DimensionMismatch("number of rows of each array must match (got ($(size(first(blocks), 1)), $(size(block, 1))))"))
                end
                push!(blocks, block)
            end
            count = read!(state, :draw_index)
            endpoints = zeros(T, 21)
            if count > 0
                prefix = prefixes[i][read!(state, :restarts)]
                size_of_batch = max(1, count ÷ 20)
                for b in 0:min(20, count ÷ size_of_batch)
                    endpoints[b + 1] = prefix[b * size_of_batch + 1]
                end
            end
            assign!(state, :mass_prefix, endpoints)
            assign!(state, :mass_prefix_count, count)
        end
        _finish_round!(carry)
        stop(carry) && break
    end
    [Dict{Int,Matrix{T}}(epoch => reduce(hcat, blocks) for (epoch, blocks) in trace)
        for trace in traces]
end
