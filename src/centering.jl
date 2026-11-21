# All numerical kernels in this file are authored once and emitted by RK.
# Locations and log scales are evaluated in the model frame by the containing
# triangular map. These elementwise kernels do not assume constant locations.

@kernel centering_map(position, control, location, log_scale) = begin
    model_position = (position .- control .* location) .* exp.(-control .* log_scale)
    log_jacobian = -sum(control .* log_scale)
    return model_position, log_jacobian
end

@kernel centering_inverse(model_position, control, location, log_scale) = begin
    position = control .* location .+ model_position .* exp.(control .* log_scale)
    return position
end

# One candidate per input element; a caller broadcasts cells across its grid.
# For a triangular map, changing only this cell's control scales its diagonal
# derivative. Dependencies of later cells have already entered source_gradient.
@kernel candidate_observations(position, gradient, current, candidate, location, log_scale) = begin
    delta = candidate .- current
    candidate_position = candidate .* location .+ (position .- current .* location) .* exp.(delta .* log_scale)
    candidate_gradient = gradient .* exp.(-delta .* log_scale)
    delta_log_jacobian = delta .* log_scale
    return candidate_position, candidate_gradient, delta_log_jacobian
end

# Columns: weight, mean(position), mean(gradient), centered position sum of
# squares, centered gradient sum of squares, co-moment, mean log-Jacobian,
# trajectory groups. Welford/Chan updates avoid cancellation in narrow frames.
# Every kernel here is written over whole columns: a loop over rows would emit
# a JAX loop of cells × candidates iterations, and under `vmap` the warm-up
# scores every NUTS leaf. Each row's arithmetic is the row-at-a-time update.
@traceable function _moment_update(acc, positions, gradients, log_jacobians, weights, new_group)
    if minimum(weights) < 0
        throw(ArgumentError("observation weights must be nonnegative"))
    end
    T = eltype(acc)
    observed = weights .> 0
    weight = acc[:, 1] .+ weights
    dq = positions .- acc[:, 2]
    dg = gradients .- acc[:, 3]
    fraction = ifelse.(observed, weights ./ weight, zero(T))
    mean_q = acc[:, 2] .+ fraction .* dq
    mean_g = acc[:, 3] .+ fraction .* dg
    result = copy(acc)
    result[:, 1] = ifelse.(observed, weight, acc[:, 1])
    result[:, 2] = ifelse.(observed, mean_q, acc[:, 2])
    result[:, 3] = ifelse.(observed, mean_g, acc[:, 3])
    result[:, 4] = ifelse.(observed, acc[:, 4] .+ weights .* dq .* (positions .- mean_q), acc[:, 4])
    result[:, 5] = ifelse.(observed, acc[:, 5] .+ weights .* dg .* (gradients .- mean_g), acc[:, 5])
    result[:, 6] = ifelse.(observed, acc[:, 6] .+ weights .* dq .* (gradients .- mean_g), acc[:, 6])
    result[:, 7] = ifelse.(observed, acc[:, 7] .+ fraction .* (log_jacobians .- acc[:, 7]), acc[:, 7])
    result[:, 8] = ifelse.(observed, acc[:, 8] .+ new_group, acc[:, 8])
    result
end

@kernel moment_update(acc, positions, gradients, log_jacobians, weights, new_group) = begin
    updated = _moment_update(acc, positions, gradients, log_jacobians, weights, new_group)
    return updated
end

@traceable function _moment_merge(left, right)
    T = eltype(left)
    a = left[:, 1]
    b = right[:, 1]
    take_right = (b .> 0) .& (a .== 0)
    combine = (b .> 0) .& (a .!= 0)
    w = a .+ b
    fraction = ifelse.(combine, b ./ w, zero(T))
    dq = right[:, 2] .- left[:, 2]
    dg = right[:, 3] .- left[:, 3]
    correction = a .* fraction
    result = copy(left)
    result[:, 1] = ifelse.(combine, w, ifelse.(take_right, right[:, 1], left[:, 1]))
    result[:, 2] = ifelse.(combine, left[:, 2] .+ fraction .* dq, ifelse.(take_right, right[:, 2], left[:, 2]))
    result[:, 3] = ifelse.(combine, left[:, 3] .+ fraction .* dg, ifelse.(take_right, right[:, 3], left[:, 3]))
    result[:, 4] = ifelse.(combine, left[:, 4] .+ right[:, 4] .+ correction .* dq .* dq,
        ifelse.(take_right, right[:, 4], left[:, 4]))
    result[:, 5] = ifelse.(combine, left[:, 5] .+ right[:, 5] .+ correction .* dg .* dg,
        ifelse.(take_right, right[:, 5], left[:, 5]))
    result[:, 6] = ifelse.(combine, left[:, 6] .+ right[:, 6] .+ correction .* dq .* dg,
        ifelse.(take_right, right[:, 6], left[:, 6]))
    result[:, 7] = ifelse.(combine, left[:, 7] .+ fraction .* (right[:, 7] .- left[:, 7]),
        ifelse.(take_right, right[:, 7], left[:, 7]))
    result[:, 8] = ifelse.(combine, left[:, 8] .+ right[:, 8], ifelse.(take_right, right[:, 8], left[:, 8]))
    result
end

@kernel moment_merge(left, right) = begin
    merged = _moment_merge(left, right)
    return merged
end

@traceable function _candidate_losses(acc, variance_weight)
    T = eltype(acc)
    scored = acc[:, 8] .> 2
    variance_q = acc[:, 4] ./ acc[:, 1]
    correlation = acc[:, 6] ./ sqrt.(acc[:, 4] .* acc[:, 5])
    # Unscored rows may hold no observations (0/0); their log is never chosen.
    log_variance = log.(ifelse.(scored, variance_q, one(T)))
    # Halving by division is exact in either precision; with the default
    # variance_weight of zero the loss is the correlation itself.
    loss = variance_weight .* (.-acc[:, 7] .+ log_variance ./ 2) .+ (1 - variance_weight) .* correlation
    ifelse.(scored, loss, convert(T, NaN))
end

@kernel candidate_losses(acc, variance_weight) = begin
    losses = _candidate_losses(acc, variance_weight)
    return losses
end

# The first candidate with the smallest finite loss, per cell; a cell with no
# finite loss keeps its control. One pass per candidate (eleven), not per cell.
@traceable function _select_controls(losses, candidates, current)
    T = eltype(losses)
    selected = copy(current)
    best = fill(convert(T, Inf), length(current))
    for k in eachindex(candidates)
        loss = losses[:, k]
        better = isfinite.(loss) .& (loss .< best)
        best = ifelse.(better, loss, best)
        selected = ifelse.(better, candidates[k], selected)
    end
    selected
end

@kernel select_controls(losses, candidates, current) = begin
    selected = _select_controls(losses, candidates, current)
    return selected
end

function centering_primitives(::Type{T}=Float64) where {T<:AbstractFloat}
    vector = Vector{T}
    matrix = Matrix{T}
    (
        to_model = PureKernel(centering_map;
            have=(:position, :control, :location, :log_scale), want=(:model_position, :log_jacobian),
            types=(position=vector, control=vector, location=vector, log_scale=vector)),
        from_model = PureKernel(centering_inverse;
            have=(:model_position, :control, :location, :log_scale), want=:position,
            types=(model_position=vector, control=vector, location=vector, log_scale=vector)),
        candidates = PureKernel(candidate_observations;
            have=(:position, :gradient, :current, :candidate, :location, :log_scale),
            want=(:candidate_position, :candidate_gradient, :delta_log_jacobian),
            types=(position=vector, gradient=vector, current=vector, candidate=vector, location=vector, log_scale=vector)),
        observe = PureKernel(moment_update;
            have=(:acc, :positions, :gradients, :log_jacobians, :weights, :new_group), want=:updated,
            types=(acc=matrix, positions=vector, gradients=vector, log_jacobians=vector, weights=vector, new_group=T)),
        merge = PureKernel(moment_merge; have=(:left, :right), want=:merged, types=(left=matrix, right=matrix)),
        losses = PureKernel(candidate_losses; have=(:acc, :variance_weight), want=:losses, types=(acc=matrix, variance_weight=T)),
        select = PureKernel(select_controls; have=(:losses, :candidates, :current), want=:selected,
            types=(losses=matrix, candidates=vector, current=vector)),
    )
end
