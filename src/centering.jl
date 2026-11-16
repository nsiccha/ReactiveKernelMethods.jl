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
@traceable function _moment_update(acc, positions, gradients, log_jacobians, weights, new_group)
    result = copy(acc)
    for i in eachindex(positions)
        w = weights[i]
        if w < 0
            throw(ArgumentError("observation weights must be nonnegative"))
        end
        if w > 0
            old_weight = acc[i, 1]
            weight = old_weight + w
            dq = positions[i] - acc[i, 2]
            dg = gradients[i] - acc[i, 3]
            fraction = w / weight
            mean_q = acc[i, 2] + fraction * dq
            mean_g = acc[i, 3] + fraction * dg
            result[i, 1] = weight
            result[i, 2] = mean_q
            result[i, 3] = mean_g
            result[i, 4] = acc[i, 4] + w * dq * (positions[i] - mean_q)
            result[i, 5] = acc[i, 5] + w * dg * (gradients[i] - mean_g)
            result[i, 6] = acc[i, 6] + w * dq * (gradients[i] - mean_g)
            result[i, 7] = acc[i, 7] + fraction * (log_jacobians[i] - acc[i, 7])
            result[i, 8] = acc[i, 8] + new_group
        end
    end
    result
end

@kernel moment_update(acc, positions, gradients, log_jacobians, weights, new_group) = begin
    updated = _moment_update(acc, positions, gradients, log_jacobians, weights, new_group)
    return updated
end

@traceable function _moment_merge(left, right)
    result = copy(left)
    for i in axes(left, 1)
        a = left[i, 1]
        b = right[i, 1]
        if b > 0
            if a == 0
                for j in axes(left, 2)
                    result[i, j] = right[i, j]
                end
            else
                w = a + b
                fraction = b / w
                dq = right[i, 2] - left[i, 2]
                dg = right[i, 3] - left[i, 3]
                correction = a * fraction
                result[i, 1] = w
                result[i, 2] = left[i, 2] + fraction * dq
                result[i, 3] = left[i, 3] + fraction * dg
                result[i, 4] = left[i, 4] + right[i, 4] + correction * dq * dq
                result[i, 5] = left[i, 5] + right[i, 5] + correction * dg * dg
                result[i, 6] = left[i, 6] + right[i, 6] + correction * dq * dg
                result[i, 7] = left[i, 7] + fraction * (right[i, 7] - left[i, 7])
                result[i, 8] = left[i, 8] + right[i, 8]
            end
        end
    end
    result
end

@kernel moment_merge(left, right) = begin
    merged = _moment_merge(left, right)
    return merged
end

@traceable function _candidate_losses(acc, variance_weight)
    losses = zeros(eltype(acc), size(acc, 1))
    for i in eachindex(losses)
        loss = NaN
        if acc[i, 8] > 2
            variance_q = acc[i, 4] / acc[i, 1]
            correlation = acc[i, 6] / sqrt(acc[i, 4] * acc[i, 5])
            loss = variance_weight * (-acc[i, 7] + 0.5 * log(variance_q)) + (1 - variance_weight) * correlation
        end
        losses[i] = loss
    end
    losses
end

@kernel candidate_losses(acc, variance_weight) = begin
    losses = _candidate_losses(acc, variance_weight)
    return losses
end

@traceable function _select_controls(losses, candidates, current)
    selected = copy(current)
    for cell in eachindex(current)
        best = Inf
        for candidate in eachindex(candidates)
            loss = losses[cell, candidate]
            if isfinite(loss) && loss < best
                best = loss
                selected[cell] = candidates[candidate]
            end
        end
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
