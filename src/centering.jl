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

# One point seen from every candidate's frame. An entry belongs to one cell and
# one candidate: the cells run through for the first candidate, then for the
# second, and so on. `indices` gives each cell's coordinate, and `location` and
# `log_scale` its geometry at the point.
@kernel _candidate_frames(position, gradient, control, location, log_scale, indices, candidates) = begin
    q = repeat(position[indices]; outer=length(candidates))
    g = repeat(gradient[indices]; outer=length(candidates))
    c = repeat(control; outer=length(candidates))
    t = repeat(candidates; inner=length(control))
    cell_location = repeat(location; outer=length(candidates))
    cell_log_scale = repeat(log_scale; outer=length(candidates))
    candidate_q, candidate_g, log_jacobians = candidate_observations(q, g, c, t, cell_location,
        cell_log_scale)
    return candidate_q, candidate_g, log_jacobians
end

# The centring evidence. For every cell and candidate, one row each, it holds
# the running moments of the positions and gradients that candidate frame
# would have seen:
#
#     weight              sum of the observation weights
#     mean_q, mean_g      weighted means of position and gradient
#     ssq_q, ssq_g        weighted sums of squares about those means
#     comoment            weighted sum of the products of both deviations
#     mean_log_jacobian   weighted mean of the change in log-Jacobian
#     groups              number of trajectories that added an observation
#
# A matrix stores one field per column, in this order. Only the next two
# functions know the columns; everything else reads and writes the fields.
@traceable _candidate_moments(acc) = (; weight=acc[:, 1], mean_q=acc[:, 2], mean_g=acc[:, 3],
    ssq_q=acc[:, 4], ssq_g=acc[:, 5], comoment=acc[:, 6], mean_log_jacobian=acc[:, 7], groups=acc[:, 8])
@traceable function _candidate_matrix(acc, m)
    result = copy(acc)
    result[:, 1] = m.weight
    result[:, 2] = m.mean_q
    result[:, 3] = m.mean_g
    result[:, 4] = m.ssq_q
    result[:, 5] = m.ssq_g
    result[:, 6] = m.comoment
    result[:, 7] = m.mean_log_jacobian
    result[:, 8] = m.groups
    result
end

# One weighted observation per row. Welford/Chan updates avoid cancellation in
# narrow frames; a row with weight zero keeps its moments.
# Every kernel here is written over whole fields: a loop over rows would emit
# a JAX loop of cells × candidates iterations, and under `vmap` the warm-up
# scores every NUTS leaf. Each row's arithmetic is the row-at-a-time update.
@traceable function _moment_update(acc, positions, gradients, log_jacobians, weights, new_group)
    if minimum(weights) < 0
        throw(ArgumentError("observation weights must be nonnegative"))
    end
    T = eltype(acc)
    m = _candidate_moments(acc)
    observed = weights .> 0
    weight = m.weight .+ weights
    dq = positions .- m.mean_q
    dg = gradients .- m.mean_g
    fraction = ifelse.(observed, weights ./ weight, zero(T))
    mean_q = m.mean_q .+ fraction .* dq
    mean_g = m.mean_g .+ fraction .* dg
    updated = (;
        weight=ifelse.(observed, weight, m.weight),
        mean_q=ifelse.(observed, mean_q, m.mean_q),
        mean_g=ifelse.(observed, mean_g, m.mean_g),
        ssq_q=ifelse.(observed, m.ssq_q .+ weights .* dq .* (positions .- mean_q), m.ssq_q),
        ssq_g=ifelse.(observed, m.ssq_g .+ weights .* dg .* (gradients .- mean_g), m.ssq_g),
        comoment=ifelse.(observed, m.comoment .+ weights .* dq .* (gradients .- mean_g), m.comoment),
        mean_log_jacobian=ifelse.(observed,
            m.mean_log_jacobian .+ fraction .* (log_jacobians .- m.mean_log_jacobian), m.mean_log_jacobian),
        groups=ifelse.(observed, m.groups .+ new_group, m.groups))
    _candidate_matrix(acc, updated)
end

@kernel moment_update(acc, positions, gradients, log_jacobians, weights, new_group) = begin
    updated = _moment_update(acc, positions, gradients, log_jacobians, weights, new_group)
    return updated
end

# The moments of two sets of observations together. A row only one side has
# observed is that side's row.
@traceable _merged_field(combine, take_right, both, right, left) =
    ifelse.(combine, both, ifelse.(take_right, right, left))
@traceable function _moment_merge(left, right)
    T = eltype(left)
    a = _candidate_moments(left)
    b = _candidate_moments(right)
    take_right = (b.weight .> 0) .& (a.weight .== 0)
    combine = (b.weight .> 0) .& (a.weight .!= 0)
    weight = a.weight .+ b.weight
    fraction = ifelse.(combine, b.weight ./ weight, zero(T))
    dq = b.mean_q .- a.mean_q
    dg = b.mean_g .- a.mean_g
    correction = a.weight .* fraction
    merged = (;
        weight=_merged_field(combine, take_right, weight, b.weight, a.weight),
        mean_q=_merged_field(combine, take_right, a.mean_q .+ fraction .* dq, b.mean_q, a.mean_q),
        mean_g=_merged_field(combine, take_right, a.mean_g .+ fraction .* dg, b.mean_g, a.mean_g),
        ssq_q=_merged_field(combine, take_right, a.ssq_q .+ b.ssq_q .+ correction .* dq .* dq, b.ssq_q, a.ssq_q),
        ssq_g=_merged_field(combine, take_right, a.ssq_g .+ b.ssq_g .+ correction .* dg .* dg, b.ssq_g, a.ssq_g),
        comoment=_merged_field(combine, take_right, a.comoment .+ b.comoment .+ correction .* dq .* dg,
            b.comoment, a.comoment),
        mean_log_jacobian=_merged_field(combine, take_right,
            a.mean_log_jacobian .+ fraction .* (b.mean_log_jacobian .- a.mean_log_jacobian),
            b.mean_log_jacobian, a.mean_log_jacobian),
        groups=_merged_field(combine, take_right, a.groups .+ b.groups, b.groups, a.groups))
    _candidate_matrix(left, merged)
end

@kernel moment_merge(left, right) = begin
    merged = _moment_merge(left, right)
    return merged
end

# A candidate's loss: the correlation of position and gradient in its frame,
# mixed with the frame's log volume by `variance_weight`. A candidate is scored
# once more than two trajectories have added to it.
@traceable function _candidate_losses(acc, variance_weight)
    T = eltype(acc)
    m = _candidate_moments(acc)
    scored = m.groups .> 2
    variance_q = m.ssq_q ./ m.weight
    correlation = m.comoment ./ sqrt.(m.ssq_q .* m.ssq_g)
    # Unscored rows may hold no observations (0/0); their log is never chosen.
    log_variance = log.(ifelse.(scored, variance_q, one(T)))
    # Halving by division is exact in either precision; with the default
    # variance_weight of zero the loss is the correlation itself.
    loss = variance_weight .* (.-m.mean_log_jacobian .+ log_variance ./ 2) .+ (1 - variance_weight) .* correlation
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

# By how much a cell's current control scores worse than the cell's best
# candidate, the largest over the cells and never below zero (WarmupHMC's
# `_centering_loss_gap`, `src/adaptive_warmup_mcmc.jl`, line 1872 at WarmupHMC
# 0.3.54). `losses` holds one row per cell and one column per candidate. A cell
# is left out when its control is none of the candidates within `tolerance`,
# or when the candidate it is has no finite loss.
@traceable function _centering_loss_gap(losses, candidates, current, tolerance)
    T = eltype(losses)
    unset = convert(T, Inf)
    best = fill(unset, length(current))
    own = fill(unset, length(current))
    for k in eachindex(candidates)
        loss = losses[:, k]
        finite = isfinite.(loss)
        best = ifelse.(finite .& (loss .< best), loss, best)
        mine = finite .& (own .== unset) .& (abs.(candidates[k] .- current) .<= tolerance)
        own = ifelse.(mine, loss, own)
    end
    maximum(ifelse.(isfinite.(own), own .- best, zero(T)))
end

# The same choice from one loss per cell and candidate, in the order of
# `_candidate_frames`.
@kernel _select_cells(losses, control, candidates) = begin
    by_cell = reshape(losses, length(control), length(candidates))
    selected = select_controls(by_cell, candidates, control)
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

# What a warm-up binds: one leaf's score, a window's choice of controls, and
# the window's evidence about the metric.

# One observation (a NUTS leaf) of every cell and candidate, with unit weight;
# `new_group` is one for a trajectory's first scored leaf and zero after it,
# as WarmupHMC's `record_nonlinear!` counts groups per trajectory.
@kernel _score_leaf(acc, position, gradient, control, location, log_scale, indices, candidates,
        new_group) = begin
    candidate_q, candidate_g, log_jacobians = _candidate_frames(position, gradient, control,
        location, log_scale, indices, candidates)
    weights = ones(eltype(control), length(candidate_q))
    updated = moment_update(acc, candidate_q, candidate_g, log_jacobians, weights, new_group)
    return updated
end

# A leaf score with the ports a warm-up binds it by.
_leaf_score_kernel(::Type{T}, @nospecialize(spec)) where {T} = _typed_kernel(spec, :updated;
    acc=Matrix{T}, position=Vector{T}, gradient=Vector{T}, control=Vector{T}, location=Vector{T},
    log_scale=Vector{T}, indices=Vector{Int}, candidates=Vector{T}, new_group=T)

@kernel _select_window(acc, control, candidates) = begin
    losses = candidate_losses(acc, zero(eltype(control)))
    selected = _select_cells(losses, control, candidates)
end

# The gap of a window's evidence (`_centering_loss_gap`), from the losses its
# selection would read. The moments hold the pair cells, and the controls hold
# the pairs first.
@kernel _centering_gap(acc, control, candidates, tolerance) = begin
    n = size(acc, 1) ÷ length(candidates)
    losses = candidate_losses(acc, zero(eltype(control)))
    by_cell = reshape(losses, n, length(candidates))
    gap = _centering_loss_gap(by_cell, candidates, control[1:n], tolerance)
end

# One window's evidence about the metric: for every coordinate, the running
# moments of the sampler-frame positions and gradients the window has seen.
#
#     n                number of observations
#     mean_q, mean_g   means of position and gradient
#     ssq_q, ssq_g     sums of squares about those means
#
# A matrix stores one field per column, in the order n, mean_q, ssq_q, mean_g,
# ssq_g. Only `_window_fields` and `_window_matrix` know the columns.
@kernel _empty_window(model_position) = begin
    moments = zeros(eltype(model_position), length(model_position), 5)
end
@traceable _window_fields(moments) = (; n=moments[:, 1], mean_q=moments[:, 2], ssq_q=moments[:, 3],
    mean_g=moments[:, 4], ssq_g=moments[:, 5])
@traceable function _window_matrix(moments, w)
    result = copy(moments)
    result[:, 1] = w.n
    result[:, 2] = w.mean_q
    result[:, 3] = w.ssq_q
    result[:, 4] = w.mean_g
    result[:, 5] = w.ssq_g
    result
end
# Welford's update with one position and its gradient.
@traceable function _window_moments(moments, position, gradient)
    w = _window_fields(moments)
    n = w.n .+ 1
    dq = position .- w.mean_q
    dg = gradient .- w.mean_g
    mean_q = w.mean_q .+ dq ./ n
    mean_g = w.mean_g .+ dg ./ n
    updated = (; n, mean_q, ssq_q=w.ssq_q .+ dq .* (position .- mean_q),
        mean_g, ssq_g=w.ssq_g .+ dg .* (gradient .- mean_g))
    _window_matrix(moments, updated)
end
@kernel _update_window(moments, position, gradient) = begin
    updated = _window_moments(moments, position, gradient)
end

# The transport of a stored gradient into a new centring frame. For the old
# controls `c0`, the new controls `c1`, `to_model(x, c) -> (model, lj)` and
# `from_model(model, c) -> x`, the map
#
#     S(x) = from_model(to_model(x, c1).model, c0)
#
# takes a point of the new frame to the old one, and the log density of the
# new frame at `x` is that of the old frame at `S(x)` plus `lj1(x) - lj0(S(x))`.
# Its gradient at `x` is therefore the gradient in `x` of the one number
#
#     lj1(x) - lj0(S(x)) + dot(g_old, S(x)),
#
# where `g_old`, the gradient stored at `S(x)` in the old frame, is held fixed.
# The model is not evaluated, and only first derivatives of the two maps
# enter. This is WarmupHMC's `_jointly_transport_halo!`
# (`src/Reparametrizations.jl`).
#
# `_centering_transport` forms the number from a frame's two kernels and
# returns the kernel of its gradient, with the new position, the stored
# gradient and the two controls as inputs. ReactiveKernels differentiates it:
# `backend` natively, `jax.value_and_grad` in emitted JAX. No derivative is
# written here.
function _centering_transport(to_model::PureKernel, from_model::PureKernel, backend)
    forward, inverse = to_model.prepared, from_model.prepared
    objective = @kernel centering_transport_objective(position, old_gradient, old_control, new_control) = begin
        mapped = forward(position, new_control)
        model_position = mapped[1]
        new_jacobian = mapped[2]
        old_position = inverse(model_position, old_control)
        old_mapped = forward(old_position, old_control)
        old_jacobian = old_mapped[2]
        transported = new_jacobian - old_jacobian + sum(old_gradient .* old_position)
    end
    gradient = ReactiveKernels.ad_value_and_gradient_kernel(objective, backend; active=:position, want=:transported)
    @kernel centering_transport(position, old_gradient, old_control, new_control) = begin
        differentiated = gradient(position, old_gradient, old_control, new_control)
        moved_gradient = differentiated[2]
    end
end
