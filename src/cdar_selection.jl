# The ordinary online scorer sees only the pairs. Chain states have a
# separate mean share, so score those on retained rows once the window ends.
@kernel _cdar_score_pairs(acc, position, gradient, control, location, log_scale, indices, candidates,
        new_group) = begin
    updated = _score_leaf(acc, position, gradient, control[1:length(indices)],
        location[1:length(indices)], log_scale[1:length(indices)], indices, candidates, new_group)
    return updated
end

@traceable function _cdar_replace_pairs(control, selected)
    result = copy(control)
    for i in eachindex(selected)
        result[i] = selected[i]
    end
    result
end
@kernel _cdar_select_pairs(acc, control, candidates) = begin
    n = size(acc, 1) ÷ length(candidates)
    chosen = _select_window(acc, control[1:n], candidates)
    selected = _cdar_replace_pairs(control, chosen)
end

# Regress L = state + baseline on M = transition mean + baseline.
# The same regression after dividing by the selected scale gives the
# whole-chain alternative with variance-minimizing shares.
@traceable function _cdar_regress(acc, model, location, log_scale, control, l, rescale)
    T = eltype(model)
    n = length(l.effect)
    p = length(location) - n
    M = location[p+1:p+n]
    ell = log_scale[p+1:p+n]
    L = M .+ exp.(ell) .* model[l.effect]
    scale = rescale ? exp.((control[p+1:p+n] .- 1) .* ell) : ones(T, n)
    _moment_update(acc, M .* scale, L .* scale, zeros(T, n), ones(T, n), one(T))
end

# The regression's slope is the share: comoment of M and L over the sum of
# squares of M, kept in [0, 1].
@traceable function _cdar_refit(control, acc)
    m = _candidate_moments(acc)
    n = size(acc, 1)
    result = copy(control)
    for j in axes(acc, 1)
        slope = m.comoment[j] / m.ssq_q[j]
        if m.ssq_q[j] > 0 && isfinite(slope)
            result[length(control) - n + j] = min(one(slope), max(zero(slope), slope))
        end
    end
    result
end

# One reverse sweep transports state derivatives through the new shares.
# At a group boundary there is no child. Per-state changes in c are
# diagonal, so the same adjoint serves the whole grid.
@traceable function _cdar_scores(acc, model, gradient, location, log_scale, control, proposal, candidates, l)
    T = eltype(model)
    n = length(l.effect)
    p = length(location) - n
    ell = log_scale[p+1:p+n]
    M = location[p+1:p+n]
    phi = proposal[p+n+1:p+2*n]
    residual = (1 .- phi) .* M .+ exp.(ell) .* model[l.effect]
    old = gradient[l.effect] .* exp.((control[p+1:p+n] .- 1) .* ell)
    adjoint = copy(old)
    for rev in eachindex(l.effect)
        j = n + 1 - rev
        if j != l.first_state[l.group[j]]
            i = l.path[j]
            rho = _centering_constrain(model, l.rho[i], l.rlo[i], l.rhi[i])
            adjoint[j-1] += rho * (phi[j] * adjoint[j] - control[p+n+j] * old[j])
        end
    end
    # The states stand as a column against the candidates as a row, and `vec`
    # runs through the matrix candidate by candidate, as the rows of `acc` do.
    log_step = (1 .- permutedims(candidates)) .* ell
    step = exp.(log_step)
    _moment_update(acc, vec(residual ./ step), vec(adjoint .* step), vec(log_step),
        ones(T, length(candidates)*n), one(T))
end

@traceable function _cdar_select_scales(proposal, acc, candidates)
    values = _candidate_losses(acc, zero(eltype(acc)))
    n = length(values) ÷ length(candidates)
    p = length(proposal) - 2*n
    selected = _select_controls(reshape(values, n, length(candidates)), candidates, proposal[p+1:p+n])
    result = copy(proposal)
    for j in eachindex(selected)
        result[p+j] = selected[j]
    end
    result
end

# WarmupHMC's whole-chain comparison. The first trial is the learned
# frame. All other groups keep their current controls during these trials.
@traceable function _cdar_trial(selected, refit, group, trial, groups)
    result = copy(selected)
    n = length(groups)
    p = length(selected) - 2*n
    for j in eachindex(groups)
        if groups[j] == group
            if trial == 2 || trial == 3
                c = trial == 2 ? zero(eltype(selected)) : one(eltype(selected))
                result[p+j] = c
                result[p+n+j] = 1 - c
            elseif trial == 4
                result[p+n+j] = refit[p+n+j]
            end
        end
    end
    result
end

# A trial frame's term per coordinate: sd(q) sd(g), from the trial's moments.
@traceable function _cdar_terms(terms, moments, trial)
    T = eltype(terms)
    w = _window_fields(moments)
    result = copy(terms)
    for i in axes(terms, 1)
        product = sqrt(max(zero(T), w.ssq_q[i])) * sqrt(max(zero(T), w.ssq_g[i])) / (w.n[i] - 1)
        result[i, trial] = product > 0 && isfinite(product) ? product : convert(T, Inf)
    end
    result
end

@traceable function _cdar_choice(terms)
    T = eltype(terms)
    loss = zeros(T, 4)
    for i in axes(terms, 1)
        baseline = terms[i, 1]
        changed = false
        for k in axes(terms, 2)
            v = terms[i, k]
            if v != baseline && (!isfinite(v) || !isfinite(baseline) ||
                                 abs(v - baseline) > sqrt(eps(T)) * max(v, baseline))
                changed = true
            end
        end
        if changed
            for k in axes(terms, 2)
                loss[k] += terms[i, k]
            end
        end
    end
    best = 1
    for k in eachindex(loss)
        if loss[k] < loss[best]
            best = k
        end
    end
    convert(T, 1.1) * loss[best] < loss[1] ? best : 1
end

@kernel _cdar_fit(control, acc) = begin
    fitted = _cdar_refit(control, acc)
end
@kernel _cdar_scales_choice(proposal, acc, candidates) = begin
    selected = _cdar_select_scales(proposal, acc, candidates)
end
@kernel _cdar_add_terms(terms, moments, trial) = begin
    updated = _cdar_terms(terms, moments, trial)
end
@kernel _cdar_best(terms) = begin
    best = _cdar_choice(terms)
end

# At most 32 consecutive groups of complete paths, 500 evenly spaced rows.
function _cdar_selection_kernels(l, T)
    rk = _typed_kernel
    n = length(l.first_state)
    ng = min(n, 32)
    groups = Int[cld(g * ng, n) for g in l.group]
    regress = @kernel cdar_regress(acc, model, location, log_scale, control, rescale) = begin
        updated = _cdar_regress(acc, model, location, log_scale, control, l, rescale)
    end
    score = @kernel cdar_score(acc, model, gradient, location, log_scale, control, proposal, candidates) = begin
        updated = _cdar_scores(acc, model, gradient, location, log_scale, control, proposal, candidates, l)
    end
    propose = @kernel cdar_propose(selected, refit, group, trial) = begin
        candidate = _cdar_trial(selected, refit, group, trial, groups)
    end
    empty = @kernel cdar_empty(control, position) = begin
        regression = zeros(eltype(control), length(l.effect), 8)
        scores = zeros(eltype(control), length(l.effect)*11, 8)
        terms = zeros(eltype(control), length(position), 4)
        chain_groups = min(length(l.first_state), 32)
        return regression, scores, terms, chain_groups
    end
    V, M = Vector{T}, Matrix{T}
    (; empty_chain=rk(empty, (:regression, :scores, :terms, :chain_groups); control=V, position=V),
       empty_trial=rk(_empty_window, :moments; model_position=V),
       regress_chain=rk(regress, :updated; acc=M, model=V, location=V, log_scale=V, control=V, rescale=Bool),
       fit_chain=rk(_cdar_fit, :fitted; control=V, acc=M),
       score_chain=rk(score, :updated; acc=M, model=V, gradient=V, location=V, log_scale=V,
           control=V, proposal=V, candidates=V),
       fit_scales=rk(_cdar_scales_choice, :selected; proposal=V, acc=M, candidates=V),
       chain_trial=rk(propose, :candidate; selected=V, refit=V, group=Int, trial=Int),
       add_terms=rk(_cdar_add_terms, :updated; terms=M, moments=M, trial=Int),
       best_trial=rk(_cdar_best, :best; terms=M),
       trial_observe=rk(_update_window, :updated; moments=M, position=V, gradient=V))
end
