# The frame accessor lists controls in path/group/step order, whereas the
# model stores all groups at a step together. Keep those two axes separate.
function _cdar_arrays(frame, T)
    (; paths, locations, commons) = frame.fixed
    indices = [Int[c.effect for c in frame.cells]; Int[s.effect for s in frame.chains]]
    allunique(indices) || throw(ArgumentError("duplicate centering coordinate"))
    path, group, effect, first_state = Int[], Int[], Int[], Int[]
    # The sparse projection already includes the inverse spatial factor.
    # Record one entry per nonzero, including a separate index for a common mean.
    dest, source, scale, common, weight = Int[], Int[], Int[], Int[], T[]
    terms = cumsum([0; Int[b.terms for b in commons]])
    groups = 0
    for (i, p) in enumerate(paths)
        for g in 1:p.groups
            push!(first_state, length(effect) + 1)
            for t in 1:p.steps
                e = p.effects[g + (t - 1) * p.groups]
                row = frame.chains[length(effect) + 1]
                (row.path, row.group, row.step, row.effect) == (i, g, t, e) ||
                    throw(ArgumentError("cdar frame and state order disagree"))
                push!(effect, e)
                push!(path, i)
                push!(group, groups + g)
            end
        end
        l = locations[i]
        for (iscommon, weights) in ((false, l.weights), (true, l.common_weights))
            for ix in findall(!iszero, weights)
                g, j = Tuple(ix)
                push!(dest, groups + g)
                push!(source, iscommon ? 0 : l.coordinates[j])
                push!(scale, iscommon ? 0 : l.scales[j])
                push!(common, iscommon ? terms[l.common_blocks[j]] + l.common_terms[j] : 0)
                push!(weight, weights[ix])
            end
        end
        groups += p.groups
    end
    length(effect) == length(frame.chains) || throw(DimensionMismatch("extra cdar states"))
    # JAX also traces an empty loop's body. A neutral term keeps its indices valid.
    if isempty(dest)
        push!(dest, 1); push!(source, 1); push!(scale, 0); push!(common, 0); push!(weight, 0)
    end
    level = (; path, group, effect, first_state, dest, source, scale, common, weight,
        sigma=Int[p.sigma.coordinate for p in paths], slo=T[p.sigma.lower for p in paths],
        shi=T[p.sigma.upper for p in paths], rho=Int[p.rho.coordinate for p in paths],
        rlo=T[p.rho.lower for p in paths], rhi=T[p.rho.upper for p in paths])
    # Each common term owns a consecutive row of group coordinates. Its
    # Cholesky row uses the same scale atoms as an ordinary pair.
    extra = NamedTuple[]
    head, term, coord, owner, mixing, target = Int[], Int[], Int[], Int[], Int[], Int[]
    width = maximum((b.terms for b in commons); init=1)
    free, known = zeros(Int, terms[end], width), zeros(T, terms[end], width)
    for b in commons
        for k in 1:b.terms
            push!(head, length(coord) + 1)
            push!(term, k)
            push!(target, Int(b.target))
            r = length(head)
            append!(coord, b.effects[k, :])
            append!(owner, fill(r, b.groups))
            append!(mixing, isempty(b.mixing) ? zeros(Int, b.groups) : b.mixing)
            push!(extra, merge(_centering_base((; effect=b.effects[k, 1]), b),
                                (; log_scale=b.scales[k])))
            if isempty(b.cholesky_known)
                for j in 1:k-1
                    free[r, j] = b.cholesky_free[(k-1)*(k-2)÷2 + j]
                end
                known[r, k] = 1
            else
                known[r, 1:k] .= b.cholesky_known[k, 1:k]
            end
        end
    end
    rotation = (; head, term, coord, owner, mixing, target, free, known)
    if isempty(extra) && isempty(frame.cells)
        push!(extra, _centering_base((; effect=1), (; target=0)))
    end
    pairs = _centering_arrays(frame, T, extra)
    (; indices, level, rotation, pairs)
end

# Decode the marginal SD coordinate before *any* adaptive accessor reads it.
# h remains finite even when the sigmoid rounds a sampled persistence to 1.
@traceable function _cdar_scales(x, l, forward)
    y = copy(x)
    rho = zeros(eltype(x), length(l.rho))
    h = zero(rho)
    for i in eachindex(l.rho)
        rho[i] = _centering_constrain(x, l.rho[i], l.rlo[i], l.rhi[i])
        h[i] = (log1p(rho[i]) + _centering_log1m(x, l.rho[i], l.rlo[i], l.rhi[i])) / 2
        k = l.sigma[i]
        if k > 0
            y[k] = forward ? x[k] - h[i] : x[k] + h[i]
        end
    end
    y, rho, h
end

@traceable function _cdar_baselines(x, means, l)
    b = zeros(eltype(x), length(l.first_state))
    for j in eachindex(l.dest)
        u = l.common[j]
        s = l.scale[j]
        value = u > 0 ? means[u] : x[l.source[j]]
        factor = s > 0 ? exp(x[s]) : one(eltype(x))
        b[l.dest[j]] += l.weight[j] * factor * value
    end
    b
end

# Cholesky of the term covariance, including free canonical partial
# correlations. Each block has at most size(C,2) terms.
@traceable function _cdar_factors(x, r, m, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
    C = copy(r.known)
    for i in eachindex(r.head)
        stick = exp(_centering_cell_logscale(x, m, length(m.effect) + i,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld))
        for j in axes(r.free, 2)
            a = r.free[i, j]
            if a > 0
                z = tanh(x[a])
                C[i, j] = stick * z
                stick *= sqrt(1 - z * z)
            else
                C[i, j] = stick * r.known[i, j]
            end
        end
    end
    C
end

# Reflection v*v'/(1+u[1]) - I, v=e1+u. Normalize in log space. Reductions
# over the groups are segmented by term, with no dense groups-by-groups matrix.
@traceable function _cdar_rotate(x, r, C, forward)
    T = eltype(x)
    logw = zeros(T, length(r.coord))
    shift = fill(convert(T, -Inf), length(r.head))
    count = zeros(T, length(r.head))
    for j in eachindex(r.coord)
        i = r.owner[j]
        a = r.mixing[j]
        logw[j] = a > 0 ? x[a] / 2 : zero(T)
        shift[i] = max(shift[i], logw[j])
        count[i] += one(T)
    end
    u = exp.(logw .- shift[r.owner])
    norm2 = zero(count)
    for j in eachindex(r.coord)
        norm2[r.owner[j]] += u[j]^2
    end
    direction = u ./ sqrt.(norm2[r.owner])
    log_rms = shift .+ log.(norm2 ./ count) ./ 2
    jac = -sum(log_rms)
    # Solve C*z=x/w a row at a time for the inverse. The source of a
    # forward multiplication is the reflected vector, before C is applied.
    z = x[r.coord]
    for j in eachindex(r.coord)
        i = r.owner[j]
        if r.target[i] == 1
            jac += log(C[i, r.term[i]]) + logw[j]
            if !forward
                a = z[j] * exp(-logw[j])
                for k in axes(C, 2)
                    if k < r.term[i]
                        a -= C[i, k] * z[r.head[i - r.term[i] + k] + j - r.head[i]]
                    end
                end
                z[j] = a / C[i, r.term[i]]
            end
        end
    end
    if forward
        for i in eachindex(r.head)
            z[r.head[i]] *= exp(-log_rms[i])
        end
    end
    dot_v = z[r.head]
    for j in eachindex(r.coord)
        dot_v[r.owner[j]] += direction[j] * z[j]
    end
    alpha = dot_v ./ (1 .+ direction[r.head])
    reflected = alpha[r.owner] .* direction .- z
    for i in eachindex(r.head)
        reflected[r.head[i]] += alpha[i]
        if !forward
            reflected[r.head[i]] *= exp(log_rms[i])
        end
    end
    y = copy(x)
    for j in eachindex(r.coord)
        i = r.owner[j]
        value = reflected[j]
        if forward && r.target[i] == 1
            value = zero(T)
            for k in axes(C, 2)
                if k <= r.term[i]
                    value += C[i, k] * reflected[r.head[i - r.term[i] + k] + j - r.head[i]]
                end
            end
            value *= exp(logw[j])
        end
        y[r.coord[j]] = value
    end
    y, jac, count
end

@traceable function _cdar_means(x, r, C, count)
    means = zero(count)
    for i in eachindex(r.head)
        for j in axes(C, 2)
            if j <= r.term[i]
                means[i] += C[i, j] * x[r.coord[r.head[i - r.term[i] + j]]]
            end
        end
    end
    means ./ sqrt.(count)
end

# A function of its own, which no `f_` argument reaches. Written into
# `_cdar_common`, the call of `_cdar_rotate` is refused by `jax_source`, which
# takes its write into `z = x[r.coord]` for one into an array that an `f_`
# argument shares (ReactiveKernels snag jax-source-refus-2bbab6b8).
@traceable function _cdar_turned(x, r, C, forward)
    rotated, jac, count = _cdar_rotate(x, r, C, forward)
    means = _cdar_means(forward ? x : rotated, r, C, count)
    rotated, jac, means
end
@traceable _cdar_common(x, r, m, forward, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld) =
    _cdar_turned(x, r, _cdar_factors(x, r, m, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld), forward)
@traceable _cdar_no_common(x, r, m, forward, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld) =
    (x, zero(eltype(x)), zeros(eltype(x), 1))

# Fuse the chain and the fixed innovation recursion. In particular at
# phi=1 the baseline cancels *before* scaling even for very small noise.
@traceable function _cdar_chain(x, control, l, np, rho, h, baseline, forward)
    T = eltype(x)
    n = length(l.effect)
    y = copy(x)
    location = zeros(T, n)
    log_scale = zeros(T, n)
    previous = zero(T)
    jac = zero(T)
    for j in eachindex(l.effect)
        k = l.effect[j]
        i = l.path[j]
        g = l.group[j]
        initial = j == l.first_state[g]
        m = initial ? zero(T) : rho[i] * previous
        sigma = _centering_constrain(x, l.sigma[i], l.slo[i], l.shi[i])
        ell = initial ? log(sigma) : log(sigma) + h[i]
        c = control[np + j]
        phi = length(control) == np + n ? 1 - c : control[np + n + j]
        location[j] = m + baseline[g]
        log_scale[j] = ell
        shift = (1 - phi) * location[j]
        if forward
            y[k] = exp(-c * ell) * x[k] - shift * exp(-ell)
            previous = exp((1 - c) * ell) * x[k] + m - shift
        else
            y[k] = exp(c * ell) * x[k] + shift * exp((c - 1) * ell)
            previous = exp(ell) * x[k] + m
        end
        jac -= c * ell
    end
    y, jac, location, log_scale
end

@traceable function _cdar_transform(x, control, forward, l, r, m, common_fn, pair_fn,
        f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld,
        f_loc, f_cond, f_coef, f_trm, f_cnt, f_wlk, f_eff, f_frm)
    np = length(m.effect)
    n = length(l.effect)
    length(control) == np + n || length(control) == np + 2*n ||
        throw(DimensionMismatch("expected cells then states, optionally followed by state phi"))
    shifted, rho, h = _cdar_scales(x, l, forward)
    # Pairs write contrasts and any walk inputs. When BRM lists chains
    # first the two stages are independent, so the same order works there.
    # The projection reads the compiled pairs but unrotated common heads.
    decoded = forward ? shifted : x
    pair_control = control[1:np]
    if forward
        paired, pj, pl, ps = pair_fn(decoded, pair_control, m,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld,
            f_loc, f_cond, f_coef, f_trm, f_cnt, f_wlk, f_eff, f_frm)
        rotated, rj, means = common_fn(paired, r, m, forward,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
        b = _cdar_baselines(paired, means, l)
        y, cj, cl, cs = _cdar_chain(rotated, control, l, np, rho, h, b, forward)
    else
        unrotated, rj, means = common_fn(decoded, r, m, forward,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
        b = _cdar_baselines(unrotated, means, l)
        unchained, cj, cl, cs = _cdar_chain(unrotated, control, l, np, rho, h, b, forward)
        y, pj, pl, ps = pair_fn(unchained, pair_control, m,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld,
            f_loc, f_cond, f_coef, f_trm, f_cnt, f_wlk, f_eff, f_frm)
        for i in eachindex(l.sigma)
            if l.sigma[i] > 0
                y[l.sigma[i]] = shifted[l.sigma[i]]
            end
        end
    end
    y, pj + rj + cj, vcat(pl, cl), vcat(ps, cs)
end

@traceable function _cdar_no_pairs(x, control, m,
        f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld,
        f_loc, f_cond, f_coef, f_trm, f_cnt, f_wlk, f_eff, f_frm)
    copy(x), zero(eltype(x)), zero(control), zero(control)
end

function _cdar_kernels(plan, T)
    (; indices, level, rotation, pairs) = _cdar_arrays(plan, T)
    initial_control = [T[c.c for c in plan.cells]; T[s.c for s in plan.chains]]
    metadata = pairs.data
    f_lin, f_unit, f_bnd, f_smp = pairs.f_lin, pairs.f_unit, pairs.f_bnd, pairs.f_smp
    f_mix, f_spec, f_fld, f_loc = pairs.f_mix, pairs.f_spec, pairs.f_fld, pairs.f_loc
    f_cond, f_coef, f_trm = pairs.f_cond, pairs.f_coef, pairs.f_trm
    f_cnt, f_wlk = pairs.f_cnt, pairs.f_wlk
    common_fn = isempty(rotation.head) ? _cdar_no_common : _cdar_common
    pair_fn = isempty(plan.cells) ? _cdar_no_pairs : _centering_cell_transform
    map_spec = @kernel cdar_map(position, control) = begin
        result = _cdar_transform(position, control, true, level, rotation, metadata, common_fn, pair_fn,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld, f_loc, f_cond, f_coef, f_trm, f_cnt, f_wlk,
            _centering_effect_forward, _centering_frame_forward)
        model_position = result[1]
        log_jacobian = result[2]
        return model_position, log_jacobian
    end
    inverse_spec = @kernel cdar_inverse(model_position, control) = begin
        result = _cdar_transform(model_position, control, false, level, rotation, metadata, common_fn, pair_fn,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld, f_loc, f_cond, f_coef, f_trm, f_cnt, f_wlk,
            _centering_effect_inverse, _centering_frame_inverse)
        position = result[1]
        return position
    end
    geometry_spec = @kernel cdar_geometry(model_position) = begin
        result = _cdar_transform(model_position, initial_control, false, level, rotation, metadata, common_fn, pair_fn,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld, f_loc, f_cond, f_coef, f_trm, f_cnt, f_wlk,
            _centering_effect_inverse, _centering_frame_inverse)
        location = result[3]
        log_scale = result[4]
        return location, log_scale
    end
    # The pairs' own score, as `_cdar_score_pairs` scores them: the pairs
    # read the point with its marginal SD coordinates decoded.
    f_blk = pairs.coupled ? _centering_block_gradient : _centering_cell_gradient
    score_spec = nothing
    if pairs.spectral
        # HSGP pairs: a pair on its scale floor is scored in the non-centred frame.
        score_spec = @kernel cdar_floor_score(acc, position, gradient, control, location, log_scale,
                indices, candidates, new_group) = begin
            scales = _cdar_scales(position, level, true)
            decoded = scales[1]
            pair_count = length(indices)
            leaf = _centering_floor_leaf(decoded, position, gradient, control[1:pair_count],
                location[1:pair_count], log_scale[1:pair_count], metadata, f_blk,
                f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
            leaf_position = leaf[1]
            leaf_gradient = leaf[2]
            leaf_location = leaf[3]
            leaf_log_scale = leaf[4]
            updated = _score_leaf(acc, leaf_position, leaf_gradient, control[1:pair_count], leaf_location,
                leaf_log_scale, indices, candidates, new_group)
            return updated
        end
    elseif pairs.coupled
        # `indices` here is the kernel's port: the pairs' coordinates, as a warm-up passes them.
        score_spec = @kernel cdar_score(acc, position, gradient, control, location, log_scale,
                indices, candidates, new_group) = begin
            scales = _cdar_scales(position, level, true)
            decoded = scales[1]
            pair_count = length(indices)
            scored = _centering_block_gradient(decoded, gradient, control[1:pair_count],
                log_scale[1:pair_count], metadata, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
            updated = _score_leaf(acc, position, scored, control[1:pair_count], location[1:pair_count],
                log_scale[1:pair_count], indices, candidates, new_group)
            return updated
        end
    end
    (; indices, initial_control, level,
       _centering_frame_kernels(T, map_spec, inverse_spec, geometry_spec, score_spec)...)
end
