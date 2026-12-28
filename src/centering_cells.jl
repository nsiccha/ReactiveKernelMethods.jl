# Host preparation of BRM's plain-data rows. No BRM implementation types or
# internals enter the numerical kernels. Padded axes keep every emitted loop
# statically bounded, including under reverse-mode JAX differentiation.
function _centering_arrays(plan, ::Type{T}, extra=NamedTuple[]) where T
    cells, blocks = plan.cells, plan.blocks
    n = length(cells)
    n > 0 || !isempty(extra) || throw(ArgumentError("the centering plan has no cells"))
    [c.cell for c in cells] == collect(1:n) ||
        throw(ArgumentError("centering cells must be in contiguous control order"))
    length(unique(c.effect for c in cells)) == n ||
        throw(ArgumentError("centering effect coordinates must be unique"))
    rows = vcat([_centering_row(c, blocks[c.block]) for c in cells], extra)
    # Extra log scales belong to common terms. They have no pair control.
    n = length(rows)
    scales = [r.log_scale for r in rows]
    width(field) = max(1, maximum(length(getproperty(s, field)) for s in scales))
    atom_indices(field) = zeros(Int, n, width(field))
    atom_values(field) = zeros(T, n, width(field))
    li, lw = atom_indices(:linear), atom_values(:linear)
    ui, uw, uv = atom_indices(:unit), atom_values(:unit), atom_values(:unit)
    bi, bw, blo, bhi = atom_indices(:bounded), atom_values(:bounded),
                       atom_values(:bounded), atom_values(:bounded)
    sw, se, sn = atom_values(:simplex), atom_indices(:simplex), atom_indices(:simplex)
    max_simplex = max(1, maximum((length(a.coordinates) for s in scales for a in s.simplex); init=0))
    si = zeros(Int, n, width(:simplex), max_simplex)
    # A basis number or walk step is not a correlation row.
    terms = max(1, maximum(length(r.conditioning) for r in rows))
    ci = zeros(Int, n, terms)
    cv = zeros(T, n, terms)
    conditioning = zeros(Int, n, terms)
    # A location's further terms (coordinate, weight, log-scale coordinate or
    # 0) and the earlier walk cells it reads, with their weights.
    term_width = max(1, maximum(length(r.location.terms) for r in rows))
    tc, tw, tl = zeros(Int, n, term_width), zeros(T, n, term_width), zeros(Int, n, term_width)
    walk_width = max(1, maximum(length(r.location.walks) for r in rows))
    wc, ww = zeros(Int, n, walk_width), zeros(T, n, walk_width)
    # A positive step starts the cell's location. Each negative step adds
    # one earlier effect, in row order. Finish the cell on its last step.
    # This keeps static loop bounds without padding every location to the
    # number of contrasts in the largest containing group.
    steps, weights, finish = Int[], T[], Bool[]
    mixing = zeros(Int, n)
    stick = zeros(Int, n, width(:simplex))
    for (p, c) in enumerate(rows)
        all(q -> 1 <= q < p, c.conditioning) &&
            all(q -> 1 <= q < p, c.location.containers) &&
            all(w -> 1 <= w.cell < p, c.location.walks) ||
            throw(ArgumentError("conditioning, containing and walk cells must precede cell $p"))
        for (j, a) in enumerate(scales[p].linear)
            li[p, j], lw[p, j] = a.coordinate, a.weight
        end
        for (j, a) in enumerate(scales[p].unit)
            ui[p, j], uw[p, j], uv[p, j] = a.coordinate, a.log_weight, a.log1m_weight
        end
        for (j, a) in enumerate(scales[p].bounded)
            bi[p, j], bw[p, j], blo[p, j], bhi[p, j] = a.coordinate, a.weight, a.lower, a.upper
        end
        for (j, a) in enumerate(scales[p].simplex)
            sw[p, j], se[p, j], sn[p, j] = a.weight, a.entry, length(a.coordinates)
            si[p, j, 1:length(a.coordinates)] .= a.coordinates
            a.transform in (:stan, :stick_breaking) ||
                throw(ArgumentError("unsupported simplex transform $(a.transform)"))
            stick[p, j] = a.transform === :stick_breaking
        end
        rank = length(c.conditioning)
        for j in 1:rank
            offset = rank * (rank - 1) ÷ 2 + j
            if !isempty(c.correlation.free)
                ci[p, j] = c.correlation.free[offset]
            elseif !isempty(c.correlation.cpc)
                cv[p, j] = c.correlation.cpc[offset]
            end
            conditioning[p, j] = c.conditioning[j]
        end
        for (j, a) in enumerate(c.location.terms)
            tc[p, j], tw[p, j], tl[p, j] = a.coordinate, a.weight, a.log_scale
        end
        for (j, a) in enumerate(c.location.walks)
            wc[p, j], ww[p, j] = a.cell, a.weight
        end
        if p <= length(cells)
            push!(steps, p)
            push!(weights, zero(T))
            push!(finish, false)
            for q in c.location.containers
                push!(steps, -q)
                push!(weights, one(T))
                push!(finish, false)
            end
            for a in get(c.location, :sums, ())
                1 <= a.cell < p || throw(ArgumentError("summed cells must precede cell $p"))
                push!(steps, -a.cell)
                push!(weights, a.weight)
                push!(finish, false)
            end
            finish[end] = true
        end
        mixing[p] = c.mixing
    end
    fields = _centering_field_arrays(rows, T)
    coefficient = Int[r.location.coefficient for r in rows]
    has_linear = any(>(0), li)
    has_unit = any(>(0), ui)
    has_bounded = any(>(0), bi)
    has_simplex = any(>(0), se)
    has_stick = any(i -> se[i] > 0 && stick[i] == 1, eachindex(se))
    has_ilr = any(i -> se[i] > 0 && stick[i] == 0, eachindex(se))
    has_mixing = any(>(0), mixing)
    has_spectrum = any(r -> !isnothing(r.hsgp), rows)
    has_field = any(!=(0), fields.field)
    has_phi = any(>(0), fields.phi)
    has_offset = any(r -> hasproperty(r, :offset), rows)
    has_conditioning = any(>(0), conditioning)
    has_coefficient = any(>(0), coefficient)
    has_terms = any(>(0), tc)
    has_term_logscale = any(>(0), tl)
    has_containers = length(steps) > length(cells)
    has_walks = any(>(0), wc)
    data = (; effect=Int[c.effect for c in cells],
              target=T[r.target for r in rows[1:length(cells)]],
              constant=T[s.constant for s in scales])
    has_offset && (data = merge(data, (; offset=T[get(r, :offset, 0) for r in rows])))
    has_linear && (data = merge(data, (; li, lw)))
    has_unit && (data = merge(data, (; ui, uw, uv)))
    has_bounded && (data = merge(data, (; bi, bw, blo, bhi)))
    has_simplex && (data = merge(data, (; si, sw, se, sn, stick)))
    has_mixing && (data = merge(data, (; mixing)))
    has_conditioning && (data = merge(data, (; ci, cv, conditioning)))
    has_coefficient && (data = merge(data, (; coefficient)))
    has_terms && (data = merge(data, (has_term_logscale ? (; tc, tw, tl) : (; tc, tw))))
    has_containers && (data = merge(data, (; steps, weights, finish)))
    has_walks && (data = merge(data, (; wc, ww)))
    (has_field || has_phi) && (data = merge(data, fields))
    # The scale of an HSGP cell: BayesianRegressionModels' table and function.
    spectrum_fn = _centering_noop_scale
    if has_spectrum
        hsgp = _centering_hsgp_metadata(data, rows, T)
        data, spectrum_fn = hsgp.data, hsgp.add
    end
    simplex_fn = !has_simplex ? _centering_noop_scale :
        (has_stick && has_ilr ? _centering_add_simplex_both :
         has_stick ? _centering_add_simplex_stick : _centering_add_simplex_ilr)
    terms_fn = !has_terms ? _centering_noop_loc :
        (has_term_logscale ? _centering_add_terms_scaled : _centering_add_terms_plain)
    (; data, coupled=has_conditioning, spectral=has_spectrum,
       f_lin = has_linear ? _centering_add_linear : _centering_noop_scale,
       f_unit = has_unit ? _centering_add_unit : _centering_noop_scale,
       f_bnd = has_bounded ? _centering_add_bounded : _centering_noop_scale,
       f_smp = simplex_fn,
       f_mix = has_mixing ? _centering_add_mixing : _centering_noop_scale,
       f_spec = spectrum_fn,
       f_fld = has_field ? _centering_add_field : _centering_noop_scale,
       f_loc = has_offset ? (has_phi ? _centering_field_offset : _centering_offset) :
           (has_phi ? _centering_field_location : _centering_zero_location),
       f_cond = has_conditioning ? _centering_add_conditioning : _centering_noop_cond,
       f_coef = has_coefficient ? _centering_add_coefficient : _centering_noop_loc,
       f_trm = terms_fn,
       f_order = has_containers ? _centering_nested_order : _centering_pair_order,
       f_step = has_containers ? _centering_nested_step : _centering_pair_step,
       f_wlk = has_walks ? _centering_add_walks : _centering_noop_dep)
end

# Stan's isometric log-ratio simplex transform, from its free coordinates.
@traceable function _centering_log_simplex(x, indices, p, a, n, entry)
    K = size(indices, 3)
    z = zeros(eltype(x), K + 1)
    suffix = zero(eltype(x))
    for step in axes(indices, 3)
        i = K + 1 - step
        if i <= n
            term = x[indices[p, a, i]] / sqrt(convert(eltype(x), i * (i + 1)))
            z[i + 1] = suffix - i * term
            suffix += term
        else
            z[i + 1] = convert(eltype(x), -Inf)
        end
    end
    z[1] = suffix
    maximum_z = maximum(z)
    z[entry] - maximum_z - log(sum(exp.(z .- maximum_z)))
end

@traceable _centering_noop_scale(value, x, m, p) = value

@traceable function _centering_add_linear(value, x, m, p)
    for j in axes(m.li, 2)
        q = m.li[p, j]
        if q > 0
            value += m.lw[p, j] * x[q]
        end
    end
    value
end

@traceable function _centering_add_unit(value, x, m, p)
    for j in axes(m.ui, 2)
        q = m.ui[p, j]
        if q > 0
            value -= m.uw[p, j] * LogExpFunctions.log1pexp(-x[q]) +
                     m.uv[p, j] * LogExpFunctions.log1pexp(x[q])
        end
    end
    value
end

@traceable function _centering_add_bounded(value, x, m, p)
    for j in axes(m.bi, 2)
        q = m.bi[p, j]
        if q > 0
            lo, hi = m.blo[p, j], m.bhi[p, j]
            v = isfinite(hi) ? log(lo + (hi - lo) / (1 + exp(-x[q]))) : log(lo + exp(x[q]))
            value += m.bw[p, j] * v
        end
    end
    value
end

@traceable function _centering_add_simplex_stick(value, x, m, p)
    for j in axes(m.si, 2)
        if m.se[p, j] > 0
            value += m.sw[p, j] * _centering_log_stick(x, m.si, p, j, m.sn[p, j], m.se[p, j])
        end
    end
    value
end

@traceable function _centering_add_simplex_ilr(value, x, m, p)
    for j in axes(m.si, 2)
        if m.se[p, j] > 0
            value += m.sw[p, j] * _centering_log_simplex(x, m.si, p, j, m.sn[p, j], m.se[p, j])
        end
    end
    value
end

@traceable function _centering_add_simplex_both(value, x, m, p)
    for j in axes(m.si, 2)
        if m.se[p, j] > 0
            atom = m.stick[p, j] == 1 ?
                _centering_log_stick(x, m.si, p, j, m.sn[p, j], m.se[p, j]) :
                _centering_log_simplex(x, m.si, p, j, m.sn[p, j], m.se[p, j])
            value += m.sw[p, j] * atom
        end
    end
    value
end

@traceable _centering_add_mixing(value, x, m, p) =
    m.mixing[p] > 0 ? value + x[m.mixing[p]] / 2 : value

@traceable _centering_add_field(value, x, m, p) =
    m.field[p] != 0 ? value + _centering_field_logscale(x, m, p) : value

@traceable function _centering_cell_logscale(x, m, p, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
    value = m.constant[p]
    value = f_lin(value, x, m, p)
    value = f_unit(value, x, m, p)
    value = f_bnd(value, x, m, p)
    value = f_smp(value, x, m, p)
    value = f_mix(value, x, m, p)
    value = f_spec(value, x, m, p)
    value = f_fld(value, x, m, p)
    value
end

@traceable _centering_offset(x, m, p) = m.offset[p]
@traceable _centering_field_offset(x, m, p) = m.offset[p] + _centering_field_location(x, m, p)
@traceable _centering_zero_location(x, m, p) = zero(eltype(x))
@traceable _centering_noop_loc(location, x, m, p) = location
@traceable _centering_noop_cond(location, rest, base, x, y, loc, log_scale, m, p, f_eff) = (location, rest)
@traceable _centering_noop_dep(location, x, y, log_scale, m, p, f_eff) = location

@traceable _centering_effect_forward(x, y, q) = y[q]
@traceable _centering_effect_inverse(x, y, q) = x[q]

@traceable function _centering_add_conditioning(location, rest, base, x, y, loc, log_scale, m, p, f_eff)
    for j in axes(m.conditioning, 2)
        q = m.conditioning[p, j]
        if q > 0
            coordinate = m.ci[p, j]
            r = coordinate > 0 ? tanh(x[coordinate]) : m.cv[p, j]
            C = exp(base) * r * sqrt(rest)
            rest *= 1 - r * r
            model_effect = f_eff(x, y, m.effect[q])
            location += C * (model_effect - m.target[q] * loc[q]) * exp(-m.target[q] * log_scale[q])
        end
    end
    (location, rest)
end

# The gradient a block's cells are scored with. Cell k of a block is
#
#     x_k = c_k * m_k + s_k^c_k * z_k,    m_j = ... + sum over l < j of C[j,l] * z_l,
#
# with z the block's innovations and C its factor below the diagonal, entry by
# entry as `_centering_add_conditioning` builds it. The gradient with respect
# to z_k, the block's other innovations held, is
#
#     h_k = s_k^c_k * g_k + sum over j > k of c_j * C[j,k] * g_j,
#
# and it is the same number in every frame of the block. A candidate t for
# cell k is scored with h_k / s_k^t, so the control of no other cell of the
# block enters its score: BayesianRegressionModels' rule for a block, after the
# decision that the candidate for one control uses no other control of it. A
# cell of another block whose location contains z_k still enters with its
# control, through g_k; it does in BayesianRegressionModels too. `candidate_observations`
# returns g * s^(c - t), so this function hands it h_k / s_k^c_k. A cell that
# no later cell is centred on keeps its gradient as it is. `x` is the point as
# the cells' map reads it: only coordinates no cell rewrites are read here.
@traceable function _centering_block_gradient(x, gradient, control, log_scale, m,
        f_lin::F1, f_unit::F2, f_bnd::F3, f_smp::F4, f_mix::F5, f_spec::F6, f_fld::F7) where {F1,F2,F3,F4,F5,F6,F7}
    # One vector of the position's length per scored leaf on the native path:
    # 80 bytes at two coordinates. The leaf score that reads it made 336 bytes
    # at two cells and 11 candidates, prepared alone with ReactiveKernels
    # 0.2.267 (the comment at `KNOWN_ALLOCATIONS` in test/claims_samplers.jl).
    scored = copy(gradient)
    for p in eachindex(m.effect)
        base = _centering_cell_logscale(x, m, p, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
        rest = one(eltype(x))
        for j in axes(m.conditioning, 2)
            q = m.conditioning[p, j]
            if q > 0
                coordinate = m.ci[p, j]
                r = coordinate > 0 ? tanh(x[coordinate]) : m.cv[p, j]
                # C[p,q] / s_q^c_q under one exponential: each scale may leave
                # the float range where their ratio does not, as at a floored
                # scale in single precision. Without a correlation the later
                # cell adds exactly nothing.
                weight = r == 0 ? zero(eltype(x)) :
                    r * sqrt(rest) * exp(base - control[q] * log_scale[q])
                rest *= 1 - r * r
                scored[m.effect[q]] += control[p] * weight * gradient[m.effect[p]]
            end
        end
    end
    scored
end

# The gradient of a frame in which every block has one cell: each cell's own.
@traceable _centering_cell_gradient(x, gradient, control, log_scale, m,
    f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld) = gradient

# One leaf as a frame with HSGP cells scores it. An HSGP cell's spectral log
# scale is floored smoothly at -150 once it is at or below -110
# (BayesianRegressionModels' `adaptive_centering_log_scale`). Near -150 the
# floored scale is practically
# the same number at every point, so every candidate frame `s^t * z` is a fixed
# multiple of every other: the candidates' losses tie up to rounding, and
# rounding would pick the control. A control above 0 picked that way is a
# funnel as soon as the length scale shortens. BayesianRegressionModels
# therefore scores a cell at or below -110 in the non-centred frame, with scale
# 1 and location 0, for every candidate, and this package follows it: each
# candidate sees the innovation `z`, the gradient `h` with respect to it and no
# change in log-Jacobian. (Between -110 and about -145 the floored scale still
# follows the raw one; the rule starts at -110 in both packages.) A cell that
# stays on the floor for a window then has equal losses bit for bit, and once
# more than two trajectories have scored it the selection keeps the first
# candidate, `c = 0`.
#
# In single precision `z = x / s^c` is infinite once `c * |log scale|` passes
# 88.7 (c = 0.6 at -150, c = 0.9 at -110). Such a cell has no finite loss and
# keeps its control. Its sampler coordinate `s^c * z` and the gradient there
# leave the Float32 range at the same point, with any score.
#
# `z` and `h` are still computed with the floored scale and the cell's own
# location, as the map computes them: the floor at -150 guards the map, and
# scale 1 belongs to the score only. A cell above -110 keeps every number.
# Basis weights and the levels of a grouped term follow the same rule; a level
# is on the floor by its spectral scale, before its correlation with the
# earlier levels.
#
# `x` is the point as the cells' map reads it, `position` and `gradient` the
# leaf, and `f_blk` the gradient the frame's cells are scored with. The result
# is the leaf `_score_leaf` takes: for a cell on the floor its coordinate holds
# `z`, its gradient `h`, and its location and log scale are 0.
@traceable function _centering_floor_leaf(x, position, gradient, control, location, log_scale, m, f_blk::FB,
        f_lin::F1, f_unit::F2, f_bnd::F3, f_smp::F4, f_mix::F5, f_spec::F6, f_fld::F7) where {FB,F1,F2,F3,F4,F5,F6,F7}
    scored = f_blk(x, gradient, control, log_scale, m, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
    leaf_position = copy(position)
    leaf_gradient = copy(scored)
    leaf_location = copy(location)
    leaf_log_scale = copy(log_scale)
    for p in eachindex(m.effect)
        e = m.effect[p]
        c = control[p]
        # The cell's spectral log scale is 0 for a cell of another family.
        floored = f_spec(zero(eltype(x)), x, m, p) <= -110
        # z = (x_k - c_k * m_k) / s_k^c_k and h_k = s_k^c_k * (h_k / s_k^c_k).
        # One value is stored per cell, so an emitted loop selects a number
        # and not a vector.
        leaf_position[e] = floored ? (position[e] - c * location[p]) * exp(-c * log_scale[p]) : position[e]
        leaf_gradient[e] = floored ? scored[e] * exp(c * log_scale[p]) : scored[e]
        leaf_location[p] = floored ? zero(eltype(x)) : location[p]
        leaf_log_scale[p] = floored ? zero(eltype(x)) : log_scale[p]
    end
    leaf_position, leaf_gradient, leaf_location, leaf_log_scale
end

@traceable _centering_add_coefficient(location, x, m, p) =
    m.coefficient[p] > 0 ? location + x[m.coefficient[p]] : location

@traceable function _centering_add_terms_plain(location, x, m, p)
    for j in axes(m.tc, 2)
        q = m.tc[p, j]
        if q > 0
            location += m.tw[p, j] * x[q]
        end
    end
    location
end

@traceable function _centering_add_terms_scaled(location, x, m, p)
    for j in axes(m.tc, 2)
        q = m.tc[p, j]
        if q > 0
            factor = m.tl[p, j] > 0 ? exp(x[m.tl[p, j]]) : one(eltype(x))
            location += m.tw[p, j] * factor * x[q]
        end
    end
    location
end

@traceable _centering_pair_order(m) = m.effect
@traceable _centering_pair_step(m, i) = (i, zero(eltype(m.target)), true)
@traceable _centering_nested_order(m) = m.steps
@traceable _centering_nested_step(m, i) = (m.steps[i], m.weights[i], m.finish[i])

@traceable function _centering_add_walks(location, x, y, log_scale, m, p, f_eff)
    for j in axes(m.wc, 2)
        q = m.wc[p, j]
        if q > 0
            model_effect = f_eff(x, y, m.effect[q])
            location += m.ww[p, j] * exp(log_scale[q]) * model_effect
        end
    end
    location
end

@traceable _centering_frame_forward(xp, loc, ls, c, t) =
    t * loc + (xp - c * loc) * exp((t - c) * ls)
@traceable _centering_frame_inverse(xp, loc, ls, c, t) =
    c * loc + (xp - t * loc) * exp((c - t) * ls)

@traceable function _centering_cell_transform(x, control, m,
        f_lin::F1, f_unit::F2, f_bnd::F3, f_smp::F4, f_mix::F5, f_spec::F6, f_fld::F7,
        f_loc, f_cond, f_coef, f_trm, f_order, f_step, f_wlk, f_eff::F8, f_frm) where {F1,F2,F3,F4,F5,F6,F7,F8}
    length(control) == length(m.effect) ||
        throw(DimensionMismatch("one control per centering cell is required"))
    y = copy(x)
    loc = zeros(eltype(x), length(m.effect))
    log_scale = zeros(eltype(x), length(m.effect))
    log_jacobian = zero(eltype(x))
    p = 0
    location = zero(eltype(x))
    ls = zero(eltype(x))
    for i in eachindex(f_order(m))
        step, weight, finish = f_step(m, i)
        if step > 0
            p = step
            base = _centering_cell_logscale(x, m, p, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
            location = f_loc(x, m, p)
            # Conditioning, containing and walk effects are read in the model frame.
            location, rest = f_cond(location, one(eltype(x)), base, x, y, loc, log_scale, m, p, f_eff)
            location = f_coef(location, x, m, p)
            # Further terms are coordinates no cell rewrites, each by its weight
            # and, where it names one, the exponential of a log-scale coordinate.
            location = f_trm(location, x, m, p)
            ls = base + log(rest) / 2
        else
            # Adding a subtotal here would change the rounding of nested
            # per-level effects, even with block_means=false.
            q = -step
            value = f_eff(x, y, m.effect[q])
            location += weight * (m.target[q] == 0 ? exp(log_scale[q]) * value : value)
        end
        if finish
            # A walk cell's effect is its scale times its compiled value.
            location = f_wlk(location, x, y, log_scale, m, p, f_eff)
            c, t = control[p], m.target[p]
            y[m.effect[p]] = f_frm(x[m.effect[p]], location, ls, c, t)
            log_jacobian += (t - c) * ls
            loc[p], log_scale[p] = location, ls
        end
    end
    y, log_jacobian, loc, log_scale
end

"""
    centering_kernels(plan; float_type=Float64)

Prepare native/JAX RK kernels from the plain `(; blocks, cells)` description
returned by BRM's `adaptive_centering_cells` or the full `adaptive_centering_frame`.
In a level frame `indices` and `initial_control` follow the cells then the chain
states (path, group, step). Pass one c per index, optionally followed by
one independent phi per state (default 1-c). Geometry at a state gives the
transition mean plus baseline and the log transition scale. Metadata is captured once.
Cells of family `:ranef`, `:rw` (a zero-start walk's innovations), `:hsgp`
(basis and level blocks), `:car` and `:cdar` are built; any other family raises
an `ArgumentError` naming it. A random-effect location reads BRM 0.2.387's
weighted `terms`, walk cells in `walks` and containing effects in `containers`
and `sums`. A `fixed.kind == :block_means` frame applies BRM's reflection
and coefficient shifts after the adaptive and walk maps. This final step
has zero log absolute determinant, even when it changes the point at c=0.

The scale of an `:hsgp` cell is BayesianRegressionModels'
`adaptive_centering_log_scale` of the cell's `scale` record (BRM 0.3.166 or
later), so rows with such a cell need that package loaded: without it the call
raises an `ArgumentError` naming it. BRM refuses a spectrum or a hyperparameter
kind it has no formula for.
Returns `map(position, control) -> (model_position, log_jacobian)`,
`to_model`, `log_jacobian`, `from_model`, `geometry(model_position) -> (location, log_scale)`,
`score`, and the effect `indices` in control order. `score` is the leaf score
of a frame in which a block has more than one cell: it scores a cell's
candidates with the gradient with respect to the cell's innovation, which the
control of no other cell of the block enters. The control of a cell in another
block still enters if that cell's location contains this one. It is `nothing` where every block has one cell and no cell is an HSGP weight,
and the warm-up's own score is the right one. An adaptive warm-up takes the
whole result, and the backend that differentiates its maps:
`warmuphmc_method(; centering=k, ad_backend)`. Kernels are invoked with
`invoke_kernel`; their specs remain available for RK composition/emission.

A frame with HSGP cells has a `score` too, also where every block has one
cell: `score` is `nothing` only for a frame without HSGP cells. An HSGP cell
whose spectral log scale is at or below -110, where the map floors it, is
scored with scale 1 and location 0 for every candidate, as
BayesianRegressionModels scores it. A cell that stays there has equal losses,
and once more than two trajectories have scored it in a window the selection
returns `c = 0`. The map and the geometry keep the floored scale. In single
precision the rule needs `c * |log scale|` below 88.7: a cell at -150 with a
control of 0.6 or more, or at -110 with 0.9 or more, has no finite loss and
keeps its control.
"""
function centering_kernels(plan; float_type::Type{T}=Float64) where {T<:AbstractFloat}
    fixed = get(plan, :fixed, nothing)
    if !isnothing(fixed)
        if get(fixed, :kind, nothing) === :block_means &&
                hasproperty(fixed, :means) && hasproperty(fixed, :inner)
            return _block_mean_kernels(plan, T)
        end
        hasproperty(fixed, :paths) && return _cdar_kernels(plan, T)
        throw(ArgumentError("unsupported fixed centering map $(get(fixed, :kind, :unknown)). " *
            "For per-level effects, pass block_means=false to both " *
            "adaptive_centering_frame and adaptive_centering_problem."))
    end
    p = _centering_arrays(plan, T)
    metadata = p.data
    f_lin, f_unit, f_bnd, f_smp = p.f_lin, p.f_unit, p.f_bnd, p.f_smp
    f_mix, f_spec, f_fld, f_loc = p.f_mix, p.f_spec, p.f_fld, p.f_loc
    f_cond, f_coef, f_trm = p.f_cond, p.f_coef, p.f_trm
    f_order, f_step, f_wlk = p.f_order, p.f_step, p.f_wlk
    map_spec = @kernel cell_map(position, control) = begin
        transformed = _centering_cell_transform(position, control, metadata,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld,
            f_loc, f_cond, f_coef, f_trm, f_order, f_step, f_wlk,
            _centering_effect_forward, _centering_frame_forward)
        model_position = transformed[1]
        log_jacobian = transformed[2]
        return model_position, log_jacobian
    end
    inverse_spec = @kernel cell_inverse(model_position, control) = begin
        transformed = _centering_cell_transform(model_position, control, metadata,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld,
            f_loc, f_cond, f_coef, f_trm, f_order, f_step, f_wlk,
            _centering_effect_inverse, _centering_frame_inverse)
        position = transformed[1]
        return position
    end
    geometry_spec = @kernel cell_geometry(model_position) = begin
        transformed = _centering_cell_transform(model_position, metadata.target, metadata,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld,
            f_loc, f_cond, f_coef, f_trm, f_order, f_step, f_wlk,
            _centering_effect_forward, _centering_frame_forward)
        location = transformed[3]
        log_scale = transformed[4]
        return location, log_scale
    end
    # The gradient the cells are scored with: a block's, or each cell's own.
    f_blk = p.coupled ? _centering_block_gradient : _centering_cell_gradient
    score_spec = nothing
    if p.spectral
        # HSGP cells: a cell on its scale floor is scored in the non-centred frame.
        score_spec = @kernel cell_floor_score(acc, position, gradient, control, location, log_scale,
                indices, candidates, new_group) = begin
            leaf = _centering_floor_leaf(position, position, gradient, control, location, log_scale,
                metadata, f_blk, f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
            leaf_position = leaf[1]
            leaf_gradient = leaf[2]
            leaf_location = leaf[3]
            leaf_log_scale = leaf[4]
            updated = _score_leaf(acc, leaf_position, leaf_gradient, control, leaf_location,
                leaf_log_scale, indices, candidates, new_group)
            return updated
        end
    elseif p.coupled
        score_spec = @kernel cell_score(acc, position, gradient, control, location, log_scale,
                indices, candidates, new_group) = begin
            scored = _centering_block_gradient(position, gradient, control, log_scale, metadata,
                f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
            updated = _score_leaf(acc, position, scored, control, location, log_scale, indices,
                candidates, new_group)
            return updated
        end
    end
    (; indices=copy(metadata.effect),
       _centering_frame_kernels(T, map_spec, inverse_spec, geometry_spec, score_spec)...)
end

# The kernels of one centring frame, as the quorum methods and exports take them.
# `score_spec` is the frame's own leaf score, or `nothing` where every block
# has one cell and no cell is an HSGP weight.
function _centering_frame_kernels(::Type{T}, @nospecialize(map_spec), @nospecialize(inverse_spec),
        @nospecialize(geometry_spec), @nospecialize(score_spec)) where {T}
    V = Vector{T}
    (; map=_typed_kernel(map_spec, (:model_position, :log_jacobian); position=V, control=V),
       to_model=_typed_kernel(map_spec, :model_position; position=V, control=V),
       log_jacobian=_typed_kernel(map_spec, :log_jacobian; position=V, control=V),
       from_model=_typed_kernel(inverse_spec, :position; model_position=V, control=V),
       geometry=_typed_kernel(geometry_spec, (:location, :log_scale); model_position=V),
       score=isnothing(score_spec) ? nothing : _leaf_score_kernel(T, score_spec))
end
