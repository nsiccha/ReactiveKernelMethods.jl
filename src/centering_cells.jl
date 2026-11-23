# Host preparation of BRM's plain-data rows. No BRM implementation types or
# internals enter the numerical kernels. Padded axes keep every emitted loop
# statically bounded, including under reverse-mode JAX differentiation.
function _centering_arrays(plan, ::Type{T}) where T
    cells, blocks = plan.cells, plan.blocks
    n = length(cells)
    n > 0 || throw(ArgumentError("the centering plan has no cells"))
    [c.cell for c in cells] == collect(1:n) ||
        throw(ArgumentError("centering cells must be in contiguous control order"))
    length(unique(c.effect for c in cells)) == n ||
        throw(ArgumentError("centering effect coordinates must be unique"))
    rows = [_centering_row(c, blocks[c.block]) for c in cells]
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
    containers = zeros(Int, n, max(1, maximum(length(r.location.containers) for r in rows)))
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
        containers[p, 1:length(c.location.containers)] .= c.location.containers
        mixing[p] = c.mixing
    end
    merge((; effect=Int[r.effect for r in rows],
       target=T[r.target for r in rows],
       coefficient=Int[r.location.coefficient for r in rows], tc, tw, tl, wc, ww, containers,
       constant=T[s.constant for s in scales], li, lw, ui, uw, uv, bi, bw, blo, bhi,
       si, sw, se, sn, stick, ci, cv, conditioning, mixing), _centering_spectral_arrays(rows, T))
end

@traceable function _centering_softplus(x)
    x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))
end

# Stan's isometric log-ratio simplex transform, from its free coordinates.
@traceable function _centering_log_simplex(x, indices, p, a, n, entry)
    z = zeros(eltype(x), size(indices, 3) + 1)
    for j in eachindex(z)
        value = zero(eltype(x))
        if j <= n + 1
            for i in axes(indices, 3)
                if j <= i && i <= n
                    value += x[indices[p, a, i]] / sqrt(convert(eltype(x), i * (i + 1)))
                end
            end
            if j > 1
                value -= (j - 1) * x[indices[p, a, j - 1]] / sqrt(convert(eltype(x), (j - 1) * j))
            end
        else
            value = convert(eltype(x), -Inf)
        end
        z[j] = value
    end
    maximum_z = maximum(z)
    z[entry] - maximum_z - log(sum(exp.(z .- maximum_z)))
end

@traceable function _centering_cell_logscale(x, m, p)
    value = m.constant[p]
    for j in axes(m.li, 2)
        q = m.li[p, j]
        if q > 0
            value += m.lw[p, j] * x[q]
        end
    end
    for j in axes(m.ui, 2)
        q = m.ui[p, j]
        if q > 0
            value -= m.uw[p, j] * _centering_softplus(-x[q]) +
                     m.uv[p, j] * _centering_softplus(x[q])
        end
    end
    for j in axes(m.bi, 2)
        q = m.bi[p, j]
        if q > 0
            lo, hi = m.blo[p, j], m.bhi[p, j]
            v = isfinite(hi) ? log(lo + (hi - lo) / (1 + exp(-x[q]))) : log(lo + exp(x[q]))
            value += m.bw[p, j] * v
        end
    end
    for j in axes(m.si, 2)
        if m.se[p, j] > 0
            atom = m.stick[p, j] == 1 ?
                _centering_log_stick(x, m.si, p, j, m.sn[p, j], m.se[p, j]) :
                _centering_log_simplex(x, m.si, p, j, m.sn[p, j], m.se[p, j])
            value += m.sw[p, j] * atom
        end
    end
    if m.mixing[p] > 0
        value += x[m.mixing[p]] / 2
    end
    if m.spectrum[p] != 0
        value += _centering_spectral_logscale(x, m, p)
    elseif m.field[p] != 0
        value += _centering_field_logscale(x, m, p)
    end
    value
end

@traceable function _centering_cell_transform(x, control, m, inverse)
    length(control) == length(m.effect) ||
        throw(DimensionMismatch("one control per centering cell is required"))
    y = copy(x)
    loc = zeros(eltype(x), length(m.effect))
    log_scale = zeros(eltype(x), length(m.effect))
    log_jacobian = zero(eltype(x))
    for p in eachindex(m.effect)
        base = _centering_cell_logscale(x, m, p)
        rest = one(eltype(x))
        location = _centering_field_location(x, m, p)
        # Conditioning, containing and walk effects are read in the model frame.
        for j in axes(m.conditioning, 2)
            q = m.conditioning[p, j]
            if q > 0
                coordinate = m.ci[p, j]
                r = coordinate > 0 ? tanh(x[coordinate]) : m.cv[p, j]
                C = exp(base) * r * sqrt(rest)
                rest *= 1 - r * r
                model_effect = inverse ? x[m.effect[q]] : y[m.effect[q]]
                location += C * (model_effect - m.target[q] * loc[q]) * exp(-m.target[q] * log_scale[q])
            end
        end
        if m.coefficient[p] > 0
            location += x[m.coefficient[p]]
        end
        # Further terms are coordinates no cell rewrites, each by its weight
        # and, where it names one, the exponential of a log-scale coordinate.
        for j in axes(m.tc, 2)
            q = m.tc[p, j]
            if q > 0
                factor = m.tl[p, j] > 0 ? exp(x[m.tl[p, j]]) : one(eltype(x))
                location += m.tw[p, j] * factor * x[q]
            end
        end
        for j in axes(m.containers, 2)
            q = m.containers[p, j]
            if q > 0
                model_effect = inverse ? x[m.effect[q]] : y[m.effect[q]]
                location += m.target[q] == 0 ? exp(log_scale[q]) * model_effect : model_effect
            end
        end
        # A walk cell's effect is its scale times its compiled value.
        for j in axes(m.wc, 2)
            q = m.wc[p, j]
            if q > 0
                model_effect = inverse ? x[m.effect[q]] : y[m.effect[q]]
                location += m.ww[p, j] * exp(log_scale[q]) * model_effect
            end
        end
        ls = base + log(rest) / 2
        c, t = control[p], m.target[p]
        if inverse
            y[m.effect[p]] = c * location + (x[m.effect[p]] - t * location) * exp((c - t) * ls)
        else
            y[m.effect[p]] = t * location + (x[m.effect[p]] - c * location) * exp((t - c) * ls)
        end
        log_jacobian += (t - c) * ls
        loc[p], log_scale[p] = location, ls
    end
    y, log_jacobian, loc, log_scale
end

"""
    centering_kernels(plan; float_type=Float64)

Prepare native/JAX RK kernels from the plain `(; blocks, cells)` description
returned by BRM's `adaptive_centering_cells`. Metadata is captured once.
Cells of family `:ranef`, `:rw` (a zero-start walk's innovations), `:hsgp`
(basis and level blocks), `:car` and `:cdar` are built; any other family raises
an `ArgumentError` naming it. A random-effect location reads BRM 0.2.387's
weighted `terms` and the walk cells in `walks`.
Returns `map(position, control) -> (model_position, log_jacobian)`,
`to_model`, `log_jacobian`, `from_model`, `geometry(model_position) -> (location, log_scale)`,
and the effect `indices` in control order. Kernels are invoked with
`invoke_kernel`; their specs remain available for RK composition/emission.
"""
function centering_kernels(plan; float_type::Type{T}=Float64) where {T<:AbstractFloat}
    metadata = _centering_arrays(plan, T)
    map_spec = @kernel cell_map(position, control) = begin
        transformed = _centering_cell_transform(position, control, metadata, false)
        model_position = transformed[1]
        log_jacobian = transformed[2]
        return model_position, log_jacobian
    end
    inverse_spec = @kernel cell_inverse(model_position, control) = begin
        transformed = _centering_cell_transform(model_position, control, metadata, true)
        position = transformed[1]
        return position
    end
    geometry_spec = @kernel cell_geometry(model_position) = begin
        transformed = _centering_cell_transform(model_position, metadata.target, metadata, false)
        location = transformed[3]
        log_scale = transformed[4]
        return location, log_scale
    end
    types = (; position=Vector{T}, model_position=Vector{T}, control=Vector{T})
    (; indices=copy(metadata.effect),
       map=PureKernel(map_spec; have=(:position, :control), want=(:model_position, :log_jacobian), types),
       to_model=PureKernel(map_spec; have=(:position, :control), want=:model_position, types),
       log_jacobian=PureKernel(map_spec; have=(:position, :control), want=:log_jacobian, types),
       from_model=PureKernel(inverse_spec; have=(:model_position, :control), want=:position, types),
       geometry=PureKernel(geometry_spec; have=(:model_position,), want=(:location, :log_scale), types))
end
