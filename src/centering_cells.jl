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
    scales = [blocks[c.block].log_scales[c.term] for c in cells]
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
    terms = maximum(c.term for c in cells)
    ci = zeros(Int, n, terms)
    cv = zeros(T, n, terms)
    conditioning = zeros(Int, n, terms)
    factors = zeros(Int, n, max(1, maximum(length(c.location.factors) for c in cells)))
    containers = zeros(Int, n, max(1, maximum(length(c.location.containers) for c in cells)))
    mixing = zeros(Int, n)
    for (p, c) in enumerate(cells)
        b = blocks[c.block]
        c.term >= 1 && length(c.conditioning) == c.term - 1 ||
            throw(ArgumentError("invalid conditioning row for cell $p"))
        all(q -> 1 <= q < p, c.conditioning) &&
            all(q -> 1 <= q < p, c.location.containers) ||
            throw(ArgumentError("conditioning and containing cells must precede cell $p"))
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
        end
        for j in 1:c.term-1
            offset = (c.term - 1) * (c.term - 2) ÷ 2 + j
            if isempty(b.correlation.cpc)
                ci[p, j] = b.correlation.free[offset]
            else
                cv[p, j] = b.correlation.cpc[offset]
            end
            conditioning[p, j] = c.conditioning[j]
        end
        factors[p, 1:length(c.location.factors)] .= c.location.factors
        containers[p, 1:length(c.location.containers)] .= c.location.containers
        isempty(b.mixing) || (mixing[p] = b.mixing[c.level_index])
    end
    (; effect=Int[c.effect for c in cells], term=Int[c.term for c in cells],
       target=T[blocks[c.block].target for c in cells],
       coefficient=Int[c.location.coefficient for c in cells], factors, containers,
       constant=T[s.constant for s in scales], li, lw, ui, uw, uv, bi, bw, blo, bhi,
       si, sw, se, sn, ci, cv, conditioning, mixing)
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
            value += m.sw[p, j] * _centering_log_simplex(x, m.si, p, j, m.sn[p, j], m.se[p, j])
        end
    end
    if m.mixing[p] > 0
        value += x[m.mixing[p]] / 2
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
        location = zero(eltype(x))
        # Conditioning and containing effects are read in the model frame.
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
        for j in axes(m.factors, 2)
            q = m.factors[p, j]
            if q > 0
                location += x[q]
            end
        end
        for j in axes(m.containers, 2)
            q = m.containers[p, j]
            if q > 0
                model_effect = inverse ? x[m.effect[q]] : y[m.effect[q]]
                location += m.target[q] == 0 ? exp(log_scale[q]) * model_effect : model_effect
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
