# BRM's outer fixed map. Keep each row of active effects in the order
# BRM gives it (head first), including when a block skips unused levels.
# A shift on term k needs the weighted averages of terms 1:k for a
# non-centred block, just k for a centred one. Flatten those dot products
# so the emitted loops have static bounds even for unequal group sizes.
function _block_mean_arrays(means, T)
    effect, owner, head, root = Int[], Int[], Int[], T[]
    coordinate, average, weight = Int[], Int[], T[]
    free, cpc, diagonal = Int[], T[], Int[]
    coefficient, scales = Int[], NamedTuple[]
    for b in means
        n = length(b.levels)
        size(b.effects, 2) == n && n > 0 ||
            throw(ArgumentError("block_means needs one effect column per active level"))
        for row in eachrow(b.effects)
            push!(head, length(effect) + 1)
            push!(root, sqrt(T(n)))
            append!(effect, row)
            append!(owner, fill(length(head), n))
        end
        for shift in b.shifts
            length(shift.weights) == n ||
                throw(ArgumentError("block_means needs one shift weight per active level"))
            k = shift.term
            push!(coefficient, shift.coefficient)
            scale = b.target == 1 ? _centering_empty_scale() : b.log_scales[k]
            push!(scales, merge(_centering_base((; effect=b.effects[k, 1]), b), (; log_scale=scale)))
            for l in (b.target == 1 ? k : 1):k
                j = (k - 1) * (k - 2) ÷ 2 + l
                push!(free, l < k && !isempty(b.cholesky_free) ? b.cholesky_free[j] : 0)
                push!(cpc, l < k && !isempty(b.cpc) ? b.cpc[j] : zero(T))
                push!(diagonal, l == k ? length(coefficient) : 0)
                append!(coordinate, view(b.effects, l, :))
                append!(average, fill(length(diagonal), n))
                append!(weight, shift.weights)
            end
        end
    end
    # Keep even the unused contrast formula finite for a singleton.
    denominator = [r == 1 ? one(T) : r - 1 for r in root]
    reflection = (; effect, owner, head, root, denominator)
    shifts = (; coordinate, average, weight, free, cpc, diagonal, coefficient)
    # Use the same scale atoms as the cells and the common terms of a walk.
    p = _centering_arrays((; cells=[], blocks=[]), T, scales)
    (; reflection, shifts, p)
end

# A Householder reflection of each row. Its inverse and transpose are the
# same reflection. A row of length one has only its head.
@traceable function _block_mean_reflect(x, r)
    total = zeros(eltype(x), length(r.head))
    for j in eachindex(r.effect)
        total[r.owner[j]] += x[r.effect[j]]
    end
    y = copy(x)
    for j in eachindex(r.effect)
        i = r.owner[j]
        h = r.head[i]
        value = total[i] / r.root[i]
        y[r.effect[j]] = j == h ? value :
            x[r.effect[j]] - (value - x[r.effect[h]]) / r.denominator[i]
    end
    y
end

# Read all effects in model coordinates in both directions. Each row of
# the correlation Cholesky ends at its diagonal, which names the shift.
# A centred term has a unit diagonal and no off-diagonal entries here.
@traceable function _block_mean_shift(x, sign, s, m,
        f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
    T = eltype(x)
    averages = zeros(T, length(s.diagonal))
    for j in eachindex(s.coordinate)
        averages[s.average[j]] += s.weight[j] * x[s.coordinate[j]]
    end
    y = copy(x)
    value = zero(T)
    stick = one(T)
    for j in eachindex(s.diagonal)
        i = s.diagonal[j]
        if i > 0
            scale = _centering_cell_logscale(x, m, i,
                f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
            y[s.coefficient[i]] += sign * exp(scale) * (value + stick * averages[j])
            value = zero(T)
            stick = one(T)
        else
            a = s.free[j]
            z = a > 0 ? tanh(x[a]) : s.cpc[j]
            value += stick * z * averages[j]
            stick *= sqrt(1 - z * z)
        end
    end
    y
end

# The reflection and the translation of the coefficients each have unit
# absolute determinant. Compose the prepared kernels so RK differentiates
# both stages together, including the scale and correlation in each shift.
function _block_mean_kernels(plan, T)
    inner = centering_kernels(merge(plan, (; fixed=plan.fixed.inner)); float_type=T)
    forward, inverse, geometry = inner.map.prepared, inner.from_model.prepared, inner.geometry.prepared
    (; reflection, shifts, p) = _block_mean_arrays(plan.fixed.means, T)
    m = p.data
    f_lin, f_unit, f_bnd, f_smp = p.f_lin, p.f_unit, p.f_bnd, p.f_smp
    f_mix, f_spec, f_fld = p.f_mix, p.f_spec, p.f_fld
    map_spec = @kernel block_mean_map(position, control) = begin
        mapped = forward(position, control)
        reflected = _block_mean_reflect(mapped[1], reflection)
        model_position = _block_mean_shift(reflected, -1, shifts, m,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
        log_jacobian = mapped[2]
        return model_position, log_jacobian
    end
    split_spec = @kernel block_mean_split(model_position) = begin
        shifted = _block_mean_shift(model_position, 1, shifts, m,
            f_lin, f_unit, f_bnd, f_smp, f_mix, f_spec, f_fld)
        split = _block_mean_reflect(shifted, reflection)
    end
    split_point = prepare(split_spec; want=:split)
    inverse_spec = @kernel block_mean_inverse(model_position, control) = begin
        split = split_point(model_position)
        position = inverse(split, control)
    end
    geometry_spec = @kernel block_mean_geometry(model_position) = begin
        split = split_point(model_position)
        result = geometry(split)
        location = result[1]
        log_scale = result[2]
        return location, log_scale
    end
    # The leaf score already reads the sampler frame. The inner map owns
    # the whole log-Jacobian, including any walk's change of coordinates.
    V = Vector{T}
    merge(inner, (; map=_typed_kernel(map_spec, (:model_position, :log_jacobian); position=V, control=V),
        to_model=_typed_kernel(map_spec, :model_position; position=V, control=V),
        from_model=_typed_kernel(inverse_spec, :position; model_position=V, control=V),
        geometry=_typed_kernel(geometry_spec, (:location, :log_scale); model_position=V)))
end
