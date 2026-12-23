# The conditionals of a Gaussian field whose states are packed into the global
# and the station coordinates.
#
# A field has states with C channels each. Its log density is one Gaussian
# conditional per state s,
#
#     log p(x) = Σ_s log N(z_s | Σ_a b_a z_parent(a, s), F),    x_s = L z_s.
#
# The weights b and the variance F follow from the two length scales and from
# the positions of a state and its parents, its pattern. L is the factor of the
# channel correlation. An owner is a station, or 0 for the global coordinates.
# Its plan lists the conditionals of its own states, which are its share of the
# density, and the conditionals of other states that have one of its states as
# a parent, which enter only the gradient on its own states.
#
# Indices start at 1 and 0 means none. The last axis of an array is the slot: a
# state, a conditional, a pattern or a station. A plan is BRM's. Its lists have
# a fixed length, and a slot that pads a list holds a valid index and is
# masked: what is read there is not used, and nothing is added there.
#
# `field_*`, `sweep_correlation`, `unit_offset`, `structured_offset`,
# `coupling_noise`, `coupled_mean` and `narrow_geometry` are BRM's kernels. A
# method uses them by name, and they are bound where it is built. A kernel of
# this file that calls one takes it as an argument. The method that binds it
# hands it on, through every kernel in between and through a derivative, where
# it is an input that no derivative is taken for. A generated module takes no
# kernel when it runs, so what is generated is a method with its kernels bound.
#
# BRM returns several numbers as one tuple, and a tuple cannot be read by
# name. A kernel that returns several is therefore bound with the names of
# `_SVI_FIELD_RESULTS`, as `_named_field_kernels` prepares it.

# BRM's kernel `name` as the texts bind it. `kernel` is its entry of
# `_svi_field_kernels`. Where BRM returns several numbers as one tuple, the
# result is prepared with one result per name of `_SVI_FIELD_RESULTS`. Its
# inputs get names of their own, because BRM uses `partials` for an input and
# for a result of `sweep_logsd`.
function _named_results(name, kernel)
    haskey(_SVI_FIELD_RESULTS, name) || return kernel
    results = _SVI_FIELD_RESULTS[name]
    inputs = map(port -> Symbol(:given_, port), kernel.have)
    reads = map((i, result) -> :($result = numbers[$i]), eachindex(results), results)
    definition = :($name($(inputs...)) = begin
        numbers = brm($(inputs...))
        $(reads...)
        return $(Expr(:tuple, results...))
    end)
    named = ReactiveKernels.KernelSpec(definition; mod=@__MODULE__, bindings=(; brm=kernel.spec))
    PureKernel(named; have=inputs, want=NamedTuple{results}(results), types=NamedTuple{inputs}(Tuple(kernel.types)))
end
_named_field_kernels(kernels) =
    NamedTuple{keys(kernels)}(map(name -> _named_results(name, kernels[name]), keys(kernels)))

# A length scale at the global draw: its value and its slope in its coordinate.
# A place of 0 means that the length scale is known.
@kernel _field_length_scale(scale, globals, field_length) = begin
    sampled = scale.place > 0
    coordinate = sampled ? globals[scale.place] : zero(eltype(globals))
    (; value, slope) = field_length(scale.known, scale.floor, coordinate, sampled)
end

# The correlation of the points of pattern p, the state first and then its
# parents, with its slopes in the two length scales.
@kernel _pattern_correlation(geometry, p, spatial, temporal, sweep_correlation) = begin
    points = axes(geometry.active, 1)
    pairs = [sweep_correlation(geometry.east[:, p], geometry.north[:, p], geometry.lag[:, p], geometry.active[:, p],
        i, j, spatial, temporal) for i in points, j in points]
    value = [pair.value for pair in pairs]
    spatial_slope = [pair.spatial_slope for pair in pairs]
    temporal_slope = [pair.temporal_slope for pair in pairs]
end

# The conditional of a state given its parents in pattern p,
#
#     z_state ~ N(weights' z_parents, variance).
#
# `system` is the factor of the parents' correlation. The two slopes are those
# of the pattern's correlation in the length scales. An unsolvable pattern gets
# variance 1 and is reported.
@kernel _pattern_conditional(geometry, p, spatial, temporal, sweep_correlation, field_system) = begin
    K = _pattern_correlation(geometry, p, spatial, temporal, sweep_correlation)
    solution = field_system(K.value[2:end, 2:end], K.value[2:end, 1])
    solved = solution.pivot == 1 && solution.variance > 0 && isfinite(solution.variance)
    weights = solution.weights
    variance = solved ? solution.variance : one(solution.variance)
    system = solution.factor
    spatial_slope = K.spatial_slope
    temporal_slope = K.temporal_slope
    return weights, variance, system, solved, spatial_slope, temporal_slope
end

# The entry of a pattern number past the last pattern. Such numbers pad the
# list of patterns of a batch. One list holds both kinds of entry, so the
# results have the names and the order of those of `_pattern_conditional`.
@kernel _no_conditional(points) = begin
    weights = zeros(points - 1)
    variance = 1.0
    system = Matrix(1.0I, points - 1, points - 1)
    solved = true
    spatial_slope = zeros(points, points)
    temporal_slope = zeros(points, points)
end

# The factor of the channel correlation with its Jacobian in the sampled
# segment: one row per entry of the factor, column by column, and one column
# per coordinate. Bound as `field_lkj_jacobian` where a method is built.
_field_factor_jacobian(field_lkj) =
    ad_value_and_jacobian_kernel(field_lkj, AutoEnzyme(); active=:segment, want=:result)

# z = L⁻¹ x at every state, by forward substitution over the channels.
@kernel _whitened(L, x, field_residual) = begin
    z = zero(x)
    for c in axes(L, 1)
        row = x[c, :]
        for k in 1:c-1
            row = [field_residual(row[j], L[c, k], z[k, j], true) for j in eachindex(row)]
        end
        z[c, :] = row ./ L[c, c]
    end
    return z
end

# g = L⁻ᵀ s at every state, by back substitution: the gradient in x of a
# function whose gradient in z is s.
@kernel _unwhitened(L, s, field_residual) = begin
    g = zero(s)
    for c in reverse(axes(L, 1))
        row = s[c, :]
        for k in c+1:size(L, 1)
            row = [field_residual(row[j], L[k, c], g[k, j], true) for j in eachindex(row)]
        end
        g[c, :] = row ./ L[c, c]
    end
    return g
end

# One conditional at the whitened states z: the state `state` given the states
# `parent`, of which `used` are present. Per channel: the residual of the
# state given its parents, its square if the owner owns the state, its score,
# and the cotangent of each parent's value. Summed over the channels: the
# square and the cotangents of the weights.
@kernel _conditional_term(z, state, parent, used, conditional, active, owned,
        field_residual, field_score, field_parent) = begin
    channels, parents = axes(z, 1), eachindex(parent)
    b, F = conditional.weights, conditional.variance
    residual = z[:, state]
    for a in parents
        residual = [field_residual(residual[c], b[a], z[c, parent[a]], used[a]) for c in channels]
    end
    scored = [field_score(residual[c], F, active, owned) for c in channels]
    score = [entry.score for entry in scored]
    sent = [field_parent(b[a], score[c], residual[c], z[c, parent[a]], used[a], owned)
            for c in channels, a in parents]
    squares = [entry.square for entry in scored]
    weight_bars = [entry.weight_bar for entry in sent]
    square = sum(squares)
    parent_bar = [entry.parent_bar for entry in sent]
    weight_bar = vec(sum(weight_bars; dims=1))
    return square, score, parent_bar, weight_bar
end

# The summed conditionals of one pattern: their density, and its slopes in the
# two length scales, pulled back through the solve of the pattern.
@kernel _pattern_density(conditional, square, owned_channels, weight_bar,
        field_density, field_solve, field_cross_bar, field_matrix_bar) = begin
    b, F = conditional.weights, conditional.variance
    (; density, variance_bar) = field_density(square, owned_channels, F)
    w = field_solve(conditional.system, weight_bar)
    cross = [field_cross_bar(w[a], F, variance_bar, b[a]) for a in eachindex(b)]
    matrix = [field_matrix_bar(w[a], F, variance_bar, b[a], b[c]) for a in eachindex(b), c in eachindex(b)]
    Ks, Kt = conditional.spatial_slope, conditional.temporal_slope
    spatial = dot(cross, Ks[1, 2:end]) + sum(matrix .* Ks[2:end, 2:end])
    temporal = dot(cross, Kt[1, 2:end]) + sum(matrix .* Kt[2:end, 2:end])
end

# The conditionals of a plan, summed by pattern and then evaluated per pattern:
# their density and its slopes in the two length scales. Conditional r has
# pattern `pattern[r]` of `conditionals`.
@kernel _pattern_densities(conditionals, pattern, owned, square, weight_bar, channels,
        field_density, field_solve, field_cross_bar, field_matrix_bar) = begin
    n = length(conditionals)
    owned_channels, total_square, total_weight_bar = zeros(Int, n), zeros(n), zeros(size(weight_bar, 1), n)
    # The passes only add, so they may run together once adding at repeated indices is one operation.
    for r in eachindex(pattern)
        k = pattern[r]
        owned_channels[k] += channels * owned[r]
        total_square[k] += square[r]
        total_weight_bar[:, k] += weight_bar[:, r]
    end
    each = [_pattern_density(conditionals[k], total_square[k], owned_channels[k], total_weight_bar[:, k],
        field_density, field_solve, field_cross_bar, field_matrix_bar) for k in 1:n]
    densities = [entry.density for entry in each]
    spatial_slopes = [entry.spatial for entry in each]
    temporal_slopes = [entry.temporal for entry in each]
    density = sum(densities)
    spatial = sum(spatial_slopes)
    temporal = sum(temporal_slopes)
end

# The gradient in z of the selected conditionals of a plan. A conditional adds
# minus its score at its state, then a cotangent at each of its parents.
@kernel _score_sum(plan, score, parent_bar, selected) = begin
    total = zeros(size(score, 1), length(plan.owner))
    # The passes of both loops only add, so they may run together once adding at repeated indices is one operation.
    for r in eachindex(selected)
        selected[r] || continue
        total[:, plan.state[r]] -= score[:, r]
    end
    for r in eachindex(selected), a in axes(plan.parent, 1)
        selected[r] && plan.parent_mask[a, r] || continue
        total[:, plan.parent[a, r]] += parent_bar[:, a, r]
    end
    return total
end

# The cotangent of the lower triangle of L, from the gradient in x of the
# owner's conditionals and with the normalizer's share on the diagonal.
@kernel _factor_cotangent(L, z, x_gradient, owned, field_channel_bar) = begin
    channels = axes(L, 1)
    products = zero(L)
    for j in axes(z, 2)
        products = [field_channel_bar(products[c, k], x_gradient[c, j], z[k, j]) for c in channels, k in channels]
    end
    return tril(products) - Diagonal(owned ./ diag(L))
end

@kernel _packed_field(field) = begin
    channels = length(field.channels)
    points = size(field.geometry.active, 1)      # a state and its parents

    # What a step reads of the field at the global draw: the slopes of both
    # length scales, the factor L with its Jacobian in the sampled coordinates,
    # and the conditional of each pattern of the batch. The list of patterns is
    # sorted.
    law_at(; globals, patterns) = begin
        spatial = _field_length_scale(field.spatial, globals, field_length)
        temporal = _field_length_scale(field.temporal, globals, field_length)
        factor, jacobian = field.known, nothing
        if isnothing(field.known)
            factor, jacobian = field_lkj_jacobian(globals[field.places], field.channels)
        end
        conditionals = [p <= size(field.geometry.active, 2) ?
            _pattern_conditional(field.geometry, p, spatial.value, temporal.value, sweep_correlation, field_system) :
            _no_conditional(points) for p in patterns]
        valid = all(entry.solved for entry in conditionals) && isfinite(spatial.value) && spatial.value > 0 &&
            isfinite(temporal.value) && temporal.value > 0
        return (; patterns, factor, jacobian, spatial_slope=spatial.slope, temporal_slope=temporal.slope,
            conditionals, valid)
    end

    # The conditionals of `plan`, the plan of `owner`, at the owner's `point`.
    # Returns the value of the owner's own conditionals. Adds their gradient in
    # the global coordinates to `gradient.globals`, and the gradient of the
    # whole density in the owner's own states to `gradient.point`.
    add_term!(gradient; law, plan, owner, globals, point, readers) = begin
        L = law.factor
        # A state's value comes from the global draw, from the owner's point, or
        # from this step's draw of the station that owns it.
        x = [plan.owner[j] == 0 ? globals[plan.slot[c, j]] :
             plan.owner[j] == owner ? point[plan.slot[c, j]] :
             readers.values[readers.offset[plan.owner[j]] + plan.slot[c, j]]
             for c in 1:channels, j in eachindex(plan.owner)]
        z = _whitened(L, x, field_residual)

        conditionals = law.conditionals[[searchsortedfirst(law.patterns, p) for p in plan.patterns]]
        terms = [_conditional_term(z, plan.state[r], plan.parent[:, r], plan.parent_mask[:, r],
            conditionals[plan.pattern[r]], plan.active[r], plan.owned[r], field_residual, field_score, field_parent)
            for r in eachindex(plan.state)]
        square = [term.square for term in terms]
        score = stack(term.score for term in terms)
        parent_bar = stack(term.parent_bar for term in terms)
        weight_bar = stack(term.weight_bar for term in terms)

        own = _pattern_densities(conditionals, plan.pattern, plan.owned, square, weight_bar, channels,
            field_density, field_solve, field_cross_bar, field_matrix_bar)
        owned = sum(plan.owned)
        value = own.density + field_normalizer(owned, channels, sum(log.(diag(L))))

        # Back to x: the owner's conditionals, and all conditionals of the plan.
        own_scores = _score_sum(plan, score, parent_bar, plan.owned)
        other_scores = _score_sum(plan, score, parent_bar, plan.active .& .!plan.owned)
        own_gradient = _unwhitened(L, own_scores, field_residual)
        whole_gradient = _unwhitened(L, own_scores .+ other_scores, field_residual)
        factor_bar = _factor_cotangent(L, z, own_gradient, owned, field_channel_bar)

        # The passes only add, so they may run together once adding at repeated indices is one operation.
        for c in 1:channels, j in eachindex(plan.owner)
            plan.state_mask[j] || continue
            if plan.owner[j] == 0
                gradient.globals[plan.slot[c, j]] += own_gradient[c, j]
            elseif plan.owner[j] == owner
                gradient.point[plan.slot[c, j]] += whole_gradient[c, j]
            end
        end
        if field.spatial.place > 0
            gradient.globals[field.spatial.place] += own.spatial * law.spatial_slope
        end
        if field.temporal.place > 0
            gradient.globals[field.temporal.place] += own.temporal * law.temporal_slope
        end
        if !isnothing(law.jacobian)
            gradient.globals[field.places] += field_law_gradient(law.jacobian, factor_bar)
        end
        return value
    end
end

# One draw of every station whose states a batch's conditionals read. The draw
# of the station that the model calls `owner`, of d coordinates, is
# `values[offset[owner]+1:offset[owner]+d]`. A bucket holds stations with
# points of one layout. `bucket.owners` says what the model calls each.
@kernel _field_readers(offset, values) = begin
    # The stations `index` of one bucket, drawn with `noise[:, t]` and written
    # after `start`. An index of 0 pads the list. A bucket's stations share
    # the shape of their factor: a root, or a log scale with a loading. Returns
    # the largest owner among the drawn stations whose factor is too narrow to
    # step, or 0.
    draw!(; bucket, stations, coupling, index, noise, epsilon, eta, start) = begin
        d = size(stations.mean, 1)
        narrow = 0
        for t in eachindex(index)
            i = index[t]
            i > 0 || continue
            mean = stations.mean[:, i]
            if !isnothing(coupling)
                rows = bucket.rows[:, i]
                zeta = coupling_noise(epsilon, bucket.columns[:, i], eta)
                mean[rows] = coupled_mean(mean[rows], coupling.loading[:, :, i], zeta)
            end
            if isnothing(stations.root)
                log_scale, loading = stations.log_scale[:, i], stations.loading[:, :, i]
                shift = structured_offset(log_scale, loading, noise[1:d, t], noise[d+1:end, t])
                if narrow_geometry(log_scale, loading)
                    narrow = max(narrow, bucket.owners[i])
                end
            else
                shift = unit_offset(stations.root[:, :, i], noise[:, t])
            end
            before = start + (t - 1) * d
            offset[bucket.owners[i]] = before
            values[before+1:before+d] = field_reader(mean, shift)
        end
        return narrow
    end
end

# One draw of every reader of a step, bucket after bucket. Returns the largest
# owner among the drawn stations whose factor is too narrow to step, or 0.
@kernel draw_readers!(readers; buckets, stations, couplings, draws, epsilon, eta) = begin
    narrow, start = 0, 0
    for (bucket, station, coupling, draw) in zip(buckets, stations, couplings, draws)
        drawn = draw!(readers; bucket, stations=station, coupling, index=draw.index, noise=draw.noise, epsilon, eta, start)
        narrow = max(narrow, drawn)
        start += length(draw.index) * size(station.mean, 1)
    end
    return narrow
end

# Before any term of a step: one draw of every reader, and the law of every
# field at the global draw. `valid` is false when a law cannot be evaluated.
@kernel prepare_packed_fields!(readers, fields; buckets, stations, couplings, draws, patterns, globals, epsilon, eta) = begin
    narrow = draw_readers!(readers; buckets, stations, couplings, draws, epsilon, eta)
    laws = map((field, list) -> law_at(field; globals, patterns=list), fields, patterns)
    return (; laws, valid=all(law.valid for law in laws), narrow)
end

# The terms of one owner in every field: their value, with their gradients
# added to `gradient`. An owner without conditionals in a field has no plan.
@kernel add_packed_fields!(gradient, fields; laws, plans, owner, globals, point, readers) = begin
    value = zero(eltype(globals))
    for (field, law, plan) in zip(fields, laws, plans)
        isnothing(plan) && continue
        value += add_term!(field, gradient; law, plan, owner, globals, point, readers)
    end
    return value
end
