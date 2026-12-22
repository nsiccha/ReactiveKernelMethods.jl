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
# Indices start at 1 and 0 means none. `field_*`, `sweep_correlation`,
# `unit_offset`, `structured_offset`, `coupling_noise`, `coupled_mean` and
# `narrow_geometry` are BRM's kernels.

# A length scale at the global draw, with its slope in its coordinate.
@kernel _field_length_scale(scale, globals, field_length) = begin
    sampled = scale.place > 0
    coordinate = sampled ? globals[scale.place] : zero(eltype(globals))
    result = field_length(scale.known, scale.floor, coordinate, sampled)
end

# The correlation of points i and j of a pattern, with its slopes in the two
# length scales.
@kernel _point_correlation(east, north, lag, active, i, j, spatial, temporal, sweep_correlation) = begin
    value, spatial_slope, temporal_slope = sweep_correlation(east, north, lag, active, i, j, spatial, temporal)
    result = (; value, spatial_slope, temporal_slope)
end

# The factor of the channel correlation with its Jacobian in the sampled
# segment: one row per entry of the factor, one column per coordinate.
_field_factor_jacobian(field_lkj) =
    ad_value_and_jacobian_kernel(field_lkj, AutoEnzyme(); active=:segment, want=:result)

# One field.
@kernel _packed_field(field,
        field_length, field_lkj_jacobian, field_law_gradient, sweep_correlation, field_system, field_solve,
        field_residual, field_score, field_parent, field_density, field_normalizer,
        field_cross_bar, field_matrix_bar, field_channel_bar) = begin
    channels = length(field.channels)
    points = size(field.geometry.active, 2)      # a state and its parents

    # What a step reads of the field at the global draw: both length scales,
    # the factor L with its Jacobian in the sampled coordinates, and for each
    # pattern of the batch the conditional of a state given its parents. The
    # list of patterns is sorted, and padded with numbers past the last one.
    law!(; globals, patterns) = begin
        spatial, spatial_slope = _field_length_scale(field.spatial, globals, field_length)
        temporal, temporal_slope = _field_length_scale(field.temporal, globals, field_length)
        if isnothing(field.known)
            factor, jacobian = field_lkj_jacobian(globals[field.places], field.channels)
        else
            factor, jacobian = field.known, nothing
        end

        n = length(patterns)
        weights, variance, system = zeros(points - 1, n), ones(n), zeros(points - 1, points - 1, n)
        spatial_slopes, temporal_slopes = zeros(points, points, n), zeros(points, points, n)
        solved = trues(n)
        for k in eachindex(patterns)
            p = patterns[k]
            p <= size(field.geometry.active, 1) || continue
            # The points of pattern p, the state first.
            entries = [_point_correlation(field.geometry.east[p, :], field.geometry.north[p, :], field.geometry.lag[p, :],
                field.geometry.active[p, :], i, j, spatial, temporal, sweep_correlation) for i in 1:points, j in 1:points]
            K = [entry.value for entry in entries]
            b, F, A, pivot = field_system(K[2:end, 2:end], K[2:end, 1])
            solved[k] = pivot == 1 && F > 0 && isfinite(F)
            weights[:, k] = b
            variance[k] = solved[k] ? F : one(F)
            system[:, :, k] = A
            spatial_slopes[:, :, k] = [entry.spatial_slope for entry in entries]
            temporal_slopes[:, :, k] = [entry.temporal_slope for entry in entries]
        end
        valid = all(solved) && isfinite(spatial) && spatial > 0 && isfinite(temporal) && temporal > 0
        law = (; patterns, factor, jacobian, spatial_slope, temporal_slope, weights, variance, system,
            spatial_slopes, temporal_slopes)
        return law, valid
    end

    # The conditionals of `plan`, the plan of `owner`, at the owner's `point`.
    # Returns the value of the owner's own conditionals. Adds their gradient in
    # the global coordinates to `gradient.globals`, and the gradient of the
    # whole density in the owner's own states to `gradient.point`.
    add_term!(gradient; law, plan, owner, globals, point, readers) = begin
        L = law.factor
        states, terms, parents = eachindex(plan.owner), eachindex(plan.state), axes(plan.parent, 1)

        # A state's value comes from the global draw, from the owner's point, or
        # from this step's draw of the station it belongs to.
        x = [plan.owner[j] == 0 ? globals[plan.slot[c, j]] :
             plan.owner[j] == owner ? point[plan.slot[c, j]] :
             readers.values[readers.offset[plan.owner[j]] + plan.slot[c, j]] for c in 1:channels, j in states]

        # z = L⁻¹ x, by forward substitution over the channels.
        z = zeros(channels, length(states))
        for c in 1:channels
            row = x[c, :]
            for k in 1:c-1
                row = [field_residual(row[j], L[c, k], z[k, j], true) for j in states]
            end
            z[c, :] = row ./ L[c, c]
        end

        # Each conditional, per channel: the residual of its state given its
        # parents, its square if the owner owns the state, its score, and the
        # cotangents of the parents' values and of the weights.
        at = [searchsortedfirst(law.patterns, p) for p in plan.patterns]
        squares, score = zeros(channels, length(terms)), zeros(channels, length(terms))
        parent_bar = zeros(channels, length(parents), length(terms))
        weight_bars = zeros(channels, length(parents), length(terms))
        for r in terms
            b, F = law.weights[:, at[plan.pattern[r]]], law.variance[at[plan.pattern[r]]]
            residual = z[:, plan.state[r]]
            for a in parents
                residual = [field_residual(residual[c], b[a], z[c, plan.parent[a, r]], plan.parent_mask[a, r])
                            for c in 1:channels]
            end
            scored = [field_score(residual[c], F, plan.active[r], plan.owned[r]) for c in 1:channels]
            squares[:, r] = first.(scored)
            score[:, r] = last.(scored)
            for a in parents
                sent = [field_parent(b[a], score[c, r], residual[c], z[c, plan.parent[a, r]], plan.parent_mask[a, r],
                    plan.owned[r]) for c in 1:channels]
                parent_bar[:, a, r] = first.(sent)
                weight_bars[:, a, r] = last.(sent)
            end
        end
        square = vec(sum(squares; dims=1))
        weight_bar = dropdims(sum(weight_bars; dims=1); dims=1)

        # The gradient in z of the owner's conditionals (`own`) and of the
        # others it is a parent of (`other`). A conditional adds minus its
        # score at its state, then a cotangent at each of its parents.
        own, other = zeros(channels, length(states)), zeros(channels, length(states))
        for r in terms
            plan.active[r] || continue
            if plan.owned[r]
                own[:, plan.state[r]] -= score[:, r]
            else
                other[:, plan.state[r]] -= score[:, r]
            end
        end
        for r in terms, a in parents
            plan.active[r] || continue
            if plan.owned[r]
                own[:, plan.parent[a, r]] += parent_bar[:, a, r]
            else
                other[:, plan.parent[a, r]] += parent_bar[:, a, r]
            end
        end

        # Sums over the conditionals of each pattern, then one density per
        # pattern and its pull back to the two length scales.
        owned_channels, total_square = zeros(Int, length(at)), zeros(length(at))
        total_weight_bar = zeros(length(parents), length(at))
        for r in terms
            k = plan.pattern[r]
            owned_channels[k] += channels * plan.owned[r]
            total_square[k] += square[r]
            total_weight_bar[:, k] += weight_bar[:, r]
        end
        density, spatial_bar, temporal_bar = zeros(length(at)), zeros(length(at)), zeros(length(at))
        for k in eachindex(at)
            b, F = law.weights[:, at[k]], law.variance[at[k]]
            density[k], variance_bar = field_density(total_square[k], owned_channels[k], F)
            w = field_solve(law.system[:, :, at[k]], total_weight_bar[:, k])
            cross = [field_cross_bar(w[a], F, variance_bar, b[a]) for a in parents]
            matrix = [field_matrix_bar(w[a], F, variance_bar, b[a], b[c]) for a in parents, c in parents]
            Ks, Kt = law.spatial_slopes[:, :, at[k]], law.temporal_slopes[:, :, at[k]]
            spatial_bar[k] = dot(cross, Ks[1, 2:end]) + sum(matrix .* Ks[2:end, 2:end])
            temporal_bar[k] = dot(cross, Kt[1, 2:end]) + sum(matrix .* Kt[2:end, 2:end])
        end
        owned = sum(plan.owned)
        value = sum(density) + field_normalizer(owned, channels, sum(log.(diag(L))))

        # Back to x = L z: L⁻ᵀ of both gradients, by back substitution.
        own_gradient, whole = zeros(channels, length(states)), zeros(channels, length(states))
        for c in channels:-1:1
            g, h = own[c, :], own[c, :] .+ other[c, :]
            for k in c+1:channels
                g = [field_residual(g[j], L[k, c], own_gradient[k, j], true) for j in states]
                h = [field_residual(h[j], L[k, c], whole[k, j], true) for j in states]
            end
            own_gradient[c, :] = g ./ L[c, c]
            whole[c, :] = h ./ L[c, c]
        end

        # The cotangent of the lower triangle of L, with the normalizer's share
        # on its diagonal.
        factor_bar = zeros(channels, channels)
        for j in states
            factor_bar = [field_channel_bar(factor_bar[c, k], own_gradient[c, j], z[k, j])
                          for c in 1:channels, k in 1:channels]
        end
        factor_bar = tril(factor_bar) - Diagonal(owned ./ diag(L))

        for j in states, c in 1:channels
            plan.state_mask[j] || continue
            if plan.owner[j] == 0
                gradient.globals[plan.slot[c, j]] += own_gradient[c, j]
            elseif plan.owner[j] == owner
                gradient.point[plan.slot[c, j]] += whole[c, j]
            end
        end
        if field.spatial.place > 0
            gradient.globals[field.spatial.place] += sum(spatial_bar) * law.spatial_slope
        end
        if field.temporal.place > 0
            gradient.globals[field.temporal.place] += sum(temporal_bar) * law.temporal_slope
        end
        if !isnothing(law.jacobian)
            gradient.globals[field.places] += field_law_gradient(law.jacobian, factor_bar)
        end
        return value
    end
end

# One draw of every station whose states a batch's conditionals read. A
# station's draw of d coordinates starts after `offset[label]` in `values`.
@kernel _field_readers(offset, values, structured, coupled,
        unit_offset, structured_offset, coupling_noise, coupled_mean, narrow_geometry, field_reader) = begin
    # The stations `index` of one bucket, which share a factor shape, drawn with
    # `noise[:, t]` at the positions after `start`. An index of 0 pads the list.
    # Returns the largest label of a drawn station whose factor is too narrow
    # to step, or 0.
    draw!(; bucket, stations, coupling, index, noise, epsilon, eta, start) = begin
        d = size(stations.mean, 1)
        narrow = 0
        for t in eachindex(index)
            i = index[t]
            i > 0 || continue
            mean = stations.mean[:, i]
            if coupled
                rows = bucket.rows[i, :]
                zeta = coupling_noise(epsilon, bucket.columns[i, :], eta)
                mean[rows] = coupled_mean(mean[rows], coupling.loading[:, :, i], zeta)
            end
            if structured
                log_scale, loading = stations.log_scale[:, i], stations.loading[:, :, i]
                shift = structured_offset(log_scale, loading, noise[1:d, t], noise[d+1:end, t])
                if narrow_geometry(log_scale, loading)
                    narrow = max(narrow, bucket.labels[i])
                end
            else
                shift = unit_offset(stations.root[:, :, i], noise[:, t])
            end
            before = start + (t - 1) * d
            offset[bucket.labels[i]] = before
            values[before+1:before+d] = field_reader(mean, shift)
        end
        return narrow
    end
end

# Before any term of a step: one draw of every reader, and the law of every
# field at the global draw. `valid` is false when a law cannot be evaluated.
@kernel prepare_packed_fields!(fields, readers; buckets, stations, couplings, draws, patterns, globals, epsilon, eta) = begin
    narrow, start = 0, 0
    for (bucket, station, coupling, draw) in zip(buckets, stations, couplings, draws)
        drawn = draw!(readers; bucket, stations=station, coupling, index=draw.index, noise=draw.noise, epsilon, eta, start)
        narrow = max(narrow, drawn)
        start += length(draw.index) * size(station.mean, 1)
    end
    valid = true
    laws = ()
    for (field, list) in zip(fields, patterns)
        law, solved = law!(field; globals, patterns=list)
        laws = (laws..., law)
        valid &= solved
    end
    return laws, valid, narrow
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
