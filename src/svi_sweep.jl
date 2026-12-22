# Learned centering of a Gaussian field.
#
# A station holds a raw coordinate u_k for each field coordinate k it owns. The
# field value follows from the raw coordinates of k and of its parents,
#
#     y_k = D_k u_k + H_k Σ_a w_ka D_p(a) u_p(a),    D, H = sweep_map(c_k, log sd_k),
#
# where the row w_k of weights and the scale sd_k are the conditional of k given
# its parents, and the control c_k in (0, 1) says how far k is centered. A row
# depends on the field's hyperparameters, with Jacobian J. A step solves the
# rows of the coordinates its batch reads, maps the raw coordinates, evaluates
# the model at the mapped values and pulls the gradient back through the map.
#
# A section is one field restricted to the coordinates of one batch. Parents
# index the rows of the section, slots a station's point, positions the joint
# point of all coordinates and cells a station's control logits. Indices start
# at 1 and 0 means none. `sweep_*`, `field_*`, `centering_control` and
# `carried_shift` are BRM's kernels.

# The row of channel c of a pattern: its weights on the parents and, last, its
# scale. An unsolvable pattern is solved with variance 1 and reported.
@kernel _conditional_row(correlation, factor, count, c, field_system, sweep_row) = begin
    b, F, A, pivot = field_system(correlation[2:end, 2:end], correlation[2:end, 1])
    valid = pivot == 1 && F > 0 && isfinite(F)
    values = sweep_row(b, valid ? F : one(F), count, factor, c)
    result = (; values, valid)
end

# The slope of a row along a direction of the correlation and of the factor,
# and the slope of the factor along a direction of its segment.
_conditional_row_tangent(conditional_row) =
    ad_value_and_pushforward_kernel(conditional_row, AutoEnzyme(); active=(:correlation, :factor), want=:values)
_field_factor_tangent(field_lkj) =
    ad_value_and_pushforward_kernel(field_lkj, AutoEnzyme(); active=:segment, want=:result)

# One field. `section` is the field at the coordinates of the current batch.
@kernel _field_sweep(field, section, authored,
        field_length, field_lkj, field_lkj_tangent, conditional_row, conditional_row_tangent, sweep_correlation,
        sweep_logsd, sweep_map, sweep_location, sweep_value, sweep_parent, sweep_hyper, sweep_control,
        sweep_prior, sweep_prior_gradient, sweep_slope, centering_control, carried_shift) = begin
    points = size(field.geometry.active, 2)
    hyper = eachindex(field.hyper)

    # The rows of the coordinates `plan.ids`, with their slopes in the field's
    # hyperparameters. Coordinates with the same pattern and channel share a
    # row, which is solved once, at `plan.row`. A full row has slopes in all of
    # its entries, a scale-only row in its scale.
    rows!(; plan, globals) = begin
        rows, entries = eachindex(plan.ids), size(plan.parent, 1) + 1
        if !isnothing(field.values)
            return field.values[:, field.pattern[plan.ids]], zeros(entries, 0, length(rows)), true
        end
        x = globals[field.hyper]
        spatial, spatial_slope = _field_length_scale(field.spatial, x, field_length)
        temporal, temporal_slope = _field_length_scale(field.temporal, x, field_length)
        values, J = zeros(entries, length(rows)), zeros(entries, length(hyper), length(rows))
        solved = trues(length(rows))
        for r in rows
            plan.active[r] && plan.row[r] == r || continue
            p = field.pattern[plan.ids[r]]
            pairs = [_point_correlation(field.geometry.east[p, :], field.geometry.north[p, :], field.geometry.lag[p, :],
                field.geometry.active[p, :], i, j, spatial, temporal, sweep_correlation) for i in 1:points, j in 1:points]
            K = [pair.value for pair in pairs]
            Ks = [pair.spatial_slope for pair in pairs]
            Kt = [pair.temporal_slope for pair in pairs]
            L = isnothing(field.known) ? field_lkj(x[field.places], field.channels) : field.known
            row = conditional_row(K, L, field.count[p], field.c[p])
            solved[r] = row.valid
            if plan.full[r] || plan.scale_only[r]
                for u in hyper
                    # The unit direction u of the hyperparameters, in the
                    # correlation and in the factor.
                    dK = Ks .* (spatial_slope * (u == field.spatial.place)) .+
                         Kt .* (temporal_slope * (u == field.temporal.place))
                    dL = zero(L)
                    if isnothing(field.known)
                        _, dL = field_lkj_tangent(x[field.places], field.channels, (; segment=float.(field.places .== u)))
                    end
                    _, slope = conditional_row_tangent(K, L, field.count[p], field.c[p], (; correlation=dK, factor=dL))
                    J[:, u, r] = plan.full[r] ? slope : [zeros(entries - 1); slope[end]]
                end
            end
            logsd, partials = sweep_logsd(row.values[end], J[end, :, r])
            values[:, r] = [row.values[1:end-1]; logsd]
            J[end, :, r] = partials
        end
        valid = all(solved) && spatial > 0 && isfinite(spatial) && temporal > 0 && isfinite(temporal)
        return values[:, plan.row], J[:, :, plan.row], valid
    end

    # The section of a batch: its rows, the control and the map of each
    # coordinate, and its raw value where the focal station does not supply it.
    # `point` is the joint point of the step and `logits` the control logits of
    # all stations. A coordinate retained from an earlier window keeps its
    # saved raw value, shifted with the global coordinates it was fitted with.
    prepare!(; plan, globals, point, logits) = begin
        values, J, valid = rows!(; plan, globals)
        ids = plan.ids
        c = [field.control[i] > 0 ? centering_control(logits[field.control[i]]) : field.fixed[i] for i in ids]
        maps = [sweep_map(c[k], values[end, k]) for k in eachindex(ids)]
        raw = point[field.position[ids]]
        slopes = nothing
        if !isnothing(field.retained)
            kept = field.retained.index[ids]
            columns, weights, center = field.retained.columns, field.retained.weights, field.retained.center
            shift = [kept[k] > 0 && size(columns, 1) > 0 ? only(carried_shift(transpose(weights[:, kept[k]]),
                globals[columns[:, kept[k]]], center[:, kept[k]])) : zero(eltype(raw)) for k in eachindex(ids)]
            raw = [kept[k] > 0 ? plan.raw[k] + shift[k] : raw[k] for k in eachindex(ids)]
            slopes = (; kept, columns, weights)
        end
        D, H, logD = [m[1] for m in maps], [m[2] for m in maps], [m[3] for m in maps]
        section = (; plan, owner=field.owner[ids], slot=field.slot[ids], position=field.position[ids],
            cell=field.cell[ids], raw, c, D, H, logD, slopes, w=values[1:end-1, :], logsd=values[end, :], J)
        return valid
    end

    # The field values of the section's coordinates, with the raw coordinates
    # of station `focus` read from its `point`, and what the pull back reads.
    # The shared coordinates have focus 0 and no point.
    map!(; focus, point) = begin
        rows, parents = eachindex(section.raw), axes(section.plan.parent, 1)
        p, used = section.plan.parent, section.plan.mask
        raw = [focus > 0 && section.owner[k] == focus ? point[section.slot[k]] : section.raw[k] for k in rows]
        terms = [sweep_location(section.w[a, k], section.D[p[a, k]], raw[p[a, k]], used[a, k]) for a in parents, k in rows]
        location = vec(sum(terms; dims=1))
        y = [sweep_value(section.D[k], section.H[k], raw[k], location[k]) for k in rows]
        return y, raw, location
    end

    # The conditionals of `owner`'s coordinates at the field values y: their
    # sum, its gradient in y and, if asked for, in the hyperparameters.
    prior!(; y, owner, share) = begin
        rows, parents = eachindex(y), axes(section.plan.parent, 1)
        p, used = section.plan.parent, section.plan.mask
        mine = [section.plan.active[k] && section.owner[k] == owner for k in rows]
        at_parents = [used[a, k] ? y[p[a, k]] : zero(eltype(y)) for a in parents, k in rows]
        mean = vec(sum(section.w .* at_parents; dims=1))
        terms = [sweep_prior(y[k], mean[k], section.logsd[k], mine[k]) for k in rows]
        density, score, scale = [t[1] for t in terms], [t[2] for t in terms], [t[3] for t in terms]
        # A row sends its score to each of its parents.
        y_gradient = -score
        for k in rows, a in parents
            used[a, k] || continue
            y_gradient[p[a, k]] += section.w[a, k] * score[k]
        end
        hyper_gradient = zeros(length(hyper))
        if share
            for u in hyper
                mean_slope = vec(sum(section.J[1:end-1, u, :] .* at_parents; dims=1))
                hyper_gradient[u] = sum(sweep_prior_gradient(score[k], mean_slope[k], scale[k], section.J[end, u, k])
                    for k in rows)
            end
        end
        return sum(density), y_gradient, hyper_gradient
    end

    # Pulls a gradient in the field values back through the map: to the point
    # and the control logits of station `focus` and, if `share`, to the global
    # coordinates, the retained columns and the hyperparameters. The three
    # parts of `gradient` are `point`, `logits` and `globals`.
    pull_back!(gradient; y_gradient, raw, location, focus, share) = begin
        rows, parents = eachindex(raw), axes(section.plan.parent, 1)
        p, used, active = section.plan.parent, section.plan.mask, section.plan.active
        c, D, H = section.c, section.D, section.H
        mapped = [section.cell[k] > 0 || section.slot[k] == 0 for k in rows]
        mine = [active[k] && section.owner[k] == focus && focus > 0 for k in rows]
        # What a row reads of each parent and what it sends back to it.
        sent = [sweep_parent(y_gradient[k], H[k], section.w[a, k], D[p[a, k]], raw[p[a, k]], section.logsd[p[a, k]],
            used[a, k] && mapped[k]) for a in parents, k in rows]
        scaled, weighted = [t[1] for t in sent], [t[2] for t in sent]
        to_raw, to_control = [t[3] for t in sent], [t[4] for t in sent]
        # The Jacobian of an authored map counts once, in the focal term.
        counted = [float(mine[k] && authored && share) for k in rows]
        controls = [sweep_control(y_gradient[k], raw[k], location[k], c[k], D[k], section.logsd[k], counted[k])
                    for k in rows]
        control, scale_bar = [t[1] for t in controls], [t[2] for t in controls]

        raw_gradient = D .* y_gradient
        for k in rows, a in parents
            raw_gradient[p[a, k]] += to_raw[a, k]
        end
        for k in rows
            mine[k] || continue
            gradient.point[section.slot[k]] += raw_gradient[k]
        end
        if authored
            for k in rows, a in parents
                control[p[a, k]] += to_control[a, k]
            end
            for k in rows
                mine[k] && mapped[k] || continue
                gradient.logits[section.cell[k]] += control[k] * c[k] * (1 - c[k])
            end
        end
        share || return nothing

        for k in rows
            active[k] && section.owner[k] == 0 && section.slot[k] > 0 || continue
            gradient.globals[section.slot[k]] += raw_gradient[k]
        end
        if !isnothing(section.slopes)
            kept, columns, weights = section.slopes.kept, section.slopes.columns, section.slopes.weights
            for k in rows, m in axes(columns, 1)
                kept[k] > 0 || continue
                gradient.globals[columns[m, kept[k]]] += sweep_slope(weights[m, kept[k]], raw_gradient[k], active[k])
            end
        end
        for u in hyper
            through_rows = [sweep_hyper(y_gradient[k], H[k], scaled[a, k], section.J[a, u, k], weighted[a, k],
                c[p[a, k]], section.J[end, u, p[a, k]], true) for a in parents, k in rows]
            through_scale = sum((mapped[k] ? scale_bar[k] : zero(eltype(raw))) * section.J[end, u, k] for k in rows)
            gradient.globals[field.hyper[u]] += sum(through_rows) + through_scale
        end
        return nothing
    end
end

# The joint point of a step: the global draw at the global coordinates, and one
# centered draw of every reader station at its coordinates. Field coordinates
# stay raw. `transform` is the centering of a station's point.
@kernel _sweep_point(point, transform) = begin
    start!(; base, coordinates, globals) = begin
        point = copy(base)
        point[coordinates] = globals
    end

    # The stations `index` of one bucket, whose draws start after `offset` in
    # `values`. An index of 0 pads the list.
    read!(; bucket, index, readers, globals, logits) = begin
        d = size(bucket.coordinates, 1)
        for t in eachindex(index)
            i = index[t]
            i > 0 || continue
            before = readers.offset[bucket.labels[i]]
            centered, _ = transform(globals, i, readers.values[before+1:before+d], logits[:, i])
            point[bucket.coordinates[:, i]] = centered
        end
    end
end

# The joint point with the mapped values of every field at the coordinates
# that stations own. Shared coordinates are part of the global draw and keep it.
function _with_field_values(point, sections, mapped)
    placed = copy(point)
    for (section, y) in zip(sections, mapped), k in eachindex(y)
        section.plan.active[k] && section.owner[k] > 0 || continue
        placed[section.position[k]] = y[k]
    end
    placed
end

# The model's likelihood of station `owner` at the mapped values of every field.
@kernel _mapped_likelihood(point, sections, mapped, owner, likelihood) = begin
    result = likelihood(_with_field_values(point, sections, mapped), owner)
end

# The gradients of the two densities of a station term: a station's own density
# in its point, the globals, its control logits and the mapped field values, and
# another station's likelihood in the mapped field values.
_unit_density_slope(unit_density) = ad_value_and_gradient_kernel(unit_density, AutoEnzyme();
    active=(:point, :globals, :logits, :mapped), want=:density)
_mapped_likelihood_slope(mapped_likelihood) =
    ad_value_and_gradient_kernel(mapped_likelihood, AutoEnzyme(); active=:mapped, want=:result)

# The conditionals of the shared coordinates of every field. Returns their
# value and adds their gradient to `gradient.globals`.
@kernel shared_sweep_term!(gradient, sweeps; authored) = begin
    value = zero(eltype(gradient.globals))
    authored || return value
    for sweep in sweeps
        y, raw, location = map!(sweep; focus=0, point=nothing)
        density, y_gradient, hyper_gradient = prior!(sweep; y, owner=0, share=true)
        value += density
        gradient.globals[sweep.field.hyper] += hyper_gradient
        pull_back!(sweep, gradient; y_gradient, raw, location, focus=0, share=true)
    end
    return value
end

# The term of one station at one design point. The focal part gives the value
# and the gradient in the station's point, the globals and its control logits.
# Each neighbour that a field ties to the station adds its likelihood, and its
# conditionals if the model authors them, to `neighbour`, and their gradient to
# the station's point and control logits.
@kernel station_sweep_term!(sweeps; globals, point, label, focus, logits, visits, authored,
        unit_density_slope, mapped_likelihood_slope, sweep_objective) = begin
    maps = [map!(sweep; focus, point) for sweep in sweeps]
    mapped = [m[1] for m in maps]
    value, gradient = unit_density_slope(globals, point, label, logits, mapped)
    for (sweep, (y, raw, location), y_gradient) in zip(sweeps, maps, gradient.mapped)
        if authored
            density, prior_gradient, hyper_gradient = prior!(sweep; y, owner=focus, share=true)
            section = sweep.section
            mine = [section.plan.active[k] && section.owner[k] == focus for k in eachindex(y)]
            value += density + sum(mine[k] ? section.logD[k] : zero(value) for k in eachindex(y))
            gradient.globals[sweep.field.hyper] += hyper_gradient
            y_gradient = y_gradient .+ prior_gradient
        end
        pull_back!(sweep, gradient; y_gradient, raw, location, focus, share=true)
    end

    neighbour = zero(value)
    for t in eachindex(visits.owner)
        owner, weight = visits.owner[t], visits.weight[t]
        visits.active[t] && owner != focus || continue
        density, slope = zero(value), (; mapped=[zero(y) for y in mapped])
        if owner > 0
            density, slope = mapped_likelihood_slope(mapped, owner)
        end
        for (sweep, (y, raw, location), y_gradient) in zip(sweeps, maps, slope.mapped)
            if authored
                conditionals, prior_gradient, _ = prior!(sweep; y, owner, share=false)
                density += conditionals
                y_gradient = y_gradient .+ prior_gradient
            end
            pull_back!(sweep, gradient; y_gradient=weight .* y_gradient, raw, location, focus, share=false)
        end
        _, weighted = sweep_objective(density, weight, false, visits.active[t])
        neighbour += weighted
    end
    return value, gradient, neighbour
end
