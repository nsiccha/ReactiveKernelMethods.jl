# Learned centering of a Gaussian field.
#
# A station holds a raw coordinate u_k for each field coordinate k it owns. The
# field value follows from the raw coordinates of k and of its parents,
#
#     y_k = D_k u_k + H_k Σ_a w_ka x_ka,       x_ka = D_p u_p for the parent p in slot a,
#     D_k = exp((1 - c_k) log sd_k),           H_k = 1 - c_k D_k,
#
# where the row w_k of weights and the scale sd_k are the conditional of k given
# its parents, and the control c_k in (0, 1) says how far k is centered. A row
# depends on the field's hyperparameters, with Jacobian J. A step solves the
# rows of the coordinates its batch reads, maps the raw coordinates, evaluates
# the model at the mapped values and pulls the gradient back through the map.
#
# A section is one field restricted to the coordinates of one batch. Parents
# index the rows of the section, slots a station's point, positions the joint
# point of all coordinates and cells a station's control logits. The joint
# point of a step holds the global draw and one draw of every station the batch
# reads. The conventions are those of `svi_fields.jl`. `sweep_*`, `field_*`,
# `centering_control` and `carried_shift` are BRM's kernels, called by name as
# that file says, and `length_scale` and `pattern_correlation` are its kernels
# with BRM's filled in. The model is called by name, and the names are bound
# where a method is built: `station_logdensity_slope(joint, owner)` gives a
# station's density with its slope in the joint point, and `model_values(joint)`
# the values that a centering reads. No derivative is built through them.
# `_station_centering` with its methods `centering_frame` and `recentered`
# belongs to `svi_centering.jl`, and `_stations` with its method `station_term`
# to `svi_station_terms.jl`.

# The row of channel c of a pattern, from the correlation of its points and the
# factor of the channel correlation: its weights on the parents and, last, its
# scale. An unsolvable pattern is solved with variance 1 and reported. A
# derivative goes through this kernel, so it is not a method of a state. It is
# built where a method is built, with BRM's `field_system` and `sweep_row`
# filled in, and bound as `conditional_row`.
_conditional_row(kernels) = _with_names(:(conditional_row(correlation, factor, count, c) = begin
        solution = field_system(correlation[2:end, 2:end], correlation[2:end, 1])
        valid = solution.pivot == 1 && solution.variance > 0 && isfinite(solution.variance)
        values = sweep_row(solution.weights, valid ? solution.variance : one(solution.variance), count, factor, c)
        return values, valid
    end), kernels[(:field_system, :sweep_row)]; have=(:correlation, :factor, :count, :c),
    want=(; values=:values, valid=:valid))

# The slope of a row along a direction of the correlation and of the factor,
# from the kernel that `_conditional_row` builds. It takes that kernel's
# inputs and then the direction. Bound as `conditional_row_tangent` where a
# method is built.
_conditional_row_tangent(conditional_row) =
    ad_value_and_pushforward_kernel(conditional_row.spec, AutoEnzyme(); active=(:correlation, :factor), want=:values)

# The slope of the factor of the channel correlation along a direction of its
# segment. Bound as `field_lkj_tangent` where a method is built.
_field_factor_tangent(field_lkj) =
    ad_value_and_pushforward_kernel(field_lkj, AutoEnzyme(); active=:segment, want=:result)

# One field. `section` is the field at the coordinates of the current batch.
# `field.authored` says whether the model authors the field's conditionals.
@kernel _field_sweep(field, section) = begin
    hyper = eachindex(field.hyper)

    # The slope of the factor of the channel correlation along hyperparameter
    # u, at the hyperparameters x. A known factor has none.
    factor_slope(; x, u) = begin
        isnothing(field.known) || return zero(field.known)
        _, slope = field_lkj_tangent(x[field.places], field.channels, float.(field.places .== u))
        return slope
    end

    # The slope of a row along one hyperparameter. The hyperparameter moves
    # the correlation K through the two length scales, by `spatial` and
    # `temporal`, and the factor L by `dL`. The slopes of K in the length
    # scales are BRM's own, which stay accurate where two points coincide.
    row_slope(; K, L, dL, spatial, temporal, count, c) = begin
        dK = K.spatial_slope .* spatial .+ K.temporal_slope .* temporal
        _, slope = conditional_row_tangent(K.value, L, count, c, (; correlation=dK, factor=dL))
        return slope
    end

    # The row of a coordinate with pattern p: its weights on the parents and,
    # last, the log of its scale, with their slopes in the field's
    # hyperparameters. `spatial` and `temporal` are the length scales, L is the
    # factor and `dL[u]` its slope along hyperparameter u. A full row has
    # slopes in all of its entries, a scale-only row in its scale and any other
    # row none.
    row_with_slopes(; p, spatial, temporal, L, dL, full, scale_only) = begin
        (; east, north, lag, active) = field.geometry
        K = pattern_correlation(east[:, p], north[:, p], lag[:, p], active[:, p], spatial.value, temporal.value)
        row = conditional_row(K.value, L, field.count[p], field.c[p])
        entries = eachindex(row.values)
        slope = zeros(length(entries), length(hyper))
        # A row without slopes takes no derivative.
        if full || scale_only
            along = [row_slope(; K, L, dL=dL[u], spatial=spatial.slope * (u == field.spatial.place),
                temporal=temporal.slope * (u == field.temporal.place), count=field.count[p], c=field.c[p])
                for u in hyper]
            slope = [full || e == last(entries) ? along[u][e] : zero(eltype(row.values)) for e in entries, u in hyper]
        end
        scale = sweep_logsd(row.values[end], slope[end, :])
        return (; values=[row.values[1:end-1]; scale.logsd], slopes=[slope[1:end-1, :]; transpose(scale.partials)],
            valid=row.valid)
    end

    # The rows of the coordinates `plan.ids`, with their slopes in the field's
    # hyperparameters, with the row as the last axis. Coordinates with the same
    # pattern and channel share a row, which is solved once, at `plan.row`.
    solved_rows(; plan, globals) = begin
        rows, entries = eachindex(plan.ids), size(plan.parent, 1) + 1
        if !isnothing(field.values)
            return (; values=field.values[:, field.pattern[plan.ids]], slopes=zeros(entries, 0, length(rows)),
                valid=true)
        end
        x = globals[field.hyper]
        spatial = length_scale(field.spatial.known, field.spatial.floor, field.spatial.place, x)
        temporal = length_scale(field.temporal.known, field.temporal.floor, field.temporal.place, x)
        L = isnothing(field.known) ? field_lkj(x[field.places], field.channels) : field.known
        dL = [factor_slope(; x, u) for u in hyper]
        values, slopes = zeros(entries, length(rows)), zeros(entries, length(hyper), length(rows))
        valid = spatial.value > 0 && isfinite(spatial.value) && temporal.value > 0 && isfinite(temporal.value)
        # One row after the other, in the order of the list. A row that pads
        # the list, or that shares the row of another coordinate, is skipped:
        # nothing is solved for it, and its entry stays 0 until the shared rows
        # are read below.
        for r in rows
            plan.active[r] && plan.row[r] == r || continue
            row = row_with_slopes(; p=field.pattern[plan.ids[r]], spatial, temporal, L, dL, full=plan.full[r],
                scale_only=plan.scale_only[r])
            values[:, r] = row.values
            slopes[:, :, r] = row.slopes
            valid &= row.valid
        end
        return (; values=values[:, plan.row], slopes=slopes[:, :, plan.row], valid)
    end

    # The raw value of a coordinate retained from an earlier window: its saved
    # value, shifted with the global coordinates it was fitted with.
    retained_raw(; saved, weights, at_columns, center) = begin
        isempty(weights) && return saved
        return saved + only(carried_shift(transpose(weights), at_columns, center))
    end

    # Sets the section of a batch: its rows, the control and the map of each
    # coordinate, and its raw value where the focal station does not supply it.
    # `joint` is the joint point of the step and `logits` are the control
    # logits of all stations, one station after another. A control of 0 means
    # that the centering of the coordinate is fixed. A coordinate retained from
    # an earlier window keeps its saved raw value. Returns whether every row
    # could be solved.
    prepare!(; plan, globals, joint, logits) = begin
        ids = plan.ids
        solved = solved_rows(; plan, globals)
        c = [field.control[i] > 0 ? centering_control(logits[field.control[i]]) : field.fixed[i] for i in ids]
        maps = [sweep_map(c[k], solved.values[end, k]) for k in eachindex(ids)]
        raw = joint[field.position[ids]]
        kept = zero(ids)
        if !isnothing(field.retained)
            (; index, columns, weights, center) = field.retained
            kept = index[ids]
            raw = [kept[k] > 0 ? retained_raw(; saved=plan.raw[k], weights=weights[:, kept[k]],
                at_columns=globals[columns[:, kept[k]]], center=center[:, kept[k]]) : raw[k] for k in eachindex(ids)]
        end
        section = (; plan, owner=field.owner[ids], slot=field.slot[ids], position=field.position[ids],
            cell=field.cell[ids], kept, raw, c, D=[m.D for m in maps], H=[m.H for m in maps],
            logD=[m.logD for m in maps], w=solved.values[1:end-1, :], logsd=solved.values[end, :], J=solved.slopes)
        return solved.valid
    end

    # The field values y of the section's coordinates, with the raw coordinates
    # of station `focus` read from its `point`. `location` is what a coordinate
    # reads of its parents. The shared coordinates have focus 0 and no point.
    field_values(; focus, point) = begin
        rows, parents = eachindex(section.raw), axes(section.plan.parent, 1)
        parent, used = section.plan.parent, section.plan.parent_mask
        raw = [focus > 0 && section.owner[k] == focus ? point[section.slot[k]] : section.raw[k] for k in rows]
        from_parents = [sweep_location(section.w[a, k], section.D[parent[a, k]], raw[parent[a, k]], used[a, k])
                        for a in parents, k in rows]
        location = vec(sum(from_parents; dims=1))
        y = [sweep_value(section.D[k], section.H[k], raw[k], location[k]) for k in rows]
        return (; y, raw, location)
    end

    # The joint point `joint` with the field values y at the entries of the
    # coordinates that stations own. There they replace the raw values. Shared
    # coordinates are part of the global draw and keep it.
    with_values(; joint, y) = begin
        placed = copy(joint)
        for k in eachindex(y)
            section.plan.active[k] && section.owner[k] > 0 || continue
            placed[section.position[k]] = y[k]
        end
        return placed
    end

    # The slope in the field values of what has the slope `direction` in the
    # joint point that `with_values` gives. That method writes a value to its
    # entry and does nothing else with it, so the slope is `direction` at the
    # entries written and 0 at every other coordinate.
    value_slope(; direction) = begin
        return [section.plan.active[k] && section.owner[k] > 0 ? direction[section.position[k]] : zero(eltype(direction))
                for k in eachindex(section.position)]
    end

    # The log Jacobian of the map at the coordinates of `owner`.
    log_jacobian(; owner) = begin
        logD = [section.plan.active[k] && section.owner[k] == owner ? section.logD[k] : zero(eltype(section.logD))
                for k in eachindex(section.logD)]
        return sum(logD)
    end

    # The conditionals of `owner`'s coordinates at the field values y: their
    # sum, its gradient in y and, if `share`, in the hyperparameters.
    prior(; y, owner, share) = begin
        rows, parents = eachindex(y), axes(section.plan.parent, 1)
        parent, used = section.plan.parent, section.plan.parent_mask
        mine = [section.plan.active[k] && section.owner[k] == owner for k in rows]
        at_parents = [used[a, k] ? y[parent[a, k]] : zero(eltype(y)) for a in parents, k in rows]
        mean = vec(sum(section.w .* at_parents; dims=1))
        terms = [sweep_prior(y[k], mean[k], section.logsd[k], mine[k]) for k in rows]
        density = [term.density for term in terms]
        score = [term.score for term in terms]
        logsd_bar = [term.logsd_bar for term in terms]
        # A row sends its score to each of its parents.
        y_gradient = -score
        # The passes only add, so they may run together once adding at repeated indices is one operation.
        for k in rows, a in parents
            used[a, k] || continue
            y_gradient[parent[a, k]] += section.w[a, k] * score[k]
        end
        hyper_gradient = zeros(length(hyper))
        if share
            mean_slope = [sum(section.J[1:end-1, u, k] .* at_parents[:, k]) for k in rows, u in hyper]
            through = [sweep_prior_gradient(score[k], mean_slope[k, u], logsd_bar[k], section.J[end, u, k])
                       for k in rows, u in hyper]
            hyper_gradient = vec(sum(through; dims=1))
        end
        return (; density=sum(density), y_gradient, hyper_gradient)
    end

    # What the map sends back for a gradient in the field values: its gradient
    # in the raw coordinates and in the controls. A coordinate adds its own
    # part and what each of its parents receives from it. `counted[k]` is 1
    # where the Jacobian of the map counts and 0 elsewhere.
    map_pullback(; y_gradient, raw, location, counted) = begin
        rows, parents = eachindex(raw), axes(section.plan.parent, 1)
        parent, used = section.plan.parent, section.plan.parent_mask
        (; w, c, D, H, logsd) = section
        # A coordinate has a map if it has a control cell or no slot in a point.
        has_map = [section.cell[k] > 0 || section.slot[k] == 0 for k in rows]
        sent = [sweep_parent(y_gradient[k], H[k], w[a, k], D[parent[a, k]], raw[parent[a, k]], logsd[parent[a, k]],
            used[a, k] && has_map[k]) for a in parents, k in rows]
        own = [sweep_control(y_gradient[k], raw[k], location[k], c[k], D[k], logsd[k], counted[k]) for k in rows]
        raw_bar = [entry.raw_bar for entry in sent]
        control_bar = [entry.control_bar for entry in sent]
        raw_gradient = D .* y_gradient
        control_gradient = [entry.control_bar for entry in own]
        # The passes only add, so they may run together once adding at repeated indices is one operation.
        for k in rows, a in parents
            used[a, k] && has_map[k] || continue
            raw_gradient[parent[a, k]] += raw_bar[a, k]
            control_gradient[parent[a, k]] += control_bar[a, k]
        end
        return (; raw=raw_gradient, control=control_gradient, has_map, x=[entry.x for entry in sent],
            x_bar=[entry.x_bar for entry in sent], logsd_bar=[entry.logsd_bar for entry in own])
    end

    # The gradient in the hyperparameters of a gradient in the field values:
    # through the weights and the parents' scales of every row, and through
    # the scale of every coordinate that has a map.
    hyper_pullback(; y_gradient, back) = begin
        rows, parents = eachindex(y_gradient), axes(section.plan.parent, 1)
        parent, J = section.plan.parent, section.J
        through_rows = [sum(sweep_hyper(y_gradient[k], section.H[k], back.x[a, k], J[a, u, k], back.x_bar[a, k],
            section.c[parent[a, k]], J[end, u, parent[a, k]], true) for a in parents, k in rows;
            init=zero(eltype(y_gradient))) for u in hyper]
        scale_bar = [back.has_map[k] ? back.logsd_bar[k] : zero(eltype(back.logsd_bar)) for k in rows]
        return through_rows .+ J[end, :, :] * scale_bar
    end

    # Adds what the map sends back for a gradient in the field values: to the
    # point and the control logits of station `focus` and, if `share`, to the
    # global coordinates, the retained columns and the hyperparameters.
    pull_back!(gradient; y_gradient, raw, location, focus, share) = begin
        rows, active = eachindex(raw), section.plan.active
        mine = [active[k] && focus > 0 && section.owner[k] == focus for k in rows]
        # The Jacobian of an authored map counts once, in the focal term.
        counted = [float(mine[k] && field.authored && share) for k in rows]
        back = map_pullback(; y_gradient, raw, location, counted)
        # Each loop below only adds, so its passes may run together once adding at repeated indices is one operation.
        for k in rows
            mine[k] || continue
            gradient.point[section.slot[k]] += back.raw[k]
        end
        if field.authored
            for k in rows
                mine[k] && back.has_map[k] || continue
                gradient.logits[section.cell[k]] += back.control[k] * section.c[k] * (1 - section.c[k])
            end
        end
        share || return nothing

        for k in rows
            active[k] && section.owner[k] == 0 && section.slot[k] > 0 || continue
            gradient.globals[section.slot[k]] += back.raw[k]
        end
        if !isnothing(field.retained)
            (; columns, weights) = field.retained
            for k in rows, m in axes(columns, 1)
                section.kept[k] > 0 || continue
                gradient.globals[columns[m, section.kept[k]]] +=
                    sweep_slope(weights[m, section.kept[k]], back.raw[k], active[k])
            end
        end
        gradient.globals[field.hyper] += hyper_pullback(; y_gradient, back)
        return nothing
    end
end

# Before any term of a step: one draw of every reader, the joint point and the
# section of every field. The joint point holds the global draw at the global
# entries and the draw of every reader, moved to the model's coordinates, at
# the entries of its station. Field coordinates stay raw. `centering_plans`
# holds, for each bucket, the plan of the cells that its stations center
# (`src/svi_centering.jl`), or `nothing`. `valid` is false when a row cannot be
# solved.
@kernel prepare_field_sweeps!(sweeps, readers; buckets, stations, couplings, draws, centering_plans, plans, globals,
        epsilon, eta) = begin
    narrow = draw_readers!(readers; buckets, stations, couplings, draws, epsilon, eta)
    joint = copy(first(buckets).base)
    joint[first(buckets).global_entries] = globals
    values = model_values(joint)
    for (bucket, station, draw, cells) in zip(buckets, stations, draws, centering_plans)
        d = size(bucket.station_entries, 1)
        # The centering is built here from its plan, which is a table. A bucket
        # without a plan has none.
        centering = isnothing(cells) ? nothing : _station_centering(cells)
        frame = isnothing(cells) ? nothing : centering_frame(centering, globals, values)
        for t in eachindex(draw.index)
            i = draw.index[t]
            i > 0 || continue
            before = readers.offset[bucket.owners[i]]
            packed = readers.values[before+1:before+d]
            if !isnothing(cells)
                packed, _ = recentered(centering, packed, centering_control.(station.logits[:, i]), frame; station=i,
                    to_model=true)
            end
            joint[bucket.station_entries[:, i]] = packed
        end
    end
    logits = reduce(vcat, map(station -> vec(station.logits), stations))
    valid = true
    for (sweep, plan) in zip(sweeps, plans)
        valid &= prepare!(sweep; plan, globals, joint, logits)
    end
    return (; joint, valid, narrow)
end

# The conditionals of the shared coordinates of every field: their value, with
# their gradient added to `gradient.globals`. A field whose conditionals the
# model does not author has none. There is no station, so nothing is added to
# a point or to control logits.
@kernel shared_sweep_term!(gradient, sweeps) = begin
    value = zero(eltype(gradient.globals))
    for sweep in sweeps
        sweep.field.authored || continue
        at = field_values(sweep; focus=0, point=nothing)
        own = prior(sweep; y=at.y, owner=0, share=true)
        value += own.density
        gradient.globals[sweep.field.hyper] += own.hyper_gradient
        pull_back!(sweep, gradient; y_gradient=own.y_gradient, raw=at.raw, location=at.location, focus=0, share=true)
    end
    return value
end

# The term of `station` of a bucket at one design point `point`. The focal
# part gives the value and the gradient in the station's point, the globals and
# its control logits. Each visit to another station that a field ties to this
# one adds that station's density, and its conditionals if the model authors
# them, to `neighbour`, and their gradient to the station's point and control
# logits. An inactive visit pads the list.
#
# `target` is the state of the bucket's stations, `_stations`. Its method
# `station_term` is the term of a station at the mapped values: its value, and
# its slope in the point, the globals, the logits and the mapped values. A
# neighbour's density is the model's at the joint point of the step with the
# mapped values, and the model supplies its slope in that point.
@kernel station_sweep_term!(sweeps; bucket, target, joint, visits, globals, point, station, logits) = begin
    focus = bucket.owners[station]
    sections = map(sweep -> sweep.section, sweeps)
    at_point = map(sweep -> field_values(sweep; focus, point), sweeps)
    mapped = map(at -> at.y, at_point)
    value, slope = station_term(target, globals, point, station, logits; sections, mapped)
    gradient = (; globals=slope.globals, point=slope.point, logits=slope.logits)
    for (sweep, at, y_gradient) in zip(sweeps, at_point, slope.mapped)
        if sweep.field.authored
            own = prior(sweep; y=at.y, owner=focus, share=true)
            value += own.density + log_jacobian(sweep; owner=focus)
            gradient.globals[sweep.field.hyper] += own.hyper_gradient
            y_gradient = y_gradient .+ own.y_gradient
        end
        pull_back!(sweep, gradient; y_gradient, raw=at.raw, location=at.location, focus, share=true)
    end

    # The joint point of the step with the mapped values of every field. It is
    # the same for every visit.
    placed = joint
    for (sweep, at) in zip(sweeps, at_point)
        placed = with_values(sweep; joint=placed, y=at.y)
    end
    neighbour = zero(value)
    for t in eachindex(visits.owner)
        owner, weight = visits.owner[t], visits.weight[t]
        visits.active[t] && owner != focus || continue
        density, mapped_gradient = zero(value), map(zero, mapped)
        if owner > 0
            density, direction = station_logdensity_slope(placed, owner)
            mapped_gradient = map(sweep -> value_slope(sweep; direction), sweeps)
        end
        for (sweep, at, y_gradient) in zip(sweeps, at_point, mapped_gradient)
            if sweep.field.authored
                theirs = prior(sweep; y=at.y, owner, share=false)
                density += theirs.density
                y_gradient = y_gradient .+ theirs.y_gradient
            end
            pull_back!(sweep, gradient; y_gradient=weight .* y_gradient, raw=at.raw, location=at.location, focus,
                share=false)
        end
        objective = sweep_objective(density, weight, false, visits.active[t])
        neighbour += objective.neighbour
    end
    return (; value, gradient, neighbour)
end
