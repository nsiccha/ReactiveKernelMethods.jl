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
# `coupling_noise`, `coupled_mean` and `narrow_geometry` are BRM's kernels. They
# are the same for every field, so they are called by name and bound where a
# method is built. A method of a state gets bound names and a kernel outside a
# state does not, so what calls one of BRM's kernels is a method of a state.
# What this file and `svi_sweep.jl` both need is a method of a state that the
# states of both hold (`_field_patterns`), or a kernel. A kernel takes the
# kernels of BRM that it calls as its last arguments, and the method that calls
# it passes the bound names:
# `length_scale(known, floor, place, globals, field_length)`. So does a kernel
# that a derivative goes through, which cannot be a method. A function is
# fixed when the method is built and is no input of the program. Only the
# argument that names the function is a plain name. Any other is a path, a
# slice or an expression, as in a call without a function.
#
# BRM returns several numbers as one tuple, and a tuple cannot be read by
# name. A kernel that returns several is therefore bound with the names of
# `_SVI_FIELD_RESULTS`, as `_named_field_kernels` prepares it.
#
# `model` is the table of the model's joint point of `svi_station_terms.jl`.
# These texts read `model.owners` of it, what the model calls each station of
# a bucket, and `svi_sweep.jl` also where the joint point holds a station
# (`station_entries`). `bucket` holds the coupled rows and global columns of
# each station (`rows`, `columns`) and the constant `structured`.

using ReactiveKernels: ad_value_and_jacobian_kernel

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

# A length scale at the global draw: its `value` and its `slope` in its
# coordinate. A place of 0 means that the length scale is known. Both files
# call it, with BRM's `field_length` as the last argument.
@kernel length_scale(known, floor, place, globals, field_length) = begin
    sampled = place > 0
    coordinate = sampled ? globals[place] : zero(eltype(globals))
    (; value, slope) = field_length(known, floor, coordinate, sampled)
end

# The points of every pattern of a field: the state first and then its parents.
# The states of both files hold one.
@kernel _field_patterns(field) = begin
    # The correlation of the points of pattern p: its `value`, and its slopes in
    # the two length scales (`spatial_slope`, `temporal_slope`).
    correlation(; p, spatial, temporal) = begin
        geometry = field.geometry
        east, north, lag, active = geometry.east[:, p], geometry.north[:, p], geometry.lag[:, p], geometry.active[:, p]
        pairs = [sweep_correlation(east, north, lag, active, i, j, spatial, temporal)
            for i in eachindex(active), j in eachindex(active)]
        return (; value=[pair.value for pair in pairs], spatial_slope=[pair.spatial_slope for pair in pairs],
            temporal_slope=[pair.temporal_slope for pair in pairs])
    end
end

# A derivative kernel as the texts bind it: a kernel of one equation that calls
# it. A target generates that equation, and the derivative in it, as it does any
# other. A derivative kernel that is bound as it is stays a function that the
# target has to be given by name. It may return the same arrays at every call,
# which `_filled_kernel` says.
function _derivative_call(derivative, inputs, results)
    definition = :(derivative_call($(inputs...)) = begin
        $(Expr(:tuple, results...)) = derivative($(inputs...))
        return $(Expr(:tuple, results...))
    end)
    spec = ReactiveKernels.KernelSpec(definition; mod=@__MODULE__, bindings=(; derivative))
    _filled_kernel(PureKernel(spec; have=inputs, want=results))
end

# The factor of the channel correlation with its Jacobian in the sampled
# segment: one row per entry of the factor, column by column, and one column
# per coordinate. Bound as `field_lkj_jacobian` where a method is built.
_field_factor_jacobian(field_lkj) = _derivative_call(
    ad_value_and_jacobian_kernel(field_lkj, AutoEnzyme(); active=:segment, want=:result),
    (:segment, :channels), (:factor, :jacobian))

@kernel _packed_field(field) = begin
    channels = length(field.channels)
    patterns = _field_patterns(field)

    # The conditional of a state given its parents in pattern p,
    #
    #     z_state ~ N(weights' z_parents, variance).
    #
    # `system` is the factor of the parents' correlation. The two slopes are
    # those of the pattern's correlation in the length scales. An unsolvable
    # pattern gets variance 1 and is reported.
    pattern_conditional(; p, spatial, temporal) = begin
        K = correlation(patterns; p, spatial, temporal)
        solution = field_system(K.value[2:end, 2:end], K.value[2:end, 1])
        solved = solution.pivot == 1 && solution.variance > 0 && isfinite(solution.variance)
        return (; weights=solution.weights, variance=solved ? solution.variance : one(solution.variance),
            system=solution.factor, solved, spatial_slope=K.spatial_slope, temporal_slope=K.temporal_slope)
    end

    # What a step reads of the field at the global draw: the slopes of both
    # length scales, the factor L with its Jacobian in the sampled coordinates,
    # and the conditional of each pattern of the batch, with the pattern as the
    # last axis. The list of patterns is sorted. A number past the last pattern
    # pads the list. Its entry has weights 0, variance 1, the identity as its
    # system and slopes 0.
    law_at(; globals, patterns) = begin
        spatial = length_scale(field.spatial.known, field.spatial.floor, field.spatial.place, globals, field_length)
        temporal = length_scale(field.temporal.known, field.temporal.floor, field.temporal.place, globals, field_length)
        factor, jacobian = isnothing(field.known) ? field_lkj_jacobian(globals[field.places], field.channels) :
            (field.known, nothing)
        n, points = length(patterns), size(field.geometry.active, 1)      # a state and its parents
        weights, variance = zeros(points - 1, n), ones(n)
        system = [a == b ? 1.0 : 0.0 for a in axes(weights, 1), b in axes(weights, 1), k in eachindex(patterns)]
        Ks, Kt = fill(0.0, points, points, n), fill(0.0, points, points, n)
        valid = isfinite(spatial.value) && spatial.value > 0 && isfinite(temporal.value) && temporal.value > 0
        # One pattern after the other, in the order of the list. A padding
        # number is skipped, so nothing is solved for it and its entry stays.
        for k in eachindex(patterns)
            patterns[k] > size(field.geometry.active, 2) && continue
            solved = pattern_conditional(; p=patterns[k], spatial=spatial.value, temporal=temporal.value)
            weights[:, k] = solved.weights
            variance[k] = solved.variance
            system[:, :, k] = solved.system
            Ks[:, :, k] = solved.spatial_slope
            Kt[:, :, k] = solved.temporal_slope
            valid &= solved.solved
        end
        return (; patterns, factor, jacobian, spatial_slope=spatial.slope, temporal_slope=temporal.slope,
            conditionals=(; weights, variance, system, spatial_slope=Ks, temporal_slope=Kt), valid)
    end

    # z = L⁻¹ x at every state, by forward substitution over the channels.
    whitened(; L, x) = begin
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
    unwhitened(; L, s) = begin
        g = zero(s)
        for c in size(L, 1):-1:1
            row = s[c, :]
            for k in c+1:size(L, 1)
                row = [field_residual(row[j], L[k, c], g[k, j], true) for j in eachindex(row)]
            end
            g[c, :] = row ./ L[c, c]
        end
        return g
    end

    # One conditional at the whitened states z: the state `state` given the
    # states `parent`, of which `used` are present, with the weights and the
    # variance of entry k of `conditionals`. Per channel: the residual of the
    # state given its parents, its square if the owner owns the state, its
    # score, and the cotangent of each parent's value. Summed over the
    # channels: the square and the cotangents of the weights.
    conditional_term(; z, state, parent, used, conditionals, k, active, owned) = begin
        b, F = conditionals.weights[:, k], conditionals.variance[k]
        residual = z[:, state]
        for a in eachindex(parent)
            residual = [field_residual(residual[c], b[a], z[c, parent[a]], used[a]) for c in eachindex(residual)]
        end
        scored = [field_score(residual[c], F, active, owned) for c in eachindex(residual)]
        score = [entry.score for entry in scored]
        sent = [field_parent(b[a], score[c], residual[c], z[c, parent[a]], used[a], owned)
                for c in eachindex(residual), a in eachindex(parent)]
        squares = [entry.square for entry in scored]
        weight_bars = [entry.weight_bar for entry in sent]
        return (; square=sum(squares), score, parent_bar=[entry.parent_bar for entry in sent],
            weight_bar=vec(sum(weight_bars; dims=1)))
    end

    # The summed conditionals of one pattern, entry k of `conditionals`: their
    # density, and its slopes in the two length scales, pulled back through
    # the solve of the pattern.
    pattern_density(; conditionals, k, square, owned_channels, weight_bar) = begin
        b, F = conditionals.weights[:, k], conditionals.variance[k]
        (; density, variance_bar) = field_density(square, owned_channels, F)
        w = field_solve(conditionals.system[:, :, k], weight_bar)
        cross = [field_cross_bar(w[a], F, variance_bar, b[a]) for a in eachindex(b)]
        matrix = [field_matrix_bar(w[a], F, variance_bar, b[a], b[c]) for a in eachindex(b), c in eachindex(b)]
        Ks, Kt = conditionals.spatial_slope[:, :, k], conditionals.temporal_slope[:, :, k]
        spatial = dot(cross, Ks[1, 2:end]) + sum(matrix .* Ks[2:end, 2:end])
        temporal = dot(cross, Kt[1, 2:end]) + sum(matrix .* Kt[2:end, 2:end])
        return (; density, spatial, temporal)
    end

    # The conditionals of a plan, summed by pattern and then evaluated per
    # pattern: their density and its slopes in the two length scales.
    # Conditional r has the plan's pattern `pattern[r]`, and entry `at[j]` of
    # `conditionals` holds the plan's pattern j.
    pattern_densities(; conditionals, at, pattern, owned, square, weight_bar) = begin
        n = length(at)
        owned_channels, total_square, total_weight_bar = fill(0, n), zeros(n), zeros(size(weight_bar, 1), n)
        # The passes only add, so they may run together once adding at repeated indices is one operation.
        for r in eachindex(pattern)
            j = pattern[r]
            owned_channels[j] += channels * owned[r]
            total_square[j] += square[r]
            total_weight_bar[:, j] += weight_bar[:, r]
        end
        each = [pattern_density(; conditionals, k=at[j], square=total_square[j], owned_channels=owned_channels[j],
            weight_bar=total_weight_bar[:, j]) for j in 1:n]
        densities = [entry.density for entry in each]
        spatial_slopes = [entry.spatial for entry in each]
        temporal_slopes = [entry.temporal for entry in each]
        return (; density=sum(densities), spatial=sum(spatial_slopes), temporal=sum(temporal_slopes))
    end

    # The gradient in z of the selected conditionals of a plan. A conditional
    # adds minus its score at its state, then a cotangent at each of its
    # parents.
    score_sum(; plan, score, parent_bar, selected) = begin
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
    factor_cotangent(; L, z, x_gradient, owned) = begin
        products = zero(L)
        for j in axes(z, 2)
            products = [field_channel_bar(products[c, k], x_gradient[c, j], z[k, j])
                for c in axes(L, 1), k in axes(L, 2)]
        end
        return [c > k ? products[c, k] : c == k ? products[c, c] - owned / L[c, c] : zero(L[c, k])
            for c in axes(L, 1), k in axes(L, 2)]
    end

    # The conditionals of `plan`, the plan of `owner`, at the owner's `point`.
    # Returns the value of the owner's own conditionals. Adds their gradient in
    # the global coordinates to `gradient.globals`, and the gradient of the
    # whole density in the owner's own states to `gradient.point`.
    add_term!(gradient; law, plan, owner, globals, point, readers) = begin
        L = law.factor
        # A state's value comes from the global draw, from the owner's point, or
        # from this step's draw of the station that owns it. The shared states
        # have owner 0 and an empty point. An index into an empty array is
        # refused by JAX even where nothing reads it, so the length comes first.
        others = [plan.owner[j] == 0 ? globals[plan.slot[c, j]] :
                  plan.owner[j] == owner ? zero(eltype(globals)) :
                  readers.values[readers.offset[plan.owner[j]] + plan.slot[c, j]]
                  for c in axes(L, 1), j in eachindex(plan.owner)]
        x = others
        if length(point) > 0
            x = [plan.owner[j] == owner ? point[plan.slot[c, j]] : others[c, j]
                 for c in axes(L, 1), j in eachindex(plan.owner)]
        end
        z = whitened(; L, x)

        # Entry `at[j]` of the law's conditionals holds the plan's pattern j,
        # and conditional r has the plan's pattern `plan.pattern[r]`.
        conditionals = law.conditionals
        at = zero(plan.patterns)
        at = [searchsortedfirst(law.patterns, p) for p in plan.patterns]
        terms = [conditional_term(; z, state=plan.state[r], parent=plan.parent[:, r], used=plan.parent_mask[:, r],
            conditionals, k=at[plan.pattern[r]], active=plan.active[r], owned=plan.owned[r])
            for r in eachindex(plan.state)]
        square = [term.square for term in terms]
        score = stack(term.score for term in terms)
        parent_bar = stack(term.parent_bar for term in terms)
        weight_bar = stack(term.weight_bar for term in terms)

        own = pattern_densities(; conditionals, at, pattern=plan.pattern, owned=plan.owned, square, weight_bar)
        owned = sum(plan.owned)
        value = own.density + field_normalizer(owned, channels, sum(log.(diag(L))))

        # Back to x: the owner's conditionals, and all conditionals of the plan.
        own_scores = score_sum(; plan, score, parent_bar, selected=plan.owned)
        other_scores = score_sum(; plan, score, parent_bar, selected=plan.active .& .!plan.owned)
        own_gradient = unwhitened(; L, s=own_scores)
        whole_gradient = unwhitened(; L, s=own_scores .+ other_scores)
        factor_bar = factor_cotangent(; L, z, x_gradient=own_gradient, owned)

        # The passes only add, so they may run together once adding at repeated indices is one operation.
        for c in 1:channels, j in eachindex(plan.owner)
            plan.state_mask[j] && plan.owner[j] == 0 || continue
            gradient.globals[plan.slot[c, j]] += own_gradient[c, j]
        end
        if length(gradient.point) > 0
            for c in 1:channels, j in eachindex(plan.owner)
                plan.state_mask[j] && plan.owner[j] == owner || continue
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
# `values[offset[owner] .+ (1:d)]`. A bucket holds stations with points of one
# layout. `model.owners` says what the model calls each.
@kernel _field_readers(offset, values) = begin
    # The stations `index` of one bucket, drawn with `noise[:, t]` and written
    # after `start`. An index of 0 pads the list. A bucket's stations share
    # the shape of their factor: a root, or with `bucket.structured` a log
    # scale with a loading. Returns the largest owner among the drawn stations
    # whose factor is too narrow to step, or 0.
    draw!(; bucket, model, stations, coupling, index, noise, epsilon, eta, start) = begin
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
            if bucket.structured
                log_scale, loading = stations.log_scale[:, i], stations.loading[:, :, i]
                shift = structured_offset(log_scale, loading, noise[1:d, t], noise[d+1:end, t])
                if narrow_geometry(log_scale, loading)
                    narrow = max(narrow, model.owners[i])
                end
            else
                shift = unit_offset(stations.root[:, :, i], noise[:, t])
            end
            before = start + (t - 1) * d
            offset[model.owners[i]] = before
            entries = [before + c for c in eachindex(mean)]
            values[entries] = field_reader(mean, shift)
        end
        return narrow
    end
end

# One draw of every reader of a step, bucket after bucket. Returns the largest
# owner among the drawn stations whose factor is too narrow to step, or 0.
@kernel draw_readers!(readers; buckets, models, stations, couplings, draws, epsilon, eta) = begin
    narrow, start = 0, 0
    for (bucket, model, station, coupling, draw) in zip(buckets, models, stations, couplings, draws)
        drawn = draw!(readers; bucket, model, stations=station, coupling, index=draw.index, noise=draw.noise, epsilon,
            eta, start)
        narrow = max(narrow, drawn)
        start += length(draw.index) * size(station.mean, 1)
    end
    return narrow
end

# Before any term of a step: one draw of every reader, and the law of every
# field at the global draw. `valid` is false when a law cannot be evaluated.
@kernel prepare_packed_fields!(readers, fields; buckets, models, stations, couplings, draws, patterns, globals, epsilon,
        eta) = begin
    narrow = draw_readers!(readers; buckets, models, stations, couplings, draws, epsilon, eta)
    laws = map((field, list) -> law_at(field; globals, patterns=list), fields, patterns)
    valid = true
    for (law,) in zip(laws)
        valid &= law.valid
    end
    return (; laws, valid, narrow)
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
