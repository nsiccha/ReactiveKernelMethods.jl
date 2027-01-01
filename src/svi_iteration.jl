# One iteration of BRM's station-minibatched SVI, and a block of iterations
# (design/svi-source.md, pieces 4 and 5, with the optimizer step that
# src/minibatch_svi.jl composes today from 81 `step!` entries).
#
# The module loads this text, and nothing builds it yet: the front end has no
# list of states (`groups = map(_group, ...)`). Written by reading `block`
# and `one` in `_build` and in `bind_buckets` of python/rkm_svi.py and
# `minibatch_svi_method`. This text replaces them, the gather, scatter and
# one-line kernels of src/minibatch_svi.jl, and the Python that joins the
# terms, the fields and the Newton copies to an iteration. What it needs that
# RKM does not have yet, and what is open where the pieces meet, is listed at
# the end of the file.
#
# The fit is a state (`_svi_fit`). It holds a Gaussian factor of the D globals,
#
#     g = mean + exp.(log_scale) .* ε + loading * η,
#
# with Adam's moments for the vector [mean; log_scale; vec(loading)], and one
# Gaussian factor per station. A station's factor has a mean and is either
# dense, with a precision and its lower root, or structured, with a log scale
# and a loading like the globals'. Stations are grouped by the shape of their
# arrays, because a device wants arrays of one shape. The groups are a list
# that is fixed when the method is built, and so are the fields. The parts of
# the fit, each a state with its methods:
#
#     groups     one `_group` per shape of station: the stations' factors with
#                their optimizers, couplings and running averages
#     targets    one `_stations` per group: the model's terms of the group's
#                stations (src/svi_station_terms.jl)
#     sites      the reader sites (src/svi_sites.jl), or nothing
#     readers    with fields: this iteration's draw of every station that a
#                field ties to the batch (src/svi_fields.jl)
#     packed     with packed fields: one `_packed_field` per field
#                (src/svi_fields.jl)
#     sweeps     with learned field centering: one `_field_sweep` per field
#                (src/svi_sweep.jl)
#
# Entry n of every list with one entry per group belongs to group n. For the
# lists that a group's methods store into (`stations`, `couplings`,
# `controls`, `optimizers`, `averages`), entry n is the same quantity as the
# group's input of that name and no copy: `stations.mean[:, i] = ...` in a
# method of group n stores into entry n of the fit's `stations`. A caller of
# `iteration!` or `block!` names these five lists among its outputs. The
# tables of a group are fixed at build:
#
#     bucket     the coupled rows and global columns of each station
#                (`rows`, `columns`), the coupling's trust (`trust`), and with
#                packed fields `field_plans`: for each field the plans of the
#                group's stations, the station on the last axis, or nothing
#                where the group owns no conditional of the field
#     model      where the model's joint point holds the globals and each
#                station, and what the model calls each station (`owners`)
#
# and so are the constants of a bucket, which choose among the methods of its
# group (given under `constants` where the method is built):
#
#     structured     the factors are diagonal plus low rank, not dense
#     orthogonal     dense stations with coordinates, on an orthogonal design
#     copies         the stations re-optimize a copy of their factor
#     neighbors      with learned field centering: a station's terms come with
#                    the terms of its neighbors
#     baseline       the coupling update takes a baseline
#     record_width   the length of what the fit records of one station
#
# `record_width` of the fit is the largest of the buckets'.
#
# One iteration:
#
#  1. draws the globals,
#  2. with fields, draws every station that a field ties to the batch and
#     evaluates the fields' laws at the draw,
#  3. evaluates the global term at the draw, and the term of every selected
#     station at the points of its design, one station at a time,
#  4. where a group re-optimizes copies, replaces the slopes of its stations
#     in the globals by those at the copies (src/svi_newton_copies.jl),
#  5. changes no factor and no optimizer if one of those terms is not finite,
#  6. lets every selected station step on its own terms, from the factor it was
#     drawn from,
#  7. visits the reader sites of the batch's stations, in batch order,
#  8. steps the globals on the weighted slopes of the batch,
#  9. records the ELBO and, by phase, the running averages or the iterate.
#
# Conventions. The last axis of an array is the station of a group or the slot
# of a batch, and in a block of iterations the iteration. Indices start at 1.
# A batch has B slots in the caller's order. Group n reads the slots through
# `batches[n]`: `index[k]` is the station of slot k within the group and
# `mask[k]` says whether slot k holds one of the group's stations. Where it
# does not, `index[k]` names a valid station, the weight is zero, and the slot
# is skipped.
#
# A text calls a method of another state with that state first. The fit hands
# the parts that a group's methods call (`target`, `packed`, `readers`,
# `sweeps`) to those methods. BRM's kernels (`problem.kernels`) are the same
# for the whole build: they are called by name and bound where the method is
# built.
#
# The fit holds no equation besides the ones that declare its parts. A
# quantity over several groups, such as `entropy_sum`, is a stored value that
# a statement updates: an equation of the fit over all groups would be
# scheduled before and after the row of groups in every iteration.

# What one station contributes from its terms at the J pairs of its design:
# its value and its slope in its own coordinates, averaged over the 2J points;
# its slope in the globals, summed over each pair and averaged over the pairs;
# half the difference of the slopes in its coordinates, which estimates the
# curvature; and its slope in its control logits, averaged over the 2J points.
# (`_brm_svi_unit_design_terms`. It replaces `_svi_design_terms` and
# `_svi_center_gradient` of src/minibatch_svi.jl, with names for the results.)
@kernel _pair_terms(at_plus, at_minus) = begin
    pairs = length(at_plus.values)
    value = sum(at_plus.values .+ at_minus.values) / (2 * pairs)
    local_gradient = vec(sum(at_plus.point_slopes .+ at_minus.point_slopes; dims=2)) ./ (2 * pairs)
    global_gradient = vec(sum(at_plus.global_slopes .+ at_minus.global_slopes; dims=2)) ./ pairs
    half_difference = (at_plus.point_slopes .- at_minus.point_slopes) ./ 2
    control_gradient = vec(sum(at_plus.logit_slopes .+ at_minus.logit_slopes; dims=2)) ./ (2 * pairs)
    # BRM's native rule tests each value and each gradient of both signs.
    finite_value = all(isfinite.(at_plus.values)) & all(isfinite.(at_minus.values))
    finite_gradient = all(isfinite.(at_plus.point_slopes)) & all(isfinite.(at_minus.point_slopes)) &
        all(isfinite.(at_plus.global_slopes)) & all(isfinite.(at_minus.global_slopes))
end

# ---- A group of stations ----------------------------------------------------

# A group of stations of one shape. It holds
#
#     stations    mean, entropy, logits, and root and precision (dense) or
#                 log_scale and loading (structured)
#     control     Adam's moments, count and rate for the logits, or nothing
#     optimizer   Adam's moments, count and clip count of a structured factor
#     coupling    loading, noise and updates (src/svi_coupling.jl), or nothing
#     average     the running averages of the polishing phase, and the
#                 iteration `through` which each station's average has moved
#
# and the tables `bucket` and `model` of the head of this file. The other
# pieces of this port read these names. `stations.logits` has no rows for a
# group without learned centering. The index of a station is its index within
# the group.
#
# The methods are the text for stations of any shape. A loop, a branch that
# the build decides and a call of a bound name stand in a method of a state
# (design/svi-source.md, design point 18). A method without `!` owns the
# names that it assigns, one set for each call. The names that `batch_step!`
# assigns belong to the group.
@kernel _group(bucket, model, stations, coupling, control, optimizer, average) = begin
    # The factor of station i, as BRM's kernels take it.
    station_factor(i) = begin
        if bucket.structured
            return (; log_scale=stations.log_scale[:, i], loading=stations.loading[:, :, i])
        else
            return (; root=stations.root[:, :, i], precision=stations.precision[:, :, i])
        end
    end

    # Every array of a record at the entry t of its last axis.
    at(record, t) = map(x -> selectdim(x, ndims(x), t), record)

    # The points of one slot's design around `center`: the columns of `plus`
    # and `minus` are antithetic pairs. A dense station on an orthogonal design
    # has d pairs, any other station one. A station without coordinates has no
    # factor and keeps the columns it is given.
    slot_design(center, factor, noise) = begin
        d = length(center)
        design = noise
        if bucket.structured
            offsets = reshape(structured_offset(factor.log_scale, factor.loading, noise[1:d], noise[d+1:end]), d, 1)
        elseif length(center) == 0
            offsets = noise
        else
            if bucket.orthogonal
                design = unit_design(noise)
            end
            offsets = unit_offset(factor.root, design)
        end
        plus, minus = antithetic_pair(center, offsets)
        return (; plus, minus, design)
    end

    # The term of station i at one point of its design, at the global draw g:
    # its value and its slopes in the point, the globals and the control
    # logits. `target` is the state of the group's stations in the model, and
    # its `station_term` is the term (src/svi_station_terms.jl).
    #
    # Packed fields add the conditionals of the station's own states, with
    # their slopes in the point and the globals (src/svi_fields.jl). With
    # learned field centering the term is the sweep's (src/svi_sweep.jl): it
    # calls the station term at the mapped values of the fields and adds what
    # the stations that a field ties to slot k contribute. Their value is
    # `neighbors`.
    #
    # `frame` holds what the fields prepared for this iteration: the laws of
    # packed fields, or the joint point and the visits of the sweep. Nothing
    # is changed: a field's routine adds into a record of zeros that this
    # method made for it, and the sum with the station term's slopes is an
    # equation. So no array of the station term is stored into under a second
    # name.
    point_term(g, point, i, logits, k; target, packed, readers, sweeps, frame) = begin
        if !isnothing(sweeps)
            swept = station_sweep_term!(sweeps; model, target, joint=frame.joint, visits=at(frame.visits, k),
                globals=g, point, station=i, logits)
            return (; value=swept.value, slope=(; point=swept.gradient.point, globals=swept.gradient.globals,
                logits=swept.gradient.logits), neighbors=swept.neighbour)
        end
        plain = station_term(target, g, point, i, logits)
        isnothing(packed) && return (; value=plain.value, slope=plain.slope, neighbors=zero(plain.value))
        added = (; globals=zero(g), point=zero(point))
        owned = map(table -> isnothing(table) ? nothing : at(table, i), bucket.field_plans)
        density = add_packed_fields!(added, packed; laws=frame.laws, plans=owned, owner=model.owners[i],
            globals=g, point, readers)
        return (; value=plain.value + density, slope=(; point=plain.slope.point .+ added.point,
            globals=plain.slope.globals .+ added.globals, logits=plain.slope.logits), neighbors=zero(density))
    end

    # Station i at the columns of `points`, the points of one sign of its
    # design. The last axis of each result is the design point. The design
    # points are a map, so they run together. It is the term that
    # `reoptimize!` of src/svi_newton_copies.jl reads at a new design.
    station_terms(g, points, i, logits, k; target, packed, readers, sweeps, frame) = begin
        cells = [point_term(g, points[:, j], i, logits, k; target, packed, readers, sweeps, frame)
                 for j in axes(points, 2)]
        values = [cell.value for cell in cells]
        point_slopes = stack(cell.slope.point for cell in cells)
        global_slopes = stack(cell.slope.globals for cell in cells)
        logit_slopes = stack(cell.slope.logits for cell in cells)
        neighbors = [cell.neighbors for cell in cells]
        return (; values, point_slopes, global_slopes, logit_slopes, neighbors)
    end

    # The terms of the selected stations at the global draw `g`. Nothing of
    # the group is changed. The stations run one at a time, which bounds the
    # memory of a step; the design points of one station run together, inside
    # `station_terms`. `anchor` is the mean of the global factor, where the
    # baseline of the coupling update is taken. The baseline is the station
    # term alone, without what a field adds: also with learned field centering
    # it is the term without the mapped values of fields. Only the coupling's
    # step reads the baseline, and that step does nothing unless
    # `coupling_rate` is positive: an iteration at rate zero takes no baseline,
    # and the record holds zeros. BRM holds the rate at zero while a fit
    # explores with `coupling_warmup`. Nothing builds this text yet. Its test
    # of the rate stands inside the loop over the slots, which runs in order,
    # and a build has to take or leave that branch when the program runs: one
    # that evaluated both sides would take the baseline at rate zero again.
    # test/brm_svi_iteration.jl counts the evaluations of the program that
    # runs, whatever text made it (`check_idle_baseline`).
    batch_terms(; g, anchor, batch, epsilon, eta, coupling_rate, target, packed, readers, sweeps, frame) = begin
        B, d, D = length(batch.index), size(stations.mean, 1), length(g)
        if bucket.structured
            pairs = 1
        else
            pairs = size(batch.normals, 2)
        end
        value, local_gradient, global_gradient = zeros(B), zeros(d, B), zeros(D, B)
        half_difference, curvature, center = zeros(d, pairs, B), zeros(d, d, B), zeros(d, B)
        logits = stations.logits[:, batch.index]
        control_gradient = zero(logits)
        if isnothing(coupling)
            zeta = zeros(0, B)
        else
            zeta = zeros(size(coupling.loading, 2), B)
        end
        baseline = zeros(d, B)
        neighbor_plus, neighbor_minus = zeros(pairs, B), zeros(pairs, B)
        finite_value, finite_gradient, narrow = fill(true, B), fill(true, B), fill(false, B)

        for k in eachindex(batch.index)            # in order: one station at a time
            batch.mask[k] || continue
            i = batch.index[k]
            factor = station_factor(i)
            # BRM's diagonal-plus-low-rank kernels hold only while this is false.
            if bucket.structured
                narrow[k] = narrow_geometry(factor.log_scale, factor.loading)
            end

            # With a coupling the station is drawn around its mean given the
            # globals' draw: the coupled rows are shifted by V ζ.
            around = stations.mean[:, i]
            if !isnothing(coupling)
                rows = bucket.rows[:, i]
                zeta[:, k] = coupling_noise(epsilon, bucket.columns[:, i], eta)
                around[rows] = coupled_mean(around[rows], coupling.loading[:, :, i], zeta[:, k])
                if bucket.baseline && coupling_rate > 0
                    baseline[:, k] = station_baseline(target, anchor, stations.mean[:, i], i, logits[:, k]).baseline
                end
            end
            center[:, k] = around

            if bucket.structured
                noise = batch.normals[:, k]
            else
                noise = batch.normals[:, :, k]
            end
            points = slot_design(around, factor, noise)
            at_plus = station_terms(g, points.plus, i, logits[:, k], k; target, packed, readers, sweeps, frame)
            at_minus = station_terms(g, points.minus, i, logits[:, k], k; target, packed, readers, sweeps, frame)
            summed = _pair_terms(at_plus, at_minus)
            value[k], local_gradient[:, k], global_gradient[:, k] = summed.value, summed.local_gradient, summed.global_gradient
            half_difference[:, :, k], control_gradient[:, k] = summed.half_difference, summed.control_gradient
            finite_value[k], finite_gradient[k] = summed.finite_value, summed.finite_gradient
            if bucket.neighbors
                neighbor_plus[:, k], neighbor_minus[:, k] = at_plus.neighbors, at_minus.neighbors
            end
            if bucket.orthogonal
                curvature[:, :, k] = design_curvature(whitened_difference(factor.root, summed.half_difference), points.design)
            end
        end
        return (; value, local_gradient, global_gradient, half_difference, curvature, control_gradient, zeta, baseline,
            finite_value, finite_gradient, narrow, center, logits, neighbor_plus, neighbor_minus)
    end

    # The Newton step of a dense station on its terms: its next mean, its next
    # factor and the entropy of that factor.
    dense_step(mean, factor, local_gradient, half_difference, curvature, noise, positive, rate, trust, mean_trust) = begin
        if bucket.orthogonal
            gap, radius = orthogonal_gap(curvature, positive)
            stacked, step = orthogonal_stack(factor.root, gap, radius, rate, trust)
        else
            difference = vec(whitened_difference(factor.root, half_difference))
            lambda, axis = curvature_axis(difference, vec(noise))
            stacked, step = pair_stack(factor.root, factor.precision, lambda, axis, rate, trust)
        end
        moved_mean, next_precision, next_root = dense_update(mean, factor.root, stacked, local_gradient, step, mean_trust)
        return (; next_mean=moved_mean, factor=(; root=next_root, precision=next_precision), entropy=unit_entropy(next_root))
    end

    # The Adam step of a structured station on its terms, in the coordinates
    # [mean; log_scale; vec(loading)], bounded by BRM's trust region. `moments`
    # holds the station's Adam moments and its count of steps.
    structured_step(mean, factor, moments, local_gradient, half_difference, noise, beta1, beta2, rate, rank_step,
            clip_multiplier) = begin
        d = length(mean)
        gradient = structured_gradient(factor.log_scale, factor.loading, local_gradient, vec(half_difference),
            noise[1:d], noise[d+1:end])
        x = vcat(mean, factor.log_scale, vec(factor.loading))
        proposed, moment, variance, steps, did_clip = structured_adam(factor.log_scale, factor.loading, x, gradient,
            moments.moment, moments.variance, moments.count, beta1, beta2, rate, rank_step, clip_multiplier)
        trusted = structured_trust(factor.log_scale, factor.loading, x, proposed)
        next_log_scale, next_loading = trusted[d+1:2*d], reshape(trusted[2*d+1:end], size(factor.loading))
        return (; next_mean=trusted[1:d], factor=(; log_scale=next_log_scale, loading=next_loading), moment, variance,
            count=steps, did_clip, entropy=global_logdet(next_log_scale, next_loading) / 2)
    end

    # The Adam step of a station's control logits. They move in exploration
    # only. `own` holds the station's logits with their Adam moments, count and
    # rate.
    control_step(own, gradient, whiten, beta1, beta2) = begin
        taken = own.count + 1
        next_logits, logit_moment, logit_variance = adam(own.logits, own.moment, own.variance, gradient, beta1, beta2,
            1 - beta1^taken, 1 - beta2^taken, own.rate)
        if length(own.logits) == 0 || whiten
            next_logits, logit_moment, logit_variance, taken = own.logits, own.moment, own.variance, own.count
        end
        return (; logits=next_logits, moment=logit_moment, variance=logit_variance, count=taken)
    end

    # What the fit records of the iterate of station i: its mean, the log of
    # its marginal standard deviations, its centering controls and its
    # coupling. It reads the logits and the coupling as they stand.
    station_record(i, mean, factor) = begin
        if bucket.structured
            widths = [marginal_logsd(factor.log_scale[c], factor.loading[c, :]) for c in eachindex(mean)]
        else
            widths = dense_logsd(factor.precision)
        end
        controls = [centering_control(x) for x in stations.logits[:, i]]
        if isnothing(coupling)
            return vcat(mean, widths, controls)
        else
            tied, stepped_tie = bucket.rows[:, i], coupling.loading[:, :, i]
            widths[tied] = [marginal_logsd(widths[tied[a]], stepped_tie[a, :]) for a in eachindex(tied)]
            return vcat(mean, widths, controls, vec(stepped_tie))
        end
    end

    # Every selected station steps on its terms. A slot reads and writes the
    # entries of its own station and of its own slot only, and no other value
    # goes from one slot to the next. The selected slots of a batch hold
    # distinct stations, so the slots may run together; the build works that
    # out, and until it does the loop runs in order.
    #
    # `terms` is what `batch_terms` returned for this batch. `count` is the
    # number of the iteration within the polishing phase.
    batch_step!(; terms, batch, whiten, positive, polish, history, count, rate, trust, mean_trust,
            structured_rate, structured_rank, coupling_rate, beta1, beta2, clip_multiplier) = begin
        B, d = length(batch.index), size(stations.mean, 1)
        old_entropy = stations.entropy[batch.index]
        records = zeros(bucket.record_width, B)
        finite = fill(true, B)

        for k in eachindex(batch.index)
            batch.mask[k] || continue
            i = batch.index[k]
            mean = stations.mean[:, i]
            factor = station_factor(i)
            next_mean = mean
            next = factor

            if bucket.structured
                noise = batch.normals[:, k]
                moments = (; moment=optimizer.moment[:, i], variance=optimizer.variance[:, i], count=optimizer.count[i])
                stepped = structured_step(mean, factor, moments, terms.local_gradient[:, k], terms.half_difference[:, :, k],
                    noise, beta1, beta2, structured_rate, structured_rank, clip_multiplier)
                next_mean = stepped.next_mean
                next = stepped.factor
                stations.log_scale[:, i], stations.loading[:, :, i] = next.log_scale, next.loading
                optimizer.moment[:, i], optimizer.variance[:, i] = stepped.moment, stepped.variance
                optimizer.count[i] = stepped.count
                optimizer.clipped[i] += stepped.did_clip
                stations.entropy[i] = stepped.entropy
                finite[k] = finite[k] & all(isfinite.(stepped.moment)) & all(isfinite.(stepped.variance)) &
                    all(isfinite.(next.log_scale)) & all(isfinite.(next.loading))
            elseif size(stations.mean, 1) > 0
                noise = batch.normals[:, :, k]
                stepped = dense_step(mean, factor, terms.local_gradient[:, k], terms.half_difference[:, :, k],
                    terms.curvature[:, :, k], noise, positive, rate, trust, mean_trust)
                next_mean = stepped.next_mean
                next = stepped.factor
                stations.root[:, :, i], stations.precision[:, :, i] = next.root, next.precision
                stations.entropy[i] = stepped.entropy
                finite[k] = finite[k] & all(isfinite.(next.root)) & all(isfinite.(next.precision))
            end
            stations.mean[:, i] = next_mean
            finite[k] = finite[k] & all(isfinite.(next_mean)) & isfinite(stations.entropy[i])

            if !isnothing(control)
                own = (; logits=stations.logits[:, i], moment=control.moment[:, i], variance=control.variance[:, i],
                    count=control.count[i], rate=control.rate[i])
                moved = control_step(own, terms.control_gradient[:, k], whiten, beta1, beta2)
                stations.logits[:, i], control.moment[:, i] = moved.logits, moved.moment
                control.variance[:, i], control.count[i] = moved.variance, moved.count
                # An infinite logit is BRM's exact centred or noncentred boundary.
                finite[k] = finite[k] & !any(isnan.(moved.logits)) & all(isfinite.(moved.moment)) &
                    all(isfinite.(moved.variance))
            end

            # The coupling steps along the station's slope in its coordinates,
            # less the baseline, with the factor from before the station's step
            # (src/svi_coupling.jl). `tie` is the coupling's loading from
            # before its step.
            if !isnothing(coupling)
                tie = coupling.loading[:, :, i]
                link = _station_coupling(tie, coupling.noise[:, i], coupling.updates[i], bucket.rows[:, i], bucket.structured,
                    bucket.scaled, bucket.subset)
                # The coupling's text calls a structured factor's loading `low_rank`.
                if bucket.structured
                    before = (; log_scale=factor.log_scale, low_rank=factor.loading)
                else
                    before = factor
                end
                step!(link; gradient=terms.local_gradient[:, k] .- terms.baseline[:, k], zeta=terms.zeta[:, k],
                    factor=before, rate=coupling_rate, trust=bucket.trust)
                coupling.loading[:, :, i], coupling.noise[:, i] = link.loading, link.noise
                coupling.updates[i] = link.updates
                finite[k] = finite[k] & all(isfinite.(link.loading)) & all(isfinite.(link.noise))
            end

            # Polishing averages what the visit read: the station's mean, factor
            # and coupling from before its step. A station that was not visited
            # since its average last moved catches up by the weight.
            if polish
                previous = count - 1
                weight = (previous - average.through[i]) / max(1, previous)
                average.mean[:, i] = weighted_average(average.mean[:, i], mean, weight)
                if bucket.structured
                    average.log_scale[:, i] = weighted_average(average.log_scale[:, i], factor.log_scale, weight)
                    average.loading[:, :, i] = weighted_average(average.loading[:, :, i], factor.loading, weight)
                else
                    average.covariance[:, :, i] = weighted_average(average.covariance[:, :, i],
                        unit_covariance(factor.precision), weight)
                end
                if !isnothing(coupling)
                    average.coupling[:, :, i] = weighted_average(average.coupling[:, :, i], tie, weight)
                end
                average.through[i] = previous
            end

            # The iterate after the step.
            if history
                records[:, k] = station_record(i, next_mean, next)
            end
        end

        # A sum over the slots is taken after the loop, on the per-slot results.
        entropy_change = ifelse.(batch.mask, stations.entropy[batch.index] .- old_entropy, 0.0)
        return (; entropy_change, records, finite)
    end
end

# ---- The step of the globals -----------------------------------------------

# One Adam step of the global factor along `slope`, the slope of the batch's
# weighted terms in the draw from `epsilon` and `eta`. `totals` is `nothing`,
# or for each global the sums of its reader sites' precisions and pulls after
# this batch's visit, zero for a global that the minibatch estimates.
#
# The moments have their final length from the first iteration, n + r for a
# loading of r columns: the last r entries belong to the step of the mean along
# the loading's columns, which exploration does not take. They stay zero until
# `whiten` is true.
@kernel _global_step!(factor; slope, totals, epsilon, eta, weights, rate, whiten, rank_step, sd_bound, beta1, beta2,
        clip_multiplier) = begin
    mean, log_scale, loading = factor.mean, factor.log_scale, factor.loading
    D, r = length(mean), size(loading, 2)
    entropy_diagonal, entropy_loading = global_entropy(log_scale, loading)
    gradient = global_gradient(slope, epsilon, eta, exp.(log_scale), entropy_diagonal, entropy_loading)
    if !isnothing(totals)
        # A sparse global takes its readers from their sites, after the slopes
        # of the reparameterized draw and of the entropy.
        of_mean, of_log_scale = gradient[1:D], gradient[D+1:2*D]
        of_loading = reshape(gradient[2*D+1:end], size(loading))
        moved = [site_gradient(mean[p], log_scale[p], totals.precision[p], totals.pull[p], of_mean[p], of_log_scale[p])
                 for p in eachindex(mean)]
        gradient = vcat([m.mean for m in moved], [m.log_scale for m in moved],
            vec(site_loading_gradient(loading, totals.precision, of_loading)))
    end

    # Exploration steps the mean in absolute units, the later phases in units
    # of exp(log_scale).
    mean_scale = ifelse.(whiten, exp.(log_scale), 1.0)
    step_scale = global_step_scale(log_scale, loading, mean_scale, rank_step)
    n = length(step_scale)
    own = step_scale .* gradient
    if size(loading, 2) > 0
        if whiten
            along = global_mean_projection(loading, gradient[1:D])
        else
            along = zeros(r)
        end
        scaled = vcat(own, along)
    else
        scaled = own
    end

    # Adam's variance bounds the step from the second step on.
    count = factor.step_count
    bounded = clip_gradient(scaled, factor.variance, 1 - beta2^count, batch_clip(weights, clip_multiplier))
    factor.clipped += ifelse((count > 0) & any(scaled .!= bounded), 1, 0)
    direction = ifelse.(count > 0, bounded, scaled)
    factor.step_count = count + 1
    step, factor.moment, factor.variance = adam(zero(direction), factor.moment, factor.variance, direction, beta1, beta2,
        1 - beta1^factor.step_count, 1 - beta2^factor.step_count, rate)

    x = vcat(mean, log_scale, vec(loading)) .+ step_scale .* step[1:n]
    next_mean = x[1:D]
    if size(loading, 2) > 0 && whiten
        next_mean = next_mean .+ global_mean_displacement(loading, step[n+1:end], rate)
    end
    factor.mean = next_mean
    factor.log_scale, factor.loading = bound_sd(x[D+1:2*D], reshape(x[2*D+1:n], size(loading)), sd_bound)
end

# For each global: the sums of its reader sites after this batch's visit, or
# zero for a global that the minibatch estimates. `slot[p]` is the sparse
# coordinate of global p, or 0.
@kernel _site_totals(precision_sum, pull_sum, slot) = begin
    sparse = slot .> 0
    at = max.(slot, 1)
    precision = ifelse.(sparse, precision_sum[at], 0.0)
    pull = ifelse.(sparse, pull_sum[at], 0.0)
end

# ---- The fit ---------------------------------------------------------------

# The fit, with the parts named at the head of this file. Beside them it
# holds the global factor (`factor`, with Adam's moments, `step_count` and
# `clipped`), its running averages (`average`), the sum of the stations'
# entropies (`entropy_sum`) and `refused`, which is true once an iteration was
# refused. The lists `buckets`, `models`, `stations`, `couplings`, `controls`,
# `optimizers`, `averages`, `plans` and `priors` have one entry per group.
#
# `frozen` is `nothing`, or the fixed Gaussian law of the globals of a window
# that keeps them: its `mean`, and BRM's prepared factors of its covariance
# under the names of BRM's kernels (`scale`, `V`, `lower`, `logdet_cov`).
# `site_tables` holds the arrays of the reader sites and
# `site_slot[p]` the sparse coordinate of global p or 0; both are `nothing`
# without sites. `drawn` holds the storage of the readers' draws: `offset`
# has one entry per station that the model names and is read at
# `model.owners[i]`, and `values` holds the draws of the slots in turn.
# `packed_tables` and `shared_plans` belong to packed fields: the table of
# each field, and the plan of the conditionals of its shared states.
# `swept_tables` and `sections` belong to learned field centering: the table
# and the section of each field. Every iteration replaces a section as a
# whole, so the section that a fit starts from holds every field that the
# sweep's `prepare!` assigns, in the shapes of a batch's plan
# (src/svi_sweep.jl). A fit has fields of one kind or none, and what it does
# not have is `nothing`.
@kernel _svi_fit(factor, average, entropy_sum, refused, buckets, models, stations, couplings, controls, optimizers,
        averages, plans, priors, frozen, site_tables, site_slot, drawn, packed_tables, shared_plans, swept_tables,
        sections) = begin
    groups = map(_group, buckets, models, stations, couplings, controls, optimizers, averages)
    targets = map(_stations, models, plans, priors)
    sites = isnothing(site_tables) ? nothing : _reader_sites(site_tables.precision, site_tables.pull, site_tables.seen,
        site_tables.precision_sum, site_tables.pull_sum, site_tables.offsets, site_tables.coordinate,
        site_tables.position)
    readers = isnothing(drawn) ? nothing : _field_readers(drawn.offset, drawn.values)
    packed = isnothing(packed_tables) ? nothing : map(_packed_field, packed_tables)
    sweeps = isnothing(swept_tables) ? nothing : map(_field_sweep, swept_tables, sections)

    # Every array of a record, or of a list, at the entry t of its last axis.
    at(record, t) = map(x -> selectdim(x, ndims(x), t), record)

    # One iteration. `batches[n]` is the batch as group n reads it, with that
    # group's normals. `sites_batch` holds the batch as the reader sites read
    # it, with their step and scale, or `nothing`. With fields, `draws[n]`
    # names the stations of group n that a field ties to the batch (`index`,
    # 0 in a padding slot), with their normals (`noise`, one column per slot);
    # `patterns` lists the patterns of each packed field; and with learned
    # field centering `section_plans` holds the plan of each field's section
    # and `visits` the stations that a field ties to each slot (`owner`,
    # `weight` and `active`, the slot on the last axis). A list that the fit
    # does not have is empty, and `visits` is `nothing`.
    # `settings` holds what is the same for a block of iterations and `rates`
    # what one iteration is given. `settings.polish` and `settings.history`
    # say which phase the fit is in: polishing keeps running averages, the
    # phases before it record the iterate.
    #
    # A term that is not finite refuses the iteration before a factor or an
    # optimizer changes, as BRM's native iteration does
    # (`_brm_svi_check_finite`): `refused` is set, the result names the term,
    # and every later iteration of the block returns at once. `finite` reports
    # the updated values, as the device program did before this text: an
    # update can overflow although every term was finite (`bound_sd` takes
    # exp(2 log_scale)).
    iteration!(; batches, weights, epsilon, eta, sites_batch, draws, patterns, section_plans, visits, rates, settings) = begin
        (; whiten, positive, sd_bound, beta1, beta2, clip_multiplier, unit_trust, mean_trust, polish, history) = settings
        B, D = length(weights), length(factor.mean)
        elbo, finite, valid = 0.0, true, true
        refused_global_value, refused_global_gradient = false, false
        bad_value, bad_gradient = fill(false, B), fill(false, B)
        narrow_factor, narrow_slots, narrow_reader = false, fill(false, B), 0
        trials, globals_record, stations_record = fill(0, B), zeros(2 * D), zeros(record_width, B)
        if refused
            return (; elbo, finite, valid, refused_global_value, refused_global_gradient, refused_station_value=bad_value,
                refused_station_gradient=bad_gradient, narrow_factor, narrow_slots, narrow_reader, trials,
                globals=globals_record, stations=stations_record)
        end

        g = global_draw(factor.mean, factor.log_scale, factor.loading, epsilon, eta)
        narrow_factor = narrow_geometry(factor.log_scale, factor.loading)

        # One draw of every station that a field ties to the batch, and what
        # the fields read at the global draw, before any term. `frame` is what
        # the term of a station reads of it. A draw reads the factor and the
        # coupling of a station as its group holds them now: entry n of
        # `stations` and of `couplings` is what group n has stepped.
        if !isnothing(packed)
            prepared = prepare_packed_fields!(readers, packed; buckets, models, stations, couplings, draws, patterns,
                globals=g, epsilon, eta)
            frame, valid, narrow_reader = (; laws=prepared.laws), prepared.valid, prepared.narrow
        elseif !isnothing(sweeps)
            prepared = prepare_field_sweeps!(sweeps, readers; buckets, models, stations, couplings, draws, targets,
                plans=section_plans, globals=g, epsilon, eta)
            frame, valid, narrow_reader = (; joint=prepared.joint, visits), prepared.valid, prepared.narrow
        else
            frame = nothing
        end

        # The global term: the model's, or the fixed law of a window that
        # keeps the globals, and what the fields add for their shared states.
        # The model is the same for every group.
        if isnothing(frozen)
            shared = global_term(targets[1], g)
        else
            shared = frozen_global_term(targets[1], g, frozen)
        end
        global_value, global_slope = shared.value, shared.slope
        if !isnothing(packed) || !isnothing(sweeps)
            # A field's routine adds into a record of zeros that is made here.
            field_slopes = (; globals=zero(g), point=zeros(0), logits=zeros(0))
            if !isnothing(packed)
                global_value += add_packed_fields!(field_slopes, packed; laws=frame.laws, plans=shared_plans,
                    owner=0, globals=g, point=zeros(0), readers)
            else
                global_value += shared_sweep_term!(field_slopes, sweeps)
            end
            global_slope = global_slope .+ field_slopes.globals
        end

        # The terms of the stations. A slot belongs to one group, so the sums
        # over the groups put each station's terms at its slot, in batch order.
        visited = map((group, target, batch) -> batch_terms(group; g, anchor=factor.mean, batch, epsilon, eta,
            coupling_rate=rates.coupling_rate, target, packed, readers, sweeps, frame), groups, targets, batches)
        value, slope = zeros(B), zeros(D, B)
        for (group, bucket, target, batch, terms) in zip(groups, buckets, targets, batches, visited)
            # A dense station on an orthogonal design can re-optimize a copy of
            # its factor at the draw before the globals step on its slope
            # (src/svi_newton_copies.jl). Only the slope in the globals is
            # replaced: the station's own step, its coupling update, its
            # control logits and the ELBO keep the terms above.
            score = terms.global_gradient
            if bucket.copies
                newton = _newton_copies(terms.global_gradient)
                tried = reoptimize!(newton; g, batch=batch.index, mask=batch.mask, means=terms.center,
                    roots=group.stations.root[:, :, batch.index], values=terms.value, gradients=terms.local_gradient,
                    curvatures=terms.curvature, positive, normals=batch.extra_normals, logits=terms.logits,
                    neighbor_plus=terms.neighbor_plus, neighbor_minus=terms.neighbor_minus, group, target, packed,
                    readers, sweeps, frame)
                score = newton.scores
                trials .+= ifelse.(batch.mask, tried, 0)
            end
            value .+= ifelse.(batch.mask, terms.value, 0.0)
            slope .+= ifelse.(transpose(batch.mask), score, 0.0)
            narrow_slots = narrow_slots .| (terms.narrow .& batch.mask)
            bad_value = bad_value .| (batch.mask .& .!terms.finite_value)
            bad_gradient = bad_gradient .| (batch.mask .& .!terms.finite_gradient)
        end
        refused_global_value, refused_global_gradient = !isfinite(global_value), !all(isfinite.(global_slope))

        # Before anything changes a factor or an optimizer.
        if refused_global_value | refused_global_gradient | any(bad_value) | any(bad_gradient)
            refused = true
            return (; elbo, finite, valid, refused_global_value, refused_global_gradient, refused_station_value=bad_value,
                refused_station_gradient=bad_gradient, narrow_factor, narrow_slots, narrow_reader, trials,
                globals=globals_record, stations=stations_record)
        end

        # The stations step. A group without a station in the batch is skipped.
        entropy_change = zeros(B)
        for (group, bucket, batch, terms) in zip(groups, buckets, batches, visited)
            any(batch.mask) || continue
            stepped = batch_step!(group; terms, batch, whiten, positive, polish, history, count=rates.count,
                rate=rates.unit_rate, trust=unit_trust, mean_trust, structured_rate=rates.structured_rate,
                structured_rank=rates.structured_rank, coupling_rate=rates.coupling_rate, beta1, beta2, clip_multiplier)
            entropy_change .+= stepped.entropy_change
            finite = finite & all(stepped.finite)
            stations_record .+= vcat(stepped.records, zeros(record_width - bucket.record_width, B))
        end
        entropy_sum += sum(entropy_change)

        # The reader sites of the batch's stations, in batch order, with each
        # station's slope in the globals at the draw (src/svi_sites.jl). The
        # slope includes the centering transform of each reader. The visit
        # reads the global factor from before its step.
        if isnothing(sites)
            totals = nothing
        else
            visit!(sites; batch=sites_batch.batch, mean=factor.mean, log_scale=factor.log_scale, draw=g, epsilon,
                gradient=slope, step=sites_batch.step, scale=sites_batch.scale)
            totals = _site_totals(sites.precision_sum, sites.pull_sum, site_slot)
        end

        # The globals step on the global term's slope plus the batch's weighted
        # slopes: half the weight, because a station's slope is summed over
        # each antithetic pair. A sparse global keeps the global term's slope
        # alone and takes its readers from their sites.
        batch_slope = global_slope .+ slope * (weights ./ 2)
        if !isnothing(sites)
            batch_slope = ifelse.(site_slot .> 0, global_slope, batch_slope)
        end
        batch_value = global_value + sum(weights .* value)
        _global_step!(factor; slope=batch_slope, totals, epsilon, eta, weights, rate=rates.rate, whiten,
            rank_step=rates.rank_step, sd_bound, beta1, beta2, clip_multiplier)

        # The ELBO that the trace records: the batch's value, the stations'
        # entropies and half the log determinant of the stepped global factor.
        elbo = batch_value + entropy_sum + global_logdet(factor.log_scale, factor.loading) / 2
        finite = finite & all(isfinite.(factor.mean)) & all(isfinite.(factor.log_scale)) &
            all(isfinite.(factor.loading)) & all(isfinite.(factor.moment)) & all(isfinite.(factor.variance)) &
            isfinite(entropy_sum) & isfinite(elbo)

        # Polishing averages the stepped global factor.
        if polish
            average.mean = running_average(average.mean, factor.mean, rates.count)
            average.log_scale = running_average(average.log_scale, factor.log_scale, rates.count)
            average.loading = running_average(average.loading, factor.loading, rates.count)
        end
        if history
            widths = [marginal_logsd(factor.log_scale[p], factor.loading[p, :]) for p in eachindex(factor.mean)]
            globals_record = vcat(factor.mean, widths)
        end
        return (; elbo, finite, valid, refused_global_value, refused_global_gradient, refused_station_value=bad_value,
            refused_station_gradient=bad_gradient, narrow_factor, narrow_slots, narrow_reader, trials,
            globals=globals_record, stations=stations_record)
    end

    # A block of T iterations. Iteration t reads the entries at t of the last
    # axis of every draw, and writes the entries at t of every result.
    block!(; batches, weights, epsilon, eta, sites_batch, draws, patterns, section_plans, visits, rates, settings) = begin
        B, T, D = size(weights, 1), size(weights, 2), length(factor.mean)
        trace = (; elbo=zeros(T), finite=fill(true, T), valid=fill(true, T),
            refused_global_value=fill(false, T), refused_global_gradient=fill(false, T),
            refused_station_value=fill(false, B, T), refused_station_gradient=fill(false, B, T),
            narrow_factor=fill(false, T), narrow_slots=fill(false, B, T), narrow_reader=fill(0, T),
            trials=fill(0, B, T), globals=zeros(2 * D, T), stations=zeros(record_width, B, T))
        for t in 1:T
            row = iteration!(; batches=map(batch -> at(batch, t), batches), weights=weights[:, t],
                epsilon=epsilon[:, t], eta=eta[:, t], sites_batch=isnothing(sites_batch) ? nothing : at(sites_batch, t),
                draws=map(draw -> at(draw, t), draws), patterns=at(patterns, t),
                section_plans=map(plan -> at(plan, t), section_plans), visits=isnothing(visits) ? nothing : at(visits, t),
                rates=map(x -> x[t], rates), settings)
            trace.elbo[t], trace.finite[t], trace.valid[t] = row.elbo, row.finite, row.valid
            trace.refused_global_value[t], trace.refused_global_gradient[t] = row.refused_global_value, row.refused_global_gradient
            trace.refused_station_value[:, t], trace.refused_station_gradient[:, t] = row.refused_station_value, row.refused_station_gradient
            trace.narrow_factor[t], trace.narrow_slots[:, t], trace.narrow_reader[t] = row.narrow_factor, row.narrow_slots, row.narrow_reader
            trace.trials[:, t], trace.globals[:, t], trace.stations[:, :, t] = row.trials, row.globals, row.stations
        end
        return trace
    end
end

# ---- What this text needs that RKM does not have yet ------------------------
#
# The spelling follows the nine constructs that the port adds to the front
# end, as decided on 23 December (design/svi-source.md). This text uses, by
# their numbers:
#
# 1. a list of parts: the `map` and the loops over `zip(groups, ...)`, with a
#    part that is skipped on a value (`any(batch.mask) || continue`);
# 2. a part that an equation declares, with its methods (`groups`, `targets`,
#    `sites`, `readers`, `packed`, `sweeps`), and a state built inside an
#    update (`newton` with `reoptimize!`, `link` with `step!`);
# 3. a state whose methods change nothing (`_stations`);
# 4. a branch decided at build: on a constant of a bucket
#    (`bucket.structured`), on whether a part or a table is there
#    (`isnothing(coupling)`, `isnothing(packed)`, `isnothing(frozen)`), and on
#    a size (`d == 0`, `d > 0`, `r > 0`, `length(own.logits) == 0`);
# 5. a method called in the cell of a comprehension (`point_term`);
# 8. a read and a write at a vector of indices, and a write into an array that
#    a record holds (`stations.root[:, :, i] = next.root`,
#    `trace.elbo[t] = row.elbo`);
#
# and `map` over a record with `selectdim(x, ndims(x), t)` (`at`).
#
# Beyond the nine, as decided on 23 December (all six taken; each goes with
# the commit of the construct named):
#
# - a part, or a list of parts, is an argument of a method of another part or
#   of a routine, by position or by keyword, and is handed on any number of
#   times (`target`, `packed`, `readers`, `sweeps` to `batch_terms`,
#   `station_terms` and `point_term`). It is the same part and no copy. A
#   state built in an update is handed a part too (the group to `reoptimize!`
#   of `newton`). Refused: a part assigned to another name in an update,
#   stored in a record, or returned. Construct 2;
# - a method without `!`, and so a cell, may call a routine with `!` that
#   writes only into a name of the caller's own (`added` in `point_term`,
#   for `add_packed_fields!`; `station_sweep_term!` changes nothing it is
#   given). The build goes by what the call can write, not by the `!`, and
#   refuses a cell whose call writes a field of a part or an argument.
#   Construct 5;
# - an entry of a list of parts at a literal index is that part
#   (`targets[1]`). Any other index is refused, also an integer given in
#   `constants`, which no text here needs. Construct 1;
# - a part that is there or not by a choice of the build
#   (`sites = isnothing(site_tables) ? nothing : _reader_sites(...)`), with
#   fields of a record of its holder as inputs. Construct 4;
# - entry n of the fit's lists `stations`, `couplings`, `controls`,
#   `optimizers` and `averages` is the input of that name of group n, the
#   same quantity. So the fields read `stations` and `couplings` of the fit,
#   and a caller names the fit's lists as outputs;
# - a name that the body of a loop over a list of parts assigns first
#   (`score`, `newton`, `tried`, `stepped`) belongs to that pass of the body
#   and may have another shape for each part. It is not read after the loop.
#   A name assigned before the loop is the method's and keeps one shape.
#   Construct 1.
#
# From the same reading, for which no line of this text changes: a
# slice inside an expression in a round (`terms.local_gradient[:, k] .-
# terms.baseline[:, k]`) and `x[i] += v` do not build in RKM 0.1.91 and are
# repaired in the front end; and the build calls the rounds of a counted loop
# `count` and `index`, which a state's input of that name breaks. No state of
# this text has such an input: `count` of `batch_step!` is an argument and
# `count` of `_global_step!` a name of its text, and the build's names avoid
# both.
#
# The loop of `batch_step!` runs in order until ReactiveKernels can run the
# rounds of such a loop together (decided on 23 December: an author
# writes nothing). The loop of `batch_terms` stays in
# order: one station at a time, around the mapped design points.
#
# Open where the pieces meet, to settle when they first run:
#
# - `reoptimize!` of src/svi_newton_copies.jl calls a bound `station_terms`
#   with four arguments, and with five with neighbor values, and reads its
#   results by position. With this text it takes the group and what the group
#   hands on, and reads the results by name:
#
#       at_plus = station_terms(group, g, plus, label, logit, j; target, packed, readers, sweeps, frame)
#       value_plus, local_plus, global_plus = at_plus.values, at_plus.point_slopes, at_plus.global_slopes
#
#   and with `sweep` also `around_plus = at_plus.neighbors`. Its text names the
#   neighbor values among its arguments and ends with `return trials`. That
#   file is in the module and tested, so the change is made with the run after
#   the pin move.
# - `structured` and `subset` of `_station_coupling` (src/svi_coupling.jl) are
#   bare constants, one value for the whole build. A fit with dense and
#   structured groups needs them per group, as conditions on what `step!` is
#   given, which the build decides (construct 4 includes a comparison of two
#   sizes): `subset` is `length(rows) < length(gradient)`, and `structured`
#   is known from the factor. The coupling's text reads a structured
#   factor's loading as `low_rank`, this text and the fields' as `loading`.
#   Changed with the same run.
# - A fit with learned field centering and a baseline needs two derivatives of
#   the terms' `station_pull` in one build: without the mapped values of
#   fields for the baseline, and with them for the sweep's term. A bound name
#   is one kernel, so they have two names: `station_pull_slope` and
#   `swept_pull_slope` (src/svi_station_terms.jl).
# - The names that a method without `!` assigns. In RKM 0.1.91 they are fields
#   of the state, shared by its methods. `point_term`, `station_terms` and
#   `batch_terms` are written as if such a name lives for one call, as in the
#   terms' centering text, and that is the decided rule: such a method owns
#   the names it assigns, one set for each call. The front end gets it in
#   a commit of its own, which this text needs before it is first built.
# - Where a BRM kernel returns several numbers without names
#   (`dense_update`, `structured_adam`), this text reads them by position in
#   one destructuring; `site_gradient` it reads by name. RKM names them once
#   where it wraps the kernel.
# - The phase values `polish`, `history` and `whiten` are inputs here. A build
#   may fix them, which gives the programs of today.
# - This text does not compute the bits of the Python, and need not
#   (decided on 23 December: equal digits are no condition of a landing). The terms
#   of a station ask the model for its slope where the Python differentiates
#   through the model in one pass, so they agree to rounding. Three more
#   places can differ at a signed zero: a padding slot is skipped where the
#   Python multiplies its terms by a weight of zero; in exploration with a
#   loading the Python adds a displacement of zeros to the mean; and the
#   coupled mean is formed as `mean[rows] + V ζ` here and as
#   `mean + (0 + V ζ)` at the rows there. The check is
#   test/brm_svi_iteration.jl against BRM's native iteration, within the
#   tolerance that file states.
