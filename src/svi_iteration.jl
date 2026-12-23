# One iteration of BRM's station-minibatched SVI, and a block of iterations
# (design/svi-source.md, pieces 4 and 5, with the optimizer step that
# src/minibatch_svi.jl composes today from 81 `step!` entries).
#
# Not yet included by the module, and never run. Written by reading `block`
# and `one` in `_build` and in `bind_buckets` of python/rkm_svi.py and
# `minibatch_svi_method`, which this text replaces together with the gather,
# scatter and one-line kernels of src/minibatch_svi.jl. What it needs that RKM
# does not have yet, and what is open where the pieces meet, is listed at the
# end of the file.
#
# The fit holds a Gaussian factor of the D globals,
#
#     g = mean + exp.(log_scale) .* ε + loading * η,
#
# with Adam's moments for the vector [mean; log_scale; vec(loading)], and one
# Gaussian factor per station. A station's factor has a mean and is either
# dense, with a precision and its lower root, or structured, with a log scale
# and a loading like the globals'. Stations are grouped by the shape of their
# arrays, because a device wants arrays of one shape. `fit.groups` is that
# list. It is fixed when the method is built. A group is a state with its
# methods (`_group`), and their text is the text for stations of any shape:
# `structured`, `orthogonal`, `copies` and `neighbors` are fixed per group when
# it is built, and so are its bindings.
#
# A group holds, under the names that the other pieces of this port read:
#
#     stations    mean, entropy, logits, and root and precision (dense) or
#                 log_scale and loading (structured)
#     control     Adam's moments, count and rate for the logits, or nothing
#     optimizer   Adam's moments, count and clip count of a structured factor
#     coupling    loading, noise and updates (src/svi_coupling.jl), or nothing
#     average     the running averages of the polishing phase, and the
#                 iteration `through` which each station's average has moved
#     bucket      tables fixed at build: the coupled rows and global columns
#                 of each station, the coupling's trust, whether the coupling
#                 update takes a baseline, the width of a station's record
#
# `stations.logits` has no rows for a group without learned centering.
#
# One iteration:
#
#  1. draws the globals,
#  2. with fields, draws every station that a field ties to the batch and
#     evaluates the fields' laws at the draw,
#  3. evaluates the global term at the draw, and the term of every selected
#     station at the points of its design, one station at a time,
#  4. changes no factor and no optimizer if one of those terms is not finite,
#  5. lets every selected station step on its own terms, from the factor it was
#     drawn from,
#  6. visits the reader sites of the batch's stations, in batch order,
#  7. steps the globals on the weighted slopes of the batch,
#  8. records the ELBO and, by phase, the running averages or the iterate.
#
# Conventions. The last axis of an array is the station of a group or the slot
# of a batch, and in a block of iterations the iteration. Indices start at 1.
# A batch has B slots in the caller's order. Group n reads the slots through
# `batches[n]`: `index[k]` is the station of slot k within the group and
# `mask[k]` says whether slot k holds one of the group's stations. Where it
# does not, `index[k]` names a valid station, the weight is zero, and the slot
# is skipped.
#
# Bound by name where the method is built: BRM's kernels (`problem.kernels`),
# the two kernels of this file without methods (`_pair_terms` as `pair_terms`,
# `_site_totals` as `site_totals`), and what the model supplies through the
# other pieces of this port:
#
#     global_term(g, frame)                           value, slope
#     station_terms(g, points, station, logits, slot, frame)
#         values, point_slopes, global_slopes, logit_slopes, neighbors
#     station_baseline(g, mean, station, logits)      baseline
#     prepare_fields!(fields, groups; batches, g, epsilon, eta, inputs)
#         frame, valid, narrow
#
# `station_terms` is the terms of one station at the columns of `points`: the
# station term of src/svi_station_terms.jl (`station_term`, a method of the
# state of the group's stations) at each column, and with fields the part that
# src/svi_fields.jl or src/svi_sweep.jl add at `slot` from `frame`. It is the
# binding that `reoptimize!` of src/svi_newton_copies.jl calls.
# `station_baseline` is the baseline of the same file. `station` is the index
# of the station within its group: the binding knows what the model calls it.
# `frame` is `nothing` without fields, and `neighbors` is read only with
# learned field centering. This text holds the loop over the slots of a batch.

# What one station contributes from its terms at the J pairs of its design:
# its value and its slope in its own coordinates, averaged over the 2J points;
# its slope in the globals, summed over each pair and averaged over the pairs;
# half the difference of the slopes in its coordinates, which estimates the
# curvature; and its slope in its control logits, averaged over the 2J points.
# (`_brm_svi_unit_design_terms`. It replaces `_svi_design_terms` and
# `_svi_center_gradient` of src/minibatch_svi.jl, with names for the results.
# A method calls it as `pair_terms`.)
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

# A group of stations of one shape, with the parts named at the head of this
# file. Its methods are the text for stations of any shape. Four constants of
# the group's build choose among them:
#
#     structured   the factors are diagonal plus low rank, not dense
#     orthogonal   dense stations with coordinates, on an orthogonal design
#     copies       the stations re-optimize a copy of their factor
#     neighbors    with learned field centering: a station's terms come with
#                  the terms of its neighbors
#
# A loop, a branch that the build decides and a call of a bound name stand in
# a method of a state (design/svi-source.md, design point 18). The names that
# the methods assign belong to the group, so no two methods use one name for
# two things.
@kernel _group(bucket, stations, coupling, control, optimizer, average) = begin
    # The factor of station i, as BRM's kernels take it.
    station_factor(i) = begin
        if structured
            return (; log_scale=stations.log_scale[:, i], loading=stations.loading[:, :, i])
        else
            return (; root=stations.root[:, :, i], precision=stations.precision[:, :, i])
        end
    end

    # The points of one slot's design around `center`: the columns of `plus`
    # and `minus` are antithetic pairs. A dense station on an orthogonal design
    # has d pairs, any other station one. A station without coordinates has no
    # factor and keeps the columns it is given.
    slot_design(center, factor, noise) = begin
        d = length(center)
        design = noise
        if structured
            offsets = reshape(structured_offset(factor.log_scale, factor.loading, noise[1:d], noise[d+1:end]), d, 1)
        elseif d == 0
            offsets = noise
        else
            if orthogonal
                design = unit_design(noise)
            end
            offsets = unit_offset(factor.root, design)
        end
        plus, minus = antithetic_pair(center, offsets)
        return (; plus, minus, design)
    end

    # The terms of the selected stations at the global draw `g`. Nothing of
    # the group is changed. The stations run one at a time, which bounds the
    # memory of a step; the design points of one station run together, inside
    # `station_terms`. `anchor` is the mean of the global factor, where the
    # baseline of the coupling update is taken.
    batch_terms(; g, anchor, batch, epsilon, eta, positive, frame) = begin
        B, d, D = length(batch.index), size(stations.mean, 1), length(g)
        if structured
            pairs = 1
        else
            pairs = size(batch.normals, 2)
        end
        value, local_gradient, global_gradient = zeros(B), zeros(d, B), zeros(D, B)
        half_difference, curvature, center = zeros(d, pairs, B), zeros(d, d, B), zeros(d, B)
        logits = stations.logits[:, batch.index]
        control_gradient = zero(logits)
        zeta = zeros(0, B)
        if !isnothing(coupling)
            zeta = zeros(size(coupling.loading, 2), B)
        end
        baseline = zeros(d, B)
        neighbor_plus, neighbor_minus = zeros(pairs, B), zeros(pairs, B)
        finite_value, finite_gradient, narrow = fill(true, B), fill(true, B), fill(false, B)

        for k in eachindex(batch.index)            # in order: one station at a time
            batch.mask[k] || continue
            i = batch.index[k]
            at = station_factor(i)
            # BRM's diagonal-plus-low-rank kernels hold only while this is false.
            if structured
                narrow[k] = narrow_geometry(at.log_scale, at.loading)
            end

            # With a coupling the station is drawn around its mean given the
            # globals' draw: the coupled rows are shifted by V ζ.
            around = stations.mean[:, i]
            if !isnothing(coupling)
                rows = bucket.rows[:, i]
                zeta[:, k] = coupling_noise(epsilon, bucket.columns[:, i], eta)
                around[rows] = coupled_mean(around[rows], coupling.loading[:, :, i], zeta[:, k])
                if bucket.baseline
                    baseline[:, k] = station_baseline(anchor, stations.mean[:, i], i, logits[:, k])
                end
            end
            center[:, k] = around

            if structured
                noise = batch.normals[:, k]
            else
                noise = batch.normals[:, :, k]
            end
            points = slot_design(around, at, noise)
            at_plus = station_terms(g, points.plus, i, logits[:, k], k, frame)
            at_minus = station_terms(g, points.minus, i, logits[:, k], k, frame)
            summed = pair_terms(at_plus, at_minus)
            value[k], local_gradient[:, k], global_gradient[:, k] = summed.value, summed.local_gradient, summed.global_gradient
            half_difference[:, :, k], control_gradient[:, k] = summed.half_difference, summed.control_gradient
            finite_value[k], finite_gradient[k] = summed.finite_value, summed.finite_gradient
            if neighbors
                neighbor_plus[:, k], neighbor_minus[:, k] = at_plus.neighbors, at_minus.neighbors
            end
            if orthogonal
                curvature[:, :, k] = design_curvature(whitened_difference(at.root, summed.half_difference), points.design)
            end
        end

        # A dense station on an orthogonal design can re-optimize a copy of its
        # factor at the draw before the globals step on its slope
        # (src/svi_newton_copies.jl). Only the slope in the globals is replaced:
        # the station's own step, its coupling update, its control logits and
        # the ELBO keep the terms above. The neighbor values are read only with
        # learned field centering.
        trials = zero(batch.index)
        if copies
            copy = _newton_copies(global_gradient)
            trials = reoptimize!(copy; g, batch=batch.index, mask=batch.mask, means=center,
                roots=stations.root[:, :, batch.index], values=value, gradients=local_gradient, curvatures=curvature,
                positive, normals=batch.extra_normals, logits, neighbor_plus, neighbor_minus)
            global_gradient = copy.scores
        end
        return (; value, local_gradient, global_gradient, half_difference, curvature, control_gradient, zeta, baseline,
            finite_value, finite_gradient, narrow, trials)
    end

    # The Newton step of a dense station on its terms: its next mean, its next
    # factor and the entropy of that factor.
    dense_step(mean, at, local_gradient, half_difference, curvature, noise, positive, rate, trust, mean_trust) = begin
        if orthogonal
            gap, radius = orthogonal_gap(curvature, positive)
            stacked, step = orthogonal_stack(at.root, gap, radius, rate, trust)
        else
            difference = vec(whitened_difference(at.root, half_difference))
            lambda, axis = curvature_axis(difference, vec(noise))
            stacked, step = pair_stack(at.root, at.precision, lambda, axis, rate, trust)
        end
        moved_mean, next_precision, next_root = dense_update(mean, at.root, stacked, local_gradient, step, mean_trust)
        return (; next_mean=moved_mean, factor=(; root=next_root, precision=next_precision), entropy=unit_entropy(next_root))
    end

    # The Adam step of a structured station on its terms, in the coordinates
    # [mean; log_scale; vec(loading)], bounded by BRM's trust region. `moments`
    # holds the station's Adam moments and its count of steps.
    structured_step(mean, at, moments, local_gradient, half_difference, noise, beta1, beta2, rate, rank_step,
            clip_multiplier) = begin
        d = length(mean)
        gradient = structured_gradient(at.log_scale, at.loading, local_gradient, vec(half_difference), noise[1:d],
            noise[d+1:end])
        x = vcat(mean, at.log_scale, vec(at.loading))
        proposed, moment, variance, steps, did_clip = structured_adam(at.log_scale, at.loading, x, gradient,
            moments.moment, moments.variance, moments.count, beta1, beta2, rate, rank_step, clip_multiplier)
        trusted = structured_trust(at.log_scale, at.loading, x, proposed)
        next_log_scale, next_loading = trusted[d+1:2*d], reshape(trusted[2*d+1:end], size(at.loading))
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
        if whiten | (length(own.logits) == 0)
            next_logits, logit_moment, logit_variance, taken = own.logits, own.moment, own.variance, own.count
        end
        return (; logits=next_logits, moment=logit_moment, variance=logit_variance, count=taken)
    end

    # What the fit records of the iterate of station i: its mean, the log of
    # its marginal standard deviations, its centering controls and its
    # coupling. It reads the logits and the coupling as they stand.
    station_record(i, mean, at) = begin
        if structured
            widths = [marginal_logsd(at.log_scale[c], at.loading[c, :]) for c in eachindex(mean)]
        else
            widths = dense_logsd(at.precision)
        end
        controls = centering_control.(stations.logits[:, i])
        if isnothing(coupling)
            return vcat(mean, widths, controls)
        else
            tied, stepped_tie = bucket.rows[:, i], coupling.loading[:, :, i]
            widths[tied] = [marginal_logsd(widths[tied[a]], stepped_tie[a, :]) for a in eachindex(tied)]
            return vcat(mean, widths, controls, vec(stepped_tie))
        end
    end

    # Every selected station steps on its terms. A slot reads and writes the
    # entries of its own station only, and the selected slots of a batch hold
    # distinct stations, so the slots may run together.
    #
    # `terms` is what `batch_terms` returned for this batch. `count` is the
    # number of the iteration within the polishing phase.
    batch_step!(; terms, batch, whiten, positive, polish, history, count, rate, trust, mean_trust,
            structured_rate, structured_rank, coupling_rate, beta1, beta2, clip_multiplier) = begin
        B, d = length(batch.index), size(stations.mean, 1)
        old_entropy = stations.entropy[batch.index]
        records = zeros(bucket.record_width, B)
        finite = fill(true, B)

        for k in eachindex(batch.index)            # the slots may run together
            batch.mask[k] || continue
            i = batch.index[k]
            mean, at = stations.mean[:, i], station_factor(i)
            next_mean, next = mean, at

            if structured
                noise = batch.normals[:, k]
                moments = (; moment=optimizer.moment[:, i], variance=optimizer.variance[:, i], count=optimizer.count[i])
                stepped = structured_step(mean, at, moments, terms.local_gradient[:, k], terms.half_difference[:, :, k],
                    noise, beta1, beta2, structured_rate, structured_rank, clip_multiplier)
                next_mean, next = stepped.next_mean, stepped.factor
                stations.log_scale[:, i], stations.loading[:, :, i] = next.log_scale, next.loading
                optimizer.moment[:, i], optimizer.variance[:, i] = stepped.moment, stepped.variance
                optimizer.count[i] = stepped.count
                optimizer.clipped[i] += stepped.did_clip
                stations.entropy[i] = stepped.entropy
                finite[k] = finite[k] & all(isfinite.(stepped.moment)) & all(isfinite.(stepped.variance)) &
                    all(isfinite.(next.log_scale)) & all(isfinite.(next.loading))
            elseif d > 0
                noise = batch.normals[:, :, k]
                stepped = dense_step(mean, at, terms.local_gradient[:, k], terms.half_difference[:, :, k],
                    terms.curvature[:, :, k], noise, positive, rate, trust, mean_trust)
                next_mean, next = stepped.next_mean, stepped.factor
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
                link = _station_coupling(tie, coupling.noise[:, i], coupling.updates[i], bucket.rows[:, i])
                # The coupling's text calls a structured factor's loading `low_rank`.
                if structured
                    before = (; log_scale=at.log_scale, low_rank=at.loading)
                else
                    before = at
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
                if structured
                    average.log_scale[:, i] = weighted_average(average.log_scale[:, i], at.log_scale, weight)
                    average.loading[:, :, i] = weighted_average(average.loading[:, :, i], at.loading, weight)
                else
                    average.covariance[:, :, i] = weighted_average(average.covariance[:, :, i],
                        unit_covariance(at.precision), weight)
                end
                if !isnothing(coupling)
                    average.coupling[:, :, i] = weighted_average(average.coupling[:, :, i], tie, weight)
                end
                average.through[i] = previous
            end

            # The iterate after the step.
            if history
                row = station_record(i, next_mean, next)
                records[1:length(row), k] = row
            end
        end

        # A sum over the slots is taken after the loop, on the per-slot results.
        entropy_change = ifelse.(batch.mask, stations.entropy[batch.index] .- old_entropy, 0.0)
        return (; entropy_change, records, finite)
    end
end

# ---- The step of the globals -----------------------------------------------

# One Adam step of the global factor along `slope`, the slope of the batch's
# weighted terms in the draw from `epsilon` and `eta`. `readers` is `nothing`,
# or for each global the sums of its reader sites' precisions and pulls after
# this batch's visit, zero for a global that the minibatch estimates.
#
# The moments have their final length from the first iteration, n + r for a
# loading of r columns: the last r entries belong to the step of the mean along
# the loading's columns, which exploration does not take. They stay zero until
# `whiten` is true.
@kernel _global_step!(factor; slope, readers, epsilon, eta, weights, rate, whiten, rank_step, sd_bound, beta1, beta2,
        clip_multiplier) = begin
    mean, log_scale, loading = factor.mean, factor.log_scale, factor.loading
    D, r = length(mean), size(loading, 2)
    entropy_diagonal, entropy_loading = global_entropy(log_scale, loading)
    gradient = global_gradient(slope, epsilon, eta, exp.(log_scale), entropy_diagonal, entropy_loading)
    if !isnothing(readers)
        # A sparse global takes its readers from their sites, after the slopes
        # of the reparameterized draw and of the entropy.
        of_mean, of_log_scale = gradient[1:D], gradient[D+1:2*D]
        of_loading = reshape(gradient[2*D+1:end], size(loading))
        moved = [site_gradient(mean[p], log_scale[p], readers.precision[p], readers.pull[p], of_mean[p], of_log_scale[p])
                 for p in 1:D]
        gradient = vcat([m.mean for m in moved], [m.log_scale for m in moved],
            vec(site_loading_gradient(loading, readers.precision, of_loading)))
    end

    # Exploration steps the mean in absolute units, the later phases in units
    # of exp(log_scale).
    mean_scale = ifelse.(whiten, exp.(log_scale), 1.0)
    step_scale = global_step_scale(log_scale, loading, mean_scale, rank_step)
    n = length(step_scale)
    scaled = step_scale .* gradient
    if r > 0
        along = whiten ? global_mean_projection(loading, gradient[1:D]) : zeros(r)
        scaled = vcat(scaled, along)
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
    if (r > 0) & whiten
        next_mean = next_mean .+ global_mean_displacement(loading, step[n+1:end], rate)
    end
    factor.mean = next_mean
    factor.log_scale, factor.loading = bound_sd(x[D+1:2*D], reshape(x[2*D+1:n], size(loading)), sd_bound)
end

# For each global: the sums of its reader sites after this batch's visit, or
# zero for a global that the minibatch estimates. `slot[p]` is the sparse
# coordinate of global p, or 0.
@kernel _site_totals(sites, slot) = begin
    sparse = slot .> 0
    at = max.(slot, 1)
    precision = ifelse.(sparse, sites.precision_sum[at], 0.0)
    pull = ifelse.(sparse, sites.pull_sum[at], 0.0)
end

# ---- One iteration ---------------------------------------------------------

# `fit` holds the global factor (`factor`), the groups of stations (`groups`),
# the sum of the stations' entropies (`entropy_sum`), the reader sites or
# `nothing` (`sites`, with the table `site_slot`), the fields or `nothing`
# (`fields`), the running averages of the global factor (`average`) and
# `refused`, which is true once an iteration was refused.
#
# `batches[n]` is the batch as group n reads it, with that group's normals.
# `settings` holds what is the same for a block of iterations and `rates` what
# one iteration is given. `settings.polish` and `settings.history` say which
# phase the fit is in: polishing keeps running averages, the phases before it
# record the iterate.
#
# A term that is not finite refuses the iteration before a factor or an
# optimizer changes, as BRM's native iteration does (`_brm_svi_check_finite`):
# `refused` is set, the result names the term, and every later iteration of the
# block returns at once. `finite` reports the updated values, as the device
# program did before this text: an update can overflow although every term was
# finite (`bound_sd` takes exp(2 log_scale)).
@kernel svi_iteration!(fit; batches, weights, epsilon, eta, sites_batch, field_inputs, rates, settings) = begin
    (; whiten, positive, sd_bound, beta1, beta2, clip_multiplier, unit_trust, mean_trust, polish, history) = settings
    factor = fit.factor
    B, D = length(weights), length(factor.mean)
    bad_value, bad_gradient = fill(false, B), fill(false, B)
    narrow_slots, trials = fill(false, B), zeros(Int, B)
    globals_record, stations_record = zeros(2 * D), zeros(fit.record_width, B)
    refusal = (; global_value=false, global_gradient=false, station_value=bad_value, station_gradient=bad_gradient)
    narrow = (; factor=false, slots=narrow_slots, reader=0)
    if fit.refused
        return (; elbo=0.0, refusal, finite=true, valid=true, narrow, trials, globals=globals_record,
            stations=stations_record)
    end

    g = global_draw(factor.mean, factor.log_scale, factor.loading, epsilon, eta)
    narrow_factor = narrow_geometry(factor.log_scale, factor.loading)

    # One draw of every station that a field ties to the batch, and the
    # fields' laws at the draw, before any term.
    frame, valid, narrow_reader = nothing, true, 0
    if !isnothing(fit.fields)
        frame, valid, narrow_reader = prepare_fields!(fit.fields, fit.groups; batches, g, epsilon, eta, inputs=field_inputs)
    end

    # The terms. A slot belongs to one group, so the sums over the groups put
    # each station's terms at its slot, in batch order.
    global_value, global_slope = global_term(g, frame)
    visited = map((group, batch) -> batch_terms(group; g, anchor=factor.mean, batch, epsilon, eta, positive, frame),
        fit.groups, batches)
    value, slope = zeros(B), zeros(D, B)
    for (terms, batch) in zip(visited, batches)
        value .+= ifelse.(batch.mask, terms.value, 0.0)
        slope .+= ifelse.(transpose(batch.mask), terms.global_gradient, 0.0)
        narrow_slots = narrow_slots .| (terms.narrow .& batch.mask)
        trials .+= ifelse.(batch.mask, terms.trials, 0)
        bad_value = bad_value .| (batch.mask .& .!terms.finite_value)
        bad_gradient = bad_gradient .| (batch.mask .& .!terms.finite_gradient)
    end
    refusal = (; global_value=!isfinite(global_value), global_gradient=!all(isfinite.(global_slope)),
        station_value=bad_value, station_gradient=bad_gradient)
    narrow = (; factor=narrow_factor, slots=narrow_slots, reader=narrow_reader)

    # Before anything changes a factor or an optimizer.
    if refusal.global_value | refusal.global_gradient | any(bad_value) | any(bad_gradient)
        fit.refused = true
        return (; elbo=0.0, refusal, finite=true, valid, narrow, trials, globals=globals_record, stations=stations_record)
    end

    # The stations step. A group without a station in the batch is skipped.
    finite = true
    entropy_change = zeros(B)
    for (group, batch, terms) in zip(fit.groups, batches, visited)
        any(batch.mask) || continue
        stepped = batch_step!(group; terms, batch, whiten, positive, polish, history, count=rates.count,
            rate=rates.unit_rate, trust=unit_trust, mean_trust, structured_rate=rates.structured_rate,
            structured_rank=rates.structured_rank, coupling_rate=rates.coupling_rate, beta1, beta2, clip_multiplier)
        entropy_change .+= stepped.entropy_change
        finite = finite & all(stepped.finite)
        stations_record[1:size(stepped.records, 1), :] .+= stepped.records
    end
    fit.entropy_sum += sum(entropy_change)

    # The reader sites of the batch's stations, in batch order, with each
    # station's slope in the globals at the draw (src/svi_sites.jl). The slope
    # includes the centering transform of each reader. The visit reads the
    # global factor from before its step.
    readers = nothing
    if !isnothing(fit.sites)
        visit!(fit.sites; batch=sites_batch.batch, mean=factor.mean, log_scale=factor.log_scale, draw=g, epsilon,
            gradient=slope, step=sites_batch.step, scale=sites_batch.scale)
        readers = site_totals(fit.sites, fit.site_slot)
    end

    # The globals step on the global term's slope plus the batch's weighted
    # slopes: half the weight, because a station's slope is summed over each
    # antithetic pair. A sparse global keeps the global term's slope alone and
    # takes its readers from their sites.
    batch_slope = global_slope .+ slope * (weights ./ 2)
    if !isnothing(fit.sites)
        batch_slope = ifelse.(fit.site_slot .> 0, global_slope, batch_slope)
    end
    batch_value = global_value + sum(weights .* value)
    _global_step!(factor; slope=batch_slope, readers, epsilon, eta, weights, rate=rates.rate, whiten,
        rank_step=rates.rank_step, sd_bound, beta1, beta2, clip_multiplier)

    # The ELBO that the trace records: the batch's value, the stations'
    # entropies and half the log determinant of the stepped global factor.
    elbo = batch_value + fit.entropy_sum + global_logdet(factor.log_scale, factor.loading) / 2
    finite = finite & all(isfinite.(factor.mean)) & all(isfinite.(factor.log_scale)) &
        all(isfinite.(factor.loading)) & all(isfinite.(factor.moment)) & all(isfinite.(factor.variance)) &
        isfinite(fit.entropy_sum) & isfinite(elbo)

    # Polishing averages the stepped global factor.
    if polish
        fit.average.mean = running_average(fit.average.mean, factor.mean, rates.count)
        fit.average.log_scale = running_average(fit.average.log_scale, factor.log_scale, rates.count)
        fit.average.loading = running_average(fit.average.loading, factor.loading, rates.count)
    end
    if history
        widths = [marginal_logsd(factor.log_scale[p], factor.loading[p, :]) for p in 1:D]
        globals_record = vcat(factor.mean, widths)
    end
    return (; elbo, refusal, finite, valid, narrow, trials, globals=globals_record, stations=stations_record)
end

# A block of T iterations. Iteration t reads the entries at t of the last axis
# of every draw, and writes the entries at t of every result.
@kernel svi_block!(fit; batches, weights, epsilon, eta, sites_batch, field_inputs, rates, settings) = begin
    B, T, D = size(weights, 1), size(weights, 2), length(fit.factor.mean)
    at(x, t) = selectdim(x, ndims(x), t)
    elbo, finite, valid = zeros(T), fill(true, T), fill(true, T)
    refused_global_value, refused_global_gradient = fill(false, T), fill(false, T)
    refused_station_value, refused_station_gradient = fill(false, B, T), fill(false, B, T)
    narrow_factor, narrow_slots, narrow_reader = fill(false, T), fill(false, B, T), zeros(Int, T)
    trials, globals, stations = zeros(Int, B, T), zeros(2 * D, T), zeros(fit.record_width, B, T)
    for t in 1:T
        row = svi_iteration!(fit; batches=map(batch -> map(x -> at(x, t), batch), batches), weights=weights[:, t],
            epsilon=epsilon[:, t], eta=eta[:, t], sites_batch=map(x -> at(x, t), sites_batch),
            field_inputs=map(x -> at(x, t), field_inputs), rates=map(x -> x[t], rates), settings)
        elbo[t], finite[t], valid[t] = row.elbo, row.finite, row.valid
        refused_global_value[t], refused_global_gradient[t] = row.refusal.global_value, row.refusal.global_gradient
        refused_station_value[:, t], refused_station_gradient[:, t] = row.refusal.station_value, row.refusal.station_gradient
        narrow_factor[t], narrow_slots[:, t], narrow_reader[t] = row.narrow.factor, row.narrow.slots, row.narrow.reader
        trials[:, t], globals[:, t], stations[:, :, t] = row.trials, row.globals, row.stations
    end
    return (; elbo, finite, valid, refused_global_value, refused_global_gradient, refused_station_value,
        refused_station_gradient, narrow_factor, narrow_slots, narrow_reader, trials, globals, stations)
end

# ---- What this text needs that RKM does not have yet ------------------------
#
# From the front-end series on the authoring bundle (design/svi-source.md,
# design point 7):
#
# - a loop over a list of parts that is fixed when the method is built
#   (`for (group, batch, terms) in zip(fit.groups, batches, visited)`, and
#   the `map` over the same list), with a part that is skipped on a value of
#   the batch (`any(batch.mask) || continue`);
# - a state built inside an update and stepped by a called update (`copy` with
#   `reoptimize!`, `link` with `step!`);
# - a called update whose state is a part of the caller's state
#   (`_global_step!(factor; ...)`, `visit!(fit.sites; ...)`), and a method of
#   a state that is one of a list of the caller's parts
#   (`batch_terms(group; ...)`, `batch_step!(group; ...)`);
# - a branch that the build decides. Today that is a branch on one constant
#   of the build or on its negation, and every other condition builds both
#   arms. This text also asks whether a part is there (`isnothing(coupling)`,
#   `isnothing(control)`, `isnothing(fit.sites)`, `isnothing(fit.fields)`,
#   `isnothing(readers)`), a size (`d == 0` and `d > 0` of a group, `r > 0`
#   of the global factor) and a flag of a table of the build
#   (`bucket.baseline`). The arms of each have different shapes or read a
#   part that is not there, so none can be a choice between two values;
# - a comprehension inside an update, a read and a write at a vector of
#   indices, a write to a slice whose right-hand side is computed in the same
#   statement, and a write into an array that a record of the state holds
#   (`stations.root[:, :, i] = next.root`).
#
# From ReactiveKernels 0.2.257 (its note of 23 December 01:35 on its todo
# `0ms6k11`):
#
# - the slot loop of `batch_step!` as one map with one masked write per array
#   (`independent = true`). The spelling of that statement in an RKM text is
#   ReactiveKernelMethods:math-authoring's to choose; until it exists the
#   comment at the loop says it;
# - the loop of `batch_terms` in order, as `fori_loop` around the mapped
#   design points of one station, with one traced derivative per call site.
#
# Open where the pieces meet, to settle when they first run:
#
# - `station_terms` takes the slot and `frame` here and names its results.
#   `reoptimize!` calls the same binding with four arguments, and with five
#   with neighbor values, and reads its results by position. `reoptimize!`
#   also reads the neighbor values without naming them in its signature, and
#   names `trials` only among the outputs of its build; a call from this text
#   needs both said in its text.
# - `prepare_fields!` stands for `prepare_packed_fields!` of src/svi_fields.jl
#   or `prepare_field_sweeps!` of src/svi_sweep.jl, which take the groups'
#   parts as lists (`buckets`, `stations`, `couplings`) and the readers' draws.
# - The coupling's text reads a structured factor's loading as `low_rank`,
#   this text and the fields' as `loading`.
# - Where a BRM kernel returns several numbers without names
#   (`site_gradient`, `dense_update`, `structured_adam`), RKM names them once
#   where it wraps the kernel; the text above reads `site_gradient` by name
#   and the others by position in one destructuring.
# - The phase values `polish`, `history` and `whiten` are inputs here. A build
#   may fix them, which gives the programs of today.
# - How a block reads the entries at t of every array of a record (`at`).
# - Three places where a bit can differ from the Python. With one group and
#   neither sites nor fields the Python does not mask the terms of a padding
#   slot: it multiplies them by a weight of zero, and this text skips the slot.
#   In exploration with a loading the Python adds a displacement of zeros to
#   the mean, and this text adds nothing. The coupled mean is formed as
#   `mean[rows] + V ζ` here and as `mean + (0 + V ζ)` at the rows there. Each
#   can differ only at a signed zero. The digests of test/brm_svi_iteration.jl
#   decide.
