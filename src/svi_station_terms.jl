# The global term and the station terms of a minibatch SVI fit.
#
# Not yet included by the module (see src/svi_centering.jl).
#
# The model is the target. It supplies three functions of its joint point,
# which holds the globals and the packed coordinates of every station:
#
#     global_logdensity(joint)            the log density of the globals,
#     station_logdensity(joint, owner)    the log density of one station,
#     model_values(joint)                 the constrained values that centering reads.
#
# The term of station i at the globals g and its learned point z is the
# model's density in the coordinates the optimizer works on:
#
#     f_i(g, z) = log p_i(g, y) + log |∂y/∂z|,      y = T(z; g, c),  c = centering_control(logits).
#
# A station with a carried prior adds that prior at the point z′ it had in the
# previous window, which follows from y at the controls of that window:
#
#     f_i(g, z) += log |∂z′/∂y| + log q_i(z′; g).
#
# The stations of a bucket have points of one layout. `model` says where the
# joint point holds the globals and each station (`global_entries`,
# `station_entries`), what the model calls each station (`owners`), and a
# `base` point for the entries that a term does not read. `plan` describes the
# cells that the bucket's stations center (src/svi_centering.jl), `prior` holds
# its carried priors, and either can be `nothing`. Tables have the station on
# the last axis, and indices start at 1.
#
# `prior.logits` holds the control logits a station had in the previous
# window, by cell. A cell that was packed then has the logit of its packed
# centering, -Inf for 0 and +Inf for 1, so its control is exactly that
# centering. `prior.coupling.columns` names the globals that the mean of a
# station's carried prior follows.
#
# `centering_control`, `carried_density`, `factor_precision`,
# `streaming_global` and `coupling_baseline` are BRM's kernels. BRM writes the
# slopes of the first two by hand (BayesianRegressionModels 0.3.146): the
# control's by its value, c (1 − c), which is exactly 0 at a logit of ±Inf, and
# the carried prior's in its point and in the coupled globals from its
# Gaussian, for reverse mode. A derivative through them has BRM's numbers.
#
# A derivative is built from a density in which every call is filled in. A
# generated module cannot take a kernel as an argument when it runs, so nothing
# that a density calls is handed to its derivative: the inputs of a derivative
# are numbers and tables. What the two densities of `_stations` call reaches
# them in these ways.
#
# - The model's three functions are bound by name where the density is built.
#   `global_logdensity` and `station_logdensity` give one number.
#   `model_values` gives the values by name, so it is bound as a kernel that is
#   prepared with those names, `prepare(values; want=(; scale=:scale, ...))`.
#   A kernel that gives its values by position cannot be read by name.
# - `centering_control` and `carried_density` are bound by name in the same
#   place, from BRM's table of kernels (`problem.kernels`), where they carry
#   their slopes. Each gives one value.
# - The centering is not handed in. `_stations` holds it: its equations build
#   it from `plan`, so the methods `centering_frame` and `recentered` are part
#   of the text of the density.
# - `model`, `prior` and the tables of `plan` are data: inputs of the density
#   that no derivative is taken for. Whether `plan`, `prior`, `prior.logits`
#   and `prior.coupling` are `nothing` is fixed when the density is built.
# - `_carried_unit` and `_with_field_values` are kernels of this package and
#   are called by name.

# The arrays of one station's carried prior, as BRM's
# `carried_density(point, coupled, prior)` takes them. A dense precision fills
# `precision` and `root`, a structured one `log_scale` and `loading`; the other
# two are `nothing`, and so is `coupling` without coupled globals.
@kernel _carried_unit(prior, station) = begin
    dense = isnothing(prior.log_scale)
    coupling = isnothing(prior.coupling) ? nothing :
        (; rows=prior.coupling.rows[:, station], weights=prior.coupling.weights[:, :, station],
           center=prior.coupling.center[:, station])
    unit = (; mean=prior.mean[:, station], coupling,
        precision=dense ? prior.precision[:, :, station] : nothing,
        root=dense ? prior.root[:, :, station] : nothing,
        log_scale=dense ? nothing : prior.log_scale[:, station],
        loading=dense ? nothing : prior.loading[:, :, station])
    return unit
end

@kernel _stations(model, plan, prior) = begin
    # The centering of the bucket's stations. A bucket without a plan calls
    # none of its methods.
    centering = _station_centering(plan)

    # The model's joint point at a draw of the globals. The entries of a
    # station keep the base point until the station fills them in.
    joint_point(globals) = begin
        joint = copy(model.base)
        joint[model.global_entries] = globals
        return joint
    end

    global_density(globals) = begin
        density = global_logdensity(joint_point(globals))
        return density
    end

    # The term of `station` at its learned point.
    station_density(globals, point, station, logits; sections=nothing, mapped=nothing) = begin
        joint = joint_point(globals)
        if isnothing(plan)
            packed, log_jacobian = point, zero(eltype(point))
        else
            frame = centering_frame(centering, globals, model_values(joint))
            controls = centering_control.(logits)
            packed, log_jacobian = recentered(centering, point, controls, frame; station, to_model=true)
        end
        joint[model.station_entries[:, station]] = packed
        # Learned field centering puts the mapped values of the fields in place (src/svi_sweep.jl).
        isnothing(mapped) || (joint = _with_field_values(joint, sections, mapped))
        density = station_logdensity(joint, model.owners[station]) + log_jacobian
        isnothing(prior) && return density

        previous = packed
        if !isnothing(plan) && !isnothing(prior.logits)
            previous_controls = centering_control.(prior.logits[:, station])
            previous, return_jacobian = recentered(centering, packed, previous_controls, frame;
                station, to_model=false)
            density += return_jacobian
        end
        coupled = isnothing(prior.coupling) ? nothing : globals[prior.coupling.columns[:, station]]
        density += carried_density(previous, coupled, _carried_unit(prior, station))
        return density
    end
end

# The derivatives of the terms. Each takes a density that is built, which is
# a method of `_stations` as one kernel with its calls filled in, and names the
# inputs it is differentiated in. The baseline of the coupling update takes the
# slope in the point alone (`active=:point`), and a model with learned field
# centering adds `:mapped`.
_global_density_slope(global_density) =
    ad_value_and_gradient_kernel(global_density, AutoEnzyme(); active=:globals, want=:density)
_station_density_slope(station_density; active=(:point, :globals, :logits)) =
    ad_value_and_gradient_kernel(station_density, AutoEnzyme(); active, want=:density)

# ---- The global term -------------------------------------------------------
#
# The global term of the model is `value, slope = global_density_slope(globals)`.

# The global term of a window whose globals keep a fixed Gaussian law
# N(mean, Σ). `frozen` holds BRM's prepared factors of Σ⁻¹ and log det Σ,
# under the names of BRM's kernels.
@kernel _frozen_global_term(globals, frozen) = begin
    deviation = globals .- frozen.mean
    pull = factor_precision(frozen.scale, frozen.V, frozen.lower, deviation)
    value, slope = streaming_global(deviation, pull, frozen.logdet_cov)
    return value, slope
end

# ---- The station terms -----------------------------------------------------

# One station at one design point: its term, with the slopes of the term in
# the station's point, in the globals and in the station's control logits.
@kernel _station_term(globals, point, station, logits) = begin
    value, slope = station_density_slope(globals, point, station, logits)
end

# One station at each of its design points, `points[:, j]`. The last axis of
# each result is the design point. The design points are a map, so they run
# together.
@kernel _station_point_terms(globals, points, station, logits) = begin
    terms = [_station_term(globals, points[:, j], station, logits) for j in axes(points, 2)]
    values = [t.value for t in terms]
    point_slopes = stack(t.slope.point for t in terms)
    global_slopes = stack(t.slope.globals for t in terms)
    logit_slopes = stack(t.slope.logits for t in terms)
end

# The station of every slot of a batch at each of its design points.
# `points[:, j, k]` is design point j of slot k, `batch[k]` the station of that
# slot and `logits[:, k]` its control logits. The last axis of each result is
# the slot. A padding slot holds a station as well, and gets its terms like any
# other slot.
#
# The stations run one after another. A step then holds the derivative of one
# station at its design points, and not of every station of the batch.
@kernel _station_terms(globals, points, batch, logits) = begin
    values = zeros(eltype(points), size(points, 2), length(batch))
    point_slopes = zero(points)
    global_slopes = zeros(eltype(points), length(globals), size(points, 2), length(batch))
    logit_slopes = zeros(eltype(points), size(logits, 1), size(points, 2), length(batch))
    for k in eachindex(batch)
        terms = _station_point_terms(globals, points[:, :, k], batch[k], logits[:, k])
        values[:, k] = terms.values
        point_slopes[:, :, k] = terms.point_slopes
        global_slopes[:, :, k] = terms.global_slopes
        logit_slopes[:, :, k] = terms.logit_slopes
    end
end

# ---- The baseline of the coupling update -----------------------------------

# The slope of a station's term in its point (`station_point_slope`, the
# derivative above with `active=:point`). A term that is not finite counts as
# zero.
@kernel _station_baseline(globals, point, station, logits) = begin
    value, slope = station_point_slope(globals, point, station, logits)
    baseline = coupling_baseline(value, slope)
end

# The baseline of the station of every slot at its mean, `means[:, k]`. The
# stations run one after another, as in the station terms.
@kernel _station_baselines(globals, means, batch, logits) = begin
    baselines = zero(means)
    for k in eachindex(batch)
        (; baseline) = _station_baseline(globals, means[:, k], batch[k], logits[:, k])
        baselines[:, k] = baseline
    end
end
