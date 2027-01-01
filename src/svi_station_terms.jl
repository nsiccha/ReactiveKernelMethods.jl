# The global term and the station terms of a minibatch SVI fit.
#
# The model is the target. It supplies value and gradient at its joint point,
# which holds the globals and the packed coordinates of every station, under
# four names (design/svi-source.md, point 3):
#
#     density, slope = global_logdensity_slope(joint)           the log density of the globals, and its slope in the joint point
#     density, slope = station_logdensity_slope(joint, owner)   the same for one station
#     values = model_values(joint)                              the constrained values that centering reads, by name
#     slope = model_values_slope(joint, weights)                the slope in the joint point of sum(weights .* values)
#
# No derivative of this text goes through the model.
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
# The slopes of the term are the chain rule around the model, in three steps.
#
# 1. `station_point` gives the joint point x that the model is asked at, and
#    what the text adds to the model's density there,
#    a = log |∂y/∂z| + log |∂z′/∂y| + log q_i. Both read the model's values v
#    at the globals, because centering reads them.
# 2. The model gives log p_i(x) and its slope there, the direction u.
# 3. `station_pull` is dot(x, u) + a with u held fixed. Its slope in an input
#    is (∂x/∂input)′ u + ∂a/∂input, which is the slope of the term in that
#    input at fixed v. The globals also move v: the model pulls the slope in v
#    back to the joint point, and its entries at the globals are added.
#
# The stations of a bucket have points of one layout. `model` says where the
# joint point holds the globals and each station (`global_entries`,
# `station_entries`), what the model calls each station (`owners`), and a
# `base` point for the entries that a term does not read. It is the one table
# that says so: the group of the stations and the field texts read the layout
# of the joint point from it (design/svi-source.md, point 20). `plan` describes
# the cells that the bucket's stations center (src/svi_centering.jl), `prior`
# holds its carried priors, and either can be `nothing`. Tables have the
# station on the last axis, and indices start at 1.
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
# `centering_control` takes one logit, and a text maps it over the logits of a
# station.
#
# What this text calls and does not define (design/svi-source.md, point 16):
#
# - The model's four names, BRM's kernels and the two derivatives
#   `station_pull_slope` and `swept_pull_slope` are the same for the whole
#   build. They are called by name and bound where a method is built.
# - Both derivatives are built from `station_pull` as one kernel in which
#   BRM's kernels are filled in (`_station_pull_slope` below).
#   `station_pull_slope` is the derivative of the term without the mapped
#   values of fields. `swept_pull_slope` is the derivative of the term with
#   them, which the sweep of learned field centering reads
#   (src/svi_sweep.jl); it also takes `sections` and `mapped` and gives a
#   slope in the mapped values. They are two kernels with different inputs,
#   and a bound name is one kernel, so each has its own name. Only a build
#   with learned field centering binds `swept_pull_slope`. With a baseline it
#   holds both, because the baseline leaves the mapped values out.
# - A derivative takes numbers and tables, so the method that calls it passes
#   `model`, `plan` and `prior` first. A bound name takes no keywords: its
#   arguments go by position, in the order of `station_pull`.
# - The centering is held: the equations of `_stations` build it from `plan`
#   and `names`.
# - Whether `plan`, `prior`, `prior.logits`, `prior.coupling` and the mapped
#   values of fields are `nothing` is fixed when a method is built. So is
#   `names`, the table that src/svi_centering.jl describes: the build gives it
#   under `constants` alone, also as `nothing` for a bucket without a plan. It
#   is no input, and a derivative does not take it.
# - Another text calls a method of `_stations` with the state first:
#   `station_term(target, globals, point, station, logits; sections, mapped)`,
#   `with_field_values(target, joint, sections, mapped)`. The fit holds one
#   `_stations` per group (src/svi_iteration.jl), and the group maps the term
#   over the points of a station's design.
# - A kernel outside a state holds equations only. What calls a bound name,
#   branches on a table or loops is a method of `_stations`.

using DifferentiationInterface: AutoEnzyme
using ReactiveKernels: ad_value_and_gradient_kernel

@kernel _stations(model, plan, prior, names) = begin
    shared = _svi_globals()
    # The centering of the bucket's stations, or none.
    centering = isnothing(plan) ? nothing : _station_centering(plan, names)

    # The model's joint point at a draw of the globals. The entries of a
    # station keep the base point until the station fills them in.
    joint_point(globals) = at_globals(shared, model.base, model.global_entries, globals)

    # The arrays of the carried prior of `station`, as BRM's
    # `carried_density(point, coupled, prior)` takes them. A dense precision
    # fills `precision` and `root`, a structured one `log_scale` and `loading`;
    # the other two are `nothing`, and so is `coupling` without coupled globals.
    carried_unit(station) = begin
        coupling = isnothing(prior.coupling) ? nothing :
            (; rows=prior.coupling.rows[:, station], weights=prior.coupling.weights[:, :, station],
               center=prior.coupling.center[:, station])
        unit = (; mean=prior.mean[:, station], coupling,
            precision=isnothing(prior.log_scale) ? prior.precision[:, :, station] : nothing,
            root=isnothing(prior.log_scale) ? prior.root[:, :, station] : nothing,
            log_scale=isnothing(prior.log_scale) ? nothing : prior.log_scale[:, station],
            loading=isnothing(prior.log_scale) ? nothing : prior.loading[:, :, station])
        return unit
    end

    # ---- The global term ---------------------------------------------------

    # The model's log density of the globals, with its slope in them. The
    # joint point holds the globals as they are, so the chain rule is a read.
    global_term(globals) = begin
        value, slope = global_density(shared, model.base, model.global_entries, globals)
        term = (; value, slope)
        return term
    end

    # The global term of a window whose globals keep a fixed Gaussian law
    # N(mean, Σ). `frozen` holds BRM's prepared factors of Σ⁻¹ and log det Σ,
    # under the names of BRM's kernels.
    frozen_global_term(globals, frozen) = begin
        value, slope = frozen_density(shared, globals, frozen.mean, frozen.scale, frozen.V,
            frozen.lower, frozen.logdet_cov)
        term = (; value, slope)
        return term
    end

    # ---- The term of one station -------------------------------------------

    # The joint point with the mapped values of every field at the entries of
    # the coordinates that stations own. `sections` and `mapped` have one entry
    # per field (src/svi_sweep.jl). It is a method of this state because the
    # derivative of the term goes through it.
    with_field_values(joint, sections, mapped) = begin
        placed = copy(joint)
        for (section, y) in zip(sections, mapped)
            for k in eachindex(y)
                section.plan.active[k] && section.owner[k] > 0 || continue
                placed[section.position[k]] = y[k]
            end
        end
        return placed
    end

    # BRM's control of each logit of a station. This is a loop because it
    # stands inside `station_pull`, which its derivative takes as one recipe.
    # There the JAX backend of ReactiveKernels 0.2.461 refuses a comprehension
    # over an array, and one over its indices that calls this kernel.
    controls_of(logits) = begin
        controls = zero(logits)
        for j in eachindex(logits)
            controls[j] = centering_control(logits[j])
        end
        return controls
    end

    # Step 1. The joint point that the model is asked at for `station` at its
    # learned point, and what the term adds to the model's density there: the
    # log Jacobians of centering and the carried prior. `values` are the
    # model's values at the globals, and `nothing` for a bucket without
    # centering. `unit` is `carried_unit(station)`, and `nothing` without a
    # carried prior. It is an input because BRM's rule for `carried_density`
    # takes it as data: a derivative must see that it depends on no slope.
    station_point(globals, point, station, logits, values, unit; sections=nothing, mapped=nothing) = begin
        joint = joint_point(globals)
        if isnothing(plan)
            packed = point
            added = 0.0
        else
            frame = centering_frame(centering, globals, values)
            controls = controls_of(logits)
            packed, added = recentered(centering, point, controls, frame; station, to_model=true)
        end
        joint[model.station_entries[:, station]] = packed
        # Learned field centering puts the mapped values of the fields in place.
        isnothing(mapped) || (joint = with_field_values(joint, sections, mapped))
        isnothing(prior) && return (; joint, added)

        previous = packed
        if !isnothing(plan) && !isnothing(prior.logits)
            previous_controls = controls_of(prior.logits[:, station])
            previous, return_jacobian = recentered(centering, packed, previous_controls, frame;
                station, to_model=false)
            added += return_jacobian
        end
        coupled = isnothing(prior.coupling) ? nothing : globals[prior.coupling.columns[:, station]]
        added += carried_density(previous, coupled, unit)
        return (; joint, added)
    end

    # Step 3, as the kernel that is differentiated. `direction` is the slope
    # of the model's density in its joint point and is held fixed.
    station_pull(globals, point, station, logits, values, unit, direction; sections=nothing, mapped=nothing) = begin
        (; joint, added) = station_point(globals, point, station, logits, values, unit; sections, mapped)
        pulled = dot(joint, direction) + added
        return pulled
    end

    # The term of `station` at its learned point, with its slopes in the
    # point, the globals and the control logits, and with learned field
    # centering also in the mapped values.
    # When the model is kernels, its two slopes are derivative kernels of them, and this text stays.
    station_term(globals, point, station, logits; sections=nothing, mapped=nothing) = begin
        base = joint_point(globals)
        values = isnothing(plan) ? nothing : model_values(base)
        unit = isnothing(prior) ? nothing : carried_unit(station)
        # 1. The point the model is asked at, and what the text adds to its density.
        (; joint, added) = station_point(globals, point, station, logits, values, unit; sections, mapped)
        # 2. The model.
        density, direction = station_logdensity_slope(joint, model.owners[station])
        # 3. The chain rule. With the mapped values of fields it is the second
        # derivative, which also takes the sections and the mapped values and
        # gives a slope in them.
        if !isnothing(mapped)
            pulled, pull_slope = swept_pull_slope(model, plan, prior, globals, point, station, logits, values,
                unit, direction, sections, mapped)
        else
            pulled, pull_slope = station_pull_slope(model, plan, prior, globals, point, station, logits, values,
                unit, direction)
        end
        value = density + added
        global_slope = pull_slope.globals
        if !isnothing(plan)
            # The globals also move the values that centering reads.
            through_values = model_values_slope(base, pull_slope.values)
            global_slope = global_slope .+ through_values[model.global_entries]
        end
        slope = isnothing(mapped) ? (; point=pull_slope.point, globals=global_slope, logits=pull_slope.logits) :
            (; point=pull_slope.point, globals=global_slope, logits=pull_slope.logits, mapped=pull_slope.mapped)
        return (; value, slope)
    end

    # ---- The baseline of the coupling update -------------------------------

    # The slope of a station's term in its point. A term that is not finite
    # counts as zero. The slope is read from the term, so that the three steps
    # are written once. The term is the one without the mapped values of
    # fields, also in a fit with learned field centering: the baseline leaves
    # the field term out, because it is noisy.
    station_baseline(globals, point, station, logits) = begin
        (; value, slope) = station_term(globals, point, station, logits)
        baseline = coupling_baseline(value, slope.point)
        return (; baseline)
    end
end

# The derivative of the term: `station_pull` of `_stations` as one kernel,
# differentiated in the inputs named. Its inputs are the tables `model`, `plan`
# and `prior` and then those of the method in their order. A bucket without
# centering has no values, so its build leaves `:values` out. The kernel that
# is made of a method has one result, named `result`.
#
# It builds both bound names, each from its own kernel of the method:
#
# - `station_pull_slope` from `station_pull` built without `sections` and
#   `mapped`, active in the inputs below;
# - `swept_pull_slope` from `station_pull` built with `sections` and `mapped`
#   as its last two inputs, active also in `:mapped`.
#
# The derivative stands in a kernel of one equation. Bound by itself it would
# be a function of the host, and a generated module would ask for it.
function _station_pull_slope(station_pull; active=(:point, :globals, :logits, :values))
    differentiated = ad_value_and_gradient_kernel(station_pull, AutoEnzyme(); active, want=:result)
    inputs = Tuple(getfield(station_pull, :have_names))
    definition = :(station_pull_slope($(inputs...)) = begin
        value, slope = differentiated($(inputs...))
    end)
    PureKernel(ReactiveKernels.KernelSpec(definition; mod=@__MODULE__, bindings=(; differentiated));
        have=inputs, want=(:value, :slope))
end

# ---- The term as a method of its own ------------------------------------------

# One bucket's stations, held by a kernel whose one method is the term of one
# station. The hand-written block (python/rkm_svi.py) calls the term this way
# until the iteration is generated. The iteration holds `_stations` itself.
@kernel _station_terms(model, plan, prior, names) = begin
    target = _stations(model, plan, prior, names)
    term_slopes(globals, point, station, logits) = begin
        term = station_term(target, globals, point, station, logits)
        value, point_slope = term.value, term.slope.point
        global_slope, logit_slope = term.slope.globals, term.slope.logits
        return value, point_slope, global_slope, logit_slope
    end
end

# That method for one bucket. `tables` are `model`, `plan` and `prior`, and
# `names` is what the build decides by. `target` binds the model's three names
# (`station_logdensity_slope`, `model_values`, `model_values_slope`). `values`
# is an example of the model's values, and `nothing` without centering.
# `globals`, `point` and `logits` are examples of one station's inputs.
function _svi_station_method(kernels, target; tables, names, values, globals, point, logits)
    (; model, plan, prior) = tables
    station, constants = 1, (; names)
    brm = (; kernels.centering_control, kernels.carried_density)
    # A kernel that chooses by what is `nothing` has no shape of its own.
    of_prior = isnothing(prior) ? (;) : (; carried_density=0.0)
    unit = isnothing(prior) ? nothing :
        run!(compile_state_transition(_stations, :carried_unit, (; tables..., station); constants, outputs=(:unit,))).unit
    pull = compile_state_transition(_stations, :station_pull,
        (; tables..., globals, point, station, logits, values, unit, direction=zero(model.base));
        bindings=brm, constants, hints=of_prior, outputs=(:pulled,))
    slopes = isnothing(plan) ? (; point, globals, logits) : (; point, globals, logits, values)
    station_pull_slope = _station_pull_slope(resolved_kernel(pull); active=keys(slopes))
    of_values = isnothing(plan) ? (;) : (; model_values=values, model_values_slope=model.base)
    compile_state_transition(_station_terms, :term_slopes, (; tables..., globals, point, station, logits);
        bindings=(; brm..., target..., station_pull_slope), constants,
        hints=(; station_logdensity_slope=(0.0, model.base), station_pull_slope=(0.0, slopes), of_prior..., of_values...),
        outputs=(:value, :point_slope, :global_slope, :logit_slope))
end
