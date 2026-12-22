# Learned centering of the stations of a minibatch SVI fit.
#
# Not yet included by the module: the text uses constructs that the generators
# do not have yet (design/svi-source.md, needs A, C, D, H and J).
#
# A cell is a coordinate of a station that has a location μ and a log scale ℓ.
# Its centering c lies between 0 and 1: at c = 0 the coordinate is
# standardized, at c = 1 it is the model's own value. Moving a cell from
# centering a to centering b:
#
#     T(x) = b μ + (x − a μ) exp((b − a) ℓ),      log |T′(x)| = (b − a) ℓ.
#
# The optimizer works on a station's point with every cell at the control it
# learns, c = control(logit). The model reads packed coordinates, where the
# model fixes the centering: 0 for the margins of a block of random effects,
# 1 for the elements of an authored Gaussian vector (a law).
#
# A plan describes the cells of the stations of one bucket. Its tables have the
# station on the last axis. Indices start at 1. `plan.families`, `plan.blocks`
# and `plan.laws` are lists that are fixed when the method is built.
# `centering_control` is BRM's kernel.

# One cell, or a vector of cells that do not read each other, moved from its
# learned centering `control` to its packed centering or back.
@kernel _center_cells(x, control, packed, location, log_scale, to_model) = begin
    from, to = to_model ? (control, packed) : (packed, control)
    log_jacobian = (to .- from) .* log_scale
    value = to .* location .+ (x .- from .* location) .* exp.(log_jacobian)
    return value, log_jacobian
end

# The control of a cell with its slope in the logit, written by its value. A
# logit of ±Inf fixes a cell at a boundary, and its slope there is exactly 0.
# The derivative of the formula would be NaN.
@kernel _control_and_slope(logit) = begin
    control = centering_control(logit)
    slope = control * (1 - control)
    return control, slope
end
_control_rule(control_and_slope) =
    scalar_derivative_rule(control_and_slope; primal=:control, partials=(logit=:slope,), name=:control)

# ---- What the cells read at a draw of the globals --------------------------
#
# `values` are the model's constrained values by name.

# The scale of each margin of a family of random effects. The model holds them
# in one value, by stratum for a stratified family, or in one value per margin.
# A margin without a model value has a known scale.
@kernel _family_scales(values, family) = begin
    scales = if isnothing(family.margin_scales)
        isnothing(family.stratum) ? values[family.scale] : values[family.scale][family.stratum, :]
    else
        [isnothing(name) ? known :
         isnothing(family.stratum) ? values[name] : values[name][family.stratum]
         for (name, known) in zip(family.margin_scales, family.known_scales)]
    end
    return scales
end

# The factor L of a family's correlation: the model's, a known one, or none.
@kernel _family_correlation(values, family) = begin
    L = isnothing(family.correlation) ? family.known_correlation :
        isnothing(family.stratum) ? values[family.correlation] : values[family.correlation][:, :, family.stratum]
    return L
end

# The natural factor of a family: the scales s of its margins, or diag(s) L.
# The spectral scales of a Gaussian process have a soft floor: a small s reads
# as s + floor.
@kernel _natural_factor(values, family, scale_floor, exact_scale) = begin
    scales = _family_scales(values, family)
    floored = family.spectral ? ifelse.(scales .> exact_scale, scales, scales .+ scale_floor) : scales
    L = _family_correlation(values, family)
    factor = isnothing(L) ? floored : floored .* L
    return factor
end

# ---- The cells of one station ----------------------------------------------
@kernel _station_centering(plan) = begin
    centering_frame(globals, values) = (; globals, values,
        factors=map(family -> _natural_factor(values, family, plan.scale_floor, plan.exact_scale), plan.families))

    # The margins of a block with a correlation, one after another. Margin j is
    # located at its population location plus what the earlier margins explain,
    #
    #     μ_j = m_j + Σ_{k<j} A[j, k] y_k,      y the block's packed coordinates,
    #
    # and it is scaled by A[j, j].
    correlated_cells(x, controls, population, factor; to_model) = begin
        moved = zero(x)
        log_jacobian = zero(eltype(x))
        below = tril(factor, -1)
        for j in eachindex(x)
            location = population[j] + dot(below[j, :], to_model ? moved : x)
            moved[j], change = _center_cells(x[j], controls[j], 0, location, log(factor[j, j]), to_model)
            log_jacobian += change
        end
        return moved, log_jacobian
    end

    # The margins of one block of random effects of `station`.
    block_cells(point, controls, frame, block; station, to_model) = begin
        x, control = point[block.positions[:, station]], controls[block.cells[:, station]]
        population = block.constant[:, station] .+ block.location[:, :, station] * frame.globals
        # The factors of the families that a station of this block can belong to.
        choices = stack(frame.factors[family] for family in block.families)
        if block.correlated
            return correlated_cells(x, control, population, choices[:, :, block.choice[station]]; to_model)
        end
        scales = choices[:, block.choice[station]]
        moved, changes = _center_cells(x, control, 0, population, log.(scales), to_model)
        return moved, sum(changes)
    end

    # The elements of one authored Gaussian vector of `station`. A mean or scale
    # that is one number is shared by every element.
    law_cells(point, controls, frame, law; station, to_model) = begin
        x, control = point[law.positions[:, station]], controls[law.cells[:, station]]
        mean, scale = frame.values[law.mean], frame.values[law.scale]
        elements = law.elements[:, station]
        location = mean isa Number ? mean : mean[elements]
        log_scale = log.(scale isa Number ? scale : scale[elements])
        moved, changes = _center_cells(x, control, 1, location, log_scale, to_model)
        return moved, sum(changes)
    end

    # The point of `station` with every cell moved, and the log Jacobian of the
    # move. `controls` holds the control of each cell on the learned side.
    recentered(point, controls, frame; station, to_model) = begin
        moved = copy(point)
        log_jacobian = zero(eltype(point))
        for block in plan.blocks
            moved[block.positions[:, station]], change = block_cells(point, controls, frame, block; station, to_model)
            log_jacobian += change
        end
        for law in plan.laws
            moved[law.positions[:, station]], change = law_cells(point, controls, frame, law; station, to_model)
            log_jacobian += change
        end
        return moved, log_jacobian
    end
end
