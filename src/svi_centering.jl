# Learned centering of the stations of a minibatch SVI fit.
#
# A cell is a coordinate of a station that has a location μ and a log scale ℓ.
# Its centering c lies between 0 and 1: at c = 0 the coordinate is
# standardized, at c = 1 it is the model's own value. Moving a cell from
# centering a to centering b:
#
#     T(x) = b μ + (x − a μ) exp((b − a) ℓ),      log |T′(x)| = (b − a) ℓ.
#
# The optimizer works on a station's point with every cell at the control it
# learns, c = centering_control(logit), which is BRM's kernel. The model reads
# packed coordinates, where the model fixes the centering: 0 for the margins of
# a block of random effects, 1 for the elements of an authored Gaussian vector
# (a law).
#
# A plan describes the cells of the stations of one bucket. Its tables have the
# station on the last axis. Indices start at 1. `plan.families`, `plan.blocks`
# and `plan.laws` are lists that are fixed when the method is built.
#
# `names` has the same lists with what the build decides by: what chooses a
# value of the model or a part of a list. The build gives it under `constants`
# alone, since no value of the run is a name:
#
#     names.families[f]:  scale, correlation    the name of a value of the model, or `nothing`
#                         margins[k].scale      such a name for each margin whose scale is a value of its own
#                         spectral              whether the scales are those of a Gaussian process
#     names.blocks[b]:    places                for each family its place among those that a station of the block
#                                               can belong to, or `nothing`; `plan.blocks[b].choice` has a station's place
#                         correlated            whether its margins are correlated
#     names.laws[l]:      mean, scale           the names of two values of the model
#
# The `margins` of a family are `nothing` in both tables where one value of the
# model holds the scales of all margins. Otherwise they list the margins that
# the model has a value for, `plan.families[f].margins[k].place` says which each
# is, and the others keep `known_scales`.
#
# The two are apart because a method hands `plan` whole to a derivative, which
# takes numbers and arrays. What else the build decides: whether an entry is
# `nothing` (a name above, `family.stratum`, `family.known_correlation`),
# whether a value of the model is one number (`mean isa Number`), and the
# direction of a move, which a caller writes as the literal `to_model=true` or
# `to_model=false`.

# A kernel outside a state holds equations only. What branches on the plan or
# loops over one of its lists is a method of the state that holds the plan.

using LinearAlgebra: tril      # src/svi_fields.jl calls it

# One cell, or a vector of cells that do not read each other, moved from
# centering `from` to centering `to`.
@kernel _center_cells(x, from, to, location, log_scale) = begin
    log_jacobian = (to .- from) .* log_scale
    value = to .* location .+ (x .- from .* location) .* exp.(log_jacobian)
    return value, log_jacobian
end

# ---- The cells of one station ----------------------------------------------
#
# The methods change nothing. The kernel that holds a centering builds it from
# the plan in its own equations and calls a method with it first:
# `recentered(centering, point, controls, frame; station, to_model)`.
@kernel _station_centering(plan, names) = begin
    # ---- What the cells read at a draw of the globals ----------------------
    #
    # `values` are the model's constrained values by name.

    # The scale of each margin of a family of random effects. The model holds
    # them in one value, by stratum for a stratified family, or in one value
    # per margin. A margin without a model value has a known scale.
    family_scales(values, family, reads) = begin
        if isnothing(reads.margins)
            scales = isnothing(family.stratum) ? values[reads.scale] : values[reads.scale][family.stratum, :]
        else
            scales = copy(family.known_scales)
            for (margin, value) in zip(family.margins, reads.margins)
                scales[margin.place] = isnothing(family.stratum) ? values[value.scale] :
                    values[value.scale][family.stratum]
            end
        end
        return scales
    end

    # The factor L of a family's correlation: the model's, a known one, or none.
    family_correlation(values, family, reads) = begin
        L = isnothing(reads.correlation) ? family.known_correlation :
            isnothing(family.stratum) ? values[reads.correlation] : values[reads.correlation][:, :, family.stratum]
        return L
    end

    # The natural factor of a family: the scales s of its margins, or
    # diag(s) L. The spectral scales of a Gaussian process have a soft floor:
    # a small s reads as s + floor.
    natural_factor(values, family, reads) = begin
        scales = family_scales(values, family, reads)
        floored = reads.spectral ? ifelse.(scales .> plan.exact_scale, scales, scales .+ plan.scale_floor) : scales
        L = family_correlation(values, family, reads)
        factor = isnothing(L) ? floored : floored .* L
        return factor
    end

    centering_frame(globals, values) = (; globals, values,
        factors=map((family, reads) -> natural_factor(values, family, reads), plan.families, names.families))

    # ---- The moves ---------------------------------------------------------

    # Cells moved from their learned centering `control` to their packed
    # centering `packed`, or back.
    moved_cells(x, control, packed, location, log_scale; to_model) = begin
        from, to = to_model ? (control, packed) : (packed, control)
        (; value, log_jacobian) = _center_cells(x, from, to, location, log_scale)
        return (; value, log_jacobian)
    end

    # The margins of a block with a correlation, one after another. Margin j is
    # located at its population location plus what the earlier margins explain,
    #
    #     μ_j = m_j + Σ_{k<j} A[j, k] y_k,      y the block's packed coordinates,
    #
    # and it is scaled by A[j, j].
    correlated_cells(x, controls, population, factor; to_model) = begin
        moved = zero(x)
        log_jacobian = 0.0
        # What the margins so far explain of each margin: at margin j, the sum over k < j.
        explained = zero(x)
        for j in eachindex(x)
            cell = moved_cells(x[j], controls[j], 0, population[j] + explained[j], log(factor[j, j]); to_model)
            moved[j] = cell.value
            log_jacobian += cell.log_jacobian
            explained += factor[:, j] .* (to_model ? cell.value : x[j])
        end
        return moved, log_jacobian
    end

    # The factor of the family that `station` belongs to, of those that a
    # station of the block can. With one such family there is nothing to choose.
    station_factor(frame, block, reads, station) = begin
        factor = nothing
        for (candidate, place) in zip(frame.factors, reads.places)
            if !isnothing(place)
                factor = isnothing(factor) ? candidate :
                    ifelse.(block.choice[station] .== place, candidate, factor)
            end
        end
        return factor
    end

    # The margins of one block of random effects of `station`.
    block_cells(point, controls, frame, block, reads; station, to_model) = begin
        x, control = point[block.positions[:, station]], controls[block.cells[:, station]]
        population = block.constant[:, station] .+ block.location[:, :, station] * frame.globals
        factor = station_factor(frame, block, reads, station)
        if reads.correlated
            moved, change = correlated_cells(x, control, population, factor; to_model)
            return moved, change
        end
        (; value, log_jacobian) = moved_cells(x, control, 0, population, log.(factor); to_model)
        return value, sum(log_jacobian)
    end

    # The elements of one authored Gaussian vector of `station`. A mean or scale
    # that is one number is shared by every element.
    law_cells(point, controls, frame, law, reads; station, to_model) = begin
        x, control = point[law.positions[:, station]], controls[law.cells[:, station]]
        mean, scale = frame.values[reads.mean], frame.values[reads.scale]
        elements = law.elements[:, station]
        location = mean isa Number ? mean : mean[elements]
        log_scale = log.(scale isa Number ? scale : scale[elements])
        (; value, log_jacobian) = moved_cells(x, control, 1, location, log_scale; to_model)
        return value, sum(log_jacobian)
    end

    # The point of `station` with every cell moved, and the log Jacobian of the
    # move. `controls` holds the control of each cell on the learned side.
    recentered(point, controls, frame; station, to_model) = begin
        moved = copy(point)
        log_jacobian = 0.0
        for (block, reads) in zip(plan.blocks, names.blocks)
            moved[block.positions[:, station]], change = block_cells(point, controls, frame, block, reads; station, to_model)
            log_jacobian += change
        end
        for (law, reads) in zip(plan.laws, names.laws)
            moved[law.positions[:, station]], change = law_cells(point, controls, frame, law, reads; station, to_model)
            log_jacobian += change
        end
        return moved, log_jacobian
    end
end
