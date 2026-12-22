# The Newton copies of BRM's station-minibatched SVI (design/svi-source.md,
# piece 2).
#
# The globals step on each station's score at their draw g. Before they do, a
# copy of the station's factor is re-optimized at g. From the station's own
# terms the copy takes Newton steps, and reads its terms after each step at a
# fresh design of 2d points. A step stands if its terms are finite and it does
# not lower the station's objective at g. The first step that does not stand
# ends the copy at the factor before it. The station's own factor is not
# touched: only its score is replaced, by the score at the last factor that
# stood.

# The mean of the values of an antithetic pair of designs.
@kernel _svi_pair_mean(plus, minus) = begin
    result = (sum(plus) + sum(minus)) / (2 * length(plus))
end

@kernel _newton_copies(scores) = begin
    # `scores[:, j]` is the score of the station `batch[j]` at its own factor,
    # which has the mean `means[:, j]` and the root `roots[:, :, j]`. Its other
    # terms there are `values[j]`, `gradients[:, j]` and `curvatures[:, :, j]`.
    # `normals[j, k, :, :]` gives the design of its k-th step, and `trials[j]`
    # counts the steps it tried. With `sweep`, a station's objective includes
    # the terms of its neighbors: `neighbor_plus[:, j]` and
    # `neighbor_minus[:, j]` at its own factor.
    reoptimize!(; g, batch, mask, means, roots, values, gradients, curvatures, positive, normals, logits) = begin
        trials = zero.(batch)
        for j in eachindex(batch)
            mask[j] || continue
            label = batch[j]
            logit = logits[:, j]
            mean = means[:, j]
            root = roots[:, :, j]
            value = values[j]
            gradient = gradients[:, j]
            curvature = curvatures[:, :, j]
            score = scores[:, j]
            designs = normals[j, :, :, :]
            neighbor = zero(value)
            if sweep
                around_plus = neighbor_plus[:, j]
                around_minus = neighbor_minus[:, j]
                neighbor = pair_mean(around_plus, around_minus)
            end
            best = unit_objective(value, neighbor, root)
            standing = isfinite(value) & all(isfinite.(gradient)) & all(isfinite.(score)) & all(isfinite.(curvature))
            k = 0
            while standing & (k < size(designs, 1))
                k += 1
                root, shift = newton_factor(root, gradient, curvature, positive)
                mean = mean .+ shift
                design = unit_design(designs[k, :, :])
                offset = unit_offset(root, design)
                plus, minus = antithetic_pair(mean, offset)
                if sweep
                    value_plus, local_plus, global_plus, around_plus = station_terms(g, plus, label, logit, j)
                    value_minus, local_minus, global_minus, around_minus = station_terms(g, minus, label, logit, j)
                    neighbor = pair_mean(around_plus, around_minus)
                else
                    value_plus, local_plus, global_plus = station_terms(g, plus, label, logit)
                    value_minus, local_minus, global_minus = station_terms(g, minus, label, logit)
                end
                finite = all(isfinite.(value_plus)) & all(isfinite.(value_minus)) & all(isfinite.(local_plus)) &
                    all(isfinite.(local_minus)) & all(isfinite.(global_plus)) & all(isfinite.(global_minus))
                value, gradient, proposed, difference = design_terms(value_plus, value_minus, local_plus, local_minus,
                    global_plus, global_minus)
                whitened = whitened_difference(root, difference)
                curvature = design_curvature(whitened, design)
                objective = unit_objective(value, neighbor, root)
                standing = newton_accept(finite, curvature, gradient, objective, best)
                # A step that does not stand ends the copy, so only the score
                # has to keep the factor before it.
                if standing
                    best = objective
                    scores[:, j] = proposed
                end
            end
            trials[j] = k
        end
    end
end

"""
    newton_copies(kernels, station_terms; scores, g, batch, mask, means, roots, values, gradients,
                  curvatures, positive, normals, logits, neighbor_plus=nothing, neighbor_minus=nothing)

The Newton copies of the stations of a batch as a `SamplerTransition`. Every
keyword is an example of that input, and the transition takes its inputs in
this order. It returns the next `scores`, and with the neighbor values also
`trials`, the number of steps each slot tried.

The last axis of `scores`, `means`, `roots`, `gradients`, `curvatures`,
`logits` and the neighbor values is the slot of the batch. `normals[j, k, :, :]`
holds the d by d normals of slot j's k-th design. `batch` holds the stations'
labels, and `mask[j]` is false for a padding slot.

`station_terms(g, points, label, logit)` returns the station's values, its
gradients in its own coordinates and its gradients in the globals at the
columns of `points`, one column each. With neighbor values it takes the slot
as a fifth argument and returns the neighbors' values as a fourth result.

`kernels` holds BRM's equations by name, as `problem.kernels` does:
`unit_objective`, `newton_factor`, `unit_design`, `unit_offset`,
`antithetic_pair`, `whitened_difference`, `design_curvature` and
`newton_accept`.
"""
function newton_copies(kernels, station_terms; scores::AbstractMatrix{T}, g, batch, mask, means, roots, values, gradients,
        curvatures, positive::Bool, normals, logits, neighbor_plus=nothing, neighbor_minus=nothing) where {T<:Union{Float32,Float64}}
    d, B = size(means)
    D = length(g)
    isnothing(neighbor_plus) == isnothing(neighbor_minus) ||
        throw(ArgumentError("give the neighbor values of both designs or of neither"))
    sweep = !isnothing(neighbor_plus)
    d > 0 || throw(ArgumentError("a station without coordinates has no copy"))
    size(scores) == (D, B) || throw(DimensionMismatch("scores needs one column of $D global gradients per slot"))
    length(batch) == length(mask) == length(values) == B || throw(DimensionMismatch("batch, mask and values need one entry per slot"))
    size(gradients) == (d, B) || throw(DimensionMismatch("gradients needs one column of $d coordinates per slot"))
    size(roots) == size(curvatures) == (d, d, B) || throw(DimensionMismatch("roots and curvatures must be $d by $d by $B"))
    size(normals, 1) == B && size(normals)[3:4] == (d, d) ||
        throw(DimensionMismatch("normals[j, k, :, :] must hold $d by $d normals for each of $B slots"))
    size(logits, 2) == B || throw(DimensionMismatch("logits needs one column per slot"))
    sweep && !(size(neighbor_plus) == size(neighbor_minus) && size(neighbor_plus, 2) == B) &&
        throw(DimensionMismatch("the neighbor values of both designs need one column per slot"))
    names = (:unit_objective, :newton_factor, :unit_design, :unit_offset, :antithetic_pair, :whitened_difference,
        :design_curvature, :newton_accept)
    for name in names
        hasproperty(kernels, name) || throw(ArgumentError("kernels has no equation $name"))
    end
    column, square, globals = zeros(T, d), zeros(T, d, d), zeros(T, D)
    terms = (column, square, zeros(T, D, d))
    # What each equation returns, where that does not follow from the text.
    hints = (; unit_objective=zero(T), newton_factor=(square, column), unit_design=square, unit_offset=square,
        antithetic_pair=(square, square), station_terms=sweep ? (terms..., column) : terms,
        design_terms=(zero(T), column, globals, square), whitened_difference=square,
        (sweep ? (; pair_mean=zero(T)) : (;))...)
    inputs = (; scores, g, batch, mask, means, roots, values, gradients, curvatures, positive, normals, logits)
    sweep && (inputs = (; inputs..., neighbor_plus, neighbor_minus))
    bindings = (; NamedTuple{names}(map(name -> getproperty(kernels, name), names))..., station_terms,
        design_terms=_svi_design_terms, (sweep ? (; pair_mean=_svi_pair_mean) : (;))...)
    compile_state_transition(_newton_copies, :reoptimize!, inputs; bindings, constants=(; sweep), hints,
        outputs=sweep ? (:scores, :trials) : (:scores,))
end
