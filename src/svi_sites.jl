# Reader sites of BRM's station-minibatched SVI (design/svi-source.md, piece 1).
#
# A minibatch rarely holds a reader of a global coordinate that few stations
# read. Each reader of such a coordinate keeps a Gaussian site for it, with a
# precision and a pull, and the global update reads the sums of a coordinate's
# sites in place of a minibatch estimate.
#
# The sites of all stations are stored one after another: station i owns the
# entries offsets[i] + 1, ..., offsets[i + 1]. Entry e belongs to the sparse
# coordinate coordinate[e], which is global position[coordinate[e]].
@kernel _reader_sites(precision, pull, seen, precision_sum, pull_sum, offsets, coordinate, position) = begin
    # Refresh the sites of the batch's stations, in batch order. A batch entry
    # of zero is padding. `gradient[p, k]` is the derivative of the term of
    # station batch[k] in global p at `draw`.
    visit!(; batch, mean, log_scale, draw, epsilon, gradient, step, scale) = begin
        for k in eachindex(batch)
            i = batch[k]
            i > 0 || continue
            offsets[i + 1] > offsets[i] || continue
            visited = seen[i]
            for e in (offsets[i] + 1):offsets[i + 1]
                s = coordinate[e]
                p = position[s]
                next_precision, next_pull, precision_step, pull_step = site_visit(precision[e], pull[e], visited,
                    mean[p], log_scale[p], draw[p], epsilon[p], gradient[p, k], step, scale)
                precision[e] = next_precision
                pull[e] = next_pull
                precision_sum[s] += precision_step
                pull_sum[s] += pull_step
            end
            seen[i] = true
        end
    end
end

# The equations `names` of `kernels`, the record of BRM's SVI kernel equations
# (`problem.kernels`), as the bindings of a text. Every builder of the port
# takes its equations of BRM this way.
function _svi_equations(kernels, names::Tuple{Vararg{Symbol}})
    for name in names
        hasproperty(kernels, name) || throw(ArgumentError("kernels has no equation $name"))
    end
    NamedTuple{names}(map(name -> getproperty(kernels, name), names))
end

"""
    reader_site_visits(kernels; precision, pull, seen, precision_sum, pull_sum,
                       offsets, coordinate, position,
                       batch, mean, log_scale, draw, epsilon, gradient, step, scale)

The visit of one batch to its reader sites as a `SamplerTransition`. Every
keyword is an example of that input, and the transition takes its inputs in
this order. It returns the next `precision`, `pull`, `seen`, `precision_sum`
and `pull_sum`.

`kernels` is the record of BRM's SVI kernel equations (`problem.kernels`). Its
`site_visit(precision, pull, seen, mean, log_scale, draw, epsilon, gradient,
step, scale)` returns a site's next precision and pull and their changes. The
layout `offsets`, `coordinate` and `position` holds Julia's indices.
"""
function reader_site_visits(kernels; precision::AbstractVector{T}, pull, seen, precision_sum, pull_sum,
        offsets, coordinate, position, batch, mean, log_scale, draw, epsilon, gradient, step, scale) where {T<:Union{Float32,Float64}}
    length(offsets) == length(seen) + 1 || throw(DimensionMismatch("offsets need one entry more than there are stations"))
    length(coordinate) == length(precision) == length(pull) == last(offsets) ||
        throw(DimensionMismatch("each site entry needs a precision, a pull and a coordinate"))
    length(position) == length(precision_sum) == length(pull_sum) ||
        throw(DimensionMismatch("each sparse coordinate needs a position and both sums"))
    size(gradient) == (length(mean), length(batch)) ||
        throw(DimensionMismatch("gradient needs one row per global and one column per batch entry"))
    inputs = (; precision, pull, seen, precision_sum, pull_sum, offsets, coordinate, position,
              batch, mean, log_scale, draw, epsilon, gradient, step=T(step), scale=T(scale))
    compile_state_transition(_reader_sites, :visit!, inputs; bindings=_svi_equations(kernels, (:site_visit,)),
        hints=(; site_visit=(zero(T), zero(T), zero(T), zero(T))),
        outputs=(:precision, :pull, :seen, :precision_sum, :pull_sum))
end
