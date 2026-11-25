function _draws_last(array, axis)
    Base.require_one_based_indexing(array)
    1 <= axis <= ndims(array) || throw(ArgumentError("draw axis $axis is outside the input rank"))
    axis == ndims(array) && return array
    perm = (filter(!=(axis), ntuple(identity, ndims(array)))..., axis)
    PermutedDimsArray(array, perm)
end

function _reader_block(array, indices, width)
    if length(indices) == width
        return selectdim(array, ndims(array), indices)
    end
    # Repeat a valid lane so a padded constrained read remains in its domain.
    padded = min.(first(indices) .+ (0:width-1), last(indices))
    selectdim(array, ndims(array), padded)
end

_read_lane(x::AbstractVector, i) = x[i]
_read_lane(x::AbstractArray, i) = selectdim(x, ndims(x), i)
_read_lane(x::Union{Tuple,NamedTuple}, i) = map(v -> _read_lane(v, i), x)

# A prepared reader can reuse its output buffers. Give the sink ownership.
_host_block(x::AbstractArray, n) = copy(selectdim(x, ndims(x), 1:n))
_host_block(x::Union{Tuple,NamedTuple}, n) = map(v -> _host_block(v, n), x)

"""
    run_reader(sink, batch, draws::Tuple, prepared::Tuple=();
               in_axes=map(ndims, draws), block_size=128, reduce=nothing, progress=nothing)

Stream a native CPU posterior read through a prepared batched reader, such as
`ReactiveKernels.vectorize(kernel; batched=...)`. Each draw array supplies one
positional port. `batch(blocks..., prepared...)` receives trailing-axis draw
blocks and shared arguments. A wrapper can reorder ports for a different cut.

`sink(indices, values)` receives each 1-based draw range once, in order, with
owned host values and trailing draw axes. Numeric arrays and tuple/named-tuple
trees are supported. An optional `reduce(value)` maps each draw's result to a
number or numeric array. A reduction in the prepared graph can avoid forming
the dense block altogether. Pass a Treebars parent to report progress.
"""
function run_reader(sink, batch, draws::Tuple, prepared::Tuple=();
                    in_axes=map(ndims, draws), block_size::Int=128, reduce=nothing, progress=nothing)
    isempty(draws) && throw(ArgumentError("supply at least one draw array"))
    length(in_axes) == length(draws) || throw(ArgumentError("supply one draw axis per input"))
    block_size > 0 || throw(ArgumentError("block_size must be positive"))
    arrays = map(_draws_last, draws, Tuple(in_axes))
    lengths = map(a -> size(a, ndims(a)), arrays)
    total = first(lengths)
    all(==(total), lengths) || throw(DimensionMismatch("draw axes have different lengths"))
    iszero(total) && return (; draws=0, blocks=0, block_size=0)
    width = min(total, block_size)
    Treebars.with_progress(progress, total; description="Posterior reader") do node
        for start in 1:width:total
            indices = start:min(start + width - 1, total)
            blocks = map(a -> _reader_block(a, indices, width), arrays)
            result = batch(blocks..., prepared...)
            n = length(indices)
            values = isnothing(reduce) ? _host_block(result, n) :
                     stack(i -> reduce(_read_lane(result, i)), 1:n)
            sink(indices, values)
            Treebars.update_progress!(node, Treebars.IncrementBy(n))
        end
    end
    (; draws=total, blocks=cld(total, width), block_size=width)
end
