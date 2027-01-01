# A method storage operation selects one index along D and all indices along
# other dimensions. The supplied index is relative to the declared origin.
abstract type _IndexedStorage{D} end
struct _ReadSlice{D} <: _IndexedStorage{D}
    origin::Int
end
struct _ReplaceSlice{D} <: _IndexedStorage{D}
    origin::Int
    add::Bool
end
_ReplaceSlice{D}(origin) where D = _ReplaceSlice{D}(origin, false)

@inline function _slice_index(k::_IndexedStorage{D}, a, i::Integer) where D
    i isa Bool && throw(ArgumentError("slice index must be a scalar integer"))
    1 <= D <= ndims(a) || throw(ArgumentError("indexed dimension exceeds the array rank"))
    k.origin <= i && 0 <= i - k.origin < size(a, D) || throw(BoundsError(a, i))
    firstindex(a, D) + Int(i - k.origin)
end
@inline function _indexed_slice(a, ::Val{D}, j) where D
    all(axis -> axis isa Base.OneTo, axes(a)) && return selectdim(a, D, j)
    # Explicit axes preserve parent indices when a view has an identity range.
    indices = ntuple(d -> d == D ? j : axes(a, d), Val(ndims(a)))
    view(a, indices...)
end

@inline function (k::_ReadSlice{D})(a, i) where D
    j = _slice_index(k, a, i)
    ndims(a) == 1 ? (@inbounds a[j]) : _indexed_slice(a, Val(D), j)
end
@inline function _replace_slice!(k::_ReplaceSlice{D}, dst, a, i, rhs, copy_slice! = copyto!) where D
    j = _slice_index(k, a, i)
    if ndims(a) == 1
        rhs isa AbstractArray && throw(DimensionMismatch("a vector entry takes a scalar value"))
        dst === a || copyto!(dst, a)
        @inbounds dst[j] = k.add ? dst[j] + rhs : rhs
    else
        row = _indexed_slice(dst, Val(D), j)
        axes(row) == axes(rhs) || throw(DimensionMismatch("replacement slice axes"))
        dst === a || copyto!(dst, a)
        if k.add
            row .+= rhs
        else
            copy_slice!(row, rhs)
        end
    end
    dst
end
# A slice that an interpreter reads is a copy, as `a[:, i]` is in Julia. The view would reach a bound kernel, and one that
# declares the types of its inputs takes an array and no view. Compiled Julia stores the slice in an array of that type.
function invoke_kernel(k::_ReadSlice, a, i)
    slice = k(a, i)
    slice isa AbstractArray ? copy(slice) : slice
end
invoke_kernel(k::_ReplaceSlice, a, i, rhs) = _replace_slice!(k, similar(a), a, i, rhs)
const _MethodKernel = Union{PureKernel, BlackBoxKernel, MappedKernel, _IndexedStorage}
