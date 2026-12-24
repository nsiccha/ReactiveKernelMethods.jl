# A pure kernel mapped over the last axis of some of its inputs
# (`MappedKernel`, declared in bindings.jl).

function _mapped_count(k::MappedKernel, args)
    counts = [size(a, ndims(a)) for (a, m) in zip(args, k.mapped) if m]
    all(a -> a isa AbstractArray, (a for (a, m) in zip(args, k.mapped) if m)) ||
        throw(ArgumentError("a mapped input must be an array"))
    all(==(first(counts)), counts) || throw(DimensionMismatch(
        "mapped inputs differ in their last-axis lengths $counts"))
    n = first(counts)
    n >= 1 || throw(ArgumentError("a mapped kernel needs at least one slice"))
    n
end

_mapped_slice(a::AbstractVector, j) = a[j]
_mapped_slice(a::AbstractArray, j) = copy(selectdim(a, ndims(a), j))
_mapped_args(k, args, j) = map((a, m) -> m ? _mapped_slice(a, j) : a, args, k.mapped)

_mapped_own(x::AbstractArray) = copy(x)
_mapped_own(x::Union{Tuple,NamedTuple}) = map(_mapped_own, x)
_mapped_own(x) = x

_mapped_stack(xs::AbstractVector{<:AbstractArray}) = stack(xs)
_mapped_stack(xs::AbstractVector) = collect(typeof(first(xs)), xs)
function _mapped_stack_results(results)
    first(results) isa Tuple || return _mapped_stack(results)
    ntuple(i -> _mapped_stack([r[i] for r in results]), length(first(results)))
end

function invoke_kernel(k::MappedKernel, args...)
    n = _mapped_count(k, args)
    _mapped_stack_results([_mapped_own(invoke_kernel(k.kernel, _mapped_args(k, args, j)...)) for j in 1:n])
end

_mapped_store!(dest::AbstractVector, r::Number, j) = (dest[j] = r; dest)
_mapped_store!(dest::AbstractArray, r::AbstractArray, j) = (copyto!(_last_slice(dest, j), r); dest)
_mapped_store!(dest::Tuple, r::Tuple, j) = (map((d, x) -> _mapped_store!(d, x, j), dest, r); dest)

# The compiled native call: the inner kernel is prepared once on a first slice,
# and every slice is copied into private buffers of that slice's layout, since
# RK's prepared kernels take the declared concrete argument types. The mapped
# flags are `Val`s, so the slot loop is type-stable and allocates nothing.
struct _MappedInto{F,G<:Tuple,B<:Tuple}
    f::F
    flags::G
    buffers::B
end
function _mapped_into(k::MappedKernel, exemplars)
    examples = _mapped_args(k, exemplars, 1)
    flags = map(m -> Val(m), k.mapped)
    buffers = map((a, m) -> m && a isa AbstractArray ? copy(a) : nothing, examples, k.mapped)
    _MappedInto(ReactiveKernels.prepare_nonallocating(k.kernel.prepared, examples...), flags, buffers)
end
@inline _mapped_length(a, ::Val{true}) = size(a, ndims(a))
@inline _mapped_length(a, ::Val{false}) = 0
@inline _mapped_lengths_agree(::Tuple{}, ::Tuple{}, n) = true
@inline _mapped_lengths_agree(l::Tuple, g::Tuple, n) =
    (first(g) === Val(false) || first(l) == n) && _mapped_lengths_agree(Base.tail(l), Base.tail(g), n)
@inline _mapped_slot(a, ::Val{false}, b, j) = a
@inline _mapped_slot(a::AbstractVector, ::Val{true}, ::Nothing, j) = @inbounds a[j]
# A slice along the last axis with a compile-time count of colons (`selectdim`
# with a runtime dimension builds its index tuple type-unstably).
@inline _last_slice(a::AbstractArray{T,N}, j) where {T,N} = view(a, ntuple(_ -> Colon(), Val(N - 1))..., j)
@inline _mapped_slot(a::AbstractArray, ::Val{true}, b::AbstractArray, j) = copyto!(b, _last_slice(a, j))
# `Vararg{Any,N}` makes Julia specialize on the arguments' types; plain
# `args...` may not, and the unspecialized loop allocates per slice.
function (m::_MappedInto)(dest, args::Vararg{Any,N}) where {N}
    lengths = map(_mapped_length, args, m.flags)
    n = maximum(lengths)
    _mapped_lengths_agree(lengths, m.flags, n) ||
        throw(DimensionMismatch("mapped inputs differ in their last-axis lengths $lengths"))
    n >= 1 || throw(ArgumentError("a mapped kernel needs at least one slice"))
    for j in 1:n
        slices = map((a, g, b) -> _mapped_slot(a, g, b, j), args, m.flags, m.buffers)
        _mapped_store!(dest, m.f(slices...), j)
    end
    dest
end

_julia_binding(p, k::MappedKernel, inputs) =
    NativeBinding((args...) -> invoke_kernel(k, args...); prepare_into=(xs...) -> _mapped_into(k, xs))

function _emit_kernel(out, k::MappedKernel, id; rk_options...)
    _emit_kernel(out, k.kernel, "$(id)_slice"; rk_options...)
    axes = join((m ? "-1" : "None" for m in k.mapped), ", ")
    length(k.mapped) == 1 && (axes *= ",")
    vmap = _jax_map(get(rk_options, :runtime_checks, :raise))
    println(out, "_kernel_$id = $vmap(_kernel_$(id)_slice, in_axes=($axes), out_axes=-1)\n")
end

_jax_callee!(e, k::MappedKernel, outputs) = _jax_helper!(e, outputs) do io, id
    _emit_kernel(io, k, id; float_type=e.float_type, runtime_checks=e.runtime_checks)
end
