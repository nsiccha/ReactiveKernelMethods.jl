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
_mapped_own(x::Tuple) = map(_mapped_own, x)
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
_mapped_store!(dest::AbstractArray, r::AbstractArray, j) = (copyto!(selectdim(dest, ndims(dest), j), r); dest)
_mapped_store!(dest::Tuple, r::Tuple, j) = (foreach((d, x) -> _mapped_store!(d, x, j), dest, r); dest)

# The compiled native call: the inner kernel is prepared once on a first slice,
# and every slice is copied into private buffers of that slice's layout, since
# RK's prepared kernels take the declared concrete argument types.
function _mapped_into(k::MappedKernel, exemplars)
    examples = _mapped_args(k, exemplars, 1)
    buffers = map((a, m) -> m && a isa AbstractArray ? copy(a) : nothing, examples, k.mapped)
    f = ReactiveKernels.prepare_nonallocating(k.kernel.prepared, examples...)
    function into!(dest, args...)
        n = _mapped_count(k, args)
        for j in 1:n
            slices = map(args, k.mapped, buffers) do a, m, b
                m || return a
                isnothing(b) && return a[j]
                copyto!(b, selectdim(a, ndims(a), j))
            end
            _mapped_store!(dest, f(slices...), j)
        end
        dest
    end
end

_julia_binding(p, k::MappedKernel, inputs) =
    NativeBinding((args...) -> invoke_kernel(k, args...); prepare_into=(xs...) -> _mapped_into(k, xs))

function _emit_kernel(out, k::MappedKernel, id; rk_options...)
    _emit_kernel(out, k.kernel, "$(id)_slice"; rk_options...)
    axes = join((m ? "-1" : "None" for m in k.mapped), ", ")
    length(k.mapped) == 1 && (axes *= ",")
    println(out, "_kernel_$id = jax.vmap(_kernel_$(id)_slice, in_axes=($axes), out_axes=-1)\n")
end

_jax_callee!(e, k::MappedKernel, outputs) = _jax_helper!(e, outputs) do io, id
    _emit_kernel(io, k, id; float_type=e.float_type)
end
