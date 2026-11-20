"""
    NativeBinding(f; into! = nothing, prepare_into = nothing, reuse_first = false)

The interpreter calls `f(args...)`. For a single array result the Julia emitter
can call `into!(dest, args...)` to fill a destination of the same axes and
element type. Its return value is ignored. For a tuple of results the first
argument is a tuple of destinations (with `nothing` for scalars); return the
complete result tuple. Use `prepare_into(exemplars...) -> into!` when each
workspace needs a distinct stateful binding. Set `reuse_first=true` if a single-array
operation also supports `dest === first(args)`. For example, a checkpoint row
replacement can skip copying the bank in this case. Other inputs are read-only.
"""
struct NativeBinding{F,D}
    callable::F
    into!::D
    reuse_first::Bool
end
struct _PrepareInto{F}
    factory::F
end
function NativeBinding(f; into! = nothing, prepare_into=nothing, reuse_first::Bool=false)
    !isnothing(into!) && !isnothing(prepare_into) && throw(ArgumentError("choose into! or prepare_into"))
    binding = isnothing(prepare_into) ? into! : _PrepareInto(prepare_into)
    reuse_first && isnothing(binding) && throw(ArgumentError("reuse_first needs an into! implementation"))
    NativeBinding(f, binding, reuse_first)
end

"""An importable JAX implementation with the same positional interface."""
struct JAXBinding
    module_name::String
    function_name::String
    function JAXBinding(module_name, function_name)
        identifier = r"^[A-Za-z_][A-Za-z_0-9]*$"
        all(x -> occursin(identifier, x), split(module_name, '.')) ||
            throw(ArgumentError("invalid Python module name: $module_name"))
        occursin(identifier, function_name) ||
            throw(ArgumentError("invalid Python function name: $function_name"))
        new(module_name, function_name)
    end
end

"""
    BlackBoxKernel(name; native, jax=nothing)

Declare one positional interface with one implementation for each target.
Bindings own their algorithms; the method layer only calls the interface.
Inputs and published outputs must not be mutated by a binding.
Omit `jax` when the Python consumer supplies that callback with
`module.bind(name=callable)`. Its implementation is required when reached.
"""
struct BlackBoxKernel{N,D}
    name::Symbol
    native::NativeBinding{N,D}
    jax::Union{JAXBinding,Nothing}
end
BlackBoxKernel(name; native::NativeBinding, jax::Union{JAXBinding,Nothing}=nothing) =
    BlackBoxKernel(Symbol(name), native, jax)

target_binding(k::BlackBoxKernel, ::Val{:native}) = k.native
target_binding(k::BlackBoxKernel, ::Val{:jax}) = k.jax
invoke_kernel(k::BlackBoxKernel, args...) = k.native.callable(args...)

"""An RK specification prepared once for a method quantity."""
struct PureKernel{S, P}
    spec::S
    prepared::P
    have::Tuple
    want
    types
end
PureKernel(spec; have, want, types=nothing) = PureKernel(spec,
    prepare(spec; have=have, want=want), Tuple(have), want, types)
invoke_kernel(k::PureKernel, args...) = k.prepared(args...)
