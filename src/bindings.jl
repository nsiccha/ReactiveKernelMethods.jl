"""A native callable, optionally with `into!(dest, args...)` for a single array result."""
struct NativeBinding{F,D}
    callable::F
    into!::D
end
NativeBinding(f; into! = nothing) = NativeBinding(f, into!)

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
    BlackBoxKernel(name; native, jax)

Declare one positional interface with one implementation for each target.
Bindings own their algorithms; the method layer only calls the interface.
Inputs and published outputs must not be mutated by a binding.
"""
struct BlackBoxKernel{N,D}
    name::Symbol
    native::NativeBinding{N,D}
    jax::JAXBinding
end
BlackBoxKernel(name; native::NativeBinding, jax::JAXBinding) =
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
