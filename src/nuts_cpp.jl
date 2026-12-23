# The portable entries read the position first and validate the cached
# gradient last. Keep the entry-specific checks in their original order.
function _nuts_entry_checks(d, cached, specific)
    checks = quote
        $d = length(position)
        if $d < 1
            throw(DimensionMismatch("position must be a nonempty vector"))
        end
    end
    append!(checks.args, specific.args)
    if cached
        push!(checks.args, quote
            if length(gradient) != $d
                throw(DimensionMismatch("gradient must match position"))
            end
        end)
    end
    checks
end

_tree_depth_check() = quote
    if max_depth < 0 || max_depth > $(8sizeof(Int) - 2)
        throw(ArgumentError("max_depth exceeds the integer tree capacity"))
    end
end

# The Julia forms of the values that a portable entry makes (`_nuts_starts`).
# `key` is the entry's example key, for the type of an acceptance uniform.
_entry_axis(n) = n === :tape ? :(1 << max_depth) : n
_entry_start(name::Symbol, key) = name
_entry_start(x::Number, key) = x
_entry_start(x::Tuple, key) = Expr(:tuple, map(v -> _entry_start(v, key), x)...)
_entry_start(x::_Zeros, key) = :(zeros($(x.eltype), $(map(_entry_axis, x.dims)...)))
_entry_start(x::_KeyStart, key) = x.role === :tree ? :key : x.role === :leaves ? :((key[3], 1)) : zero(eltype(key[4]))

# A portable entry for one NUTS transition: the caller passes chain state and
# controls; every workspace is created inside the call, as jax_nuts_source's
# pack_inputs does. The transition itself is the resolved method, unchanged.
#
# Not public yet (kernel_extensions.jl): `outputs` names what the result
# carries, for the fields of an observer beside `nuts_outputs(method)`, and an
# input that an extension added is a further argument, behind the entry's own.
# Its example is among the prototypes, as `inputs=(; name=value)`.
function _nuts_cpp_spec(method::MethodSpec; cached::Bool=true, bindings::NamedTuple=(;),
        outputs=nuts_outputs(method), prototypes...)
    graph = method.graph
    inputs = nuts_inputs(method; cached)
    program = resolve_method(method; valid=inputs, outputs)
    values = reactive_nuts_prototypes(method; prototypes...)
    values.key isa Tuple{AbstractVector,AbstractVector{Bool},AbstractVector,AbstractVector} ||
        throw(ArgumentError("portable NUTS takes supplied randomness: key=(momentum, directions, leaf uniforms, doubling uniforms) with nuts_randomness(:injected_graph)"))
    transition = resolved_kernel(program, values; bindings, outputs)
    metric_type = _nuts_metric(graph)
    entry = (_cached_entry(_NUTS_ARGUMENTS, cached)..., _nuts_added(graph, inputs)...)
    d = :dimension
    defaults = Dict{Symbol,Any}(name => _entry_start(start, values.key) for (name, start) in _nuts_starts(graph, inputs))
    mass_check = metric_type <: AbstractVector ? :(length(inverse_mass) != $d) :
        :(size(inverse_mass, 1) != $d || size(inverse_mass, 2) != $d)
    checks = _nuts_entry_checks(d, cached, quote
        $(_tree_depth_check())
        if $mass_check
            throw(DimensionMismatch("inverse mass shape differs from the emitted metric"))
        end
        if length(key[1]) != $d || length(key[2]) < max_depth ||
                length(key[3]) < (1 << max_depth) - 1 || length(key[4]) < max_depth
            throw(DimensionMismatch("injected momentum or draw tape has the wrong shape"))
        end
    end)
    _portable_entry(:nuts_transition, transition, entry, values, defaults, inputs, checks)
end

# An entry's arguments: without a cached target, none for its value and gradient.
_cached_entry(names, cached) = filter(n -> cached || n ∉ (:logdensity, :gradient), names)

# A portable entry `name(entry...)` as an RK kernel: the shape `checks`, then
# the resolved `kernel` called with every program input, the entry's own by
# name and the others from `defaults` (workspaces built inside the call).
function _portable_entry(name::Symbol, kernel, entry, values, defaults, inputs, checks; wrap=identity)
    arguments = merge(defaults, Dict{Symbol,Any}(n => n for n in entry))
    unset = filter(n -> !haskey(arguments, n), collect(inputs))
    isempty(unset) || throw(ArgumentError("the portable entry $name has no value for $unset"))
    scope = Module(:RKMPortableEntry)
    Core.eval(scope, :(const resolved = $(QuoteNode(kernel))))
    args = map(n -> Expr(:(::), n, typeof(values[n])), entry)
    call = Expr(:call, :resolved, (arguments[n] for n in inputs)...)
    definition = Expr(:(=), Expr(:call, name, args...),
        Expr(:block, Expr(:(=), :result, Expr(:block, checks, wrap(call)))))
    Core.eval(scope, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), definition))
end

# A portable entry as a pure kernel that another closed method binds: its
# arguments in the entry's order, its one result the entry's output record.
_portable_kernel(entry::ReactiveKernels.KernelSpec) = PureKernel(entry; have=Tuple(entry.have_names), want=:result)

"""
    nuts_transition_kernel(method; cached=true, bindings=(;), prototypes...)

The portable entry [`nuts_cpp_source`](@ref) emits, as a `PureKernel` that
another closed method binds. Its arguments are the entry's, in its order:
`key`, `position`, then `logdensity` and `gradient` when `cached`,
`step_size`, `inverse_mass`, `control`, `max_depth` and
`divergence_threshold`. Its one result, `result`, is a named tuple of
`nuts_outputs(method)` in that order. Every workspace is created inside the
call, sized by the arguments. Shape errors throw natively and are status 1
when emitted. `prototypes` are [`reactive_nuts_prototypes`](@ref)'s keywords;
they fix types only. See [`nuts_segment_kernel`](@ref) for binding one.
"""
nuts_transition_kernel(method::MethodSpec; kwargs...) = _portable_kernel(_nuts_cpp_spec(method; kwargs...))

"""
    nuts_cpp_source(method; cached=true, name=:nuts_transition, bindings=(;), prototypes...)

Emit one fixed-metric NUTS transition through RK's portable C++ record ABI:
`int name(const name_inputs*, name_outputs*)`. The inputs are `key`,
`position`, then `logdensity` and `gradient` when `cached`, `step_size`,
`inverse_mass`, `control`, `max_depth` and `divergence_threshold`. Every
workspace is created inside the call. The result record `rk_result` carries
`nuts_outputs(method)` by name. Shape errors return status 1.

`prototypes` are [`reactive_nuts_prototypes`](@ref)'s keywords. They fix
types only: the emitted bytes do not depend on their values or dimensions.
The method must be closed over RK graphs: a `PureKernel` target, or a
`bindings` entry for its black box, and `nuts_randomness(:injected_graph)`,
whose `key` tuple carries the supplied momentum and uniforms. Nothing is drawn
or evaluated during emission. Emitted sources take the publication scope of the model and data they embed: code from a private model stays private.
"""
function nuts_cpp_source(method::MethodSpec; name=:nuts_transition, kwargs...)
    _portable_cpp_source(_nuts_cpp_spec(method; kwargs...), name)
end

"""
    nuts_cpp_header(method; cached=true, name=:nuts_transition, bindings=(;), prototypes...)

The C declarations for [`nuts_cpp_source`](@ref) with the same arguments.
"""
function nuts_cpp_header(method::MethodSpec; name=:nuts_transition, kwargs...)
    _portable_cpp_header(_nuts_cpp_spec(method; kwargs...), name)
end
