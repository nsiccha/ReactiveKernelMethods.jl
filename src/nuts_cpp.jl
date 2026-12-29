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
    if max_depth < $(first(_NUTS_DEPTHS)) || max_depth > $(last(_NUTS_DEPTHS))
        throw(ArgumentError($_NUTS_DEPTH_REFUSAL))
    end
end

# The Julia forms of the values that a portable entry makes (`_nuts_starts`).
# `key` is the entry's example key, for the type of an acceptance uniform.
# `d` is the entry's name for the dimension (`_entry_own`).
_entry_axis(n, d) = n === :tape ? :(1 << max_depth) : n === :dimension ? d :
    n isa _ArgumentAxis ? :(size($(first(first(n.of))), $(last(first(n.of))))) : n
# The checks of an entry that takes several axes for one size (`_entry_compares`), and of the axes that the
# builder was told to follow the position or the depth (`_said_sizes`), and of those whose size at the builder's
# example a field keeps (`_entry_held`).
function _entry_agree(graph, names, read, d)
    checks = Expr[]
    for of in _entry_compares(graph, names, read), (name, i) in of[2:end]
        (first_name, first_axis) = first(of)
        push!(checks, quote
            if size($name, $i) != size($first_name, $first_axis)
                throw(DimensionMismatch($(_one_size_said(graph, of))))
            end
        end)
    end
    for (name, i, word) in _said_sizes(graph, read)
        push!(checks, quote
            if size($name, $i) != $(_entry_axis(word, d))
                throw(DimensionMismatch($(_axis_said(name, i, word))))
            end
        end)
    end
    for (h, allowed) in _entry_held(graph, names, read)
        others = [:(size($(h.input), $(h.axis)) != $(_entry_axis(a, d))) for a in allowed]
        push!(checks, quote
            if $(foldr((a, b) -> :($a && $b), others))
                throw(DimensionMismatch($(_held_said(graph, h))))
            end
        end)
    end
    checks
end
_entry_start(name::Symbol, key, d) = name
_entry_start(x::Number, key, d) = x
_entry_start(x::Tuple, key, d) = Expr(:tuple, map(v -> _entry_start(v, key, d), x)...)
_entry_start(x::_Zeros, key, d) = :(zeros($(x.eltype), $(map(n -> _entry_axis(n, d), x.dims)...)))
_entry_start(::_KeyStart, key::Int64, d) = :chain_key   # with a stream
_entry_start(x::_KeyStart, key, d) = x.role === :tree ? :key : x.role === :leaves ? :((key[3], 1)) : zero(eltype(key[4]))

# A portable entry for one NUTS transition: the caller passes chain state and
# controls; the arrays of the tree that the method takes as inputs are created
# inside the call, as jax_nuts_source's pack_inputs does. The transition
# itself is the resolved method, unchanged.
#
# `outputs` names what the result carries, for the fields of an observer
# beside `nuts_outputs(method)`, and an input that an extension added
# (kernel_extensions.jl) is a further argument, behind the entry's own. Its
# example is among the prototypes, as `inputs=(; name=value)`. Both are public
# on the three entries below, and their docstrings say so.
function _nuts_cpp_spec(method::MethodSpec; cached::Bool=true, bindings::NamedTuple=(;),
        outputs=nuts_outputs(method), prototypes...)
    graph = method.graph
    # The entry for these outputs (`_nuts_entry_list`): a field of an observer
    # that the method writes in a loop alone is read at entry where it is
    # returned, which the list for the method's own outputs does not show.
    inputs = _nuts_entry(method, outputs, cached)
    program = resolve_method(method; valid=inputs, outputs)
    values = _with_added(reactive_nuts_prototypes(method; prototypes...), inputs)   # asked for by name
    stream = _nuts_from_stream(graph)
    stream || values.key isa Tuple{AbstractVector,AbstractVector{Bool},AbstractVector,AbstractVector} ||
        throw(ArgumentError("portable NUTS draws from a stream, nuts_randomness(:stream), or takes supplied " *
            "randomness: key=(momentum, directions, leaf uniforms, doubling uniforms) with " *
            "nuts_randomness(:injected_graph)"))
    transition = resolved_kernel(program, values; bindings, outputs)
    metric_type = _nuts_metric(graph)
    entry = (_cached_entry(_nuts_arguments(graph), cached)..., _nuts_added(graph, inputs)...)
    d = _entry_own(:dimension, entry)
    defaults = Dict{Symbol,Any}(name => _entry_start(start, values.key, d) for (name, start) in _nuts_starts(graph, inputs))
    mass_check = metric_type <: AbstractVector ? :(length(inverse_mass) != $d) :
        :(size(inverse_mass, 1) != $d || size(inverse_mass, 2) != $d)
    # The program of a method with a stream checks the number itself.
    draws_check = stream ? quote end : quote
        if length(key[1]) != $d || length(key[2]) < max_depth ||
                length(key[3]) < (1 << max_depth) - 1 || length(key[4]) < max_depth
            throw(DimensionMismatch("injected momentum or draw tape has the wrong shape"))
        end
    end
    checks = _nuts_entry_checks(d, cached, quote
        $(_tree_depth_check())
        if $mass_check
            throw(DimensionMismatch("inverse mass shape differs from the emitted metric"))
        end
        $(draws_check.args...)
        $(_entry_agree(graph, inputs, _nuts_added(graph, inputs), d)...)
    end)
    _portable_entry(:nuts_transition, transition, entry, values, defaults, inputs, checks)
end

# A name that an entry uses for a value of its own: `name`, or with an input
# that an extension added under that name, the same with underscores behind
# it. No name of an input is reserved so, and a standard entry keeps its text.
function _entry_own(name::Symbol, entry)
    while name in entry
        name = Symbol(name, :_)
    end
    name
end

# The header with a comment at the record of inputs for those that an extension
# added: C cannot refuse a field that the caller did not set.
function _added_comment(header::AbstractString, name, added)
    isempty(added) && return header
    at = "typedef struct $(name)_inputs {"
    occursin(at, header) || throw(ArgumentError("the header of `$name` has no record `$(name)_inputs` to describe"))
    fields = join(("`rk_$n`" for n in added), ", ")
    replace(header, at => "/* $fields: added by an extension of this method, behind the entry's own inputs.\n" *
        "   The caller sets each one. A field left unset in a zeroed record is 0, and the call runs with 0. */\n" * at;
        count=1)
end

# An entry's arguments: without a cached target, none for its value and gradient.
_cached_entry(names, cached) = filter(n -> cached || n ∉ (:logdensity, :gradient), names)

# A portable entry `name(entry...)` as an RK kernel: the shape `checks`, then
# the resolved `kernel` called with every program input, the entry's own by
# name and the others from `defaults` (workspaces built inside the call).
function _portable_entry(name::Symbol, kernel, entry, values, defaults, inputs, checks; wrap=identity)
    # The record of the entry's results is `result` on every target. An input
    # that an extension added under that name is an argument `v_result`, as it
    # is in a kernel of the method (`resolved_kernel`).
    names, _ = _procedure_names(entry; reserved=(:result,))
    argument(n) = n === :result ? names[n] : n
    arguments = merge(defaults, Dict{Symbol,Any}(n => argument(n) for n in entry))
    unset = filter(n -> !haskey(arguments, n), collect(inputs))
    isempty(unset) || throw(ArgumentError("the portable entry $name has no value for $unset"))
    scope = Module(:RKMPortableEntry)
    resolved = _entry_own(:resolved, entry)
    Core.eval(scope, :(const $resolved = $(QuoteNode(kernel))))
    Core.eval(scope, :(const _orthonormal_directions = $_orthonormal_directions))      # for `_lowrank_checks`
    args = map(n -> Expr(:(::), argument(n), typeof(values[n])), entry)
    call = Expr(:call, resolved, (arguments[n] for n in inputs)...)
    definition = Expr(:(=), Expr(:call, name, args...),
        Expr(:block, Expr(:(=), :result, Expr(:block, checks, wrap(call)))))
    Core.eval(scope, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), definition))
end

# A portable entry as a pure kernel that another closed method binds: its
# arguments in the entry's order, its one result the entry's output record.
_portable_kernel(entry::ReactiveKernels.KernelSpec) = PureKernel(entry; have=Tuple(entry.have_names), want=:result)

"""
    nuts_transition_kernel(method; cached=true, bindings=(;), outputs=nuts_outputs(method), prototypes...)

The portable entry [`nuts_cpp_source`](@ref) emits, as a `PureKernel` that
another closed method binds. Its arguments are the entry's, in its order:
`key`, or with a stream `chain_key` and `transition`, `position`, then
`logdensity` and `gradient` when `cached`, `step_size`, `inverse_mass`,
`control`, `max_depth` and `divergence_threshold`. Its one result, `result`,
is a named tuple of `outputs` in that order. Every workspace is
created inside the call, sized by the arguments. Shape errors, and a
`transition` below 1, throw natively and are status 1 when emitted.
`prototypes` are [`reactive_nuts_prototypes`](@ref)'s keywords;
they fix types only. See [`nuts_segment_kernel`](@ref) for binding one.

`outputs` names what the result carries: the method's own outputs, or those
and fields of its observers, as in `outputs = (nuts_outputs(method)..., :worst)`.
An input that an extension added (`inputs=` of the method's builder) is a
further argument, behind the entry's own and in the method's order. Its
example is given among the prototypes, as `inputs=(; name=value)`.
"""
nuts_transition_kernel(method::MethodSpec; kwargs...) = _portable_kernel(_nuts_cpp_spec(method; kwargs...))

"""
    nuts_cpp_source(method; cached=true, name=:nuts_transition, bindings=(;), outputs=nuts_outputs(method),
                    prototypes...)

Emit one fixed-metric NUTS transition through RK's portable C++ record ABI:
`int name(const name_inputs*, name_outputs*)`. The inputs are `key`, or with a
stream `chain_key` and `transition`, `position`, then `logdensity` and
`gradient` when `cached`, `step_size`, `inverse_mass`, `control`, `max_depth`
and `divergence_threshold`. Every workspace is created inside the call. The
result record `rk_result` carries `outputs` by name. Shape
errors, and a `transition` below 1, return status 1.

`outputs` names what the result carries: the method's own outputs, or those
and fields of its observers, as in `outputs = (nuts_outputs(method)..., :worst)`.
An input that an extension added (`inputs=` of the method's builder) is a
further field of the record of inputs, `rk_<name>`, behind the entry's own.
Its example is given among the prototypes, as `inputs=(; name=value)`, and
gives the field its type. C cannot refuse a field that the caller did not
set: one left unset in a zeroed record is 0, and the call runs with 0.

`prototypes` are [`reactive_nuts_prototypes`](@ref)'s keywords. They fix
types only: the emitted bytes do not depend on their values or dimensions.
The method must be closed over RK graphs: a `PureKernel` target, or a
`bindings` entry for its black box, and a randomness of kernels. That is
`nuts_randomness(:stream)`, which draws inside the call, or
`nuts_randomness(:injected_graph)`, whose `key` tuple carries the supplied
momentum and uniforms. Nothing is drawn or evaluated during emission.
Load ReactiveKernelsCpp first (`using ReactiveKernelsCpp`).
Emitted sources take the publication scope of the model and data they embed:
code from a private model stays private.
"""
function nuts_cpp_source(method::MethodSpec; name=:nuts_transition, kwargs...)
    _need_back_end(:cpp, :nuts_cpp_source)
    _portable_cpp_source(_nuts_cpp_spec(method; kwargs...), name)
end

"""
    nuts_cpp_header(method; cached=true, name=:nuts_transition, bindings=(;), outputs=nuts_outputs(method),
                    prototypes...)

The C declarations for [`nuts_cpp_source`](@ref) with the same arguments, which
needs ReactiveKernelsCpp loaded as that does. A comment at the record of
inputs names the fields that an extension added.
"""
function nuts_cpp_header(method::MethodSpec; name=:nuts_transition, kwargs...)
    _need_back_end(:cpp, :nuts_cpp_header)
    spec = _nuts_cpp_spec(method; kwargs...)
    own = _cached_entry(_nuts_arguments(method.graph), get(kwargs, :cached, true))
    _added_comment(_portable_cpp_header(spec, name), name, Tuple(spec.have_names)[length(own)+1:end])
end
