# Extending a method that is built from states. A prototype: nothing here is
# exported, and the spellings are open.
#
# Points. The author of a method names its points: routines that the method's
# text calls and that do nothing by themselves. A point passes its values by
# name, as in
#
#     observe_leaf!(; z, energy_error, index=n_states)
#
# A state given as an observer listens at a point by defining a routine of that
# name, which takes those of the point's values that it reads:
#
#     @kernel energy_watch() = begin
#         observe_leaf!(; energy_error) = begin
#             worst = max(worst, abs(energy_error))
#         end
#     end
#
# A point has any number of listeners, and they run in the order given. All of
# it is settled while the method is built: a point without a listener leaves no
# instruction, and a listener is inlined like any other routine.
#
# An observer may assign only what is its own: the fields its text assigns, and
# what those hold. It may not assign a quantity of the method or of another
# observer, by name or through a value the point passes. The method therefore
# computes with an observer what it computes without it. What belongs to the
# method is read from the method as it is built, not from a list.
#
# Layers. The author of a method also names the routines that are open. A state
# given as a layer replaces one by defining it under the name of the state that
# owns it, as Julia extends a function of another module. Inside, `next` calls
# the routine it replaces:
#
#     @kernel patient_turns(num_doublings) = begin
#         nuts.turns(u, v, rho) = next(u, v, rho) & (num_doublings >= 4)
#     end
#
# Layers apply in the order given: the last one is what the method calls, and
# its `next` is the layer before it. A layer is part of the method. It may
# assign the method's fields, and it changes what the method computes.
#
# Two spellings give an extension to a method. The builder's keywords, as in
# `reactive_nuts_method(...; layers=(patient_turns,), observers=(energy_watch,))`,
# and the verb that a pure kernel and an RKPPL model have, with the same
# keyword for what is replaced and the same rule that the base stays as it was:
#
#     pieces = merge(nuts_pieces(DynamicHMCRule()), patient_turns; replace=(:turns,))
#     pieces = merge(pieces, energy_watch)

"""The texts of a method: the states it is built from, the points at which
added code may listen, the routines that a layer may replace, and the states
that extend it, in the order they apply."""
struct _KernelPieces
    states::Tuple
    points::Tuple{Vararg{Symbol}}
    open::Tuple{Vararg{Symbol}}
    extensions::Tuple
end
_KernelPieces(states::Tuple; points=(), open=()) = _KernelPieces(states, Tuple(points), Tuple(open), ())

_extension_names(state::_KernelState) = _julia_names(fieldnames(typeof(getfield(state, :methods))))
_replaced(state::_KernelState) = Symbol[first(pair) for pair in state.replaces]
_is_layer(state::_KernelState) = !isempty(state.replaces)
_extension_kind(state::_KernelState) = _is_layer(state) ? "layer" : "observer"
_replaced_names(state::_KernelState) = join(("`$owner.$name`" for (name, owner) in state.replaces), ", ")

"""The pieces with `layers` and then `observers` behind the extensions they have."""
function _with_extensions(pieces::_KernelPieces; layers=(), observers=())
    for layer in layers
        layer isa _KernelState && _is_layer(layer) || throw(ArgumentError(
            "a layer is a state that replaces a routine, which its text defines under the name of the state " *
            "that owns it, as in `@kernel mine() = begin nuts.turns(u, v, rho) = ... end`; got " *
            (layer isa _KernelState ? "`$(layer.name)`, which replaces none" : "a $(typeof(layer))")))
    end
    for observer in observers
        observer isa _KernelState || throw(ArgumentError(
            "an observer is a state with routines, defined with `@kernel name(...) = begin ... end`; got a $(typeof(observer))"))
        _is_layer(observer) && throw(ArgumentError(
            "`$(observer.name)` replaces $(_replaced_names(observer)), so it is a layer and no observer: " *
            "an observer leaves what the method computes as it is"))
    end
    _KernelPieces(pieces.states, pieces.points, pieces.open, (pieces.extensions..., layers..., observers...))
end

"""
    merge(pieces, extension; replace=())

The pieces with one more extension behind those they have. As for a pure
kernel, `merge` adds: without `replace` the extension is an observer, which
listens at points and leaves what the method computes as it is. The routines
of the method that the extension replaces are named in `replace`. `pieces`
stays as it was.
"""
function Base.merge(pieces::_KernelPieces, extension::_KernelState; replace=())
    named = replace isa Symbol ? Symbol[replace] : Symbol[replace...]
    replaced = _replaced(extension)
    isempty(setdiff(replaced, named)) || throw(ArgumentError(
        "`$(extension.name)` replaces $(_replaced_names(extension)), and `merge` leaves the method as it was " *
        "unless it is told what to replace: write `merge(pieces, $(extension.name); replace=$(Tuple(replaced)))`"))
    unknown = setdiff(named, replaced)
    isempty(unknown) || throw(ArgumentError(
        "`replace` names `$(first(unknown))`, which `$(extension.name)` does not replace: " *
        (isempty(replaced) ? "its text replaces no routine" : "it replaces $(_replaced_names(extension))") *
        ". An extension replaces a routine by defining it as `state.$(first(unknown))(...) = ...`"))
    _KernelPieces(pieces.states, pieces.points, pieces.open, (pieces.extensions..., extension))
end

"""Does any extension listen at a point? A method without a listener is built
with its points switched off."""
_listens(pieces::_KernelPieces) =
    any(state -> any(in(pieces.points), _extension_names(state)), pieces.extensions)

# One listener at a point. `owner` is the extension that brings it; a state of
# the method that listens has none. A `checked` listener is an observer's.
struct _KernelListener
    routine::_KernelRoutine
    owner::Union{Nothing,_KernelState}
    checked::Bool
end

# A point's entry in the routine table: its listeners in the order they run.
struct _KernelPoint
    name::Symbol
    listeners::Vector{_KernelListener}
end

# A layer's entry in the routine table. `next` is the entry it replaces: a
# routine of the method, or the layer before it.
struct _KernelLayer
    routine::_KernelRoutine
    next::Any
    owner::_KernelState
end

# The routine table of the states, with every layer in front of the routine it
# replaces and a list of listeners for every point; and the states with the
# extensions behind them: their equations and fields are set up after those of
# the method.
function _extend_table(@nospecialize(members::NamedTuple), @nospecialize(states::Tuple), pieces::_KernelPieces)
    # The state that owns each open routine.
    owners = Dict{Symbol,Symbol}()
    for name in pieces.open, state in states
        state isa _KernelState && isdefined(getfield(state, :methods), name) && (owners[name] = state.name)
    end
    opened = join(("`$(owners[name]).$name`" for name in pieces.open if haskey(owners, name)), ", ")
    isempty(opened) && (opened = "none")
    points = Dict{Symbol,_KernelPoint}()
    for name in pieces.points
        # A state of the method itself may listen too, as the warm-up's chain does.
        listeners = isdefined(members, name) ? [_KernelListener(getfield(members, name), nothing, false)] : _KernelListener[]
        points[name] = _KernelPoint(name, listeners)
    end
    for state in pieces.extensions
        routines = getfield(state, :methods)
        replaced = Dict{Symbol,Symbol}(state.replaces)
        for name in _extension_names(state)
            if !haskey(replaced, name)
                haskey(points, name) || throw(ArgumentError(
                    "the $(_extension_kind(state)) `$(state.name)` defines `$name`, which is no point of this method; " *
                    "its points are $(pieces.points)"))
                push!(points[name].listeners, _KernelListener(getfield(routines, name), state, !_is_layer(state)))
                continue
            end
            owner = replaced[name]
            get(owners, name, nothing) === owner || throw(ArgumentError(
                "the layer `$(state.name)` replaces `$owner.$name`, which is no routine that this method opens; " *
                "the routines a layer may replace are $opened"))
            below = getfield(members, name)
            below isa _KernelLayer && name ∉ state.nexts && throw(ArgumentError(
                "the layers `$(below.owner.name)` and `$(state.name)` both replace `$owner.$name`, and " *
                "`$(state.name)` does not call `next`, so `$(below.owner.name)` would have no effect; " *
                "call `next(...)` in `$(state.name)`, or leave one of the two out"))
            members = merge(members, NamedTuple{(name,)}((_KernelLayer(getfield(routines, name), below, state),)))
        end
    end
    table = merge(members, NamedTuple{pieces.points}(Tuple(Any[points[n] for n in pieces.points])))
    table, (states..., pieces.extensions...)
end

# ---- Points ----------------------------------------------------------------

# What the point passes to one listener: the leading positional values and the
# keywords that the listener names.
Base.@nospecializeinfer function _listener_arguments(p::_KernelPoint, l::_KernelListener, @nospecialize(args), @nospecialize(kws))
    routine = l.routine
    passed = _julia_names(fieldnames(typeof(kws)))
    taken = Symbol[n for n in _julia_names(routine.keywords) if n in passed || !isdefined(routine.defaults, n)]
    who = isnothing(l.owner) ? "a listener" : "the $(_extension_kind(l.owner)) `$(l.owner.name)`"
    length(routine.positional) <= nfields(args) && issubset(taken, passed) || throw(ArgumentError(
        "the point `$(p.name)` passes $(nfields(args)) positional value$(nfields(args) == 1 ? "" : "s") and the keywords " *
        "$(Tuple(passed)); $who takes the leading positional values and any of the keywords, " *
        "not $(routine.positional) and $(routine.keywords)"))
    positional = Tuple(Any[getfield(args, i) for i in 1:length(routine.positional)])
    positional, NamedTuple{Tuple(taken)}(Tuple(Any[getfield(kws, n) for n in taken]))
end

# Before the equations of the state `i` are set up. If it is an observer, no
# name that its text assigns may be one the method has by then: a field or an
# input of a state before it, or a quantity of the source the method is built on.
function _check_observer_names(s, pieces::_KernelPieces, @nospecialize(states::Tuple), i::Int)
    observer = getfield(states, i)
    any(state -> state === observer, pieces.extensions) && !_is_layer(observer) || return
    own = "an observer may assign only its own fields, so give this one another name"
    for name in _julia_names(observer.fields)
        for j in 1:i-1
            other = getfield(states, j)
            other isa _KernelState || continue
            name in _julia_names(other.fields) || name in _julia_names(other.inputs) || continue
            throw(ArgumentError("the observer `$(observer.name)` assigns `$name`, which belongs to `$(other.name)`; $own"))
        end
        _declared(s.source, name) || isdefined(s.bindings, name) || isdefined(s.constants, name) ||
            isdefined(s.groups, name) || continue
        throw(ArgumentError("the observer `$(observer.name)` assigns `$name`, which is a quantity of the method; $own"))
    end
end
_check_observer_names(s, ::Nothing, @nospecialize(states::Tuple), i::Int) = nothing

# The quantities that are an observer's own: the fields its text assigns, and
# the arrays and states that those hold.
function _observer_own(s, observer::_KernelState)
    own = Set{Symbol}()
    for name in _julia_names(observer.fields)
        push!(own, name)
        if haskey(s.members, name)
            union!(own, s.members[name].own)
        elseif haskey(s.records, name)
            _kernel_write!(own, s.records[name])
        end
    end
    own
end

# An observer must not assign what the method computes with. Its text cannot
# name such a quantity (`_check_observer_names`), so what is left is a write
# through a value that the point passes, or through one of the observer's inputs.
Base.@nospecializeinfer function _check_observer(s, p::_KernelPoint, l::_KernelListener, @nospecialize(args), @nospecialize(kws))
    writes = Set{Symbol}()
    _kernel_writes!(writes, s, l.routine, args, kws)
    foreign = sort!(collect(setdiff(writes, _observer_own(s, l.owner))))
    isempty(foreign) || throw(ArgumentError(
        "at the point `$(p.name)` the observer `$(l.owner.name)` writes `$(first(foreign))`, which is not its own; " *
        "an observer may read what the point passes and assign only its own fields " *
        "$(l.owner.fields). Code that changes what the method computes is a layer"))
end

Base.@nospecializeinfer function _kernel_invoke(s, p::_KernelPoint, @nospecialize(args), @nospecialize(kws))
    parts = MethodInstruction[]
    for listener in p.listeners
        actuals = _listener_arguments(p, listener, args, kws)
        listener.checked && _check_observer(s, p, listener, actuals...)
        push!(parts, _kernel_invoke(s, listener.routine, actuals...))
    end
    length(parts) == 1 ? only(parts) : Sequence(parts...)
end
Base.@nospecializeinfer function _kernel_writes!(writes, s, p::_KernelPoint, @nospecialize(args), @nospecialize(kws))
    for listener in p.listeners
        _kernel_writes!(writes, s, listener.routine, _listener_arguments(p, listener, args, kws)...)
    end
end

# ---- Layers ----------------------------------------------------------------

# A layer is inlined as its routine is. While that happens the layer is on the
# list of what is being inlined, which is where `next` finds it.
Base.@nospecializeinfer function _layer_active(@nospecialize(body), s, layer::_KernelLayer)
    push!(s.active, layer)
    try
        body()
    finally
        pop!(s.active)
    end
end
Base.@nospecializeinfer _kernel_expand(s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    _layer_active(() -> _kernel_expand(s, layer.routine, args, kws), s, layer)
Base.@nospecializeinfer _kernel_invoke(s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    first(_kernel_expand(s, layer, args, kws))
Base.@nospecializeinfer _kernel_writes!(writes, s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    _layer_active(() -> _kernel_writes!(writes, s, layer.routine, args, kws), s, layer)
_kernel_routine(layer::_KernelLayer) = layer.routine

# What `next` calls: the entry that the layer replaces whose routine is the one
# being inlined.
function _kernel_next(s)
    at = findlast(f -> f isa _KernelRoutine, s.active)
    routine = isnothing(at) ? nothing : s.active[at]
    for f in Iterators.reverse(s.active)
        f isa _KernelLayer && f.routine === routine && return f.next
    end
    throw(ArgumentError("`next` calls the routine that a layer replaces, and " *
        (isnothing(routine) ? "no routine is being built here" : "`$(routine.name)` replaces none here") *
        "; define the routine as `state.routine(...) = ...` and give its state as a layer"))
end

"""Build a method from pieces: as from the states alone, with every layer in
front of the routine it replaces and every listener at its point."""
function kernel_method(ctx, pieces::_KernelPieces, entries::Tuple;
        bindings=(;), constants=(;), groups=(;), phases=(;))
    bodies, _ = _kernel_bodies(ctx, pieces.states, entries, bindings, constants, groups; phases, pieces)
    graph = method_graph(ctx)
    NamedTuple{entries}(Tuple(MethodSpec[MethodSpec(graph,body) for body in bodies]))
end
kernel_method(ctx, pieces::_KernelPieces, name::Symbol; kwargs...) =
    only(kernel_method(ctx, pieces, (name,); kwargs...))
