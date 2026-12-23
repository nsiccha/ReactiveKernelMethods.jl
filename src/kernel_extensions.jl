# Extending a method that is built from states. A prototype: nothing here is
# exported, and the spellings are open.
#
# The author of a method names its points: routines that the method's text
# calls and that do nothing by themselves. A point passes its values by name,
# as in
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

"""The texts of a method: the states it is built from, the points at which
added code may listen, and the observers that do."""
struct _KernelPieces
    states::Tuple
    points::Tuple{Vararg{Symbol}}
    observers::Tuple
end
_KernelPieces(states::Tuple; points=(), observers=()) = _KernelPieces(states, Tuple(points), Tuple(observers))

# One listener at a point. `owner` is the observer that brings it. A state of
# the method that listens has none: the method's own text may assign its fields.
struct _KernelListener
    routine::_KernelRoutine
    owner::Union{Nothing,_KernelState}
end

# A point's entry in the routine table: its listeners in the order they run.
struct _KernelPoint
    name::Symbol
    listeners::Vector{_KernelListener}
end

# The routine table of the states, with a list of listeners for every point,
# and the states with the observers behind them: an observer's equations and
# fields are set up after those of the method.
function _extend_table(@nospecialize(members::NamedTuple), @nospecialize(states::Tuple), pieces::_KernelPieces)
    points = Dict{Symbol,_KernelPoint}()
    for name in pieces.points
        # A state of the method itself may listen too, as the warm-up's chain does.
        listeners = isdefined(members, name) ? [_KernelListener(getfield(members, name), nothing)] : _KernelListener[]
        points[name] = _KernelPoint(name, listeners)
    end
    for observer in pieces.observers
        observer isa _KernelState || throw(ArgumentError(
            "an observer is a state with routines, defined with `@kernel name(...) = begin ... end`; got a $(typeof(observer))"))
        routines = getfield(observer, :methods)
        for name in _julia_names(fieldnames(typeof(routines)))
            haskey(points, name) || throw(ArgumentError(
                "the observer `$(observer.name)` defines `$name`, which is no point of this method; " *
                "its points are $(pieces.points)"))
            push!(points[name].listeners, _KernelListener(getfield(routines, name), observer))
        end
    end
    table = merge(members, NamedTuple{pieces.points}(Tuple(Any[points[n] for n in pieces.points])))
    table, (states..., pieces.observers...)
end

# What the point passes to one listener: the leading positional values and the
# keywords that the listener names.
Base.@nospecializeinfer function _listener_arguments(p::_KernelPoint, l::_KernelListener, @nospecialize(args), @nospecialize(kws))
    routine = l.routine
    passed = _julia_names(fieldnames(typeof(kws)))
    taken = Symbol[n for n in _julia_names(routine.keywords) if n in passed || !isdefined(routine.defaults, n)]
    who = isnothing(l.owner) ? "a listener" : "the observer `$(l.owner.name)`"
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
    any(o -> o === observer, pieces.observers) || return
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
# name such a field (`_extend_table`), so what is left is a write through a
# value that the point passes, or through one of the observer's own inputs.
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
        isnothing(listener.owner) || _check_observer(s, p, listener, actuals...)
        push!(parts, _kernel_invoke(s, listener.routine, actuals...))
    end
    length(parts) == 1 ? only(parts) : Sequence(parts...)
end
Base.@nospecializeinfer function _kernel_writes!(writes, s, p::_KernelPoint, @nospecialize(args), @nospecialize(kws))
    for listener in p.listeners
        _kernel_writes!(writes, s, listener.routine, _listener_arguments(p, listener, args, kws)...)
    end
end

"""Build a method from pieces: as from the states alone, with every observer
listening at the points whose routines it defines."""
function kernel_method(ctx, pieces::_KernelPieces, entries::Tuple;
        bindings=(;), constants=(;), groups=(;), phases=(;))
    bodies, _ = _kernel_bodies(ctx, pieces.states, entries, bindings, constants, groups; phases, pieces)
    graph = method_graph(ctx)
    NamedTuple{entries}(Tuple(MethodSpec[MethodSpec(graph,body) for body in bodies]))
end
kernel_method(ctx, pieces::_KernelPieces, name::Symbol; kwargs...) =
    only(kernel_method(ctx, pieces, (name,); kwargs...))
