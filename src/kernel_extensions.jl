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

"""The texts of a method: the states it is built from, the points at which
added code may listen, and the observers that do."""
struct _KernelPieces
    states::Tuple
    points::Tuple{Vararg{Symbol}}
    observers::Tuple
end
_KernelPieces(states::Tuple; points=(), observers=()) = _KernelPieces(states, Tuple(points), Tuple(observers))

# One listener at a point. `owner` is the observer that brings it; a state of
# the method that listens has none.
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

Base.@nospecializeinfer function _kernel_invoke(s, p::_KernelPoint, @nospecialize(args), @nospecialize(kws))
    parts = MethodInstruction[]
    for listener in p.listeners
        push!(parts, _kernel_invoke(s, listener.routine, _listener_arguments(p, listener, args, kws)...))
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
