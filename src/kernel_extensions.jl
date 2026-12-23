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
#     @kernel zero_is_a_turn() = begin
#         nuts.turns(u, v, rho) = next(u, v, rho) | (dot(u, rho) == 0) | (dot(v, rho) == 0)
#     end
#
# Layers apply in the order given: the last one is what the method calls, and
# its `next` is the layer before it. A layer changes what the method computes,
# through the result of the routine it replaces and through what that routine
# may write of its arguments. A layer may listen at points too, and there it
# assigns only its own, as an observer does.
#
# What an extension reads. The text of an extension names its arguments (what a
# point passes, what the routine it replaces takes), its own fields, and the
# inputs in its header. Any other name of the method is refused when the method
# is built. A header names inputs of the method, or inputs of the extension's
# own, of which the builder takes an example. The header is therefore the list
# of what an extension depends on besides the points and routines it is written
# for; a value that the method computes reaches it only as an argument.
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

# One listener at a point. `reader` is that of the extension that brings it; a
# state of the method that listens has none.
struct _KernelListener
    routine::_KernelRoutine
    reader::Union{Nothing,_KernelReader}
end

# A point's entry in the routine table: its listeners in the order they run.
struct _KernelPoint
    name::Symbol
    listeners::Vector{_KernelListener}
end

# A layer's entry in the routine table. `next` is the entry it replaces: the
# routine of the method, or the layer before it.
struct _KernelLayer
    routine::_KernelRoutine
    next::Any
    reader::_KernelReader
end

# The routine of the method under the layers that replace it, where `next`
# reaches it. Its text is the method's, and reads what the method reads.
struct _KernelReplaced
    routine::_KernelRoutine
end

# The fields of a state, and its inputs where no field has the name, by the
# state they belong to.
function _note_names!(theirs::Dict{Symbol,Symbol}, state::_KernelState; inputs::Bool=true)
    for name in _julia_names(state.fields)
        theirs[name] = state.name
    end
    inputs || return theirs
    for name in _julia_names(state.inputs)
        get!(theirs, name, state.name)
    end
    theirs
end

# The routine table of the states, with every layer in front of the routine it
# replaces and a list of listeners for every point; and the states with the
# extensions behind them: their equations and fields are set up after those of
# the method; and for every extension what its text may read.
function _extend_table(@nospecialize(members::NamedTuple), @nospecialize(states::Tuple), pieces::_KernelPieces)
    # The state that owns each open routine.
    owners = Dict{Symbol,Symbol}()
    for name in pieces.open, state in states
        state isa _KernelState && isdefined(getfield(state, :methods), name) && (owners[name] = state.name)
    end
    opened = join(("`$(owners[name]).$name`" for name in pieces.open if haskey(owners, name)), ", ")
    isempty(opened) && (opened = "none")
    # What belongs to the states of the method, read from the states it is built from.
    theirs = Dict{Symbol,Symbol}()
    for state in states
        state isa _KernelState && _note_names!(theirs, state)
    end
    readers = IdDict{Any,_KernelReader}()
    for state in pieces.extensions
        others = copy(theirs)
        for other in pieces.extensions
            other === state || _note_names!(others, other; inputs=false)
        end
        readers[state] = _KernelReader(state, others)
    end
    points = Dict{Symbol,_KernelPoint}()
    for name in pieces.points
        # A state of the method itself may listen too, as the warm-up's chain does.
        listeners = isdefined(members, name) ? [_KernelListener(getfield(members, name), nothing)] : _KernelListener[]
        points[name] = _KernelPoint(name, listeners)
    end
    for state in pieces.extensions
        routines, reader = getfield(state, :methods), readers[state]
        replaced = Dict{Symbol,Symbol}(state.replaces)
        for name in _extension_names(state)
            if !haskey(replaced, name)
                haskey(points, name) || throw(ArgumentError(
                    "the $(_extension_kind(state)) `$(state.name)` defines `$name`, which is no point of this method; " *
                    "its points are $(pieces.points)"))
                push!(points[name].listeners, _KernelListener(getfield(routines, name), reader))
                continue
            end
            owner = replaced[name]
            get(owners, name, nothing) === owner || throw(ArgumentError(
                "the layer `$(state.name)` replaces `$owner.$name`, which is no routine that this method opens; " *
                "the routines a layer may replace are $opened"))
            below = getfield(members, name)
            below isa _KernelLayer && name ∉ state.nexts && throw(ArgumentError(
                "the layers `$(below.reader.owner.name)` and `$(state.name)` both replace `$owner.$name`, and " *
                "`$(state.name)` does not call `next`, so `$(below.reader.owner.name)` would have no effect; " *
                "call `next(...)` in `$(state.name)`, or leave one of the two out"))
            below isa _KernelRoutine && (below = _KernelReplaced(below))
            members = merge(members, NamedTuple{(name,)}((_KernelLayer(getfield(routines, name), below, reader),)))
        end
    end
    table = merge(members, NamedTuple{pieces.points}(Tuple(Any[points[n] for n in pieces.points])))
    table, (states..., pieces.extensions...), readers
end

# ---- Points ----------------------------------------------------------------

# What the point passes to one listener: the leading positional values and the
# keywords that the listener names.
Base.@nospecializeinfer function _listener_arguments(p::_KernelPoint, l::_KernelListener, @nospecialize(args), @nospecialize(kws))
    routine = l.routine
    passed = _julia_names(fieldnames(typeof(kws)))
    taken = Symbol[n for n in _julia_names(routine.keywords) if n in passed || !isdefined(routine.defaults, n)]
    who = isnothing(l.reader) ? "a listener" : "the $(_extension_kind(l.reader.owner)) `$(l.reader.owner.name)`"
    length(routine.positional) <= nfields(args) && issubset(taken, passed) || throw(ArgumentError(
        "the point `$(p.name)` passes $(nfields(args)) positional value$(nfields(args) == 1 ? "" : "s") and the keywords " *
        "$(Tuple(passed)); $who takes the leading positional values and any of the keywords, " *
        "not $(routine.positional) and $(routine.keywords)"))
    positional = Tuple(Any[getfield(args, i) for i in 1:length(routine.positional)])
    positional, NamedTuple{Tuple(taken)}(Tuple(Any[getfield(kws, n) for n in taken]))
end

# ---- What an extension may name ---------------------------------------------

# The scope that the text of the extension `reader` is built in.
_kernel_reading(s, reader) = s.reader === reader ? s : _KernelScope(s.source, s.bindings, s.constants, s.groups,
    s.methods, s.arguments, s.records, s.members, s.prologue, s.active, reader)

_method_inputs(s) = Tuple(sort!(collect(s.source.entries)))

# A name in the text of an extension that is none of its arguments. It may be a
# field of its own or an input in its header. Any other name of the method is
# refused. A name the method does not have is Julia's: a function, a constant.
function _kernel_reads(s, n::Symbol)
    reader = s.reader::_KernelReader
    state = reader.owner
    (n in state.fields || n in state.inputs || n === :__self__ || first(String(n)) == '#') && return
    isnothing(reader.held) || return _held_reads(s, reader, n)
    what = if n in s.source.entries
        "is an input of the method: name it in the header, as in `@kernel $(state.name)($n) = begin ... end`"
    elseif isdefined(s.methods, n)
        "is a routine of the method: an extension calls the routine it replaces as `next`, and no other"
    elseif haskey(reader.theirs, n)
        "belongs to `$(reader.theirs[n])`"
    elseif haskey(s.records, n) || haskey(s.members, n) || isdefined(s.groups, n) || _declared(s.source, n)
        "is a value of the method"
    elseif isdefined(s.constants, n) || isdefined(s.bindings, n)
        "is bound when the method is built"
    else
        return
    end
    throw(ArgumentError(
        "the $(_extension_kind(state)) `$(state.name)` names `$n`, which it does not take: `$n` $what. " *
        "The text of an extension reads its arguments (what a point passes, or what the routine it replaces takes), " *
        "its own fields $(state.fields) and the inputs in its header $(state.inputs)"))
end

# ---- A state held in place of another ----------------------------------------
#
# A state can hold another one, as in `da = dual_averaging(; target)`, call its
# updates and read its values. A builder that binds a state under that name,
# `bindings = (; dual_averaging=my_rule)`, has the bound one held instead. What
# the holder uses of it is a promise that the builder writes down and checks
# (`_check_held`). The text of the bound state names its inputs, its fields and
# its arguments, and nothing else of the method.

function _held_reader(s, state::_KernelState)
    isdefined(s.bindings, state.name) || return nothing
    bound = getfield(s.bindings, state.name)
    bound === state && return nothing
    bound isa _KernelState || throw(ArgumentError(
        "the binding `$(state.name)` is a `$(typeof(bound))`. It stands for a state that another one holds, so it is " *
        "a state itself, as in `@kernel my_rule(fields...; inputs...) = begin ... end`"))
    _KernelReader(bound, Dict{Symbol,Symbol}(), state.name)
end

function _held_reads(s, reader::_KernelReader, n::Symbol)
    state = reader.owner
    # Its scope has its own updates, and a held state of its own, under their names.
    (isdefined(s.methods, n) || haskey(s.members, n)) && return
    what = if n in s.source.entries
        "is an input of the method"
    elseif _declared(s.source, n) || haskey(s.records, n)
        "is a value of the method"
    elseif isdefined(s.constants, n) || isdefined(s.bindings, n)
        "is bound when the method is built"
    else
        return
    end
    throw(ArgumentError(
        "the state `$(state.name)`, held in place of `$(reader.held)`, names `$n`, which it does not take: `$n` $what. " *
        "The text of a held state reads its arguments, its fields $(state.fields) and its inputs $(state.inputs); " *
        "what it needs of the method is an input in its header that the state holding it gives"))
end

# What a state uses of one it holds: the `inputs` it gives, the `updates` it
# calls with their number of arguments, and the `values` it reads. A state
# bound in its place gives all of them.
function _check_held(@nospecialize(state), promise::NamedTuple, role::String)
    state isa _KernelState || throw(ArgumentError(
        "the $role is a `$(typeof(state))`; it is a state, as in `@kernel my_rule(fields...; inputs...) = begin ... end`"))
    said = "the $role `$(state.name)`"
    for n in promise.inputs
        n in state.inputs || throw(ArgumentError(
            "$said takes no input `$n`, which the state holding it gives; its header names $(state.inputs)"))
    end
    for (n, count) in pairs(promise.updates)
        isdefined(state.methods, n) || throw(ArgumentError(
            "$said has no update `$n`, which the state holding it calls; its updates are $(keys(state.methods))"))
        routine = getfield(state.methods, n)
        length(routine.positional) == count && isempty(routine.keywords) || throw(ArgumentError(
            "the update `$n` of $said takes $((routine.positional..., routine.keywords...)); " *
            "the state holding it calls it with $count argument$(count == 1 ? "" : "s")"))
    end
    for n in promise.values
        n in state.fields || n in state.inputs || throw(ArgumentError(
            "$said gives no value `$n`, which the state holding it reads; it gives $((state.inputs..., state.fields...))"))
    end
    state
end

# The values that a holder carries for a state it holds as `stem`: `da_mu` for
# the input `mu`. `start` gives an example of each by the held state's own
# names. Every input that the holder does not give needs one, or a default;
# `settings` are those with a default, which the holder may carry too.
function _held_slots(stem::Symbol, state::_KernelState, start::NamedTuple, given::Tuple)
    carried = filter(n -> n ∉ given, state.inputs)
    for n in keys(start)
        n in carried || throw(ArgumentError(
            "the start of `$(state.name)` names `$n`, which is no input of it that its holder carries; those are $carried"))
    end
    for n in carried
        haskey(start, n) || isdefined(state.defaults, n) || throw(ArgumentError(
            "the start of `$(state.name)` has no value for its input `$n`; give one for each of " *
            "$(filter(n -> !isdefined(state.defaults, n), carried)), as in `(; $n=...)`"))
    end
    slots(names) = NamedTuple{map(n -> Symbol(stem, :_, n), names)}(map(n -> start[n], names))
    (; settings=slots(filter(n -> isdefined(state.defaults, n), keys(start))),
        fields=slots(filter(n -> !isdefined(state.defaults, n), keys(start))))
end

# Every input in the header of an extension is an input of the method: one the
# method has, or one that the builder was given an example of for the extension.
function _check_header(s, reader::_KernelReader)
    state = reader.owner
    for name in _julia_names(state.inputs)
        (name in s.source.entries || isdefined(s.groups, name)) && continue
        why = if haskey(reader.theirs, name)
            ": it belongs to `$(reader.theirs[name])`"
        elseif _declared(s.source, name) || haskey(s.records, name) || haskey(s.members, name) ||
                isdefined(s.bindings, name) || isdefined(s.constants, name) || isdefined(s.methods, name)
            ": the method computes or binds it"
        elseif isdefined(state.defaults, name)
            continue    # its default computes it, so it is the extension's own
        else
            ""
        end
        throw(ArgumentError(
            "the $(_extension_kind(state)) `$(state.name)` takes `$name` in its header, which is no input of this method$why. " *
            "A header names inputs of the method, which are $(_method_inputs(s)), and inputs of the extension's own, " *
            "of which the builder takes an example, as in `inputs=(; $name=...)`. A value that the method computes " *
            "reaches an extension as an argument: at a point, or of the routine it replaces"))
    end
end

# No name that the text of an extension assigns may be one the method has by
# then: a field or an input of a state before it, or a quantity of the source
# the method is built on.
function _check_assigned(s, reader::_KernelReader, @nospecialize(states::Tuple), i::Int)
    state = reader.owner
    own = "an extension may assign only its own fields, so give this one another name"
    for name in _julia_names(state.fields)
        for j in 1:i-1
            other = getfield(states, j)
            other isa _KernelState || continue
            name in _julia_names(other.fields) || name in _julia_names(other.inputs) || continue
            throw(ArgumentError("the $(_extension_kind(state)) `$(state.name)` assigns `$name`, which belongs to `$(other.name)`; $own"))
        end
        _declared(s.source, name) || isdefined(s.bindings, name) || isdefined(s.constants, name) ||
            isdefined(s.groups, name) || continue
        throw(ArgumentError("the $(_extension_kind(state)) `$(state.name)` assigns `$name`, which is a quantity of the method; $own"))
    end
end

# Before the equations of the state `i` are set up: the scope they are built
# in. An extension is checked here, and reads only what it takes.
function _extension_scope(s, readers::IdDict, @nospecialize(states::Tuple), i::Int)
    reader = get(readers, getfield(states, i), nothing)
    isnothing(reader) && return s
    _check_header(s, reader)
    _check_assigned(s, reader, states, i)
    _kernel_reading(s, reader)
end
_extension_scope(s, ::Nothing, @nospecialize(states::Tuple), i::Int) = s

# The quantities that are an extension's own: the fields its text assigns, and
# the arrays and states that those hold.
function _extension_own(s, state::_KernelState)
    own = Set{Symbol}()
    for name in _julia_names(state.fields)
        push!(own, name)
        if haskey(s.members, name)
            union!(own, s.members[name].own)
        elseif haskey(s.records, name)
            _kernel_write!(own, s.records[name])
        end
    end
    own
end

# At a point an extension must not assign what the method computes with. Its
# text cannot name such a quantity (`_check_assigned`), so what is left is a
# write through a value that the point passes, or through one of its inputs.
Base.@nospecializeinfer function _check_listener(s, p::_KernelPoint, l::_KernelListener, @nospecialize(args), @nospecialize(kws))
    state = l.reader.owner
    writes = Set{Symbol}()
    _kernel_writes!(writes, s, l.routine, args, kws)
    foreign = sort!(collect(setdiff(writes, _extension_own(s, state))))
    isempty(foreign) || throw(ArgumentError(
        "at the point `$(p.name)` the $(_extension_kind(state)) `$(state.name)` writes `$(first(foreign))`, which is not its own; " *
        "at a point an extension reads what the point passes and assigns only its own fields $(state.fields). " *
        "What the method computes changes through a routine that it opens, which a layer replaces"))
end

Base.@nospecializeinfer function _kernel_invoke(s, p::_KernelPoint, @nospecialize(args), @nospecialize(kws))
    parts = MethodInstruction[]
    for listener in p.listeners
        actuals = _listener_arguments(p, listener, args, kws)
        scope = _kernel_reading(s, listener.reader)
        isnothing(listener.reader) || _check_listener(scope, p, listener, actuals...)
        push!(parts, _kernel_invoke(scope, listener.routine, actuals...))
    end
    length(parts) == 1 ? only(parts) : Sequence(parts...)
end
Base.@nospecializeinfer function _kernel_writes!(writes, s, p::_KernelPoint, @nospecialize(args), @nospecialize(kws))
    for listener in p.listeners
        _kernel_writes!(writes, _kernel_reading(s, listener.reader), listener.routine,
            _listener_arguments(p, listener, args, kws)...)
    end
end

# ---- Layers ----------------------------------------------------------------

# A layer is inlined as its routine is, in the scope its text reads in. While
# that happens the layer is on the list of what is being inlined, which is
# where `next` finds it.
Base.@nospecializeinfer function _layer_active(@nospecialize(body), s, layer::_KernelLayer)
    push!(s.active, layer)
    try
        body()
    finally
        pop!(s.active)
    end
end
Base.@nospecializeinfer _kernel_expand(s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    _layer_active(() -> _kernel_expand(_kernel_reading(s, layer.reader), layer.routine, args, kws), s, layer)
Base.@nospecializeinfer _kernel_invoke(s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    first(_kernel_expand(s, layer, args, kws))
Base.@nospecializeinfer _kernel_writes!(writes, s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    _layer_active(() -> _kernel_writes!(writes, _kernel_reading(s, layer.reader), layer.routine, args, kws), s, layer)
_kernel_routine(layer::_KernelLayer) = layer.routine

# Under the layers the text is the method's again.
Base.@nospecializeinfer _kernel_expand(s, below::_KernelReplaced, @nospecialize(args), @nospecialize(kws)) =
    _kernel_expand(_kernel_reading(s, nothing), below.routine, args, kws)
Base.@nospecializeinfer _kernel_invoke(s, below::_KernelReplaced, @nospecialize(args), @nospecialize(kws)) =
    first(_kernel_expand(s, below, args, kws))
Base.@nospecializeinfer _kernel_writes!(writes, s, below::_KernelReplaced, @nospecialize(args), @nospecialize(kws)) =
    _kernel_writes!(writes, _kernel_reading(s, nothing), below.routine, args, kws)
_kernel_routine(below::_KernelReplaced) = below.routine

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
