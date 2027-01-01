# A state that a builder of this package hands to an author with all that its
# text needs (`_ConfiguredState`, kernel_methods.jl): the functions that it
# calls, what it takes as fixed, the equations of its phase point and the
# layouts that no equation gives. The author holds it as any state is held
# (`_hold_state!`, kernel_records.jl). What differs is here.
#
# Everything that comes with such a state belongs to the one state that is
# held. Its functions stand under names of its own, `tree_target` for the
# `target` of the state held as `tree`. What it takes as fixed is held in the
# table of its own scope, as a value that an equation of the state fixed, and is
# no name of `constants`. So a holder can have values under the same names, and
# two such states with other settings do not mix.

# The scope of the held state's text. `methods` has what the holder gave for
# each point, an update of its own or none.
Base.@nospecializeinfer function _configured_scope(s, held::_ConfiguredState, stem::Symbol,
        @nospecialize(record::NamedTuple), @nospecialize(methods::NamedTuple))
    ctx = s.source
    functions = _julia_names(fieldnames(typeof(held.bindings)))
    named = Symbol[Symbol(stem, :_, n) for n in functions]
    bindings = NamedTuple{Tuple(named)}(Tuple(Any[_sampler_binding(n, getfield(held.bindings, n)) for n in functions]))
    z, (group, fields) = getfield(record, held.phase.input), held.phase.point
    groups = merge(record, NamedTuple{Tuple(functions)}(Tuple(named)),
        NamedTuple{(group,)}((NamedTuple{fields}(map(n -> getfield(z, n), fields)),)))
    records = Dict{Symbol,Any}(n => _Built(value) for (n, value) in pairs(held.fixed))
    listens = false
    for n in _julia_names(held.points)
        update = getfield(methods, n)
        listeners = update isa _GivenMethod ? [_KernelListener(update, nothing)] : _KernelListener[]
        listens |= !isempty(listeners)
        methods = merge(methods, NamedTuple{(n,)}((_KernelPoint(n, listeners, Set{Symbol}()),)))
    end
    records[held.observed] = _Built(listens)
    # Of what the holder has in `constants` the text knows what it was given, as `max_depth` under that name.
    known = Symbol[n for n in _record_slots(record) if isdefined(s.constants, n) && !_declared(ctx, n)]
    constants = NamedTuple{Tuple(known)}(Tuple(Any[getfield(s.constants, n) for n in known]))
    _KernelScope(ctx, bindings, constants, groups, methods, Dict{Symbol,Any}(), nothing, records, Dict{Symbol,Any}(),
        s.prologue, s.active, nothing)
end

# The names that the texts around the held state have, and those that the build made so far. An input is a quantity here
# already. What a text assigns becomes one only where its line is built, and a holder that is held itself has its names
# as the slots of its record.
function _names_around(s)
    facts, names = s.source.build, Set{Symbol}(keys(s.source.index))
    _kernel_write!(names, s.groups)
    union!(names, facts.assigned, keys(facts.constants), keys(facts.fixed), keys(facts.kept),
        _julia_names(fieldnames(typeof(s.bindings))))
end
# How the names of all that belongs to the held state begin: `tree`, as in `tree_depth`, where no name around it begins
# with `tree_`. A holder may well keep a `tree_depth` or a `tree_target` of its own, and it is not the state's.
function _own_stem(s, stem::Symbol)
    names = _names_around(s)
    while any(n -> startswith(String(n), string(stem, '_')), names)
        stem = Symbol(stem, :_)
    end
    stem
end
# A name for a value of the phase point that the holder's named tuple does not have.
function _own_slot(s, name::Symbol)
    names = _names_around(s)
    while name in names
        name = Symbol(name, :_)
    end
    name
end

# The state as its holder has it: of its updates those that the holder calls.
function _holders_view(held::_ConfiguredState)
    state = held.state
    updates = map(n -> getfield(state.methods, n), held.updates)
    _KernelState(state.inputs, state.equations, updates, state.defaults, state.unpacked, state.fields, state.carried,
        Symbol(held.maker), (), ())
end

# The layouts that no equation of the text gives, each by a rule from that of
# another value, so that it follows the sizes of the state that is held and no
# size of an example. And the range in which an input has to be: a number that
# the build knows is tested here, any other at entry (`_entry_conditions`).
function _held_layouts!(ctx, held::_ConfiguredState, scope, name::Symbol)
    slot(path) = foldl(getfield, Base.tail(path); init=getfield(scope.groups, first(path)))
    for (n, (path, rule)) in held.layouts
        _layout_rule!(rule, ctx, (getfield(scope.groups, n)::Symbol,), (slot(path)::Symbol,))
    end
    for n in _julia_names(fieldnames(typeof(held.ranges)))
        value, range = getfield(scope.groups, n), getfield(held.ranges, n)
        known = _kernel_static(scope, value)
        if known === _not_built
            push!(ctx.build.ranges, (value::Symbol, range, Symbol(name, :., n)))
        else
            known isa Integer && known in range || throw(ArgumentError(
                "`$name.$n` must be in $range, and `constants` gives it $(repr(known))"))
        end
    end
end

# A holder's listener runs inside a transition of the state that it holds. What
# that transition computes with, it reads and does not write: the phase point,
# what the holder gave the state, and what the state keeps. Nor does it write a
# value from which an equation computes one of these, at any distance: after
# `step_size = exp(log_step)` a write of `log_step` gives the next leaf another
# step size. `s` is the scope of the held state.
function _check_holders_listener(s, p::_KernelPoint, l::_KernelListener, writes::Set{Symbol})
    ctx, theirs = s.source, Set{Symbol}()
    _kernel_write!(theirs, s.groups)
    foreach(made -> made isa NamedTuple && _kernel_write!(theirs, made), values(s.records))
    named(slot) = something(_listed(ctx, slot), String(slot))
    refuse(slot, why) = throw(ArgumentError("`$(_kernel_routine(l.routine).name)` listens at the point `$(p.name)`, " *
        "inside a transition, and writes `$(named(slot))`, $why. A listener reads what the point passes and writes " *
        "values of the state that gives it. Change what a transition computes with between two of them, on a line " *
        "after the call that makes one"))
    for slot in sort!(collect(writes))
        isnothing(_part_in(ctx, slot, theirs)) && !any(n -> _is_part_of(ctx, n, slot), theirs) && continue
        refuse(slot, "with which the transition computes")
    end
    whole = _wholes(ctx)
    changed = filter!(n -> _kernel_affected(ctx, n, writes, whole), sort!(collect(theirs)))
    isempty(changed) && return
    # The one said is what the state was given, and not what its own equations make of that.
    follows(n) = any(in(changed), _quantity(ctx, n).dependencies)
    name = changed[something(findfirst(!follows, changed), 1)]
    refuse(_changed_by(ctx, name, writes, whole),
        "from which an equation computes `$(named(name))`, with which the transition computes")
end

# ---- The phase point ---------------------------------------------------------

# The holder's phase point is a named tuple of values: a position, the metric,
# and those of the other values that its author wants to have at entry and to get
# back. The equations come with the held state, which knows the target. They are
# put on the quantities of the holder's named tuple. So an assignment
# `z.inverse_mass = ...` in the holder's text is one to what the held state
# reads, and the holder's `z.logdensity`, where `z` has that field, is the
# density at `z.position` wherever the text reads it.
#
# `actual` takes the whole phase point for the input: the fields that the
# holder's named tuple has, and for each of the others a value of its own. The
# names of the held state's functions begin with `start` (`_own_stem`).
function _held_phase!(s, held::_ConfiguredState, name::Symbol, start::Symbol, actual::Dict{Symbol,Any})
    ctx, phase = s.source, held.phase
    input = phase.input
    haskey(actual, input) || throw(ArgumentError("the state `$name` is given no phase point. Hand it the one that it " *
        "moves as the first argument, a named tuple with the fields $(join(("`$n`" for n in phase.needed), " and "))"))
    given = _held_point!(s, held, name, actual[input])
    # Two states can move one phase point in turn. It has one set of equations.
    kept = get(ctx.instances, (:held_phase, given), nothing)
    if !isnothing(kept)
        first(kept) === held.same || throw(ArgumentError("the state `$name` moves a phase point that another state " *
            "moves too, and the two were made with other targets, metrics or float types. Make both from the same " *
            "ones, or give each a phase point of its own"))
        actual[input] = last(kept)
        return
    end
    spec = phase.spec
    have = getfield(spec, :have_names)
    functions = filter(n -> isdefined(held.bindings, n), have)
    stem = something(_record_name(s, given), Symbol(name, :_, input))
    ids, slots = Dict{ReactiveKernels.ValueId,Symbol}(), Dict{Symbol,Symbol}()
    for (id, port) in _phase_names(spec)
        slots[port] = ids[id] = port in functions ? Symbol(start, :_, port) :
            isdefined(given, port) ? _pack!(ctx, getfield(given, port)) : _own_slot(s, Symbol(stem, :_, port))
    end
    _phase_axes!(ctx, phase, given, slots)
    for port in have
        (port in functions || isdefined(given, port)) && continue
        slot = _source_slot(ctx, slots[port])
        isdefined(phase.absent, port) || continue
        # A value that the author left out and that no line writes.
        value = getfield(phase.absent, port)
        ctx.quantities[ctx.index[slot]] = Quantity(slot, (), _record_equation(ctx, Symbol[], value, ()))
        _layout_rule!(Returns(value), ctx, (slot,), ())
    end
    starts = _entry_starts!(ctx, phase, given, filter(n -> n ∉ have, getfield(spec, :port_order)))
    position = slots[:position]
    for port in phase.vectors
        isdefined(given, port) || _layout_rule!(only, ctx, (slots[port],), (position,))
    end
    for port in phase.numbers
        isdefined(given, port) || _layout_rule!(args -> zero(eltype(only(args))), ctx, (slots[port],), (position,))
    end
    _attach_kernel!(ctx, spec, NamedTuple{Tuple(slots[n] for n in functions)}(
        Tuple(Any[_sampler_binding(n, getfield(held.bindings, n)) for n in functions])); names=ids, prefix=stem)
    isempty(starts) || push!(s.prologue, CopyFields(Tuple(first.(starts)), Tuple(last.(starts))))
    record = _phase_record(spec, ids, functions)
    _note_state!(ctx, stem, record, (spec, Any[]), Symbol[n for n in have if n ∉ functions])
    ctx.instances[(:held_phase, given)] = (held.same, record)
    actual[input] = record
    nothing
end

# The holder's named tuple as a record whose fields can be written, under the
# name that the holder's text has for it, with the fields that it needs.
Base.@nospecializeinfer function _held_point!(s, held::_ConfiguredState, name::Symbol, @nospecialize(x))
    phase = held.phase
    needs = "the state `$name` moves a phase point: a named tuple with the fields " *
        "$(join(("`$n`" for n in phase.needed), " and ")), and any of $(join(("`$n`" for n in phase.optional), ", "))"
    point = x isa Symbol && x !== :self ? _parts!(s.source, x) : x
    point isa NamedTuple || throw(ArgumentError("$needs. What it is given has no fields that are known here"))
    if x isa Symbol
        _kernel_named(s, x) === x && (s.records[x] = point)
        for n in _julia_names(fieldnames(typeof(s.groups)))
            getfield(s.groups, n) === x && (s.records[n] = point)
        end
    end
    for n in phase.needed
        isdefined(point, n) || throw(ArgumentError("$needs. The one that it is given has no `$n`"))
    end
    _check_phase_example(s.source, phase, point)
    point
end
function _check_phase_example(ctx, phase, point::NamedTuple)
    isnothing(ctx.layouts) && return
    for (n, (T, dims)) in pairs(phase.kinds)
        slot = getfield(point, n)
        found = slot isa Symbol ? _layout_found(ctx, slot; spare=false) : nothing
        isnothing(found) && continue
        value = something(found)
        value isa AbstractArray{T,dims} && continue
        shape(d) = d == 1 ? "vector" : d == 2 ? "matrix" : "array with $d axes"
        is = value isa AbstractArray ? "$(shape(ndims(value))) of $(eltype(value))" : "$(typeof(value))"
        throw(ArgumentError("`$n` of the phase point is a $is, and the state that moves it was made for a " *
            "$(shape(dims)) of $T: $(phase.said)"))
    end
end

# The place among the entry values of a quantity that is one, or a field of one.
function _entry_place(ctx, slot::Symbol)
    fields = Symbol[]
    while slot ∉ ctx.entries
        at = findfirst(==(slot), ctx.projections)
        isnothing(at) && return nothing
        slot = first(at)
        pushfirst!(fields, last(at))
    end
    value, places = ctx.layouts.values[slot], Int[]
    for n in fields
        value isa NamedTuple && isdefined(value, n) || return nothing
        push!(places, findfirst(==(n), fieldnames(typeof(value)))::Int)
        value = getfield(value, n)
    end
    _EntryPath(slot, Tuple(fields), Tuple(places)), value
end

# The metric and the vectors of the phase point have one entry for each
# coordinate of the position. The equations do not say it of what comes in at
# entry, so it is declared there, by the position's own axis.
function _phase_axes!(ctx, phase, given::NamedTuple, slots)
    isnothing(ctx.layouts) && return
    found = _entry_place(ctx, slots[:position])
    isnothing(found) && return
    d = _EntrySize(first(found), 1, length(last(found)))
    touched = Set{Symbol}()
    for port in (phase.metric, phase.vectors...)
        slot = isdefined(given, port) ? getfield(given, port) : nothing
        there = slot isa Symbol ? _entry_place(ctx, slot) : nothing
        isnothing(there) && continue
        path, value = there
        value isa AbstractArray && all(==(d.example), size(value)) || throw(DimensionMismatch(
            "$(_entry_text(path)) has the size $(value isa AbstractArray ? size(value) : ()), and " *
            "$(_entry_text(d.array)) has $(d.example) entries"))
        push!(get!(Vector{Any}, ctx.instances, (:held_axes, path.name)), path.fields => d)
        push!(touched, path.name)
    end
    for root in touched
        tied = ctx.instances[(:held_axes, root)]
        _declare_axes!(ctx, root) do path, i, n
            at = findfirst(t -> first(t) == path.fields, tied)
            isnothing(at) ? _EntrySize(path, i, n) : last(tied[at])
        end
    end
end

# A field of the holder's named tuple that the phase point computes. It gets the
# equation of the phase point in place of the one that reads it from the entry.
# What comes in with the position, its density and its gradient, is copied to it
# before the first step, so the target is not asked for them again. A field
# that follows from the momentum is refused: a transition draws that anew.
function _entry_starts!(ctx, phase, given::NamedTuple, computed)
    starts = Pair{Symbol,Symbol}[]
    for port in computed
        isdefined(given, port) || continue
        slot = getfield(given, port)
        port in phase.cached || throw(ArgumentError("`$port` of the phase point follows from the momentum, which each " *
            "transition draws, so it has no value to come in with. Leave `$port` out of the named tuple that the state " *
            "moves"))
        slot isa Symbol || throw(ArgumentError("`$port` of the phase point is a named tuple here, and the state that " *
            "moves the phase point computes one value of that name"))
        delete!(ctx.roots, slot)
        q = _quantity(ctx, slot)
        isnothing(q.kernel) && continue         # an input of the method, which has its value at entry
        read = findfirst(==(slot), ctx.projections)
        isnothing(read) && throw(ArgumentError(
            "`$port` of the phase point is given by an equation here, and the state that moves the phase point computes " *
            "it from the position. Leave `$port` out"))
        ctx.quantities[ctx.index[slot]] = Quantity(slot)
        start = _source_slot(ctx, _free_slot(ctx, Symbol(slot, :_at_entry)))
        ctx.quantities[ctx.index[start]] = Quantity(start, q.dependencies, q.kernel)
        haskey(ctx.types, slot) && (ctx.types[start] = ctx.types[slot])
        # It is a field of the named tuple as that came in, so its equation goes on reading that one where the other
        # readers are given the fields as they are now (`_join_parts!`). No field that a text can name has this name,
        # and `slot` stays the quantity of the field.
        ctx.projections[first(read) => Symbol("#", port, "_at_entry")] = start
        _layout_rule!(only, ctx, (start,), (slot,))
        push!(starts, slot => start)
    end
    starts
end
