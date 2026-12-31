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
    named = Symbol[_free_slot(ctx, Symbol(stem, :_, n)) for n in functions]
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
    _KernelScope(ctx, bindings, (;), groups, methods, Dict{Symbol,Any}(), nothing, records, Dict{Symbol,Any}(),
        s.prologue, s.active, nothing)
end

# The state as its holder has it: of its updates those that the holder calls.
function _holders_view(held::_ConfiguredState)
    state = held.state
    updates = map(n -> getfield(state.methods, n), held.updates)
    _KernelState(state.inputs, state.equations, updates, state.defaults, state.unpacked, state.fields,
        Symbol(held.maker), (), ())
end

# The layouts that no equation of the text gives, each by a rule from that of
# another value, so that it follows the sizes of the state that is held and no
# size of an example. And the range in which an input has to be at entry.
function _held_layouts!(ctx, held::_ConfiguredState, scope)
    slot(path) = foldl(getfield, Base.tail(path); init=getfield(scope.groups, first(path)))
    for (name, (path, rule)) in held.layouts
        _layout_rule!(rule, ctx, (getfield(scope.groups, name)::Symbol,), (slot(path)::Symbol,))
    end
    for n in _julia_names(fieldnames(typeof(held.ranges)))
        push!(ctx.build.ranges, getfield(scope.groups, n)::Symbol => getfield(held.ranges, n))
    end
end

# A holder's listener runs inside a transition of the state that it holds. What
# that transition computes with, it reads and does not write: the phase point,
# what the holder gave the state, and what the state keeps. `s` is the scope of
# the held state.
function _check_holders_listener(s, p::_KernelPoint, l::_KernelListener, writes::Set{Symbol})
    ctx, theirs = s.source, Set{Symbol}()
    _kernel_write!(theirs, s.groups)
    foreach(made -> made isa NamedTuple && _kernel_write!(theirs, made), values(s.records))
    for slot in sort!(collect(writes))
        isnothing(_part_in(ctx, slot, theirs)) && !any(n -> _is_part_of(ctx, n, slot), theirs) && continue
        throw(ArgumentError("`$(_kernel_routine(l.routine).name)` listens at the point `$(p.name)`, inside a transition, " *
            "and writes `$slot`, with which the transition computes. A listener reads what the point passes and writes " *
            "values of the state that gives it. Change what a transition computes with between two of them, on a line " *
            "after the call that makes one"))
    end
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
# holder's named tuple has, and for each of the others a value of its own.
function _held_phase!(s, held::_ConfiguredState, name::Symbol, actual::Dict{Symbol,Any})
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
        slots[port] = ids[id] = port in functions ? Symbol(name, :_, port) :
            isdefined(given, port) ? _pack!(ctx, getfield(given, port)) : _free_slot(ctx, Symbol(stem, :_, port))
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
# before the first step, so the target is not asked for them again. The other
# fields follow from a momentum that the transition draws.
function _entry_starts!(ctx, phase, given::NamedTuple, computed)
    starts = Pair{Symbol,Symbol}[]
    for port in computed
        isdefined(given, port) || continue
        slot = getfield(given, port)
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
        port in phase.cached || continue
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
