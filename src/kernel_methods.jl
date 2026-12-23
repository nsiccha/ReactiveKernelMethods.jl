# Stateful @kernel definitions belong to RKM. Numerical recipes, including
# those inside a state definition, go through ReactiveKernels' own @kernel.
struct _KernelRoutine{F,W}
    name::Symbol
    positional::Tuple
    keywords::Tuple
    locals::Tuple
    returns::Tuple
    build::F
    writes!::W
    defaults::NamedTuple      # arguments a caller can omit => their assignment
    unpacked::Tuple           # arguments whose fields the update can write
    read_first::Tuple         # arguments that only the first statement reads, as in `z.momentum = momentum`
end

struct _KernelState{F,M}
    inputs::Tuple
    equations::F
    methods::M
    defaults::NamedTuple
    unpacked::Tuple
    fields::Tuple             # the names its equations and methods assign, besides the inputs
end

# Several states that are one text, as one state: the inputs, the equations,
# the fields and the updates of all of them. They call each other's updates by
# name and share every field, as they do when they are compiled together, and
# the result is held and compiled like any state. An update that one of them
# takes as an input and another defines is that update.
function _joined_state(states::_KernelState...)
    isempty(states) && throw(ArgumentError("no state to join"))
    methods = (;)
    for state in states
        added = getfield(state, :methods)
        both = intersect(_julia_names(fieldnames(typeof(methods))), _julia_names(fieldnames(typeof(added))))
        isempty(both) || throw(ArgumentError(
            "two of the joined states have an update `$(first(both))`; give one of the two another name"))
        methods = merge(methods, added)
    end
    inputs = Symbol[]
    for state in states, n in _julia_names(state.inputs)
        n in inputs || isdefined(methods, n) || push!(inputs, n)
    end
    defaults = (;)
    for state in states
        defaults = merge(defaults, state.defaults)
    end
    defaults = Base.structdiff(defaults, methods)
    unpacked, fields = Symbol[], Symbol[]
    for state in states
        union!(unpacked, _julia_names(state.unpacked))
        union!(fields, _julia_names(state.fields))
    end
    equations = scope -> begin
        result = Sequence()
        for state in states
            result = getfield(state, :equations)(scope)
        end
        result
    end
    _KernelState(Tuple(inputs), equations, methods, defaults, Tuple(unpacked), Tuple(setdiff(fields, inputs)))
end

# A state inside another one (`da = dual_averaging(...)` in the state's
# equations). `record` names the slot or record behind each of its inputs and
# fields; `scope` resolves them while its equations and updates are built.
struct _KernelMember{S}
    scope::S
    state::_KernelState
    record::NamedTuple
    own::Vector{Symbol}     # the slots that no input given by name stands for
end
# Quantities under one name, as `leaf = (; position = z.position, error)` in a
# state's equations. It is a way to read them, not a value of the state: a
# method returns the quantities, and no named tuple is made of them.
struct _NamedQuantities
    fields::NamedTuple
end
# An update of a member, called on it: `fit!(da, x)`.
struct _MemberMethod{S,F}
    scope::S
    routine::F
end
# An update that a holder gives to a state it holds, as in
# `path = walk(x; observe! = see!)`. It runs in the holder's scope, on the
# arguments the held state calls it with.
struct _GivenMethod{S,F}
    scope::S
    routine::F
end
# An update among a state's inputs that was given nothing and is `nothing` by
# default: a call of it does nothing.
struct _NoUpdate
    name::Symbol
end

# The arguments are a dictionary, since each call and each lifted operand adds
# names: a `NamedTuple` of them would be a new type, and new code, every time.
# For the same reason these functions read a record with the `isdefined` and
# `getfield` builtins.
struct _KernelScope{S}
    source::S
    bindings::NamedTuple
    constants::NamedTuple
    groups::NamedTuple
    methods::NamedTuple
    arguments::Dict{Symbol,Any}
    records::Dict{Symbol,Any}      # the state's records by name
    members::Dict{Symbol,Any}      # the states inside it by name
    prologue::Vector{Any}          # copies that begin a step
    active::Vector{Any}            # the updates being inlined
end
_KernelScope(source, bindings, constants, groups, methods, arguments) =
    _KernelScope(source, bindings, constants, groups, methods, arguments, Dict{Symbol,Any}(),
        Dict{Symbol,Any}(), Any[], Any[])

Base.@nospecializeinfer function _kernel_arguments(@nospecialize(names), @nospecialize(values))
    out = Dict{Symbol,Any}()
    for (n,v) in zip(Symbol[names...], Any[values...])
        out[n] = v
    end
    out
end
_record_get(@nospecialize(x::NamedTuple), n::Symbol, @nospecialize(default)) =
    isdefined(x, n) ? getfield(x, n) : default

_kernel_subscope(s, args::Dict{Symbol,Any}) =
    _KernelScope(s.source, s.bindings, s.constants, s.groups, s.methods, args, s.records, s.members, s.prologue, s.active)
function _kernel_ref(s, n::Symbol)
    if haskey(s.arguments, n)
        actual = s.arguments[n]
        member = _member_of(s, actual)
        return isnothing(member) ? actual : _member_record(member)
    end
    if haskey(s.records, n)
        record = s.records[n]
        return record isa _NamedQuantities ? record.fields : record
    end
    haskey(s.members, n) && return _member_record(s.members[n])
    _record_get(s.groups, n, n === :__self__ ? :self : n)
end
# What a holder reads of a state inside it: its inputs and fields, and the
# records that its equations and its updates have made so far, as in
# `path.right.position` after an update of `path` assigned `right`.
function _member_record(m::_KernelMember)
    record = m.record
    for (n, fields) in m.scope.records
        fields isa _NamedQuantities && (fields = fields.fields)
        fields isa NamedTuple && isdefined(record, n) && (record = merge(record, NamedTuple{(n,)}((fields,))))
    end
    record
end
# The state inside this one that `actual` was read from. It is known by the
# slots of its inputs and fields; a field that has become a record since
# still names the same state.
Base.@nospecializeinfer function _member_of(s, @nospecialize(actual))
    actual isa NamedTuple && !isempty(s.members) || return nothing
    for member in values(s.members)
        _reads_member(member.record, actual) && return member
    end
    nothing
end
Base.@nospecializeinfer function _reads_member(@nospecialize(record::NamedTuple), @nospecialize(actual::NamedTuple))
    fieldnames(typeof(record)) === fieldnames(typeof(actual)) || return false
    for i in 1:nfields(record)
        slot, read = getfield(record, i), getfield(actual, i)
        slot === read || (slot isa Symbol && read isa NamedTuple) || return false
    end
    true
end
Base.@nospecializeinfer function _kernel_field(s, @nospecialize(x::NamedTuple), field::Symbol)
    isdefined(x,field) || throw(ArgumentError(
        "no reactive field $field declared by the state kernel; available fields: $(keys(x)). " *
        "Declare a state field, or use a local and export it with a terminal return; adding an input alone does not declare a field."))
    getfield(x,field)
end
_kernel_field(s, x::Symbol, field::Symbol) = x === :self ? field : _project!(s.source, x, field)
# A private local, while collecting what an update can write.
_kernel_field(s, ::Tuple{}, field::Symbol) = ()
# The same field while collecting what an update can write. That pass declares
# nothing: a name that will hold a record later has no fields yet.
_kernel_peek(s, x::Symbol, field::Symbol) = x === :self ? field : get(s.source.projections, x => field, ())
Base.@nospecializeinfer _kernel_peek(s, @nospecialize(x), field::Symbol) = _kernel_field(s, x, field)
Base.@nospecializeinfer function _kernel_item(s, @nospecialize(x), i::Int)
    x === () && return ()
    x isa Union{Tuple,NamedTuple} || throw(ArgumentError(
        "$x[$i] is one entry of an array, and only a whole quantity can be named here; assign the entry to a name first"))
    1 <= i <= nfields(x) || throw(ArgumentError("a record of $(nfields(x)) has no entry $i"))
    getfield(x, i)
end
_kernel_slots(x::Symbol) = x
Base.@nospecializeinfer _kernel_slots(@nospecialize(x::Union{Tuple,NamedTuple})) =
    Tuple(Any[_kernel_slots(getfield(x,i)) for i in 1:nfields(x)])

Base.@nospecializeinfer function _kernel_copy_fields!(outputs, inputs, @nospecialize(dest), @nospecialize(src))
    if dest isa NamedTuple && src isa NamedTuple
        fields = filter(k -> isdefined(src, k), _julia_names(fieldnames(typeof(dest))))
        length(fields) == min(nfields(dest), nfields(src)) ||
            throw(ArgumentError("incompatible reactive fields $(keys(dest)) and $(keys(src))"))
        for k in fields
            _kernel_copy_fields!(outputs,inputs,getfield(dest,k),getfield(src,k))
        end
    elseif dest isa Union{Tuple,NamedTuple} && src isa Union{Tuple,NamedTuple} && nfields(dest) == nfields(src)
        for i in 1:nfields(dest)
            _kernel_copy_fields!(outputs,inputs,getfield(dest,i),getfield(src,i))
        end
    elseif dest isa Symbol && src isa Symbol
        push!(outputs,dest)
        push!(inputs,src)
    else
        throw(ArgumentError("incompatible reactive copy fields $dest and $src"))
    end
end

Base.@nospecializeinfer function _kernel_copy(s, @nospecialize(dest), @nospecialize(src))
    outputs, inputs = Symbol[], Symbol[]
    _kernel_copy_fields!(outputs,inputs,dest,src)
    _source_copy(s.source,Tuple(outputs),Tuple(inputs))
end

# A routine's formals and their actual slots, and the formals in call order.
Base.@nospecializeinfer function _kernel_formals(@nospecialize(f), @nospecialize(args), @nospecialize(kws))
    positional, keywords = _julia_names(f.positional), _julia_names(fieldnames(typeof(kws)))
    optional(n) = isdefined(f.defaults, n)
    nfields(args) <= length(positional) && all(optional, positional[nfields(args)+1:end]) ||
        throw(ArgumentError("$(f.name) expects arguments $(f.positional)"))
    resize!(positional, nfields(args))
    expected = _julia_names(f.keywords)
    issubset(keywords, expected) && all(optional, setdiff(expected, keywords)) ||
        throw(ArgumentError("$(f.name) expects keywords $(f.keywords)"))
    merge!(_kernel_arguments(Tuple(positional),args), _kernel_arguments(fieldnames(typeof(kws)),kws)),
        append!(positional,keywords)
end

_kernel_write!(writes, slot::Symbol) = push!(writes, slot)
Base.@nospecializeinfer function _kernel_write!(writes, @nospecialize(record))
    for i in 1:nfields(record)
        _kernel_write!(writes, getfield(record,i))
    end
end
Base.@nospecializeinfer function _kernel_writes!(writes, s, @nospecialize(f), @nospecialize(args), @nospecialize(kws))
    formals, _ = _kernel_formals(f, args, kws)
    # These locals cannot designate any caller-visible field, even if the
    # caller owns a field with the same name.
    for n in _julia_names(f.locals)
        formals[n] = ()
    end
    for n in _julia_names(fieldnames(typeof(f.defaults)))
        get!(formals, n, ())
    end
    _kernel_active(s, f) do
        f.writes!(_kernel_subscope(s, formals), writes)
    end
end
Base.@nospecializeinfer function _kernel_active(@nospecialize(body), s, @nospecialize(f))
    any(g -> g === f, s.active) && throw(ArgumentError(
        "$(f.name) calls itself; an update cannot recurse, so write it as a loop over an explicit stack"))
    push!(s.active, f)
    try
        body()
    finally
        pop!(s.active)
    end
end

function _kernel_affected(ctx, name, writes)
    pending, seen = [name], Set{Symbol}()
    while !isempty(pending)
        slot = pop!(pending)
        slot in writes && return true
        slot in seen && continue
        push!(seen,slot)
        haskey(ctx.index,slot) || continue
        append!(pending,ctx.quantities[ctx.index[slot]].dependencies)
    end
    false
end

# A member's update runs in the member's scope, on the arguments after the member.
Base.@nospecializeinfer _kernel_expand(s, @nospecialize(f::_MemberMethod), @nospecialize(args), @nospecialize(kws)) =
    _kernel_expand(f.scope, f.routine, Base.tail(args), kws)
Base.@nospecializeinfer _kernel_writes!(writes, s, @nospecialize(f::_MemberMethod), @nospecialize(args), @nospecialize(kws)) =
    _kernel_writes!(writes, f.scope, f.routine, Base.tail(args), kws)
# A given update runs in its holder's scope, on all the arguments.
Base.@nospecializeinfer _kernel_expand(s, @nospecialize(f::_GivenMethod), @nospecialize(args), @nospecialize(kws)) =
    _kernel_expand(f.scope, f.routine, args, kws)
Base.@nospecializeinfer _kernel_writes!(writes, s, @nospecialize(f::_GivenMethod), @nospecialize(args), @nospecialize(kws)) =
    _kernel_writes!(writes, f.scope, f.routine, args, kws)
Base.@nospecializeinfer _kernel_writes!(writes, s, f::_NoUpdate, @nospecialize(args), @nospecialize(kws)) = nothing
_kernel_routine(@nospecialize(f::_KernelRoutine)) = f
_kernel_routine(@nospecialize(f::_MemberMethod)) = f.routine
_kernel_routine(@nospecialize(f::_GivenMethod)) = f.routine
_kernel_routine(f::_NoUpdate) = throw(ArgumentError(
    "the state was given no update `$(f.name)` here, so the call returns no value; give it one where the state is held"))

# The copy that holds the value argument `name`, bound to `slot`, across a call.
function _kernel_hold(s, prefix, name, slot)
    saved = Symbol(prefix, :arg_, name)
    haskey(s.source.types,slot) && (s.source.types[saved] = s.source.types[slot])
    _source_copy(s.source,saved,slot)::Assign
end

Base.@nospecializeinfer function _kernel_expand(s, @nospecialize(f::_KernelRoutine), @nospecialize(args), @nospecialize(kws))
    formals, order = _kernel_formals(f, args, kws)
    prefix = Symbol("#", f.name, "_", length(s.source.index) + 1, "_")
    prelude = MethodInstruction[]
    # Passing a structured receiver preserves its reactive fields. For every
    # ordinary value argument, evaluate it now and hold it across the call
    # if the method can overwrite the field or invalidate any of its inputs.
    # An argument that only the first statement reads is read before the body
    # writes anything, so it needs no hold unless a default writes first.
    byvalue = [n for n in order if formals[n] isa Symbol && formals[n] !== :self]
    read_first = Tuple{Symbol,Symbol,Int}[]
    if !isempty(byvalue)
        writes = Set{Symbol}()
        _kernel_writes!(writes,s,f,args,kws)
        for name in byvalue
            slot = formals[name]::Symbol
            isdefined(s.bindings,slot) && continue
            if isdefined(s.constants,slot)
                push!(prelude,_source_literal(s.source,slot,getfield(s.constants,slot)))
                continue
            end
            name in f.locals && continue # its private binding is initialized below
            if !_kernel_affected(s.source,slot,writes)
                push!(prelude, Materialize(slot))
            elseif name in f.read_first
                push!(prelude, Materialize(slot))
                push!(read_first, (name, slot, length(prelude)))
            else
                push!(prelude, _kernel_hold(s, prefix, name, slot))
                formals[name] = last(prelude).destination
            end
        end
    end

    # Free Julia methods own their temporaries. Inlining two independent
    # invocations must never let a saved local clobber an enclosing method.
    scope = _kernel_subscope(s, copy(formals))
    for name in _julia_names(f.locals)
        haskey(formals, name) && _holds_record(formals[name]) && throw(ArgumentError(
            "`$name = ...` in $(f.name) would name another record and leave the caller's as it is; " *
            "write `copy!($name, ...)` to overwrite its fields"))
        slot = scope.arguments[name] = Symbol(prefix, name)
        if !isnothing(s.source.layouts) && haskey(s.source.layouts.values, name)
            _record_layout!(s.source,slot,s.source.layouts.values[name])
        end
        if haskey(formals,name)
            push!(prelude,_source_copy(s.source,slot,formals[name]))
        end
    end
    drawn = length(prelude)
    for name in _julia_names(fieldnames(typeof(f.defaults)))
        haskey(formals, name) && continue
        scope.arguments[name] = Symbol(prefix, name)
        push!(prelude, getfield(f.defaults, name)(scope))
    end
    if !isempty(read_first) && length(prelude) > drawn
        # The defaults run before the first statement. No default reads these
        # arguments, so one whose field a default writes is held after all.
        early = Set{Symbol}()
        for step in @view prelude[drawn + 1:end]
            _each_write(n -> push!(early, n), step)
            _each_copy((n, _) -> push!(early, n), step)
        end
        for (name, slot, at) in read_first
            _kernel_affected(s.source, slot, early) || continue
            prelude[at] = _kernel_hold(s, prefix, name, slot)
            scope.arguments[name] = prelude[at].destination
        end
    end
    body = _kernel_active(() -> f.build(scope), s, f)
    for (name, slot, _) in read_first
        scope.arguments[name] === slot && (body = _kernel_own_value(body, slot))
    end
    results = Dict{Symbol,Any}(n => _kernel_ref(scope,n) for n in _julia_names(f.returns))
    all(!=(:self), values(results)) ||
        throw(ArgumentError("$(f.name) must return named local values or value arguments, not a state receiver"))
    (isempty(prelude) ? body : Sequence(prelude...,body)), results
end

# Assign the values an update returns to the caller's names.
Base.@nospecializeinfer function _kernel_call_values(s, @nospecialize(targets::Tuple), @nospecialize(f), @nospecialize(args), @nospecialize(kws))
    routine = _kernel_routine(f)
    returned = length(routine.returns)
    returned == 0 && throw(ArgumentError("$(routine.name) returns no value; end it with `return value`"))
    returned == nfields(targets) || throw(ArgumentError(
        "$(routine.name) returns $returned values, but the call assigns $(nfields(targets))"))
    body, results = _kernel_expand(s, f, args, kws)
    Sequence(body, _kernel_store!(s, targets, Tuple(Any[results[n] for n in routine.returns])))
end

"""The state inside this one that `name` stands for here, if it is one."""
_kernel_member(s, ::Nothing) = nothing
function _kernel_member(s, name::Symbol)
    actual = get(s.arguments, name, name)
    actual === name && return get(s.members, name, nothing)
    # A member handed on to another update is known by its record.
    _member_of(s, actual)
end

"""The update that `name(receiver, ...)` calls. A state inside this one comes with its own updates."""
Base.@nospecializeinfer function _kernel_callee(s, name::Symbol, @nospecialize(outer), receiver)
    member = _kernel_member(s, receiver)
    isnothing(member) && return _kernel_callee(s, name, outer)
    methods = getfield(member.state, :methods)
    isdefined(methods, name) && return _MemberMethod(member.scope, getfield(methods, name))
    # An update of the enclosing state, or a free one, takes the state as an argument.
    (isdefined(s.methods, name) || haskey(s.arguments, name) || outer isa _KernelRoutine ||
        (isdefined(s.bindings, name) && getfield(s.bindings, name) isa _KernelRoutine)) &&
        return _kernel_callee(s, name, outer)
    throw(ArgumentError("the state `$receiver` has no update `$name`; its updates are $(keys(methods))"))
end

"""The update that `name(...)` calls: a method of the state, one passed as an argument, or one in scope."""
Base.@nospecializeinfer function _kernel_callee(s, name::Symbol, @nospecialize(outer))
    isdefined(s.methods, name) && !haskey(s.arguments, name) && return getfield(s.methods, name)
    actual = _kernel_ref(s, name)
    actual isa Symbol && isdefined(s.bindings, actual) && (actual = getfield(s.bindings, actual))
    actual isa Union{_KernelRoutine,_GivenMethod,_NoUpdate} && return actual
    outer isa _KernelRoutine && return outer
    isnothing(outer) && throw(ArgumentError(
        "no update `$name` is defined here; define it with `@kernel $name(...) = begin ... end` before this kernel, " *
        "as a method of the state, or pass it as an argument"))
    throw(ArgumentError("`$name` is an ordinary Julia function, which cannot write a field; assign the value it returns"))
end
Base.@nospecializeinfer function _kernel_argument(s, name::Symbol, @nospecialize(outer))
    actual = _kernel_ref(s, name)
    actual === name || return actual
    isdefined(s.methods, name) ? getfield(s.methods, name) : outer isa _KernelRoutine ? outer : actual
end
# The update that a state gives to one it holds: one of its own, one it was
# given itself, or a free one. It runs in this scope wherever it is called.
Base.@nospecializeinfer function _kernel_given(s, name::Symbol, @nospecialize(outer))
    actual = _kernel_argument(s, name, outer)
    actual isa Symbol && isdefined(s.bindings, actual) && (actual = getfield(s.bindings, actual))
    actual isa Union{_GivenMethod,_NoUpdate} && return actual
    actual isa _KernelRoutine && return _GivenMethod(s, actual)
    throw(ArgumentError("no update `$name` is defined here to give to a state; define it as an update of this state, " *
        "or with `@kernel $name(...) = begin ... end` before it"))
end
Base.@nospecializeinfer _kernel_invoke(s, @nospecialize(f::Union{_KernelRoutine,_MemberMethod,_GivenMethod}), @nospecialize(args), @nospecialize(kws)) =
    first(_kernel_expand(s,f,args,kws))
Base.@nospecializeinfer _kernel_invoke(s, f::_NoUpdate, @nospecialize(args), @nospecialize(kws)) = Sequence()

"""Build a method from reactive equations and the named update in a stateful
`@kernel`. Functions shared among backends are supplied in `bindings`.
Boolean `constants` choose construction-time branches. Optional `groups`
map structured fields or individual inputs onto existing quantities.
Optional `phases` name the phase points that the states take as records, as
in `phases=(; z=euclidean_phasepoint)`.
`stored_outside` names arrays whose indexed writes are stored after the
outermost branch that holds them (`stored_outside.jl`).
The same input names apply to imported equations and state updates."""
function kernel_method(ctx, states::Tuple, entries::Tuple;
        bindings=(;), constants=(;), groups=(;), phases=(;), stored_outside=())
    bodies, _ = _kernel_bodies(ctx, states, entries, bindings, constants, groups; phases, stored_outside)
    graph = method_graph(ctx)
    NamedTuple{entries}(Tuple(MethodSpec[MethodSpec(graph,body) for body in bodies]))
end
function _kernel_bodies(ctx, @nospecialize(states::Tuple), @nospecialize(entries::Tuple),
        @nospecialize(bindings::NamedTuple), @nospecialize(constants::NamedTuple), @nospecialize(groups::NamedTuple);
        @nospecialize(phases::NamedTuple=(;)), @nospecialize(stored_outside::Tuple=()))
    members = (;)
    for i in 1:nfields(states)
        spec = getfield(states, i)
        spec isa _KernelState || continue
        added = getfield(spec, :methods)
        overlap = intersect(_julia_names(fieldnames(typeof(members))), _julia_names(fieldnames(typeof(added))))
        isempty(overlap) || throw(ArgumentError("duplicate reactive methods $(Tuple(overlap))"))
        members = merge(members, added)
    end
    # An update among a state's inputs is an update of the states compiled
    # here, a bound one, or nothing where the state says `= nothing`.
    for i in 1:nfields(states)
        spec = getfield(states, i)
        spec isa _KernelState || continue
        for n in _julia_names(spec.inputs)
            _names_update(n) && !isdefined(members, n) && !isdefined(bindings, n) || continue
            isdefined(spec.defaults, n) || throw(ArgumentError(
                "the state has no update for its input `$n`; bind one, as in `bindings=(; $n = ...)`"))
            members = merge(members, NamedTuple{(n,)}((_NoUpdate(n),)))
        end
    end
    env = _KernelScope(ctx, bindings, constants, groups, members, Dict{Symbol,Any}())
    for (name, spec) in pairs(phases)
        names = _phase_names(spec)
        requested = copy(spec.port_order)
        # An input that `groups` gives another name reads that quantity.
        for port in spec.have_names
            slot = _kernel_ref(env, port)
            if slot isa Symbol && slot !== port
                names[_field_id(spec, spec.ports[port])] = slot
                filter!(!=(port), requested)
            end
        end
        _attach_kernel!(ctx, spec, bindings; names, requested)
        env.records[name] = _phase_record(spec, names, _julia_names(fieldnames(typeof(bindings))))
    end
    for i in 1:nfields(states)
        spec = getfield(states, i)
        if spec isa _KernelState
            for name in _julia_names(fieldnames(typeof(spec.defaults)))
                _names_update(name) || _declared(ctx, name) || isdefined(bindings, name) ||
                    isdefined(constants, name) || isdefined(groups, name) || getfield(spec.defaults, name)(env)
            end
            _unpack_arguments!(env, spec.unpacked)
            getfield(spec, :equations)(env)
        else
            # A renamed input may depend on the original quantity. Publishing
            # it back under its original name would introduce a cycle.
            names = _phase_names(spec)
            requested = copy(spec.port_order)
            for name in spec.have_names
                slot = _kernel_ref(env, name)
                if slot isa Symbol && slot !== name
                    names[_field_id(spec, spec.ports[name])] = slot
                    filter!(!=(name), requested)
                end
            end
            _attach_kernel!(ctx, spec, bindings; names, requested)
        end
    end
    bodies = Any[]
    for name in _julia_names(entries)
        isdefined(members,name) && getfield(members,name) isa _KernelRoutine ||
            throw(ArgumentError("unknown reactive method $name"))
        method = getfield(members,name)
        positional = Any[_kernel_ref(env,n) for n in _julia_names(method.positional)]
        keywords = Any[_kernel_ref(env,n) for n in _julia_names(method.keywords)]
        push!(bodies, _kernel_invoke(env, method, Tuple(positional), NamedTuple{method.keywords}(Tuple(keywords))))
    end
    isempty(env.prologue) || map!(body -> Sequence(env.prologue..., body), bodies, bodies)
    _store_outside!(ctx, bodies, stored_outside)
    # A record of the state is returned as one named tuple, and a record of a
    # state inside it under the name it is carried as (`path_right`).
    outputs = Dict{Symbol,Any}(n => _pack!(ctx, record) for (n, record) in env.records
        if !(record isa Union{_KernelBank,_NamedQuantities}))
    _member_outputs!(outputs, ctx, env)
    bodies, rename = _merge_copies!(ctx, bodies)
    bodies, Dict{Symbol,Any}(n => rename(slot) for (n, slot) in outputs), _kernel_storage(env, rename)
end
function _member_outputs!(outputs, ctx, s)
    for member in values(s.members)
        for (n, record) in member.scope.records
            slot = _record_get(member.record, n, nothing)
            slot isa Symbol && record isa NamedTuple && !haskey(outputs, slot) && (outputs[slot] = _pack!(ctx, record))
        end
        _member_outputs!(outputs, ctx, member.scope)
    end
end
# A named tuple whose fields an update can write is held as a record.
function _unpack_arguments!(s, @nospecialize(names::Tuple))
    for name in _julia_names(names)
        _kernel_ref(s, name) === name && name in s.source.entries || continue
        record = _unpack!(s.source, name)
        record isa Symbol || (s.records[name] = record)
    end
end
kernel_method(ctx, states::Tuple, name::Symbol; kwargs...) =
    only(kernel_method(ctx, states, (name,); kwargs...))
kernel_method(ctx, s::_KernelState, entries; kwargs...) = kernel_method(ctx, (s,), entries; kwargs...)

function _kernel_entry(ctx, f::_KernelRoutine; bindings=(;), constants=(;), groups=(;), check=Returns(nothing),
        supplied=nothing)
    env = _KernelScope(ctx, bindings, constants, groups, (;), Dict{Symbol,Any}())
    _unpack_arguments!(env, f.unpacked)
    # An argument with a default is omitted when its caller gives it no value. A
    # field of the state with the same name does not supply it: `supplied` names
    # the entry's values.
    has_value(n) = isnothing(supplied) ? _declared(ctx, n) : n in supplied
    given(n) = !isdefined(f.defaults, n) || has_value(n) || isdefined(bindings, n) || isdefined(groups, n)
    names = f.positional::Tuple{Vararg{Symbol}}
    positional = names[1:something(findlast(given, names), 0)]
    keywords = filter(given, f.keywords)
    args = map(positional) do n
        n === first(f.positional) ? get(groups, n, :self) : _kernel_ref(env, n)
    end
    body, results = _kernel_expand(env, f, args, NamedTuple{keywords}(map(n -> _kernel_ref(env,n), keywords)))
    for (n, record) in env.records
        record isa Union{_KernelBank,_NamedQuantities} || get!(results, n, record)
    end
    results = Dict{Symbol,Any}(n => _pack!(ctx, x) for (n, x) in results)
    (body,), rename = _merge_copies!(ctx, MethodInstruction[body])
    check(body)
    MethodSpec(method_graph(ctx), body), Dict{Symbol,Any}(n => rename(slot) for (n, slot) in results),
        _kernel_storage(env, rename)
end
kernel_method(ctx, f::_KernelRoutine; kwargs...) = first(_kernel_entry(ctx,f;kwargs...))

_kr_call(n, args...) = Expr(:call, GlobalRef(@__MODULE__, n), args...)
_kr_code(x) = Expr(:$, x)
_kr_scope_field(env, field) = Expr(:., env, QuoteNode(field))

function _kr_member(x, env; peek=false)
    x isa Symbol && return _kr_call(:_kernel_ref, env, QuoteNode(x))
    if Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode
        return _kr_call(peek ? :_kernel_peek : :_kernel_field, env, _kr_member(x.args[1],env; peek), x.args[2])
    end
    if Meta.isexpr(x, :ref, 2) && x.args[2] isa Int
        return _kr_call(:_kernel_item, env, _kr_member(x.args[1],env; peek), x.args[2])
    end
    if Meta.isexpr(x, :tuple)
        return Expr(:tuple, (_kr_member(a,env; peek) for a in x.args)...)
    end
    throw(ArgumentError("expected a reactive field or method argument, got $x"))
end
_kr_isfield(x) = x isa Symbol || (Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && _kr_isfield(x.args[1]))

# In a bank of structured records, bank[i].field selects a slice of the
# corresponding field array along its leading axis. _ReadSlice also handles
# scalar fields in an ordinary vector.
function _kr_bank(x)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && Meta.isexpr(x.args[1], :ref) || return x
    bank, indices... = x.args[1].args
    Expr(:ref, Expr(:., bank, x.args[2]), indices...)
end

# `f(x; a, b.c)` is `f(x; a=a, c=b.c)`. Written out, a keyword keeps its name
# when its value is replaced by a quantity.
function _kr_name_keywords(x)
    x isa Expr || return x
    args = Any[_kr_name_keywords(a) for a in x.args]
    x.head === :parameters || return Expr(x.head,args...)
    Expr(:parameters,(a isa Symbol ? Expr(:kw,a,a) :
        Meta.isexpr(a,:.,2) && a.args[2] isa QuoteNode ? Expr(:kw,a.args[2].value,a) : a for a in args)...)
end

# The arguments of an anonymous function: names of its own, not quantities.
function _kr_own_names(header)
    header isa Symbol && return Symbol[header]
    Meta.isexpr(header,:tuple) && all(a -> a isa Symbol,header.args) && return Symbol[header.args...]
    throw(ArgumentError("write the arguments of the function `$header -> ...` as plain names"))
end
_kr_root(x) = Meta.isexpr(x,(:.,:ref)) ? _kr_root(first(x.args)) : x
_kernel_nested_entry(what) = throw(ArgumentError(
    "$what stands inside a larger expression; give the entry a name first, as in `entry = rows[i]`"))

# An equation that reads `rows[i].moment` in a larger expression, or at a
# computed index, becomes several: the entry and its index get names of their
# own, as `_entry_field!` gives them in an update. A read under a condition stays,
# because taking the entry first would read it on every path.
function _kr_name_entries!(eqs, x; whole=false)
    x isa Expr && x.head ∉ (:->, :quote, :if, :&&, :||) || return x
    name(value, stem) = (push!(eqs, Expr(:(=), gensym(stem), value)); first(last(eqs).args))
    if _is_entry_field(x)
        bank, i = x.args[1].args
        _kr_is_open_index(i) && return x
        i = _kr_name_entries!(eqs, i)
        _is_entry_index(i) || (i = name(i, :index))
        x = Expr(:., Expr(:ref, bank, i), x.args[2])
        return whole ? x : name(x, :entry)
    end
    Expr(x.head, (_kr_name_entries!(eqs, a; whole=whole && x.head in (:tuple, :parameters, :kw, :(=))) for a in x.args)...)
end

# `own` are the names that belong to the anonymous functions around `x`.
function _kr_expr(x, env, caller, own=())
    x isa Union{Symbol,Expr} && _kr_isfield(x) && _kr_root(x) in own && return x
    # Such a field has a name by now (`_entry_field!`, `_kr_name_entries!`).
    _is_entry_field(x) && _kr_root(x) ∉ own && _kernel_nested_entry("`$x`")
    _kr_root(x) in own || (x = _kr_bank(x))
    x isa QuoteNode && return x
    x isa Symbol && x in (:Inf,:NaN,:π,:nothing,:missing,Symbol(":")) && return x
    if _kr_isfield(x)
        return _kr_code(_kr_call(:_kernel_slots, _kr_member(x,env)))
    end
    x isa Expr || return x
    # A function takes a record as one named tuple.
    operand(a) = _kr_isfield(a) && a ∉ _KERNEL_CONSTANTS && _kr_root(a) ∉ own ?
        _kr_code(_kr_call(:_kernel_operand, env, _kr_member(a,env))) : _kr_expr(a,env,caller,own)
    x.head === :kw && return Expr(:kw,first(x.args),operand(last(x.args)))
    if x.head === :->
        header, body = x.args
        return Expr(:->,header,_kr_expr(body,env,caller,(own...,_kr_own_names(header)...)))
    end
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args), :tuple))
        f, args... = x.args
        ys = Any[operand(a) for a in args]
        if f in (:sum,:prod,:maximum,:minimum,:all,:any) && length(args) >= 2 &&
                first(args) isa Symbol && isdefined(caller,first(args)) && getglobal(caller,first(args)) isa Function
            ys[1] = first(args)
        end
        return Expr(x.head,f,ys...)
    end
    Expr(x.head,(_kr_expr(a,env,caller,own) for a in x.args)...)
end

# Julia wraps the condition of an elseif in a single-expression source block.
function _kr_condition(x)
    Meta.isexpr(x,:block) || return x
    parts = filter(y -> !(y isa LineNumberNode), x.args)
    length(parts) == 1 || throw(ArgumentError("expected one kernel condition"))
    only(parts)
end

function _kr_static(x, env)
    x = _kr_condition(x)
    if x isa Symbol
        return _kr_call(:_kernel_constant,env,QuoteNode(x))
    elseif Meta.isexpr(x,:call,2) && x.args[1] === :!
        value = gensym(:static)
        return :(let $value = $(_kr_static(x.args[2],env))
            isnothing($value) ? nothing : !$value
        end)
    end
    nothing
end

function _kernel_constant(s, name)
    # A formal can forward a construction-time policy under another name.
    # A local or runtime actual shadows an outer policy of the same spelling.
    actual = _kernel_ref(s,name)
    actual isa Symbol ? _record_get(s.constants,actual,nothing) : nothing
end

function _kr_test(x, env, line, caller)
    x = _kr_condition(x)
    ctx = _kr_scope_field(env,:source)
    _kr_isfield(x) && return _kr_call(:_source_slot,ctx,_kr_member(x,env))
    name,scope = gensym(:predicate),gensym(:scope)
    equation = _kr_assign(name,x,scope,line,caller,true)
    _kr_call(:_kernel_predicate,Expr(:->,scope,equation),env,QuoteNode(name))
end

Base.@nospecializeinfer function _kernel_predicate(@nospecialize(build),s,tag::Symbol)
    name = _source_predicate(s.source)
    build(_kernel_subscope(s,merge(s.arguments,Dict{Symbol,Any}(tag => name))))
    name
end

function _kernel_has_binding(s,name::Symbol)
    actual = _kernel_ref(s,name)
    actual isa Symbol && isdefined(s.bindings,actual)
end
Base.@nospecializeinfer _kernel_uses_binding(s,@nospecialize(names::Tuple)) = any(n -> _kernel_has_binding(s,n),_julia_names(names))

# The scalar layout of a supplied callable's result. Scalar type inference
# inspects code. It never evaluates the callable, and opaque array axes still
# need a hint.
struct _CallableLayout <: Function
    callable::Any
end
function (c::_CallableLayout)(args)
    T = Base.promote_op(c.callable,Any[typeof(a) for a in args]...)
    isconcretetype(T) && isbitstype(T) && T <: Number ? zero(T) : _unknown_layout
end

Base.@nospecializeinfer function _kernel_bound_call(s, derived, @nospecialize(dest), name, @nospecialize(args::Tuple))
    actual = _kernel_ref(s,name)::Symbol
    getfield(s.bindings,actual) isa _KernelRoutine && throw(ArgumentError(
        "$name is an update passed as an argument; name the argument with a final `!`, as in `$(name)!(...)`, to use the value it returns"))
    kernel = _sampler_binding(actual,getfield(s.bindings,actual))
    if !isnothing(s.source.layouts) && haskey(s.source.layouts.values,actual)
        # `hints=(; f=result)` is an example of what the function f returns.
        example = s.source.layouts.values[actual]
        outputs = _source_names(s.source,dest)
        examples = dest isa Symbol ? (example,) : Tuple(example)
        length(outputs) == length(examples) || throw(ArgumentError(
            "the hint for $name has $(length(examples)) values, but its call assigns $(length(outputs))"))
        foreach((n,x) -> _record_layout!(s.source,n,x),outputs,examples)
    elseif dest isa Tuple
        kernel isa PureKernel && _bound_field_layout!(s.source,dest,args,kernel)
    elseif !isnothing(s.source.layouts) && !haskey(s.source.layouts.values,dest)
        if kernel isa PureKernel
            _bound_field_layout!(s.source,dest,args,kernel)
        elseif kernel isa BlackBoxKernel
            _layout_rule!(_CallableLayout(getfield(getfield(kernel,:native),:callable)),s.source,(dest,),args)
        end
    end
    _source_recipe(s.source,derived,dest,kernel,args)
end

Base.@nospecializeinfer function _kernel_temps(@nospecialize(f),s,@nospecialize(names::Tuple),@nospecialize(callees::Tuple))
    prefix = Symbol("#call_",length(s.source.index)+1,"_")
    slots = Symbol[Symbol(prefix,i) for i in 1:nfields(names)]
    foreach(n -> _source_slot(s.source,n),slots)
    if !isnothing(s.source.layouts)
        for (n,callee) in zip(slots,Any[callees...])
            callee isa Symbol && _kernel_has_binding(s,callee) || continue
            actual = _kernel_ref(s,callee)
            haskey(s.source.layouts.values,actual) && _record_layout!(s.source,n,s.source.layouts.values[actual])
        end
    end
    f(_kernel_subscope(s,merge(s.arguments,_kernel_arguments(names,slots))))
end

# A binding inside a larger arithmetic expression must not resolve to a
# same-named Julia global. Lift nested calls, in operand order, only when
# that expression actually uses a binding. Keep ordinary RK recipes intact.
function _kr_lift_calls!(eqs, callees, x; top=false)
    x isa Expr || return x
    x.head in (:if,:&&,:||,:->) && return x
    if x.head === :call
        f, args... = x.args
        call = Expr(:call,f,(_kr_lift_calls!(eqs,callees,a) for a in args)...)
        if !top && f isa Symbol
            name = gensym(:call)
            push!(eqs, name=>call)
            push!(callees,f)
            return name
        end
        return call
    end
    Expr(x.head,(_kr_lift_calls!(eqs,callees,a) for a in x.args)...)
end

# Lifting a short-circuited operand would make the callback eager. A dotted
# call and a higher-order reduction need a mapped callable on both backends.
# Reject these uses explicitly until they have corresponding instructions.
function _kr_unsupported_bindings!(names,x,lazy=false)
    x isa Expr || return
    lazy |= x.head in (:if,:&&,:||,:->)
    if x.head === :call
        f = first(x.args)
        lazy && f isa Symbol && push!(names,f)
        if f in (:sum,:prod,:maximum,:minimum,:all,:any) && length(x.args) >= 3 && x.args[2] isa Symbol
            push!(names,x.args[2])
        end
    elseif x.head === :. && first(x.args) isa Symbol && Meta.isexpr(last(x.args),:tuple)
        push!(names,first(x.args))
    end
    foreach(a -> _kr_unsupported_bindings!(names,a,lazy),x.args)
    nothing
end

Base.@nospecializeinfer function _kernel_check_calls(s,@nospecialize(names::Tuple))
    for name in _julia_names(names)
        _kernel_has_binding(s,name) && throw(ArgumentError(
            "write the bound call to $name as a direct field equation or inside an if statement"))
    end
end
_kernel_no_keywords(name) = throw(ArgumentError(
    "$name is a function given in `bindings`, which takes its arguments by position; write them without keywords"))

function _kr_temp_block(eqs, callees, lhs, rhs, env, line, caller, derived)
    scope = gensym(:operands)
    instructions = [_kr_assign_leaf(n,v,scope,line,caller,derived) for (n,v) in eqs]
    push!(instructions,_kr_assign_leaf(lhs,rhs,scope,line,caller,derived))
    _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,instructions...)),env,
        QuoteNode(Tuple(first.(eqs))),QuoteNode(Tuple(callees)))
end

function _kr_assign(lhs, rhs, env, line, caller, derived)
    ctx = _kr_scope_field(env,:source)
    lhs, rhs = _kr_bank(lhs), _kr_bank(_kr_name_keywords(rhs))
    l = _kr_expr(lhs,env,caller)
    if Meta.isexpr(lhs,:tuple) && derived && Meta.isexpr(rhs,:call)
        # Project callback results by literal index to give RK a static tuple cut.
        f = first(rhs.args)
        if f isa Symbol
            t = gensym(:joint)
            equations = _kr_block(Expr(:block,Expr(:(=),t,rhs),
                (Expr(:(=),a,Expr(:ref,t,i)) for (i,a) in enumerate(lhs.args))...),env,line,caller,true)
            return quote
                $(_kr_call(:_layout_rule!,_src_ref(:_layout_tuple),ctx,
                    QuoteNode((t,)),_src_name(l)))
                $equations
            end
        end
    end
    fallback = _kr_assign_leaf(lhs,rhs,env,line,caller,derived)
    eqs,callees = Pair{Symbol,Any}[],Symbol[]
    result = _kr_lift_calls!(eqs,callees,rhs;top=true)
    lowered = if isempty(eqs)
        fallback
    else
        lifted = _kr_temp_block(eqs,callees,lhs,result,env,line,caller,derived)
        test = _kr_call(:_kernel_uses_binding,env,QuoteNode(Tuple(unique(callees))))
        :($test ? $lifted : $fallback)
    end
    unsupported = Symbol[]
    _kr_unsupported_bindings!(unsupported,rhs)
    isempty(unsupported) && return lowered
    Expr(:block,_kr_call(:_kernel_check_calls,env,QuoteNode(Tuple(unique(unsupported)))),lowered)
end

# The storage behind `v[i] = x` takes the index and the value from quantities.
# Name those that are not one yet, as in `v[1] = x + y`.
function _kr_entry_write(lhs,rhs,env,line,caller)
    axes = [k for k in 2:length(lhs.args) if lhs.args[k] !== :(:)]
    isempty(axes) && throw(ArgumentError(
        "`$lhs = ...` writes every entry at once; write one entry (`v[i] = x`), or assign the whole array (`v = x`)"))
    length(axes) == 1 || throw(ArgumentError(
        "`$lhs = ...` writes one entry of a matrix; write a whole row or column (`A[:, j] = x`), or the whole array"))
    k = only(axes)
    i = lhs.args[k]
    zero_based = Meta.isexpr(i,:call,3) && i.args[1] === :+ && i.args[3] === 1 && _kr_isfield(i.args[2])
    entry, eqs = copy(lhs), Pair{Symbol,Any}[]
    named(x, what) = (push!(eqs,gensym(what) => x); first(last(eqs)))
    _kr_isfield(i) || zero_based || (entry.args[k] = named(i,:index))
    _kr_isfield(rhs) || (rhs = named(rhs,:value))
    isempty(eqs) && return nothing
    scope = gensym(:entry)
    steps = [_kr_assign_leaf(n,v,scope,line,caller,false) for (n,v) in Any[eqs; entry => rhs]]
    _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,steps...)),env,
        QuoteNode(Tuple(first.(eqs))),QuoteNode(ntuple(_ -> nothing,length(eqs))))
end

function _kr_assign_leaf(lhs,rhs,env,line,caller,derived)
    rhs = _kr_bank(rhs)
    if !derived && Meta.isexpr(lhs,:ref)
        write = _kr_entry_write(lhs,rhs,env,line,caller)
        isnothing(write) || return write
    end
    ctx = _kr_scope_field(env,:source)
    l = _kr_expr(lhs,env,caller)
    r = _kr_expr(rhs,env,caller)
    fallback = _src_assignment(ctx,l,r,derived,line,caller)
    if Meta.isexpr(rhs,:call) && first(rhs.args) isa Symbol
        f,args... = rhs.args
        bound_here = _kr_call(:_kernel_has_binding,env,QuoteNode(f))
        any(a -> Meta.isexpr(a,(:parameters,:kw)),args) &&
            return :($bound_here ? $(_kr_call(:_kernel_no_keywords,QuoteNode(f))) : $fallback)
        scope = gensym(:callargs)
        temps = Symbol[]
        prelude = Any[]
        operands = Any[]
        for a in args
            if _kr_isfield(a)
                push!(operands,_kr_call(:_kernel_operand,scope,_kr_member(a,scope)))
                continue
            end
            n = gensym(:operand)
            push!(temps,n)
            push!(prelude,_src_assignment(_kr_scope_field(scope,:source),_kr_expr(n,scope,caller),
                _kr_expr(a,scope,caller),derived,line,caller))
            push!(operands,_kr_member(n,scope))
        end
        bound = _kr_call(:_kernel_bound_call,scope,derived,_src_name(_kr_expr(lhs,scope,caller)),
            QuoteNode(f),Expr(:tuple,operands...))
        call = if isempty(temps)
            :(let $scope=$env; $bound; end)
        else
            _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,prelude...,bound)),env,
                QuoteNode(Tuple(temps)),QuoteNode(ntuple(_ -> nothing,length(temps))))
        end
        return :($bound_here ? $call : $fallback)
    end
    fallback
end

# Looked up when the method is built, so updates can be defined in any order.
_kernel_outer(caller::Module,name::Symbol) = isdefined(caller,name) ? getglobal(caller,name) : nothing
_kr_outer(name,caller) = _kr_call(:_kernel_outer,caller,QuoteNode(name))
function _kr_argument(x,env,caller; peek=false)
    x isa Symbol && return _kr_call(:_kernel_argument,env,QuoteNode(x),_kr_outer(x,caller))
    _kr_member(x,env; peek)
end
function _kr_invoke(x,env,caller; writes=nothing, targets=nothing)
    name = first(x.args)
    if name in _COPIES && length(x.args) == 3
        isnothing(writes) || return _kr_call(:_kernel_write!,writes,_kr_member(x.args[2],env))
        return _kr_call(name === :copy!! ? :_kernel_copy : :_kernel_copy_record,env,
            _kr_member(x.args[2],env),_kr_member(x.args[3],env))
    end
    name isa Symbol || throw(ArgumentError("expected a named stateful method, got $name"))
    args, kws = Any[], Any[]
    peek = !isnothing(writes)       # collecting what the call can write declares nothing
    for a in x.args[2:end]
        if Meta.isexpr(a,:parameters)
            for kw in a.args
                k,v = kw isa Symbol ? (kw,kw) : kw.args
                push!(kws,Expr(:kw,k,_kr_argument(v,env,caller; peek)))
            end
        else
            push!(args,_kr_argument(a,env,caller; peek))
        end
    end
    receiver = findfirst(a -> !Meta.isexpr(a,:parameters),x.args[2:end])
    receiver = isnothing(receiver) ? nothing : x.args[1+receiver]
    # A draw is the update its generator has for it (random_draws.jl).
    callee = name in values(_DRAW_METHODS) ? _kr_call(:_kernel_draw,env,QuoteNode(name),first(args)) :
        _kr_call(:_kernel_callee,env,QuoteNode(name),_kr_outer(name,caller),
            QuoteNode(receiver isa Symbol ? receiver : nothing))
    actuals = (callee, Expr(:tuple,args...), Expr(:tuple,Expr(:parameters,kws...)))
    isnothing(writes) || return _kr_call(:_kernel_writes!,writes,env,actuals...)
    isnothing(targets) ? _kr_call(:_kernel_invoke,env,actuals...) :
        _kr_call(:_kernel_call_values,env,_kr_targets(targets,env),actuals...)
end
_kr_targets(targets,env) = Expr(:tuple,(t isa Symbol ? _Name(t) : _kr_member(t,env) for t in targets)...)

# An assignment between names moves whole records where they stand for one.
# Every value is copied, so `x0 = x` and `x0 = copy(x)` mean the same.
function _kr_names_assignment(lhs, rhs, env, line, caller, derived)
    # `leaf = (; position = z.position, error)` in a state's equations puts
    # quantities under one name. Nothing is copied.
    if derived && lhs isa Symbol && _is_record(rhs)
        entries = Meta.isexpr(first(rhs.args),:parameters) ? first(rhs.args).args : rhs.args
        length(rhs.args) == 1 || entries === rhs.args || throw(ArgumentError("write the record `$lhs` as `(; a, b = x)`"))
        fields = map(entries) do e
            k, v = e isa Symbol ? (e,e) : Meta.isexpr(e,:.,2) && e.args[2] isa QuoteNode ? (e.args[2].value,e) :
                Meta.isexpr(e,(:kw,:(=)),2) && first(e.args) isa Symbol ? (e.args[1],e.args[2]) : (nothing,e)
            k isa Symbol && _is_dotted_name(v) || throw(ArgumentError(
                "the record `$lhs` in a state's equations names quantities, as in `(; position = z.position, error)`; " *
                "give `$v` a name of its own first"))
            Expr(:kw,k,_kr_member(v,env))
        end
        return _kr_call(:_kernel_names!,env,QuoteNode(lhs),Expr(:tuple,Expr(:parameters,fields...)))
    end
    if Meta.isexpr(rhs,:kr_record)
        entries = (_kr_call(:Pair,isnothing(k) ? nothing : QuoteNode(k),_kr_member(v,env)) for (k,v) in rhs.args)
        return _kr_call(:_kernel_literal!,env,first(_kr_targets((lhs,),env).args),Expr(:tuple,entries...))
    end
    targets = Meta.isexpr(lhs,:tuple) ? lhs.args : Any[lhs]
    given = Meta.isexpr(rhs,:tuple) && !_is_record(rhs) ? rhs.args : Any[rhs]
    length(targets) == length(given) || return nothing
    values = Any[_is_copy(v) ? last(v.args) : v for v in given]
    named(v) = _is_dotted_name(v) || (Meta.isexpr(v,:ref,2) && last(v.args) isa Int && _is_dotted_name(first(v.args)))
    all(named,targets) && all(named,values) || return nothing
    if derived
        lhs isa Symbol && Meta.isexpr(rhs,:tuple) == false || return nothing
        value, plain = only(values), _kr_assign(lhs,rhs,env,line,caller,true)
        declared = _kr_call(:_kernel_declare!,Expr(:->,Expr(:tuple),plain),
            env,QuoteNode(lhs),_is_copy(rhs),_kr_member(value,env))
        # `x[1]` can be an entry of an array or of a tuple of records.
        return Meta.isexpr(value,:ref) ? :($(_kr_call(:_kernel_is_tuple,_kr_member(first(value.args),env))) ? $declared : $plain) : declared
    end
    plain = if length(targets) > 1 && any(t -> Meta.isexpr(t,:ref),targets)
        # Entries of an array are written one by one, after every value is read.
        scope = gensym(:entries)
        held = [gensym(:entry) for _ in targets]
        steps = [[_kr_assign_leaf(n,v,scope,line,caller,false) for (n,v) in zip(held,values)];
            [_kr_assign_leaf(t,n,scope,line,caller,false) for (t,n) in zip(targets,held)]]
        _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,steps...)),env,
            QuoteNode(Tuple(held)),QuoteNode(ntuple(_ -> nothing,length(held))))
    else
        _kr_assign(lhs,Meta.isexpr(rhs,:tuple) ? Expr(:tuple,values...) : only(values),env,line,caller,false)
    end
    items = filter(v -> Meta.isexpr(v,:ref),[targets; values])
    # `x[1]` can be an entry of an array or of a tuple of records.
    records = isempty(items) ? _kr_call(:_kernel_holds,env,Expr(:tuple,(_kr_member(v,env) for v in values)...)) :
        Expr(:&&,(_kr_call(:_kernel_is_tuple,_kr_member(first(v.args),env)) for v in items)...)
    :($records ? $(_kr_call(:_kernel_store!,env,_kr_targets(targets,env),
        Expr(:tuple,(_kr_member(v,env) for v in values)...))) : $plain)
end
Base.@nospecializeinfer _kernel_holds(s,@nospecialize(values::Tuple)) = _holds_record(values)
Base.@nospecializeinfer _kernel_is_tuple(@nospecialize(x)) = x isa Tuple

# `init = phase(target, position, momentum)` in a state's equations, or a
# state with its own updates: `da = dual_averaging(; target)`.
function _kr_instance(lhs, rhs, env, line, caller)
    lhs isa Symbol && Meta.isexpr(rhs,:call) && first(rhs.args) isa Symbol || return nothing
    f = first(rhs.args)
    isdefined(caller,f) && getglobal(caller,f) isa Union{ReactiveKernels.KernelSpec,_KernelState} || return nothing
    # `observe! = see!` gives the state an update; every other value is a quantity.
    value(v) = v isa Symbol && _names_update(v) ? _kr_call(:_kernel_given,env,QuoteNode(v),_kr_outer(v,caller)) :
        _kr_member(v,env)
    args, kws = Any[], Any[]
    for a in rhs.args[2:end]
        for kw in (Meta.isexpr(a,:parameters) ? a.args : (a,))
            # Julia reads `observe!=see!` as a comparison.
            Meta.isexpr(kw,:call,3) && first(kw.args) === :!= && kw.args[2] isa Symbol && throw(ArgumentError(
                "`$(kw.args[2])!=$(kw.args[3])` reads as `$(kw.args[2]) != $(kw.args[3])`; to give the update " *
                "`$(kw.args[2])!`, write `$(kw.args[2])! = $(kw.args[3])` with spaces"))
            if Meta.isexpr(kw,:kw) || Meta.isexpr(a,:parameters)
                k,v = kw isa Symbol ? (kw,kw) : kw.args
                push!(kws,Expr(:kw,k,value(v)))
            else
                push!(args,value(a))
            end
        end
    end
    _kr_call(:_kernel_instance!,env,QuoteNode(lhs),GlobalRef(caller,f),caller,
        Expr(:tuple,args...),Expr(:tuple,Expr(:parameters,kws...)))
end

const _kr_updates = Dict(:(+=)=>:+, :(-=)=>:-, :(*=)=>:*, :(/=)=>:/,
    :(.+=)=>:.+, :(.-=)=>:.-, :(.*=)=>:.*, :(./=)=>:./)
Base.@nospecializeinfer function _kernel_branch(flag, derived, inverted, @nospecialize(test), @nospecialize(yes), @nospecialize(no))
    flag isa Bool && return flag ? yes() : no()
    isnothing(flag) || throw(ArgumentError("a kernel branch constant must be a Bool"))
    derived && throw(ArgumentError("a conditional group of equations requires a Boolean construction constant"))
    cond = test()
    inverted ? Choose(cond,no(),yes()) : Choose(cond,yes(),no())
end

function _kr_block(x, env, line, caller, derived)
    ctx = _kr_scope_field(env,:source)
    if _kr_isfield(x)
        return _kr_call(:Materialize,_kr_call(:_source_slot,ctx,_kr_member(x,env)))
    end
    x isa Expr || throw(ArgumentError("unsupported reactive method statement $x"))
    if x.head === :block
        items = Any[]
        for a in x.args
            if a isa LineNumberNode
                line = a
            else
                push!(items,_kr_block(a,env,line,caller,derived))
            end
        end
        return length(items) == 1 ? only(items) : _kr_call(:Sequence,items...)
    elseif x.head === :(=) || x.head === :(.=)
        if derived
            eqs = Any[]
            rhs = _kr_name_entries!(eqs, x.args[2]; whole=true)
            isempty(eqs) || return _kr_block(Expr(:block, eqs..., Expr(x.head, x.args[1], rhs)), env, line, caller, true)
        end
        function plain()
            whole = _kr_names_assignment(x.args...,env,line,caller,derived)
            isnothing(whole) || return whole
            instance = derived ? _kr_instance(x.args...,env,line,caller) : nothing
            isnothing(instance) || return instance
            _kr_assign(x.args...,env,line,caller,derived)
        end
        return x.head === :(=) && !derived ? _kr_bank_assignment(x.args...,env,plain,
            (name,value,scope) -> _kr_assign_leaf(name,value,scope,line,caller,false)) : plain()
    elseif x.head === :kr_call
        targets, call = x.args
        return _kr_invoke(call,env,caller; targets)
    elseif x.head === :kr_while
        test, flag, body = x.args
        return _kr_call(:While,_kr_call(:_source_slot,ctx,_kr_member(flag,env)),
            _kr_block(body,env,line,caller,derived),_kr_block(test,env,line,caller,derived))
    elseif haskey(_kr_updates,x.head)
        lhs, rhs = x.args
        return _kr_assign(lhs,Expr(:call,_kr_updates[x.head],lhs,rhs),env,line,caller,derived)
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return _kr_block(macroexpand(caller,x),env,line,caller,derived)
    elseif x.head === :if || x.head === :elseif
        c, y = x.args[1:2]
        yes = _kr_block(y,env,line,caller,derived)
        no = length(x.args)==3 ? _kr_block(x.args[3],env,line,caller,derived) : _kr_call(:Sequence)
        inverted = Meta.isexpr(c,:call,2) && c.args[1] === :!
        predicate = _kr_test(inverted ? c.args[2] : c, env, line, caller)
        thunk(body) = Expr(:->,Expr(:tuple),body)
        return _kr_call(:_kernel_branch, _kr_static(c,env), derived, inverted,
            thunk(predicate), thunk(yes), thunk(no))
    elseif x.head === :while
        return _kr_call(:While,_kr_test(x.args[1],env,line,caller),_kr_block(x.args[2],env,line,caller,derived))
    elseif x.head === :for
        (i, range), body = x.args[1].args,x.args[2]
        Meta.isexpr(range,:call,3) && range.args[1] === :(:) && range.args[2] === 1 ||
            throw(ArgumentError("expected a counted 1:n kernel loop"))
        count = _kr_member(range.args[3],env)
        index = i === :_ ? nothing : _kr_call(:_source_index,ctx,_kr_member(i,env),count)
        return _kr_call(:Repeat,_kr_call(:_source_slot,ctx,count),_kr_block(body,env,line,caller,derived),index)
    elseif x.head === :call
        return _kr_invoke(x,env,caller)
    end
    throw(ArgumentError("unsupported reactive method statement $x"))
end

# Capture the fields an update may write. Looking through helper calls and
# construction-time policy branches keeps an invariant argument a direct
# read. A run-time branch conservatively includes both arms.
function _kr_effects(x, env, writes, caller)
    x isa Expr || return nothing
    if x.head === :block
        return Expr(:block, (_kr_effects(a,env,writes,caller) for a in x.args if a isa Expr)...)
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return _kr_effects(macroexpand(caller,x),env,writes,caller)
    elseif x.head === :(=) || x.head === :(.=) || haskey(_kr_updates,x.head)
        fields = first(x.args)
        names = Meta.isexpr(fields,:tuple) ? fields.args : (fields,)
        calls = map(names) do field
            field = _kr_bank(field)
            root = Meta.isexpr(field,:ref) ? first(field.args) : field
            _kr_call(:_kernel_write!,writes,_kr_member(root,env))
        end
        return Expr(:block,calls...)
    elseif x.head in (:if,:elseif)
        flag = gensym(:constant)
        a = _kr_effects(x.args[2],env,writes,caller)
        b = length(x.args)==3 ? _kr_effects(x.args[3],env,writes,caller) : nothing
        return :(let $flag = $(_kr_static(first(x.args),env))
            $flag === false || $a
            $flag === true || $b
        end)
    elseif x.head === :while
        return _kr_effects(last(x.args),env,writes,caller)
    elseif x.head === :kr_while
        return Expr(:block,_kr_effects(first(x.args),env,writes,caller),_kr_effects(last(x.args),env,writes,caller))
    elseif x.head === :kr_call
        targets, call = x.args
        return Expr(:block,_kr_invoke(call,env,caller; writes),
            (_kr_call(:_kernel_write!,writes,_kr_member(t,env)) for t in targets)...)
    elseif x.head === :for
        return Expr(:block,_kr_effects(first(x.args),env,writes,caller),
            _kr_effects(last(x.args),env,writes,caller))
    elseif x.head === :call
        return _kr_invoke(x,env,caller; writes)
    end
    nothing
end

_kr_method(x) = x isa Expr && x.head in (:(=),:function) && Meta.isexpr(first(x.args),:call)
function _kernel_locals!(names, x)
    x isa Expr || return
    if x.head === :(=) || haskey(_kr_updates,x.head)
        lhs = first(x.args)
        for field in (Meta.isexpr(lhs,:tuple) ? lhs.args : (lhs,))
            field isa Symbol && field !== :_ && push!(names,field)
        end
    elseif x.head === :kr_call
        append!(names,(t for t in first(x.args) if t isa Symbol))
    end
    foreach(a -> _kernel_locals!(names,a), x.args)
    nothing
end

# Arguments with a default are a name and the assignment that gives it.
function _kr_signature(args, what)
    positional, keywords, defaults = Symbol[], Symbol[], Pair{Symbol,Any}[]
    function name!(names, a)
        if Meta.isexpr(a,:kw,2) && first(a.args) isa Symbol
            push!(defaults,first(a.args) => last(a.args))
            a = first(a.args)
        end
        a isa Symbol || throw(ArgumentError("expected a named $what, got `$a`"))
        push!(names,a)
    end
    for a in args
        Meta.isexpr(a,:parameters) ? foreach(k -> name!(keywords,k),a.args) : name!(positional,a)
    end
    positional, keywords, defaults
end
function _kr_defaults(defaults, env, line, caller, derived)
    Expr(:tuple,Expr(:parameters,(Expr(:kw,n,_kr_update_input(n,x) ? nothing : Expr(:->,env,
        _kr_block(Expr(:(=),n,x),env,line,caller,derived))) for (n,x) in defaults)...))
end
# An update among a state's inputs, as in `walk(x; observe! = nothing)`: its
# holder gives it, and `nothing` is the only default.
function _kr_update_input(n, x)
    _names_update(n) || return false
    x === :nothing || throw(ArgumentError("the input `$n` is an update, which can only default to `nothing`, " *
        "as in `$n = nothing`: a state that is given none then calls nothing"))
    true
end

# The arguments with an assigned field, or handed on to another update.
function _written_records!(names, x, candidates)
    x isa Expr || return names
    note(a) = (while Meta.isexpr(a,:.,2); a = first(a.args); end; a isa Symbol && a in candidates && push!(names,a))
    if x.head in (:(=),:.=) || haskey(_kr_updates,x.head)
        for t in (Meta.isexpr(first(x.args),:tuple) ? first(x.args).args : (first(x.args),))
            Meta.isexpr(t,:.,2) && note(t)
        end
    elseif x.head === :kr_call
        foreach(t -> Meta.isexpr(t,:.,2) && note(t),first(x.args))
    elseif x.head === :call && length(x.args) >= 2 && (first(x.args) in values(_DRAW_METHODS) || first(x.args) in _DRAW_FUNCTIONS)
        note(x.args[2])              # a draw advances its generator
    elseif x.head === :call && first(x.args) isa Symbol && (first(x.args) in _COPIES || _names_update(first(x.args)))
        for a in x.args[2:end], v in (Meta.isexpr(a,:parameters) ? a.args : (a,))
            note(Meta.isexpr(v,:kw) ? last(v.args) : v)
        end
    end
    foreach(a -> _written_records!(names,a,candidates),x.args)
    names
end

# The names a state's equations and methods assign, besides its inputs. An
# instance of the state inside another one holds them under its own name.
function _state_fields(equations, defs, inputs)
    function assigned!(names, x)
        x isa Expr && x.head !== :-> || return names
        if x.head in (:(=),:.=) || haskey(_kr_updates,x.head)
            lhs = first(x.args)
            for t in (Meta.isexpr(lhs,:tuple) ? lhs.args : (lhs,))
                Meta.isexpr(t,:ref) && (t = first(t.args))
                t isa Symbol && t !== :_ && push!(names,t)
            end
        end
        foreach(a -> assigned!(names,a),x.args)
        names
    end
    names = assigned!(Symbol[],equations)
    for d in defs
        sig, body = d.args
        pos, kw, _ = _kr_signature(sig.args[2:end],"kernel argument")
        append!(names,setdiff(assigned!(Symbol[],body),pos,kw))
    end
    Tuple(setdiff(unique(names),inputs))
end

# The inputs of a state to hold as records: a method writes a field of theirs,
# or assigns them a named tuple, directly or through other names.
function _state_records(bodies, inputs)
    names, links = Set{Symbol}(), Pair{Symbol,Symbol}[]
    function visit(x)
        x isa Expr || return
        if x.head === :(=)
            lhs, rhs = x.args
            targets = Meta.isexpr(lhs,:tuple) ? lhs.args : Any[lhs]
            values = Meta.isexpr(rhs,:tuple) && !_is_record(rhs) ? rhs.args : Any[rhs]
            length(targets) == length(values) && for (t,v) in zip(targets,values)
                t isa Symbol || continue
                _is_copy(v) && (v = last(v.args))
                _is_record(v) && push!(names,t)
                v isa Symbol && push!(links,t => v)
            end
        end
        foreach(visit,x.args)
    end
    foreach(visit,bodies)
    foreach(b -> _written_records!(names,b,inputs),bodies)
    while true
        count = length(names)
        for (a,b) in links
            a in names && push!(names,b)
            b in names && push!(names,a)
        end
        length(names) == count && return Tuple(n for n in inputs if n in names)
    end
end

function _kr_routine(def, line, caller; free=false, methods=Set{Symbol}(), pure=Set{Symbol}())
    sig, body = def.args
    name = first(sig.args)
    pos, kw, defaults = _kr_signature(sig.args[2:end],"kernel argument")
    reserved = collect(_syntax_names!(Set{Symbol}(),body))
    body, returns, added = _lower_method(caller,name,[pos;kw],body; methods,pure)
    read_first = _kr_read_first(body,[pos;kw],returns,defaults)
    env, writes = gensym.((:scope,:writes))
    locals = Symbol[]
    _kernel_locals!(locals, body)
    # A state's method assigns the state's fields; only its own temporaries are private.
    free || filter!(in(added),locals)
    # A default is an assignment the update makes when its caller omits the
    # argument. It can call updates and draw, as in `uniform = rand(rng)`.
    append!(reserved,added)
    stated, defaults = defaults, Pair{Symbol,Any}[]
    for (n,x) in stated
        # `rng = nothing`: the caller may leave the argument out, and it then has no value.
        if x === :nothing
            push!(defaults,n => nothing)
            continue
        end
        block, _, fresh = _lower_method(caller,name,[pos;kw],Expr(:block,Expr(:(=),n,x)); methods,pure,reserved)
        append!(reserved,fresh)
        append!(locals,fresh)
        push!(defaults,n => block)
    end
    assigned = filter(d -> !isnothing(last(d)),defaults)
    effects = Any[_kr_effects(body,env,writes,caller)]
    for (n,block) in assigned      # an omitted argument stands for no field: `()`
        push!(effects,:($(_kr_call(:_kernel_ref,env,QuoteNode(n))) === () && $(_kr_effects(block,env,writes,caller))))
    end
    if free
        for n in returns
            n in locals || n in pos || n in kw ||
                throw(ArgumentError("$name returns $n, which is not one of its local values or arguments"))
        end
    end
    unpacked = Set{Symbol}()
    foreach(x -> _written_records!(unpacked,x,free ? [pos[2:end];kw] : Symbol[]),Any[body;last.(assigned)])
    unpacked = Tuple(unpacked)
    _kr_call(:_KernelRoutine,QuoteNode(name),QuoteNode(Tuple(pos)),QuoteNode(Tuple(kw)),QuoteNode(Tuple(unique(locals))),
        QuoteNode(returns),
        Expr(:->,env,_kr_block(body,env,line,caller,false)),
        Expr(:->,Expr(:tuple,env,writes),Expr(:block,effects...)),
        Expr(:tuple,Expr(:parameters,(Expr(:kw,n,Expr(:->,env,
                isnothing(block) ? _kr_call(:Sequence) : _kr_block(block,env,line,caller,false)))
            for (n,block) in defaults)...)),QuoteNode(unpacked),QuoteNode(read_first))
end

# The argument that the body's first statement stores, as in `z.momentum = momentum`,
# when nothing else mentions it: no later statement, no default and no return.
# A caller then need not hold its value across the call (`_kernel_expand`).
function _kr_read_first(body, arguments, returns, defaults)
    statements = filter(x -> !(x isa LineNumberNode), Meta.isexpr(body,:block) ? body.args : Any[body])
    isempty(statements) && return ()
    store = first(statements)
    Meta.isexpr(store,:(=),2) || return ()
    lhs, name = store.args
    name isa Symbol && name in arguments && _kr_isfield(lhs) || return ()
    mentions(x) = x === name || (x isa Expr && any(mentions,x.args))
    name in returns || mentions(lhs) || any(mentions,statements[2:end]) || any(d -> mentions(last(d)),defaults) ?
        () : (name,)
end

"""Capture a reactive state and its update methods, or a free update method.
Ordinary numerical definitions use the ReactiveKernels @kernel frontend."""
macro kernel(def)
    pure() = esc(Expr(:macrocall,GlobalRef(ReactiveKernels,Symbol("@kernel")),__source__,def))
    _kr_method(def) || return pure()
    sig,body = def.args
    name = first(sig.args)
    name isa Symbol || return pure()
    if endswith(String(name),"!")
        return esc(Expr(:(=), name, _kr_routine(def,__source__,__module__; free=true)))
    end
    parts = Meta.isexpr(body,:block) ? body.args : Any[body]
    defs = filter(_kr_method,parts)
    any(x -> endswith(string(first(first(x.args).args)), "!"), defs) || return pure()
    equations = Expr(:block,filter(x -> !_kr_method(x),parts)...)
    methods, pure_methods = _pure_methods(__module__,defs)
    pos, keywords, defaults = _kr_signature(sig.args[2:end],"kernel input")
    env = gensym(:scope)
    setup = Expr(:->,env,_kr_block(equations,env,__source__,__module__,true))
    table = Expr(:tuple,Expr(:parameters,(Expr(:kw,first(first(x.args).args),
        _kr_routine(x,__source__,__module__; methods,pure=pure_methods)) for x in defs)...))
    inputs = (pos...,keywords...)
    both = intersect(inputs,[first(first(x.args).args) for x in defs])
    isempty(both) || throw(ArgumentError("`$(first(both))` is an input of `$name` and one of its updates; " *
        "give one of the two another name"))
    unpacked = _state_records([last(d.args) for d in defs],inputs)
    fields = _state_fields(equations,defs,inputs)
    esc(Expr(:(=),name,_kr_call(:_KernelState,QuoteNode(inputs),setup,table,
        _kr_defaults(defaults,env,__source__,__module__,true),QuoteNode(unpacked),QuoteNode(fields))))
end
