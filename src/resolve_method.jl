# A differing fact records the control-flow join that produced it. It exists
# only during resolution. Static schedules contain no runtime validity flags.
mutable struct _ValidityJoin
    site::String
end
const _ValidityFact = Union{Bool,_ValidityJoin}

struct _PathDependentRead <: Exception
    quantity::Symbol
    join::_ValidityJoin
end

# A pure field can be recomputed across an otherwise unresolved loop join
# only if every valid copy must have come from its recipe.
struct _Resolution
    graph::MethodGraph
    recomputable::Set{Symbol}
    cache_flags::Union{Nothing,Dict{Symbol,Symbol}}
end

struct _Schedule
    resolution::_Resolution
    valid::Vector{_ValidityFact}
    code::Vector{ResolvedInstruction}
end
_Schedule(resolution, valid) = _Schedule(resolution, copy(valid), ResolvedInstruction[])

function _demand!(s, name)
    graph = s.resolution.graph
    i = graph.index[name]
    fact = s.valid[i]
    fact === true && return
    flags = s.resolution.cache_flags
    if fact isa _ValidityJoin && flags !== nothing && name ∉ s.resolution.recomputable &&
            !isnothing(graph.quantities[i].kernel)
        flag = get!(flags, name) do
            # The index makes stems distinct even for arbitrary authored names.
            stem = Symbol("#current#", i, '#', name)
            candidate, suffix = stem, 1
            while haskey(graph.index, candidate)
                suffix += 1
                candidate = Symbol(stem, '#', suffix)
            end
            candidate
        end
        # When current, even an explicitly supplied/assigned value is
        # authoritative. Demand dependencies only on the stale arm.
        stale = _Schedule(s.resolution, s.valid)
        stale.valid[i] = false
        _demand!(stale, name)
        push!(s.code, ResolvedIf(flag, ResolvedSequence(),
            ResolvedSequence(stale.code), ()))
        s.valid .= _join_facts(s.valid, stale.valid, _ValidityJoin("cached read of $name"))
        s.valid[i] = true
        return
    end
    if fact isa _ValidityJoin && name ∉ s.resolution.recomputable
        throw(_PathDependentRead(name, fact))
    end
    isnothing(graph.quantities[i].kernel) && throw(ArgumentError("local $name is read before assignment"))
    for dep in graph.quantities[i].dependencies
        _demand!(s, dep)
    end
    push!(s.code, ResolvedCompute(name))
    flags !== nothing && haskey(flags, name) && push!(s.code, ResolvedConst(flags[name], true))
    s.valid[i] = true
end

function _write_cache_flags!(code, resolution, destinations)
    flags = resolution.cache_flags
    (isnothing(flags) || isempty(flags)) && return
    graph = resolution.graph
    invalid = _dependent_indices(graph, map(n -> graph.index[n], destinations))
    # Visit affected descendants, not every cache for every independent write.
    for i in invalid
        name = graph.quantities[i].name
        haskey(flags, name) && name ∉ destinations && push!(code, ResolvedConst(flags[name], false))
    end
    for name in destinations
        haskey(flags, name) && push!(code, ResolvedConst(flags[name], true))
    end
end

function _emit_write!(s, node, @nospecialize(writes::Tuple), @nospecialize(reads::Tuple))
    destinations = _julia_names(writes)
    foreach(n -> _demand!(s, n), _julia_names(reads))
    push!(s.code, node)
    _write_cache_flags!(s.code, s.resolution, destinations)
    _publish_validity!(s.valid, s.resolution.graph, map(n -> s.resolution.graph.index[n], destinations))
end
_schedule!(s, x::Materialize, _) = _demand!(s, x.quantity)
_schedule!(s, x::Publish, _) =
    _emit_write!(s, ResolvedPublish(x.destinations, x.sources), x.destinations, x.sources)
_schedule!(s, x::Assign, _) = _schedule!(s, Publish((x.destination,), (x.source,)), nothing)
_schedule!(s, x::Transition, _) =
    _emit_write!(s, ResolvedCall(x.outputs, x.kernel, x.inputs), x.outputs, x.inputs)
_schedule!(s, x::SetValue, _) =
    _emit_write!(s, ResolvedConst(x.destination, x.value), (x.destination,), ())

_join_facts(left, right, join) =
    _ValidityFact[a === b ? a : join for (a, b) in zip(left, right)]

function _const_bool_recipe(graph, name)
    q = graph.quantities[graph.index[name]]
    q.kernel isa PureKernel && isempty(q.dependencies) || return nothing
    recipes = q.kernel.spec.graph.recipes
    length(recipes) == 1 || return nothing
    src = only(recipes).source
    src isa Bool ? src : nothing
end

function _known_bool_condition(s, name)
    graph = s.resolution.graph
    i = graph.index[name]
    if s.valid[i] === false
        return _const_bool_recipe(graph, name)
    elseif s.valid[i] === true
        for k in reverse(eachindex(s.code))
            ins = s.code[k]
            if ins isa ResolvedConst && ins.destination === name
                return ins.value isa Bool ? ins.value : nothing
            elseif ins isa ResolvedCompute && ins.quantity === name
                return _const_bool_recipe(graph, name)
            elseif ins isa ResolvedPublish && name in ins.destinations
                return nothing
            elseif ins isa ResolvedCall && name in ins.outputs
                return nothing
            elseif ins isa Union{ResolvedIf,ResolvedRepeat,ResolvedPeelRepeat,ResolvedWhile}
                return nothing
            end
        end
    end
    nothing
end

function _schedule!(s, x::Choose, join)
    known = _known_bool_condition(s, x.condition)
    _demand!(s, x.condition)
    if !isnothing(known)
        arm = _schedule_block(s.resolution, s.valid, known ? x.yes : x.no,
            join.site * (known ? "/yes" : "/no"))
        append!(s.code, arm.code)
        s.valid .= arm.valid
        return
    end
    yes = _schedule_block(s.resolution, s.valid, x.yes, join.site * "/yes")
    no = _schedule_block(s.resolution, s.valid, x.no, join.site * "/no")
    push!(s.code, ResolvedIf(x.condition, ResolvedSequence(yes.code), ResolvedSequence(no.code), ()))
    s.valid .= _join_facts(yes.valid, no.valid, join)
end

# Widen just the facts that differ at the loop head. Facts that are overwritten
# before their next demand can differ freely. Any demand that does depend on
# such a fact reaches _demand! and identifies this loop.
function _repeat_iteration(g, head, x, site)
    entry = copy(head)
    if x.index !== nothing
        _publish_validity!(entry, g.graph, (g.graph.index[x.index],))
    end
    body = _schedule_block(g, entry, x.body, site * "/body")
    if x.index !== nothing
        prefix = ResolvedInstruction[]
        _write_cache_flags!(prefix, g, (x.index,))
        prepend!(body.code, prefix)
    end
    body
end

function _repeat_steady(g, entry, x, join)
    head = entry
    while true
        body = _repeat_iteration(g, head, x, join.site)
        wider = _join_facts(head, body.valid, join)
        wider == head && return ResolvedSequence(body.code), head
        head = wider
    end
end

function _schedule!(s, x::Repeat, join)
    _demand!(s, x.count)
    body, head = _repeat_steady(s.resolution, s.valid, x, join)
    push!(s.code, ResolvedRepeat(x.count, x.index, body, ()))
    s.valid .= head  # includes the zero-trip predecessor
end

# Keep the two exits distinct if a later demand observes their difference.
struct _SplitRepeat <: MethodInstruction
    loop::Repeat
    empty::MethodInstruction
    finish::MethodInstruction
end
function _schedule!(s, x::_SplitRepeat, join)
    loop = x.loop
    _demand!(s, loop.count)
    empty = _schedule_block(s.resolution, s.valid, x.empty, join.site * "/empty")
    first = _repeat_iteration(s.resolution, s.valid, loop, join.site * "/first")
    rest = _ValidityJoin(join.site * "/rest")
    body, exit = _repeat_steady(s.resolution, first.valid, loop, rest)
    finish = _schedule_block(s.resolution, exit, x.finish, join.site * "/finish")
    push!(s.code, ResolvedPeelRepeat(loop.count, loop.index, ResolvedSequence(first.code),
        body, (), ResolvedSequence(empty.code), ResolvedSequence(finish.code), ()))
    s.valid .= _join_facts(empty.valid, finish.valid, join)
end

# A While may have a distinct first iteration. Its residual loop must have a
# stable schedule: peeling again could otherwise unroll indefinitely.
struct _ResidualWhile <: MethodInstruction
    loop::While
end

_schedule!(s, x::_ResidualWhile, join) = _schedule!(s, x.loop, join)
function _schedule!(s, x::While, join)
    head = copy(s.valid)
    while true
        test = _Schedule(s.resolution, head)
        _demand!(test, x.condition)
        body = _schedule_block(s.resolution, test.valid, x.body, join.site * "/body")
        wider = _join_facts(head, body.valid, join)
        if wider == head
            push!(s.code, ResolvedWhile(ResolvedSequence(test.code), x.condition,
                ResolvedSequence(body.code), ()))
            s.valid .= test.valid  # the false test has executed too
            return
        end
        head = wider
    end
end

_flatten_sequence!(xs, x::MethodInstruction) = push!(xs, x)
function _flatten_sequence!(xs, x::Sequence)
    foreach(i -> _flatten_sequence!(xs, i), x.instructions)
    xs
end

struct _JoinCheckpoint
    pc::Int
    code_length::Int
    valid::Vector{_ValidityFact}
end

_control_name(x) = string(nameof(typeof(x)))
_control_name(::_SplitRepeat) = "Repeat"
_control_name(::_ResidualWhile) = "While (remaining iterations)"

# Start with one shared continuation. If an instruction actually demands a
# differing fact, pull just the prefix through that instruction into both
# arms, or peel a While. Replay is purely symbolic: no binding has been called.
function _schedule_block(resolution, valid, instruction, site)
    xs = _flatten_sequence!(MethodInstruction[], instruction)
    s = _Schedule(resolution, valid)
    checkpoints = IdDict{_ValidityJoin,_JoinCheckpoint}()
    pc = 1
    while pc <= length(xs)
        x = xs[pc]
        join = if x isa Union{Choose,While,Repeat,_SplitRepeat,_ResidualWhile}
            _ValidityJoin("$site/$pc $(_control_name(x))")
        end
        if x isa Union{Choose,While,Repeat,_SplitRepeat}
            checkpoints[join] = _JoinCheckpoint(pc, length(s.code), copy(s.valid))
        end
        try
            _schedule!(s, x, join)
            pc += 1
        catch err
            err isa _PathDependentRead && haskey(checkpoints, err.join) || rethrow()
            mark = checkpoints[err.join]
            origin = xs[mark.pc]
            if origin isa Choose
                tail = xs[mark.pc+1:pc]
                specialized = Choose(origin.condition, Sequence(origin.yes, tail...),
                    Sequence(origin.no, tail...))
                splice!(xs, mark.pc:pc, (specialized,))
            elseif origin isa Repeat
                xs[mark.pc] = _SplitRepeat(origin, Sequence(), Sequence())
            elseif origin isa _SplitRepeat
                tail = xs[mark.pc+1:pc]
                specialized = _SplitRepeat(origin.loop, Sequence(origin.empty, tail...),
                    Sequence(origin.finish, tail...))
                splice!(xs, mark.pc:pc, (specialized,))
            else
                # Test at the original point. Only the true arm sees the first
                # body; both it and the false exit see the first test's writes.
                first_and_rest = Sequence(origin.body, _ResidualWhile(origin))
                splice!(xs, mark.pc, (Materialize(origin.condition),
                    Choose(origin.condition, first_and_rest, Sequence())))
            end
            filter!(p -> p.second.pc < mark.pc, checkpoints)
            resize!(s.code, mark.code_length)
            s.valid .= mark.valid
            pc = mark.pc
        end
    end
    s
end

_writes_field(::Materialize, name) = false
_writes_field(x::Union{Assign,SetValue}, name) = x.destination === name
_writes_field(x::Transition, name) = name in x.outputs
_writes_field(x::Publish, name) = name in x.destinations
_writes_field(x::Sequence, name) = any(step -> _writes_field(step, name), x.instructions)
_writes_field(x::Choose, name) = _writes_field(x.yes, name) || _writes_field(x.no, name)
_writes_field(x::While, name) = _writes_field(x.body, name)
_writes_field(x::Repeat, name) = x.index === name || _writes_field(x.body, name)

function _resolve_cached_invocation(resolution, invocation, facts, supplied)
    dynamic = _Resolution(resolution.graph, resolution.recomputable, Dict{Symbol,Symbol}())
    # Discover every needed flag in one pass. Replay once so writes that
    # precede a flag's discovery also maintain it. Neither pass runs kernels;
    # no whole-program retry per cache or enumeration of cache combinations.
    _schedule_block(dynamic, facts, invocation, "method")
    count = length(dynamic.cache_flags)
    schedule = _schedule_block(dynamic, facts, invocation, "method")
    @assert length(dynamic.cache_flags) == count
    flags = sort!(collect(dynamic.cache_flags); by=p -> dynamic.graph.index[first(p)])
    prepend!(schedule.code, [ResolvedConst(flag, name in supplied) for (name, flag) in flags])
    schedule, Tuple(last.(flags))
end

function _resolve_invocation(graph, invocation, facts, supplied, cache_mode)
    resolution = _Resolution(graph, Set{Symbol}(), nothing)
    while true
        try
            schedule = _schedule_block(resolution, facts, invocation, "method")
            return schedule, ()
        catch err
            err isa _PathDependentRead || rethrow()
            n = err.quantity
            # Try the ordinary exact schedule first. A remaining loop join can
            # still materialize pure arithmetic on demand. Each dependency goes
            # through the same validity check, preserving opaque call counts.
            if n ∉ resolution.recomputable && graph.quantities[graph.index[n]].kernel isa PureKernel &&
                    n ∉ supplied && !_writes_field(invocation, n)
                push!(resolution.recomputable, n)
            elseif cache_mode === :auto && !isnothing(graph.quantities[graph.index[n]].kernel)
                try
                    return _resolve_cached_invocation(resolution, invocation, facts, supplied)
                catch remaining
                    remaining isa _PathDependentRead || rethrow()
                    throw(ArgumentError("validity of $(remaining.quantity) depends on the incoming path at $(remaining.join.site)"))
                end
            else
                throw(ArgumentError("validity of $n depends on the incoming path at $(err.join.site)"))
            end
        end
    end
end

"""
    resolve_method(method::MethodSpec; valid, outputs, locals=(), cache_mode=:static) -> ResolvedMethod

Schedule one invocation for the ordered tuple of exact stored entry values
`valid`, followed by reads of `outputs` in order. A source that will be
assigned before its first read can be listed in `locals`. Every other source
requires an entry value. A supplied derived value is authoritative until invalidated. No
kernel runs during resolution. Pass the corresponding values to
[`run_resolved`](@ref). A loop that cannot be scheduled statically raises an
`ArgumentError` naming the demand and the loop in the default `:static` mode.
With `cache_mode=:auto`, try the same static schedule first, then carry
selective runtime cache checks for unresolved derived reads. Supplied and
explicitly assigned derived values stay authoritative until invalidated.
The fallback never permits a source read before assignment. JAX export of
a fallback program takes `prototypes` for unavailable carried values;
native preparation already takes the corresponding layout examples.
"""
function resolve_method(method::MethodSpec; valid::Tuple{Vararg{Symbol}}, outputs::Tuple{Vararg{Symbol}}, locals=(), cache_mode=:static)
    cache_mode in (:static, :auto) || throw(ArgumentError("cache_mode must be :static or :auto"))
    graph = method.graph
    foreach(n -> _require_quantity(graph, n), valid)
    foreach(n -> _require_quantity(graph, n), outputs)
    allunique(valid) || throw(ArgumentError("duplicate quantity in valid inputs"))
    supplied = Set(valid)
    allunique(locals) || throw(ArgumentError("duplicate local quantity"))
    for name in locals
        _require_quantity(graph, name)
        q = graph.quantities[graph.index[name]]
        isnothing(q.kernel) && name ∉ supplied || throw(ArgumentError("local $name must be a source without an entry value"))
    end
    for q in graph.quantities
        q.kernel === nothing && q.name ∉ supplied && q.name ∉ locals && throw(ArgumentError(
            "missing source quantity $(q.name): give it an entry value in `valid`, or list it in `locals` " *
            "if the method assigns it before reading it"))
    end
    facts = _ValidityFact[q.name in supplied for q in graph.quantities]
    invocation = Sequence(method.body, Materialize.(outputs)...)
    schedule, flags = _resolve_invocation(graph, invocation, facts, supplied, cache_mode)
    body = ResolvedSequence(schedule.code)
    storage = _resolved_storage_graph(ResolvedMethod(graph, valid, outputs, body, flags))
    if !isempty(flags)
        flow = _flow!(IdDict{ResolvedInstruction,_ValueFlow}(), storage, body)
        missing = setdiff(_live_in(flow, Set(outputs)), supplied)
        # These values are physically carried by a branch/loop while their
        # cache is stale. Their placeholders are never observable reads.
        prefix = ResolvedPlaceholder.(_ordered_values(storage, missing))
        body = ResolvedSequence(prefix..., body.instructions...)
    end
    body = _resolve_liveness(storage, body, outputs)
    ResolvedMethod(graph, valid, outputs, body, flags)
end
