# A differing fact records the control-flow join that produced it. It exists
# only during resolution. Static schedules contain no runtime validity flags.
mutable struct _ValidityJoin
    site::String
end
const _ValidityFact = Union{Bool,_ValidityJoin}

struct _PathDependentRead <: Exception
    quantity::Symbol
    join::_ValidityJoin
    supply::Bool               # raised while choosing between two producers
    certain::Bool              # every path from the join to the read performs it
end
_PathDependentRead(quantity, join, supply=false) = _PathDependentRead(quantity, join, supply, true)
# The same read, seen from outside a region that does not always run.
_sometimes(err::_PathDependentRead) = _PathDependentRead(err.quantity, err.join, err.supply, false)

# A pure field can be recomputed across an otherwise unresolved loop join
# only if every valid copy must have come from its recipe.
struct _Resolution
    graph::MethodGraph
    recomputable::Set{Symbol}
    cache_flags::Union{Nothing,Dict{Symbol,Symbol}}
    joint_only::Set{Symbol}    # fields whose second producer cannot be scheduled
    nested::Set{Symbol}        # values to read inside the branch that sets them
    # Pure fields to compute again at a read that not every path performs, in
    # place of a copy of what follows. Empty unless the schedule asks for it.
    repeatable::Set{Symbol}
end
_Resolution(graph, recomputable, cache_flags, joint_only, nested) =
    _Resolution(graph, recomputable, cache_flags, joint_only, nested, Set{Symbol}())

# The facts on one group of paths to a point, with the values its Boolean
# locals have there. A method that leaves a loop or a method early sets such a
# local on the way out. Keeping the groups apart lets the branch on it see only
# the facts of the paths that take it.
struct _PathCase
    known::Dict{Symbol,Bool}
    valid::Vector{_ValidityFact}
end
Base.copy(c::_PathCase) = _PathCase(copy(c.known), copy(c.valid))
const _PathCases = Union{Nothing,Vector{_PathCase}}

struct _Facts
    valid::Vector{_ValidityFact}
    cases::_PathCases          # nothing: this method needs no such cases
end
Base.copy(f::_Facts) = _Facts(copy(f.valid), isnothing(f.cases) ? nothing : map(copy, f.cases))

mutable struct _Schedule
    const resolution::_Resolution
    const valid::Vector{_ValidityFact}
    cases::_PathCases
    const code::Vector{ResolvedInstruction}
end
function _Schedule(resolution, facts::_Facts)
    entry = copy(facts)
    _Schedule(resolution, entry.valid, entry.cases, ResolvedInstruction[])
end
_facts(s::_Schedule) = _Facts(s.valid, s.cases)
function _set_facts!(s, facts::_Facts)
    s.valid .= facts.valid
    s.cases = isnothing(facts.cases) ? nothing : map(copy, facts.cases)
end
_each_case(f, s) = isnothing(s.cases) || foreach(f, s.cases)

_is_local(graph, name) = isnothing(graph.quantities[graph.index[name]].kernel)
_common_known(cases) = Dict{Symbol,Bool}(n => v for (n, v) in first(cases).known if all(c -> get(c.known, n, nothing) === v, cases))
_one_case(cases::Nothing, valid) = nothing
_one_case(cases, valid) = [_PathCase(_common_known(cases), copy(valid))]

# The paths on which the Boolean `name` has this value.
function _given(s, name, value)
    isnothing(s.cases) && return _facts(s)
    cases = [copy(c) for c in s.cases if get(c.known, name, value) === value]
    isempty(cases) && return _facts(s)
    _is_local(s.resolution.graph, name) && foreach(c -> c.known[name] = value, cases)
    valid = copy(s.valid)
    for i in eachindex(valid)
        fact = first(cases).valid[i]
        fact === true && s.resolution.graph.quantities[i].name in s.resolution.nested && continue
        fact isa Bool && all(c -> c.valid[i] === fact, cases) && (valid[i] = fact)
    end
    _Facts(valid, cases)
end

# Equal paths need no distinction. Paths that hold the same fields but differ in
# a Boolean do: a loop can still make a field stale on one of them, and only the
# Boolean then says which. Past the limit, first forget such Booleans.
function _join_paths(a, b, join)
    valid = _join_facts(a.valid, b.valid, join)
    isnothing(a.cases) && return _Facts(valid, nothing)
    same_fields(k, c) = all(((x, y),) -> x === y, zip(k.valid, c.valid))
    cases = _merge_paths((k, c) -> k.known == c.known && same_fields(k, c), [a.cases; b.cases])
    length(cases) > 16 && (cases = _merge_paths(same_fields, cases))
    _Facts(valid, length(cases) > 16 ? _one_case(cases, valid) : cases)
end
function _merge_paths(same, cases)
    out = _PathCase[]
    for c in cases
        i = findfirst(k -> same(k, c), out)
        isnothing(i) ? push!(out, copy(c)) : filter!(p -> get(c.known, first(p), nothing) === last(p), out[i].known)
    end
    out
end

# At a loop's head, what the paths into the loop and around it agree on.
_loop_head(facts::_Facts) = _Facts(copy(facts.valid), _one_case(facts.cases, facts.valid))
function _widen(head::_Facts, body, join)
    valid = _join_facts(head.valid, body.valid, join)
    _Facts(valid, isnothing(head.cases) ? nothing : _one_case([head.cases; body.cases], valid))
end
_same_facts(a::_Facts, b::_Facts) = a.valid == b.valid &&
    (isnothing(a.cases) || only(a.cases).known == only(b.cases).known)

function _cache_flag!(s, name)
    graph = s.resolution.graph
    get!(s.resolution.cache_flags, name) do
        # The index makes stems distinct even for arbitrary authored names.
        stem = Symbol("#current#", graph.index[name], '#', name)
        candidate, suffix = stem, 1
        while haskey(graph.index, candidate)
            suffix += 1
            candidate = Symbol(stem, '#', suffix)
        end
        candidate
    end
end

function _demand!(s, name)
    graph = s.resolution.graph
    i = graph.index[name]
    fact = s.valid[i]
    fact === true && return
    flags = s.resolution.cache_flags
    if fact isa _ValidityJoin && flags !== nothing && name ∉ s.resolution.recomputable &&
            !isnothing(graph.quantities[i].kernel)
        flag = _cache_flag!(s, name)
        # When current, even an explicitly supplied/assigned value is
        # authoritative. Demand dependencies only on the stale arm.
        stale = _Schedule(s.resolution, _Facts(s.valid, nothing))
        stale.valid[i] = false
        try
            _demand!(stale, name)
        catch err
            err isa _PathDependentRead ? throw(_sometimes(err)) : rethrow()
        end
        push!(s.code, ResolvedIf(flag, ResolvedSequence(),
            ResolvedSequence(stale.code), ()))
        s.valid .= _join_facts(s.valid, stale.valid, _ValidityJoin("cached read of $name"))
        s.valid[i] = true
        s.cases = _one_case(s.cases, s.valid)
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
    _each_case(c -> c.valid[i] = true, s)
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
    indices = map(n -> s.resolution.graph.index[n], destinations)
    _publish_validity!(s.valid, s.resolution.graph, indices)
    _each_case(c -> _publish_validity!(c.valid, s.resolution.graph, indices), s)
end
# The Boolean locals whose values a write settles on each path.
function _learn!(value, s, names)
    _each_case(s) do c
        learned = [n => value(c, i) for (i, n) in enumerate(names)]
        for (n, v) in learned
            v isa Bool && _is_local(s.resolution.graph, n) ? (c.known[n] = v) : delete!(c.known, n)
        end
    end
end
_schedule!(s, x::Materialize, _) = _demand!(s, x.quantity)
function _schedule!(s, x::Publish, _)
    _emit_write!(s, ResolvedPublish(x.destinations, x.sources), x.destinations, x.sources)
    _learn!((c, i) -> get(c.known, x.sources[i], nothing), s, x.destinations)
end
_schedule!(s, x::Assign, _) = _schedule!(s, Publish((x.destination,), (x.source,)), nothing)
function _schedule!(s, x::Transition, _)
    _emit_write!(s, ResolvedCall(x.outputs, x.kernel, x.inputs), x.outputs, x.inputs)
    _learn!((c, i) -> _literal_bool(x.kernel, i), s, x.outputs)
end
function _schedule!(s, x::SetValue, _)
    _emit_write!(s, ResolvedConst(x.destination, x.value), (x.destination,), ())
    _learn!((c, i) -> x.value, s, (x.destination,))
end

function _schedule!(s, x::Supply, _)
    index = s.resolution.graph.index
    own, joint = s.valid[index[x.quantity]], s.valid[index[x.joint]]
    (own === true || joint === true) && return
    if own === false && joint === false
        _schedule!(s, Assign(x.quantity, x.second), nothing)
    elseif isnothing(s.resolution.cache_flags) && x.quantity ∉ s.resolution.joint_only
        throw(_PathDependentRead(x.quantity, own isa _ValidityJoin ? own : joint, true))
    end
end

# Copy the fields that are current, and mark the others stale in the copy. A
# field that is current on some paths only is copied with its run-time flag if
# it has one. Otherwise a later read of the copy names the join to split.
function _schedule!(s, x::CopyFields, _)
    graph, flags = s.resolution.graph, s.resolution.cache_flags
    for (d, n) in zip(x.destinations, x.sources)
        _is_local(graph, d) && _demand!(s, n)
    end
    to = [graph.index[d] for d in x.destinations]
    from = [graph.index[n] for n in x.sources]
    facts = s.valid[from]
    destinations, sources = Symbol[], Symbol[]
    flagged(k) = facts[k] isa _ValidityJoin && !isnothing(flags) && haskey(flags, x.destinations[k])
    for (k, (d, n)) in enumerate(zip(x.destinations, x.sources))
        facts[k] === true || flagged(k) || continue
        push!(destinations, d)
        push!(sources, n)
        flagged(k) || continue
        push!(destinations, flags[d])
        push!(sources, _cache_flag!(s, n))
    end
    isempty(destinations) || push!(s.code, ResolvedPublish(Tuple(destinations), Tuple(sources)))
    if !isnothing(flags)
        for i in _dependent_indices(graph, to)
            name = graph.quantities[i].name
            haskey(flags, name) && i ∉ to && push!(s.code, ResolvedConst(flags[name], false))
        end
        for (k, d) in enumerate(x.destinations)
            haskey(flags, d) && facts[k] isa Bool && push!(s.code, ResolvedConst(flags[d], facts[k]))
        end
    end
    _learn!((c, i) -> get(c.known, x.sources[i], nothing), s, x.destinations)
    _each_case(s) do c
        # A path keeps what it knows only of a field that was copied.
        copied = _ValidityFact[facts[k] isa Bool ? c.valid[from[k]] : facts[k] for k in eachindex(from)]
        _publish_validity!(c.valid, graph, to)
        c.valid[to] = copied
    end
    _publish_validity!(s.valid, graph, to)
    s.valid[to] = facts
end

_join_facts(left, right, join) =
    _ValidityFact[a === b ? a : join for (a, b) in zip(left, right)]

# The `i`th output of a kernel, if its equation is `true` or `false`.
_literal_bool(kernel, i) = nothing
function _literal_bool(kernel::PureKernel, i)
    want = kernel.want isa Symbol ? (kernel.want,) : kernel.want
    spec = kernel.spec
    id = _field_id(spec, spec.ports[want[i]])
    for recipe in spec.graph.recipes
        any(v -> _field_id(spec, v) == id, recipe.outputs) || continue
        return recipe.source isa Bool ? recipe.source : nothing
    end
    nothing
end
function _const_bool_recipe(graph, name)
    q = graph.quantities[graph.index[name]]
    q.kernel isa PureKernel && length(q.kernel.spec.graph.recipes) == 1 || return nothing
    _literal_bool(q.kernel, 1)
end

function _known_bool_condition(s, name)
    graph = s.resolution.graph
    i = graph.index[name]
    if !isnothing(s.cases) && haskey(first(s.cases).known, name)
        value = first(s.cases).known[name]
        all(c -> get(c.known, name, nothing) === value, s.cases) && return value
    end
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
        arm = _schedule_block(s.resolution, _facts(s), known ? x.yes : x.no,
            join.site * (known ? "/yes" : "/no"))
        append!(s.code, arm.code)
        _set_facts!(s, _facts(arm))
        return
    end
    yes = _schedule_block(s.resolution, _given(s, x.condition, true), x.yes, join.site * "/yes", true)
    no = _schedule_block(s.resolution, _given(s, x.condition, false), x.no, join.site * "/no", true)
    push!(s.code, ResolvedIf(x.condition, ResolvedSequence(yes.code), ResolvedSequence(no.code), ()))
    _set_facts!(s, _join_paths(yes, no, join))
end

# Widen just the facts that differ at the loop head. Facts that are overwritten
# before their next demand can differ freely. Any demand that does depend on
# such a fact reaches _demand! and identifies this loop.
function _repeat_iteration(g, head, x, site)
    entry = copy(head)
    if x.index !== nothing
        index = (g.graph.index[x.index],)
        _publish_validity!(entry.valid, g.graph, index)
        _each_case(c -> _publish_validity!(c.valid, g.graph, index), entry)
    end
    body = _schedule_block(g, entry, x.body, site * "/body", true)
    if x.index !== nothing
        prefix = ResolvedInstruction[]
        _write_cache_flags!(prefix, g, (x.index,))
        prepend!(body.code, prefix)
    end
    body
end

function _repeat_steady(g, entry, x, join)
    head = _loop_head(entry)
    while true
        body = _repeat_iteration(g, head, x, join.site)
        wider = _widen(head, body, join)
        _same_facts(wider, head) && return ResolvedSequence(body.code), head
        head = wider
    end
end

function _schedule!(s, x::Repeat, join)
    _demand!(s, x.count)
    body, head = _repeat_steady(s.resolution, _facts(s), x, join)
    push!(s.code, ResolvedRepeat(x.count, x.index, body, ()))
    _set_facts!(s, head)  # includes the zero-trip predecessor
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
    empty = _schedule_block(s.resolution, _facts(s), x.empty, join.site * "/empty", true)
    first = _repeat_iteration(s.resolution, _facts(s), loop, join.site * "/first")
    rest = _ValidityJoin(join.site * "/rest")
    body, exit = _repeat_steady(s.resolution, _facts(first), loop, rest)
    finish = _schedule_block(s.resolution, exit, x.finish, join.site * "/finish", true)
    push!(s.code, ResolvedPeelRepeat(loop.count, loop.index, ResolvedSequence(first.code),
        body, (), ResolvedSequence(empty.code), ResolvedSequence(finish.code), ()))
    _set_facts!(s, _join_paths(empty, finish, join))
end

# A While may have a distinct first iteration. Its residual loop must have a
# stable schedule: peeling again could otherwise unroll indefinitely.
struct _ResidualWhile <: MethodInstruction
    loop::While
end

_schedule!(s, x::_ResidualWhile, join) = _schedule!(s, x.loop, join)
function _schedule!(s, x::While, join)
    head = _loop_head(_facts(s))
    while true
        test = if isnothing(x.test)
            _Schedule(s.resolution, head)
        else
            _schedule_block(s.resolution, head, x.test, join.site * "/test")
        end
        _demand!(test, x.condition)
        body = _schedule_block(s.resolution, _given(test, x.condition, true), x.body, join.site * "/body", true)
        wider = _widen(head, body, join)
        if _same_facts(wider, head)
            push!(s.code, ResolvedWhile(ResolvedSequence(test.code), x.condition,
                ResolvedSequence(body.code), ()))
            _set_facts!(s, _given(test, x.condition, false))  # the false test has executed too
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
    facts::_Facts
end

_control_name(x) = string(nameof(typeof(x)))
_control_name(::_SplitRepeat) = "Repeat"
_control_name(::_ResidualWhile) = "While (remaining iterations)"

# Whether `x` can write `name` or a quantity that `name` is computed from.
function _disturbs(graph, x, name)
    written = Int[]
    _each_write(n -> push!(written, graph.index[n]), x)
    _each_copy((d, n) -> push!(written, graph.index[d]), x)
    i = graph.index[name]
    i in written || i in _dependent_indices(graph, written)
end
_each_write(f, x::_SplitRepeat) = foreach(i -> _each_write(f, i), (x.loop, x.empty, x.finish))
_each_copy(f, x::_SplitRepeat) = foreach(i -> _each_copy(f, i), (x.loop, x.empty, x.finish))
_each_write(f, x::_ResidualWhile) = _each_write(f, x.loop)
_each_copy(f, x::_ResidualWhile) = _each_copy(f, x.loop)

# A quantity is current on some paths out of `xs[at]` only, and every path
# from there reads it before anything it is computed from changes. Compute it
# where no path gains a computation and nothing has to be copied: once before
# `xs[at]` if that instruction leaves its inputs alone, else at the end of each
# path that lacks it. In the terms of lazy code motion the read is anticipated
# on every path out of the join, so the insertion is safe. The first place is
# the earliest and merges the two computations into one call site. The second
# is the latest. Returns whether a place was found.
function _compute_earlier!(xs, at, pc, graph, name)
    origin = xs[at]
    isnothing(graph.quantities[graph.index[name]].kernel) && return false
    # A copied field takes the fact of its original, after its inputs were written.
    _disturbs(graph, Sequence(xs[at+1:pc-1]), name) && return false
    read = Materialize(name)
    if !_disturbs(graph, origin, name)
        insert!(xs, at, read)
    elseif origin isa Choose
        xs[at] = Choose(origin.condition, Sequence(origin.yes, read), Sequence(origin.no, read))
    elseif origin isa While && pc == at
        # Read by the loop's test, which runs on entry and after every body.
        xs[at] = While(origin.condition, Sequence(origin.body, read), origin.test)
        insert!(xs, at, read)
    else
        return false
    end
    true
end

# Start with one shared continuation. A read of a fact that differs between
# paths is first answered by computing the quantity earlier. Where that would
# add a computation to some path, a repeatable pure field is computed again at
# the read. For any other quantity pull just the prefix through the reading
# instruction into both arms, or peel a While: without a run-time flag only a
# copy can tell the paths apart, and a flag at each read was measured to give
# more call sites than the copies. Replay is purely symbolic: no binding has
# been called. `sometimes` says that this block does not run on every path
# through the instruction that holds it.
function _schedule_block(resolution, facts::_Facts, instruction, site, sometimes=false)
    xs = _flatten_sequence!(MethodInstruction[], instruction)
    s = _Schedule(resolution, facts)
    checkpoints = IdDict{_ValidityJoin,_JoinCheckpoint}()
    pc = 1
    while pc <= length(xs)
        x = xs[pc]
        join = if x isa Union{Choose,While,Repeat,_SplitRepeat,_ResidualWhile}
            _ValidityJoin("$site/$pc $(_control_name(x))")
        end
        if x isa Union{Choose,While,Repeat,_SplitRepeat}
            checkpoints[join] = _JoinCheckpoint(pc, length(s.code), copy(_facts(s)))
        end
        try
            _schedule!(s, x, join)
            pc += 1
        catch err
            err isa _PathDependentRead || rethrow()
            haskey(checkpoints, err.join) || (sometimes ? throw(_sometimes(err)) : rethrow())
            mark = checkpoints[err.join]
            origin = xs[mark.pc]
            if err.certain && !err.supply && _compute_earlier!(xs, mark.pc, pc, resolution.graph, err.quantity)
            elseif !err.supply && err.quantity in resolution.repeatable
                push!(resolution.recomputable, err.quantity)
            elseif origin isa Choose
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
                test = isnothing(origin.test) ? Sequence() : origin.test
                steps = _flatten_sequence!(MethodInstruction[], Sequence(test, Materialize(origin.condition),
                    Choose(origin.condition, first_and_rest, Sequence())))
                splice!(xs, mark.pc, steps)
            end
            filter!(p -> p.second.pc < mark.pc, checkpoints)
            resize!(s.code, mark.code_length)
            _set_facts!(s, mark.facts)
            pc = mark.pc
        end
    end
    s
end

# Whether every current value of `name` comes from its equation. A copy from a
# field with the same equation, over sources copied with it, does too.
function _follows_equation(graph, invocation, supplied, name)
    pending, seen = [name], Set{Symbol}()
    equation(n) = graph.quantities[graph.index[n]].kernel
    copies, written = Pair{Symbol,Symbol}[], Set{Symbol}()
    _each_copy((d, n) -> push!(copies, d => n), invocation)
    _each_write(n -> push!(written, n), invocation)
    while !isempty(pending)
        n = pop!(pending)
        n in seen && continue
        push!(seen, n)
        (n in supplied || n in written || equation(n) !== equation(name)) && return false
        append!(pending, (from for (d, from) in copies if d === n))
    end
    true
end

function _resolve_cached_invocation(resolution, invocation, facts, supplied)
    dynamic = _Resolution(resolution.graph, resolution.recomputable, Dict{Symbol,Symbol}(), resolution.joint_only,
        resolution.nested, resolution.repeatable)
    # Discover every needed flag in one pass. Replay so writes that precede a
    # flag's discovery also maintain it. A copied field takes its flag from the
    # original, which can need another pass. No pass runs kernels; no
    # whole-program retry per cache or enumeration of cache combinations.
    _schedule_block(dynamic, facts, invocation, "method")
    local schedule
    while true
        count = length(dynamic.cache_flags)
        schedule = _schedule_block(dynamic, facts, invocation, "method")
        length(dynamic.cache_flags) == count && break
    end
    flags = sort!(collect(dynamic.cache_flags); by=p -> dynamic.graph.index[first(p)])
    prepend!(schedule.code, [ResolvedConst(flag, name in supplied) for (name, flag) in flags])
    schedule, Tuple(last.(flags))
end

function _resolve_invocation(graph, invocation, facts, supplied, cache_mode, nested=Set{Symbol}(), repeat=false)
    repeatable = Set{Symbol}()
    if repeat
        for q in graph.quantities
            q.kernel isa PureKernel && _follows_equation(graph, invocation, supplied, q.name) && push!(repeatable, q.name)
        end
    end
    resolution = _Resolution(graph, Set{Symbol}(), nothing, Set{Symbol}(), nested, repeatable)
    while true
        try
            schedule = _schedule_block(resolution, facts, invocation, "method")
            return schedule, ()
        catch err
            err isa _PathDependentRead || rethrow()
            n = err.quantity
            if err.supply
                push!(resolution.joint_only, n)
                continue
            end
            # Try the ordinary exact schedule first. A remaining loop join can
            # still materialize pure arithmetic on demand. Each dependency goes
            # through the same validity check, preserving opaque call counts.
            if n ∉ resolution.recomputable && graph.quantities[graph.index[n]].kernel isa PureKernel &&
                    _follows_equation(graph, invocation, supplied, n)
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

# The storage graph and body of a schedule, with a placeholder for each value
# that a branch or loop carries before the value exists.
function _resolve_storage(graph, invocation, facts, valid, outputs, cache_mode, arrays, nested=Set{Symbol}(), repeat=false)
    schedule, flags = _resolve_invocation(graph, invocation, facts, Set(valid), cache_mode, nested, repeat)
    body = ResolvedSequence(schedule.code)
    storage = _resolved_storage_graph(ResolvedMethod(graph, valid, outputs, body, flags))
    fixed = Symbol[]
    if !isempty(flags) || !isnothing(facts.cases)
        # The value's cache is stale there, or the method does not return on
        # that path. Placeholders are never observable reads.
        flows = IdDict{ResolvedInstruction,_ValueFlow}()
        flow = _flow!(flows, storage, body)
        carried = _ordered_values(storage, setdiff(_live_in(flow, Set(outputs)), valid))
        body, fixed = _reserve_layouts(flows, body, carried, valid, isempty(flags) ? arrays : ())
    end
    (; storage, body, flags, fixed)
end

# Quantities copied to one another share a layout. A placeholder takes the
# layout of such a quantity, once that one is set and before its own first use.
# Also returns the arrays that have none, whose layout is the example's.
function _reserve_layouts(flows, body, names, valid, arrays)
    same = Dict{Symbol,Set{Symbol}}()
    group(n) = get!(() -> Set((n,)), same, n)
    _each_instruction(body) do x
        x isa ResolvedPublish || return
        for (a, b) in zip(x.destinations, x.sources)
            joined = union!(group(a), group(b))
            foreach(n -> same[n] = joined, joined)
        end
    end
    entry, fixed = ResolvedInstruction[], Symbol[]
    after = [ResolvedInstruction[] for _ in body.instructions]
    for n in names
        if n ∉ arrays
            push!(entry, ResolvedPlaceholder(n))
            continue
        end
        k = findfirst(in(group(n)), valid)
        if !isnothing(k)
            push!(entry, ResolvedPlaceholder(n, valid[k]))
            continue
        end
        placed = false
        for (i, node) in pairs(body.instructions)
            flow = flows[node]
            (n in flow.uses || n in flow.writes) && break
            like = intersect(flow.defines, group(n))
            isempty(like) && continue
            push!(after[i], ResolvedPlaceholder(n, minimum(like)))
            placed = true
            break
        end
        placed || (push!(entry, ResolvedPlaceholder(n)); push!(fixed, n))
    end
    instructions = copy(entry)
    for (node, more) in zip(body.instructions, after)
        push!(instructions, node)
        append!(instructions, more)
    end
    ResolvedSequence(instructions), fixed
end

# Emitted JAX takes arrays of any size, which a placeholder of the example's
# layout does not. Read such an array inside the branch that sets it, where
# that can be scheduled.
function _nest_reads(attempt, found)
    nested, tried = Set{Symbol}(), Set{Symbol}()
    while true
        more = [n for n in found.fixed if n ∉ tried]
        isempty(more) && return found
        union!(tried, more)
        for names in [[more]; [[n] for n in more]]
            issubset(names, nested) && continue
            next = try
                attempt(union(nested, names))
            catch err
                err isa ArgumentError || rethrow()
                continue
            end
            found = next
            union!(nested, names)
        end
    end
end

_leaves_early(::MethodInstruction) = false
_leaves_early(x::Sequence) = any(_leaves_early, x.instructions)
_leaves_early(x::Choose) = _leaves_early(x.yes) || _leaves_early(x.no)
_leaves_early(x::Repeat) = _leaves_early(x.body)
_leaves_early(x::While) = !isnothing(x.test) || _leaves_early(x.body)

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
`arrays` names the quantities that hold arrays. Where possible, a placeholder
for one takes the size of another array, so that emitted JAX accepts any size.
"""
function resolve_method(method::MethodSpec; valid::Tuple{Vararg{Symbol}}, outputs::Tuple{Vararg{Symbol}}, locals=(), cache_mode=:static, arrays=())
    cache_mode in (:static, :auto) || throw(ArgumentError("cache_mode must be :static or :auto"))
    _resolve_method(method, valid, outputs, locals, cache_mode, arrays, false)
end

# `repeat` lets a pure field be computed again at a read that not every path
# performs, on the paths where it is current too. It is off: whether a schedule
# may do that is the user's decision.
function _resolve_method(method, valid, outputs, locals, cache_mode, arrays, repeat)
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
    valid_at_entry = _ValidityFact[q.name in supplied for q in graph.quantities]
    facts = _Facts(valid_at_entry, _leaves_early(method.body) || _copies_records(method.body) ?
        [_PathCase(Dict{Symbol,Bool}(), copy(valid_at_entry))] : nothing)
    invocation = Sequence(method.body, Materialize.(outputs)...)
    found = _resolve_storage(graph, invocation, facts, valid, outputs, cache_mode, arrays, Set{Symbol}(), repeat)
    if isempty(found.flags)
        found = _nest_reads(found) do nested
            _resolve_storage(graph, invocation, facts, valid, outputs, :static, arrays, nested, repeat)
        end
    end
    body = _resolve_liveness(found.storage, found.body, outputs)
    ResolvedMethod(graph, valid, outputs, body, found.flags)
end
