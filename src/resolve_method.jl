# A differing fact records the control-flow join that produced it. It exists
# only during resolution. Static schedules contain no runtime validity flags.
# The join records, by index, the quantities whose facts differed on the paths
# it merged. A copy of fields gives its destination the fact of its source,
# which can be this join without the destination having differed here.
mutable struct _ValidityJoin
    site::String
    differed::BitSet
    # The pure fields that a read with this fact computes again, whichever path
    # it came on, if the read stands in no loop. `_schedule_block` names them.
    repeats::Vector{Symbol}
end
const _NO_REPEATS = Symbol[]
_ValidityJoin(site::String) = _ValidityJoin(site, BitSet(), _NO_REPEATS)
const _ValidityFact = Union{Bool,_ValidityJoin}

struct _PathDependentRead <: Exception
    quantity::Symbol
    join::_ValidityJoin
    supply::Bool               # raised while choosing between two producers
    direct::Bool               # raised by an instruction of the block that catches it, not inside one
    in_loop::Bool              # the read stands in the body or the test of a loop
end

# Where the scheduler stands in one block: the block's instructions, which an
# answer to a read can rewrite, and the one it is scheduling.
mutable struct _BlockPlace
    const xs::Vector{MethodInstruction}
    pc::Int
end

# What the passes over one invocation share of the scheduler's own course: the
# blocks it is in, innermost last, and how many blocks it has scheduled. For
# `_join_paths` it also holds the most groups of paths to keep apart, the
# Booleans that a branch or loop of the invocation tests or that a copy can
# bring into such a test (`tested`), and those of them that each instruction
# can test (`tests`, filled as it is asked). `tests` is keyed by the
# instruction itself. That stays right because every rewrite of a block puts a
# new instruction into its `xs`, and none pushes into the instructions of a
# `Sequence` that exists. One that did would leave a set behind that lacks a
# name, which can cost a copy and never a value (`_merge_taken_together`).
struct _Course
    blocks::Vector{_BlockPlace}
    scheduled::Base.RefValue{Int}
    path_groups::Int
    tested::Set{Symbol}
    tests::IdDict{MethodInstruction,Set{Symbol}}
end

# A pure field can be recomputed across an otherwise unresolved loop join
# only if every valid copy must have come from its recipe.
struct _Resolution
    graph::MethodGraph
    recomputable::Set{Symbol}
    cache_flags::Union{Nothing,Dict{Symbol,Symbol}}
    joint_only::Set{Symbol}    # fields whose second producer cannot be scheduled
    nested::Set{Symbol}        # values to read inside the branch that sets them
    follows::Function          # whether a pure field always holds what its equation gives
    # Whether a read that only some paths can answer may be answered without a
    # copy of what follows: by computing the quantity earlier, or by computing
    # again a pure field for which `follows` holds. `false` schedules with
    # copies alone, and only then can a field be marked `recomputable`.
    avoid_copies::Bool
    no_repeat::Set{Symbol}     # pure fields that are not computed again: see `_resolve_program`
    repeated::Set{Symbol}      # the fields this pass has answered a read of by computing them again
    course::_Course
    # Whether this pass has done what the pass with copies alone would not:
    # answered a read without a copy, or ended at the limit on replays, where
    # that pass raises an error. Until then the two schedule alike, step for
    # step: they differ in these places and in the mark of `_resolve_static`,
    # which a pass sets only after a read has left every block.
    parted::Base.RefValue{Bool}
end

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
    const in_loop::Bool        # stands in the body or the test of a loop, where a round runs it again
end
function _Schedule(resolution, facts::_Facts, in_loop::Bool)
    entry = copy(facts)
    _Schedule(resolution, entry.valid, entry.cases, ResolvedInstruction[], in_loop)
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
# Boolean then says which. Every early exit sets such a Boolean, so a row of
# them doubles the groups with each one. Past the limit, first put together
# the paths that no branch or loop can tell apart any more
# (`_merge_taken_together`). Then forget the Booleans in which paths with the
# same fields differ, and at last everything but what all paths agree on.
function _join_paths(resolution, a, b, join)
    valid = _join_facts(a.valid, b.valid, join)
    isnothing(a.cases) && return _Facts(valid, nothing)
    same_fields(k, c) = all(((x, y),) -> x === y, zip(k.valid, c.valid))
    cases = _merge_paths((k, c) -> k.known == c.known && same_fields(k, c), [a.cases; b.cases])
    limit = resolution.course.path_groups
    length(cases) > limit && (cases = _merge_taken_together(cases, _testable(resolution.course), valid))
    length(cases) > limit && (cases = _merge_paths(same_fields, cases))
    _Facts(valid, length(cases) > limit ? _one_case(cases, valid) : cases)
end

# One group for the paths that agree on every Boolean in `testable`, the ones
# that what is still to run can test. A branch or loop selects paths by one
# Boolean (`_given`), so each of them takes all of such a group or none of it,
# and of the group's fields the scheduler then reads only whether all selected
# paths hold a field alike. A field that the group does not hold alike gets the
# fact that the join has for it in `valid`, which is what `_given` leaves for
# these paths without the merge: `valid` has `true` or `false` only for a
# field that every path holds so. The Booleans that nothing can test any more
# are forgotten. So the schedule is the one that the paths kept apart give,
# as long as no more than the limit of groups is left; `_one_case` forgets
# more, which can cost a copy and never a value.
# The same holds of this step if `testable` should miss a name. A group never
# claims more than its paths hold: it keeps a fact only where all of them hold
# the identical one, and else takes the join's, which is `true` or `false`
# only where every path holds it so. A Boolean that was forgotten reads as
# either value wherever a path is selected. So a missing name can cost a copy,
# a flag or a refusal, and never a value.
function _merge_taken_together(cases, testable, valid)
    out = _PathCase[]
    for c in cases
        known = filter(p -> first(p) in testable, c.known)
        i = findfirst(k -> k.known == known, out)
        if isnothing(i)
            push!(out, _PathCase(known, copy(c.valid)))
            continue
        end
        group = out[i].valid
        for j in eachindex(group)
            group[j] === c.valid[j] || (group[j] = valid[j])
        end
    end
    out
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
    # A read in a loop never takes the repeat of a join: every round would
    # evaluate the field. It asks its blocks, which answer with a copy.
    again = name in s.resolution.recomputable || fact isa _ValidityJoin && !s.in_loop && name in fact.repeats
    if fact isa _ValidityJoin && flags !== nothing && !again &&
            !isnothing(graph.quantities[i].kernel)
        flag = _cache_flag!(s, name)
        # When current, even an explicitly supplied/assigned value is
        # authoritative. Demand dependencies only on the stale arm.
        stale = _Schedule(s.resolution, _Facts(s.valid, nothing), s.in_loop)
        stale.valid[i] = false
        _demand!(stale, name)
        push!(s.code, ResolvedIf(flag, ResolvedSequence(),
            ResolvedSequence(stale.code), ()))
        s.valid .= _join_facts(s.valid, stale.valid, _ValidityJoin(fact.site))
        s.valid[i] = true
        s.cases = _one_case(s.cases, s.valid)
        return
    end
    if fact isa _ValidityJoin && !again
        throw(_PathDependentRead(name, fact, false, true, s.in_loop))
    end
    # A source has no equation, and no write makes its fact `false`: it is
    # `true` from the entry on where the source has an entry value, and else
    # only where every path to this read has assigned it. So no source is read
    # on a path that has not written it. `resolve_method` rests on that for
    # the sources it is given no entry value for, which it takes as scratch.
    # A copy of fields comes here for every field without an equation that it
    # copies (`_schedule!` of `CopyFields`).
    isnothing(graph.quantities[i].kernel) && throw(ArgumentError(_unassigned_said(graph, name,
        "source $name is read before it is assigned: it has no entry value, and a path to this read does not " *
        "assign it. Give it an entry value in `valid`, or assign it on every path before the read")))
    for dep in graph.quantities[i].dependencies
        _demand!(s, dep)
    end
    push!(s.code, ResolvedCompute(name))
    flags !== nothing && haskey(flags, name) && push!(s.code, ResolvedConst(flags[name], true))
    s.valid[i] = true
    _each_case(c -> c.valid[i] = true, s)
end

# The refusal of a read of the source `name` that a path comes to without an assignment. A name that a method without
# `!` owns is no name that a caller can give in `valid`, so the author's words stand there (`MethodGraph.unassigned`),
# also for a field of the record that such a name holds. Every other source has the words `said`.
function _unassigned_said(graph, name::Symbol, said::String)
    haskey(graph.unassigned, name) && return graph.unassigned[name]
    holders = [n for n in keys(graph.unassigned) if startswith(String(name), string(n, '_'))]
    isempty(holders) ? said : graph.unassigned[argmax(n -> length(String(n)), holders)]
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
        learned = Pair{Symbol,Any}[n => value(c, i) for (i, n) in enumerate(names)]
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
    _learn!((c, i) -> _literal_bool(x.kernel, i, length(x.outputs)), s, x.outputs)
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
        throw(_PathDependentRead(x.quantity, own isa _ValidityJoin ? own : joint, true, true, s.in_loop))
    end
end

# Copy the fields that are current, and mark the others stale in the copy. A
# field that is current on some paths only is copied with its run-time flag if
# it has one. Otherwise a later read of the copy names the join to split.
function _schedule!(s, x::CopyFields, _)
    graph, flags = s.resolution.graph, s.resolution.cache_flags
    # A destination without an equation always takes a value, so the field it
    # copies is asked for. A field without an equation is asked for too,
    # whatever its destination: it has a value only where a path has given it
    # one, and the copy reads it. A field with an equation that is not current
    # is left out, and its destination is computed when it is read, as `run!`
    # does. `run!` itself reads the field only for a destination without an
    # equation. The two agree on every state that `MethodState` builds from a
    # method, which holds a value for every source.
    for (d, n) in zip(x.destinations, x.sources)
        (_is_local(graph, d) || _is_local(graph, n)) && _demand!(s, n)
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

function _join_facts(left::Vector{_ValidityFact}, right::Vector{_ValidityFact}, join)
    facts = Vector{_ValidityFact}(undef, length(left))
    for (i, (a, b)) in enumerate(zip(left, right))
        a === b ? (facts[i] = a) : (push!(join.differed, i); facts[i] = join)
    end
    facts
end

# The `i`th output of a kernel, if its equation is `true` or `false`. A pure kernel's type holds its argument
# names and its generated function, and a method has a kernel for nearly every equation. So this is one method
# for all of them, by the rule at the head of bindings.jl: `getfield` reads the kernel, and no closure holds
# its specification. `_field_id` takes a `KernelSpec` and nothing else, and the `getproperty` of a `KernelSpec`
# answers `ports` and `graph` with the fields of those names.
# `count` is the number of quantities that the call gives a value. Where the kernel has another number of results,
# several quantities take the parts of one result, as in `half, rest = divrem(k, 2)`, or one quantity has all of them
# as a tuple, and none holds a literal (as in `_literal_bools` of the checker).
Base.@nospecializeinfer function _literal_bool(@nospecialize(kernel), i::Int, count::Int)
    kernel isa PureKernel && _procedure_results(kernel) == count || return nothing
    want = getfield(kernel, :want)
    name = want isa Symbol ? want : want isa Tuple ? getfield(want, i) : want[i]
    spec = getfield(kernel, :spec)::ReactiveKernels.KernelSpec
    id = _field_id(spec, getfield(spec, :ports)[name])
    for recipe in getfield(spec, :graph).recipes
        # A tuple at the pinned ReactiveKernels. `nfields` of anything else would
        # count something other than its outputs, so anything else is refused.
        outputs = recipe.outputs::Tuple
        for k in 1:nfields(outputs)
            _field_id(spec, getfield(outputs, k)) == id || continue
            return recipe.source isa Bool ? recipe.source : nothing
        end
    end
    nothing
end
function _const_bool_recipe(graph, name)
    kernel = graph.quantities[graph.index[name]].kernel
    kernel isa PureKernel || return nothing
    spec = getfield(kernel, :spec)
    # The same field: a specification of another kind is read as before.
    recipes = (spec isa ReactiveKernels.KernelSpec ? getfield(spec, :graph) : spec.graph).recipes
    length(recipes) == 1 || return nothing
    _literal_bool(kernel, 1, 1)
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
            join.site * (known ? "/yes" : "/no"), s.in_loop)
        append!(s.code, arm.code)
        _set_facts!(s, _facts(arm))
        return
    end
    yes = _schedule_block(s.resolution, _given(s, x.condition, true), x.yes, join.site * "/yes", s.in_loop)
    no = _schedule_block(s.resolution, _given(s, x.condition, false), x.no, join.site * "/no", s.in_loop)
    # What both arms compute last is computed once, after the branch.
    after = ResolvedInstruction[]
    while !isempty(yes.code) && !isempty(no.code) && last(yes.code) isa ResolvedCompute &&
            last(yes.code) === last(no.code)
        pushfirst!(after, pop!(yes.code))
        pop!(no.code)
    end
    push!(s.code, ResolvedIf(x.condition, ResolvedSequence(yes.code), ResolvedSequence(no.code), ()))
    _set_facts!(s, _join_paths(s.resolution, yes, no, join))
    append!(s.code, after)
end

# Widen just the facts that differ at the loop head. Facts that are overwritten
# before their next demand can differ freely. Any demand that does depend on
# such a fact reaches _demand! and identifies this loop.
function _repeat_iteration(g, head, x, site, in_loop)
    entry = copy(head)
    if x.index !== nothing
        index = (g.graph.index[x.index],)
        _publish_validity!(entry.valid, g.graph, index)
        _each_case(c -> _publish_validity!(c.valid, g.graph, index), entry)
    end
    body = _schedule_block(g, entry, x.body, site * "/body", in_loop)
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
        body = _repeat_iteration(g, head, x, join.site, true)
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
    empty = _schedule_block(s.resolution, _facts(s), x.empty, join.site * "/empty", s.in_loop)
    # The first round stands apart from the loop and runs once at most.
    first = _repeat_iteration(s.resolution, _facts(s), loop, join.site * "/first", s.in_loop)
    rest = _ValidityJoin(join.site * "/rest")
    body, exit = _repeat_steady(s.resolution, _facts(first), loop, rest)
    finish = _schedule_block(s.resolution, exit, x.finish, join.site * "/finish", s.in_loop)
    push!(s.code, ResolvedPeelRepeat(loop.count, loop.index, ResolvedSequence(first.code),
        body, (), ResolvedSequence(empty.code), ResolvedSequence(finish.code), ()))
    _set_facts!(s, _join_paths(s.resolution, empty, finish, join))
end

# A While may have a distinct first iteration. Its residual loop must have a
# stable schedule: peeling again could otherwise unroll indefinitely.
struct _ResidualWhile <: MethodInstruction
    loop::While
    entered::Bool              # stands where the first round did not end the loop
end

_schedule!(s, x::_ResidualWhile, join) = _schedule!(s, x.loop, join)

# A loop that a local Boolean runs has a test that computes nothing. A round
# then starts where the loop began or where the last round ended, if the Boolean
# holds there, and the loop is left from the same two places if it does not.
# The two are kept apart: after `converged && break` the gradient is current, and
# after `step!(z) || return false` it is not, but there no other round follows.
_runs_on_flag(resolution, x::While) = isnothing(x.test) && _is_local(resolution.graph, x.condition)
function _schedule_flag_loop!(s, x::While, join)
    # Where the Boolean is known not to hold, the loop makes no round: after
    # another loop that the same Boolean ran, for one. A copy of the loop as a
    # branch found this too, but only where a later read asked for the copy.
    never = _known_bool_condition(s, x.condition) === false
    _demand!(s, x.condition)
    never && return
    head = _loop_head(_given(s, x.condition, true))
    while true
        body = _schedule_block(s.resolution, head, x.body, join.site * "/body", true)
        wider = _widen(head, _given(body, x.condition, true), join)
        if _same_facts(wider, head)
            push!(s.code, ResolvedWhile(ResolvedSequence(), x.condition, ResolvedSequence(body.code), ()))
            may_end(p) = isnothing(p.cases) || any(c -> !get(c.known, x.condition, false), p.cases)
            ends = [_given(p, x.condition, false) for p in (s, body) if may_end(p)]
            length(ends) == 2 && _forget_rounds!(s.resolution, ends...)
            _set_facts!(s, isempty(ends) ? _facts(body) : reduce((a, b) -> _join_paths(s.resolution, a, b, join), ends))
            return
        end
        head = wider
    end
end

# A loop may make no round. A pure value that was stale before it, and that a
# round makes current, counts as stale after it, so that a read there computes it.
# To know whether a round ran, the first one would have to stand before the loop,
# with a second copy of all that it calls.
function _forget_rounds!(resolution, before, after)
    paths(facts) = isnothing(facts.cases) ? [facts.valid] : [[facts.valid]; [c.valid for c in facts.cases]]
    for (i, q) in enumerate(resolution.graph.quantities)
        all(v -> v[i] === false, paths(before)) && after.valid[i] !== false && resolution.follows(q.name) || continue
        foreach(v -> v[i] = false, paths(after))
    end
end

function _schedule!(s, x::While, join)
    _runs_on_flag(s.resolution, x) && return _schedule_flag_loop!(s, x, join)
    head = _loop_head(_facts(s))
    while true
        test = if isnothing(x.test)
            _Schedule(s.resolution, head, true)
        else
            _schedule_block(s.resolution, head, x.test, join.site * "/test", true)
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

# The instructions in `x`, counted with those inside its branches and loops.
_instruction_count(::MethodInstruction) = 1
_instruction_count(x::Sequence) = sum(_instruction_count, x.instructions; init=0)
_instruction_count(x::Choose) = 1 + _instruction_count(x.yes) + _instruction_count(x.no)
_instruction_count(x::Repeat) = 1 + _instruction_count(x.body)
_instruction_count(x::While) = 1 + _instruction_count(x.body) + (isnothing(x.test) ? 0 : _instruction_count(x.test))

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

_instruction_count(x::_SplitRepeat) = sum(_instruction_count, (x.loop, x.empty, x.finish))
_instruction_count(x::_ResidualWhile) = _instruction_count(x.loop)
_each_write(f, x::_SplitRepeat) = foreach(i -> _each_write(f, i), (x.loop, x.empty, x.finish))
_each_write(f, x::_ResidualWhile) = _each_write(f, x.loop)

# The instructions in `x` whose effect depends on whether a quantity is current.
_each_observer(f, x::Union{CopyFields,Supply}) = f(x)
_each_observer(f, x::Sequence) = foreach(i -> _each_observer(f, i), x.instructions)
_each_observer(f, x::Choose) = (_each_observer(f, x.yes); _each_observer(f, x.no))
_each_observer(f, x::Repeat) = _each_observer(f, x.body)
_each_observer(f, x::While) = (isnothing(x.test) || _each_observer(f, x.test); _each_observer(f, x.body))
_each_observer(f, x::_SplitRepeat) = foreach(i -> _each_observer(f, i), (x.loop, x.empty, x.finish))
_each_observer(f, x::_ResidualWhile) = _each_observer(f, x.loop)
_each_observer(f, ::MethodInstruction) = nothing

# The two walks below meet every instruction of a method, and a method has
# instructions of a dozen types whose tuples of names have every length. So
# each walk is one method for all of them, by the rule at the head of
# bindings.jl: the instruction is `@nospecialize`, its kind is asked with
# `isa`, no closure and no tuple takes its type, and names are read by index,
# because a tuple's type holds its length. For a method of each kind with a
# `zip` of the names, Julia would compile one for each type of instruction and
# each count of names.
#
# The instructions that stand directly inside `x`, pushed onto `inner` in the
# order of the text.
Base.@nospecializeinfer function _inner!(inner::Vector{MethodInstruction}, @nospecialize(x::MethodInstruction))
    if x isa Sequence
        append!(inner, x.instructions)
    elseif x isa Choose
        push!(inner, x.yes)
        push!(inner, x.no)
    elseif x isa Repeat
        push!(inner, x.body)
    elseif x isa While
        test = x.test
        isnothing(test) || push!(inner, test)
        push!(inner, x.body)
    elseif x isa _SplitRepeat
        push!(inner, x.loop)
        push!(inner, x.empty)
        push!(inner, x.finish)
    elseif x isa _ResidualWhile
        push!(inner, x.loop)
    end
    inner
end
# The names an instruction copies between, destination first, pushed onto
# `pairs`. A path that knows the value of a source knows the destination's
# (`_learn!`).
Base.@nospecializeinfer function _copied!(pairs::Vector{Tuple{Symbol,Symbol}}, @nospecialize(x::MethodInstruction))
    if x isa Union{Publish,CopyFields}
        destinations, sources = x.destinations, x.sources
        for k in 1:min(nfields(destinations), nfields(sources))
            push!(pairs, (getfield(destinations, k)::Symbol, getfield(sources, k)::Symbol))
        end
    elseif x isa Assign
        push!(pairs, (x.destination, x.source))
    elseif x isa Supply
        push!(pairs, (x.quantity, x.second))
    end
    pairs
end

function _Course(invocation::MethodInstruction, path_groups::Int, scheduled::Base.RefValue{Int})
    tested, copies = Set{Symbol}(), Tuple{Symbol,Symbol}[]
    pending = MethodInstruction[invocation]
    while !isempty(pending)
        x = pop!(pending)
        x isa Union{Choose,While} && push!(tested, x.condition)
        _copied!(copies, x)
        _inner!(pending, x)
    end
    grew = true
    while grew
        grew = false
        for (d, n) in copies
            d in tested && n ∉ tested && (push!(tested, n); grew = true)
        end
    end
    _Course(_BlockPlace[], scheduled, path_groups, tested, IdDict{MethodInstruction,Set{Symbol}}())
end

# The Booleans that `x` can test: the condition of every branch and loop in it,
# and every source that it copies to a Boolean that is tested somewhere.
Base.@nospecializeinfer function _tests(course::_Course, @nospecialize(x::MethodInstruction))
    known = get(course.tests, x, nothing)
    isnothing(known) || return known
    found = Set{Symbol}()
    x isa Union{Choose,While} && push!(found, x.condition)
    for (d, n) in _copied!(Tuple{Symbol,Symbol}[], x)
        d in course.tested && push!(found, n)
    end
    for i in _inner!(MethodInstruction[], x)
        union!(found, _tests(course, i))
    end
    course.tests[x] = found
    found
end

# The Booleans that what is still to run can test, where the innermost block
# has just scheduled a branch or loop: what follows that in its block, and what
# follows in each block around it. Three places could test a Boolean that the
# text after the join does not name, and none of them does.
# - A later round of a loop. A loop around the join counts whole, since its
#   next round runs all of it again.
# - A block that is scheduled again. An answer to a read takes a block back to
#   an earlier join, with the paths as they were before it, and rewrites the
#   block by moving or copying instructions that already stood after that
#   join. So what a block can test from a join on does not grow.
# - What follows a waiting point. What a path knows of a Boolean ends with the
#   method: a method that is entered again after a wait starts with nothing
#   known. A program that is cut into segments was scheduled whole before,
#   and there what runs after the wait is an instruction further on.
function _testable(course::_Course)
    found = Set{Symbol}()
    for (depth, place) in enumerate(course.blocks)
        xs, pc = place.xs, place.pc
        around = depth < length(course.blocks) && xs[pc] isa Union{While,Repeat,_SplitRepeat,_ResidualWhile}
        for k in (around ? pc : pc + 1):length(xs)
            union!(found, _tests(course, xs[k]))
        end
    end
    found
end

# `name` and every quantity it is computed from.
function _inputs(graph, name)
    found, pending = Set{Symbol}(), [name]
    while !isempty(pending)
        n = pop!(pending)
        n in found && continue
        push!(found, n)
        append!(pending, graph.quantities[graph.index[n]].dependencies)
    end
    found
end

# Whether an instruction in `x` writes one of `watched`, or acts differently
# once one of them is current: a copy of fields leaves a field that is not
# current to its equation, and a second producer supplies only what is not.
function _stops(graph, x, watched)
    found = false
    _each_write(n -> found |= n in watched, x)
    _each_observer(x) do o
        found |= o isa Supply ? o.joint in watched :
            any(((d, n),) -> d in watched || (n in watched && !_is_local(graph, d)), zip(o.destinations, o.sources))
    end
    found
end

# What happens first to `name` on the paths through `x`. `:reads`: every path
# reads it before anything else. `:stops`: on some path an instruction first
# writes one of `watched` (the quantity and all it is computed from) or acts on
# whether one of them is current. `:passes`: neither. A read of a quantity
# computed from `name` does not count: it reads `name` only if it is not current.
_first_use(graph, x::Materialize, name, watched) = x.quantity === name ? :reads : :passes
_first_use(graph, x::MethodInstruction, name, watched) =
    _reads_first(graph, x, name) ? :reads : _stops(graph, x, watched) ? :stops : :passes
_reads_first(graph, x::Assign, name) = x.source === name
_reads_first(graph, x::Publish, name) = name in x.sources
_reads_first(graph, x::Transition, name) = name in x.inputs
_reads_first(graph, x::CopyFields, name) =
    any(((d, n),) -> n === name && _is_local(graph, d), zip(x.destinations, x.sources))
_reads_first(graph, x::Union{SetValue,Supply}, name) = false
function _first_use(graph, x::Sequence, name, watched)
    for i in x.instructions
        use = _first_use(graph, i, name, watched)
        use === :passes || return use
    end
    :passes
end
_either_use(a, b) = a === :stops || b === :stops ? :stops : a === :reads && b === :reads ? :reads : :passes
function _first_use(graph, x::Choose, name, watched)
    x.condition === name && return :reads
    _either_use(_first_use(graph, x.yes, name, watched), _first_use(graph, x.no, name, watched))
end
# A loop's test and the read of its condition: on entry and after every body.
function _head_use(graph, x::While, name, watched)
    use = isnothing(x.test) ? :passes : _first_use(graph, x.test, name, watched)
    use === :passes && x.condition === name ? :reads : use
end
function _first_use(graph, x::While, name, watched)
    use = _head_use(graph, x, name, watched)
    use === :passes || return use
    _first_use(graph, x.body, name, watched) === :stops ? :stops : :passes
end
function _first_use(graph, x::Repeat, name, watched)
    x.count === name && return :reads
    !isnothing(x.index) && x.index in watched && return :stops
    _first_use(graph, x.body, name, watched) === :stops ? :stops : :passes
end
function _first_use(graph, x::_SplitRepeat, name, watched)
    loop = x.loop
    loop.count === name && return :reads
    !isnothing(loop.index) && loop.index in watched && return :stops
    body = _first_use(graph, loop.body, name, watched)
    _either_use(_first_use(graph, x.empty, name, watched),
        body === :passes ? _first_use(graph, x.finish, name, watched) : body)
end
_first_use(graph, x::_ResidualWhile, name, watched) = _first_use(graph, x.loop, name, watched)

# A quantity is current on some paths out of `xs[at]` only. If every path from
# there reads it before an instruction writes what it is computed from or acts
# on whether it is current, compute it where no path gains a computation and
# nothing has to be copied: once before `xs[at]` if that instruction leaves it
# alone, else at the end of each path that lacks it. In the terms of lazy code
# motion the quantity is anticipated at the join, so the insertion is safe.
# The first place is the earliest and merges the two computations into one
# call site. The second is the latest. Only this block is examined: a read
# that follows the block does not count. Returns whether a place was found.
#
# At a loop the paths meet at its head: the way in, and the end of a round.
# From the head a path leaves the loop or runs a round and is at the head
# again. So the quantity is computed on both ways into the head, before the
# loop and at the end of a round, if every path from the head reads it first:
# what follows the loop does, and a round writes or acts on nothing before it
# reads. A loop on a condition also reads at its head, in its test. A counted
# loop has no test, and writes its index at the start of a round: a quantity
# computed from the index is not the next round's at the end of this one, and
# is left to the other answers.
#
# No path gains a computation at a loop either. The quantity is stale from an
# instruction that writes what it is computed from until the next computation,
# and every such stretch ends in one computation, here as in the method: the
# method computes at the next read, which every path has, and this computes
# at the end of the round or before the loop, which is earlier on the same
# path with nothing written between.
#
# The caller asks only for a quantity whose facts differed on the paths that
# `xs[at]` merges. Every place makes the quantity current on every path into
# the join: before an instruction that leaves it alone, at the end of both
# arms, or before a loop and at the end of its body. That settles the question
# as it stood. It can return: another answer changes what stands at this place,
# and a loop that a local Boolean runs forgets what only a round computed
# (`_forget_rounds!`). The limit on replays in `_schedule_block` is what
# guarantees that the schedule ends.
#
# The read that raised the question counts too, if `xs[pc]` made it itself
# (`direct`) and not an instruction inside it: then every path performs it,
# as the first thing `xs[pc]` does after a loop's test. It may be a read of a
# quantity computed from `name`, which the text alone does not show to read
# `name`. If that quantity is a pure field computed again where it is current,
# the method itself does not read `name` on those paths; `name` is current
# there, since a current field that follows its equation has current inputs,
# so the earlier place adds no computation to them.
function _compute_earlier!(xs, at, pc, direct, graph, name)
    isnothing(graph.quantities[graph.index[name]].kernel) && return false
    origin, read = xs[at], Materialize(name)
    watched = _inputs(graph, name)
    use(x) = _first_use(graph, x, name, watched)
    test(x) = x isa _ResidualWhile ? test(x.loop) : x isa While && !isnothing(x.test) ? x.test : Sequence()
    after = use(Sequence(xs[at+1:end]))
    after === :reads || !direct || pc == at ||
        _stops(graph, Sequence(xs[at+1:pc-1]..., test(xs[pc])), watched) || (after = :reads)
    if origin isa While
        # The paths differ at the head of the loop: on entry, and after a body.
        # From there a path leaves the loop, or runs the body and is at the
        # head again.
        head = _head_use(graph, origin, name, watched)
        head === :passes && direct && pc == at && (head = :reads)
        head === :reads || (head === :passes && after === :reads && use(origin.body) !== :stops) || return false
        # A test can write what the quantity is computed from after reading it.
        _stops(graph, Sequence(test(origin), origin.body), watched) &&
            (xs[at] = While(origin.condition, Sequence(origin.body, read), origin.test))
        insert!(xs, at, read)
    elseif after !== :reads
        return false
    elseif !_stops(graph, origin, watched)
        insert!(xs, at, read)
    elseif origin isa Choose
        xs[at] = Choose(origin.condition, Sequence(origin.yes, read), Sequence(origin.no, read))
    elseif origin isa Repeat && (isnothing(origin.index) || origin.index ∉ watched) && use(origin.body) !== :stops
        # A counted loop whose rounds write what the quantity is computed from,
        # each after it has read the quantity if it reads or writes at all. What
        # follows the loop reads it first (`after`). The read at the end of a
        # round computes only where the round has made the quantity stale, and
        # a branch in the round that leaves it current on one arm is answered in
        # the round's own block.
        xs[at] = Repeat(origin.count, Sequence(origin.body, read), origin.index)
        insert!(xs, at, read)
    else
        return false
    end
    true
end

# Start with one shared continuation. A read of a fact that differs between
# paths is first answered by computing the quantity earlier. Where that would
# add a computation to some path, a pure field that always holds what its
# equation gives is computed again at the read, if the read follows the branch
# or loop and stands in no loop itself: that is one evaluation more at most
# for each branch that reads it in one arm, each time the method runs. In a
# loop it would be one for every round. So
# there, and for any other quantity, pull just the prefix through the reading
# instruction into both arms, or set the first round of a loop apart: without
# a run-time flag only a copy can tell the paths apart, and a flag at each
# read was tried and gave more call sites than the copies (commit a66a747e).
# Replay is purely symbolic: no binding has been called.
#
# The read can name a quantity that did not differ at the join: a copy of
# fields gives its destination the fact of its source. Computing the
# destination earlier would leave that question open and be asked again
# without end, so only the other answers apply to it.
#
# Each answer settles its question as it stood, and a copy leaves less of the
# block to schedule. An answer can open an earlier question again: what stands
# at or after an instruction that changed is asked anew. So this is no proof
# that the replays end. Their number is limited, far above what a schedule
# needs, and that limit is what guarantees the end. In the pass that avoids
# copies the limit is a refusal like any other, so the pass with copies alone
# still schedules the method; there it is an error that asks for a report.
#
# While a block is scheduled, the course holds its instructions and its place
# (`_testable` reads them), and every block counts as one in `course.scheduled`.
function _schedule_block(resolution, facts::_Facts, instruction, site, in_loop::Bool)
    course = resolution.course
    place = _BlockPlace(_flatten_sequence!(MethodInstruction[], instruction), 1)
    push!(course.blocks, place)
    course.scheduled[] += 1
    try
        _schedule_placed(resolution, facts, instruction, place, site, in_loop)
    finally
        pop!(course.blocks)
    end
end
function _schedule_placed(resolution, facts::_Facts, instruction, place::_BlockPlace, site, in_loop::Bool)
    xs = place.xs
    s = _Schedule(resolution, facts, in_loop)
    checkpoints = IdDict{_ValidityJoin,_JoinCheckpoint}()
    repeats = Dict{Int,Vector{Symbol}}()     # by the place of the branch or loop: the fields to compute again after it
    replays, limit = 0, (1 + length(resolution.graph.quantities)) * (8 + _instruction_count(instruction))
    pc = 1
    while pc <= length(xs)
        x = xs[pc]
        place.pc = pc
        join = if x isa Union{Choose,While,Repeat,_SplitRepeat,_ResidualWhile}
            _ValidityJoin("$site/$pc $(_control_name(x))", BitSet(), get(repeats, pc, _NO_REPEATS))
        end
        if x isa Union{Choose,While,Repeat,_SplitRepeat} ||
                x isa _ResidualWhile && !x.entered && _runs_on_flag(resolution, x.loop)
            checkpoints[join] = _JoinCheckpoint(pc, length(s.code), copy(_facts(s)))
        end
        try
            _schedule!(s, x, join)
            pc += 1
        catch err
            err isa _PathDependentRead || rethrow()
            haskey(checkpoints, err.join) || throw(_PathDependentRead(err.quantity, err.join, err.supply, false, err.in_loop))
            mark = checkpoints[err.join]
            origin = xs[mark.pc]
            avoid = resolution.avoid_copies && !err.supply
            if (replays += 1) > limit
                # With the rules that avoid copies this ends the pass in a
                # refusal, and the pass with copies alone schedules the method.
                # No enclosing block holds this join, so none answers the read.
                if resolution.avoid_copies
                    resolution.parted[] = true
                    throw(_PathDependentRead(err.quantity, err.join, false, false, err.in_loop))
                end
                error("resolve_method: the schedule of $site did not settle in $limit attempts. The last read it " *
                    "could not place is of $(err.quantity), current on some paths only after $(err.join.site). " *
                    "This is a defect of the scheduler: please report the method.")
            end
            moved = true
            if avoid && resolution.graph.index[err.quantity] in err.join.differed &&
                    _compute_earlier!(xs, mark.pc, pc, err.direct, resolution.graph, err.quantity)
                resolution.parted[] = true
            elseif origin isa _ResidualWhile
                # The first round may have ended the loop, and leave a field
                # current that the later rounds make stale. This copies nothing.
                xs[mark.pc] = Choose(origin.loop.condition, Sequence(_ResidualWhile(origin.loop, true)), Sequence())
            elseif avoid && !err.in_loop && pc > mark.pc && err.quantity ∉ resolution.no_repeat &&
                    resolution.follows(err.quantity)
                # A pure field that always holds what its equation gives is
                # computed again by the reads after this branch or loop, on the
                # paths too that hold it current. The read stands in no loop, so
                # that is one evaluation at most each time the method runs. A
                # read in a loop is not answered this way, whether the loop holds
                # the branch or follows it: every round would evaluate the field,
                # and a round that does not read it would leave the question open
                # for the next, which ends in 0.1.91's mark for the whole method.
                # There a copy of what follows the join, or the first round set
                # apart, costs no evaluation.
                push!(get!(() -> Symbol[], repeats, mark.pc), err.quantity)
                push!(resolution.repeated, err.quantity)
                resolution.parted[] = true
                moved = false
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
                first_and_rest = Sequence(origin.body, _ResidualWhile(origin, false))
                test = isnothing(origin.test) ? Sequence() : origin.test
                steps = _flatten_sequence!(MethodInstruction[], Sequence(test, Materialize(origin.condition),
                    Choose(origin.condition, first_and_rest, Sequence())))
                splice!(xs, mark.pc, steps)
            end
            filter!(p -> p.second.pc < mark.pc, checkpoints)
            # What stands at or after an instruction that changed is asked again.
            moved && filter!(p -> p.first < mark.pc, repeats)
            resize!(s.code, mark.code_length)
            _set_facts!(s, mark.facts)
            pc = mark.pc
        end
    end
    _compute_in_loop_tests!(s.code)
    s
end

# What the instructions ahead of a loop and its body both compute last is
# computed once, at the start of the loop's test, where the two ways into the
# test meet. Computing a quantity earlier places it ahead of a loop and at the
# end of its body, which is the earliest place; this moves it to the latest,
# and leaves one call site of two. The test starts in the state both
# computations ran in, so the values and the calls on every path are the same.
#
# A test that computes nothing stays empty, and the two computations stay where
# they are. The JAX emitter gives such a loop a form that copies no shared data
# for each chain, and a call in a loop's test is where a segment cannot be cut.
function _compute_in_loop_tests!(code)
    k = 2
    while k <= length(code)
        loop = code[k]
        if loop isa ResolvedWhile && !isempty(loop.test.instructions)
            test, body = copy(loop.test.instructions), copy(loop.body.instructions)
            moved = 0
            while k - moved > 1 && !isempty(body) && code[k - moved - 1] isa ResolvedCompute &&
                    code[k - moved - 1] === last(body)
                pushfirst!(test, pop!(body))
                moved += 1
            end
            if moved > 0
                code[k] = ResolvedWhile(ResolvedSequence(test), loop.condition, ResolvedSequence(body), loop.carried)
                deleteat!(code, (k - moved):(k - 1))
                k -= moved
            end
        end
        k += 1
    end
    code
end

# Whether every current value of `name` comes from its equation. A copy from a
# field with the same equation does too, if the two equations read the same
# quantities after the copy: an input that both share and the copy leaves
# alone, or an input that the same instruction copies from the source's input.
# A shared input that the instruction makes stale is neither: the copied value
# was computed from what it held before. A copy makes stale what it overwrites
# and everything computed from that, at any depth, as `run!` does.
function _follows_equation(graph, invocation, supplied, name)
    pending, seen = [name], Set{Symbol}()
    copies, written = CopyFields[], Set{Symbol}()
    _each_observer(x -> x isa CopyFields && push!(copies, x), invocation)
    _each_write(n -> push!(written, n), invocation)
    while !isempty(pending)
        n = pop!(pending)
        n in seen && continue
        push!(seen, n)
        (n in supplied || n in written) && return false
        for copy in copies, (d, from) in zip(copy.destinations, copy.sources)
            d === n || continue
            left = _uncopied_inputs(graph, copy, d, from)
            (isnothing(left) || !isempty(left)) && return false
            push!(pending, from)
        end
    end
    true
end

# The inputs of the equation of `d` that hold, after `copy` gave `d` the value
# of `from`, something else than that value was computed from: each with the
# input of `from` in its place. `nothing` if the two fields have other equations.
# `copy` is a `CopyFields` of a method or the `copy` of a scheduled program
# (`_step_copy`), which the strict check reads with the same rule.
function _uncopied_inputs(graph::MethodGraph, copy, d, from)
    q, source = graph.quantities[graph.index[d]], graph.quantities[graph.index[from]]
    source.kernel === q.kernel || return nothing
    pairs = zip(copy.destinations, copy.sources)
    [a => b for (a, b) in zip(q.dependencies, source.dependencies)
        if !((a === b && isempty(_overwritten_inputs(graph, copy, a))) || (a, b) in pairs)]
end
# The destinations of `copy` that `name` is or is computed from: the copy makes
# `name` stale by writing any of them.
_overwritten_inputs(graph, copy, name) = (inputs = _inputs(graph, name); Symbol[d for d in copy.destinations if d in inputs])

# Only on refusal, use the binding or the equations in the kernel's own
# names. Neither a result port nor a slot identifies a local in the update.
_read_producer(k::BlackBoxKernel) = "the binding `$(getfield(k, :name))`"
_read_producer(k::MappedKernel) = _read_producer(getfield(k, :kernel))
_read_producer(k) = "the computation"
Base.@nospecializeinfer function _read_producer(@nospecialize(k::PureKernel))
    recipes = _pure_recipes(k)
    (isnothing(recipes) || isempty(recipes)) && return "the pure kernel"
    length(recipes) == 1 && only(recipes).kind === :ordinary && return "the equation `$(_recipe_text(only(recipes)))`"
    want = getfield(k, :want)
    results = want isa Tuple ? "(" * join(want, ", ") * ")" : string(want)
    count = length(recipes) == 1 ? "1 equation" : "$(length(recipes)) equations"
    "the kernel returning `$results` ($count)"
end

# A field of a joint call is a read of the call's result. The equation
# x[i] is the compiler's way of extracting it, not the author's calculation.
function _read_result(graph, q::Quantity)
    part = _part_index(q.kernel)
    if !isnothing(part) && length(q.dependencies) == 1
        joint = graph.quantities[graph.index[only(q.dependencies)]]
        producer = isnothing(joint.kernel) ? "the supplied tuple" : _read_producer(joint.kernel)
        return "result $part of $producer"
    end
    "the result of $(_read_producer(q.kernel))"
end

# The refusal of a read that only some paths can answer. If the quantity is a
# pure field that gets its value in a copy of fields that leaves its inputs
# behind, that copy is the cause, and the message says so and what to change.
# A black box is never called again where its result may be current, whatever
# a copy brings with it, so for one the message is the plain one.
function _path_dependent_error(graph, invocation, read::_PathDependentRead, cache_mode)
    name = read.quantity
    q = graph.quantities[graph.index[name]]
    kernel = q.kernel
    site = read.join.site
    # A source has no equation. Keep the builder's sentence for an unassigned local.
    isnothing(kernel) && return ArgumentError(_unassigned_said(graph, name,
        "Only some paths at $site assign this value before it is read. Give it an entry value in `valid`, " *
        "or assign it on every path to the read. In the compiled method source $name has no entry value."))
    text = "Whether $(_read_result(graph, q)) is current depends on the incoming path at $site."
    plain = "$text In the compiled method this quantity is `$name`."
    kernel isa PureKernel || return ArgumentError(plain)
    cause = nothing
    _each_observer(invocation) do copy
        copy isa CopyFields && isnothing(cause) || return
        for (d, from) in zip(copy.destinations, copy.sources)
            d === name || continue
            left = _uncopied_inputs(graph, copy, d, from)
            (isnothing(left) || !isempty(left)) && (cause = (; from, left, copy))
        end
    end
    isnothing(cause) && return ArgumentError(plain)
    text *= " In the compiled method, "
    flags = cache_mode === :auto ? "" : ", or pass `cache_mode=:auto`, which keeps a flag at run time for whether `$name` is current"
    if isnothing(cause.left)
        # Two fields have one equation where both have the same `PureKernel`
        # (`_uncopied_inputs`), and each call of `PureKernel` makes another. The
        # field that is copied may also have a black box or no kernel at all.
        return ArgumentError(text * "`$name` takes the value of `$(cause.from)` in a copy of " *
            "fields, and the two fields do not have the same `PureKernel`, so `$name` cannot be computed again on the " *
            "paths where it is not current. Two `PureKernel`s made from one specification count as two equations. " *
            "Give `$name` and `$(cause.from)` the same `PureKernel` if they have one equation" * flags * ".")
    end
    # A shared input: the copy writes it, or writes what it is computed from.
    function shared(a)
        over = _overwritten_inputs(graph, cause.copy, a)
        a in over ? "`$a`, which the same copy overwrites" :
            "`$a`, which the same copy makes stale by overwriting " * join(("`$x`" for x in over), ", ")
    end
    apart(a) = join(("write `$x` in an instruction of its own" for x in _overwritten_inputs(graph, cause.copy, a)), ", ")
    inputs = join((a === b ? shared(a) : "`$a`, where `$(cause.from)` reads `$b`" for (a, b) in cause.left), "; ")
    remedy = join(unique!([a === b ? apart(a) : "copy `$a` from `$b` in the same instruction" for (a, b) in cause.left]), ", ")
    ArgumentError(text * "`$name` takes the value of `$(cause.from)` in a copy of fields " *
        "that does not copy what the equation of `$name` reads ($inputs), so `$name` cannot be computed again on the " *
        "paths where it is not current. Either " * remedy * flags * ".")
end

function _resolve_cached_invocation(resolution, invocation, facts, supplied)
    dynamic = _Resolution(resolution.graph, resolution.recomputable, Dict{Symbol,Symbol}(), resolution.joint_only,
        resolution.nested, resolution.follows, resolution.avoid_copies, resolution.no_repeat, Set{Symbol}(),
        resolution.course, Ref(false))
    # Discover every needed flag in one pass. Replay so writes that precede a
    # flag's discovery also maintain it. A copied field takes its flag from the
    # original, which can need another pass. No pass runs kernels; no
    # whole-program retry per cache or enumeration of cache combinations.
    _schedule_block(dynamic, facts, invocation, "method", false)
    local schedule
    while true
        count = length(dynamic.cache_flags)
        schedule = _schedule_block(dynamic, facts, invocation, "method", false)
        length(dynamic.cache_flags) == count && break
    end
    flags = sort!(collect(dynamic.cache_flags); by=p -> dynamic.graph.index[first(p)])
    prepend!(schedule.code, [ResolvedConst(flag, name in supplied) for (name, flag) in flags])
    schedule, Tuple(flags)
end

# The schedule without run-time flags, or the read that it cannot place.
# `met` is a read that a schedule of this method has met already: this pass
# then begins with its answer to that read, and does not make the schedule
# that would meet it again.
function _resolve_static(resolution, invocation, facts, met=nothing)
    while true
        unplaced, met = met, nothing
        if isnothing(unplaced)
            try
                return _schedule_block(resolution, facts, invocation, "method", false)
            catch err
                err isa _PathDependentRead || rethrow()
                unplaced = err
            end
        end
        n = unplaced.quantity
        # Try the ordinary exact schedule first. A remaining loop join can
        # still materialize pure arithmetic on demand. Each dependency goes
        # through the same validity check, preserving opaque call counts.
        # That is 0.1.91's rule, and it marks the field for the whole
        # method: every read that finds it current on some paths only then
        # computes it, in a loop in every round. The rules that avoid copies
        # leave more such reads than copies do, so the mark would cost more
        # with them. It is kept for the pass with copies alone: a method
        # that needs it is scheduled as 0.1.91 schedules it.
        if unplaced.supply
            push!(resolution.joint_only, n)
        elseif !resolution.avoid_copies && n ∉ resolution.recomputable && resolution.follows(n)
            push!(resolution.recomputable, n)
        else
            return unplaced
        end
    end
end

# How `_resolve_program` asks for a schedule: the pure fields that are not
# computed again where they are current, whether to schedule with copies alone
# from the start, as the second pass does, and the most groups of paths that
# `_join_paths` keeps apart. `blocks` counts the blocks scheduled, over every
# pass, trial and round: a measure of the scheduler's work that is the same on
# every machine.
struct _Scheduling
    no_repeat::Set{Symbol}
    copies_alone::Bool
    path_groups::Int
    blocks::Base.RefValue{Int}
end
_Scheduling(no_repeat=Set{Symbol}(), copies_alone=false; path_groups=16) =
    _Scheduling(no_repeat, copies_alone, path_groups, Ref(0))

# The schedule, the run-time flags it needs, the fields it computes again on
# purpose (none in a schedule with copies alone or with flags), and whether it
# was made with copies alone.
function _resolve_invocation(graph, invocation, facts, supplied, cache_mode, nested=Set{Symbol}(), how=_Scheduling())
    # The pure fields that may be computed again where they are current: those
    # whose value is always the one their equation gives.
    known = Dict{Symbol,Bool}()
    follows(n) = get!(known, n) do
        graph.quantities[graph.index[n]].kernel isa PureKernel && _follows_equation(graph, invocation, supplied, n)
    end
    course = _Course(invocation, how.path_groups, how.blocks)
    pass(avoid) = _Resolution(graph, Set{Symbol}(), nothing, Set{Symbol}(), nested, follows, avoid, how.no_repeat,
        Set{Symbol}(), course, Ref(false))
    resolution = pass(!how.copies_alone)
    found = _resolve_static(resolution, invocation, facts)
    if found isa _PathDependentRead && resolution.avoid_copies
        # A join inside a branch whose condition is known is out of reach of
        # the block that reads after it, and the rules that avoid copies can
        # leave a read there that copies alone would not. A loop that no split
        # reaches leaves one too. Schedule with copies alone, and with the mark
        # of `_resolve_static`, before giving up: no method is refused that
        # 0.1.91 can schedule, and none evaluates more in a loop than there.
        #
        # A first pass that has not parted from the pass with copies alone has
        # made that pass's first schedule, to the read that ended it. Then the
        # pass with copies alone does not make it again: it takes what the
        # first pass learned and begins at that read, where it sets its mark
        # and schedules anew, or ends as well. The program is the one that
        # copies alone from the start give, for one schedule less.
        tried, resolution = resolution, pass(false)
        if tried.parted[]
            found = _resolve_static(resolution, invocation, facts)
        else
            union!(resolution.joint_only, tried.joint_only)
            found = _resolve_static(resolution, invocation, facts, found)
        end
    end
    found isa _PathDependentRead || return found, (), resolution.repeated, !resolution.avoid_copies
    if cache_mode === :auto && !isnothing(graph.quantities[graph.index[found.quantity]].kernel)
        try
            return _resolve_cached_invocation(resolution, invocation, facts, supplied)..., Set{Symbol}(), true
        catch remaining
            remaining isa _PathDependentRead || rethrow()
            throw(_path_dependent_error(graph, invocation, remaining, cache_mode))
        end
    end
    throw(_path_dependent_error(graph, invocation, found, cache_mode))
end

# A schedule without run-time flags that is kept for a later resolve of its
# method: its instructions as `_resolve_invocation` made them, the fields it
# computes again on purpose, and whether it was made with copies alone. Whoever
# reads a kept schedule changes none of the three.
#
# It is kept by the one caller that schedules a method to learn its inputs
# (`_nuts_entry_schedule`, nuts_state.jl). That schedule is given every source
# as an entry value, and the list is what it reads before it writes. So it is a
# schedule for the list too: it was made by the scheduler's rules, and of the
# entry values it was given it reads those of the list and no other. A resolve
# with that list takes it (`_kept_schedule`) and makes none of its own.
#
# A schedule made for the list alone starts from other facts: a source outside
# the list is not current there until a path assigns it. The scheduler then
# goes more rounds over a loop that assigns such a source, and keeps apart
# paths that differ in one. Its instructions are the same as long as that does
# not carry it past the limit of path groups, where it would take a copy more.
# `test/resolve_method.jl` holds the two to the same program for five NUTS
# forms.
struct _KeptSchedule
    code::Vector{ResolvedInstruction}
    repeated::Set{Symbol}
    copies_alone::Bool
end

# The storage graph and body of a schedule, with a placeholder for each value
# that a branch or loop carries before the value exists.
function _resolve_storage(graph, invocation, facts, valid, outputs, cache_mode, arrays, nested=Set{Symbol}(), how=_Scheduling())
    schedule, flags, repeated, copies_alone = _resolve_invocation(graph, invocation, facts, Set(valid), cache_mode, nested, how)
    _stored(graph, facts, schedule.code, flags, repeated, copies_alone, valid, outputs, arrays)
end
# The same for a schedule in hand and the inputs `valid`. `code` is read and
# not changed: the body that comes back holds it, or a copy with placeholders.
function _stored(graph, facts, code, pairs, repeated, copies_alone, valid, outputs, arrays)
    flags, guarded = map(last, pairs), map(first, pairs)
    body = ResolvedSequence(code)
    storage = _resolved_storage_graph(ResolvedMethod(graph, valid, outputs, body, flags, guarded))
    fixed = Symbol[]
    if !isempty(flags) || !isnothing(facts.cases)
        # The value's cache is stale there, or the method does not return on
        # that path. Placeholders are never observable reads.
        flows = IdDict{ResolvedInstruction,_ValueFlow}()
        flow = _flow!(flows, storage, body)
        carried = _ordered_values(storage, setdiff(_live_in(flow, Set(outputs)), valid))
        body, fixed = _reserve_layouts(flows, body, carried, valid, arrays, graph.declared)
    end
    (; storage, body, flags, guarded, fixed, repeated, copies_alone, code)
end

# Prefer the same copy as before when its layout agrees. For a graph without
# declarations, an explicit copy is the only evidence. Equal lengths at one
# example never justify using an unrelated value as a reserve.
function _reserve_layouts(flows, body, names, valid, arrays, declared)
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
        layout = get(declared, n, nothing)
        described = layout isa Union{_AxesLayout,Tuple,NamedTuple,_CholeskyLayout}
        if !described && n ∉ arrays
            push!(entry, ResolvedPlaceholder(n))
            continue
        end
        proven = _proven_layout(layout)
        matches(m) = proven && layout === get(declared, m, nothing)
        function place(like)
            k = findfirst(like, valid)
            if !isnothing(k)
                push!(entry, ResolvedPlaceholder(n, valid[k]))
                return true
            end
            for (i, node) in pairs(body.instructions)
                flow = flows[node]
                (n in flow.uses || n in flow.writes) && break
                available = filter(like, flow.defines)
                isempty(available) && continue
                push!(after[i], ResolvedPlaceholder(n, minimum(available)))
                return true
            end
            false
        end
        # A copy available before the first use or write rules out a nesting
        # trial, even if its axes are unknown. Otherwise a row of solves can
        # retry the entire schedule for every local copy of the momentum.
        # Only a matching layout lets the reserve actually use that copy.
        copies, copied = group(n), Ref(false)
        function matching_copy(m)
            m in copies || return false
            copied[] = true
            isnothing(layout) || matches(m)
        end
        place(matching_copy) && continue
        # With no copy in reach, try to avoid the reserve even when its
        # size is known (a metric Jacobian is cubic).
        n in arrays && !copied[] && push!(fixed, n)
        proven && place(matches) && continue
        if described && all(in(valid), _axis_inputs(layout))
            push!(entry, ResolvedPlaceholder(n, nothing, layout))
        else
            push!(entry, ResolvedPlaceholder(n))
        end
    end
    instructions = copy(entry)
    for (node, more) in zip(body.instructions, after)
        push!(instructions, node)
        append!(instructions, more)
    end
    ResolvedSequence(instructions), fixed
end

# Try to read an array inside the branch that sets it. This can avoid
# reserving it at all, including where its axes are unresolved.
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

# Whether a loop of the method can be left early: one whose test takes steps of
# its own, or one that a local Boolean runs.
_leaves_early(graph, ::MethodInstruction) = false
_leaves_early(graph, x::Sequence) = any(i -> _leaves_early(graph, i), x.instructions)
_leaves_early(graph, x::Choose) = _leaves_early(graph, x.yes) || _leaves_early(graph, x.no)
_leaves_early(graph, x::Repeat) = _leaves_early(graph, x.body)
_leaves_early(graph, x::While) = !isnothing(x.test) || _is_local(graph, x.condition) || _leaves_early(graph, x.body)

"""
    resolve_method(method::MethodSpec; valid, outputs, locals=(), cache_mode=:static) -> ResolvedMethod

Schedule one invocation for the ordered tuple of exact stored entry values
`valid`, followed by reads of `outputs` in order. A supplied derived value is
authoritative until invalidated. No kernel runs during resolution. Pass the
corresponding values to [`run_resolved`](@ref).

A source that is not in `valid` has no entry value: it is the method's scratch,
and the program is not given it. That is right where the method assigns it
before every read. Where some path reads it before that path has assigned it,
the resolve refuses with an `ArgumentError` that names the source; give it an
entry value in `valid` then. An output is read at the end of every path. A
loop whose number of rounds the scheduler does not know counts as one that
can make none, so a source that only such a loop assigns and that is read
after the loop needs an entry value.

`locals` may name sources without an entry value. Each name is checked to be
one, and the program is the same with the list and without it. Before 0.1.94
every source without an entry value had to stand there, and a resolve without
one of them raised `missing source quantity`.

One kind of source needs an entry value although the method may write it
first: an entry whose size or type decided a branch when the method was built,
or a number that has a range, as the depth limit of NUTS.
The program tests that on the value it is given, so the resolve still raises
`missing source quantity` where such an entry is neither in `valid` nor in
`locals`.

On every path that returns, the program calls each black-box kernel with the
arguments, and as often, as [`run!`](@ref) does on the method. The order of
the calls can differ: a quantity that every path reads is computed before the
branch or loop after which only some paths have it, or at the end of the paths
that lack it. At a counted loop whose rounds read the quantity before they
write what it is computed from, and after which every path of the same block
reads it, that is before the loop and at the end of a round. The block is the
arm of a branch, the body of a loop or the whole method, and the outputs count
as read at the method's end. On a path that ends in an error, a kernel can
therefore have been called that `run!` had not reached. A count below zero is
such a path: the loop refuses it where it is reached, and a quantity that was
not current on the way in has been computed before the loop by then. Only the
computation of a quantity from its equation moves, the equation of a black box
like any other. Statements are called in the order of the method, so a kernel
whose effect depends on the order of calls belongs in a statement, and so does
every kernel it must be ordered against. A quantity is computed before a
counted loop and at the end of a round by the scheduler's pass that avoids
copies, and by no other. A method that this pass cannot schedule is scheduled
with copies alone, and there the first round of such a loop stands apart from
the later ones, as a second copy of the round.

Where there is no such place, a pure field is computed again at a read that
not every path performs, if that read stands in no loop. After the branch
that leaves the field current on some paths only, that is one evaluation more
at most for each branch that reads it in one arm, each time the program runs,
with the same value: three branches that each read the field in one arm
evaluate it three times at most where the method evaluates it once.
[`program_notes`](@ref) lists these computations with their places. To avoid
them, read the field before the branch that leaves it current on some paths
only. Only a field that always holds what its equation gives is computed
again, never a black box, and never where every path arrives with the field.
[`check_program`](@ref) with `strict=true` accepts that computation and
reports every other repeated one. Where it reports one that the scheduler
made on purpose, the scheduler takes it back for that field in the whole
method, and a copy answers the field's reads as in 0.1.91. If the method
cannot be scheduled without it, the program is returned as it is: this is the
one case in which the scheduler returns a program whose strict check reports
a computation made on purpose, and `program_notes` lists it.

Everything else is scheduled by a copy, as before: what follows a branch
stands in both of its arms where a black box, an assigned field or a read
inside a loop is concerned, and the first round of a loop stands apart from
the rounds after it. Two rules of 0.1.91 still compute a pure field again
inside a loop. After a loop on a Boolean that may make no round, a field that
only a round computes is computed at the next read, also where a round ran.
And a method with a loop that no copy sets apart is scheduled entirely as
0.1.91 schedules it, which computes a pure field again at every read that
finds it current on some paths only. Copies multiply along a row of branches,
and `program_notes(program; method)` says when a program has many times the
instructions of its method.

A read that only some paths can answer, and that no copy can set apart, raises
an `ArgumentError` naming the quantity and the place in the default `:static`
mode. If the quantity is a pure field that takes its value in a copy of
fields, and the copy leaves behind what its equation reads or makes it stale,
the message names that copy and two ways out: what to change in the method,
or `cache_mode=:auto`.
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
    # A branch that the build decided by a size or a type of an entry is right
    # only for a value that decides it the same way, and every way of running
    # the program tests that on the value it is given (`_entry_index`). So such
    # an entry is an input, also where the method writes it before it reads it.
    for name in _condition_entries(graph)
        haskey(graph.index, name) || continue
        isnothing(graph.quantities[graph.index[name]].kernel) && name ∉ supplied && name ∉ locals &&
            throw(ArgumentError("missing source quantity $name: $(_entry_reason(graph.conditions, name)), " *
                "so the program takes $name as an input. Give it an entry value in `valid`"))
    end
    # Every other source with no entry value is the method's scratch, listed
    # in `locals` or not. The schedule refuses it by name where some path reads
    # it before that path has assigned it (`_demand!`, `_path_dependent_error`).
    #
    # Where `valid` is the list that was read off a schedule of this method
    # for these outputs, that schedule is the first one (`_KeptSchedule`).
    _resolve_program(method, valid, outputs, cache_mode, arrays, _Scheduling(), _kept_schedule(method, valid, outputs))
end

# The entries that a condition of the build names (`MethodGraph.conditions`):
# those whose values the code of its test reads. One of room is tested where a
# program has its two entries anyway (`_conditions_at_entry`).
function _condition_entries(graph::MethodGraph)
    names = Symbol[]
    foreach(c -> c isa _EntryRoom || _entry_expr(c, name -> (push!(names, name); name)), graph.conditions)
    unique!(names)
end

# The schedule with the steps whose results nothing uses, and its storage.
# `kept` is a schedule of this method for these outputs that reads no entry
# value outside `valid` (`_KeptSchedule`): it is taken in place of a first
# schedule, with the storage and the placeholders of `valid`. A schedule for
# nested reads is made anew, from the facts of `valid`.
function _resolve_schedule(method, valid, outputs, cache_mode=:static, arrays=(), how=_Scheduling(), kept=nothing)
    graph = method.graph
    valid_at_entry = _ValidityFact[q.name in valid for q in graph.quantities]
    facts = _Facts(valid_at_entry, _leaves_early(graph, method.body) || _copies_records(method.body) ?
        [_PathCase(Dict{Symbol,Bool}(), copy(valid_at_entry))] : nothing)
    invocation = Sequence(method.body, Materialize.(outputs)...)
    found = if isnothing(kept)
        _resolve_storage(graph, invocation, facts, valid, outputs, cache_mode, arrays, Set{Symbol}(), how)
    else
        _stored(graph, facts, kept.code, (), kept.repeated, kept.copies_alone, valid, outputs, arrays)
    end
    isempty(found.flags) || return found
    _nest_reads(found) do nested
        _resolve_storage(graph, invocation, facts, valid, outputs, :static, arrays, nested, how)
    end
end

# The scheduled program. A pure field is computed again on purpose only where
# some path arrives without it. The scheduler joins the facts of all paths at
# a branch, so it can grant a repeat that no path needs: two branches on one
# Boolean, the first computing a field and the second reading it. The strict
# check follows the Booleans and reports such an instruction, and one that the
# pass over loop tests moved into a loop. Each field it reports gets no repeat
# in a schedule made anew, where a copy answers the read as in 0.1.91. So the
# scheduler makes no program that its own strict check calls a fault for a
# computation made on purpose, with one exception. The repeat is taken back
# for the field and not for the place, so the schedule made anew can lack an
# answer at another read of that field, which only a repeat can give, and be
# refused. Then the program in hand is returned: it is correct, and one
# evaluation that no path needs is better than the refusal of a method that
# has a program. Where the check cannot follow the program to the end (its
# limit of path groups, or a kernel or step it does not know) the program
# stays as it is too. `program_notes` says so in both cases.
#
# `kept` is a schedule to take in place of the first one (`_resolve_schedule`).
# Where a repeat is taken back, the schedule is made anew like any other.
function _resolve_program(method, valid, outputs, cache_mode, arrays, how=_Scheduling(), kept=nothing)
    how = _Scheduling(copy(how.no_repeat), how.copies_alone, how.path_groups, how.blocks)
    held = nothing
    while true
        found = try
            _resolve_schedule(method, valid, outputs, cache_mode, arrays, how, kept)
        catch err
            # A refusal, or the limit on replays, of a schedule made anew.
            isnothing(held) || !(err isa Union{ArgumentError,ErrorException}) ? rethrow() : return held
        end
        kept = nothing
        body = _resolve_liveness(found.storage, found.body, outputs)
        program = ResolvedMethod(method.graph, valid, outputs, body, found.flags, found.guarded)
        unneeded = isempty(found.repeated) ? Symbol[] : setdiff!(_unneeded_repeats(program, found.repeated), how.no_repeat)
        isempty(unneeded) && return program
        held = program
        union!(how.no_repeat, unneeded)
    end
end

# The inputs that a method reads before it writes them, on some path. A step
# whose result nothing uses counts: its inputs must exist where it is scheduled.
function _entry_reads(method, valid, outputs)
    found = _resolve_schedule(method, valid, outputs)
    _flow!(IdDict{ResolvedInstruction,_ValueFlow}(), found.storage, found.body).uses
end
