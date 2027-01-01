# The checker of a scheduled program. It follows every path through the
# program and keeps, for each group of paths, which quantities are current
# there. It uses the rules of `MethodState` (state.jl): a write makes every
# quantity that depends on the written one stale, and computing a quantity from
# its equation makes that quantity current.
#
# A branch on a Boolean whose value a path has fixed takes only that arm, so a
# value set on the way out of a loop and read after a test of the same flag is
# seen to be there. The scheduler relies on the same facts (`_PathCase` in
# resolve_method.jl); the checker reaches them from the scheduled program alone.
#
# Where paths meet, those that agree on everything that can still be observed
# are followed as one. A Boolean's fixed value can be observed while a branch
# or a loop can test it before it is written again, and whether a quantity is
# current while an instruction can ask that before a write or a computation
# settles it. A pass over the program from its end finds both for every place
# where paths meet (`_observed_before!`), before the paths are followed. It also
# finds the cache flags whose quantity can still be read where they are tested. In a
# round of a sampler every condition is computed before it is tested, so most
# of what the paths differ in is settled anew before anything asks for it.

const _CheckProblem = NamedTuple{(:rule, :quantity, :at, :instruction, :message),
    Tuple{Symbol,Union{Nothing,Symbol},String,String,String}}

"""
    ProgramCheckError

What [`check_program`](@ref) raises. `problems` holds one entry for each fault:
`(; rule, quantity, at, instruction, message)`, where `rule` names the check,
`quantity` the quantity at fault under its name in the graph, `at` the place
of the instruction such as `program[4].then[2]` (the second instruction of the
`then` region of the fourth instruction), and `instruction` its printed form.
`message` and `instruction` name every quantity as [`program_text`](@ref)
prints it.
"""
struct ProgramCheckError <: Exception
    problems::Vector{_CheckProblem}
end

function Base.showerror(io::IO, err::ProgramCheckError)
    count = length(err.problems)
    print(io, "ProgramCheckError: the scheduled program has ", count, count == 1 ? " fault" : " faults")
    for (k, p) in enumerate(err.problems)
        print(io, "\n  ", k, ". at ", p.at)
        isempty(p.instruction) || print(io, ", `", p.instruction, "`")
        print(io, ": ", p.message)
    end
end

# The paths that agree on the Booleans whose values they fix and on the
# quantities that are current. `held` (a value at all, current or stale) and
# `reserved` (a layout and no value yet) only word the report of a fault, so
# paths that differ in them alone are followed as one.
struct _CheckCase
    known::Dict{Symbol,Bool}
    current::Set{Symbol}
    held::Set{Symbol}
    reserved::Set{Symbol}
    # With `strict`: the pure fields whose current value on these paths is not
    # known to be what their equation gives. An input, a value that an `update`,
    # a `set` or a copy from another kind of quantity wrote, or a copy that left
    # behind what the equation reads. Paths that differ in it are kept apart.
    assigned::Set{Symbol}
end
Base.copy(c::_CheckCase) = _CheckCase(copy(c.known), copy(c.current), copy(c.held), copy(c.reserved), copy(c.assigned))

# What can still be observed of a path's facts from a place of the program: the
# Booleans whose fixed value a branch or a loop can test before they are
# written again (`flags`), and the quantities of which an instruction can ask
# whether they are current before a write or a computation settles that
# (`current`). `read` is the part of `current` whose value is used: it leaves
# out a `reserve`, and a `compute` under the strict check, which ask only
# whether the quantity they replace was current. No function changes one that
# it was given.
struct _Observable
    flags::Set{Symbol}
    current::Set{Symbol}
    read::Set{Symbol}
end
_Observable(read=()) = _Observable(Set{Symbol}(), Set{Symbol}(read), Set{Symbol}(read))
Base.copy(o::_Observable) = _Observable(copy(o.flags), copy(o.current), copy(o.read))
_with(o::_Observable, more::_Observable) =
    _Observable(union(o.flags, more.flags), union(o.current, more.current), union(o.read, more.read))
_without(o::_Observable, names) = _Observable(setdiff(o.flags, names), setdiff(o.current, names), setdiff(o.read, names))
_holds(o::_Observable, part::_Observable) =
    issubset(part.flags, o.flags) && issubset(part.current, o.current) && issubset(part.read, o.read)
_reads!(o::_Observable, names) = (union!(o.current, names); union!(o.read, names); o)

# What keeps two paths apart at a place: of the fixed Booleans and the current
# quantities only those that can be observed from there, and all of `assigned`.
# With `nothing`, every fact, which is the rule before 0.1.94 (`all_facts` of
# `_program_check`). The key shares nothing with the case.
_case_key(c::_CheckCase, ::Nothing) = (copy(c.known), copy(c.current), copy(c.assigned))
_case_key(c::_CheckCase, seen::_Observable) = (Dict{Symbol,Bool}(p for p in c.known if first(p) in seen.flags),
    intersect(c.current, seen.current), copy(c.assigned))

struct _Check
    graph::MethodGraph
    names::Dict{Symbol,Symbol}       # name in the graph => printed name, where they differ
    flags::Dict{Symbol,Symbol}       # cache flag => the quantity it guards
    flag_of::Dict{Symbol,Symbol}     # quantity => its cache flag
    readonly::Set{Symbol}
    tested::Set{Symbol}              # the Booleans whose value can decide a branch
    problems::Vector{_CheckProblem}
    reported::Set{Tuple{Symbol,Union{Nothing,Symbol},String}}
    dependents::Dict{Symbol,Vector{Symbol}}
    limit::Int
    strict::Bool
    repeatable::Set{Symbol}          # with `strict`: the fields with a pure equation
    notes::Vector{_CheckProblem}     # what the strict check lets pass and an author may want to know
    # What can be observed once a branch or a loop is done, and at the head of
    # a loop, by the place of the step. Empty with `all_facts`.
    after::Dict{String,_Observable}
    heads::Dict{String,_Observable}
    # The branches on a cache flag after which, where the flag is true, the
    # value of the quantity it guards can be read before it is replaced.
    relied::Set{String}
end

Base.@nospecializeinfer function _problem!(check, rule, quantity, at, @nospecialize(step), message)
    key = (rule, quantity, at)
    key in check.reported && return
    push!(check.reported, key)
    # The label of a step that is itself at fault can fail; the place still names it.
    instruction = isnothing(step) ? "" : try
        first(split(_step_label(check.graph, check.names, step), "  #"))
    catch err
        err isa Union{KeyError,ArgumentError,BoundsError} || rethrow()
        string(_step_kind(step))
    end
    push!(check.problems, (; rule, quantity, at, instruction=String(instruction), message))
    nothing
end
# The same record for what is no fault: see `program_notes`.
Base.@nospecializeinfer function _note!(check, rule, quantity, at, @nospecialize(step), message)
    key = (rule, quantity, at)
    key in check.reported && return
    push!(check.reported, key)
    instruction = first(split(_step_label(check.graph, check.names, step), "  #"))
    push!(check.notes, (; rule, quantity, at, instruction=String(instruction), message))
    nothing
end

# A quantity as the printed form names it, for the text of a fault.
_said(check, name::Symbol) = _printed(check.names, name)

# A path fixes the value of a Boolean only if some branch can come to test it.
_know!(check, c::_CheckCase, name, value::Bool) = (name in check.tested && (c.known[name] = value); nothing)

# The conditions the program tests, and every quantity a copy can bring into one.
Base.@nospecializeinfer function _tested_names(@nospecialize(body))
    tested, copies = Set{Symbol}(), Tuple{Symbol,Symbol}[]
    function visit(@nospecialize(step))
        kind = _step_kind(step)
        if kind === :sequence
            foreach(visit, _step_steps(step))
        elseif kind === :copy
            moved = _step_copy(step)
            append!(copies, zip(moved.destinations, moved.sources))
        elseif kind in (:if, :repeat, :peel_repeat, :while)
            kind in (:if, :while) && push!(tested, _step_guard(step))
            foreach(region -> visit(last(region)), _step_walk(step))
        end
    end
    visit(body)
    grew = true
    while grew
        grew = false
        for (destination, source) in copies
            destination in tested && source ∉ tested && (push!(tested, source); grew = true)
        end
    end
    tested
end

function _stale_after(check, name)
    get!(check.dependents, name) do
        _graph_dependents(check.graph, (name,))
    end
end

# Every quantity whose facts a write to `names` replaces: the written ones, and
# what depends on them, which is stale after it.
function _written(check, names)
    replaced = Symbol[]
    for name in names
        push!(replaced, name)
        append!(replaced, _stale_after(check, name))
    end
    replaced
end

# The quantities whose facts a step that is no branch or loop replaces on every
# path: whether one of them is current after the step, and what value a path
# fixes for it, does not depend on what the path held of it before. The walk
# forward forgets them (`_forget!`), and the pass over what can still be
# observed drops them (`_observed_before!`), both by this one rule. If the two
# had a rule each and differed in a program with a fault, two paths could be
# followed as one by a fact that the walk still reads, and a report be lost.
Base.@nospecializeinfer function _replaced(check, @nospecialize(step))
    kind = _step_kind(step)
    # Computing from the equation makes no other quantity stale (`read!`).
    kind === :compute && return _step_call(check.graph, step).outputs
    kind === :call && return _written(check, _step_call(check.graph, step).outputs)
    kind === :copy && return _written(check, _step_copy(step).destinations)
    kind === :set && return _written(check, (_step_set(step).destination,))
    # Emitted code assigns an empty value, and what depends on the quantity
    # stays as it was.
    kind === :reserve && return (_step_reserve(step).destination,)
    throw(ArgumentError("the checker has no rule for a step of kind $kind"))
end
function _forget!(c::_CheckCase, replaced)
    for name in replaced
        delete!(c.current, name)
        delete!(c.known, name)
        delete!(c.assigned, name)
    end
    c
end

# The rule of `assign!`: what depends on a written quantity is stale, and the
# written quantities are current. `replaced` is `_written(check, names)`.
function _write!(check, c::_CheckCase, names, replaced)
    _forget!(c, replaced)
    for name in names
        push!(c.current, name)
        push!(c.held, name)
        delete!(c.reserved, name)
        name in check.repeatable && push!(c.assigned, name)
    end
    c
end

Base.@nospecializeinfer function _read!(check, c::_CheckCase, name, at, @nospecialize(step), rule, verb)
    name in c.current && return true
    state = name in c.held ? "it is stale there, because a quantity it depends on changed after it was computed or assigned" :
        name in c.reserved ? "it has only a reserved layout there, and no value" : "it has no value there"
    _problem!(check, rule, name, at, step,
        string(verb, " `", _said(check, name), "`, which is not available on every path to this instruction: on one, ", state))
    # One report for this path. What follows is checked as if the value were there.
    push!(c.current, name)
    push!(c.held, name)
    false
end

_within_limit(check, cases, at) = length(cases) > check.limit && throw(ArgumentError(
    "check_program stopped at $at: more than $(check.limit) combinations of flags and current values reach it"))

# The cases once the branch or loop at `at` is done, one for the paths that
# nothing after it can tell apart.
function _distinct!(check, cases, at)
    seen = get(check.after, at, nothing)
    unique!(c -> _case_key(c, seen), cases)
    _within_limit(check, cases, at)
    cases
end

# Every case that reaches the head of a loop: those that enter it, and what one
# trip makes of each, until a trip brings nothing new.
function _loop_cases(trip, check, entry, at)
    seen = get(check.heads, at, nothing)
    reached = unique!(c -> _case_key(c, seen), map(copy, entry))
    _within_limit(check, reached, at)
    keys = Set{Any}(_case_key(c, seen) for c in reached)
    fresh = reached
    while !isempty(fresh)
        after = trip(map(copy, fresh))
        fresh = _CheckCase[]
        for c in after
            key = _case_key(c, seen)
            key in keys && continue
            push!(keys, key)
            push!(fresh, c)
        end
        append!(reached, map(copy, fresh))
        _within_limit(check, reached, at)
    end
    reached
end

# The one computation of a current quantity that the strict check lets pass.
# Where a pure field is current on some paths only after a branch or a loop,
# the scheduler computes it again at the read in place of a copy of all that
# follows (`_schedule_block` in resolve_method.jl). Three conditions make that
# harmless, and the checker sees each in the program alone: on every path that
# arrives with the field current, the field holds what its equation gives, so
# the computation replaces no assigned value; a path arrives without it, so
# the instruction is needed; and the instruction stands in no loop, so the
# program runs it once at most.
_may_compute_again(check, cases, name, at) =
    name in check.repeatable && !_in_loop(at) && any(c -> name ∉ c.current, cases) && !any(c -> name in c.assigned, cases)
_in_loop(at) = occursin(".body[", at) || occursin(".test[", at)

# Whether the copy `moved` hands destination `k` a value that is what the
# equation of that destination gives, on the paths of `c`: the source is a
# field with the same pure equation that holds such a value itself, and the
# copy leaves nothing behind of what the equation reads (`_uncopied_inputs`:
# the rule the scheduler computes a field again by, read here from the copy
# of the scheduled program).
function _copies_equation_value(check, c, moved, k)
    d, from = moved.destinations[k], moved.sources[k]
    d in check.repeatable && from in check.repeatable && from ∉ c.assigned || return false
    left = _uncopied_inputs(check.graph, moved, d, from)
    !isnothing(left) && isempty(left)
end

# The arguments and results a kernel takes, or `nothing` when it does not say.
Base.@nospecializeinfer function _kernel_arity(@nospecialize(kernel))
    kernel isa BlackBoxKernel && return nothing
    kernel isa _ReadSlice && return (2, 1)
    kernel isa _ReplaceSlice && return (3, 1)
    inner = kernel isa MappedKernel ? getfield(kernel, :kernel) : kernel
    inner isa PureKernel || throw(ArgumentError("the checker does not know a kernel of type $(typeof(kernel))"))
    want = getfield(inner, :want)
    (length(getfield(inner, :have)), want isa Tuple ? length(want) : 1)
end

# Whether a call can give the `results` of `kernel` to `places` quantities: one to each, the parts of one result to
# several, as in `half, rest = divrem(k, 2)`, or several results to one quantity as a tuple. A kernel that names its
# results, as with `want=(; low=:low)`, gives one named tuple, and a slice gives an array: neither goes to several.
Base.@nospecializeinfer function _results_fit(@nospecialize(kernel), results, places)
    results == places && return true
    inner = kernel isa MappedKernel ? getfield(kernel, :kernel) : kernel
    min(results, places) == 1 && inner isa PureKernel && !(getfield(inner, :want) isa NamedTuple)
end

# For each result of a kernel, `true` or `false` when its equation is that literal.
Base.@nospecializeinfer function _literal_bools(@nospecialize(kernel), count)
    values = Union{Nothing,Bool}[nothing for _ in 1:count]
    kernel isa PureKernel || return values
    wants, recipes = _symbol_vector(getfield(kernel, :want)), _pure_recipes(kernel)
    (isnothing(wants) || isnothing(recipes) || length(wants) != count) && return values
    for (i, want) in enumerate(wants), r in recipes
        r.depth == 0 && want in r.outputs && r.source isa Bool && (values[i] = r.source)
    end
    values
end

_region(regions, name) = last(regions[findfirst(r -> first(r) === name, regions)])
# The place of a region, in the words the printed form uses for it.
_region_at(at, name) = string(at, ".", _region_label(name))

# --- names and shapes of the steps, whatever path runs ---------------------------

# Every quantity a step writes, inside its regions too.
Base.@nospecializeinfer function _step_writes!(writes, graph, @nospecialize(step))
    kind = _step_kind(step)
    if kind === :sequence
        foreach(s -> _step_writes!(writes, graph, s), _step_steps(step))
    elseif kind === :compute || kind === :call
        union!(writes, _step_call(graph, step).outputs)
    elseif kind === :copy
        union!(writes, _step_copy(step).destinations)
    elseif kind === :set
        push!(writes, _step_set(step).destination)
    elseif kind === :reserve
        push!(writes, _step_reserve(step).destination)
    else
        kind in (:repeat, :peel_repeat) && !isnothing(_step_index(step)) && push!(writes, _step_index(step))
        foreach(((_, body),) -> _step_writes!(writes, graph, body), _step_walk(step))
    end
    writes
end

# Check both ways of projecting a record. A name and a position must
# address the same field on targets that use different representations.
function _check_size_path!(check, quantity, axis, at, step)
    path = axis isa _EntrySize ? axis.array : axis
    fault(why) = _problem!(check, :size_path, quantity, at, step,
        "the layout of `$(_said(check, quantity))` uses $(_entry_text(axis)), $why")
    value = get(check.graph.declared, path.name, nothing)
    isnothing(value) && return fault("whose source has no declaration")
    length(path.fields) == length(path.places) || return fault("whose field positions are missing")
    for (field, i) in zip(path.fields, path.places)
        value isa Union{NamedTuple,Tuple} && 1 <= i <= nfields(value) &&
            fieldname(typeof(value), i) === field || return fault("but $field is not field $i")
        value = getfield(value, i)
    end
    if axis isa _EntrySize
        # A factor and its matrix share the entry path. JAX receives the
        # triangular matrix itself, including inside a tuple or record.
        value isa _CholeskyLayout && (value = value.factors)
        value isa _AxesLayout && 0 <= axis.axis <= length(value.axes) ||
            fault("which needs an array with that axis")
    else
        value isa Type && value <: Integer || fault("which must be an integer")
    end
end

# An ordinary copy can constrain two independent inputs at run time. A
# reserve instead needs a proof of equality before the program runs.
function _copy_fits(@nospecialize(a), @nospecialize(b))
    (isnothing(a) || isnothing(b) || a === Any || b === Any) && return true
    if a isa _AxesLayout && b isa _AxesLayout
        typeof(a) === typeof(b) || return false
        for i in 1:nfields(a.axes)
            x, y = getfield(a.axes, i), getfield(b.axes, i)
            x isa Int && y isa Int && x != y && return false
        end
        return true
    elseif a isa _CholeskyLayout && b isa _CholeskyLayout
        return a.uplo == b.uplo && _copy_fits(a.factors, b.factors)
    elseif (a isa Tuple && b isa Tuple) || (a isa NamedTuple && b isa NamedTuple && keys(a) == keys(b))
        nfields(a) == nfields(b) || return false
        for i in 1:nfields(a)
            _copy_fits(getfield(a, i), getfield(b, i)) || return false
        end
        return true
    end
    a === b
end

Base.@nospecializeinfer function _check_names!(check, @nospecialize(step), at)
    graph = check.graph
    layout(n) = get(graph.declared, n, nothing)
    kind = _step_kind(step)
    known(name, role) = _graph_has(graph, name) ||
        (_problem!(check, :unknown_quantity, name, at, step, "$role `$(_said(check, name))`, which the graph does not have"); false)
    function written(name)
        name in check.readonly && _problem!(check, :writes_readonly, name, at, step,
            "writes `$(_said(check, name))`, an input declared read-only")
    end
    # The condition of an `only_saves_work` has one reader, the `if` it guards.
    # A target that does not test it runs that branch's statements always, and
    # that is right only while nothing else follows the condition.
    only_tested(name) = name isa Symbol && _is_guard(name) && _problem!(check, :guard_read, name, at, step,
        "reads `$(_said(check, name))`, the condition of an `only_saves_work`, which only its own `if` may test")
    if kind === :sequence
        for (i, s) in enumerate(_step_steps(step))
            _check_names!(check, s, string(at, "[", i, "]"))
        end
    elseif kind === :compute
        name = only(_step_call(graph, step).outputs)
        foreach(only_tested, _step_call(graph, step).inputs)
        if known(name, "computes")
            isnothing(_graph_equation(graph, name)) && _problem!(check, :no_equation, name, at, step,
                "computes `$(_said(check, name))`, a stored quantity, which has no equation")
            written(name)
        end
    elseif kind === :call
        call = _step_call(graph, step)
        isempty(call.outputs) && _problem!(check, :malformed, nothing, at, step, "an update without a result")
        allunique(call.outputs) || _problem!(check, :malformed, nothing, at, step, "an update that names a result twice")
        foreach(n -> known(n, "reads") && only_tested(n), call.inputs)
        foreach(n -> known(n, "writes") && written(n), call.outputs)
        arity = _kernel_arity(call.kernel)
        isnothing(arity) || arity[1] == length(call.inputs) && _results_fit(call.kernel, arity[2], length(call.outputs)) ||
            _problem!(check, :malformed, nothing, at, step, string("passes ", length(call.inputs),
                " arguments for ", length(call.outputs), " results to a kernel of ", arity[1], " arguments and ", arity[2], " results"))
    elseif kind === :copy
        moved = _step_copy(step)
        length(moved.destinations) == length(moved.sources) ||
            _problem!(check, :malformed, nothing, at, step, "a copy of $(length(moved.sources)) values to $(length(moved.destinations)) quantities")
        allunique(moved.destinations) || _problem!(check, :malformed, nothing, at, step, "a copy that names a destination twice")
        foreach(n -> known(n, "reads") && only_tested(n), moved.sources)
        foreach(n -> known(n, "writes") && written(n), moved.destinations)
        for (d, n) in zip(moved.destinations, moved.sources)
            _copy_fits(layout(d), layout(n)) || _problem!(check, :copy_layout, d, at, step,
                "copies $(_layout_text(layout(n))) into $(_layout_text(layout(d)))")
        end
    elseif kind === :set
        name = _step_set(step).destination
        known(name, "writes") && written(name)
    elseif kind === :reserve
        reserve = _step_reserve(step)
        known(reserve.destination, "reserves") && written(reserve.destination)
        foreach(n -> known(n, "takes its layout from"), _reserve_inputs(step))
        expected = layout(reserve.destination)
        given = isnothing(reserve.like) ? reserve.layout : layout(reserve.like)
        if isnothing(expected)
            _each_size_input(x -> _check_size_path!(check, reserve.destination, x, at, step), given)
        end
        if !isnothing(expected) && (!isnothing(reserve.like) || !isnothing(reserve.layout)) &&
                ((!isnothing(reserve.like) && !_proven_layout(expected)) || expected !== given)
            _problem!(check, :reserve_layout, reserve.destination, at, step,
                "needs $(_layout_text(expected)) and has no proof that $(_layout_text(given)) matches it")
        end
    elseif kind in (:if, :repeat, :peel_repeat, :while)
        guard = _step_guard(step)
        type = layout(guard)
        if !isnothing(type) && type !== Any
            if kind in (:if, :while)
                type === Bool || _problem!(check, :condition_layout, guard, at, step,
                    "tests $(_layout_text(type)) as a Bool")
            else
                type isa Type && type <: Integer || _problem!(check, :count_layout, guard, at, step,
                    "counts with $(_layout_text(type)), which must be an integer")
            end
        end
        known(_step_guard(step), kind in (:if, :while) ? "tests" : "counts with") && kind !== :if &&
            only_tested(_step_guard(step))
        index = kind in (:repeat, :peel_repeat) ? _step_index(step) : nothing
        isnothing(index) || (known(index, "counts in") && written(index))
        regions = _step_walk(step)
        writes = Set{Symbol}()
        for (region, body) in regions
            _check_names!(check, body, _region_at(at, region))
            # A loop carries what its repeated regions write; a branch merges what any region writes.
            _step_writes!(writes, graph, body)
        end
        isnothing(index) || push!(writes, index)
        for name in _step_carried(step)
            known(name, "carries") && name ∉ writes && _problem!(check, :carried_not_written, name, at, step,
                "carries `$(_said(check, name))`, which nothing in the loop writes")
        end
        for name in _step_merged(step)
            known(name, "merges") && name ∉ writes && _problem!(check, :merged_not_written, name, at, step,
                "merges `$(_said(check, name))`, which none of its regions writes")
        end
    else
        throw(ArgumentError("the checker has no rule for a step of kind $kind"))
    end
    nothing
end

# --- what is current on each path ---------------------------------------------------

# The walk over the program, path by path. Each fact of a path that it reads
# (whether a quantity is current, and the value that a path fixes for a
# Boolean) has its line in `_observed_before!`, the same walk taken from the
# end, which settles by which facts paths are kept apart. What a step
# replaces is one rule for both (`_replaced`); the reads stand twice. A read
# that is added here needs its line there. Without it, paths that differ in
# that fact alone are followed as one, and a fault on one of them is lost
# without a sign. `problems` in `test/program_check.jl` guards that: it
# compares every list of reports with the one that `all_facts=true` gives. So
# a new read needs a program there in which two paths differ in what it reads.
Base.@nospecializeinfer function _flow!(check, cases::Vector{_CheckCase}, @nospecialize(step), at)
    graph = check.graph
    kind = _step_kind(step)
    if kind === :sequence
        for (i, s) in enumerate(_step_steps(step))
            cases = _flow!(check, cases, s, string(at, "[", i, "]"))
        end
        return cases
    elseif kind === :compute || kind === :call
        call = _step_call(graph, step)
        literal = _literal_bools(call.kernel, length(call.outputs))
        again = kind === :compute && check.strict && _may_compute_again(check, cases, only(call.outputs), at)
        replaced = _replaced(check, step)
        for c in cases
            foreach(n -> _read!(check, c, n, at, step, :read_unavailable, "reads"), call.inputs)
            if kind === :compute
                # Computing from the equation makes no other quantity stale (`read!`).
                name = only(call.outputs)
                # `read!` computes only what is not current. Computing it again
                # replaces a value that was assigned, or runs the kernel for nothing.
                check.strict && name in c.current && !again && _problem!(check, :computes_current, name, at, step,
                    "computes `$(_said(check, name))` from its equation on a path where it is already current: an assigned value would be replaced, and otherwise the kernel runs for nothing")
                again && name in c.current && _note!(check, :computed_again, name, at, step,
                    "computes `$(_said(check, name))` from its equation although some paths arrive with it current: " *
                    "`resolve_method` does that on purpose, in place of a copy of all that follows a branch. The " *
                    "program runs this instruction once at most. Read `$(_said(check, name))` before the branch " *
                    "that leaves it current on some paths only if one evaluation more is too many")
                _forget!(c, replaced)
                push!(c.current, name)
                push!(c.held, name)
                delete!(c.reserved, name)
            else
                _write!(check, c, call.outputs, replaced)
            end
            for (name, value) in zip(call.outputs, literal)
                isnothing(value) || _know!(check, c, name, value)
            end
        end
        return cases
    elseif kind === :copy
        moved = _step_copy(step)
        replaced = _replaced(check, step)
        for c in cases
            values = Union{Nothing,Bool}[get(c.known, n, nothing) for n in moved.sources]
            current = Bool[n in c.current for n in moved.sources]
            for (k, source) in enumerate(moved.sources)
                current[k] && continue
                # A field that is current on some paths only is copied whether
                # or not it is current, and the copy is then as stale as it was:
                # what reads it is at fault, not the copy. Its cache flag goes
                # with it, except where the scheduler has left that half out,
                # because the flag is written again before anything tests it.
                haskey(check.flag_of, source) && haskey(check.flag_of, moved.destinations[k]) && continue
                _read!(check, c, source, at, step, :read_unavailable, "copies")
                current[k] = true
            end
            faithful = Bool[_copies_equation_value(check, c, moved, k) for k in eachindex(moved.destinations)]
            _write!(check, c, moved.destinations, replaced)
            for (k, destination) in enumerate(moved.destinations)
                current[k] || delete!(c.current, destination)
                (faithful[k] || !current[k]) && delete!(c.assigned, destination)
                isnothing(values[k]) || _know!(check, c, destination, values[k])
            end
        end
        return cases
    elseif kind === :set
        set = _step_set(step)
        replaced = _replaced(check, step)
        for c in cases
            _write!(check, c, (set.destination,), replaced)
            set.value isa Bool && _know!(check, c, set.destination, set.value)
        end
        return cases
    elseif kind === :reserve
        reserve = _step_reserve(step)
        replaced = _replaced(check, step)
        for c in cases
            for name in _reserve_inputs(step)
                _read!(check, c, name, at, step, :like_unavailable, "takes its layout from")
            end
            reserve.destination in c.current && _problem!(check, :reserve_overwrites, reserve.destination, at, step,
                "reserves `$(_said(check, reserve.destination))`, which holds a current value on a path to this instruction; emitted code would replace it with an empty one")
            # Emitted code assigns an empty value here, so no value is left.
            _forget!(c, replaced)
            delete!(c.held, reserve.destination)
            push!(c.reserved, reserve.destination)
        end
        return cases
    end
    guard, regions = _step_guard(step), _step_walk(step)
    if kind === :if
        yes, no = _CheckCase[], _CheckCase[]
        for c in cases
            _read!(check, c, guard, at, step, :condition_unavailable, "tests")
            value = get(c.known, guard, nothing)
            guarded = get(check.flags, guard, nothing)
            # Where nothing reads the quantity any more, the scheduler leaves
            # out the copy that gave it its value, and keeps that of its flag.
            value === true && at in check.relied && guarded ∉ c.current && _problem!(check, :flag_without_value, guarded, at, step,
                "tests the cache flag `$(_said(check, guard))`, which is true on a path where `$(_said(check, guarded))` is not current")
            if value !== false
                arm = copy(c)
                arm.known[guard] = true
                push!(yes, arm)
            end
            if value !== true
                arm = copy(c)
                arm.known[guard] = false
                push!(no, arm)
            end
        end
        after = _flow!(check, yes, _region(regions, :if_true), _region_at(at, :if_true))
        append!(after, _flow!(check, no, _region(regions, :if_false), _region_at(at, :if_false)))
        return _distinct!(check, after, at)
    elseif kind === :while
        exits = _CheckCase[]
        _loop_cases(check, cases, at) do fresh
            tested = _flow!(check, fresh, _region(regions, :while_test), _region_at(at, :while_test))
            enter = _CheckCase[]
            for c in tested
                _read!(check, c, guard, at, step, :condition_unavailable, "tests")
                value = get(c.known, guard, nothing)
                if value !== true
                    out = copy(c)
                    out.known[guard] = false
                    push!(exits, out)
                end
                if value !== false
                    c.known[guard] = true
                    push!(enter, c)
                end
            end
            _flow!(check, enter, _region(regions, :while_body), _region_at(at, :while_body))
        end
        return _distinct!(check, exits, at)
    elseif kind === :repeat || kind === :peel_repeat
        index = _step_index(step)
        foreach(c -> _read!(check, c, guard, at, step, :count_unavailable, "counts with"), cases)
        counted = isnothing(index) ? Symbol[] : _written(check, (index,))
        count!(group) = (isnothing(index) || foreach(c -> _write!(check, c, (index,), counted), group); group)
        if kind === :repeat
            # Any number of trips, none included.
            return _loop_cases(check, cases, at) do fresh
                _flow!(check, count!(fresh), _region(regions, :repeat), _region_at(at, :repeat))
            end
        end
        none = _flow!(check, map(copy, cases), _region(regions, :empty), _region_at(at, :empty))
        first_trip = _flow!(check, count!(map(copy, cases)), _region(regions, :first), _region_at(at, :first))
        head = _loop_cases(check, first_trip, at) do fresh
            _flow!(check, count!(fresh), _region(regions, :body), _region_at(at, :body))
        end
        after = _flow!(check, head, _region(regions, :finish), _region_at(at, :finish))
        return _distinct!(check, append!(after, none), at)
    end
    throw(ArgumentError("the checker has no rule for a step of kind $kind"))
end

# --- what can still be observed at each place ---------------------------------------

# What can be observed before `step`, given what can be observed once it is
# done. It is the walk of `_flow!` taken from the end: each step drops what it
# replaces (`_replaced`) and adds what `_flow!` reads there. For every branch
# and loop inside `step` it notes what `_distinct!` and `_loop_cases` keep
# paths apart by, under the place that `_flow!` names the step with. A loop is
# taken until its head holds what a further trip would add; the last pass over
# its body is the one with that head, so what stays noted for the places inside
# belongs to it.
# The reads stand here a second time. Every line below that adds to `seen`
# answers a read of `_flow!` at the same kind of step, and a read that `_flow!`
# gains needs its line here (see there for the test that guards it). A fact
# that is missing here costs a report, where a name that the scheduler misses
# costs a copy. Nothing later makes up for it: emitted code has no notion of a
# current value and reads what stands under the name.
Base.@nospecializeinfer function _observed_before!(check, @nospecialize(step), at, after::_Observable)
    graph = check.graph
    kind = _step_kind(step)
    if kind === :sequence
        steps = _step_steps(step)
        seen = after
        for i in reverse(eachindex(steps))
            seen = _observed_before!(check, steps[i], string(at, "[", i, "]"), seen)
        end
        return seen
    elseif kind === :compute || kind === :call
        call = _step_call(graph, step)
        seen = _reads!(_without(after, _replaced(check, step)), call.inputs)
        # The strict check asks whether the computed quantity was current.
        kind === :compute && check.strict && union!(seen.current, call.outputs)
        return seen
    elseif kind === :copy
        moved = _step_copy(step)
        seen = _without(after, _replaced(check, step))
        # A destination takes the value that the path fixes for its source,
        # and is as current as its source was.
        for (destination, source) in zip(moved.destinations, moved.sources)
            destination in after.flags && push!(seen.flags, source)
            destination in after.read && push!(seen.read, source)
        end
        union!(seen.current, moved.sources)
        return seen
    elseif kind === :set
        return _without(after, _replaced(check, step))
    elseif kind === :reserve
        reserve = _step_reserve(step)
        seen = _without(after, _replaced(check, step))
        # It is a fault to reserve a quantity that is current.
        push!(seen.current, reserve.destination)
        return _reads!(seen, _reserve_inputs(step))
    end
    guard, regions = _step_guard(step), _step_walk(step)
    inside(name, seen) = _observed_before!(check, _region(regions, name), _region_at(at, name), seen)
    if kind === :if
        check.after[at] = after
        yes = inside(:if_true, after)
        seen = _with(yes, inside(:if_false, after))
        push!(seen.flags, guard)
        # A cache flag that is true asks whether the quantity it guards is
        # current, if its value is read from there: `seen.current` then has it.
        get(check.flags, guard, nothing) in yes.read && push!(check.relied, at)
        return _reads!(seen, (guard,))
    elseif kind === :while
        check.after[at] = after
        head = _Observable()
        while true
            # After the test a path leaves the loop, or runs the body and is at the head again.
            tested = _with(after, inside(:while_body, head))
            push!(tested.flags, guard)
            seen = inside(:while_test, _reads!(tested, (guard,)))
            _holds(head, seen) && break
            head = _with(head, seen)
        end
        check.heads[at] = head
        return head
    elseif kind === :repeat || kind === :peel_repeat
        index = _step_index(step)
        counted = isnothing(index) ? Symbol[] : _written(check, (index,))
        # Each trip writes the index before its body.
        trip(name, seen) = _without(inside(name, seen), counted)
        # From the head of the loop a path makes a trip more, or is done with the trips.
        done = kind === :repeat ? after : inside(:finish, after)
        head = done
        while true
            seen = trip(kind === :repeat ? :repeat : :body, head)
            _holds(head, seen) && break
            head = _with(head, seen)
        end
        check.heads[at] = head
        seen = if kind === :repeat
            copy(head)
        else
            check.after[at] = after
            _with(inside(:empty, after), trip(:first, head))
        end
        return _reads!(seen, (guard,))
    end
    throw(ArgumentError("the checker has no rule for a step of kind $kind"))
end

_program_problems(program; readonly=(), limit::Integer=4096, strict::Bool=false, all_facts::Bool=false) =
    _program_check(program; readonly, limit, strict, all_facts).problems
# With `all_facts` the paths are kept apart by every Boolean they fix and every
# quantity that is current, whether or not anything can still observe it: the
# rule before 0.1.94, which the tests compare the reports with.
function _program_check(program; readonly=(), limit::Integer=4096, strict::Bool=false, all_facts::Bool=false)
    graph = _program_graph(program)
    flags = Dict{Symbol,Symbol}(_program_flags(program))
    body = _program_body(program)
    check = _Check(graph, _program_names(program), flags, Dict{Symbol,Symbol}(guarded => flag for (flag, guarded) in flags),
        Set{Symbol}(readonly), _tested_names(body), _CheckProblem[],
        Set{Tuple{Symbol,Union{Nothing,Symbol},String}}(), Dict{Symbol,Vector{Symbol}}(), Int(limit), strict, Set{Symbol}(),
        _CheckProblem[], Dict{String,_Observable}(), Dict{String,_Observable}(), Set{String}())
    inputs, outputs = _program_inputs(program), _program_outputs(program)
    for (names, role) in ((inputs, "input"), (outputs, "output"), (collect(check.readonly), "read-only input"))
        for name in names
            _graph_has(graph, name) || _problem!(check, :unknown_quantity, name, "program", nothing,
                "the $role `$(_said(check, name))` is not a quantity of the graph")
            haskey(flags, name) && _problem!(check, :flag_is_public, name, "program", nothing,
                "the $role `$(_said(check, name))` is a cache flag, which only the program itself reads and writes")
        end
    end
    allunique(inputs) || _problem!(check, :malformed, nothing, "program", nothing, "an input is named twice")
    for name in check.readonly
        name in inputs || _problem!(check, :readonly_not_input, name, "program", nothing,
            "`$(_said(check, name))` is declared read-only and is not an input")
    end
    for n in _graph_names(graph)
        _each_size_input(x -> _check_size_path!(check, n, x, "program", nothing), get(graph.declared, n, nothing))
    end
    _check_names!(check, body, "program")
    # A name the graph does not have has no dependents to follow, and a step of
    # the wrong shape has no reads and writes to follow.
    any(p -> p.rule in (:unknown_quantity, :malformed), check.problems) && return check
    if strict
        for name in _graph_names(graph)
            equation = _graph_equation(graph, name)
            !isnothing(equation) && equation.kernel isa PureKernel && push!(check.repeatable, name)
        end
    end
    # At the end, each output is asked for.
    _observed_before!(check, body, "program", _Observable(outputs))
    all_facts && (empty!(check.after); empty!(check.heads))
    # An input holds the value it was given.
    entry = _CheckCase(Dict{Symbol,Bool}(), Set{Symbol}(inputs), Set{Symbol}(inputs), Set{Symbol}(),
        Set{Symbol}(name for name in inputs if name in check.repeatable))
    for c in _flow!(check, _CheckCase[entry], body, "program"), name in outputs
        name in c.current && continue
        state = name in c.held ? "it is stale there" : name in c.reserved ? "it has only a reserved layout there" : "it has no value there"
        _problem!(check, :output_unavailable, name, "the end of the program", nothing,
            "the output `$(_said(check, name))` is not available on every path through the program: on one, $state")
    end
    check
end

# The fields among `repeated`, which the scheduler computes again on purpose,
# whose computation the strict check reports: every path arrives with the field
# current, or the instruction stands in a loop. Nothing if the check stops at
# its limit of path groups.
function _unneeded_repeats(program, repeated)
    problems = try
        _program_problems(program; strict=true)
    catch err
        err isa ArgumentError || rethrow()
        return Symbol[]
    end
    unique!(Symbol[p.quantity for p in problems if p.rule === :computes_current && p.quantity in repeated])
end

"""
    check_program(program::ResolvedMethod; readonly=(), strict=false, limit=4096) -> program
    check_program(transition::SamplerTransition; readonly=(), strict=false, limit=4096) -> transition

Check a scheduled program and return it, or raise a [`ProgramCheckError`](@ref)
that lists every fault with the quantity, the place and the printed form of the
instruction. No kernel runs.

A place is written in the words of [`program_text`](@ref), as
`program[4].body[3]`. The first trip of a counted loop has places of its own,
under `first`, wherever what follows the loop depends on whether a trip ran:
also where the text has one `body` for every trip, since a fault can be one of
the first trip alone.

The checker follows every path through the program with the rules of
[`MethodState`](@ref): a write makes what depends on the written quantity
stale, and computing a quantity from its equation makes it current. It checks that

- every instruction names only quantities of the graph, and passes each kernel
  the number of arguments it takes;
- a call gives each of its quantities one result of the kernel, or the parts of
  one result to several quantities, or several results to one quantity;
- every value an instruction reads is current on every path that reaches it:
  the arguments of a `compute` or an `update`, the sources of a `copy`, the
  condition of an `if` or a `while` when it is tested, the count of a `repeat`,
  and the quantity a `reserve` takes its layout from. A `copy` between two
  quantities that have cache flags reads nothing in this sense: the copy is as
  stale as its source, and an instruction that reads it there is at fault;
- every output is current at the end on every path;
- declared sizes refer to existing fields and valid axes, conditions are
  Boolean, loop counts are integers, copies have compatible layouts and a
  reserve that names another quantity has a matching layout;
- no instruction writes a quantity listed in `readonly`, which names inputs
  the program has to leave as they are (the program itself declares none);
- `carried` and `merged` name only quantities their loop or branch writes;
- the condition of an [`only_saves_work`](@ref) is read by nothing but the
  `if` it guards, so that a target may run that branch always;
- a `reserve` does not replace a current value, and a cache flag that is tested
  is not true where the quantity it guards is stale and can still be read.
  Where nothing reads the quantity any more, a flag that is wrongly true is not
  reported. The program then reads no stale value, but it can leave out an
  evaluation that the method asks for, and its result can differ from the
  method's: a later copy of fields that finds a field not current leaves it
  out, and the program computes the destination from its own equation.

A path is followed with the values it fixes for Booleans (`set`, a `copy` of a
fixed one, an equation that is `true` or `false`, and the test just taken), so
a branch that such a value decides is taken one way only.

With `strict=true` it is also a fault to compute a quantity from its equation
on a path where it is current: that replaces a value that was assigned to it,
or runs the kernel for nothing. One such computation is no fault, because
[`resolve_method`](@ref) makes it on purpose in place of a copy of all that
follows a branch: that of a pure field, in no loop, where some path arrives
without the field, if on every path that arrives with it the field holds what
its equation gives (its value there comes from a `compute`, or from a `copy`
out of a field with the same equation that holds such a value and that also
copies what the equation reads; not from an input, an `update` or a `set`).
The program runs such an instruction once at most, and
[`program_notes`](@ref) lists each with its place. Inside a loop, of a black
box, or where every path arrives with the quantity, the computation is
reported.

`resolve_method` makes a program that `strict` reports in three ways, and
[`program_notes`](@ref) lists each such instruction as `:reported_by_strict`.
Two are rules kept from 0.1.91, which compute a pure field again inside a
loop. After a loop on a Boolean that may make no round, a field that only a
round computes is computed at the next read, also where a round ran; inside
another loop that instruction runs in every outer round, and `strict` reports
it (the NUTS example has two). And a method with a loop that no copy sets
apart is scheduled with copies alone, where a pure field is computed at every
read that finds it current on some paths only (the Riemannian example has
twelve, ten of them in loops; `test/sampler_programs.jl` holds both counts).
The third is rare: the scheduler takes back a
computation it made on purpose and that `strict` reports, and the schedule
without it is refused; it then returns the program it has, with one
evaluation that no path needs, in place of a refusal.

`strict` also reports a computation that is needed, where the method makes a
quantity stale and the program has no instruction that says so. There are two
such cases, and `strict` is not for a method with either. A method that
assigns a quantity to itself (`Assign(:x, :x)`): the scheduler leaves that
copy out and keeps its effect on what depends on `x`. And a copy of fields
that reaches a field whose source is not current: the scheduler leaves that
field out of the copy, and its destination is stale as in the method.

Where paths meet after a branch or at the head of a loop, the checker follows
as one those that differ only in what nothing can observe any more: a fixed
value of a Boolean that is written again before a branch or a loop tests it,
and whether a quantity is current where a write or a computation settles that
before an instruction asks. `limit` bounds how many groups of paths, which
differ in more than that, the checker follows at one instruction. Past it the
check stops with an `ArgumentError` that names the instruction; it never passes
a program it has not followed to the end.
"""
function check_program(program::ResolvedMethod; readonly=(), strict::Bool=false, limit::Integer=4096)
    problems = _program_problems(program; readonly, strict, limit)
    isempty(problems) || throw(ProgramCheckError(problems))
    program
end
function check_program(transition::SamplerTransition; readonly=(), strict::Bool=false, limit::Integer=4096)
    check_program(getfield(transition, :program); readonly, strict, limit)
    transition
end

"""
    program_notes(program::ResolvedMethod; method=nothing, factor=4, limit=4096) -> Vector
    program_notes(transition::SamplerTransition; factor=4, limit=4096) -> Vector

What a scheduled program does that is no fault and that its author may want
to know. Each note is `(; rule, quantity, at, instruction, message)`, as the
problems of a [`ProgramCheckError`](@ref). No kernel runs.

- `:computed_again`: the program computes a pure field from its equation at a
  place that some paths reach with the field current. [`resolve_method`](@ref)
  does that on purpose, after a branch that leaves the field current on some
  paths only, where a later branch reads it in one arm: the other way is a
  copy of all that follows the first branch into both of its arms. The program
  runs each such instruction once at most, so a field is evaluated once more
  at most for each note that names it: for each later branch that reads it in
  one arm. For a field that is costly to evaluate, such as a factorisation,
  read it before the first of these branches; every path then has it, and
  nothing is computed again.
- `:reported_by_strict`: a computation that [`check_program`](@ref) with
  `strict=true` reports, with the message of that report. The values of the
  program are right all the same. The docstring of `check_program` names the
  ways in which `resolve_method` makes such an instruction.
- `:larger_than_method`, only with `method`, the [`MethodSpec`](@ref) the
  program was scheduled from: the program has more than `factor` times the
  instructions of its method. Then some read could be answered only by a copy
  of what follows a branch or a loop, and a row of such branches multiplies
  the copies. Inside a loop that happens for a field with an equation that
  reads what several branches of one round write, or that only some rounds
  read; a stored field that a statement updates needs no copy. A transition
  passes its own method. A method without an instruction gets no such note.
- `:not_followed`: the strict check could not follow the program to the end,
  because it reached `limit` or met a kernel or a step it does not know. The
  message is the check's. `resolve_method` keeps such a program as it
  scheduled it, so the other notes are missing and a computation made on
  purpose is unchecked.

`:computed_again` are the computations that `check_program` with `strict=true`
lets pass.
"""
function program_notes(program::ResolvedMethod; method::Union{Nothing,MethodSpec}=nothing, factor::Real=4,
        limit::Integer=4096)
    isnothing(method) || method.graph === program.graph || throw(ArgumentError(
        "`method` is not the method this program was scheduled from: it has another graph"))
    notes = try
        check = _program_check(program; strict=true, limit)
        _CheckProblem[check.notes; [(; p..., rule=:reported_by_strict) for p in check.problems if p.rule === :computes_current]]
    catch err
        err isa ArgumentError || rethrow()
        _CheckProblem[(; rule=:not_followed, quantity=nothing, at="program", instruction="",
            message="the strict check could not follow this program to the end, so `resolve_method` kept it as " *
                "scheduled and a computation made on purpose is unchecked: " * sprint(showerror, err))]
    end
    if !isnothing(method)
        large, small = _program_size(program).instructions, _method_size(method.body)
        small > 0 && large > factor * small && push!(notes, (; rule=:larger_than_method, quantity=nothing, at="program",
            instruction="", message="the scheduled program has $large instructions, more than $factor times the $small " *
                "of its method: a read could be answered only by copies of what follows a branch or a loop"))
    end
    notes
end
program_notes(transition::SamplerTransition; kwargs...) =
    program_notes(getfield(transition, :program); method=getfield(transition, :method), kwargs...)
