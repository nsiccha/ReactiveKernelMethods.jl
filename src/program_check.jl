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
end
Base.copy(c::_CheckCase) = _CheckCase(copy(c.known), copy(c.current), copy(c.held), copy(c.reserved))
_case_key(c::_CheckCase) = (c.known, c.current)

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
    repeatable::Set{Symbol}          # see `_equation_valued`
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
            foreach(region -> visit(last(region)), _step_regions(step))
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

# The rule of `assign!`: what depends on a written quantity is stale, and the
# written quantities are current.
function _write!(check, c::_CheckCase, names)
    for name in names, dependent in _stale_after(check, name)
        delete!(c.current, dependent)
        delete!(c.known, dependent)
    end
    for name in names
        push!(c.current, name)
        push!(c.held, name)
        delete!(c.reserved, name)
        delete!(c.known, name)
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

function _distinct!(check, cases, at)
    unique!(_case_key, cases)
    length(cases) > check.limit && throw(ArgumentError(
        "check_program stopped at $at: more than $(check.limit) combinations of flags and current values reach it"))
    cases
end

# Every case that reaches the head of a loop: those that enter it, and what one
# trip makes of each, until a trip brings nothing new.
function _loop_cases(trip, check, entry, at)
    reached = _distinct!(check, map(copy, entry), at)
    seen = Set{Any}(_case_key(copy(c)) for c in reached)
    fresh = reached
    while !isempty(fresh)
        after = trip(map(copy, fresh))
        fresh = _CheckCase[]
        for c in after
            key = _case_key(copy(c))
            key in seen && continue
            push!(seen, key)
            push!(fresh, c)
        end
        append!(reached, map(copy, fresh))
        length(reached) > check.limit && throw(ArgumentError(
            "check_program stopped at $at: more than $(check.limit) combinations of flags and current values reach it"))
    end
    reached
end

# The one computation of a current quantity that the strict check lets pass.
# Where a pure field is current on some paths only after a branch or a loop,
# the scheduler computes it again at the read in place of a copy of all that
# follows (`_schedule_block` in resolve_method.jl). Three conditions make that
# harmless, and the checker sees each in the program alone: the field holds
# what its equation gives wherever it is current, so the computation replaces
# no assigned value; a path arrives without it, so the instruction is needed;
# and the instruction stands in no loop, so the program runs it once at most.
_may_compute_again(check, cases, name, at) =
    name in check.repeatable && !_in_loop(at) && any(c -> name ∉ c.current, cases)
_in_loop(at) = occursin(".body[", at) || occursin(".test[", at)

# The pure fields that hold what their equation gives wherever they are current.
# Such a field is no input, and no instruction writes it but its own `compute`
# and a copy from a field of the same kind and equation that brings along what
# the equation reads (`_uncopied_inputs`: the rule the scheduler computes a
# field again by, read here from the scheduled program).
Base.@nospecializeinfer function _equation_valued(graph, inputs, @nospecialize(body))
    copies, written = Any[], Set{Symbol}(inputs)
    function visit(@nospecialize(step))
        kind = _step_kind(step)
        if kind === :sequence
            foreach(visit, _step_steps(step))
        elseif kind === :copy
            push!(copies, _step_copy(step))
        elseif kind === :call
            union!(written, _step_call(graph, step).outputs)
        elseif kind === :set
            push!(written, _step_set(step).destination)
        elseif kind in (:if, :repeat, :peel_repeat, :while)
            kind in (:repeat, :peel_repeat) && !isnothing(_step_index(step)) && push!(written, _step_index(step))
            foreach(region -> visit(last(region)), _step_regions(step))
        end
    end
    visit(body)
    pure(name) = (equation = _graph_equation(graph, name); !isnothing(equation) && equation.kernel isa PureKernel)
    function holds(name)
        pending, seen = [name], Set{Symbol}()
        while !isempty(pending)
            n = pop!(pending)
            n in seen && continue
            push!(seen, n)
            n in written && return false
            for copy in copies, (d, from) in zip(copy.destinations, copy.sources)
                d === n || continue
                left = pure(from) ? _uncopied_inputs(graph, copy, d, from) : nothing
                (isnothing(left) || !isempty(left)) && return false
                push!(pending, from)
            end
        end
        true
    end
    Set{Symbol}(name for name in _graph_names(graph) if pure(name) && holds(name))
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
        foreach(((_, body),) -> _step_writes!(writes, graph, body), _step_regions(step))
    end
    writes
end

Base.@nospecializeinfer function _check_names!(check, @nospecialize(step), at)
    graph = check.graph
    kind = _step_kind(step)
    known(name, role) = _graph_has(graph, name) ||
        (_problem!(check, :unknown_quantity, name, at, step, "$role `$(_said(check, name))`, which the graph does not have"); false)
    function written(name)
        name in check.readonly && _problem!(check, :writes_readonly, name, at, step,
            "writes `$(_said(check, name))`, an input declared read-only")
    end
    if kind === :sequence
        for (i, s) in enumerate(_step_steps(step))
            _check_names!(check, s, string(at, "[", i, "]"))
        end
    elseif kind === :compute
        name = only(_step_call(graph, step).outputs)
        if known(name, "computes")
            isnothing(_graph_equation(graph, name)) && _problem!(check, :no_equation, name, at, step,
                "computes `$(_said(check, name))`, a stored quantity, which has no equation")
            written(name)
        end
    elseif kind === :call
        call = _step_call(graph, step)
        isempty(call.outputs) && _problem!(check, :malformed, nothing, at, step, "an update without a result")
        allunique(call.outputs) || _problem!(check, :malformed, nothing, at, step, "an update that names a result twice")
        foreach(n -> known(n, "reads"), call.inputs)
        foreach(n -> known(n, "writes") && written(n), call.outputs)
        arity = _kernel_arity(call.kernel)
        isnothing(arity) || arity == (length(call.inputs), length(call.outputs)) ||
            _problem!(check, :malformed, nothing, at, step, string("passes ", length(call.inputs),
                " arguments for ", length(call.outputs), " results to a kernel of ", arity[1], " arguments and ", arity[2], " results"))
    elseif kind === :copy
        moved = _step_copy(step)
        length(moved.destinations) == length(moved.sources) ||
            _problem!(check, :malformed, nothing, at, step, "a copy of $(length(moved.sources)) values to $(length(moved.destinations)) quantities")
        allunique(moved.destinations) || _problem!(check, :malformed, nothing, at, step, "a copy that names a destination twice")
        foreach(n -> known(n, "reads"), moved.sources)
        foreach(n -> known(n, "writes") && written(n), moved.destinations)
    elseif kind === :set
        name = _step_set(step).destination
        known(name, "writes") && written(name)
    elseif kind === :reserve
        reserve = _step_reserve(step)
        known(reserve.destination, "reserves") && written(reserve.destination)
        isnothing(reserve.like) || known(reserve.like, "takes its layout from")
    elseif kind in (:if, :repeat, :peel_repeat, :while)
        known(_step_guard(step), kind in (:if, :while) ? "tests" : "counts with")
        index = kind in (:repeat, :peel_repeat) ? _step_index(step) : nothing
        isnothing(index) || (known(index, "counts in") && written(index))
        regions = _step_regions(step)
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
        for c in cases
            foreach(n -> _read!(check, c, n, at, step, :read_unavailable, "reads"), call.inputs)
            if kind === :compute
                # Computing from the equation makes no other quantity stale (`read!`).
                name = only(call.outputs)
                # `read!` computes only what is not current. Computing it again
                # replaces a value that was assigned, or runs the kernel for nothing.
                check.strict && name in c.current && !again && _problem!(check, :computes_current, name, at, step,
                    "computes `$(_said(check, name))` from its equation on a path where it is already current: an assigned value would be replaced, and otherwise the kernel runs for nothing")
                push!(c.current, name)
                push!(c.held, name)
                delete!(c.reserved, name)
                delete!(c.known, name)
            else
                _write!(check, c, call.outputs)
            end
            for (name, value) in zip(call.outputs, literal)
                isnothing(value) || _know!(check, c, name, value)
            end
        end
        return cases
    elseif kind === :copy
        moved = _step_copy(step)
        for c in cases
            values = Union{Nothing,Bool}[get(c.known, n, nothing) for n in moved.sources]
            current = Bool[n in c.current for n in moved.sources]
            for (k, source) in enumerate(moved.sources)
                current[k] && continue
                # A field that is current on some paths only is copied together
                # with its cache flag, and the copy is then as stale as it was.
                from, to = get(check.flag_of, source, nothing), get(check.flag_of, moved.destinations[k], nothing)
                !isnothing(from) && !isnothing(to) &&
                    any(j -> moved.sources[j] === from && moved.destinations[j] === to, eachindex(moved.sources)) && continue
                _read!(check, c, source, at, step, :read_unavailable, "copies")
                current[k] = true
            end
            _write!(check, c, moved.destinations)
            for (k, destination) in enumerate(moved.destinations)
                current[k] || delete!(c.current, destination)
                isnothing(values[k]) || _know!(check, c, destination, values[k])
            end
        end
        return cases
    elseif kind === :set
        set = _step_set(step)
        for c in cases
            _write!(check, c, (set.destination,))
            set.value isa Bool && _know!(check, c, set.destination, set.value)
        end
        return cases
    elseif kind === :reserve
        reserve = _step_reserve(step)
        for c in cases
            isnothing(reserve.like) ||
                _read!(check, c, reserve.like, at, step, :like_unavailable, "takes its layout from")
            reserve.destination in c.current && _problem!(check, :reserve_overwrites, reserve.destination, at, step,
                "reserves `$(_said(check, reserve.destination))`, which holds a current value on a path to this instruction; emitted code would replace it with an empty one")
            # Emitted code assigns an empty value here, so no value is left.
            delete!(c.current, reserve.destination)
            delete!(c.held, reserve.destination)
            delete!(c.known, reserve.destination)
            push!(c.reserved, reserve.destination)
        end
        return cases
    end
    guard, regions = _step_guard(step), _step_regions(step)
    if kind === :if
        yes, no = _CheckCase[], _CheckCase[]
        for c in cases
            _read!(check, c, guard, at, step, :condition_unavailable, "tests")
            value = get(c.known, guard, nothing)
            guarded = get(check.flags, guard, nothing)
            value === true && !isnothing(guarded) && guarded ∉ c.current && _problem!(check, :flag_without_value, guarded, at, step,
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
        count!(group) = (isnothing(index) || foreach(c -> _write!(check, c, (index,)), group); group)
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

function _program_problems(program; readonly=(), limit::Integer=4096, strict::Bool=false)
    graph = _program_graph(program)
    flags = Dict{Symbol,Symbol}(_program_flags(program))
    body = _program_body(program)
    check = _Check(graph, _program_names(program), flags, Dict{Symbol,Symbol}(guarded => flag for (flag, guarded) in flags),
        Set{Symbol}(readonly), _tested_names(body), _CheckProblem[],
        Set{Tuple{Symbol,Union{Nothing,Symbol},String}}(), Dict{Symbol,Vector{Symbol}}(), Int(limit), strict, Set{Symbol}())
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
    _check_names!(check, body, "program")
    # A name the graph does not have has no dependents to follow, and a step of
    # the wrong shape has no reads and writes to follow.
    any(p -> p.rule in (:unknown_quantity, :malformed), check.problems) && return check.problems
    strict && union!(check.repeatable, _equation_valued(graph, inputs, body))
    entry = _CheckCase(Dict{Symbol,Bool}(), Set{Symbol}(inputs), Set{Symbol}(inputs), Set{Symbol}())
    for c in _flow!(check, _CheckCase[entry], body, "program"), name in outputs
        name in c.current && continue
        state = name in c.held ? "it is stale there" : name in c.reserved ? "it has only a reserved layout there" : "it has no value there"
        _problem!(check, :output_unavailable, name, "the end of the program", nothing,
            "the output `$(_said(check, name))` is not available on every path through the program: on one, $state")
    end
    check.problems
end

"""
    check_program(program::ResolvedMethod; readonly=(), strict=false, limit=4096) -> program
    check_program(transition::SamplerTransition; readonly=(), strict=false, limit=4096) -> transition

Check a scheduled program and return it, or raise a [`ProgramCheckError`](@ref)
that lists every fault with the quantity, the place and the printed form of the
instruction. No kernel runs.

The checker follows every path through the program with the rules of
[`MethodState`](@ref): a write makes what depends on the written quantity
stale, and computing a quantity from its equation makes it current. It checks that

- every instruction names only quantities of the graph, and passes each kernel
  the number of arguments and results it takes;
- every value an instruction reads is current on every path that reaches it:
  the arguments of a `compute` or an `update`, the sources of a `copy`, the
  condition of an `if` or a `while` when it is tested, the count of a `repeat`,
  and the quantity a `reserve` takes its layout from;
- every output is current at the end on every path;
- no instruction writes a quantity listed in `readonly`, which names inputs
  the program has to leave as they are (the program itself declares none);
- `carried` and `merged` name only quantities their loop or branch writes;
- a `reserve` does not replace a current value, and a cache flag is not true
  where the quantity it guards is stale.

A path is followed with the values it fixes for Booleans (`set`, a `copy` of a
fixed one, an equation that is `true` or `false`, and the test just taken), so
a branch that such a value decides is taken one way only.

With `strict=true` it is also a fault to compute a quantity from its equation
on a path where it is current: that replaces a value that was assigned to it,
or runs the kernel for nothing. One such computation is no fault, because
[`resolve_method`](@ref) makes it on purpose in place of a copy of all that
follows a branch: that of a pure field, in no loop, where some path arrives
without the field, if the field holds what its equation gives wherever it is
current (it is no input, and no instruction writes it but a `compute` and a
`copy` from a field with the same equation that also copies what the equation
reads). The program runs such an instruction once at most. Inside a loop, of a
black box, or where every path arrives with the quantity, the computation is
reported. Do not use `strict` for a method that assigns a quantity to itself
(`Assign(:x, :x)`): the scheduler leaves that copy out and keeps its effect,
so the program does not say why what depends on `x` is computed again.

`limit` bounds how many groups of paths, which differ in such a value or in
what is current, the checker follows at one instruction. Past it the check
stops with an `ArgumentError` that names the instruction; it never passes a
program it has not followed to the end.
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
