# A name to which an update gives a value of the build: `nothing`, or a `Symbol` of `constants`. The run has no quantity for
# such a value, so the build follows the name through the text.
#
# Every call is built where it stands, in the order in which the run makes it. So a line that every way of the run to a
# read has passed was built before that read, and the table of the name (`_known_table`) has at each line what the name
# holds there. What is left to say is where ways of the run part and meet again:
#
# - **Two arms of a condition of the run** start from what stood before the condition (`_undo_known!`). After it a name
#   holds what both arms leave. Where only one of them gave it a value of the build, no read after them can be decided
#   (`_Unlike`), and the read is refused. Where the other arm gave it a value of the run, the line is refused.
# - **A loop of the run** can run no round. So the lines after it stand to its body as those after a condition do.
# - **A name with a value of the build takes one of the run** only from a line that every way passes which passed the first
#   one: at the same depth of conditions and loops, in the same call. From there on the name has its quantity again.
# - **A name with a value of the run takes none of the build** in the same call. The quantity would hold the old value.
#
# A name that a method with `!` assigns is a field of the state and lasts from one call to the next. The run finds it there
# as the last call left it, and the build does not know which call that is. So what one method leaves is unknown to the
# next one that is built (`_end_known!`), and no two calls leave a field one with a value of the run and the other with one
# of the build.
#
# A named tuple can have such a value as a field. Its name stands for one record of quantities, and which of the fields the
# build knows changes only where the one call that gives the name a value gives it another named tuple, outside of every
# condition and loop (`_takes_other_built`).

_is_bound(s, name::Symbol) = haskey(get(() -> _NO_BOUND_NAMES, s.source.build.bound, s.records), name)
const _NO_BOUND_NAMES = Dict{Symbol,_BoundName}()

# A name of the update's own, an argument among them, is in `arguments`, and a field of the state in `records`.
_known_table(s, name::Symbol) = haskey(s.arguments, name) ? s.arguments : s.records
_bound_names(s, table::Dict{Symbol,Any}) = table === s.records ?
    get!(() -> Dict{Symbol,_BoundName}(), s.source.build.bound, table)::Dict{Symbol,_BoundName} : s.source.build.frame.homes
_given_by(s, name::Symbol) = get!(() -> _GivenBy(),
    get!(() -> Dict{Symbol,_GivenBy}(), s.source.build.given_by, s.records)::Dict{Symbol,_GivenBy}, name)

# Every change of a table that has to do with a value of the build comes here, so that it can be undone.
Base.@nospecializeinfer function _set_known!(facts, table::Dict{Symbol,Any}, homes::Dict{Symbol,_BoundName}, name::Symbol,
        @nospecialize(value), bound::Union{Nothing,_BoundName})
    push!(facts.changes, _KnownChange(table, homes, name, get(table, name, _not_built), get(homes, name, nothing)))
    value === _not_built ? delete!(table, name) : (table[name] = value)
    isnothing(bound) ? delete!(homes, name) : (homes[name] = bound)
    nothing
end

# A part of the text that was built with the table of its own names is over, and leaves `value` for `name` in `table`, where
# `was` stood. The line that gave it noted the home.
Base.@nospecializeinfer function _keep_known!(facts, table::Dict{Symbol,Any}, name::Symbol, @nospecialize(value), @nospecialize(was))
    homes = facts.frame.homes
    push!(facts.changes, _KnownChange(table, homes, name, was, get(homes, name, nothing)))
    table[name] = value
    nothing
end

# What stands for `name` where a line gives it a value. A read is `_kernel_refers`, which refuses an `_Unlike`.
function _kernel_there(s, name::Symbol)
    held = get(_known_table(s, name), name, nothing)
    held isa _Unlike ? held : _kernel_refers(s, name)
end
# A read of a name whose value turns on the run. The pass that collects writes takes both arms of a question about it.
_unlike_read(s, held::_Unlike) = s.source.build.collecting > 0 ? () : throw(ArgumentError(held.words))

"""
Give `name` the value `new` of the build in an update. `line` has the words of the line where the syntax pass gave the name.
"""
function _bind_known!(s, name::Symbol, new::_Built, line::String="")
    facts = s.source.build
    frame, table = facts.frame, _known_table(s, name)
    homes, own = _bound_names(s, table), table === s.arguments
    held, bound = _kernel_there(s, name), get(homes, name, nothing)
    takes = "$(_said_taker(s, name, line)) takes $(repr(new.value))"
    if isnothing(bound)
        own || _check_field_taken(s, name, held, takes)
        # The parameter that a call left out has a value of the build from the start of the call.
        depth = held isa _Built ? frame.floor : facts.depth
        if _had_value(s, name, held) || !(held isa Union{Symbol,_Built})
            facts.depth > frame.floor && _built_refusal(s, name, new.value, "takes $(repr(new.value))", line)
            throw(ArgumentError("$takes, which is fixed when the method is built, after a value of the run. The run holds that " *
                "one, and has no place for the other. Give the new value a name of its own"))
        end
        home = get(table, name, nothing)
    else
        home, depth = bound.home, held isa _Built ? bound.depth : facts.depth
        held isa _Built && name in frame.incoming && !own && throw(ArgumentError(
            "`$name` holds $(repr(held.value)) from an earlier call, `$(frame.call)` reads that, and then $takes. Both " *
            "are fixed when the method is built, and what the next call reads there would turn on the calls before it. " *
            "Give the two values two names"))
    end
    facts.depth > depth && _built_refusal(s, name, held.value, "takes $(repr(new.value))", line)
    own || _note_left!(s, name, :build)
    _set_known!(facts, table, homes, name, new, _BoundName(home, facts.depth, line))
    Sequence()
end

# A field of the state takes a value of the build only where no other text of the build has the name for a value of the run.
Base.@nospecializeinfer function _check_field_taken(s, name::Symbol, @nospecialize(held), takes::String)
    ctx, frame = s.source, s.source.build.frame
    said = "$takes, which is fixed when the method is built, and "
    name in ctx.entries && throw(ArgumentError(said * "`$name` is an input of the method, which the run holds. Give the value " *
        "a name of its own"))
    other = findfirst(x -> x !== frame, _given_by(s, name).run)
    isnothing(other) || _refuse_two_calls(name, _given_by(s, name).run[other], frame)
    held isa Union{Symbol,_Built} && _kernel_unfixed(s, name, held)
    held isa Symbol && _declared(ctx, held) && name ∉ frame.set && throw(ArgumentError(said *
        (held in ctx.build.placed ? "an equation of the state has the name for a value of the run. Give the value a name of " *
        "its own" : "a line before reads `$name`. No line has given it a value there, so the run would read what an earlier " *
        "call left. Assign `$name` before the first line that reads it")))
    nothing
end
_refuse_two_calls(name::Symbol, run::_BuildFrame, build::_BuildFrame) = throw(ArgumentError(
    "`$name` is a field of the state. `$(run.call)` leaves it with a value of the run, and `$(build.call)` with one that is " *
    "fixed when the method is built, as `nothing` is. The run has no place for the second one, so the next call could not " *
    "tell which of the two is there. Let each update leave `$name` with a value of the run, or give the two values two names"))
function _note_left!(s, name::Symbol, kind::Symbol)
    by, frame = _given_by(s, name), s.source.build.frame
    calls = kind === :run ? by.run : by.build
    any(x -> x === frame, calls) || push!(calls, frame)
    nothing
end
# A line gives `name` a value of the run.
function _note_set!(s, name::Symbol)
    push!(s.source.build.frame.set, name)
    haskey(s.arguments, name) || _note_left!(s, name, :run)
    nothing
end
# `t.name = value`, where an update was handed the state whole. The line writes the quantity of the name and gives the name
# no value in its table, so no line of the build may give it one of the build.
function _check_written_whole(s, name::Symbol)
    frame, by = s.source.build.frame, _given_by(s, name).build
    isempty(by) || _refuse_two_calls(name, frame, first(by))
    _note_left!(s, name, :run)
end
# The held state whose record is `x`, where an update of it gave a field a value of the build, or `nothing`. The record has
# the quantity of that field, which holds none.
Base.@nospecializeinfer function _bound_member(s, @nospecialize(x))
    x isa NamedTuple && any(!isempty, values(s.source.build.bound)) || return nothing
    held = _kernel_held(s, x)
    isnothing(held) || isempty(get(() -> _NO_BOUND_NAMES, s.source.build.bound, last(held).scope.records)) ? nothing : last(held)
end
# A line copies a whole state, or writes one. It goes from quantity to quantity.
Base.@nospecializeinfer function _check_bound_copy(s, @nospecialize(x))
    scope = x === :self ? s : x isa _KernelWhole ? x.scope : nothing
    if isnothing(scope)
        member = _bound_member(s, x)
        isnothing(member) && return
        scope = member.scope
    end
    names = sort!(collect(keys(get(() -> _NO_BOUND_NAMES, s.source.build.bound, scope.records))))
    isempty(names) || throw(ArgumentError("a line copies a whole state, or writes one, whose field `$(first(names))` an update " *
        "gives a value that is fixed when the method is built, as `nothing` is. The run does not hold it, so the copy would " *
        "leave it out. Copy the fields that the run holds one by one"))
end
# Whether `name`, a field of the state that holds a record, takes one with other fields that the build knows. Only this call
# has given it one, and every run of the method comes here, so the field is left with this record and with no other.
function _takes_other_built(s, name::Symbol)
    facts = s.source.build
    calls = _given_by(s, name).run
    facts.depth == 0 && length(calls) == 1 && only(calls) === facts.frame && !(name in s.source.entries)
end

"""
A line gives `name`, which stands for `held`, a value of the run. Gives what stands for the name from here on: where the
build knew the name, what it was before that. With `part` the line writes a part of what the name holds, and with `record`
the value is a named tuple.
"""
Base.@nospecializeinfer function _leave_known!(s, name::Symbol, @nospecialize(held); part::Bool=false, record::Bool=false)
    facts = s.source.build
    frame, table = facts.frame, _known_table(s, name)
    if table === s.records
        by = _given_by(s, name).build
        other = findfirst(x -> x !== frame, by)
        isnothing(other) || _refuse_two_calls(name, frame, by[other])
    end
    homes = _bound_names(s, table)
    bound = get(homes, name, nothing)
    isnothing(bound) && return held
    part && throw(ArgumentError(held isa _Unlike ? held.words :
        "a line writes a part of `$name`, which is $(repr(held.value)) here"))
    facts.depth > bound.depth &&
        _built_refusal(s, name, held isa _Built ? held.value : nothing, record ? "takes a record with other fields" : "takes a value of the run")
    _set_known!(facts, table, homes, name, isnothing(bound.home) ? _not_built : bound.home, nothing)
    now = _kernel_refers(s, name)
    if now isa Symbol && !_declared(s.source, now)
        # The line that gives the new value still reads the old one (`_until_given`).
        frame.before[now] = held
        push!(facts.rebound, now)
    end
    now
end

# The test of a `while` runs before every round, and the build has one answer for all of them.
function _kernel_asks_rounds(s, names::Tuple, written::Tuple, test::String)
    for name in _julia_names(names)
        haskey(s.arguments, name) || _is_bound(s, name) || continue
        held = _kernel_there(s, name)
        held isa _Built && !(held.value isa Union{Bool,Integer}) || continue
        if name in written
            throw(ArgumentError("the loop `while $test` asks about `$name` before every round, and `$name` is " *
                "$(repr(held.value)) there, which is fixed when the method is built. So no line in the loop can give `$name` a value " *
                "of the run. Keep the answer in a name of its own, as `found = false` before the loop and `found = true` in it"))
        end
        advice = isnothing(held.value) ? "if isnothing($name)" : "if $name === $(repr(held.value))"
        throw(ArgumentError("the loop `while $test` asks about `$name`, and `$name` is $(repr(held.value)) there, " *
            "which is fixed when the method is built. Write `$advice` around two loops, or decide the test before the loop"))
    end
end
# What the test `x` of a `while` asks of a name that can hold a value of the build.
function _kr_asked_names!(names, x)
    x isa Expr && x.head ∉ (:->, :generator, :quote) || return names
    asks = Meta.isexpr(x, :call) && first(x.args) in (:isnothing, :(===), :(!==), :(==), :(!=))
    asks && foreach(a -> a isa Symbol && !_kernel_literal(a) && a ∉ names && push!(names, a), x.args[2:end])
    foreach(a -> _kr_asked_names!(names, a), x.args)
    names
end
_kernel_says_call!(s, call::String) = (s.source.build.call = call; nothing)
# An extension has a field of the state in its header, and reads it at a point where the build alone knows the value.
function _check_bound_unread(s, name::Symbol)
    reader = s.reader::_KernelReader
    isnothing(reader.held) && name in _own_inputs(reader.owner) || return
    throw(ArgumentError("$(_reader_said(reader)) reads `$name`, which holds a value there that is fixed when the method is " *
        "built, as `nothing` is, and the run does not hold it. Let the method give `$name` values of the run alone, or leave " *
        "it out of the header"))
end

# The names of the text that hold `value` of the build here, as the end of a refusal that has the value alone.
Base.@nospecializeinfer function _holders_said(s, @nospecialize(value))
    names = Symbol[]
    for table in (s.arguments, s.records), name in keys(_bound_names(s, table))
        held = get(table, name, nothing)
        held isa _Built && held.value === value && name ∉ names && !_is_made_name(s, name) && push!(names, name)
    end
    # A line that gives a name its first value of the run still reads what the name held (`_until_given`).
    until = sort!([_said_name(s.source, now) for (now, held) in s.source.build.frame.before
        if held isa _Built && held.value === value && !_declared(s.source, now)])
    (isempty(until) ? "" : ". $(uppercasefirst(first(until))) holds it until this line gives it its first value of the run") *
        (isempty(names) ? "" : ". Here $(join(("`$n`" for n in sort!(names)), ", ", " and ")) $(length(names) == 1 ? "holds" : "hold") it")
end

# ---- Where ways of the run part and meet --------------------------------------

# Undo what was done to the tables since `mark`, and tell what each name was before and what it is after. A name that has a
# value of the run by now keeps what stands for it.
function _undo_known!(facts, mark::Int)
    changed = Dict{Tuple{UInt,Symbol},_KnownArm}()
    for k in length(facts.changes):-1:mark+1
        x = facts.changes[k]
        key = (objectid(x.table), x.name)
        now = haskey(changed, key) ? changed[key].bound : get(x.homes, x.name, nothing)
        value = haskey(changed, key) ? changed[key].value : get(x.table, x.name, _not_built)
        # The last change comes first, and stands beside what the arm leaves. The first one has what stood before.
        changed[key] = _KnownArm(x, value, now)
        isnothing(now) && continue
        x.value === _not_built ? delete!(x.table, x.name) : (x.table[x.name] = x.value)
        isnothing(x.bound) ? delete!(x.homes, x.name) : (x.homes[x.name] = x.bound)
    end
    resize!(facts.changes, mark)
    filter!(((_, arm),) -> !isnothing(arm.bound), changed)
end

# After two arms of a condition, or after the body of a loop and no round of it. `place` says which for a refusal.
function _join_known!(s, one::Dict, other::Dict, place::String)
    facts = s.source.build
    for key in union(keys(one), keys(other))
        a, b = get(one, key, nothing), get(other, key, nothing)
        x = something(a, b).change
        field = x.homes !== facts.frame.homes
        # The names of a call that has ended are nobody's.
        !field || any(homes -> homes === x.homes, values(facts.bound)) || continue
        v, w = isnothing(a) ? x.value : a.value, isnothing(b) ? x.value : b.value
        home, line = something(a, b).bound.home, something(a, b).bound.line
        if v !== w
            known = v isa Union{_Built,_Unlike} ? v : w
            arm = known === v ? a : b
            isnothing(arm) || (line = arm.bound.line)
            # The other arm gives the name a value of the run.
            given = field ? !isempty(facts.given_by[x.table][x.name].run) : x.name in facts.frame.set
            (isnothing(a) || isnothing(b)) && given && known isa _Built &&
                _built_refusal(s, x.name, known.value, "takes $(repr(known.value))", line)
            v = known isa _Unlike ? known : _Unlike("$(_said_taker(s, x.name, line)) is read after $place gives it " *
                "$(repr(known.value)). That is fixed when the method is built, and the run can leave the line out, so what the " *
                "name holds at the read is not known then. Give it a value before $place, or read it there")
        end
        _set_known!(facts, x.table, x.homes, x.name, v, _BoundName(home, facts.depth, line))
    end
end
const _BY_CONDITION, _BY_LOOP = "a line under a condition of the run", "a line in a loop of the run"

# Where the build of a method ends. The next method can run before it and after it, any number of times, so what this one
# leaves in a field of the state is not known there.
function _end_known!(facts)
    for (table, homes) in facts.bound, name in collect(keys(homes))
        value = table[name]
        facts.ended[name] = value
        value isa _Built || continue
        table[name] = _Unlike("`$name` is read before the call gives it a value. An earlier call can have left it with " *
            "$(repr(value.value)), which is fixed when the method is built, and the run does not hold that. Give `$name` a " *
            "value before the first line that reads it")
        homes[name] = _BoundName(homes[name].home, 0)
    end
    empty!(facts.changes)
    nothing
end
# An output that the method leaves with a value of the build has none in the run.
function _check_known_output(s, name::Symbol)
    facts = s.source.build
    # What an equation fixed, of the state itself or of one that it holds.
    fixed = get(() -> _held_named(s, name, _record_get(s.groups, name, name)), s.records, name)
    fixed isa _Built && !haskey(facts.ended, name) && throw(ArgumentError("the output `$name` is $(repr(fixed.value)), fixed " *
        "when the method is built, and the run has no value to give back for it. Leave it out of `outputs`"))
    haskey(facts.ended, name) || return
    value = facts.ended[name]
    throw(ArgumentError("the output `$name` " * (value isa _Unlike ? "can end as a value that is fixed when the method is " *
        "built, as `nothing` is" : "ends as $(repr(value.value)), which is fixed when the method is built") *
        ", and the run has no value to give back for it. Leave it out of `outputs`"))
end
