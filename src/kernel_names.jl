# The table of what can happen to a name.
#
# The text of an update is Julia, and a name means there what it means in Julia. The build has a quantity for each name,
# and some lines mean more in Julia than the quantities say. After `other = rng` Julia has one stream under two names, and
# the build has two quantities with equal values. A form of the text does not tell such a line from a right one: it goes
# by what the name holds and by what else is done with it. So it is asked of the finished method, where each argument
# stands for what its call gave and every name has its type.
#
# `_NAMES` is the table. A column is what happens to a name, a row is what the name holds, and a cell says what the build
# does with it:
#
# - `:built`: the quantities say what Julia does.
# - `:elsewhere`: another place of the build asks. The comment beside the cell says which one, and why there.
# - a rule: a function of the uses of all names (`_NameUses`) and of the bodies, which refuses the method in words or does
#   nothing. Two rows can have one rule, which is asked once.
#
# A further column is an entry of `_NAMES` with cells of its own, and a mark for its lines where the instructions do not
# show them.

# ---- The marks -----------------------------------------------------------

# The next instruction is a line of which the instructions alone do not say what Julia does with the names in it. The marks
# are asked and taken out before the named tuples are joined (`_ask_names!`), and no later part of the build sees one.
# `at` is the entry of `_BuildFacts.name_lines`.
struct _NameLine <: MethodInstruction
    at::Int
end
_each_write(f, ::_NameLine) = nothing

# What such a line does.
#
# - `values` are the values that it gives a second name, as in `other = rng`, `r = (; a=y)` and the default of an argument,
#   each a quantity or a record of them. Beside one of these, a value that the text copies is there as a `_CopyOf`. `left`
#   and `right` are the names of both sides in the text, and a side without a name in this update is empty. `to` has the
#   quantities that each value goes to, or none where the line writes a place that is no name. A `copy!` onto `other`, and
#   `other = (; key=rng.key, counter=rng.counter)`, copy the same quantities as `other = rng`, and give no second name.
# - `computed` are the quantities among them that stand in a named tuple which an equation of the state makes, as in
#   `ends = (; low, high)`. `ends.high` is `high`, whatever a line writes into `mine.high` after `mine = ends`: the field is
#   no place that two names share, and an array in it is one array. `states` are those of a state that stands in a named
#   tuple: its name there has a copy.
# - `bound` are the quantities of the names on the left that stand for another value from the line on. `z = y` binds `z`, and
#   `r.a = y` binds no name: it writes into what `r` stands for.
# - `renewed` are the places on the left that are no names, as `r.a`, each with how far inside the value that the line gives it
#   is: 0 for the place itself, and 1 for the fields of the named tuple in `r.a = (; b=1.0)`.
# - `into` says that the line writes into the value that its name stands for, as `z .= y` and `copy!(z, y)`. For `z = y .+ 1`
#   and `z .= y .+ 1` the build has the same instructions. `onto` is what a `copy!` writes. Where that is a named tuple, each field
#   gets a new value, and the array that the field had stays as it was.
# - `own` are the places on the left that get a copy of what they held, as `r.p` in `r = (; r..., p=copy(r.p))`. The build has no
#   instruction for that. From the line on such a place holds an array of its own.
# - `callers` says that the names on the left are arguments of the update, as in `set!(r, q) = (r = q)`. The line writes what the
#   call gave for `r`, as the manual says. Until the call ends `r` and `q` are one value. The caller's two are not.
# - `told` is the update that the line hands the value to, for the copy of an argument at a call (`_kernel_told!`). The text has
#   no such line.
struct _NameLineFacts
    values::Vector{Any}
    left::Vector{String}
    right::Vector{String}
    to::Vector{Vector{Symbol}}
    computed::Set{Symbol}
    states::Set{Symbol}
    bound::Vector{Symbol}
    renewed::Dict{Symbol,Int}
    into::Bool
    onto::Any
    own::Vector{Symbol}
    callers::Bool
    told::Union{Nothing,Symbol}
    update::Union{Nothing,Symbol}
    place::String
end
# The call of an update that has such `lines`: the mark is around the whole of it.
struct _NameCallFacts
    lines::Vector{Int}
end
# The line that begins a round of a loop with a part of the array `of` that the loop goes over (`_RoundLine`), which the text
# calls `said`. `column` is the variable of a loop over `eachcol` or `eachrow`, the `kind`. `back`: the line writes it back.
struct _RoundFacts
    of::Symbol
    column::Union{Nothing,Symbol}
    kind::Symbol
    said::String
    back::Bool
    update::Union{Nothing,Symbol}
    place::String
end
Base.@nospecializeinfer function _kernel_round!(s, line::MethodInstruction, @nospecialize(of), kind::Symbol, name::Union{Nothing,Symbol},
        said::String, back::Bool, place::String)
    isnothing(s.source.layouts) && return line
    # An entry of a list of named tuples is a row of a bank.
    of isa Symbol && of !== :self || return line
    column = kind === :entries ? nothing : _kernel_ref(s, name::Symbol)::Symbol
    lines, update = s.source.build.name_lines, _kernel_update(s)
    push!(lines, _RoundFacts(of, column, kind, said, back, isnothing(update) ? nothing : update.name, place))
    Sequence(_NameLine(length(lines)), line)
end
# `copy(x)` on the right side.
struct _CopyOf
    value::Any
end
function _name_line!(s, line::MethodInstruction, values::Vector{Any}, left::Vector{String}, right::Vector{String},
        to::Vector{Vector{Symbol}}, bound::Vector{Symbol}, place::String; renewed=Dict{Symbol,Int}(), into::Bool=false, onto=nothing,
        own::Vector{Symbol}=Symbol[], callers::Bool=false, told::Union{Nothing,Symbol}=nothing)
    lines, update = s.source.build.name_lines, _kernel_update(s)
    computed, states = Set{Symbol}(), Set{Symbol}()
    for x in values
        x isa _CopyOf && continue
        _read_inside(s.source, x, computed)
        _states_inside!(states, s, x)
    end
    right = String[isempty(a) ? a : something(_text_behind(s.source, x), a) for (x, a) in zip(values, right)]
    push!(lines, _NameLineFacts(values, left, right, to, computed, states, bound, renewed, into, onto, own, callers, told,
        isnothing(update) ? nothing : update.name, place))
    Sequence(_NameLine(length(lines)), line)
end
# The author's text of a value to which the syntax pass gave the name `x`, as `w'` in `(; a=w')`, and `nothing` for any other.
Base.@nospecializeinfer function _text_behind(ctx, @nospecialize(x))
    said = x isa Symbol ? get(ctx.build.said, x, nothing) : nothing
    text = said isa String ? match(r"^the value of `(.*)` in `", said) : nothing
    isnothing(text) ? nothing : String(only(text.captures)::AbstractString)
end
Base.@nospecializeinfer function _states_inside!(states, s, @nospecialize(x))
    x isa Union{Tuple,NamedTuple} || return
    _holds_state(s, x) ? union!(states, _record_slots(x)) : foreach(i -> _states_inside!(states, s, getfield(x, i)), 1:nfields(x))
end
# The line `left = right` between names, or the named tuple `left = (; ...)`. `values`, `left` and `right` belong together,
# one of each for each value that the line gives a name, and `targets` are the names that it gives values: one for each value,
# or one alone, whose `fields` they go to. A value is `nothing` where the text does not name one. A state that another state
# holds has a copy under a second name, as the manual says (the row `state` of `_NAMES`). A field of a named tuple to which
# the text gives no name starts with a dot.
Base.@nospecializeinfer function _kernel_second!(s, @nospecialize(targets::Tuple), values::Vector{Any}, left::Vector{String},
        right::Vector{String}, line::MethodInstruction, place::String=""; fields::Vector{Symbol}=Symbol[])
    isnothing(s.source.layouts) && return line
    isempty(fields) && (values = Any[_made_copy(s, t) ? _CopyOf(x) : x for (t, x) in zip(targets, values)])
    # A tuple is held by its entries, as a named tuple is by its fields: in `made = p` each of them has two names.
    hands(x) = x isa Union{Symbol,NamedTuple,Tuple} && x !== :self && x !== () && !_holds_state(s, x)
    kept = [i for i in eachindex(values) if hands(values[i]) || values[i] isa _CopyOf && hands(values[i].value)]
    all(i -> values[i] isa _CopyOf, kept) && empty!(kept)
    # What the names on the left stand for once the line is built.
    named = Any[t isa _Name ? _kernel_ref(s, t.name) : nothing for t in targets]
    slots(x) = x isa Union{Symbol,NamedTuple,Tuple} && x !== :self ? collect(Symbol, _record_slots(x)) : Symbol[]
    bound = reduce(vcat, map(slots, named); init=Symbol[])
    renewed = Dict{Symbol,Int}()
    foreach(t -> t isa _Name || _inside!(renewed, t, 0), targets)
    isempty(kept) && isempty(bound) && isempty(renewed) && return line
    to(i) = isempty(fields) ? slots(named[i]) : slots(_name_field(s, only(named), fields[i]))
    # A place, as in `z.p = copy(z.p)`, is no name.
    at(i) = isempty(fields) && isnothing(named[i]) ? slots(targets[i]) : to(i)
    own = Symbol[n for i in eachindex(values) if values[i] isa _CopyOf for n in intersect(at(i), slots(values[i].value))]
    _name_line!(s, line, values[kept], left[kept], right[kept], Vector{Symbol}[to(i) for i in kept], bound, place; renewed, own,
        callers=!isempty(targets) && all(t -> t isa _Name && _names_callers(s, t.name), targets))
end
# Whether `name` is an argument of the update whose text is being built, and stands for what the call gave. A default gives
# its argument a value of the call's own.
function _names_callers(s, name::Symbol)
    f = _kernel_update(s)
    !isnothing(f) && !_in_default(s) && (name in f.positional || name in f.keywords) && name ∉ f.locals && haskey(s.arguments, name)
end
_in_default(s) = (default = s.source.build.default; !isnothing(default) && default[2] == length(s.active))
# The finished call `body` of an update. The lines after the first `before` marks are its own and those of the calls in it.
function _names_until!(s, body::MethodInstruction, before::Int)
    lines = s.source.build.name_lines
    ended = Set{Int}(i for x in @view(lines[before+1:end]) if x isa _NameCallFacts for i in x.lines)
    own = [i for i in before+1:length(lines) if lines[i] isa _NameLineFacts && lines[i].callers && i ∉ ended]
    isempty(own) && return body
    push!(lines, _NameCallFacts(own))
    Sequence(_NameLine(length(lines)), body)
end
function _inside!(found, @nospecialize(x), far::Int)
    x === :self || (x isa Symbol ? (found[x] = far) :
        x isa Union{Tuple,NamedTuple} && foreach(i -> _inside!(found, getfield(x, i), far + 1), 1:nfields(x)))
    found
end
_name_field(s, x::NamedTuple, field::Symbol) = isdefined(x, field) ? getfield(x, field) : nothing
_name_field(s, x::Symbol, field::Symbol) = get(s.source.projections, x => field, nothing)
_name_field(s, x, field::Symbol) = nothing
# Whether the target `t` is a name that the syntax pass gave the value of `copy(x)`. The line of such a name copies `x`.
Base.@nospecializeinfer function _made_copy(s, @nospecialize(t))
    t isa _Name && _is_made_name(s, t.name) || return false
    made = _kernel_update(s).made
    _says_copy(last(made[findfirst(m -> first(m) === t.name, made)]))
end
function _says_copy(text)
    x = text isa AbstractString ? Meta.parse(text; raise=false) : nothing
    Meta.isexpr(x, :call, 2) && string(first(x.args)) in ("copy", "deepcopy", "Base.copy", "Base.deepcopy")
end
# The same between names. The text has no name for a value whose name on the left is one of the syntax pass.
Base.@nospecializeinfer _kernel_second!(s, @nospecialize(targets::Tuple), @nospecialize(values::Tuple), left::Tuple,
        right::Tuple, line::MethodInstruction, place::String="") =
    _kernel_second!(s, targets, Any[getfield(values, i) for i in 1:nfields(values)],
        String[_is_made_name(s, Symbol(l)) ? "" : l for l in left], collect(String, right), line, place)
# A line that writes into what its name stands for: into `onto` where the line is a `copy!`.
Base.@nospecializeinfer _kernel_into!(s, line::MethodInstruction, place::String="", @nospecialize(onto=nothing)) =
    isnothing(s.source.layouts) ? line : _name_line!(s, line, Any[], String[], String[], Vector{Symbol}[], Symbol[], place;
        into=true, onto)

# The line that gives the argument `name` of `f` the value `slot` of the call. In Julia the name is a second one for the
# caller's array, as `z` after `z = y`, so the line has the mark of such a line (`_writes_under_two_names`). What the call
# gave has its name from the finished method, which knows the fields of a named tuple.
function _kernel_told!(s, @nospecialize(f::_KernelRoutine), name::Symbol, slot::Symbol, line::Assign)
    isnothing(s.source.layouts) && return line
    dest = line.destination
    _name_line!(s, line, Any[slot], [String(name)], [""], [[dest]], [dest], ""; told=f.name)
end
# The name of such a copy.
_told_copy(x::Assign) = x.destination
_told_copy(x::Sequence) = _told_copy(last(x.instructions)::Assign)
# The name that a refusal gives the place `t` which takes a result of a call: a field, or a value of the state.
Base.@nospecializeinfer _said_target(s, @nospecialize(t)) = t isa Symbol && t !== :self ? _said_bare(s.source, t) : ""

# `x` as it was before the marks.
_without_names(x::MethodInstruction) = x
function _without_names(x::Sequence)
    steps = x.instructions
    length(steps) == 2 && first(steps) isa _NameLine && return _without_names(last(steps))
    Sequence(MethodInstruction[_without_names(i) for i in steps if !(i isa _NameLine)])
end
_without_names(x::Choose) = Choose(x.condition, _without_names(x.yes), _without_names(x.no))
_without_names(x::Repeat) = Repeat(x.count, _without_names(x.body), x.index)
_without_names(x::While) = While(x.condition, _without_names(x.body), isnothing(x.test) ? nothing : _without_names(x.test))

# ---- What the method does with its names ---------------------------------

struct _NameUses{C}
    ctx::C
    whole::Dict{Symbol,Symbol}                    # a field of a value => that value (`_wholes`)
    lines::Vector{Tuple{Int,Vector{Pair{Symbol,Symbol}}}} # each line that gives a second name: its entry, and what it copies
    drawn::Set{Symbol}                            # the counters that a draw moves on
    read::Set{Symbol}                             # what is read by anything but such a line, by itself or through equations
    back::Vector{Symbol}                          # the outputs that the caller selected
    counters::Set{Symbol}                         # the counters of streams
    keys::Dict{Symbol,Symbol}                     # the counter of a stream that a line hands on field by field => its key
    calls::Vector{Tuple{Vector{Int},MethodInstruction}} # each call that has lines of its own with an argument on the left
    own::Union{Nothing,Vector{Int}}               # in the uses of one such call alone: these lines
    numbers::Set{Symbol}                          # the counters that are read by themselves, which are numbers
end
_NameUses(ctx, whole, counters, own) = _NameUses(ctx, whole, Tuple{Int,Vector{Pair{Symbol,Symbol}}}[], Set{Symbol}(), Set{Symbol}(),
    Symbol[], counters, Dict{Symbol,Symbol}(), Tuple{Vector{Int},MethodInstruction}[], own, Set{Symbol}())
# The caller reads the outputs that it selected, each a value of `outputs`.
function _NameUses(ctx, bodies, outputs; own=nothing)
    u = _NameUses(ctx, _wholes(ctx), _stream_counters(ctx), own)
    foreach(body -> _streams_handed!(u, body), bodies)
    isnothing(own) && foreach(n -> _output_read!(u.back, get(outputs, n, n)), something(ctx.build.given_back, ()))
    reads = copy(u.back)
    foreach(body -> _uses!(u, reads, body), bodies)
    # Whoever reads the counter as a number reads what the stream is made from, and not the stream.
    for n in u.numbers, d in _dependencies(ctx, n)
        d === get(u.whole, n, nothing) ? append!(reads, _dependencies(ctx, d)) : push!(reads, d)
    end
    while !isempty(reads)
        n = pop!(reads)
        n in u.read && continue
        push!(u.read, n)
        for d in _dependencies(ctx, n)
            # The key of a stream says nothing about its place, so whoever reads it does not read the stream.
            get(ctx.projections, d => :key, nothing) === n && _is_stream_quantity(ctx, d) || push!(reads, d)
        end
    end
    u
end
_dependencies(ctx, n::Symbol) = _declared(ctx, n) ? _quantity(ctx, n).dependencies : ()
_uses!(u, reads, x::MethodInstruction) = (_joining(u.ctx, n -> (push!(reads, n); n), x); nothing)
_uses!(u, reads, x::Assign) = push!(x.source in u.counters && x.destination ∉ u.counters ? u.numbers : reads, x.source)
# A value that is computed early is no read of its own.
_uses!(u, reads, ::Materialize) = nothing
function _uses!(u, reads, x::Transition)
    for n in x.inputs
        n in u.counters && n ∉ x.outputs && !_reads_key(u, n, x.inputs) ? push!(u.numbers, n) : push!(reads, n)
    end
    foreach(n -> n in x.inputs && push!(u.drawn, n), x.outputs)
end
# Beside the key the counter is the stream. Of a stream that no line hands on the build may not know the key.
_reads_key(u, n::Symbol, inputs) = haskey(u.whole, n) ? get(u.ctx.projections, u.whole[n] => :key, nothing) in inputs :
    !haskey(u.keys, n) || u.keys[n] in inputs
function _uses!(u, reads, x::Sequence)
    line = _marked_line(x)
    isnothing(line) && return foreach(i -> _uses!(u, reads, i), x.instructions)
    at, i = line
    facts = u.ctx.build.name_lines[at]
    facts isa _RoundFacts && return _uses!(u, reads, i)
    if facts isa _NameCallFacts
        isnothing(u.own) && push!(u.calls, (facts.lines, i))
        return _uses!(u, reads, i)
    end
    isempty(facts.values) && return _uses!(u, reads, i)
    pairs = _handed(i)
    push!(u.lines, (at, pairs))
    # The caller's two values are apart once the call has ended (`_NameLineFacts`).
    _ended(u, at) && return append!(reads, Symbol[last(p) for p in pairs])
    # A value of `copy(x)` beside another one is read. The line can also take the counter of a stream as a number.
    for ((_, n), side) in zip(pairs, _sides(u, facts, pairs))
        isnothing(side) ? push!(reads, n) : _is_number_of(u, facts, n, side) && push!(u.numbers, n)
    end
end
_ended(u::_NameUses, at::Int) = u.ctx.build.name_lines[at].callers && at ∉ something(u.own, ())
# The counters of the streams that the method has: the field of a quantity, of which the build can know nothing else yet, or
# beside the key in what a line hands on.
function _stream_counters(ctx)
    found = Set{Symbol}(n for ((_, field), n) in ctx.projections if field === :counter && !_is_stream_quantity(ctx, n))
    for line in ctx.build.name_lines
        line isa _NameLineFacts && foreach(x -> _values_in!(Dict{Symbol,String}(), found, x isa _CopyOf ? x.value : x), line.values)
    end
    found
end
# With the counter and the key of each stream that a line hands on, and of the name that gets it, as `rng` and `t` in
# `t = rng`: `t.counter` is a number too.
_streams_handed!(u::_NameUses, ::MethodInstruction) = nothing
_streams_handed!(u::_NameUses, x::Choose) = (_streams_handed!(u, x.yes); _streams_handed!(u, x.no))
_streams_handed!(u::_NameUses, x::Repeat) = _streams_handed!(u, x.body)
_streams_handed!(u::_NameUses, x::While) = (isnothing(x.test) || _streams_handed!(u, x.test); _streams_handed!(u, x.body))
function _streams_handed!(u::_NameUses, x::Sequence)
    line = _marked_line(x)
    isnothing(line) && return foreach(i -> _streams_handed!(u, i), x.instructions)
    at, i = line
    facts = u.ctx.build.name_lines[at]
    facts isa Union{_NameCallFacts,_RoundFacts} && return _streams_handed!(u, i)
    isempty(facts.values) && return
    pairs = _handed(i)
    sides = _sides(u, facts, pairs)
    for ((d, n), side) in zip(pairs, sides)
        isnothing(side) && continue
        handed = _keys_in!(Dict{Symbol,Symbol}(), facts.values[first(side)])
        merge!(u.keys, handed)
        haskey(handed, n) || continue
        push!(u.counters, d)
        # The name gets the key from the same value of the line.
        key = findfirst(k -> last(pairs[k]) === handed[n] && !isnothing(sides[k]) && first(sides[k]) == first(side), eachindex(pairs))
        isnothing(key) || (u.keys[d] = first(pairs[key]))
    end
end
# The counter of each stream that `x` is or holds field by field => its key.
Base.@nospecializeinfer function _keys_in!(found, @nospecialize(x))
    x isa NamedTuple || return found
    counter, key = _name_field(nothing, x, :counter), _name_field(nothing, x, :key)
    counter isa Symbol && key isa Symbol ? (found[counter] = key) : foreach(i -> _keys_in!(found, getfield(x, i)), 1:nfields(x))
    found
end
# Whether a line hands on `n`, the counter of a stream, by itself, as in `at = rng.counter`: a number, and not the stream.
function _is_number_of(u::_NameUses, line::_NameLineFacts, n::Symbol, (k, _)::Tuple{Int,String})
    n in u.counters || return false
    streams = Set{Symbol}()
    haskey(_values_in!(Dict{Symbol,String}(), streams, line.values[k]), n) && n ∉ streams
end
_uses!(u, reads, ::_NameLine) = nothing
# The value of the line that each of the `pairs` it copies is, or is in: its number, and the path to it. `nothing` where the
# text copies the value.
function _sides(u::_NameUses, line::_NameLineFacts, pairs, streams=nothing)
    found = [_values_in!(Dict{Symbol,String}(), streams, x isa _CopyOf ? x.value : x) for x in line.values]
    # The line can hand on a whole value and copy its fields.
    for (_, n) in pairs, values in found
        haskey(values, n) && continue
        m, path = n, ""
        while haskey(u.whole, m) && !haskey(values, m)
            of = u.whole[m]
            path = ".$(last(findfirst(==(m), u.ctx.projections)))$path"
            m = of
        end
        haskey(values, m) && (values[n] = values[m] * path)
    end
    map(eachindex(pairs)) do i
        (d, n) = pairs[i]
        sides = findall(values -> haskey(values, n), found)
        isempty(sides) && return nothing
        # The line can hand one value on twice, as in `a, b = y, y`. Where it writes no names, it copies them in the order of
        # the text.
        k = findfirst(k -> d in line.to[k], sides)
        k = sides[something(k, min(count(j -> last(pairs[j]) === n, 1:i), length(sides)))]
        line.values[k] isa _CopyOf || n in line.states ? nothing : (k, found[k][n])
    end
end
# The entry of a line with a mark, and the line. `nothing` for another sequence.
_marked_line(x::Sequence) = length(x.instructions) == 2 && first(x.instructions) isa _NameLine ?
    (first(x.instructions).at, last(x.instructions)) : nothing
_uses!(u, reads, x::Choose) = (push!(reads, x.condition); _uses!(u, reads, x.yes); _uses!(u, reads, x.no))
_uses!(u, reads, x::Repeat) = (push!(reads, x.count); _uses!(u, reads, x.body))
_uses!(u, reads, x::While) = (push!(reads, x.condition); isnothing(x.test) || _uses!(u, reads, x.test); _uses!(u, reads, x.body))
# What a line between names copies: each name that it gives a value, with the one that had this value before the line, also
# where the line takes it through a name between the two.
function _handed(x::MethodInstruction)
    given, from = Symbol[], Dict{Symbol,Symbol}()
    _handed!(given, from, x)
    Pair{Symbol,Symbol}[d => from[d] for d in given if from[d] !== d]
end
# The names to which it gives the value that they have, as `w` in `w, a = w, b`.
function _handed_itself(x::MethodInstruction)
    given, from = Symbol[], Dict{Symbol,Symbol}()
    _handed!(given, from, x)
    filter(d -> from[d] === d, given)
end
_handed!(given, from, ::MethodInstruction) = nothing
_handed!(given, from, x::Sequence) = foreach(i -> _handed!(given, from, i), x.instructions)
_handed!(given, from, x::Assign) = _handed!(given, from, (x.destination,), (x.source,))
_handed!(given, from, x::Union{Publish,CopyFields}) = _handed!(given, from, x.destinations, x.sources)
function _handed!(given, from, destinations, sources)
    values = Symbol[get(from, n, n) for n in sources]
    for (d, n) in zip(destinations, values)
        haskey(from, d) || push!(given, d)
        from[d] = n
    end
end

_output_read!(reads, @nospecialize(x)) = x isa Symbol ? x !== :self && push!(reads, x) :
    x isa Union{Tuple,NamedTuple} && foreach(i -> _output_read!(reads, getfield(x, i)), 1:nfields(x))
# Whether a caller that selected no outputs finds the value of `n` after the method: an input, or what an equation of the
# states makes or reads, or a field of one.
function _comes_back(u::_NameUses, n::Symbol)
    isnothing(u.ctx.build.given_back) && isnothing(u.own) || return false
    n in u.ctx.entries || n in u.ctx.build.placed || haskey(u.whole, n) && _comes_back(u, u.whole[n])
end

# ---- A stream with two names ---------------------------------------------

# In Julia `other = rng` gives one stream a second name, and a draw under either moves it on. Here each name has a copy. A
# draw under one leaves the other where it was: the next draw there gives the same number again, or the caller gets back a
# stream that has not moved and draws the same numbers in the next call. Neither is seen in the numbers of one call. So a
# draw from a stream of which another name is used as well refuses the method. Whether a name is one of the stream is asked
# where the method draws (`_names_at_draws`): in `rng, mate = mate, rng` each stream has one name after the line. Whether that
# other name is used before the draw or after it is not asked. The counter by itself, as in `at = rng.counter` or
# `2 * rng.counter`, is a number and no use of the stream. Whether it is read too late is asked line by line
# (`_writes_under_two_names`).
#
# A stream stands here for its counter, which a draw writes and whose quantity it has also where the build holds the
# stream field by field. A stream that no line has taken apart stands for itself.
_place_of_stream(ctx, n::Symbol) = get(ctx.projections, n => :counter, n)
_is_stream_quantity(ctx, n::Symbol) = haskey(ctx.projections, n => :counter) && haskey(ctx.projections, n => :key) ||
    _declared(ctx, n) && _has_stream_fields(_whole_type(ctx, n; spare=true))
# The values that a line hands on with `x`, each by its quantity, with its path from `x`: `x` itself and what is in its
# fields, or in the entries of a tuple, where the path has `.1` for `[1]` (`_entries_said`). With `streams`, a stream that is
# held field by field is its counter, and is noted there.
function _values_in!(found, streams, @nospecialize(x), path::String="")
    if x isa Symbol
        x === :self || (found[x] = path)
    elseif x isa NamedTuple
        counter = _name_field(nothing, x, :counter)
        if !isnothing(streams) && isdefined(x, :key) && counter isa Symbol
            found[counter] = path
            push!(streams, counter)
        else
            for f in _julia_names(fieldnames(typeof(x)))
                _values_in!(found, streams, getfield(x, f), "$path.$f")
            end
        end
    elseif x isa Tuple
        foreach(i -> _values_in!(found, streams, getfield(x, i), "$path.$i"), 1:nfields(x))
    end
    found
end
# One value under two names: `new` has it from `old`, in a line of `update`.
const _NameLink = @NamedTuple{new::Symbol, old::Symbol, update::Union{Nothing,Symbol}, place::String}
function _streams_with_two_names(u::_NameUses, bodies)
    known_streams = Dict{Symbol,Bool}()
    _ask_streams(u, bodies, known_streams)
    foreach(((own, body),) -> _ask_streams(_NameUses(u.ctx, (body,), Dict{Symbol,Any}(); own), (body,), known_streams), u.calls)
end
# `known_streams`: the names that were asked already, each with whether it is a stream.
function _ask_streams(u::_NameUses, bodies, known_streams::Dict{Symbol,Bool})
    isempty(u.lines) && return
    ctx = u.ctx
    said = Dict{Tuple{Symbol,Union{Nothing,Symbol}},String}()     # the name that an update has for a stream
    links, streams = _NameLink[], Set{Symbol}()
    # The lines repeat the names, and the answer can go through every rule of the build that leads to a name.
    is_stream(n) = get!(() -> _is_stream_quantity(ctx, n), known_streams, n)
    for (at, pairs) in u.lines
        _ended(u, at) && continue
        line = ctx.build.name_lines[at]
        # An argument of an update that draws from it is the caller's stream itself. The copy of any other argument ends with
        # the call, so there the order of the lines decides (`_writes_under_two_names`).
        isnothing(line.told) || continue
        for ((d, n), side) in zip(pairs, _sides(u, line, pairs, streams))
            (isnothing(side) || _is_number_of(u, line, n, side)) && continue
            (k, path) = side
            stream = n in u.counters || is_stream(d) || is_stream(n)
            path = chopsuffix(path, ".counter")
            d, n = _place_of_stream(ctx, d), _place_of_stream(ctx, n)
            d === n && continue
            stream && push!(streams, n)
            push!(links, (new=d, old=n, update=line.update, place=line.place))
            isempty(line.left[k]) || get!(said, (d, line.update), line.left[k] * path)
            isempty(line.right[k]) || get!(said, (n, line.update), line.right[k] * path)
        end
    end
    # The build can know of one of the two alone that it is a stream.
    known = -1
    while known != length(streams)
        known = length(streams)
        for l in links
            (l.new in streams || l.old in streams) && push!(streams, l.new, l.old)
        end
    end
    filter!(l -> l.old in streams, links)
    isempty(links) && return
    behind = _names_behind(links)
    names = sort!(collect(keys(behind)))
    used(n) = n in u.read || get(u.whole, n, n) in u.read || _comes_back(u, n)
    # The walk is asked where the lines alone would refuse the method.
    asked = [(drawn, other) for drawn in names for other in names if
        drawn !== other && drawn in u.drawn && used(other) && !isdisjoint(behind[drawn], behind[other])]
    isempty(asked) && return
    at_draws = _names_at_draws(u, bodies)
    filter!(in(at_draws), asked)
    # The words name a line that gives one of the two its name. Of several, they take one that the text names on both
    # sides, then one between the two names themselves, and then the one that names the stream of the draw: an update that is
    # called twice has such a name in each call.
    best, words = typemax(Int), nothing
    for (drawn, other) in asked, l in links
        l.new === drawn || l.new === other || continue
        unnamed = count(n -> startswith(get(said, (n, l.update), "."), '.'), (l.new, l.old))
        rank = 4 * unnamed + 2 * (l.old !== drawn && l.old !== other) + (l.new !== drawn)
        rank < best || continue
        best, words = rank, (l, drawn, other)
    end
    isnothing(words) && return
    link, drawn, other = words
    text(n) = get(() -> _said_stream(u, n), said, (n, link.update))
    old, a = _name_in_text(text, links, link.old)
    throw(ArgumentError(_second_stream_said(link.update, a, text(link.new), drawn === link.new ? 2 : drawn === old ? 1 : 0,
        other === link.new ? 2 : other === old ? 1 : 0) * _said_at(link.place)))
end
# `n` with its name in the text, `text(n)`. A value to which the text gives no name, as what an update returns, goes by the
# name that it had before, one line of `links` or more back.
function _name_in_text(text, links, n::Symbol)
    m, seen = n, Symbol[]
    while m ∉ seen
        said = text(m)
        Base.isidentifier(first(eachsplit(said, '.'))) && return m, said
        push!(seen, m)
        k = findfirst(l -> l.new === m, links)
        isnothing(k) || (m = links[k].old)
    end
    n, text(n)
end
# Each name of `links` => the names that it can have its value from, over any number of lines, itself among them. Two names
# can stand for one value where these have one in common.
function _names_behind(links::Vector{_NameLink})
    from = Dict{Symbol,Vector{Symbol}}()
    for l in links
        push!(get!(Vector{Symbol}, from, l.new), l.old)
        get!(Vector{Symbol}, from, l.old)
    end
    Dict{Symbol,Set{Symbol}}(n => begin
        found, pending = Set{Symbol}(), Symbol[n]
        while !isempty(pending)
            m = pop!(pending)
            m in found && continue
            push!(found, m)
            append!(pending, from[m])
        end
        found
    end for n in keys(from))
end
# The name of a stream that no line of the update names: that of the value which has the counter.
_said_stream(u::_NameUses, n::Symbol) = String(chopprefix(_said_bare(u.ctx, get(u.whole, n, n)), "the field `counter` of "))
# `a` is the name that the stream had, and `b` the one that a line gave it. The method draws from the one of the two that
# `drawn` says and uses the one that `other` says, or a third name where that is 0.
function _second_stream_said(update, a::String, b::String, drawn::Int, other::Int)
    quoted(x) = startswith(x, '.') ? "the field `$(x[2:end])` of a named tuple that the call makes" :
        Base.isidentifier(first(eachsplit(x, '.'))) ? "`$x`" : x
    one(i) = i == 0 ? "another name of that stream" : quoted((a, b)[i])
    "$(isnothing(update) ? "a line" : "`$update`") gives the stream $(quoted(a)) a second name, $(quoted(b)), and the " *
        "method draws from $(one(drawn)) and uses $(one(other)) as well. In Julia both names are one stream. Here " *
        "each has a copy, and a draw under one name does not move the other on: later draws would give the same numbers " *
        "again. Draw from $(quoted(a)) under that name alone, and give an update that name too. For a second stream that " *
        "gives equal numbers on purpose, take a copy where $(quoted(b)) gets its value, `copy($a)`"
end

# ---- A write under one of two names --------------------------------------

# In Julia `z = y` gives one array a second name, and `z[1] = 9.0` is seen under both. Here `z` has a copy, and `y` stays as
# it was. The same for `r = (; a=y)`, for `t = y'` and `t = vec(y)`, which show what `y` holds, and for a field: after
# `t = z`, where `z` is a named tuple, `t.b = 9.0` is a write into `z` too.
#
# So the method is walked in the order of its lines, with all ways through its branches and loops. The walk knows which
# names can stand for one value, and which of them have missed a write that was made under another one. A read of a name
# that has missed one refuses the method, and so does giving it back to the caller. A new value for the name ends that. A
# second name that is only read, or read before the write alone, is built.
#
# A place here is a quantity. For a field that one of the names has a quantity for and the other has none, the other has a
# place of the name `z.b`.

# How two places can stand for one value. They are one field of one named tuple, so that `t.b = 9.0` is seen under both, and
# `levels` counts the named tuples around the place that both names have: `t.a.b` and `z.a.b` have two after `t = z`, and one
# after `t.a = z.a`, where a new value for `t.a` is not seen in `z`. With none they hold one array: a write into it is seen
# under both, and another array for one of them is not.
struct _SameValue
    levels::Int
    link::Int                        # the line that made them so (`_NameWalk.links`)
end
# The write that a place has missed.
struct _Missed
    written::Symbol                  # the place that was written
    name::Symbol                     # the one that missed it: a line can have given its value on since
    link::Int
    into::Bool                       # whether the write went into an array, and did not put another one in its place
end
struct _Known
    same::Dict{Symbol,Dict{Symbol,_SameValue}}
    missed::Dict{Symbol,_Missed}
    held::Set{Symbol}                # the names with an equation that hold what a statement gave them (`_Gaps`)
    # Those that hold it on one way to come here, and have the value of their equation on another. What a read of one misses
    # on either way stands in `missed` under its own name: a write that only the first way has is none that the equation misses.
    either::Set{Symbol}
    own::Set{Symbol}                 # the names whose table in `same` belongs to this way alone (`_own_table!`)
    anew::Set{Symbol}                # the arrays that a loop goes over and that have another value since it began
end
_Known() = _Known(Dict{Symbol,Dict{Symbol,_SameValue}}(), Dict{Symbol,_Missed}(), (Set{Symbol}() for _ in 1:4)...)
# The two share the tables of `same`. A loop and a choice copy all that is known, and write into few of them.
function Base.copy(at::_Known)
    empty!(at.own)
    _Known(copy(at.same), copy(at.missed), copy(at.held), copy(at.either), Set{Symbol}(), copy(at.anew))
end
# The table of `n` in `at.same`, to write into. Nothing else writes into one.
function _own_table!(at::_Known, n::Symbol)
    n in at.own && return at.same[n]
    push!(at.own, n)
    at.same[n] = haskey(at.same, n) ? copy(at.same[n]) : Dict{Symbol,_SameValue}()
end
# Either of two ways to come here. Whether that adds to `at` what it did not have.
function _either!(w, at::_Known, other::_Known)
    size(at) = (sum(length, values(at.same); init=0), sum(d -> sum(x -> x.levels, values(d); init=0), values(at.same); init=0),
        length(at.missed), length(at.either), length(at.anew))
    before = size(at)
    either = filter(n -> _has_equation(w, n) && !(n in at.held && n in other.held),
        union(at.held, at.either, other.held, other.either))
    behind = Pair{Symbol,_Missed}[]
    for n in either, way in (at, other)
        x = _missed_behind(w, way, n, false)
        isnothing(x) || push!(behind, n => x)
    end
    for (n, d) in other.same, (m, x) in d
        _same!(at, n, m, x)
    end
    foreach(((n, x),) -> get!(at.missed, n, x), other.missed)
    foreach(((n, x),) -> get!(at.missed, n, x), behind)
    intersect!(at.held, other.held)
    union!(at.either, either)
    union!(at.anew, other.anew)
    before != size(at)
end
function _same!(at::_Known, n::Symbol, m::Symbol, x::_SameValue)
    n === m && return
    for (a, b) in ((n, m), (m, n))
        haskey(at.same, a) && haskey(at.same[a], b) && at.same[a][b].levels >= x.levels || (_own_table!(at, a)[b] = x)
    end
end
function _part!(at::_Known, n::Symbol, m::Symbol)
    for (a, b) in ((n, m), (m, n))
        haskey(at.same, a) && haskey(at.same[a], b) && delete!(_own_table!(at, a), b)
    end
end
_same_as(at::_Known, n::Symbol) = haskey(at.same, n) ? collect(at.same[n]) : Pair{Symbol,_SameValue}[]

# A line that gives `new` the value of `old`, as the text has the two: `left` and `right` are the names that the line has for
# the whole value, and `path` leads from it to the place. `made` is the text of a line that computes, as `y'`.
struct _ValueLink
    new::Symbol
    old::Symbol
    left::String
    right::String
    path::String
    made::Bool
    callers::Bool                    # whether the line gives an argument the value (`_NameLineFacts`)
    told::Union{Nothing,Symbol}      # the update that it hands the value to
    update::Union{Nothing,Symbol}
    place::String
    equation::Bool                   # whether it is an equation of the state, and no line of the method
    inside::Bool                     # whether `new` is a field of a named tuple that the text makes (`_each_made`)
    round::Union{Nothing,Symbol}     # `:eachcol` or `:eachrow` where `new` is the variable of such a loop over `right`
end
_ValueLink(new, old, left, right, path, made, callers, told, update, place, equation, inside) =
    _ValueLink(new, old, left, right, path, made, callers, told, update, place, equation, inside, nothing)
struct _NameWalk{U}
    uses::U
    readers::Dict{Symbol,Vector{Symbol}}          # a name => those whose equation reads it
    whole::Dict{Symbol,Symbol}                    # the place of a field => the value that it is a field of
    fields::Dict{Symbol,Dict{Symbol,Symbol}}      # a named tuple => its fields that have a place, each with it
    kinds::Dict{Symbol,Symbol}                    # `_name_kind`
    links::Vector{_ValueLink}
    said::Dict{Tuple{Symbol,Union{Nothing,Symbol}},String} # a place, in an update => the text for it
    arrays::Bool                                  # whether a line of the method writes into an array
    deepest::Int                                  # how many fields deep a place can stand (`_same_fields!`)
    above::Dict{Symbol,Int}                       # how far inside the value that the line at hand gives a name or a field a place is
    shown::Dict{Symbol,Vector{Pair{Symbol,Int}}}  # an equation => the values that it shows, each with its link (`_shown_by_equation`)
    by_line::IdDict{Any,Vector{Tuple{Symbol,Symbol,Int}}} # a line => the same (`_shown_by_line`), for the next round of a loop
    # The counters of the streams from which the method draws, each with those that are one stream with it there. A walk that
    # notes them refuses nothing (`_names_at_draws`). `nothing` in any other walk.
    draws::Union{Nothing,Set{Tuple{Symbol,Symbol}}}
    rounds::Set{Symbol}                           # the arrays that a loop goes over (`_RoundFacts`)
end
function _NameWalk(u::_NameUses, arrays::Bool, draws=nothing)
    ctx = u.ctx
    readers, fields = Dict{Symbol,Vector{Symbol}}(), Dict{Symbol,Dict{Symbol,Symbol}}()
    for q in ctx.quantities
        isnothing(q.kernel) || foreach(n -> push!(get!(Vector{Symbol}, readers, n), q.name), q.dependencies)
    end
    for ((x, field), slot) in ctx.projections
        get(u.whole, slot, nothing) === x && (get!(Dict{Symbol,Symbol}, fields, x)[field] = slot)
    end
    whole = copy(u.whole)
    # The value that a line gets for a named tuple whose fields stand by themselves (`_pack!`) has these fields.
    for (record, name) in ctx.packs
        record isa NamedTuple && _pack_fields!(fields, whole, name, record)
    end
    # A value can come through names that have it deeper than any line reads it.
    deepest = 2 * maximum(n -> _depth(whole, n), keys(whole); init=0) + 4
    _NameWalk(u, readers, whole, fields, Dict{Symbol,Symbol}(), _ValueLink[],
        Dict{Tuple{Symbol,Union{Nothing,Symbol}},String}(), arrays, deepest, Dict{Symbol,Int}(), Dict{Symbol,Vector{Pair{Symbol,Int}}}(),
        IdDict{Any,Vector{Tuple{Symbol,Symbol,Int}}}(), draws, Set{Symbol}(x.of for x in ctx.build.name_lines if x isa _RoundFacts))
end
Base.@nospecializeinfer function _pack_fields!(fields, whole, name::Symbol, @nospecialize(record::NamedTuple))
    places = get!(Dict{Symbol,Symbol}, fields, name)
    for i in 1:nfields(record)
        field, x = fieldname(typeof(record), i), getfield(record, i)
        if x isa Symbol
            places[field] = x
        elseif x isa NamedTuple
            place = Symbol(name, '.', field)
            places[field], whole[place] = place, name
            _pack_fields!(fields, whole, place, x)
        end
    end
end
_depth(whole, n::Symbol) = haskey(whole, n) ? 1 + _depth(whole, whole[n]) : 0
const _NO_PLACES = Dict{Symbol,Symbol}()
_places_in(w::_NameWalk, n::Symbol) = get(w.fields, n, _NO_PLACES)
function _place_at!(w::_NameWalk, n::Symbol, field::Symbol)
    get!(get!(Dict{Symbol,Symbol}, w.fields, n), field) do
        place = Symbol(n, '.', field)
        w.whole[place] = n
        place
    end
end
# What `n` holds, a row of `_NAMES`: a named tuple, an array or what can hold one, a number or a value without an array in it,
# another value with fields, or `:unknown` where nothing says it.
function _name_kind(w::_NameWalk, n::Symbol)
    get!(w.kinds, n) do
        T = _type_at_end(w, n)
        T <: NamedTuple ? :named_tuple : !(isconcretetype(T) || T <: AbstractArray) ? :unknown :
            _holds_no_array(T) ? :number : T <: Union{AbstractArray,Tuple} ? :array : :factor
    end
end
# The build has a value for each name by the end. A name of a method that is refused for a missing layout can have none.
function _type_at_end(w::_NameWalk, n::Symbol)
    ctx = w.uses.ctx
    haskey(ctx.layouts.values, n) && return typeof(ctx.layouts.values[n])
    T = _declared(ctx, n) ? _made_type(ctx, n) : Any
    T === Union{} && return Any
    T === Any && haskey(w.whole, n) || return T
    of = w.whole[n]
    T, field = _type_at_end(w, of), findfirst(==(n), _places_in(w, of))
    !isnothing(field) && isconcretetype(T) && T <: NamedTuple && hasfield(T, field) ? fieldtype(T, field) : Any
end
_has_equation(w::_NameWalk, n::Symbol) = _declared(w.uses.ctx, n) && !isnothing(_quantity(w.uses.ctx, n).kernel)
_kind_of_either(w::_NameWalk, d::Symbol, n::Symbol) = (k = _name_kind(w, n); k === :unknown ? _name_kind(w, d) : k)

# Two names of one value have the same fields. A field that one of them has a place for gets one under the other. Where
# lines give a name what stands in a field of it, as `r = r.next`, this has no end but `deepest`.
function _same_fields!(w::_NameWalk, d::Symbol, n::Symbol)
    d === n && return false
    max(_depth(w.whole, d), _depth(w.whole, n)) >= w.deepest && return false
    grown = false
    for field in union(keys(_places_in(w, d)), keys(_places_in(w, n)))
        grown |= !haskey(_places_in(w, d), field) || !haskey(_places_in(w, n), field)
        grown |= _same_fields!(w, _place_at!(w, d, field), _place_at!(w, n, field))
    end
    grown
end

# The write that a read of `n` misses, by itself or through equations, or `nothing`. `parts`: with its fields. A field that is
# read of a named tuple is read without the others.
function _missed_behind(w::_NameWalk, at::_Known, n::Symbol, parts::Bool=true, seen=Set{Symbol}())
    haskey(at.missed, n) && return at.missed[n]
    n in seen && return nothing
    push!(seen, n)
    if parts
        for p in values(_places_in(w, n))
            found = _missed_behind(w, at, p, true, seen)
            isnothing(found) || return found
        end
    end
    (n in at.held || n in at.either || !_has_equation(w, n)) && return nothing
    for d in _quantity(w.uses.ctx, n).dependencies
        found = _missed_behind(w, at, d, get(w.whole, n, nothing) !== d, seen)
        isnothing(found) || return found
    end
    nothing
end
function _asks!(w::_NameWalk, at::_Known, names)
    for n in names
        x = _missed_behind(w, at, n)
        isnothing(x) || _refuses!(w, x, n, false)
    end
end
# `m` misses the write to `d`, with all its fields.
function _misses!(w::_NameWalk, at::_Known, m::Symbol, d::Symbol, link::Int, into::Bool)
    x = _Missed(d, m, link, into)
    get!(at.missed, m, x)
    # An equation that a read of `either` would go to misses it too.
    pending, seen = isempty(at.either) ? Symbol[] : copy(get(w.readers, m, Symbol[])), Set{Symbol}((m,))
    while !isempty(pending)
        q = pop!(pending)
        (q in seen || q in at.held || _is_part_of(w, q, d)) && continue
        push!(seen, q)
        q in at.either && get!(at.missed, q, x)
        append!(pending, get(w.readers, q, ()))
    end
    foreach(p -> _misses!(w, at, p, d, link, into), values(_places_in(w, m)))
end
# `n` has a value from a statement. What is computed from it is computed again.
function _held_now!(w::_NameWalk, at::_Known, n::Symbol)
    _again!(w, at, n)
    delete!(at.either, n)
    push!(at.held, n)
end
# `fields`: with those of `n` itself.
function _again!(w::_NameWalk, at::_Known, n::Symbol; fields::Bool=true)
    pending, seen = copy(get(w.readers, n, Symbol[])), Set{Symbol}((n,))
    while !isempty(pending)
        q = pop!(pending)
        q in seen && continue
        push!(seen, q)
        append!(pending, get(w.readers, q, ()))
        fields || !_is_part_of(w, q, n) || continue
        delete!(at.held, q)
        delete!(at.either, q)
        # Its value is another one now. What it shows, a name that took it before shows by itself (`_same_with`).
        _forgets!(at, w, q)
    end
end
# The method writes into what `d` holds, or into a field of it. `d` has what was written, but for one entry of an array.
function _writes_into!(w::_NameWalk, at::_Known, d::Symbol; entry::Bool=false)
    foreach(((m, x),) -> _misses!(w, at, m, d, x.link, true), _same_with(w, at, d))
    entry || delete!(at.missed, d)
    _held_now!(w, at, d)
    entry || foreach(p -> _writes_into!(w, at, p), values(_places_in(w, d)))
end
# `copy!` gives each field of `d` a new value, or the field `d`. That is seen under every name of the named tuple.
function _fills!(w::_NameWalk, at::_Known, d::Symbol)
    _name_kind(w, d) === :named_tuple || return _new_value!(w, at, d)
    foreach(((m, x),) -> _misses!(w, at, m, d, x.link, false), _same_with(w, at, d))
    delete!(at.missed, d)
    _held_now!(w, at, d)
    foreach(p -> _fills!(w, at, p), values(_places_in(w, d)))
end
# `d` stands for another value from here on, or is a field that takes one. That is seen under each name that has a named tuple
# around the new value in common with `d`.
function _new_value!(w::_NameWalk, at::_Known, d::Symbol, also=())
    foreach(n -> _is_part_of(w, n, d) && push!(at.anew, n), w.rounds)
    for (m, x) in _same_with(w, at, d)
        x.levels > get(w.above, d, 0) || (_part!(at, d, m); continue)
        m in also || _misses!(w, at, m, d, x.link, false)
    end
    delete!(at.missed, d)
    _held_now!(w, at, d)
    foreach(p -> _forgets!(at, w, p), values(_places_in(w, d)))
end
function _forgets!(at::_Known, w::_NameWalk, p::Symbol)
    foreach(((m, _),) -> _part!(at, p, m), _same_as(at, p))
    delete!(at.missed, p)
    # A value that the build joined from fields (`_pack_fields!`) is made again after a write into one of them. The fields are
    # those of the named tuple that it is joined from, and keep what they have.
    foreach(q -> get(w.whole, q, nothing) === p && _forgets!(at, w, q), values(_places_in(w, p)))
end

# A copy of values, by a line between names or by another one. `links` has, for each pair, the entry of `w.links` with
# whether the two are one field of one named tuple, or `nothing` where `d` gets a copy.
function _copies!(w::_NameWalk, at::_Known, pairs, links)
    flat = Tuple{Symbol,Symbol,Union{Nothing,_SameValue}}[]
    foreach((p, x) -> _flat_pairs!(flat, w, first(p), last(p), x), pairs, links)
    # All are read before one is written.
    misses = Any[_missed_behind(w, at, n, isempty(_places_in(w, d))) for (d, n, _) in flat]
    before = [_same_with(w, at, n) for (_, n, _) in flat]
    given = Set{Symbol}(d for (d, _, _) in flat)
    for (d, _, _) in flat
        _new_value!(w, at, d, given)
    end
    for ((d, _, _), x) in zip(flat, misses)
        isnothing(x) || (at.missed[d] = x)
    end
    for (i, (d, n, x)) in enumerate(flat)
        isnothing(x) && continue
        n in given || _same!(at, d, n, x)
        # `t, z.b = z, a`: `t` is `z` itself, and has the field that the line writes. In `t, z = z, t` the line writes no
        # field: `z` stands for another named tuple after it.
        n in given && x.levels > get(w.above, n, 0) && _misses!(w, at, d, n, x.link, false)
        for (m, y) in before[i]
            m in given || _same!(at, d, m, _SameValue(min(x.levels, y.levels), x.link))
        end
        # Two names of the line that get one value, as in `a, b = y, y`.
        for j in 1:i-1
            (other, m, y) = flat[j]
            isnothing(y) && continue
            k = m === n ? nothing : findfirst(z -> first(z) === m, before[i])
            m === n || !isnothing(k) || continue
            _same!(at, d, other, _SameValue(min(x.levels, y.levels, isnothing(k) ? x.levels : last(before[i][k]).levels), x.link))
        end
    end
end
function _flat_pairs!(flat, w::_NameWalk, d::Symbol, n::Symbol, x::Union{Nothing,_SameValue})
    kind = _kind_of_either(w, d, n)
    # A number is a value of its own, but in a field that both names have. A factor is asked elsewhere, but where an update
    # that is told one writes the whole of it (`_NAMES`).
    alone = isnothing(x) || kind === :factor && isnothing(w.links[x.link].told) || iszero(x.levels) && kind === :number
    push!(flat, (d, n, alone ? nothing : x))
    for (field, p) in _places_in(w, d)
        from = get(_places_in(w, n), field, nothing)
        isnothing(from) || _flat_pairs!(flat, w, p, from, isnothing(x) || kind === :factor ? nothing :
            _SameValue(x.levels + 1, _link_in!(w, x.link, p, from, field)))
    end
end
# The link from a value to its field.
function _link_in!(w::_NameWalk, link::Int, d::Symbol, n::Symbol, field::Symbol)
    x = w.links[link]
    _link!(w, _ValueLink(d, n, x.left, x.right, "$(x.path).$field", x.made, x.callers, x.told, x.update, x.place, x.equation, x.inside))
end
function _link!(w::_NameWalk, x::_ValueLink)
    # An entry of the tuple `p` of `made = p` is a value with a name of its own, as `x` for `p = (x, z)`.
    x.made || for (n, side) in ((x.new, x.left), (x.old, _in_tuple(x.path) ? "" : x.right))
        isempty(side) || get!(w.said, (n, x.update), side * x.path)
    end
    at = findfirst(==(x), w.links)
    isnothing(at) || return at
    push!(w.links, x)
    length(w.links)
end

# Whether `path` leads first into a tuple, and how many named tuples both names have around its end. No line gives an entry of a
# tuple another value: after `made = p` with `p = (x, z)`, a new array for `x` is not seen in `made`, and a new value for `r.a` is
# seen in `made` with `p = (r, z)`.
_in_tuple(path::String) = occursin(r"^\.\d", path)
_levels(path::String) = count('.', replace(path, r"^(?:\.\d+(?=\.|$))+" => ""))

# The entries of `w.links` for what the line with the mark `at` copies.
function _line_links!(w::_NameWalk, facts::_NameLineFacts, pairs)
    map(pairs, _sides(w.uses, facts, pairs)) do (d, n), side
        isnothing(side) && return nothing
        (k, path) = side
        _SameValue(n in facts.computed ? 0 : _levels(path),
            _link!(w, _ValueLink(d, n, facts.left[k], facts.right[k], path, false, facts.callers, facts.told, facts.update, facts.place, false, false)))
    end
end
function _names_after!(w::_NameWalk, at::_Known, x::Sequence)
    line = _marked_line(x)
    isnothing(line) && return (foreach(i -> _names_after!(w, at, i), x.instructions); at)
    facts, i = w.uses.ctx.build.name_lines[first(line)], last(line)
    if facts isa _NameCallFacts
        _names_after!(w, at, i)
        # The type is said for the compiler: a `foreach` over a value of no known type is compiled again beside JSON.
        for k in facts.lines
            foreach(d -> _ends_with_call!(w, at, d), (w.uses.ctx.build.name_lines[k]::_NameLineFacts).bound)
        end
        return at
    end
    facts isa _RoundFacts && return _in_round!(w, at, facts, i)
    outer = copy(w.above)
    empty!(w.above)
    _in_line!(w, at, facts, i)
    copy!(w.above, outer)
    at
end
function _in_line!(w::_NameWalk, at::_Known, facts::_NameLineFacts, i::MethodInstruction)
    if facts.into
        # The line reads what it reads, and writes into the value of each name that it gives one.
        _asks!(w, at, _reads_of(w, _without_names(i)))
        written = Symbol[first(p) for p in _handed(i)]
        _each_write(d -> d in written || push!(written, d), i)
        of_tuple(d) = _name_kind(w, d) === :named_tuple || facts.onto isa NamedTuple ||
            facts.onto isa Symbol && facts.onto !== d && _is_part_of(w, d, facts.onto)
        return foreach(d -> of_tuple(d) ? _fills!(w, at, d) : _writes_into!(w, at, d), written)
    end
    # What a name on the left stood for has nothing above it that the name still has.
    foreach(d -> _above!(w, d, typemax(Int)), facts.bound)
    foreach(((d, far),) -> _above!(w, d, far), facts.renewed)
    pairs, others = _handed(i), Symbol[]
    given = Set{Symbol}(first(p) for p in pairs)
    # `w = w` changes nothing, but that it computes again what is computed from `w`. In `z = (; z..., b=2.0)` the fields keep
    # their values, and `z` is another named tuple (`_renews!`).
    itself = filter(d -> !(d in facts.own), _handed_itself(i))
    foreach(d -> _again!(w, at, d; fields=false), itself)
    of_another(d) = d in facts.bound ? !(d in facts.values) : haskey(w.whole, d) && of_another(w.whole[d])
    kept = filter(!of_another, itself)
    _each_write(d -> d in given || d in facts.own || d in itself || push!(others, d), i)
    if _only_copies(i)
        foreach(d -> _new_value!(w, at, d), others)
        _copies!(w, at, pairs, _line_links!(w, facts, pairs))
    else
        # An entry of an array on the right, as in `a, t = v[1], w`, is read, and one on the left is written after all is read.
        _asks!(w, at, filter(!in(given), _reads_of(w, _without_old(_beside_copies(i)))))
        _copies!(w, at, pairs, _line_links!(w, facts, pairs))
        _names_after!(w, at, _beside_copies(i))
    end
    foreach(d -> _own_now!(w, at, d), facts.own)
    union!(given, others, facts.own, kept)
    foreach(d -> _renews!(w, at, d, given), facts.bound)
    foreach(d -> _renews!(w, at, d, given), keys(facts.renewed))
end
# The line that begins a round, or the one that writes a column back. In Julia the column shows the array.
function _in_round!(w::_NameWalk, at::_Known, facts::_RoundFacts, i::MethodInstruction)
    (; of, column) = facts
    of in at.anew && isnothing(w.draws) && _refuse_round(w, facts)
    isnothing(column) && return _names_after!(w, at, i)
    if facts.back
        # The array has missed the line before this one, and no other, since that reads `column` or writes into it alone.
        _names_after!(w, at, i)
        delete!(at.missed, column)
        x = get(at.missed, of, nothing)
        !isnothing(x) && x.written === column && filter!(p -> last(p) !== x, at.missed)
        return at
    end
    others = _same_with(w, at, of)
    _names_after!(w, at, i)
    x = _SameValue(0, _link!(w, _ValueLink(column, of, "", facts.said, "", true, false, nothing, facts.update, facts.place, false, false,
        facts.kind)))
    _same!(at, column, of, x)
    foreach(((m, _),) -> _same!(at, column, m, x), others)
    at
end
# The arrays that the loop with the lines `x` goes over, without those of the loops inside.
_round_arrays!(found, w::_NameWalk, ::MethodInstruction) = found
_round_arrays!(found, w::_NameWalk, x::Choose) = _round_arrays!(_round_arrays!(found, w, x.yes), w, x.no)
function _round_arrays!(found, w::_NameWalk, x::Sequence)
    line = _marked_line(x)
    isnothing(line) && return (foreach(i -> _round_arrays!(found, w, i), x.instructions); found)
    facts = w.uses.ctx.build.name_lines[first(line)]
    facts isa _RoundFacts ? push!(found, facts.of) : _round_arrays!(found, w, last(line))
end
# A loop begins. What its arrays got before is the value that it goes over. Gives those that got another value since a loop
# around this one began.
function _begins_loop!(w::_NameWalk, at::_Known, bodies...)
    isempty(w.rounds) && return at.anew
    own = foldl((found, x) -> isnothing(x) ? found : _round_arrays!(found, w, x), bodies; init=Set{Symbol}())
    before = intersect(at.anew, own)
    setdiff!(at.anew, own)
    before
end
function _refuse_round(w::_NameWalk, x::_RoundFacts)
    name = _is_dotted_name(Meta.parse(x.said; raise=false)) ? "`$(x.said)`" : "the array of `$(x.said)`"
    header = x.kind === :entries ? "rounds" : "$(x.kind)(rounds)"
    throw(ArgumentError("$(isnothing(x.update) ? "a method" : "`$(x.update)`") goes over $name in a loop, and $name gets another value in " *
        "that loop. In Julia the loop goes on over the array from before. Here the next round would read the new one. Give the " *
        "array from before a name of its own in a line before the loop, `rounds = copy($(x.said))`, and go over `$header`" * _said_at(x.place)))
end
# `d` gets a copy of what it held. A write that it had missed is missing in the copy too.
function _own_now!(w::_NameWalk, at::_Known, d::Symbol)
    missed = _missed_in!(Pair{Symbol,_Missed}[], w, at, d)
    _new_value!(w, at, d)
    foreach(((n, x),) -> at.missed[n] = x, missed)
end
function _missed_in!(found, w::_NameWalk, at::_Known, d::Symbol)
    haskey(at.missed, d) && push!(found, d => at.missed[d])
    foreach(p -> _missed_in!(found, w, at, p), values(_places_in(w, d)))
    found
end
function _above!(w::_NameWalk, d::Symbol, far::Int)
    w.above[d] = max(get(w.above, d, 0), far)
    foreach(p -> _above!(w, p, far == typemax(Int) ? far : far + 1), values(_places_in(w, d)))
end
# `d` is what a line gives a value, or is in it, and `written` are the places that the line writes. A named tuple of which it
# writes the fields is another one from here on. A field that keeps its value, as `a` in `r = (; r..., b=2.0)`, is a field of
# another named tuple.
function _renews!(w::_NameWalk, at::_Known, d::Symbol, written)
    d in written && return
    places = values(_places_in(w, d))
    isempty(places) && return _of_its_own!(w, at, d)
    for (m, x) in _same_as(at, d)
        x.levels > get(w.above, d, 0) ? get!(at.missed, m, _Missed(d, m, x.link, false)) : _part!(at, d, m)
    end
    delete!(at.missed, d)
    foreach(p -> _renews!(w, at, p, written), places)
end
function _ends_with_call!(w::_NameWalk, at::_Known, d::Symbol)
    foreach(((m, x),) -> w.links[x.link].callers && _part!(at, d, m), _same_as(at, d))
    foreach(p -> _ends_with_call!(w, at, p), values(_places_in(w, d)))
end
_only_copies(::Union{Assign,CopyFields,Publish,SetValue,Materialize,Supply,_NameLine,_KnownAgain,_LeftOut}) = true
_only_copies(x::Sequence) = all(_only_copies, x.instructions)
_only_copies(::MethodInstruction) = false
_beside_copies(x::Sequence) = Sequence(MethodInstruction[_beside_copies(i) for i in x.instructions if !(i isa Union{Assign,CopyFields,Publish})])
_beside_copies(x::MethodInstruction) = x
# `v[2] = a` reads nothing of `v`.
_without_old(x::Sequence) = Sequence(MethodInstruction[_without_old(i) for i in x.instructions])
_without_old(x::Transition) = _writes_entries(x) && x.outputs == (first(x.inputs),) ? Transition((), x.kernel, Base.tail(x.inputs)) : x
_without_old(x::MethodInstruction) = x
function _of_its_own!(w::_NameWalk, at::_Known, d::Symbol)
    for (m, x) in _same_as(at, d)
        0 < x.levels <= get(w.above, d, 0) || continue
        _part!(at, d, m)
        _kind_of_either(w, d, m) === :number || _same!(at, d, m, _SameValue(0, x.link))
    end
end
function _reads_of(w::_NameWalk, x::MethodInstruction)
    reads = Symbol[]
    alone = _NameUses(w.uses.ctx, w.uses.whole, w.uses.counters, Int[])
    _uses!(alone, reads, _beside_filled(w.uses.ctx, x))
    append!(reads, alone.numbers)
end
# `x` without the array `w` of `w .= v` among what it reads. The line takes the type and the shape of `w`, and no write into
# its entries changes those. In `w .= w .+ 1.0` the right side reads the entries.
_beside_filled(ctx, x::MethodInstruction) = x
_beside_filled(ctx, x::Sequence) = Sequence(MethodInstruction[_beside_filled(ctx, i) for i in x.instructions])
_beside_filled(ctx, x::Choose) = Choose(x.condition, _beside_filled(ctx, x.yes), _beside_filled(ctx, x.no))
function _beside_filled(ctx, x::Transition)
    x.kernel isa PureKernel || return x
    for line in get(ctx.build.computed, getfield(x.kernel, :spec), ())
        math = (line::_LayoutRule).infer
        math isa _MathLayout && length(math.expressions) == 1 && length(math.ports) == length(x.inputs) || continue
        w, v = _filled(only(math.expressions))
        at = findfirst(==(w), math.ports)
        isnothing(at) || _holds_symbol(v, w) || return Transition(x.outputs, x.kernel, (x.inputs[1:at-1]..., x.inputs[at+1:end]...))
    end
    x
end
_holds_symbol(@nospecialize(x), n::Symbol) = x === n || x isa Expr && any(a -> _holds_symbol(a, n), x.args)
_names_after!(w::_NameWalk, at::_Known, x::Materialize) = at
function _names_after!(w::_NameWalk, at::_Known, x::Union{Assign,CopyFields,Publish})
    pairs = _handed(x)
    _copies!(w, at, pairs, fill(nothing, length(pairs)))
    at
end
function _names_after!(w::_NameWalk, at::_Known, x::Transition)
    if x.kernel isa _ReplaceSlice && x.outputs == (first(x.inputs),)
        _asks!(w, at, x.kernel.add ? x.inputs : Base.tail(x.inputs))
        _writes_into!(w, at, only(x.outputs); entry=true)
        return at
    end
    _asks!(w, at, x.inputs)
    isnothing(w.draws) || foreach(d -> d in x.inputs && _notes_draw!(w, at, d), x.outputs)
    # `t = y'` shows what `y` holds.
    flat = Tuple{Symbol,Symbol,Union{Nothing,_SameValue}}[]
    for (d, n, link) in _shown_by_line(w, x)
        # A field that no line reads by itself has a place too.
        _name_kind(w, d) === :named_tuple && _same_fields!(w, d, n)
        _flat_pairs!(flat, w, d, n, _SameValue(0, link))
    end
    same = [_same_with(w, at, n) for (_, n, _) in flat]
    foreach(d -> _new_value!(w, at, d, x.outputs), x.outputs)
    # A name that the line gives another value does not have the old one any more. `t = c ? t : w` keeps what `t` had.
    given = Set{Symbol}(d for (d, _, _) in flat)
    union!(given, x.outputs)
    for ((d, n, x), others) in zip(flat, same)
        isnothing(x) && continue
        n in given || _same!(at, d, n, x)
        foreach(((m, y),) -> m in given || _same!(at, d, m, _SameValue(min(x.levels, y.levels), x.link)), others)
    end
    # Two results with one value, as in `t, s, x = w, w, 1.0`. Where the line chooses both, they can be never the same, as in
    # `t, s = c ? (w, v) : (v, w)`, and nothing says so.
    chosen(d) = count(y -> first(y) === d, flat) > 1
    for (i, (d, n, x)) in enumerate(flat), j in 1:i-1
        (other, m, y) = flat[j]
        m === n && other !== d && !(isnothing(x) || isnothing(y) || chosen(d) && chosen(other)) &&
            _same!(at, d, other, _SameValue(min(x.levels, y.levels), x.link))
    end
    at
end
_shown_by_line(w::_NameWalk, x::Transition) = get!(w.by_line, x) do
    Tuple{Symbol,Symbol,Int}[found for y in x.outputs for found in _shown_by(w, x.kernel, x.outputs, x.inputs, y, false)]
end
# What the line or the equation with this `kernel` shows of what it reads under the name `y`, and in each field of a named tuple
# that it makes, as `w` in `p` of `y = c ? (; p=w) : (; p=v)`: the name or the field, the value and its link.
Base.@nospecializeinfer function _shown_by(w::_NameWalk, @nospecialize(kernel), outputs, inputs, y::Symbol, equation::Bool)
    shown = Tuple{Symbol,Symbol,Int}[]
    (w.arrays || _name_kind(w, y) === :named_tuple) && kernel isa PureKernel || return shown
    ctx = w.uses.ctx
    # `copy(first((w, v)))` before a later step of its line: the syntax pass leaves the copy to its own name (`_said_local`).
    said = _text_behind(ctx, y)
    isnothing(said) || !_says_copy(said) || return shown
    # The build has one instruction for each value of `t, x = w, 1.0`, and one text for all.
    for line in get(ctx.build.computed, getfield(kernel, :spec), ())
        line = line::_LayoutRule
        y in line.outputs && issubset(outputs, line.outputs) && issubset(inputs, line.inputs) || continue
        _each_made(w, line, y) do d, xs
            for n in _values_shown(w, line, d, xs)
                push!(shown, (d, n, _link!(w, _ValueLink(d, n, _said_place(w, d), _shown_text(w, line, xs), "", true, false, nothing,
                    equation ? nothing : _said_update(ctx, y), "", equation, d !== y))))
            end
        end
    end
    shown
end
# `f(d, xs)` for the name `y` that `line` gives a value and for each field of a named tuple that its text makes, however deep,
# with the expressions of that value.
function _each_made(f, w::_NameWalk, line::_LayoutRule, y::Symbol)
    xs = _expressions_of(line, y)
    f(y, xs)
    any(_makes_fields, xs) || return
    # One text for `t, x = c ? ((; p=w), 1.0) : ((; p=v), 2.0)`.
    length(xs) == 1 && length(line.outputs) > 1 && (xs = Any[_part_made(only(xs), findfirst(==(y), line.outputs)::Int)])
    _each_field_made(f, w, y, xs)
end
function _each_field_made(f, w::_NameWalk, y::Symbol, xs)
    T = _type_at_end(w, y)
    T <: NamedTuple && isconcretetype(T) || return
    for field in fieldnames(T)
        d, parts = _place_at!(w, y, field), Any[_part_made(x, field) for x in xs]
        f(d, parts)
        _each_field_made(f, w, d, parts)
    end
end
_makes_fields(@nospecialize(x)) = x isa Expr && x.head ∉ (:quote, :inert) && (_is_record(x) || any(_makes_fields, x.args))
# The field or the entry `at` of the value that the text `x` makes, as `c ? w : v` for `p` of `c ? (; p=w) : (; p=v)`. `all`:
# with every value that `p` of `(; p=w, z...)` can have, and otherwise as the text reads it.
function _part_made(@nospecialize(x), at::Union{Symbol,Int}, all::Bool=false)
    read = at isa Int ? Expr(:ref, x, at) : Expr(:., x, QuoteNode(at))
    x isa Expr || return read
    part(@nospecialize(a)) = _part_made(a, at, all)
    x.head in (:if, :elseif) && length(x.args) == 3 && return Expr(:if, first(x.args), part(x.args[2]), part(x.args[3]))
    x.head in (:let, :block) && !isempty(x.args) && return Expr(x.head, x.args[1:end-1]..., part(last(x.args)))
    x.head === :kr_of && return Expr(:kr_of, Any[part(a) for a in x.args]...)
    if at isa Int
        written = x.head === :tuple && !_is_record(x) && at <= length(x.args) && !any(a -> Meta.isexpr(a, :...), x.args)
        return written ? x.args[at] : read
    end
    _merges(x) || _is_record(x) || return read
    found = _field_made!(Any[], x, at)
    length(found) == 1 ? only(found) : all ? Expr(:kr_of, found...) : read
end
_merges(@nospecialize(x)) = Meta.isexpr(x, :call) && length(x.args) > 1 && _called_name(first(x.args)) === :merge
# What can stand in the field `at` of the named tuple `x`, as it is written: the last value that it gets, and in front of that
# those of `z...` where `z` has the field.
function _field_made!(found, x::Expr, at::Symbol)
    into(@nospecialize(a)) = _merges(a) || _is_record(a) ? _field_made!(found, a, at) : push!(found, _part_made(a, at, true))
    if _merges(x)
        foreach(into, x.args[2:end])
    else
        for e in (Meta.isexpr(first(x.args), :parameters) ? first(x.args).args : x.args)
            name, value = _entry_pair(e)
            name === at && (empty!(found); push!(found, value))
            isnothing(name) && into(Meta.isexpr(e, :...) ? only(e.args) : e)
        end
    end
    found
end
# The same for each field that a followed text reads of a named tuple that it makes, as `(; p=w).p`.
function _parts_made(@nospecialize(x))
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    x = Expr(x.head, Any[_parts_made(a) for a in x.args]...)
    read = _part_read(x)
    isnothing(read) || return _part_made(first(read), last(read), true)
    _is_of_entries(x) ? _of_each_arm(a -> Expr(:call, first(x.args), a), last(x.args)) : x
end
# `first(z)`, `last(z)`, `values(z)` and `Tuple(z)`: what they give of a named tuple is its fields. Those of a choice are the
# ones of its arms.
_is_of_entries(@nospecialize(x)) = Meta.isexpr(x, :call, 2) && _called_name(first(x.args)) in (:first, :last, :values, :Tuple)
function _of_each_arm(f, @nospecialize(x))
    x isa Expr || return f(x)
    x.head in (:if, :elseif) && length(x.args) == 3 && return Expr(:if, first(x.args), _of_each_arm(f, x.args[2]), _of_each_arm(f, x.args[3]))
    x.head === :kr_of && return Expr(:kr_of, Any[_of_each_arm(f, a) for a in x.args]...)
    f(x)
end
# The value of which `x` reads a part, and that part: `z` and `:p` for `z.p`, `z[:p]` and `getfield(z, :p)`, `z` and 1 for `z[1]`,
# or `nothing`.
function _part_read(@nospecialize(x))
    of, at = Meta.isexpr(x, (:., :ref), 2) ? x.args :
        Meta.isexpr(x, :call, 3) && _called_name(first(x.args)) in (:getfield, :getproperty, :getindex) ? x.args[2:3] : return nothing
    at isa QuoteNode && at.value isa Symbol && return of, at.value
    at isa Int ? (of, at) : nothing
end
# The same for an equation of the state, as `ew = w'`.
function _shown_by_equation(w::_NameWalk, n::Symbol)
    get!(w.shown, n) do
        ctx, shown, y = w.uses.ctx, Pair{Symbol,Int}[], n
        # A field has the values of the equation that makes the named tuple.
        while true
            q = _declared(ctx, y) ? _quantity(ctx, y) : nothing
            isnothing(q) || isnothing(q.kernel) || append!(shown,
                (m => link for (d, m, link) in _shown_by(w, q.kernel, (y,), q.dependencies, y, true) if d === n))
            haskey(w.whole, y) || return shown
            y = w.whole[y]
        end
    end
end
# With the fields of a named tuple that an equation gives, as `ez.b` after `ez = z`.
function _shown_behind(w::_NameWalk, at::_Known, n::Symbol)
    of = get(w.whole, n, nothing)
    # A named tuple that a statement gave the name is not that of the equation.
    shown = _held_around(w, at, n) ? Pair{Symbol,_SameValue}[] : Pair{Symbol,_SameValue}[m => _SameValue(0, link) for (m, link) in _shown_by_equation(w, n)]
    (isnothing(of) || of in at.held || _name_kind(w, of) !== :named_tuple) && return shown
    field = findfirst(==(n), _places_in(w, of))
    isnothing(field) && return shown
    for (m, x) in _shown_behind(w, at, of)
        place = _place_at!(w, m, field)
        push!(shown, place => _SameValue(x.levels + 1, _link_in!(w, x.link, n, place, field)))
    end
    shown
end
_held_around(w::_NameWalk, at::_Known, n::Symbol) = haskey(w.whole, n) && (w.whole[n] in at.held || _held_around(w, at, w.whole[n]))
# The names that stand for the value of `n`: those of `_same_as`, and what the equation of `n` shows as long as no statement
# has given `n` another value.
function _same_with(w::_NameWalk, at::_Known, n::Symbol, seen=Set{Symbol}())
    same = _same_as(at, n)
    (n in at.held || n in seen) && return same
    push!(seen, n)
    for (m, x) in _shown_behind(w, at, n)
        push!(same, m => x)
        append!(same, (k => _SameValue(min(x.levels, y.levels), x.link) for (k, y) in _same_with(w, at, m, seen) if k !== n))
    end
    same
end
function _names_after!(w::_NameWalk, at::_Known, x::MethodInstruction)
    _each_write(d -> _new_value!(w, at, d), x)
    at
end
function _names_after!(w::_NameWalk, at::_Known, x::Choose)
    _asks!(w, at, (x.condition,))
    other = _names_after!(w, copy(at), x.no)
    _names_after!(w, at, x.yes)
    _either!(w, at, other)
    at
end
# A loop runs any number of rounds, also none. Each pass adds to what can be, so this comes to an end.
function _names_after!(w::_NameWalk, at::_Known, x::Repeat)
    _asks!(w, at, (x.count,))
    outer = _begins_loop!(w, at, x.body)
    while true
        round = copy(at)
        isnothing(x.index) || _new_value!(w, round, x.index)
        _either!(w, at, _names_after!(w, round, x.body)) || break
    end
    union!(at.anew, outer)
    at
end
function _names_after!(w::_NameWalk, at::_Known, x::While)
    test!(at) = (isnothing(x.test) || _names_after!(w, at, x.test); _asks!(w, at, (x.condition,)); at)
    outer = _begins_loop!(w, at, x.test, x.body)
    test!(at)
    while true
        _either!(w, at, test!(_names_after!(w, copy(at), x.body))) || break
    end
    union!(at.anew, outer)
    at
end
# The arrays of which `line` gives `y` a view, as `y'`, `transpose(y)` and `vec(y)` do, or one that it chooses, as `c ? v : w`.
# For a named tuple those that it chooses. What a function of the author's gives back the build does not know, and the
# manual says so.
function _values_shown(w::_NameWalk, line::_LayoutRule, y::Symbol, xs)
    ctx, infer, kind = w.uses.ctx, line.infer, _name_kind(w, y)
    kinds = kind === :named_tuple ? (kind,) : kind in (:array, :unknown) ? (:array, :unknown) : ()
    isempty(kinds) && return Symbol[]
    # An array can be a field of a named tuple that the line reads.
    of_fields = kind !== :named_tuple && any(n -> _name_kind(w, n) === :named_tuple, line.inputs)
    of_fields || any(n -> _name_kind(w, n) in kinds, line.inputs) || return Symbol[]
    names = Dict{Symbol,Symbol}(zip(infer.ports, line.inputs))
    given = Dict{Symbol,Any}(port => _place_held(w, n) for (port, n) in names)
    can = kind === :named_tuple ? A -> _can_have(A, NamedTuple) : A -> !_holds_no_array(A)
    places, whole = Any[], Any[]
    for x in xs
        x = _typed_text(_with_fields_held(w, _parts_made(_with_lines_followed(x, infer.author)), names), given, infer.author)
        _given_places!(places, ctx, x, can)
        of_fields && _given_places!(whole, ctx, _with_calls(x, infer.author), can, false)
    end
    said(found) = Symbol[place.said for place in found if place.said isa Symbol]
    shown = filter!(n -> _name_kind(w, n) in kinds, said(places))
    foreach(n -> _array_fields!(shown, w, n), said(whole))
    unique!(shown)
end
# The arrays in the named tuple `n`. `get(z, name, w)` gives one of them, and the text does not say which. `scaled(z)` of a
# function of the author's can make a new one, as `2 .* z.p`, and so can `scaled(values(z))`.
function _array_fields!(shown, w::_NameWalk, n::Symbol)
    T = _name_kind(w, n) === :named_tuple ? _type_at_end(w, n) : Any
    isconcretetype(T) || return shown
    for field in fieldnames(T)
        d = _place_at!(w, n, field)
        _name_kind(w, d) in (:array, :unknown) ? push!(shown, d) : _array_fields!(shown, w, d)
    end
    shown
end
_place_held(w::_NameWalk, n::Symbol) = _HeldPlace(n, _Part(n, _type_at_end(w, n)))
_held_name(@nospecialize(of), names) = of isa Symbol ? get(names, of, nothing) : of isa _HeldPlace ? of.said : nothing
# The places of all fields of the named tuple `of`, or `nothing` where it is none or its fields are not known.
function _fields_held(w::_NameWalk, @nospecialize(of), names)
    n = _held_name(of, names)
    n isa Symbol && _name_kind(w, n) === :named_tuple || return nothing
    T = _type_at_end(w, n)
    isconcretetype(T) && fieldcount(T) > 0 || return nothing
    Any[_place_held(w, _place_at!(w, n, field)) for field in fieldnames(T)]
end
# What has the entries of `x`, which are `z`'s own for `values(z)` and `Tuple(z)`.
_entries_of(@nospecialize(x)) =
    _is_of_entries(x) && _called_name(first(x.args)) in (:values, :Tuple) ? _entries_of(last(x.args)) : x
# The text `x` with the place of the field for each `z.p` of a named tuple `z` that the line reads, also as `z[:p]`, by its
# number, as `first(z)` and as `get(z, :p, w)`. `names` are those of the text, each with its name in the build. `values(z)`
# stays as it is where nothing reads one entry of it: a function of the author's that is given it is asked as with `z`.
function _with_fields_held(w::_NameWalk, @nospecialize(x), names::Dict{Symbol,Symbol})
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    x = Expr(x.head, Any[_with_fields_held(w, a, names) for a in x.args]...)
    if _is_of_entries(x)
        f, of = _called_name(first(x.args)), last(x.args)
        if f in (:values, :Tuple)
            return Meta.isexpr(of, :tuple) && !_is_record(of) ? of : x
        end
        fields = _fields_held(w, _entries_of(of), names)
        return isnothing(fields) ? x : f === :first ? first(fields) : last(fields)
    end
    if Meta.isexpr(x, :call, 4) && _called_name(first(x.args)) === :get
        _, of, at, otherwise = x.args
        n = _held_name(of, names)
        T = n isa Symbol && _name_kind(w, n) === :named_tuple ? _type_at_end(w, n) : Any
        at isa QuoteNode && at.value isa Symbol && T <: NamedTuple && isconcretetype(T) || return x
        return hasfield(T, at.value) ? _place_held(w, _place_at!(w, n, at.value)) : otherwise
    end
    read = _part_read(x)
    isnothing(read) && return x
    of, field = read
    Meta.isexpr(of, :tuple) && field isa Int && return _part_made(of, field, true)
    # An entry of `values(z)`.
    field isa Int && (of = _entries_of(of))
    n = _held_name(of, names)
    n isa Symbol && _name_kind(w, n) === :named_tuple || return x
    T = _type_at_end(w, n)
    if field isa Int
        # `z[1]` is the first field.
        isconcretetype(T) && field in 1:fieldcount(T) || return x
        field = fieldname(T, field)
    end
    # `(; p=w, z...)` with a `z` that has no field `p`.
    isconcretetype(T) && !hasfield(T, field) && return Expr(:kr_new, Union{})
    _place_held(w, _place_at!(w, n, field))
end
# The expression `x` with the value of the lines in the place of each `let` and each block of several lines, as `w` for
# `let v = w; v end`. The reading that follows the names (`_value_in!`) goes on with those that a `let` binds behind it. So a
# `let` inside other lines (`inside`) is followed first, and its value is in the names around it.
function _with_lines_followed(@nospecialize(x), author::Module, inside::Bool=false)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    lines = x.head === :let || !inside && x.head === :block && count(a -> !(a isa LineNumberNode), x.args) > 1
    # One that gives a name around it another value cannot be read by itself. Then the lines can give whatever they name.
    lines && !inside && _assigns_around(x) && return Expr(:kr_of, sort!(collect(_syntax_names!(Set{Symbol}(), x)))...)
    x = Expr(x.head, Any[_with_lines_followed(a, author, inside || lines) for a in x.args]...)
    lines ? _as_followed(_value_in!(_TextValues(author, n -> true, Any[]), x)) : x
end
# Whether a `let` inside `x` assigns a name that it does not bind.
_assigns_around(@nospecialize(x)) = x isa Expr && x.head ∉ (:quote, :inert) &&
    any(a -> (Meta.isexpr(a, :let) && !isempty(_equation_names!(Symbol[], a))) || _assigns_around(a), x.args)
# What `line` gives `y`: one expression, or each part of the tuple in `y = (2.0, w)`.
function _expressions_of(line::_LayoutRule, y::Symbol)
    xs = line.infer.expressions::Vector{Any}
    length(xs) == length(line.outputs) ? xs[[findfirst(==(y), line.outputs)::Int]] : xs
end
function _shown_text(w::_NameWalk, line::_LayoutRule, xs)
    infer = line.infer
    names = Dict{Symbol,Any}(port => _place_in_text(w, n) for (port, n) in zip(infer.ports, line.inputs))
    xs = Any[_said_replaced(x, names) for x in xs]
    _statement_said(length(xs) == 1 ? only(xs) : Expr(:tuple, xs...))::String
end

function _writes_under_two_names(u::_NameUses, bodies)
    ctx = u.ctx
    arrays = any(x -> x isa _NameLineFacts && x.into, ctx.build.name_lines) || any(_writes_entries, bodies)
    push!(ctx.build.walks, (_NameWalk(u, arrays), bodies))
end
# At the end of the build the types are known (`_resolve_layouts!`). An older question can say more of the same line, as of a
# write into a value without a name, of a copy onto a named tuple that the build cannot ask, or of a value that a call reads
# before a later step of its line. So those are answered first.
function _refuse_missed(ctx)
    walks = copy(ctx.build.walks)
    empty!(ctx.build.walks)
    foreach(x -> _walk!(x...), walks)
end
function _all_same_fields!(w::_NameWalk)
    while any(((_, pairs),) -> any(p -> _same_fields!(w, first(p), last(p)), pairs), w.uses.lines)
    end
end
# Each stream from which the method draws, with the other names that it can have where that happens, by their counters: the
# same walk, before the types are known and without a refusal.
function _names_at_draws(u::_NameUses, bodies)
    draws = Set{Tuple{Symbol,Symbol}}()
    w = _NameWalk(u, false, draws)
    _all_same_fields!(w)
    foreach(body -> _names_after!(w, _Known(), body), bodies)
    draws
end
function _notes_draw!(w::_NameWalk, at::_Known, d::Symbol)
    draws = w.draws::Set{Tuple{Symbol,Symbol}}
    for (m, x) in _same_with(w, at, d)
        # A stream that no line has taken apart stands for itself (`_place_of_stream`).
        x.levels > 0 && push!(draws, (d, haskey(w.whole, m) ? _place_of_stream(w.uses.ctx, w.whole[m]) : m))
    end
end
function _walk!(w::_NameWalk, bodies)
    u, ctx = w.uses, w.uses.ctx
    _all_same_fields!(w)
    for body in bodies
        at = _names_after!(w, _Known(), body)
        # The caller reads what it selected, or everything that stays.
        for n in u.back
            x = _missed_behind(w, at, n)
            isnothing(x) || _refuses!(w, x, n, true)
        end
        for n in sort!(collect(keys(at.missed)))
            _comes_back(u, _declared(ctx, n) ? n : w.whole[n]) && _refuses!(w, at.missed[n], n, true)
        end
    end
end
# A read of `read` has missed the write `x`. A number has no entries that a line could write.
function _refuses!(w::_NameWalk, x::_Missed, read::Symbol, back::Bool)
    isnothing(w.draws) || return
    types = (_type_at_end(w, x.written), _type_at_end(w, x.name))
    x.into && all(T -> T !== Any && _holds_no_array(T), types) && return
    # What the line gives a second name comes first: what misses the write can be a part of it, as the array `F.factors`.
    l = w.links[x.link]
    of_the_line = (_type_at_end(w, l.new), _type_at_end(w, l.old))
    said, at = _missed_said(w, x, read, back, _what_holds(all(==(Any), of_the_line) ? types : of_the_line)), _said_at(l.place)
    throw(ArgumentError(_entries_said(String(chopsuffix(said, at))) * at))
end
# `p[1].a` for the path `p.1.a`. A number in the words, as in `2.5x`, stays as it is.
function _entries_said(said::String)
    put = replace(said, r"\b([A-Za-z_]\w*!?(?:\.[A-Za-z_]\w*|\[\d+\])*)\.(\d+)\b" => s"\1[\2]")
    put == said ? said : _entries_said(put)
end
_what_holds(types) = any(T -> T <: NamedTuple, types) ? "named tuple" : any(T -> T <: AbstractArray, types) ? "array" : "value"
_writes_entries(x::Transition) = x.kernel isa _ReplaceSlice
_writes_entries(x::Sequence) = any(_writes_entries, x.instructions)
_writes_entries(x::Choose) = _writes_entries(x.yes) || _writes_entries(x.no)
_writes_entries(x::Repeat) = _writes_entries(x.body)
_writes_entries(x::While) = _writes_entries(x.body) || !isnothing(x.test) && _writes_entries(x.test)
_writes_entries(::MethodInstruction) = false

# The name of a place in an update that hands it to another one: its own argument goes by its name there, and an expression
# by its text.
function _told_text(l::_ValueLink, said::String)
    (isnothing(l.told) || isnothing(l.update)) && return said
    for (begins, ends) in (("the argument `", "` of `$(l.update)`"), ("the value of `", "` in `$(l.update)`"))
        at = startswith(said, begins) ? findlast(ends, said) : nothing
        # Behind it can stand a field, as in `copy(z).b`.
        isnothing(at) && continue
        behind = SubString(said, nextind(said, last(at)))
        occursin(r"^(\.\w+)*$", behind) && return SubString(said, ncodeunits(begins) + 1, prevind(said, first(at))) * behind
    end
    said
end
# What to write instead where the update `told` has the copy `b` of the value `a`, and `other` is the name under which that value
# is written or read as well. A value without a name, as `view(w, 1:2)`, shows what `other` holds: a copy of it would give
# another value than Julia. `b` can be returned where it alone is written.
function _told_way_out(told::Symbol, a::String, b::String, other::String, returns::Bool)
    has_name(x) = Base.isidentifier(first(eachsplit(x, '.')))
    has_name(a) && return "Use `$a` in `$told` by that name alone, or hand over a copy, `copy($a)`, where it is to stay as it is" *
        (returns ? ". Or let `$told` return `$b`, as in `$a = $told($a)`" : "")
    has_name(other) || return "Use one name for it in `$told`"
    # The build has no text for a choice, as `c ? w : y`.
    chosen = !_is_expression(a) || Meta.isexpr(Meta.parse(a; raise=false), :if)
    "Use `$other` in `$told` by its own name" * (chosen ? ", inside an `if` where the call makes a choice" : "")
end

# The named tuple of the text that has the quantity `n` at `path`, as `p` for `p = (; q=a)`, the input `a` and `.q`.
function _holder_said(ctx, n::Symbol, path::String)::String
    said = String[String(ctx.build.said[slot]) for (record, slot) in ctx.packs
        if haskey(ctx.build.said, slot) && record isa NamedTuple && _path_of(record, n, "") == path]
    isempty(said) ? _said_bare(ctx, n) : minimum(said)
end

# The refusal of a read of `read`, which has missed the write `x`. `back`: the caller gets the value back. `what` is what the
# value is where the line names the value itself and no part of it.
function _missed_said(w::_NameWalk, x::_Missed, read::Symbol, back::Bool, what::String)
    l = w.links[x.link]
    text(n) = _told_text(l, get(() -> _said_place(w, n), w.said, (n, l.update))::String)
    quoted(a) = startswith(a, '.') ? "the field `$(a[2:end])` of a named tuple that the call makes" :
        startswith(a, "the ") || startswith(a, "a ") || startswith(a, "one ") ? a : "`$a`"
    # The names of the two sides. A side without a name in the text goes by the place alone (`_name_in_text`).
    old, a, b, path = l.old, l.right, l.left, l.path
    # In `t, y[1] = w, x` the build copies `w` to a temporary and then to `t`.
    # Both copies have the same written right side. Count the source of
    # the first copy as a side of the line, keeping a third alias distinct.
    if !isempty(a) && !l.made && isnothing(l.told)
        from = findfirst(p -> p.new === l.old && p.old in (x.written, x.name) &&
            !p.made && p.update === l.update && p.place == l.place && p.right == l.right && p.path == l.path, w.links)
        isnothing(from) || (old = w.links[from].old)
    end
    drawn = x.written in w.uses.drawn && endswith(path, ".counter")
    if drawn && isnothing(l.told)
        path = String(chopsuffix(path, ".counter"))
        # An expression, as `c ? rng : made`, gives a second name to the stream in it.
        stream(n) = String(chopsuffix(get(() -> _said_stream(w.uses, n), w.said, (n, l.update)), ".counter"))
        old, a = isempty(a) || l.made ? _name_in_text(stream, w.links, old) :
            (old, a * path)
        # The next round of a loop takes a stream from the name that has not moved.
        side(n) = n === l.new ? 2 : n === old ? 1 : 0
        return _second_stream_said(l.update, a, b * path, side(x.written), side(x.name)) * _said_at(l.place)
    elseif !isnothing(l.told)
        # The call hands over the value itself, and `path` leads from it to the field that is written.
        whole = String(chopsuffix(text(old), path))
        a = isempty(whole) ? text(old) : whole
    elseif isempty(a) || isempty(b)
        old, a = _name_in_text(text, w.links, old)
        b, path = text(l.new), ""
        while _kind_of_either(w, l.new, l.old) === :number && '.' in a && '.' in b && last(rsplit(a, '.'; limit=2)) == last(rsplit(b, '.'; limit=2))
            path = "." * last(rsplit(a, '.'; limit=2)) * path
            a, b = String(first(rsplit(a, '.'; limit=2))), String(first(rsplit(b, '.'; limit=2)))
            isempty(b) && break
        end
    end
    by, sides = isnothing(l.update) ? "a line" : "`$(l.update)`", (l.new, l.old, old)
    of_tuple = _in_tuple(path)
    isempty(path) || (what = of_tuple ? "tuple" : "named tuple")
    # The loop goes over a name of its own where the body gives the array's name another value (`_held_range!`).
    held(n) = n in w.rounds && startswith(text(n), "the value of `")
    held(l.new) && return _is_expression(a) ? _shown_round_said(l, text(x.written), a) : _held_round_said(l, a)
    isnothing(l.round) || return held(l.old) && _is_dotted_name(Meta.parse(l.right; raise=false)) ? _held_round_said(l, l.right) :
        _missed_round_said(l, text, x, back)
    # A name that the line itself does not have.
    beside(n) = n in sides || l.made ? "" : isempty(path) && !any(side -> _is_part_of(w, n, side), sides) ?
        ", which is that $what too," : ", which stands for a part of it,"
    written, name = quoted(text(x.written)) * beside(x.written), quoted(text(x.name)) * beside(x.name)
    into = x.into && _kind_of_either(w, x.written, x.name) !== :number ? "into " : ""
    # The caller can get the value itself, or another one that a line has taken from it.
    uses = "writes $into$written" * (back && _is_part_of(w, x.name, read) ?
        (endswith(written, ',') ? "" : ",") * " and the caller gets $name back" : " and reads $name after that")
    isnothing(l.told) || return "$by hands $(quoted(a) == "`$a`" ? "the $what " : "")$(quoted(a)) to `$(l.told)` under the name `$b`, " *
        (drawn ? replace(uses, r"^writes (`[^`]*)\.counter`" => s"draws from \1`") : uses) * ". In Julia both names are one $what. " *
        "Here `$b` is a copy, and a write under one name does not reach the other. " * _told_way_out(l.told, a, b,
            text(x.written === l.new ? x.name : x.written), isempty(path) && x.written === l.new) * _said_at(l.place)
    # A line that writes into what an expression gives, as `copy!(c ? w : v, x)`.
    l.made && isempty(path) && !Base.isidentifier(first(eachsplit(b, '.'))) && _is_part_of(w, x.written, l.new) && return "$by writes " *
        "into `$a`, which in Julia shows an array and is no copy of it, and " * (back ? "the caller gets $name back" : "reads $name after that") *
        ". Here the expression has values of its own, and $name would stay as it is. Write into $name by its name, inside an `if` " *
        "where the line makes a choice" * _said_at(l.place)
    put = "put a copy into it, `copy($(text(l.old)))`"
    l.equation && l.inside && return "an equation gives `$b` the value `$a`, in Julia an array that `$(text(old))` holds too, and no copy " *
        "of it. The method $uses. Here `$b` has values of its own, and a write under one name does not reach the other. Use one " *
        "of the two names for both, or $put" * _said_at(l.place)
    l.equation && return "the equation `$b = $a` gives `$b` in Julia " * (isempty(path) ? "an array" : "the named tuple") * " that `" *
        (isempty(path) ? text(old) : chopsuffix(text(old), path)) * "` holds too, and no copy of it. The method $uses. Here `$b` " *
        "has values of its own, and a write under one name does not reach the other. Use one of the two names for both" *
        (isempty(path) ? ", or take a copy in the equation, `$b = copy($a)`" : "") * _said_at(l.place)
    # The build has no `copy` of a named tuple inside an expression.
    whole = endswith(text(old), path) ? chopsuffix(text(old), path) : _holder_said(w.uses.ctx, old, path)
    l.made && !isempty(path) && return "$by gives `$b` the value `$a`, which in Julia can be the named tuple " *
        "`$whole` itself and is no copy of it. The method $uses. Here `$b` has values of its own, and a write under " *
        "one name does not reach the other. Make `$b` after the write, or give it a copy in a line of its own, " *
        "`$b = copy($whole)`, inside an `if` where the line makes a choice" * _said_at(l.place)
    l.made && return "$by gives `$b` the value `$a`, which in Julia shows an array and is no copy of it. The method $uses. " *
        "Here `$b` has values of its own, and a write under one name does not reach the other. Make `$b` after the write, or " *
        (l.inside || _has_parts(a) ? put : "take a copy, `$b = copy($a)`") * _said_at(l.place)
    # The value of a field that the text writes as an expression, as `(; a=(2.0, w))`, has no name to go on with.
    within = something(findfirst(y -> y.made && y.new === l.old && y.old in (x.written, x.name), w.links), 0)
    # The syntax pass has no text for a choice, and the walk has one.
    within > 0 && a == l.right && get(w.uses.ctx.build.said, l.old, nothing) isa String && (a = w.links[within].right)
    way = of_tuple ? "Use $(quoted(a)) under that name alone, or make the tuple with a copy, `copy($(text(old)))`" :
        _has_parts(a) && within > 0 ? "Put a copy into it, `copy($(text(w.links[within].old)))`" :
        (_is_expression(a) ? "Take a copy" : "Use $(quoted(a)) under that name alone, or take a copy") *
        " where $(quoted(b)) gets its value, `copy($a)`"
    "$by gives the $what $(quoted(a)) a second name, $(quoted(b)), $uses. In Julia both names are one $what. Here each has a " *
        "copy, and a write under one name does not reach the other. $way" * _said_at(l.place)
end
# The same for the variable of a loop over `eachcol` or `eachrow`.
function _missed_round_said(l::_ValueLink, text, x::_Missed, back::Bool)
    el, over, columns = text(l.new), l.right, l.round === :eachcol
    part, axis, slice = columns ? ("column", 2, "$over[:, k]") : ("row", 1, "$over[k, :]")
    uses = "writes into `$(text(x.written))`, and " * (back ? "the caller gets `$(text(x.name))` back" : "reads `$(text(x.name))` after that")
    way = if !_is_dotted_name(Meta.parse(over; raise=false))
        "Write into the array itself by its name, a whole row or column at a time"
    elseif x.name === l.new
        "Go over the numbers of the $(part)s, `for k in axes($over, $axis)`, and take the $part after the write, `$el = $slice`"
    else
        "Go over the numbers of the $(part)s, `for k in axes($over, $axis)`, take the $part, `$el = $slice`, and put it back after the " *
            "write, `$slice = $el`"
    end
    "$(isnothing(l.update) ? "a method" : "`$(l.update)`") goes over the $(part)s of `$over` as `$el`, $uses. In Julia `$el` shows the $part and " *
        "is no copy of it. Here it has values of its own, and a write under one name does not reach the other. $way" * _said_at(l.place)
end
_shown_round_said(l::_ValueLink, written::String, over::String) = "$(isnothing(l.update) ? "a method" : "`$(l.update)`") goes over `$over` " *
    "in a loop that writes into `$written`. In Julia `$over` shows the array and is no copy of it, so later rounds see the write. Here the loop " *
    "goes over a copy, which the write does not reach. Go over the array itself, or over `copy($over)` for the values from before " *
    "the loop" * _said_at(l.place)
_held_round_said(l::_ValueLink, over::String) = "$(isnothing(l.update) ? "a method" : "`$(l.update)`") goes over `$over` in a loop that writes " *
    "into that array and gives `$over` another value as well. In Julia the loop goes on over the array from before, and sees the write. " *
    "Here it goes on over a copy, which the write does not reach. Give the new value a name of its own in the loop, and `$over` that value after the loop" *
    _said_at(l.place)
# Whether the text is a tuple or a list, `(2.0, w)` or `[w, v]`. A `copy` of it holds the same arrays.
_has_parts(text::String) = _has_parts(Meta.parse(text; raise=false))
_has_parts(@nospecialize(x)) = Meta.isexpr(x, (:tuple, :vect)) || Meta.isexpr(x, :if, 3) && any(_has_parts, x.args[2:3])
_is_expression(text::String) = (x = Meta.parse(text; raise=false); Meta.isexpr(x, (:call, Symbol("'"), :if, :tuple, :vect, :ref, :let, :block)))
_is_part_of(w::_NameWalk, n::Symbol, x::Symbol) = n === x || haskey(w.whole, n) && _is_part_of(w, w.whole[n], x)
_said_at(place::String) = isempty(place) ? "" : "\n  at $place"
# The same in a text, as `z.p`.
function _place_in_text(w::_NameWalk, n::Symbol)
    said = _said_place(w, n)
    x = Meta.parse(said; raise=false)
    x isa Symbol || Meta.isexpr(x, :.) ? x : Symbol(said)
end
function _said_place(w::_NameWalk, n::Symbol)::String
    # A value that the build joined from fields has no name in the text: `z.b` says that it is `z`.
    if startswith(String(n), '#')
        for (field, p) in _places_in(w, n)
            get(w.whole, p, nothing) === n && continue
            said = _said_place(w, p)
            # A named tuple that a line made has `q_b` for its field, as in the words of other refusals.
            for at in (".$field", "_$field")
                endswith(said, at) && return String(chopsuffix(said, at))
            end
        end
    end
    of = get(w.whole, n, nothing)
    field = isnothing(of) ? nothing : findfirst(==(n), _places_in(w, of))
    isnothing(field) || return string(_said_place(w, of), '.', field)
    _declared(w.uses.ctx, n) && return _said_bare(w.uses.ctx, n)
    string(_said_place(w, of), chopprefix(String(n), String(of)))
end

# ---- A copy of a state that was given one quantity for two inputs --------

# After `inner = weighed(x, x)` the equations of `inner` read `x`, and nothing in them says for which of the two inputs. A
# copy of it, as `e = copy(inner)`, has a value for each input, and its equations read the first. While the two are the same
# that is Julia's value. Once a line has given one of them another, whoever reads what an equation makes of them would get
# a wrong one, so that read is refused. A write alone is not: the inputs themselves, and the state that was copied, are right.
struct _GivenTwice
    record::NamedTuple                    # the copy
    name::String                          # its name in the text
    inputs::Vector{Pair{Symbol,Symbol}}   # the inputs that were given one quantity => the copy's quantity for each
    first::Symbol                         # the one that the copy's equations read
    follows::Vector{Symbol}               # what the copy keeps of it for a state inside, as `e.part.u`
end
# What each of these inputs was given last: a quantity that has not been written since, or a mark that is no name of one.
const _GivenLast = Dict{Symbol,Symbol}
_mark(n::Symbol) = Symbol("#given ", n)
_agree(at::_GivenLast) = allequal(values(at))
function _copies_given_twice(u::_NameUses, bodies)
    for x in u.ctx.build.given_twice
        behind = _behind(u.ctx, x)
        for body in bodies
            at = _given_after(u, x, behind, _GivenLast(slot => :same for (_, slot) in x.inputs), body)
            _agree(at) && continue
            for n in sort!(collect(behind))
                (n in u.back || _comes_back(u, n)) && _refuse_given_twice(u, x, n)
            end
        end
    end
end
# The quantities whose value follows the inputs of the copy: by an equation, or in a state inside it.
function _behind(ctx, x::_GivenTwice)
    known = Dict{Symbol,Bool}(slot => false for (_, slot) in x.inputs)
    known[x.first] = true
    follows(n) = get!(() -> n in x.follows || any(follows, _dependencies(ctx, n)), known, n)
    Set{Symbol}(q.name for q in ctx.quantities if follows(q.name) && q.name !== x.first)
end
_given_after(u, x, behind, at, i::Sequence) = foldl((at, j) -> _given_after(u, x, behind, at, j), i.instructions; init=at)
function _given_after(u, x, behind, at, i::Choose)
    _read_of_given(u, x, behind, at, (i.condition,))
    _either_given(_given_after(u, x, behind, at, i.yes), _given_after(u, x, behind, at, i.no))
end
function _given_after(u, x, behind, at, i::Repeat)
    _read_of_given(u, x, behind, at, (i.count,))
    # The second round begins as the first one ended.
    once = _either_given(at, _given_after(u, x, behind, at, i.body))
    _either_given(once, _given_after(u, x, behind, once, i.body))
end
function _given_after(u, x, behind, at, i::While)
    for _ in 1:2
        isnothing(i.test) || (at = _given_after(u, x, behind, at, i.test))
        _read_of_given(u, x, behind, at, (i.condition,))
        at = _either_given(at, _given_after(u, x, behind, at, i.body))
    end
    at
end
_given_after(u, x, behind, at, ::Union{Materialize,_NameLine}) = at
_given_after(u, x, behind, at, i::MethodInstruction) = _given_by_line(u, x, behind, at, i)
function _given_by_line(u, x, behind, at::_GivenLast, i)
    reads = Symbol[]
    _joining(u.ctx, n -> (push!(reads, n); n), _beside_filled(u.ctx, i))
    _read_of_given(u, x, behind, at, reads)
    written = Set{Symbol}()
    _each_write(n -> push!(written, n), i)
    _each_copy((n, _) -> push!(written, n), i)
    isdisjoint(written, keys(at)) && isdisjoint(written, values(at)) && return at
    copies = Dict{Symbol,Symbol}(_handed(i))
    # What a copy takes is what it was before the line. A quantity that the line writes stands for another value after it.
    after = _GivenLast()
    for slot in keys(at)
        # `e.t = 5.0` and `e.u = 5.0` give both the same number.
        n = slot ∉ written ? at[slot] : haskey(copies, slot) ? get(at, copies[slot], copies[slot]) :
            _mark(i isa SetValue ? Symbol(repr(i.value)) : slot)
        after[slot] = n in written ? _mark(n) : n
    end
    after
end
_either_given(a::_GivenLast, b::_GivenLast) =
    a == b ? a : _agree(a) && _agree(b) ? _GivenLast(slot => :same for slot in keys(a)) : _GivenLast(slot => _mark(slot) for slot in keys(a))
function _read_of_given(u, x, behind, at::_GivenLast, reads)
    _agree(at) && return
    for n in reads
        n in behind && _refuse_given_twice(u, x, n)
    end
end
function _refuse_given_twice(u, x::_GivenTwice, read::Symbol)
    fields = join(("`$f`" for (f, _) in x.inputs), ", ", " and ")
    path = _path_of(x.record, read, x.name)
    throw(ArgumentError("`$(x.name)` is a copy of a state that was given one quantity for its inputs $fields. A line gives " *
        "one of them another value in the copy, and `$(isempty(path) ? _said_bare(u.ctx, read) : path)` is read after that, whose equation does not " *
        "know which input is which. Give the state a quantity of its own for each, as in `again = copy(x)` and " *
        "`inner = state(x, again)`"))
end

# The field of the record `x` that holds the quantity `n`, as the text reads it from `name`, or "" where none does.
Base.@nospecializeinfer function _path_of(@nospecialize(x), n::Symbol, name::String)::String
    x === n && return name
    x isa NamedTuple || return ""
    for i in 1:nfields(x)
        path = _path_of(getfield(x, i), n, string(name, '.', fieldname(typeof(x), i)))
        isempty(path) || return path
    end
    ""
end

# ---- A state in a name without its equations ------------------------------

# In two places a name gets the values of a state here, and not its equations.
# - `e = identity(inner)` gives `e` one value, and the build knows its fields and not whether the function gave the state back.
#   `r = c ? (; a=inner) : (; a=other)` does so for `r.a`.
# - `e = other` gives the fields of a state to a name that holds a named tuple or a state of another kind. `e` keeps the
#   equations that it had, or none.
# In Julia `e.total` follows `e.u` as the state's equations say. So where a line writes an input of the state under such a
# name, a read of what the equations make of it is refused, unless a line gives that a value too.
struct _WithoutEquations
    name::String                             # as the text has it
    of::String                               # the state, as the text has it
    whole::Union{Nothing,Symbol}             # the quantity that takes what the expression makes, or `nothing` for a copy
    given::Vector{Pair{Symbol,Symbol}}       # each field that the copy gives a value => the state's
    fields::Dict{Symbol,Vector{Symbol}}      # the quantities of each field
    follows::Dict{Symbol,Vector{Symbol}}     # an input => the fields that an equation makes of it
end
# What a line leaves behind: each field that is no longer what the state's equations make of its inputs, after the input that a
# line has written. `_STATE_TAKEN` says that the name can have the state's values.
const _LeftBehind = Set{Pair{Symbol,Symbol}}
const _STATE_TAKEN = Symbol("#state") => Symbol("#state")

function _states_without_equations(u::_NameUses, bodies)
    ctx = u.ctx
    # The states in the value of each quantity that an expression can read whole: the state that it is, or those in it.
    states = Dict{Symbol,Vector{_StateRecord}}()
    if !isempty(ctx.build.states_of)
        for (record, slot) in ctx.packs
            held = _StateRecord[x for x in ctx.build.states_of if _has_record(record, (x::_StateRecord).record)]
            isempty(held) || (states[slot] = held)
        end
    end
    found = _WithoutEquations[_given_state(ctx, x...) for x in ctx.build.given_states]
    # A line further up in a loop can read what one further down gives.
    n = isempty(states) ? length(found) : -1
    while n < length(found)
        n = length(found)
        foreach(body -> _made_of_states!(found, states, u, body), bodies)
    end
    for x in found
        behind = Dict{Symbol,Set{Symbol}}(last(_STATE_TAKEN) => Set{Symbol}())
        for fields in values(x.follows), g in fields
            haskey(behind, g) || (behind[g] = _behind_field(ctx, x, g))
        end
        for body in bodies, (f, g) in sort!(collect(_given_after(u, (x, states), behind, _LeftBehind(), body))), n in behind[g]
            (n in u.back || _comes_back(u, n)) && _refuse_without_equations(u, x, f, g)
        end
    end
end
# The name `name` holds the record `dest`, with the equations of the state `own` or none, and a line gives it the state `of`.
Base.@nospecializeinfer function _given_state(ctx, name::String, @nospecialize(dest::NamedTuple), own::Union{Nothing,_StateRecord},
        of::_StateRecord)
    given, fields = Pair{Symbol,Symbol}[], Dict{Symbol,Vector{Symbol}}()
    for f in _julia_names(fieldnames(typeof(dest)))
        fields[f] = _record_slots(getfield(dest, f))
        f in of.inputs && isdefined(of.record, f) || continue
        d, n = getfield(dest, f), getfield(of.record, f)
        d isa Symbol && n isa Symbol && d !== n && push!(given, d => n)
    end
    follows = _followed_fields(ctx, of)
    isnothing(own) || mergewith!(union, follows, _followed_fields(ctx, own))
    _WithoutEquations(name, of.name, nothing, given, fields, follows)
end
_made_of_states!(found, states, u, x::Sequence) = foreach(i -> _made_of_states!(found, states, u, i), x.instructions)
_made_of_states!(found, states, u, x::Choose) = (_made_of_states!(found, states, u, x.yes); _made_of_states!(found, states, u, x.no))
_made_of_states!(found, states, u, x::Repeat) = _made_of_states!(found, states, u, x.body)
_made_of_states!(found, states, u, x::While) =
    (isnothing(x.test) || _made_of_states!(found, states, u, x.test); _made_of_states!(found, states, u, x.body))
_made_of_states!(found, states, u, ::Union{Materialize,_NameLine}) = nothing
function _made_of_states!(found, states, u, i::MethodInstruction)
    from = _states_read(u.ctx, states, i)
    isempty(from) || _each_write(e -> _takes_state!(found, states, u, from, e), i)
end
# What takes the value of a line that reads the states `from` whole: `e`, or a field of it.
function _takes_state!(found, states, u, from, e::Symbol)
    haskey(states, e) && return
    fields = Dict{Symbol,Vector{Symbol}}(f => [slot] for ((x, f), slot) in u.ctx.projections if x === e)
    at = findfirst(state -> _has_fields_of(u.ctx, e, state.record), from)
    if isnothing(at)
        foreach(f -> _takes_state!(found, states, u, from, only(fields[f])), sort!(collect(keys(fields))))
        return
    end
    state = from[at]
    states[e] = _StateRecord[state]
    push!(found, _WithoutEquations(_said_field(u, e), state.name, e, Pair{Symbol,Symbol}[], fields, _followed_fields(u.ctx, state)))
end
# The states in what a line reads whole.
function _states_read(ctx, states::Dict{Symbol,Vector{_StateRecord}}, i)
    from = _StateRecord[]
    _joining(ctx, n -> (haskey(states, n) && append!(from, states[n]); n), i)
    from
end
# Whether `x` is the record `held` or has it in a field.
Base.@nospecializeinfer function _has_record(@nospecialize(x), @nospecialize(held))::Bool
    x === held && return true
    x isa NamedTuple && any(i -> _has_record(getfield(x, i), held), 1:nfields(x))
end
# Whether the value of `e` has the fields of the record, by the type that Julia infers for it, or can have them where it infers none.
Base.@nospecializeinfer function _has_fields_of(ctx, e::Symbol, @nospecialize(record::NamedTuple))::Bool
    T = _made_type(ctx, e)
    isconcretetype(T) || return !(T <: Union{Number,AbstractArray})
    T <: NamedTuple || return false
    # What the state holds and no quantity has, as a function, is not in the value that the expression took (`_pack!`).
    whole = haskey(ctx.packs, record) ? _made_type(ctx, ctx.packs[record]) : Any
    names, theirs = _julia_names(fieldnames(T)), whole <: NamedTuple && isconcretetype(whole) ? _julia_names(fieldnames(whole)) :
        filter(f -> any(n -> _declared(ctx, n), _record_slots(getfield(record, f))), _julia_names(fieldnames(typeof(record))))
    length(names) == length(theirs) && all(in(theirs), names)
end
# The fields that the equations of a state make of each input.
function _followed_fields(ctx, state::_StateRecord)
    fields, record = Dict{Symbol,Vector{Symbol}}(), state.record
    names = _julia_names(fieldnames(typeof(record)))
    for f in state.inputs
        given = f in names ? getfield(record, f) : nothing
        given isa Symbol || continue
        known = Dict{Symbol,Bool}(given => true)
        follows(n) = get!(() -> any(follows, _dependencies(ctx, n)), known, n)
        fields[f] = Symbol[g for g in names if g ∉ state.inputs && any(follows, _record_slots(getfield(record, g)))]
    end
    fields
end
# The quantities whose value holds the field `g`: the field, the whole value, and what is computed from one of them.
function _behind_field(ctx, x::_WithoutEquations, g::Symbol)
    known = Dict{Symbol,Bool}(slot => f === g for (f, slots) in x.fields for slot in slots)
    isnothing(x.whole) || (known[x.whole] = true)
    follows(n) = get!(() -> any(follows, _dependencies(ctx, n)), known, n)
    Set{Symbol}(q.name for q in ctx.quantities if follows(q.name))
end
# The field of `x` that the quantity `n` is, or is a part of, or `nothing`.
function _field_of(u, x::_WithoutEquations, n::Symbol)
    while true
        for (f, slots) in x.fields
            n in slots && return f
        end
        n = get(u.whole, n, nothing)
        isnothing(n) && return nothing
    end
end
function _given_by_line(u, (x, states), behind, at::_LeftBehind, i)
    reads = Symbol[]
    _joining(u.ctx, n -> (push!(reads, n); n), _beside_filled(u.ctx, i))
    _read_of_given(u, (x, states), behind, at, reads)
    written = Set{Symbol}()
    _each_write(n -> push!(written, n), i)
    _each_copy((n, _) -> push!(written, n), i)
    if isnothing(x.whole)
        copied = _handed(i)
        !isempty(x.given) && all(in(copied), x.given) && return _LeftBehind((_STATE_TAKEN,))
        # Other values for all inputs at once are another state, or a named tuple.
        all(f -> !haskey(x.fields, f) || all(in(written), x.fields[f]), keys(x.follows)) && return _LeftBehind()
    elseif _is_given(u, x.whole, written)
        return isempty(_states_read(u.ctx, states, i)) ? _LeftBehind() : _LeftBehind((_STATE_TAKEN,))
    end
    _STATE_TAKEN in at || return at
    after, fields = copy(at), Set{Symbol}()
    for n in written
        f = _field_of(u, x, n)
        isnothing(f) || push!(fields, f)
    end
    for f in fields, g in get(x.follows, f, ())
        push!(after, f => g)
    end
    filter!(p -> last(p) ∉ fields, after)
end
_either_given(a::_LeftBehind, b::_LeftBehind) = union(a, b)
# `n` as the text has it, `r.a` for a field of a named tuple.
_said_field(u, n::Symbol)::String = haskey(u.whole, n) ? string(_said_field(u, u.whole[n]), '.',
    last(findfirst(==(n), u.ctx.projections))) : _said_bare(u.ctx, n)
# Whether `n`, or a named tuple that it is a field of, is among `written`.
_is_given(u, n::Symbol, written) = n in written || haskey(u.whole, n) && _is_given(u, u.whole[n], written)
function _read_of_given(u, (x, _), behind, at::_LeftBehind, reads)
    isempty(at) && return
    for (f, g) in sort!(collect(at)), n in reads
        n in behind[g] && _refuse_without_equations(u, x, f, g)
    end
end
function _refuse_without_equations(u, x::_WithoutEquations, f::Symbol, g::Symbol)
    e = x.name
    after = "A line gives `$e.$f` another value, and `$e.$g` is read after that, which `$(x.of)` computes from it"
    throw(ArgumentError(isnothing(x.whole) ?
        "a line gives `$e` the state `$(x.of)`, and `$e` held a named tuple or a state of another kind before. It takes the values, " *
        "and not the equations. $after. Give the state a name of its own, as in `mine = copy($(x.of))`" :
        "`$e` is what an expression made of the state `$(x.of)`, and the build cannot tell whether that is the state again. $after, " *
        "and a named tuple does not. If it is the state, " * (haskey(u.whole, x.whole) ? "make the named tuple around it in a line of its own, as in " *
        "`r = (; a=$(x.of))`, inside an `if` where the line makes a choice" : "let the line do no more than take it, as in " *
        "`$e = copy($(x.of))` or `$e = c ? x : y`") * ". If it is a named tuple, give `$e.$g` its value too"))
end

# ---- An argument that follows a later line -------------------------------

# An argument of an update that stands for a state, or for a named tuple with a field that an equation computes. The update holds
# the fields that a line can change under it (`_held_followed!`). While none has changed, the held one and the caller's are one
# value. After the line Julia has the value of the call under the argument's name. Versions before this rule read the new one and
# said nothing, so a read of the held one is refused, and a later version can give Julia's value.
struct _Followed
    name::String                 # the argument as the text has it, `r`, or an entry of it, `r[1]`
    update::Symbol
    caller::String               # what the call gave for it
    state::Bool
    held::Dict{Symbol,Symbol}    # the quantity that the update holds => the caller's
    paths::Dict{Symbol,String}   # the same => the field in the text, `r.a`
end
# The held quantities whose caller's quantity has changed since the call.
const _ChangedSince = Set{Symbol}
function _arguments_that_follow(u::_NameUses, bodies)
    for x in u.ctx.build.followed
        known = Dict{Symbol,Vector{Symbol}}(copied => [copied] for copied in keys(x.held))
        of(n) = get(known, n) do
            known[n] = Symbol[]
            known[n] = reduce(union, (of(d) for d in _dependencies(u.ctx, n)); init=Symbol[])
        end
        foreach(q -> of(q.name), u.ctx.quantities)
        foreach(body -> _given_after(u, x, known, _ChangedSince(), body), bodies)
    end
end
_either_given(a::_ChangedSince, b::_ChangedSince) = union(a, b)
function _given_by_line(u, x::_Followed, behind, at::_ChangedSince, i)
    reads = Symbol[]
    _joining(u.ctx, n -> (push!(reads, n); n), _beside_filled(u.ctx, i))
    _read_of_given(u, x, behind, at, reads)
    written = Set{Symbol}()
    _each_write(n -> push!(written, n), i)
    _each_copy((n, _) -> push!(written, n), i)
    after = copy(at)
    for (copied, n) in x.held
        copied in written && delete!(after, copied)     # the call begins
        _kernel_affected(u.ctx, n, written, u.whole) && push!(after, copied)
    end
    after
end
function _read_of_given(u, x::_Followed, behind, at::_ChangedSince, reads)
    isempty(at) && return
    for n in reads, copied in get(behind, n, ())
        copied in at && _refuse_followed(u, x, copied)
    end
end
# The bodies with the caller's quantities in place of the held ones, and without the lines that hold them: where the rule refuses
# nothing, each read finds the same value in both. So a method computes no field for a copy that nothing reads. One that an
# expression takes as a part of a whole named tuple stays.
function _without_held(ctx, bodies::Vector{MethodInstruction})
    held = Dict{Symbol,Symbol}()
    foreach(x -> merge!(held, (x::_Followed).held), ctx.build.followed)
    isempty(held) && return bodies
    foreach(q -> foreach(n -> delete!(held, n), q.dependencies), ctx.quantities)
    bodies = MethodInstruction[_unheld(ctx, held, body) for body in bodies]
    filter!(q -> !haskey(held, q.name), ctx.quantities)
    empty!(ctx.index)
    foreach(((i, q),) -> ctx.index[q.name] = i, enumerate(ctx.quantities))
    bodies
end
_of_caller(held, n::Symbol) = haskey(held, n) ? _of_caller(held, held[n]) : n
_unheld(ctx, held, x::MethodInstruction) = _joining(ctx, n -> _of_caller(held, n), x)
_unheld(ctx, held, x::Materialize) = Materialize(_of_caller(held, x.quantity))
_unheld(ctx, held, x::Assign) = haskey(held, x.destination) ? Sequence() : Assign(x.destination, _of_caller(held, x.source))
function _unheld(ctx, held, x::Union{CopyFields,Publish})
    kept = [i for i in eachindex(x.destinations) if !haskey(held, x.destinations[i])]
    isempty(kept) ? Sequence() :
        _joining(ctx, n -> _of_caller(held, n), typeof(x)(Tuple(x.destinations[i] for i in kept), Tuple(x.sources[i] for i in kept)))
end
_unheld(ctx, held, x::Sequence) = Sequence(MethodInstruction[_unheld(ctx, held, i) for i in x.instructions])
_unheld(ctx, held, x::Choose) = Choose(_of_caller(held, x.condition), _unheld(ctx, held, x.yes), _unheld(ctx, held, x.no))
_unheld(ctx, held, x::Repeat) = Repeat(_of_caller(held, x.count), _unheld(ctx, held, x.body), x.index)
_unheld(ctx, held, x::While) = While(_of_caller(held, x.condition), _unheld(ctx, held, x.body),
    isnothing(x.test) ? nothing : _unheld(ctx, held, x.test))
function _refuse_followed(u, x::_Followed, copied::Symbol)
    name, path = x.name, x.paths[copied]
    line = x.state ? "a line that gives `$(x.caller)` another state" : "a line that changes `$(_said_bare(u.ctx, x.held[copied]))`"
    throw(ArgumentError("`$(x.update)` reads `$path` after $line. The call gave `$(x.caller)` for `$name`, and in Julia `$name` is " *
        "still the $(x.state ? "state" : "named tuple") from the call, with the `$path` from before. Here it would be the new value. " *
        "Read it in a line before that one, as in `before = $path`, or give the update a copy, `copy($(x.caller))`, in the call"))
end

# ---- The table -----------------------------------------------------------

const _NAMES = (;
    # A line gives a value that has a name another one, as `z = y`, `r = (; a=y)`, and an argument whose default names it.
    second_name=(;
        stream=_streams_with_two_names,
        array=_writes_under_two_names,
        named_tuple=_writes_under_two_names,
        # A value with fields that is no named tuple, as a Cholesky factor. A write to a field of one is asked where the
        # fields are joined (`_has_one_name`, from `_join_parts!`): there the build knows which properties are fields, and
        # that question refuses other writes to them in the same words. It does not ask the order of the lines, and a
        # factor that no line writes does not come to it.
        factor=:elsewhere,
        # A number, `true` or `false` is a value of its own under each name, in Julia too.
        number=:built,
        # A state that another state holds is saved with `saved = gate` and given back with `copy!(gate, saved)`: the
        # manual says that the name has a copy.
        state=:built,
        # A name for a function has no value of the run.
        function_name=:built,
        # Nothing says what the value is. It is asked like an array: a line that writes into it, or into a field of it, says
        # that it can be written, and a number that gets another value gives no refusal. The answer waits for the end of the
        # build, where the types are known (`_refuse_missed`).
        unknown=_writes_under_two_names,
    ),
    # A loop gives its variable a value, as `for k in 1:n`. The variable is the loop's own (`_local_scope`): what has the name
    # outside keeps its value, whatever it holds, and an update that the loop calls can count with the same name.
    loop_variable=(; stream=:built, array=:built, named_tuple=:built, factor=:built, number=:built, state=:built,
        function_name=:built, unknown=:built),
    # A line gives a name another value while a second one stands for the value from before: an argument in an update that
    # gives the caller's name another value, or a name that an equation gives. A second name from a line of an update has a
    # value of its own.
    source_renewed=(;
        # An update has a copy of an argument with one value (`_kernel_expand`), and an equation a quantity of its own.
        number=:built,
        array=:built,
        # The update has a copy of the named tuple or the stream where it needs one, and is refused where it also writes into
        # it (`_hold_renewed!`): that has to be known when the call is built. So has the name of an equation (`_check_second_name`).
        stream=:elsewhere,
        named_tuple=:elsewhere,
        factor=:built,
        # A second name from a line is a copy. An argument that stands for a state is not, nor one that stands for a named tuple
        # with a field that an equation computes: a read after the line is refused.
        state=_arguments_that_follow,
        function_name=:built,
        unknown=:built,
    ),
    # A line makes a copy, as `e = copy(inner)`, and `e = inner` for a state `inner`. A copy of a value is one value.
    copied=(; stream=:built, array=:built, factor=:built, number=:built, function_name=:built, unknown=:built,
        # The copy has a value for each input, and the state's equations (`_clone_record!`).
        state=_copies_given_twice,
        # What an expression made of a state can be the state, and is one value here. A named tuple that is given a state takes
        # its values alone, and so does a state of another kind.
        named_tuple=_states_without_equations,
    ),
    # An update writes into an argument, as `a[1] = 5.0`, `a .= b` or `copy!(a, b)`. In Julia the name is a second one for the
    # caller's value.
    told_written=(;
        # The name is the caller's own where no line gives one of the two names another value (`_shares_array`). Otherwise, and
        # for the value of an equation, the update has a copy. The line of the call that makes it has the mark of a line that
        # gives a second name (`_kernel_told!`), so the rule of the first column asks it.
        array=:elsewhere,
        unknown=:elsewhere,
        # The same for `copy!` onto the whole of a factor, which Julia does not have. A write to a field of it reaches the
        # caller.
        factor=:elsewhere,
        # The name is the caller's own: a write to a field, a `copy!` and a draw reach the caller (`_kernel_expand`).
        stream=:built,
        named_tuple=:built,
        state=:built,
        # Nothing writes into a number or a function.
        number=:built,
        function_name=:built,
    ),
    # A line gives an argument of an update another value, as `a = 2 .* a`. In Julia the name stands for the new value from
    # there on, and the caller's stays as it is.
    told_renewed=(;
        # The update has a copy under the name (`_kernel_expand`).
        number=:built,
        array=:built,
        factor=:built,
        function_name=:built,
        # The update has a copy for the whole call (`_hold_given!`). A write to a field, a `copy!` or a draw that can come before
        # the line would be lost for the caller, and is refused (`_check_owned_write`).
        stream=:elsewhere,
        named_tuple=:elsewhere,
        # The name is the caller's own, and a state has no second value here: the line is refused (`_check_state_argument`, and
        # `_check_free_argument` for an update outside a state).
        state=:elsewhere,
        # Refused where the line gives a named tuple (`_check_told_unknown`): the caller's can be one too, and the build cannot
        # tell then which writes are the caller's.
        unknown=:elsewhere,
    ),
)

# Asks the finished method, `bodies`, what the table says of its names, and returns the bodies without the marks.
function _ask_names!(ctx, bodies, outputs)
    isnothing(ctx.layouts) && return bodies
    uses = _NameUses(_as_it_is(ctx), bodies, outputs)
    for column in _NAMES, rule in unique(column)
        rule isa Symbol || rule(uses, bodies)
    end
    _without_held(ctx, MethodInstruction[_without_names(body) for body in bodies])
end
