# Records: phase points and named tuples held by a state or a local.
#
# A record is a (possibly nested) `NamedTuple` of quantity names. It exists
# only while a method is built: every field is one flat quantity, or a value
# fixed when the method is built (`_Built`, kernel_static.jl). Copying a
# phase point gives the copy the same equations over its own sources, so a
# derived field that is current travels with the copy and any other is computed
# from the copied sources when it is read.

# A name on the left of an assignment, which can come to stand for a record.
struct _Name
    name::Symbol
end

Base.@nospecializeinfer function _holds_record(@nospecialize(x))
    x isa NamedTuple && return true
    x isa Tuple || return false
    for i in 1:nfields(x)
        _holds_record(getfield(x, i)) && return true
    end
    false
end
# The same for the value of one name, which is a list where it is a tuple: of numbers and arrays too (`_kernel_zip`).
_is_held_apart(@nospecialize(x)) = x isa Tuple || _holds_record(x)
_record_slots(@nospecialize(x)) = unique!(_record_slots!(Symbol[], x))
function _record_slots!(out, @nospecialize(x))
    x isa Symbol && return push!(out, x)
    # What the build fixed is no quantity, and neither is a state that was handed whole: its one field is a
    # scope (`_KernelWhole`).
    x isa Union{_Built,_KernelWhole} && return out
    for i in 1:nfields(x)
        _record_slots!(out, getfield(x, i))
    end
    out
end
Base.@nospecializeinfer function _map_record(@nospecialize(f), @nospecialize(x))
    x isa Symbol && return f(x)
    x isa Union{_Built,_KernelWhole} && return x
    values = Tuple(Any[_map_record(f, getfield(x, i)) for i in 1:nfields(x)])
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(values) : values
end

_quantity(ctx, n::Symbol) = ctx.quantities[ctx.index[n]]
_declared(ctx, n::Symbol) = haskey(ctx.index, n)
# The name an update gave its local, whose slot is `#update!_12_name`. Emitted
# code shows it, with a number if another quantity has the same name.
function _local_name(slot)
    m = match(r"^#[^#!]+!_\d+_(.+)$", String(slot))
    isnothing(m) ? slot : Symbol(m[1])
end
# What a refusal shows for the quantity `n`. The build names the quantities of one call of an update
# `#update_12_name`, whether the update has a `!` or not, and where it expands the call it writes down what the text
# has for each (`_kernel_expand`): the author's name, `_` for a result that the text drops, or words for a value
# that has no name in the text (`_said_local`, `_said_argument`).
# - `_text_name` is the name alone, for a place that takes a name: the left side of an equation that a refusal
#   shows, and a line that it advises. A value without a name in the text keeps the build's name there, which is no
#   plain name, so the equation is shown without its left side (`_equation_text`).
# - `_said_name` is what stands in a sentence: the name between backticks, or the words. `_said_bare` is the same
#   without the backticks, for a sentence that lists names so.
# A quantity that the build names from one of these, as a field of a record under the name, has what stands behind
# the update's start. Emitted code does not ask here: its names are `_local_name`'s, as they were.
function _text_name(ctx, n::Symbol)
    said = get(ctx.build.said, n, nothing)
    said isa Symbol && return said
    said isa String && return n
    start = _said_start(ctx, n)
    isnothing(start) ? _local_name(n) : Symbol(SubString(String(n), ncodeunits(first(start)) + 1))
end
# The start of the name `n` with the update whose call the build named it in, or `nothing` for a quantity that no
# call named: the longest start is the call's. `_said_update` is that update.
function _said_start(ctx, n::Symbol)
    name, found = String(n), nothing
    for start in ctx.build.starts
        s = first(start)
        startswith(name, s) && length(name) > length(s) && (isnothing(found) || length(s) > length(first(found))) &&
            (found = start)
    end
    found
end
_said_update(ctx, n::Symbol) = (start = _said_start(ctx, n); isnothing(start) ? nothing : last(start))
_said_bare(ctx, n::Symbol) = (said = _said_words(ctx, n); isnothing(said) ? String(_text_name(ctx, n)) : said)
_said_name(ctx, n::Symbol) = (said = _said_words(ctx, n); isnothing(said) ? "`$(_text_name(ctx, n))`" : said)
# The words for `n` where the text has no name for it, or `nothing`. One result of a call that names several is a field of
# the value of that call.
function _said_words(ctx, n::Symbol)
    said = get(ctx.build.said, n, nothing)
    said isa String && return said
    isnothing(said) && haskey(ctx.build.results, n) || return nothing
    whole, field = ctx.build.results[n]
    of = get(ctx.build.said, whole, nothing)
    of isa String ? "the field `$field` of $of" : nothing
end

# Whether `name` is one that the syntax pass gave a value of the update that is built, as that of what a method returns:
# no line of the text has it.
function _is_made_name(s, name::Symbol)
    update = _kernel_update(s)
    !isnothing(update) && _said_local(update.name, update.made, name) !== name
end
# The name `name` as the text of the update that is built has it: that of a `local` as its author wrote it, and none for a
# value that only the syntax pass gave a name.
function _name_of_text(s, name::Symbol)
    update = _kernel_update(s)
    said = isnothing(update) ? name : _said_local(update.name, update.made, name)
    said isa Symbol && said !== :_ ? String(said) : ""
end
# What a refusal says for the name `name` that takes a value in the line `line` of the author (`_kr_line_words`): the name
# between backticks, and for one that the syntax pass gave, as for what two `return`s give, a value of that line.
function _said_taker(s, name::Symbol, line::String="")
    _is_made_name(s, name) || return "`$name`"
    update = _kernel_update(s)
    said = _said_local(update.name, update.made, name)
    said isa Symbol ? "`$said`" : isempty(line) ? said : "a value of " * _line_said(s, "", "", line)
end
# A name of an update that comes to stand for another value has a quantity of its own from there on, `#name_12`. A
# refusal says it, and the fields of a record under it (`_say_fields!`), as the name itself.
_anew_name(s, name::Symbol) = Symbol("#", name, "_", length(s.source.index) + 1)
function _said_anew!(s, slot::Symbol, name::Symbol)
    update = _kernel_update(s)
    s.source.build.said[slot] = isnothing(update) ? name : _said_local(update.name, update.made, name)
    slot
end
# The words of `x` for its fields (`_say_fields!`), or `nothing` where they need none: a field of a name that the text has
# in a called update stands behind the start of its call (`_text_name`), and no line of the text can start `kept_low` from
# a value, as `_ways_out` would advise of a name with words.
function _field_words(ctx, x::Symbol)
    said = get(ctx.build.said, x, nothing)
    said isa Symbol && !isnothing(_said_start(ctx, x)) ? nothing : said
end
# The words for the quantities of the record `x`, whose name has the words `said`: `kept_low` for the field `low` of
# `kept`, as the build names the field of a record, and a field of the value where the text has no name for that.
_say_fields!(ctx, @nospecialize(x), ::Nothing) = nothing
Base.@nospecializeinfer function _say_fields!(ctx, @nospecialize(x), said::Union{Symbol,String})
    x isa Symbol && (get!(ctx.build.said, x, said); return)
    x isa Union{Tuple,NamedTuple} || return
    for i in 1:nfields(x)
        k = x isa NamedTuple ? fieldname(typeof(x), i) : i
        _say_fields!(ctx, getfield(x, i), said isa Symbol ? Symbol(said, :_, k) :
            x isa NamedTuple ? "the field `$k` of $said" : "entry $k of $said")
    end
end
# A line of an update between names, as a refusal says it: its two sides as the text has them, `right` empty where the
# line itself makes the named tuple, or `whole`, the words for a line that the front end made of a part of the author's
# statement (`_kr_line_words`).
function _line_said(s, left::String, right::String, whole::String="")
    update = _kernel_update(s)
    (isempty(whole) ? "`$left = $(isempty(right) ? "..." : right)`" : whole) *
        (isnothing(update) ? "" : " in `$(update.name)`")
end

# A name for a quantity that the build makes. It is none that `constants` gives, whatever the spelling: where an
# equation reads a name of `constants`, the run has that value and no other (`_read_quantity`). Nor is it one that the
# build knows of a held state or of a copy, which can have no quantity (`_known_origin`).
function _free_slot(ctx, name::Symbol)
    facts = ctx.build
    while _declared(ctx, name) || haskey(facts.constants, name) || haskey(facts.fixed, name) || haskey(facts.kept, name)
        name = Symbol(name, :_)
    end
    name
end
# The names that `states` have: their inputs, and what they assign.
function _text_names(@nospecialize(states::Tuple))
    names = Symbol[]
    for i in 1:nfields(states)
        state = getfield(states, i)
        state isa _KernelState && append!(names, _julia_names(state.inputs), _julia_names(state.fields))
    end
    Tuple(names)
end
_assigned_names(state::_KernelState) = Symbol[state.fields..., state.carried...]
# The `names` that a text assigns, each by the quantity that it is in the method. `beside` are all the names of the scope
# that the text is written in.
Base.@nospecializeinfer function _note_text_names!(ctx, names::Vector{Symbol}, @nospecialize(slots::NamedTuple),
        beside::Tuple{Vararg{Symbol}})
    for n in names
        slot = _record_get(slots, n, n)
        slot isa Symbol && get!(ctx.build.text_names, slot, _TextName(n, beside))
    end
end
# A name for the quantity of a value that another one holds: `z_position` for `z.position`. A text can assign a name that
# is spelt so and is a value of its own. The two would be one quantity, and a write of one would change the other without
# a word. So the build refuses that name (`_shared_said`), wherever its line stands. Where the text gave its own value
# first, that is a quantity already, and the field takes a free name. `field` is the name of the value in its holder, or
# its place in a tuple. With `entry` the holder is an array, whose entries have the field. Without `refuse` the spelling
# is a chance one, of a name in a text that does not hold the value: the field takes another name.
function _field_slot(ctx, name::Symbol, field::Union{Symbol,Int}; entry::Bool=false, refuse::Bool=true)
    name = _free_slot(ctx, name)
    while haskey(ctx.build.text_names, name)
        own = ctx.build.text_names[name]
        refuse && !isnothing(_holder_beside(own)) && throw(ArgumentError(_shared_said(own, field, entry)))
        name = _free_slot(ctx, Symbol(name, :_))
    end
    name
end
# The name in the same text with which the name begins, `inner` for `inner_total`: the longest one, or `nothing`.
function _holder_beside(own::_TextName)
    found = nothing
    for n in own.beside
        startswith(String(own.name), string(n, '_')) && (isnothing(found) || ncodeunits(String(n)) > ncodeunits(String(found))) &&
            (found = n)
    end
    found
end
function _shared_said(own::_TextName, field::Union{Symbol,Int}, entry::Bool=false)
    holder = _holder_beside(own)::Symbol
    also = "`$(own.name)` is also the build's name for"
    both = "so the method could not tell the two apart"
    ends = "give the value of the text another name"
    # What stands between the two holds the value in turn, as `inner` in `outer.inner.total`. With an underscore in it the
    # name does not say where the dots are: `y_a_b_c` is `y.a.b.c` or `y.a_b.c`.
    rest, last = chopprefix(String(own.name), string(holder, '_')), string('_', field)
    between = endswith(rest, last) ? string(chopsuffix(rest, last)) : ""
    what = field isa Int ? "part $field of `$holder`" : entry ? "the `$field` of the entries of `$holder`" :
        occursin('_', between) ? "the `$field` that `$holder` holds" : nothing
    isnothing(what) || return "$also $what, $both. $(uppercasefirst(ends))"
    way = isempty(between) ? "$holder.$field" : all(isdigit, between) ? "$holder[$between].$field" : "$holder.$between.$field"
    "$also `$way`, $both. Write `$way = ...` to change what `$holder` holds, or $ends"
end
# The quantity `name` with the type and the layout of `like`, from which a copy gives it a value.
function _slot_like!(ctx, name::Symbol, like::Symbol)
    _source_slot(ctx, name)
    _same_type!(ctx, name, like)
    _layout_rule!(only, ctx, (name,), (like,))
    name
end

# The writable sources of a record: its fields without an equation, and those
# whose equation only says where the initial value comes from.
_is_root(ctx, n) = isnothing(_quantity(ctx, n).kernel) || n in ctx.roots

"""
Declare quantities with the equations of `record` over sources of their own.

A field that the build knows, as one that stands for a name of `constants`, has no quantity unless an equation reads
it as a number. The copy keeps what is known of it (`_BuildFacts.kept`): the field is a quantity of the copy that takes
the number, and for a `Symbol` or `nothing` a name without one, until a text gives it a value of the run.

With `values`, no equation goes with the copy: every field is a source that takes the value of the field it was made
of. That is a named tuple which an update writes with `(; ...)`. A copy of a state, as `y = copy(x)` or `y = x` in an
update, keeps every equation, and so does a state that stands in such a named tuple, as `x` in `(; a=x, b=2.0)`: it is
copied as a state (`_is_state_record`), over sources of its own, and the fields around it are values.

`refuse` is `_field_slot`'s.
"""
Base.@nospecializeinfer function _clone_record!(s, stem::Symbol, @nospecialize(record), values::Bool=false,
        refuse::Bool=true)
    ctx = s.source
    # A name of `constants` that a text reads as a value has a quantity (`_read_quantity`). Where the name gives a
    # `Symbol` or `nothing`, nothing sets it, and no copy takes it from there.
    number(n) = (known = _known_name(ctx, n); isnothing(known) || _known_value(ctx, known) isa Union{Bool,Integer})
    around = values ? _without_states(s, record) : record
    fields = filter(n -> _declared(ctx, n) && number(n), _record_slots(around))
    within = Set{Symbol}(fields)
    # What the state was given for its inputs. In the copy each input is a value, also one that an equation around the state
    # gives: after `inner = weighed(x, double)` with `double = 2x`, a write into the first input of a copy leaves the second.
    inputs, twice = values ? (Set{Symbol}(), Set{Symbol}()) : _given_slots(s, record)
    # An equation moves to the copy if the copy holds everything it depends on, and none where the copy is of values.
    grounded = Dict{Symbol,Bool}()
    function is_grounded(n)
        values && return false
        haskey(grounded, n) && return grounded[n]
        grounded[n] = _is_root(ctx, n) || n in inputs ? n in within : all(is_grounded, _quantity(ctx, n).dependencies)
    end
    inside = Dict{Symbol,Bool}()
    function reaches(n)
        haskey(inside, n) && return inside[n]
        inside[n] = n in within || (!_is_root(ctx, n) && any(reaches, _quantity(ctx, n).dependencies))
    end
    copies, names = Dict{Symbol,Symbol}(), Dict{Symbol,Symbol}()
    # Each path below `stem` => the field at its end.
    ends = Dict{Symbol,Union{Symbol,Int}}()
    function below(path, x, i)
        field = x isa NamedTuple ? fieldname(typeof(x), i) : i
        name = Symbol(path, :_, field)
        ends[name] = field
        name
    end
    slot_at(path) = haskey(ends, path) ? _field_slot(ctx, path, ends[path]; refuse) : _free_slot(ctx, path)
    function label!(x, path)
        x isa Symbol && return get!(names, x, path)
        x isa Union{_Built,_KernelWhole} && return
        for i in 1:nfields(x)
            label!(getfield(x, i), below(path, x, i))
        end
    end
    label!(around, stem)
    added = Pair{Symbol,Quantity}[]
    function copy!(n)
        haskey(copies, n) && return copies[n]
        q = _quantity(ctx, n)
        to = copies[n] = haskey(names, n) ? slot_at(names[n]) : _field_slot(ctx, Symbol(stem, :_, n), n; refuse=false)
        _source_slot(ctx, to)
        _same_type!(ctx, to, n)
        _layout_rule!(only, ctx, (to,), (n,))
        if !_is_root(ctx, n) && n ∉ inputs && is_grounded(n)
            dependencies = map(d -> reaches(d) ? copy!(d) : d, q.dependencies)
            ctx.quantities[ctx.index[to]] = Quantity(to, dependencies, q.kernel)
        end
        if haskey(ctx.seconds, n) && !isnothing(_quantity(ctx, to).kernel) && is_grounded(ctx.seconds[n])
            ctx.seconds[to] = copy!(ctx.seconds[n])
        end
        to
    end
    foreach(copy!, fields)
    # A value that the record holds in several fields is one value in each: the
    # first field takes the copy with its equation, a later one a slot of its own.
    # `unset` are the fields without a quantity of which nothing is known: no text has given them a value so far.
    # In the copy of a state (`state`), a name for reading (`_kernel_names!`) is one too: it names the quantities of the
    # copy, so the two cannot differ, and the copy can be taken back. A copy of such a name alone is of values.
    placed, unset = Set{Symbol}(), Dict{Symbol,Symbol}()
    read = values ? Set{Symbol}() : _read_in_copy(ctx, record)
    # What a state gave to one that it holds, as `u` in `part = weighed(u, t)`, is one value in the copy too (`given`).
    function place(x, path, state=false, given=false)
        if x isa Symbol
            state && haskey(copies, x) && x in read && return copies[x]
            given && haskey(copies, x) && x ∉ twice && return copies[x]
            known = _known_origin(ctx, x)
            to = if haskey(copies, x) && x ∉ placed
                push!(placed, x)
                copies[x]
            elseif haskey(copies, x)
                _slot_like!(ctx, slot_at(path), x)
            elseif isnothing(known)
                get!(() -> slot_at(path), unset, x)
            else
                value = _known_value(ctx, known)
                value isa Union{Bool,Integer} ? _slot_like!(ctx, slot_at(path), _built_quantity(s, value)) :
                    slot_at(path)
            end
            isnothing(known) || (ctx.build.kept[to] = known)
            # A copy of a copy whose field a line gave a value of the run before this one (`_copied_field`).
            haskey(copies, x) && _is_kept(ctx, to) && get(ctx.build.given, x, _LEFT) != _LEFT &&
                (ctx.build.given[to] = ctx.build.depth)
            return to
        end
        x isa Union{_Built,_KernelWhole} && return x
        values && x !== record && _is_state_record(s, x) && return _clone_record!(s, path, x, false, refuse)
        named = state ? _only_read(ctx, x) : nothing
        state = !isnothing(named) || !values && _names_inside(ctx, x)
        inner = values || !(x isa NamedTuple) ? nothing : _state_behind(s, x)
        # A phase point has a quantity of its own for each input, wherever it stands.
        taken = isnothing(inner) || x === record || !(inner.kind isa _KernelState) ? Symbol[] : inner.inputs
        fields = Tuple(Any[place(getfield(x, i), below(path, x, i), state,
                given || x isa NamedTuple && fieldname(typeof(x), i) in taken) for i in 1:nfields(x)])
        isnothing(named) || return _note_only_read!(ctx, named[1], NamedTuple{fieldnames(typeof(x))}(fields), named[3])
        x isa NamedTuple || return fields
        made = NamedTuple{fieldnames(typeof(x))}(fields)
        isnothing(inner) || _note_state!(ctx, path, made, inner.kind, inner.inputs)
        made
    end
    copied = _copied_holders(s, record, place(record, stem), Any[])
    _say_fields!(ctx, copied, _field_words(ctx, stem))
    values || _note_given_twice!(s, stem, record, copied, twice)
    copied
end

# Whether the record `x` is a state itself: one that the text holds, a phase point, or a copy of one. A copy is known by
# a field that an equation gives, or by a name for reading (`_only_read`). The build makes the named tuples that a line
# writes one by one, from the innermost, so one that stands in another is marked by then (`_kernel_store!`).
Base.@nospecializeinfer function _is_state_record(s, @nospecialize(x))
    ctx = s.source
    x isa NamedTuple && _names_inside(ctx, x) || return false
    isnothing(_kernel_held(s, x)) || return true
    for i in 1:nfields(x)
        field = getfield(x, i)
        (field isa Symbol ? _declared(ctx, field) && !_is_root(ctx, field) : !isnothing(_only_read(ctx, field))) &&
            return true
    end
    false
end
# `x` with nothing in the place of each state that stands in it.
Base.@nospecializeinfer function _without_states(s, @nospecialize(x))
    x isa Union{Tuple,NamedTuple} || return x
    parts = Tuple(Any[_is_state_record(s, getfield(x, i)) ? () : _without_states(s, getfield(x, i)) for i in 1:nfields(x)])
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(parts) : parts
end

# A state that gave itself whole to a state it holds, `inner = part(__self__)` in the text of the state held as `m`, is
# the holder of `m.inner` (`_KernelWhole`). After `snap = m` the holder of `snap.inner` is `snap`: `snap.inner.owner.n`
# is `snap.n`. So the copy of such a state gets a scope of its own, in which the names are the fields of the copy.
# `from` is the record that was copied and `to` the copy, with the holders of `from` still in it. `holders` are the
# states whose records hold `from`, each as its scope => the copy's. A holder that is not copied with the state, as that
# of `inner` in `snap = inner`, stays the holder.
Base.@nospecializeinfer function _copied_holders(s, @nospecialize(from), @nospecialize(to), holders::Vector{Any})
    _holds_whole(to) || return to
    if to isa _KernelWhole
        for (scope, copied) in holders
            scope.records === to.scope.records && return _KernelWhole(copied)
        end
        return to
    end
    facts, outer = s.source.build, length(holders)
    if from isa NamedTuple
        # A held state is known by the record that was copied as it is where a record is looked up: a name of it
        # can stand there for the record that the state has made under it since it was set up (`_reads_member`).
        # A copy that was made before is known by its record as the copy left it.
        scopes = Any[last(h).scope for h in facts.held_states if _reads_member(last(h), from)]
        append!(scopes, (scope for (record, scope) in facts.holders if record === from))
        for scope in scopes
            push!(holders, scope => _KernelScope(scope.source, scope.bindings, scope.constants, (;),
                scope.methods, Dict{Symbol,Any}(), nothing, Dict{Symbol,Any}(), Dict{Symbol,Any}(), scope.prologue,
                scope.active, scope.reader))
        end
    end
    values = Tuple(Any[_copied_holders(s, getfield(from, i), getfield(to, i), holders) for i in 1:nfields(to)])
    made = to isa NamedTuple ? NamedTuple{fieldnames(typeof(to))}(values) : values
    for (_, copied) in @view holders[outer+1:end]
        for i in 1:nfields(made)
            copied.records[fieldname(typeof(made), i)] = getfield(made, i)
        end
        push!(facts.holders, made => copied)
    end
    resize!(holders, outer)
    made
end
Base.@nospecializeinfer function _holds_whole(@nospecialize(x))
    x isa _KernelWhole && return true
    x isa Union{Tuple,NamedTuple} || return false
    for i in 1:nfields(x)
        _holds_whole(getfield(x, i)) && return true
    end
    false
end

# Whether `d` takes `n` for the first time in one copy, whose pairs `given` has. Two fields of a record can name one
# quantity, and then the copy gives it one value. An array has an entry for each of two inputs that were given one
# quantity, and for each input of a held state that is one of its holder: there the later value stands (`later`).
function _first_pair!(ctx, given::Dict{Symbol,Symbol}, d::Symbol, n::Symbol, later::Bool=false)
    again = haskey(given, d)
    get!(given, d, n) === n || later && return true
    given[d] === n || throw(ArgumentError("a record copy writes $(_said_bare(ctx, d)) twice: the record that " *
        "takes the copy has it under two names, and the other one has a value for each. Assign the fields that are " *
        "meant one by one"))
    !again
end

# The number of a round has a value in the loop. Where a named tuple takes it before another line has read it, as in
# `(; low=k, b=1.0)`, it gets its quantity here: a name without one is taken for a name without a value.
Base.@nospecializeinfer function _read_rounds!(ctx, @nospecialize(record))
    isempty(ctx.build.rounds) && return
    foreach(n -> n in ctx.build.rounds && _source_slot(ctx, n), _record_slots(record))
end

# The fields to copy, with the unnamed intermediate results behind them. A
# field whose two equations differ is copied by value. This is the one place where a
# copy leaves out a pair: one name for both, or a name that has no quantity. What
# the build knows of such a name was asked before (`_kernel_copy_known!`), so what is
# left has no value: no statement built so far reads it or gives it one. One that is
# built later can run earlier, in a loop, so the copy notes the pair (`_left_out!`).
function _record_lanes(ctx, outputs, inputs)
    lanes, forced = Pair{Symbol,Symbol}[], Symbol[]
    pairs = Dict{Symbol,Symbol}()
    for (d, n) in zip(outputs, inputs)
        _declared(ctx, n) && _declared(ctx, d) && d !== n || continue
        _first_pair!(ctx, pairs, d, n) && push!(lanes, d => n)
    end
    function same_equation(d, n)
        d === n && return true
        get(pairs, d, nothing) === n && return true
        a, b = _quantity(ctx, d), _quantity(ctx, n)
        !_is_root(ctx, d) && !_is_root(ctx, n) && a.kernel === b.kernel || return false
        all(splat(same_equation), zip(a.dependencies, b.dependencies)) || return false
        haskey(pairs, d) || push!(lanes, d => n)
        pairs[d] = n
        true
    end
    for (d, n) in copy(lanes)
        a, b = _quantity(ctx, d), _quantity(ctx, n)
        isnothing(a.kernel) && continue
        !_is_root(ctx, d) && a.kernel === b.kernel &&
            all(splat(same_equation), zip(a.dependencies, b.dependencies)) || push!(forced, n)
    end
    lanes, forced
end

# `apart` are the pairs that were left out where the fields were paired (`_kernel_copy_fields!`).
function _copy_lanes(ctx, outputs, inputs, forced=Symbol[], apart=Pair{Symbol,Symbol}[])
    lanes, differing = _record_lanes(ctx, outputs, inputs)
    marks = _left_out!(ctx, outputs, inputs, apart)
    isempty(lanes) && return Sequence(marks...)
    Sequence(Materialize.(unique!([forced; differing]))...,
        CopyFields(Tuple(first.(lanes)), Tuple(last.(lanes))), marks...)
end
Base.@nospecializeinfer function _kernel_copy_record(s, @nospecialize(dest), @nospecialize(src), said::Tuple=())
    _holds_record(dest) || _holds_record(src) || return _kernel_copy(s, dest, src, said)
    _read_rounds!(s.source, src)
    asked = length(s.source.build.returned)
    _ask_copied!(s, dest, src)
    to, from = _kernel_paired(s, dest, src), _kernel_paired(s, src, dest)
    _check_copied_whole(s, to, from, said)
    # Two named tuples of values are copied with the same fields, and with no others.
    _check_copied_fields(s, dest, src, said)
    # No field of a state that another state holds which the build knows takes a value of the run.
    _kernel_copy_asked(s, dest, src)
    outputs, inputs, apart = Symbol[], Symbol[], Pair{Symbol,Symbol}[]
    states = _holds_state(s, dest) || _holds_state(s, src)
    _kernel_copy_fields!(s.source, outputs, inputs, to, from, states ? apart : nothing)
    _leave_computed!(s, outputs, inputs, dest, src)
    # A field of `src` whose value the build knows gives that value (`_kernel_copy_known!`).
    _kernel_copy_known!(s, outputs, inputs, 1)
    _kernel_returned(s.source, asked, _copy_lanes(s.source, outputs, inputs, Symbol[], apart))
end

# `copy!(to, from)` between states of two kinds leaves out what an equation of `to` gives: it follows the copy, and the
# equations of `from` make something else of the same inputs.
Base.@nospecializeinfer function _leave_computed!(s, outputs::Vector{Symbol}, inputs::Vector{Symbol}, @nospecialize(dest), @nospecialize(src))
    dest isa NamedTuple && src isa NamedTuple || return
    to, from = _state_behind(s, dest), _state_behind(s, src)
    (isnothing(to) || isnothing(from) || _is_one_kind(to.kind, from.kind)) && return
    given = Set{Symbol}(getfield(dest, f) for f in to.inputs if isdefined(dest, f) && getfield(dest, f) isa Symbol)
    # A name of `constants` has no quantity, and no equation gives it (`_kernel_copy_known!`).
    left = Bool[d in given || !_declared(s.source, d) || _is_root(s.source, d) for d in outputs]
    keepat!(outputs, left)
    keepat!(inputs, left)
    nothing
end

# `x` as it is copied from or to `other`. A named tuple that a quantity holds as one value stands for its fields where
# `other` is a record, so that a text means the same however the build holds each of the two.
Base.@nospecializeinfer function _kernel_paired(s, @nospecialize(x), @nospecialize(other))
    other isa NamedTuple || return x
    x isa Symbol && return x === :self ? x : _parts!(s.source, x)
    x isa NamedTuple || return x
    NamedTuple{fieldnames(typeof(x))}(Tuple(Any[isdefined(other, k) ? _kernel_paired(s, getfield(x, k), getfield(other, k)) :
        getfield(x, k) for k in _julia_names(fieldnames(typeof(x)))]))
end
# Whether a side of a copy is a state, and no record of values. A state is what the text holds as one (`gate =
# switched(...)` among the equations, also where it was handed to an update), and a record of which an equation gives
# a field: a phase point that the method is given a kernel for, a group that names results of such a kernel, and a
# record whose field the equations of the state give. A named tuple that an update writes with `(; ...)` is a record
# of values, and so is a copy of one: it takes no equation of the fields it was made of (`_clone_record!`). The store
# marks the record that it makes for such a line (`_kernel_store!`), since the named tuple of the line has the names
# of the values it was made of. Where the mark is lost, as in an entry of a bank, the record is asked by its
# equations alone, and has none. A state that stands in a marked record is asked by itself, as in `t.a = spare`.
# One value that holds a named tuple is a record of values. A record with a state in a field is asked as the state is,
# where no line of an update wrote it.
Base.@nospecializeinfer function _holds_state(s, @nospecialize(x))
    x isa _KernelWhole && return true
    x isa Union{Tuple,NamedTuple} || return false
    ctx = s.source
    x in ctx.build.tuples && return false
    x isa NamedTuple && !isnothing(_kernel_held(s, x)) && return true
    # By a loop: a closure over the record would be of a type of its own for each tuple of names.
    for i in 1:nfields(x)
        field = getfield(x, i)
        if field isa Symbol
            _declared(ctx, field) && !_is_root(ctx, field) && return true
        elseif _holds_state(s, field)
            return true
        end
    end
    false
end
# `copy!(to, from)`, `copy!!` and `copyto!` between two named tuples of which neither is a state: the two have the
# same fields, as far down as the build knows them. With fewer fields in `from`, a field of `to` would keep its value
# without a word, and with more, a field of `from` would be left out: 0.1.96 copied the fields
# that both have. Where one of the two is a state, the copy takes the fields that both have, as the samplers of this
# package copy between a phase point and a named tuple of some of its fields: what an equation of `to` gives follows
# the copy, the other inputs of `to` stay, and a field that `to` lacks is not copied. `said` is the call and its two
# sides as the text has them. The copy itself says that the two sides are alike, so the example of an input that has
# the name of one of them alone is not asked. Where one side is a record the copy takes the other apart first
# (`_kernel_paired`), by such an example too, and the fields that it finds are asked here.
Base.@nospecializeinfer function _check_copied_fields(s, @nospecialize(dest), @nospecialize(src), said::Tuple)
    (_holds_state(s, dest) || _holds_state(s, src)) && return
    apart = _fields_apart(s.source, dest, src)
    isnothing(apart) && return
    path, held, given = apart
    update = _kernel_update(s)
    named = length(said) == 3
    # A side that the text gives no name, as a named tuple that is written in the call, has one of the syntax pass. It is
    # shown by its expression (`_said_local`), and the words write no line with it.
    words(x) = isnothing(update) ? Symbol(x) : _said_local(update.name, update.made, Symbol(x))
    to, from = named ? (words(said[2]), words(said[3])) : ("the target", "the source")
    written = to isa Symbol && from isa Symbol
    at(x) = x isa Symbol ? "`" * join(Any[x; path], ".") * "`" : isempty(path) ? x : "`" * join(path, ".") * "` in $x"
    line = (written ? "`$(said[1])($to, $from)`" : named ? "`$(said[1])`" : "A copy") *
        (isnothing(update) ? "" : " in `$(update.name)`")
    stays, lost = Tuple(setdiff(held, given)), Tuple(setdiff(given, held))
    would = isempty(lost) ? "leave $stays of $(at(to)) as it is" : isempty(stays) ? "not take $lost of $(at(from))" :
        "leave $stays of $(at(to)) as it is and not take $lost of $(at(from))"
    common = intersect(held, given)
    # The words name the line only in the form that a test builds: a field of the two names themselves.
    advice = "Assign the fields that are meant one by one" * (written && isempty(path) && !isempty(common) ?
        ", as in `$to.$(first(common)) = $from.$(first(common))`" : "")
    throw(ArgumentError("$line copies between two named tuples that do not have the same fields: $(at(to)) has the " *
        "fields $held and $(at(from)) has $given. The copy would $would. $advice"))
end
# The same line where one side is a record and the other one value of which the build knows no fields. An argument of an
# update is said by what the caller holds, for which `hints` gives the fields.
Base.@nospecializeinfer function _check_copied_whole(s, @nospecialize(to), @nospecialize(from), said::Tuple)
    to isa Symbol && from isa NamedTuple || to isa NamedTuple && from isa Symbol || return
    record, one, at = to isa Symbol ? (from, to, 2) : (to, from, 3)
    one !== :self && _unknown_value(s.source, one) || return
    update = _kernel_update(s)
    words(x) = isnothing(update) ? Symbol(x) : _said_local(update.name, update.made, Symbol(x))
    sides = length(said) == 3 ? (words(said[2]), words(said[3])) : ()
    written = !isempty(sides) && all(x -> x isa Symbol, sides)
    line = written ? "`$(said[1])($(join(sides, ", ")))`" : "A copy"
    length(said) == 3 && (one = get(s.source.build.frame.callers, Symbol(said[at]), one))
    # A line for each field is no way out: nothing else would say what the one value holds (`_resolve_layouts!`).
    throw(ArgumentError("$line$(isnothing(update) ? "" : " in `$(update.name)`") copies between a named tuple with the " *
        "fields $(fieldnames(typeof(record))) and one value, of which the build knows no fields. " *
        _name_or_hint_said(one)))
end
# At the end of the build: an update wrote the whole of the argument `name` that it was told, and had a copy of what `slot`
# holds, of which the build knew nothing at the call. That is right for an array and a number. A named tuple is the
# caller's. With `hints` the same line writes it, or is refused in a free update (`_check_free_argument`). `how` is
# `:copied` for `copy!` (`_hands_unknown!`), and `:given` for a line that gives the name another value, `:free` in a free
# update (`_note_given!`).
function _check_copied_onto(layouts, slot::Symbol, update::Symbol, name::Symbol, how::Symbol)
    held = get(layouts.values, slot, nothing)
    held isa NamedTuple || return
    own = get(layouts.owned, slot, nothing)
    isnothing(own) || throw(ArgumentError(_owned_said(own, true)))
    whose = Base.isidentifier(slot) ? "which was told `$slot`" : "which the call gave"
    fields = fieldnames(typeof(held))
    how === :copied && throw(ArgumentError("`$update` copies another value onto its argument `$name`, $whose. The build " *
        "finds only at its end that this is a named tuple, with the fields $fields, so `$name` would be a copy, and the " *
        "caller's value would stay as it is. $(_name_or_hint_said(slot))"))
    begins = "`$update` gives another value to its argument `$name`, $whose. That is a named tuple with the fields " *
        "$fields, and the build did not know them where the update was called"
    how === :free && throw(ArgumentError("$begins. $(_free_name_said(name, slot))"))
    throw(ArgumentError("$begins. $(_hints_or_name_said(name, slot))"))
end
# `to = from`, where `to` held the record `dest` before the line and takes the record `value` with other fields, as
# far down as the build knows them. In Julia the name stands for the other value from there on, whole. By reading its
# source, 0.1.96 copied the fields that both have, so a field of `to` kept its value and was read after, without a word.
# Between a state and a value with other fields the words advise the copy, which takes the fields that both have
# (`_check_copied_fields`). Between two named tuples of values the new one gets a name of its own. A name that others
# hold, and a named tuple that the line makes for a value of the state, are refused before this in words of their own
# (`_check_other_record`, `_check_fields_given`), and an argument that the call itself made takes any named tuple
# (`_made_anew`). `left` and `right` are the two sides of the line as the text has them, and `whole` the words for the
# line where they do not say it (`_line_said`). Where the line itself makes the named tuple, `made`, `right` is empty,
# and the value is one of values, whatever its fields were read from.
Base.@nospecializeinfer function _check_assigned_fields(s, @nospecialize(target), @nospecialize(dest), @nospecialize(value),
        left::String, right::String, whole::String, made::Bool)
    dest isa NamedTuple && value isa NamedTuple || return
    apart = _fields_apart(s.source, dest, value)
    isnothing(apart) && return
    path, held, given = apart
    isempty(left) && target isa _Name && (left = String(target.name))
    isempty(left) && (left = "...")
    line = _line_said(s, left, right, whole)
    there = "`" * join(Any[left; path], ".") * "`"
    inside = isempty(path) ? "" : " in `" * join(path, ".") * "`"
    # What two `return`s of a method give, one of them under a condition of the run (`_own_anew`): no line has the name.
    target isa _Name && _is_made_name(s, target.name) && throw(ArgumentError("$line gives a value with the fields " *
        "$given$inside under a condition or in a loop that the run decides, in a place that holds one with the fields " *
        "$held$inside. Which fields the value there has is decided when the method is built. Give that place values with " *
        "the same fields alone"))
    if _holds_state(s, dest) || !made && _holds_state(s, value)
        # The words name a copy only in a form that a test builds: between two names, or from a name of its own.
        name(x) = !isempty(x) && all(c -> isletter(c) || isdigit(c) || c == '_', x)
        other = name(right) ? "`" * join(Any[right; path], ".") * "`" : "the value"
        advice = name(left) && name(right) ? " To copy the fields that both have, write `copy!($left, $right)`" :
            name(left) && made ? " To copy the fields that both have, give the value a name of its own and copy " *
                "it, as in `copy!($left, part)`" : " A copy takes the fields that both have"
        throw(ArgumentError("$line is between a state and a value with other fields: $there has the fields $held and " *
            "$other has $given. An assignment gives a name the whole of the other value.$advice"))
    end
    # A name that the update owns comes here under a condition or in a loop of the run alone (`_own_anew`).
    target isa _Name && _own_name(s, target.name) && throw(ArgumentError("$line gives `$left` a named tuple with the " *
        "fields $given$inside under a condition or in a loop that the run decides, and $there holds a named tuple with " *
        "the fields $held. Which fields `$left` has is decided when the method is built, so it takes the same fields " *
        "there. Give the new named tuple a name of its own"))
    throw(ArgumentError("$line gives `$left` a named tuple with the fields $given$inside, and $there holds a named " *
        "tuple with the fields $held. Other methods of the state may read $there with those fields, so it takes a " *
        "named tuple with the same fields only. Give the new named tuple a name of its own"))
end
# `to = from` between two named tuples with the same fields, where one of them holds a named tuple in a field and the other
# holds one value there: `nest = (; part=1.0, n=1.0)`, where `nest.part` has fields. `dest` and `value` are the two as they
# are copied (`_kernel_paired`), so what is one value there is one of which the build knows no fields. What a field holds
# is decided when the method is built, also for a name that the update owns, and the words name the field.
# `left`, `right` and `whole` are as in `_check_assigned_fields`.
Base.@nospecializeinfer function _check_inside(s, @nospecialize(target), @nospecialize(dest), @nospecialize(value),
        left::String, right::String, whole::String)
    found = _kinds_apart(dest, value)
    isnothing(found) && return
    path, held, given = found
    ctx = s.source
    isempty(left) && (left = target isa _Name ? String(target.name) : "...")
    line = _line_said(s, left, right, whole)
    kind(x) = x isa NamedTuple ? "a named tuple with the fields $(fieldnames(typeof(x)))" : "one value"
    # What two `return`s of a method give, as in `_check_assigned_fields`: no line of the text has the name.
    target isa _Name && _is_made_name(s, target.name) && throw(ArgumentError("$line gives $(kind(given)) in " *
        "`$(join(path, "."))` under a condition or in a loop that the run decides, in a place that holds $(kind(held)) " *
        "there. Which of the two stands there is decided when the method is built. Give that place values with the same " *
        "fields alone"))
    there = "`" * join(Any[left; path], ".") * "`"
    decided = "Which of the two it holds is decided when the method is built. Give the new named tuple a name of its own"
    held isa NamedTuple && throw(ArgumentError("$line gives one value to $there, which holds a named tuple with the fields " *
        "$(fieldnames(typeof(held))). " * (_nothing_says(ctx, given) ? "The build does not know the fields of that value, " *
            "so it cannot write them there. $(_name_or_hint_said(given))" : decided)))
    line *= " gives a named tuple with the fields $(fieldnames(typeof(given))) to $there"
    throw(ArgumentError(_nothing_says(ctx, held) ? "$line. The build does not know that the value there is a named tuple " *
        "with these fields, so it cannot write them there. Give the new named tuple a name of its own" :
        "$line, which holds one value. $decided"))
end
# The first place in which one of the records `held` and `given` has a named tuple and the other one value: the fields that
# lead there, and what each of the two has. `nothing` where there is none.
Base.@nospecializeinfer function _kinds_apart(@nospecialize(held), @nospecialize(given), path::Vector{Symbol}=Symbol[])
    one(@nospecialize(x)) = x isa Symbol && x !== :self
    (held isa NamedTuple && one(given) || one(held) && given isa NamedTuple) && return path, held, given
    held isa NamedTuple && given isa NamedTuple || return nothing
    for k in _julia_names(fieldnames(typeof(held)))
        isdefined(given, k) || continue
        found = _kinds_apart(getfield(held, k), getfield(given, k), Symbol[path; k])
        isnothing(found) || return found
    end
    nothing
end
# `name = ...` gives the record `value` to a name that holds one value, under a condition or in a loop of the run that
# this update opened. The name would come to stand for a record of its own from that line on (`_kernel_store!`), and
# which of the two a name stands for is decided when the method is built. A read after the condition is then of a field
# of the record, which has no value where the run did not take the line, and the resolver refuses that in words that
# name no line of the text (`_demand!`). In a loop the body is built once, so what the line reads of the
# name is the value of before the loop in every round: a wrong value without a word. Runs of 0.1.96 gave
# the two. A read under the condition alone has neither fault, and 0.1.96 builds that text as Julia means it. It is
# refused with the others, since nothing here knows what comes after the line: a stopgap, until the name keeps what it
# held where the run does not take the line. Not met: a first value under a condition, where the name stands for
# nothing before the line; and a name that holds a record, whose fields are written where the run takes the line. For
# an argument that the call itself made the same is refused before this, in words of its own (`_made_anew`). `left`,
# `right` and `whole` are as in `_check_assigned_fields`.
Base.@nospecializeinfer function _check_tuple_under_condition(s, name::Symbol, dest::Symbol, @nospecialize(value),
        left::String, right::String, whole::String)
    _holds_record(value) || return
    facts = s.source.build
    facts.depth > facts.frame.floor || return
    isempty(left) && (left = String(name))
    line = _line_said(s, left, right, whole)
    # A tuple with a named tuple inside, as a call can tell it: `take!((left, right))`.
    value isa NamedTuple || throw(ArgumentError("$line gives `$name` a tuple with a named tuple inside under a condition " *
        "or in a loop that the run decides, where `$name` holds one value. `$name` would stand for the tuple from that " *
        "line on, whichever way the run goes: which of the two a name stands for is decided when the method is built. " *
        "Give the new value a name of its own"))
    # The one value takes another name, and the name named tuples alone. That is built wherever the value is given: before
    # the condition, inside a loop, in an arm, and in an update that is built once for each of its calls. The name itself
    # cannot take the named tuple first: inside a loop that line would be refused here as well. The line reads every
    # field of the value, so it is not advised where the build knows that these are others.
    held, fields = _whole_type(s.source, dest), fieldnames(typeof(value))
    same = isnothing(held) || issetequal(fieldnames(held), fields)
    # What two `return`s of a method give: no line of the text has the name, so none can give it another.
    _is_made_name(s, name) && throw(ArgumentError("$line gives a named tuple with the fields $fields under a condition or " *
        "in a loop that the run decides, in a place that holds one value. Which of the two stands there is decided when " *
        "the method is built. " * (same ? "Give the one value a name of its own, as `made`, and where it is a named tuple " *
        "with these fields, write `(; $(join(("$k=made.$k" for k in fields), ", ")))` in its place" :
        "Give that place named tuples with the same fields alone")))
    advice = if same
        "Let `$name` hold named tuples alone: give the one value another name, as `$(name)_made`, and write `$name = (; " *
            "$(join(("$k=$(name)_made.$k" for k in fields), ", ")))`. Or give the new value a name of its own"
    else
        "Give the new value a name of its own"
    end
    throw(ArgumentError("$line gives `$name` a named tuple under a condition or in a loop that the run decides, where " *
        "`$name` holds one value. `$name` would stand for the named tuple from that line on, whichever way the run " *
        "goes: which of the two a name stands for is decided when the method is built. $advice"))
end
# A value of a state has one place where someone reads it besides the method that has the line: an equation of the state;
# a state that this one holds and that was given the value; for a value of a held state, the state that holds it; and
# another method of the same build that was built before.
# They read the quantity, whatever a method gives its name. A name that came to stand for a named tuple of the method's
# own would be a second place beside it, and whoever reads the first would go on with the old value without a word. By
# reading its source, that is what 0.1.96 did. So a line writes the fields of the value that is there (`_kernel_taking`),
# and where the build cannot do that the line is refused (`_check_held_value`).
#
# The quantities that an equation makes or reads, and those that a held state was given: a value, or a named tuple of
# values. What it was given as a whole state is that state's own, and stands under the last of the three above. It is
# called when the equations of the states are built, and no method is.
function _note_places!(s)
    placed = s.source.build.placed
    for quantity in s.source.quantities
        isnothing(quantity.kernel) || push!(placed, quantity.name)
        union!(placed, quantity.dependencies)
    end
    for (_, member) in s.source.build.held_states, i in 1:nfields(member.record)
        given = getfield(member.record, i)
        given isa NamedTuple && !isnothing(_kernel_held(s, given)) && continue
        union!(placed, setdiff!(_record_slots(given), member.own))
    end
end
# The same for the methods of one build, which run in any order and go by the same quantities. Called when a method is
# built, for those that come after it. A name that has had a named tuple from its first line on stands for that in each.
function _note_shared!(s)
    union!(s.source.build.shared, (quantity.name for quantity in s.source.quantities))
    empty!(s.source.build.given)
    nothing
end
# And for the lines of one method, which runs again: where it reads a value of the state before a line of it gives one, as
# in `out = kept.mu` and then `kept = (; mu=0.0, n=x)`, the first call reads the caller's value and the next one the
# line's. Called where a line gives the quantity `dest` a value. `_LEFT`: only an arm or the body of a loop that has ended
# gave it one, and no line has read it since.
const _READ, _LEFT = -1, -2
Base.@nospecializeinfer function _note_first_given!(s, @nospecialize(dest))
    dest isa Symbol && dest !== :self || return nothing
    given, depth = s.source.build.given, s.source.build.depth
    now = get(() -> _declared(s.source, dest) ? _READ : depth, given, dest)
    given[dest] = now == _LEFT ? depth : now
    nothing
end
_read_before_given(ctx, dest::Symbol) = dest ∉ ctx.entries &&
    (get(() -> _declared(ctx, dest) ? _READ : 0, ctx.build.given, dest) == _READ || _given_from_itself(ctx, dest))
# Where an arm or the body of a loop ends: the quantities that it was the first to give a value. The run can leave it out, so
# a line after it can read what they held before (`_note_read!`).
function _first_given_left!(facts)
    left = Symbol[name for (name, depth) in facts.given if depth == facts.depth]
    foreach(name -> facts.given[name] = _LEFT, left)
    left
end
Base.@nospecializeinfer function _note_read!(given::Dict{Symbol,Int}, @nospecialize(x))
    x isa Symbol && get(given, x, 0) == _LEFT && (given[x] = _READ)
    x
end
# Whether the first value that a line gives `dest` is computed from `dest` or a field of it, as in `kept = shifted(kept)`.
# There the build asks for the target before it reads the right side.
function _given_from_itself(ctx, dest::Symbol)
    isnothing(ctx.layouts) && return false
    i = findfirst(rule -> dest in rule.outputs, ctx.layouts.rules)
    !isnothing(i) && any(n -> n === dest || any(p -> last(p) === n && first(first(p)) === dest, ctx.projections),
        ctx.layouts.rules[i].inputs)
end
# Whether `dest`, which the target of an assignment stands for, is such a value: one that is written with a dot, one of
# those above, or one that a held state has to itself. That one has its first value from a line as this, and then it has
# no quantity yet. The name of an argument is none here (`_told_name`), nor is a name that the update has to itself.
Base.@nospecializeinfer function _one_place(s, @nospecialize(target), dest::Symbol)
    dest === :self && return false
    target isa _Name || return true
    (haskey(s.arguments, target.name) || _own_name(s, target.name)) && return false
    dest in s.source.build.placed || dest in s.source.build.shared || _own_of_held(s, dest) || _read_before_given(s.source, dest)
end
# Whether `dest` is a value that the held state whose text this scope builds has to itself.
function _own_of_held(s, dest::Symbol)
    member = _held_here(s)
    !isnothing(member) && dest in member.own && _declared(s.source, dest)
end

# The same for the target of an assignment. The quantity `dest` takes the record `value` field by field if it holds a
# named tuple of these fields that others read by another name: an entry, what a call gave under the name of an argument,
# a value that an equation makes or reads, what a held state was given or keeps, or a field that is written with a dot
# (`_one_place`). Where the build does not know its fields, it asks the equations. Any other name comes to stand for
# another record (`_kernel_store!`). The name of an argument that the call gave takes none: the line would write the
# caller's value, and has been refused before this (`_check_state_argument`).
Base.@nospecializeinfer function _kernel_taking(s, @nospecialize(target), dest::Symbol, @nospecialize(value))
    ctx = s.source
    # A tuple that the method is given takes a list of its length entry by entry.
    value isa Tuple && return dest in ctx.entries && _type_so_far(ctx, dest) <: NTuple{nfields(value),Any} ? _zip_parts!(ctx, dest) : dest
    value isa NamedTuple && dest !== :self || return dest
    placed = _one_place(s, target, dest)
    # A value that a held state was given and that no line has made so far has its quantity from here on.
    placed && target isa _Name && _source_slot(ctx, dest)
    placed && _unknown_value(ctx, dest) && _ask_fields!(ctx, dest)
    T = _whole_type(ctx, dest)
    isnothing(T) && return dest
    shared(n) = haskey(s.arguments, n) ? !_own_name(s, n) : isdefined(s.groups, n)
    # What the call itself made, which a free update holds as one value under a name of its own, takes the same fields
    # field by field too, as a record that the call made does: a line under a condition of the run then writes them
    # where the run takes it. Left as one value, the name would come to stand for another named tuple (`_made_anew`),
    # which no line under such a condition can decide.
    made = target isa _Name && haskey(s.source.build.frame.ofcall, target.name)
    !(target isa _Name) || dest in ctx.entries || placed || shared(target.name) || made || return dest
    issetequal(fieldnames(T), fieldnames(typeof(value))) || return dest
    record = _parts!(ctx, dest)
    # What the build fixed of a field is no value that a quantity takes.
    isempty(_fixed_apart(record, value)) ? record : dest
end
_fixed_said(@nospecialize(x)) = x isa _Built ? repr(x.value) : "a value of the run"
_other_built_said(@nospecialize(a), @nospecialize(b)) = a isa NamedTuple && b isa NamedTuple ?
    join(("`$n` is $(_fixed_said(getfield(a, n))) there and $(_fixed_said(getfield(b, n))) here" for n in _fixed_apart(a, b)), ", ") :
    "$(_fixed_said(a)) there and $(_fixed_said(b)) here"
# The fields in which the records `a` and `b` differ in what the build fixed (`_differs_built`).
Base.@nospecializeinfer function _fixed_apart(@nospecialize(a), @nospecialize(b))
    found = Symbol[]
    a isa NamedTuple && b isa NamedTuple || return found
    for n in _julia_names(fieldnames(typeof(a)))
        isdefined(b, n) && _differs_built(getfield(a, n), getfield(b, n)) && push!(found, n)
    end
    found
end

# Whether the update that is being built holds `name` under a name of its own: a name that it assigns and that is no
# argument, or an argument that the text of a free update or of a method of a state without `!` assigns
# (`_kernel_expanded`).
function _own_name(s, name::Symbol)
    haskey(s.source.build.frame.own, name) && return true
    update = _kernel_update(s)
    !isnothing(update) && name in update.locals
end
# Whether `name` is an argument that the call gave, or whose default names a named tuple, and that the update does not
# hold under a name of its own. What the update assigns to it is the caller's. An argument for which the call itself
# made the value is none (`_kernel_expand`): nobody else holds that value.
_told_name(s, name::Symbol) = haskey(s.source.build.frame.told, name) && !_own_name(s, name)
# Whether `name` is an input that the state of this scope was given by the state that holds it. In a held state
# `groups` is that state's record (`_kernel_instance!`), which has the holder's value under the name of an input that
# was given, and a quantity of the state's own under every other name. An argument of the update, a record of the
# state's own and a state that it holds in turn are none.
# Where a method of the state writes a given input that the holder has as one value, the table has a record under its
# name (`_kernel_instance!`). While that is the parts of the holder's quantity, the name stands for what was given.
Base.@nospecializeinfer function _given_name(s, name::Symbol)
    (haskey(s.arguments, name) || haskey(s.members, name)) && return false
    isdefined(s.groups, name) || return false
    given = getfield(s.groups, name)
    haskey(s.records, name) && !(given isa Symbol && get(s.source.packed, s.records[name], nothing) === given) && return false
    member = _held_here(s)
    isnothing(member) && return false
    for slot in _record_slots(given)
        slot in member.own && return false
    end
    true
end
# The state that another state holds and whose text this scope builds, or `nothing`. It is the one whose table of
# records this is: the table is made once for each held state, and every scope below it passes it on. Two held states
# can have the same record, as where the second is given the value that the first has as its own.
function _held_here(s)
    for held in s.source.build.held_states
        member = last(held)
        member.scope.records === s.records && return member
    end
    nothing
end

# What is said where `name = ...` gives the record `value` to a name that stands for a named tuple of someone else: an
# input that the state was given by the state that holds it. `fields` are
# the fields of that named tuple, or `nothing` where the build does not know them, and `known` is then the quantity that
# holds it, for which `hints` can say them. `fixed` are the fields in which `value`, with the same fields, differs in
# what is fixed when the method is built (`_fixed_apart`).
Base.@nospecializeinfer function _other_record_said(s, name::Symbol, @nospecialize(fields), @nospecialize(value),
        fixed::Vector{Symbol}, known::Union{Nothing,Symbol})
    update = _kernel_update(s)
    said = "`$name = ...`" * (isnothing(update) ? "" : " in `$(update.name)`")
    gives = "a named tuple with the fields $(fieldnames(typeof(value)))"
    if isnothing(fields)
        return "$said gives $gives to `$name`, an input that the state was given. The build does not know that the " *
            "value there is a named tuple with these fields, so `$name` would stand for a named tuple of the state's " *
            "own, and the value that it was given would stay as it is. $(_hints_said(known)), or give the new value a " *
            "name of its own"
    end
    whose = "an input that the state was given as"
    if !isempty(fixed)
        which = join(("`$f`" for f in fixed), ", ")
        return "$said gives `$name` a named tuple that differs in $which in what is fixed when the method is built. " *
            "`$name` is $whose a named tuple with the fields $fields, and the value that it was given would stay as it " *
            "is. A field that is fixed when the method is built takes no other value: keep the field, as in " *
            "`$name = (; $name..., field=value)`, or give the new value a name of its own"
    end
    "$said gives $gives to `$name`, $whose a named tuple with the fields $fields. The value that it was given would stay " *
        "as it is. Assign the fields that change, as in `$name.field = value`, or give the new value a name of its own"
end

# How `hints` says the fields of the named tuple that the quantity `known` holds. A name of the build's own, as that of
# a value which a call made, is none that `hints` takes.
_hints_said(known::Union{Nothing,Symbol}) = !isnothing(known) && Base.isidentifier(known) ?
    "Say which fields `$known` has with `hints`, as in `hints=(; $known=(; field=0.0))`" :
    "Say which fields that value has with `hints`"
# The same for a value of the text itself. One that a routine has to itself can have the name of an input, and `hints` give
# an example to a name that no input has (`_kernel_expanded`).
_name_or_hint_said(x::Symbol) = Base.isidentifier(x) ? _hints_said(x) : _NAME_THE_VALUE

# What is said where a line gives the named tuple `value` to `said`, a value that others read and that the quantity
# `dest` holds as one value of which the build knows no fields. `line` is the line with its update.
Base.@nospecializeinfer _unknown_fields_said(line::String, said::String, dest::Symbol, @nospecialize(value)) =
    "$line gives a named tuple with the fields $(fieldnames(typeof(value))) to `$said`. The build does not know that the " *
    "value there is a named tuple with these fields, so it cannot write them there. $(_hints_said(dest))"

# `name = ...` gives the record `value` to a name that stands for `dest`, a named tuple of someone else (see above).
# Such a name takes the fields that it has, and no others: with fewer, the fields that the new value has would be
# written and the others would stay, and one more would be left out. Nor does it take another value in a field that
# is fixed when the method is built, or come to stand for a named tuple of the state's own: the holder's would stay as it
# is. The name of an argument that was told a named tuple takes no other at all (`_check_state_argument`).
Base.@nospecializeinfer function _check_other_record(s, name::Symbol, @nospecialize(dest), @nospecialize(value))
    value isa NamedTuple || return
    _given_name(s, name) || return
    if dest isa NamedTuple
        # A state that another state holds is no named tuple: what it takes is asked field by field (`_kernel_copy_asked`).
        isnothing(_kernel_held(s, dest)) || return
        fields = fieldnames(typeof(dest))
        fixed = Symbol[]
        if issetequal(fields, fieldnames(typeof(value)))
            fixed = _fixed_apart(dest, value)
            isempty(fixed) && return
        end
        throw(ArgumentError(_other_record_said(s, name, fields, value, fixed, nothing)))
    end
    # An input that was given, held as one value: its name would come to stand for a record of the state's own.
    (!(dest isa Symbol) || dest === :self) && return
    T = _whole_type(s.source, dest)
    isnothing(T) && throw(ArgumentError(_other_record_said(s, name, nothing, value, Symbol[], dest)))
    fields = fieldnames(T)
    # With the same fields the name is one value still only where the two differ in what is fixed (`_kernel_taking`).
    fixed = issetequal(fields, fieldnames(typeof(value))) ? _fixed_apart(_parts!(s.source, dest), value) : Symbol[]
    throw(ArgumentError(_other_record_said(s, name, fields, value, fixed, nothing)))
end

# Where the named tuple `given` and the one that `held` holds differ in their fields: the fields that lead to the place,
# the fields that are held there and the fields that are given. `nothing` where the two have the same fields as far
# down as the build knows them. `held` is a record, a quantity that holds a named tuple as one value, or the type of a
# field of one, and `given` is a record or such a quantity. Where `held` is no named tuple nothing is asked of `given`.
Base.@nospecializeinfer function _fields_apart(ctx, @nospecialize(held), @nospecialize(given), path::Vector{Symbol}=Symbol[])
    H = held isa NamedTuple ? typeof(held) : held isa Symbol ? _whole_type(ctx, held) : held isa Type ? _whole_type(held) : nothing
    isnothing(H) && return nothing
    G = given isa NamedTuple ? typeof(given) : given isa Symbol ? _whole_type(ctx, given) : nothing
    isnothing(G) && return nothing
    issetequal(fieldnames(H), fieldnames(G)) || return (path, fieldnames(H), fieldnames(G))
    given isa NamedTuple || return nothing
    for k in _julia_names(fieldnames(G))
        found = _fields_apart(ctx, held isa NamedTuple ? getfield(held, k) : fieldtype(H, k), getfield(given, k), Symbol[path; k])
        isnothing(found) || return found
    end
    nothing
end
# Whether the build knows nothing of what the quantity `x` holds: no type that says it, and no example that the equations
# give. The example of an input that has only the name in common with the value says nothing of it (`_layout_found`).
function _unknown_value(ctx, x::Symbol)
    haskey(ctx.types, x) && return !isconcretetype(ctx.types[x])
    !_declared(ctx, x) || isnothing(_layout_found(ctx, x; spare=false))
end
# Whether the build knows that `x` holds a value with fields that is no named tuple, as a Cholesky factor. A line that writes
# a field of it writes the value, as for a named tuple, and a line that gives the name another value does not. A number, a
# range, a tuple and an array of Julia have no field that a text writes.
function _other_fields(ctx, x::Symbol)
    haskey(ctx.types, x) && return _other_fields(ctx.types[x])
    found = _declared(ctx, x) ? _layout_found(ctx, x; spare=false) : nothing
    !isnothing(found) && _other_fields(typeof(something(found)))
end
_other_fields(@nospecialize(T)) =
    isconcretetype(T) && !(T <: Union{NamedTuple,Tuple,Number,Array,AbstractRange}) && fieldcount(T) > 0
# Whether a value of type `T` is a Cholesky factor and has `field`, or computes it from its fields.
_factor_field(@nospecialize(T), field::Symbol) =
    T <: _DenseCholesky && (hasfield(T, field) || field in (:U, :L, :UL))
# Whether the equations written so far say that `x`, of which the build knows nothing, holds a named tuple. They are asked
# as at the end of the build, with those that answer only when they are asked again (`_layout_found`). The build knows
# the fields from here on, as with `hints`, and the end holds the equations against them (`_record_layout!`).
function _ask_fields!(ctx, x::Symbol)
    _declared(ctx, x) || return false
    found = _layout_found(ctx, x; again=true, spare=false)
    (isnothing(found) || isnothing(_whole_type(typeof(something(found))))) && return false
    _record_layout!(ctx, x, something(found))
    true
end
# Whether nothing says what `x` holds, also when the equations are asked once more: where they say a number, `hints` with
# the fields of a named tuple are no advice.
_nothing_says(ctx, x::Symbol) = _unknown_value(ctx, x) && isnothing(_layout_found(ctx, x; again=true, spare=false))
# The two sides of `copy!` are alike. Where one is a named tuple and the build knows nothing of the other, the equations of
# that one are asked for its fields. The first pass over a free update has no equations and no `hints`, and asks only what
# the update reads (`_requested_fields`): there the one side has the fields of the other, and the second pass decides.
Base.@nospecializeinfer function _ask_copied!(s, @nospecialize(dest), @nospecialize(src))
    ctx = s.source
    whole(@nospecialize(x)) = x isa NamedTuple || x isa Symbol && x !== :self && !isnothing(_whole_type(ctx, x))
    one, other = whole(dest) ? (src, dest) : (dest, src)
    whole(other) && one isa Symbol && one !== :self && _unknown_value(ctx, one) || return
    if !isnothing(ctx.layouts)
        _ask_fields!(ctx, one)
    elseif other isa NamedTuple
        ctx.types[one] = _fields_type(other)
    end
    nothing
end
# The same for a named tuple inside the one that a line gives: `nest = (; part=moments_of(x), n=1.0)`, where the build has
# the fields of `nest.part` each as a quantity and knows nothing yet of the value that takes their place, or the other way
# round.
Base.@nospecializeinfer function _ask_inside!(s, @nospecialize(dest), @nospecialize(value))
    dest isa NamedTuple && value isa NamedTuple || return
    for k in _julia_names(fieldnames(typeof(dest)))
        isdefined(value, k) || continue
        there, given = getfield(dest, k), getfield(value, k)
        there isa NamedTuple && given isa NamedTuple ? _ask_inside!(s, there, given) :
            (there isa NamedTuple || given isa NamedTuple) && _ask_copied!(s, there, given)
    end
end
_fields_type(@nospecialize(x)) = x isa NamedTuple ?
    NamedTuple{fieldnames(typeof(x)),Tuple{Any[_fields_type(getfield(x, i)) for i in 1:nfields(x)]...}} : Any
# Whether `name = ...` gives the record `value` to an argument for which the call itself made the value, as the literal
# in `f!((; a=1.0))`, the copy in `f!(copy(x))` or the result in `f!(g(x))`, where the name cannot take it in the fields
# that it has: `dest`, which the name stands for, is a record with other fields as far down as the build knows them,
# or one value still. One value is what `_kernel_taking` left so, for its other fields or for what is fixed in them,
# also in a free update, which has a quantity of its own for a name that it assigns; and a value of which the build
# knows no fields.
# Nobody else holds what a call made, or the build refuses the update (`_kernel_tells_no_part`). So the name comes to
# stand for a named tuple of the update's own from here on (`_kernel_store!`), and the answer does not turn on whether
# the build knows the fields. With the fields that it has, the value that the call made is written as before.
#
# Which of the two the name stands for is decided when the method is built, whichever way the run goes: a read after
# a condition of the run is of a field of the new one, which has no value where the run did not make the assignment, and
# a loop would read the old one in every round. So the line is refused under a condition or in a loop of the run,
# whether or not the build knows the fields. Where nothing
# in the update reads the name after, it is refused in the words of the rule for an argument that was told as a value
# (`_kernel_unread`), which waits here for a value of known fields.
Base.@nospecializeinfer function _made_anew(s, name::Symbol, @nospecialize(dest), @nospecialize(value))
    value isa NamedTuple || return false
    facts = s.source.build
    haskey(facts.frame.ofcall, name) || return false
    known = true
    if dest isa Symbol
        known = !isnothing(_whole_type(s.source, dest))
    else
        dest isa NamedTuple && isnothing(_kernel_held(s, dest)) || return false
        isnothing(_fields_apart(s.source, dest, value)) && return false
    end
    waits = facts.frame.ofcall[name]
    isnothing(waits) || throw(ArgumentError(waits))
    if facts.depth > facts.frame.floor
        update = _kernel_update(s)
        said = "`$name = ...`" * (isnothing(update) ? "" : " in `$(update.name)`")
        ends = "which fields `$name` has is decided when the method is built; assign it before the condition or the " *
            "loop, or give the new value a name of its own"
        known && throw(ArgumentError("$said gives `$name` a named tuple with other fields under a condition or in a " *
            "loop that the run decides, and $ends"))
        throw(ArgumentError("$said gives `$name` a named tuple under a condition or in a loop that the run decides. " *
            "The build knows no fields of the value that `$name` has there, so `$name` stands for a named tuple of " *
            "the update's own from that line on, and $ends"))
    end
    true
end
# Whether `name = ...` gives the record `value` to a name that the update owns (`_own_name`) and that holds `dest`, a
# named tuple of values with other fields as far down as the build knows them. Nobody else reads such a name, so it
# comes to stand for the new named tuple from here on, as in Julia (`_kernel_store!`): the way of an argument that
# the call itself made (`_made_anew`). A free update has every name that it assigns to itself, and so has a method of
# a state without `!`. A name that a method of a state with `!` assigns is the state's, and is none of these.
# Not under a condition or in a loop of the run, where which of the two the name stands for would turn on the run:
# there the name takes the same fields only (`_check_assigned_fields`). Nor where one of the two is a state: an
# assignment between a state and a value with other fields is refused in words that advise the copy. `made` says
# that the line itself wrote the named tuple, which is then of values.
Base.@nospecializeinfer function _own_anew(s, name::Symbol, @nospecialize(dest), @nospecialize(value), made::Bool)
    dest isa NamedTuple && value isa NamedTuple || return false
    anew = _starts_anew(s, name)
    anew || _own_name(s, name) || return false
    facts = s.source.build
    facts.depth > facts.frame.floor && return false
    # A state of another kind has other equations.
    own, given = _state_behind(s, dest), _state_behind(s, value)
    isnothing(own) || isnothing(given) || return !_is_one_kind(own.kind, given.kind)
    _holds_state(s, dest) && return false
    made || !_holds_state(s, value) || return false
    anew || !isnothing(_fields_apart(s.source, dest, value))
end
# `x.field` is read of the record `x`, which has no such field. Where `x` is what a name of the update's own came to
# stand for (`_own_anew`) and the record before had the field, the words name the field and the line.
Base.@nospecializeinfer function _check_dropped_field(s, @nospecialize(x::NamedTuple), field::Symbol)
    found = get(s.source.build.dropped, x, nothing)
    isnothing(found) && return
    name, line, had = found
    field in had || return
    throw(ArgumentError("`$name.$field` is read after $line, which gave `$name` a named tuple with the fields " *
        "$(fieldnames(typeof(x))). `$name` has no field `$field` from that line on. Give the new named tuple a name " *
        "of its own to keep both"))
end
# `name = ...` gives the record `value` to the name of an argument, in an update that was told a quantity of the
# caller's for it of which the build knows nothing: no type, no example. If that value is a named tuple, the line is
# refused once `hints` says the fields (`_check_state_argument`, `_check_free_argument`), so it is refused here too: one
# text is not to depend on them. The words name the caller's quantity, for which `hints` says the fields.
# Not asked: what the call itself made, which nobody else holds (`_kernel_made!`); a method without `!`, which changes
# nothing that it is given; and a line that nothing reads the name after, which is refused before the body is built
# in words that are true here (`_kernel_unread`).
Base.@nospecializeinfer function _check_told_unknown(s, name::Symbol, @nospecialize(value))
    value isa NamedTuple || return
    ctx = s.source
    caller = get(ctx.build.frame.callers, name, nothing)
    isnothing(caller) && return
    isnothing(_whole_type(ctx, caller)) && _unknown_value(ctx, caller) || return
    update = _kernel_update(s)
    said = "`$name = ...`" * (isnothing(update) ? "" : " in `$(update.name)`")
    whose = Base.isidentifier(caller) ? "an argument that was told `$caller`" : "an argument that the call gave"
    begins = "$said gives a named tuple with the fields $(fieldnames(typeof(value))) to `$name`, $whose. The build does " *
        "not know that the value there is a named tuple with these fields"
    throw(ArgumentError("$begins. $(_own_name(s, name) ? _free_name_said(name, caller) : _hints_or_name_said(name, caller))"))
end

# The words for a free update, which has every name that it assigns to itself. With `hints` the line is refused too
# (`_check_free_argument`, `_check_state_argument`), so they say what to write besides.
_free_name_said(name::Symbol, caller::Symbol) = "A free update has every name that it assigns to itself, so the caller's " *
    "value would stay as it is. $(_hints_or_name_said(name, caller))"
_hints_or_name_said(name::Symbol, caller::Symbol) = "$(_hints_said(caller)), and write `copy!($name, ...)` or assign the " *
    "fields that change, as in `$name.field = value`; or give the new value a name of its own"

# The same where a line of the update has found the fields since: `copy!(stats, a)` asks the equations of `a`. The name is a
# copy of the caller's value, since the build did not know at the call that this is a named tuple (`_keep_unsure!`). As long
# as no line has found them, the words are those above.
Base.@nospecializeinfer function _check_unsure(s, name::Symbol, dest::Symbol, @nospecialize(value))
    ctx = s.source
    value isa NamedTuple && !isnothing(ctx.layouts) && haskey(ctx.layouts.unsure, dest) || return
    isnothing(_whole_type(ctx, dest)) && return
    update, caller = _kernel_update(s), ctx.layouts.unsure[dest]
    begins = "`$name = ...`$(isnothing(update) ? "" : " in `$(update.name)`") gives a named tuple with the fields " *
        "$(fieldnames(typeof(value))) to `$name`, an argument that $(_unsure_said(caller))"
    throw(ArgumentError("$begins. $(_own_name(s, name) ? _free_name_said(name, caller) : _hints_or_name_said(name, caller))"))
end
# What is said of such a copy of the quantity `caller`, here and where a draw would move it (`_check_unsure_draw`).
function _unsure_said(caller::Symbol)
    whose = Base.isidentifier(caller) ? "`$caller`" : "the caller's value"
    "holds a copy of $whose. The build did not know the fields of $whose where the update was called"
end

# Whether the record `held` fixes a field, when the method is built, that the named tuple `given` has as another value.
# Only a record has such a field: a quantity that holds a named tuple as one value has none, so the two forms in which
# the build holds a value do not come apart here. A field that `given` alone fixes is not asked.
Base.@nospecializeinfer function _fixes_given(@nospecialize(held), @nospecialize(given))
    held isa _Built && return held !== given
    held isa NamedTuple && given isa NamedTuple || return false
    for k in _julia_names(fieldnames(typeof(held)))
        isdefined(given, k) && _fixes_given(getfield(held, k), getfield(given, k)) && return true
    end
    false
end

# `said = ...`, where the line itself makes the named tuple `value`, as `(; mu=0.0)` does, and `said` is its left side
# as the text has it. What others read as a named tuple takes the fields that it has, and no others:
# - a field that is written with a dot, `m.a = ...`, in the text that holds `m` or in one that was handed it;
# - a value of the state itself by its name in an update of the state, where the name holds a named tuple already: an
#   input, a value that an equation makes or reads, or one that the state keeps and that the state which holds it reads
#   as `m.a`.
# Written by the fields that both have, a field that is not given would stay as it is and one more would be left out,
# without a word. Up to 0.1.96 that was what the build did where it held the value as a record, and where it held it
# as one value it refused the text in other words. One text means the same however the build holds the value.
# The same is asked of a named tuple inside the one that is given, there also for a name that `_check_other_record`
# asks: its fields were copied by the fields in common.
# A name of the update's own takes any named tuple. So does a name of the state that holds no named tuple yet, or one
# of which the build knows no fields: it comes to stand for the new one, as before, but for a value that has one place
# (`_check_held_value`). A value that is not made in the line, as in `m.a = other`, is not asked here.
# Nor is a named tuple that gives another value to a field which the record there fixes when the method is built, as for
# a table of `constants`: that has a refusal of its own.
Base.@nospecializeinfer function _check_fields_given(s, @nospecialize(target), @nospecialize(dest), @nospecialize(value), said::String)
    value isa NamedTuple || return
    ctx = s.source
    line = _line_said(s, said, "")
    # Whether the fields of the value itself are asked, and not only those of a named tuple inside it.
    whole = true
    if target isa _Name
        name = target.name
        if _told_name(s, name) || _given_name(s, name)
            whole = false
        elseif haskey(s.arguments, name) || _own_name(s, name)
            return
        elseif dest isa Symbol
            # A value that others read under this name, as `_kernel_taking` asks it.
            dest in ctx.entries || isdefined(s.groups, name) || _one_place(s, target, dest) || return
        end
    end
    if dest isa NamedTuple
        # A state that another state holds is no named tuple: what it takes is asked field by field (`_kernel_copy_asked`).
        isnothing(_kernel_held(s, dest)) || return
        # A field that the record fixes is refused in the words it has (`_kernel_store!`, `_kernel_copy_fields!`). The
        # advice below would lead to them.
        _fixes_given(dest, value) && return
    elseif dest isa Symbol && dest !== :self
        if isnothing(_whole_type(ctx, dest))
            # A name is asked where it would come to stand for the new one (`_check_held_value`). A field that holds what
            # the build knows to be no named tuple keeps its older answer: the words of `_kernel_store!` are true of it.
            (target isa _Name || !_nothing_says(ctx, dest)) && return
            throw(ArgumentError(_unknown_fields_said(line, said, dest, value)))
        end
    else
        return
    end
    found = _fields_apart(ctx, dest, value)
    isnothing(found) && return
    path, has, given = found
    whole || !isempty(path) || return
    place = join(Any[said; path], ".")
    stay, out = Symbol[f for f in has if f ∉ given], Symbol[f for f in given if f ∉ has]
    parts = String[]
    isempty(stay) || push!(parts, join(("`$f`" for f in stay), ", ") * " would stay as " * (length(stay) == 1 ? "it is" : "they are"))
    isempty(out) || push!(parts, join(("`$f`" for f in out), ", ") * " would be left out")
    throw(ArgumentError("$line gives a named tuple with the fields $given to `$place`, which holds a named tuple with the " *
        "fields $has. The value would be written in part: $(join(parts, ", and ")). Give `$place` the fields that it has " *
        "and no others, or assign the fields that change, as in `$place.field = value`"))
end

# The names of a tuple on the left side of a line, which takes a tuple or a named tuple apart.
struct _Places
    names::Tuple
end

# The names of a left side and their values, one beside the other, for a line that takes a value apart (`_kr_apart`):
# Julia goes by the order of the entries, and a named tuple that a name takes keeps its fields. `nothing` where neither a
# name nor a value is a named tuple. `left` and `right` are the two sides as the text has them, and `line` the words for
# the line where these two do not say it.
Base.@nospecializeinfer function _kernel_apart(s, places::_Places, @nospecialize(value), left::String, right::String,
        line::String="")
    targets, values = Any[], Any[]
    _beside!(targets, values, places, value, nothing)
    records = any(_holds_record, values)
    for t in targets
        records |= _holds_record(t isa _Name ? _kernel_there(s, t.name) : t)
    end
    records || return nothing
    empty!(targets)
    empty!(values)
    _beside!(targets, values, places, value, s) || throw(ArgumentError(
        "$(isempty(line) ? "`$left = $right`" : line) takes a value apart, and a named tuple is among the names or the " *
        "values. The build does not find one value for each name there: the two sides differ in their number of entries, " *
        "or one value of the run holds them all. Write a line for each name"))
    Tuple(targets), Tuple(values)
end
# Whether every name of `place` has its value. With a scope `s`, a quantity that holds a named tuple as one value is
# taken apart too, and a number that the build knows is a quantity of the run, as an equation reads it.
Base.@nospecializeinfer function _beside!(targets, values, @nospecialize(place), @nospecialize(value), s)
    if !(place isa _Places)
        push!(targets, place)
        push!(values, isnothing(s) || !(value isa _Built) || isnothing(value.value) ? value : _kernel_slots(s, value))
        return true
    end
    names = place.names
    isnothing(s) || !(value isa Symbol) || value === :self || isnothing(_whole_type(s.source, value)) ||
        (value = _parts!(s.source, value))
    entries = value isa Union{Tuple,NamedTuple} ? nfields(value) : 0
    whole = entries == nfields(names)
    for i in 1:nfields(names)
        whole &= _beside!(targets, values, getfield(names, i), i <= entries ? getfield(value, i) : nothing, s)
    end
    whole
end

# `name = ...` in an update of a state gives the record `value`, a named tuple or a tuple with one inside, to a value that
# has one place, and the quantity `dest` holds that as one value. The same fields of a named tuple were written before
# this, where the build knows them or an equation says them (`_kernel_taking`). From here on the name would stand for a
# record of its own (`_kernel_store!`), and whoever reads the quantity would read the old value without a word: an
# equation of the state, another method of the build, or the state that holds this one and reads it as `m.a`. So it is
# refused whatever the line has on its right side, also where nobody reads the value after it: nothing here knows what
# comes after the line.
# Not met: the first value of a name that a held state has to itself, for which there is no quantity yet, unless an
# equation of the state reads the name; an input that the state was given (`_check_other_record`); a name of a method
# without `!`, which owns it; and a name that only methods give and read, in a state that no other holds, while no method
# that was built before has it. That one comes to stand for the new named tuple in every method from the line on.
# `left`, `right`, `whole` and `made` are as in `_check_assigned_fields`.
Base.@nospecializeinfer function _check_held_value(s, target::_Name, dest::Symbol, @nospecialize(value), left::String,
        right::String, whole::String, made::Bool)
    name, ctx = target.name, s.source
    _holds_record(value) && _one_place(s, target, dest) || return
    # Who reads the value: the state that holds this one, those of `_note_places!`, or a method that was built before.
    held = _own_of_held(s, dest)
    reader = dest in ctx.build.placed ? "An equation of the state makes or reads `$name`, or a state that it holds reads it" :
        dest in ctx.build.shared ? "Another method of this build gives or reads `$name` as one value" :
        "The method reads `$name` as one value before that line"
    fixed = Symbol[]
    if value isa NamedTuple && !isnothing(_whole_type(ctx, dest))
        # The same words as where the build holds the value as a record.
        parts = _parts!(ctx, dest)
        _check_assigned_fields(s, target, parts, value, left, right, whole, made)
        fixed = _fixed_apart(parts, value)
    end
    isempty(left) && (left = String(name))
    line = _line_said(s, left, right, whole)
    # A tuple with a named tuple inside, as `take!((left, right))` tells it: it has no fields to write one by one.
    value isa NamedTuple || throw(ArgumentError("$line gives `$name` a tuple with a named tuple inside. " *
        (held ? "The state that holds this one would read the old value" : "$reader, so `$name` cannot come to stand for one") *
        ". Give the tuple a name of its own"))
    isempty(fixed) || throw(ArgumentError("$line gives `$name` a named tuple in which " *
        "$(join(("`$f`" for f in fixed), ", ")) $(length(fixed) == 1 ? "is" : "are") fixed when the method is built. " *
        (held ? "The state that holds this one reads `$name` as a value of the run, and would read the old one" :
            "$reader, so `$name` takes values of the run alone") *
        ". Give the new value a name of its own"))
    throw(ArgumentError(_nothing_says(ctx, dest) ? _unknown_fields_said(line, String(name), dest, value) :
        "$line gives a named tuple with the fields $(fieldnames(typeof(value))) to `$name`, which holds no named tuple. " *
        (held ? "The state that holds this one would read the old value" : "$reader, so `$name` cannot come to stand for one") *
        ". Give the named tuple a name of its own"))
end

# `t = f(x)`, where `t` holds a named tuple whose fields the build has each as a quantity, and the right side gives one
# value: what a function of the module returned, an expression, a number, an entry of an array, or a name of whose value
# the build knows no fields. Up to 0.1.96 its value went to the fields by position: with one field that field took the
# value whole, without a word, and with two the build stopped with a `BoundsError` that names no line.
# A value of which the build knows that it is a named tuple with fields is stored (`_kernel_store!`).
# `line` has the line in the author's words, its right side and its `targets`. A function that names its results gives
# one value for each field, and is asked where the build knows the function (`_kernel_result_slots`).
Base.@nospecializeinfer function _check_one_value(s, @nospecialize(targets::Tuple), @nospecialize(line::Tuple))
    for i in 1:nfields(targets)
        target = getfield(targets, i)
        held = target isa _Name ? _kernel_there(s, target.name) : target
        held isa NamedTuple || continue
        _check_only_read(s, held)
        # The words below propose a named tuple for the name, which an argument does not take.
        target isa _Name && _check_state_argument(s, target.name, held)
        throw(ArgumentError(_one_value_said(s, held, line[1], line[2], line[3][i])))
    end
end
Base.@nospecializeinfer function _one_value_said(s, @nospecialize(held::NamedTuple), said::String, value::String,
        name::String, named::Bool=Base.isidentifier(value))
    update, fields = _kernel_update(s), fieldnames(typeof(held))
    within = isnothing(update) ? "" : " in `$(update.name)`"
    _holds_state(s, held) && return "$said$within gives one value to `$name`, a state with the fields $fields. The build " *
        "does not know that the value has these fields, so it cannot write them there. Assign the fields that are meant " *
        "one by one, or give the value a name of its own"
    unknown = "The build does not know the fields of that value, so it cannot write them there."
    taken(x) = "(; " * join(("$f=$x.$f" for f in fields), ", ") * ")"
    # A name of the syntax pass, as that of what a method returns, is none of the author's, and has no line to write.
    if _is_made_name(s, Symbol(name))
        advice = named ? "Where `$value` is a named tuple with these fields, write `$(taken(value))` in its place" :
            "Give the value a name of its own, as `made = $value`, and where it is a named tuple with these fields, " *
            "write `$(taken("made"))` in its place"
        return "`$value`$within is one value, in a place that holds a named tuple with the fields $fields. $unknown $advice"
    end
    made = last(split(name, '.')) * "_made"
    advice = named ? "Where `$value` is a named tuple with these fields, write `$name = $(taken(value))`" :
        "Give the value a name of its own, as `$made`, and where it is a named tuple with these fields, write " *
        "`$name = $(taken(made))`"
    "$said$within gives one value to `$name`, which holds a named tuple with the fields $fields. $unknown $advice"
end

# Whether `name`, which stands for `dest`, had a value before the line of the text that gives it one here: this update gave
# it one, an argument among them (`_kernel_expanded`), or a value is declared under a name that is not the update's own
# (`_check_tuple_under_condition`). A name of the update's own has its quantity before its first value.
Base.@nospecializeinfer function _had_value(s, name::Symbol, @nospecialize(dest))
    frame = s.source.build.frame
    name in frame.set || dest isa Symbol && !haskey(frame.own, name) && _declared(s.source, dest)
end

# Assign records and ordinary values together, from the values held before. `said` is the left side as the text has
# it where the line itself makes the named tuple (`_kernel_literal!`), and empty for every other store. `left` and
# `right` are the two sides of a line between names as the text has them, for the words of a refusal, and `line` the
# words for the whole line where these two do not say it (`_kr_line_words`).
Base.@nospecializeinfer function _kernel_store!(s, @nospecialize(targets::Tuple), @nospecialize(values::Tuple), said::String="",
        left::String="", right::String="", line::String="")
    nfields(targets) == nfields(values) ||
        throw(ArgumentError("cannot assign $(nfields(values)) values to $(nfields(targets)) names"))
    outputs, inputs, forced, apart = Symbol[], Symbol[], Symbol[], Pair{Symbol,Symbol}[]
    plain = Pair{Symbol,Symbol}[]
    records, asked = false, length(s.source.build.returned)
    # The two sides of the text are those of a name where the line has one name.
    one = nfields(targets) == 1
    for i in 1:nfields(targets)
        target, value = getfield(targets, i), getfield(values, i)
        # A name in which the syntax pass holds a name before a later step, at a place that keeps a name
        # (`_hold_name!`), stands for the record, the stream, the state or the function itself (`_kernel_keeps`).
        if target isa _Name && target.name in s.source.build.frame.kept && haskey(s.arguments, target.name) &&
                !(value isa _Built) && _kernel_keeps(s, value)
            s.arguments[target.name] = value
            records = true
            continue
        end
        # `x = kind`, where `constants` gives `kind` a `Symbol` or `nothing`.
        target isa _Name && _is_fixed_name(s, value) && (value = _Built(_constant_value(s, value)))
        # `x = flag`, where the build fixed `flag` as a number or a `Bool`: a name of the update holds that for the run.
        value isa _Built && value.value isa Union{Bool,Integer} && (value = _built_quantity(s, value.value))
        dest = target isa _Name ? _kernel_there(s, target.name) : target
        # A name that held a value of the build takes its quantity again (kernel_known.jl).
        target isa _Name && !(value isa _Built) && (dest = _leave_known!(s, target.name, dest; record=_is_held_apart(value)))
        _check_only_read(s, dest)
        target isa _Name && _check_state_argument(s, target.name, dest, value)
        target isa _Name && value !== dest && _check_second_name(s, target.name, dest)
        # A name of `constants` takes no value of the run, here as in a plain assignment.
        dest isa Symbol && _kernel_unfixed(s, target isa _Name ? target.name : dest, dest)
        target isa _Name && _note_first_given!(s, dest)
        dest isa Symbol && (target isa _Name ? _own_assigned!(s, target.name, dest) : _check_owned_write(s.source, dest))
        if value isa _Built
            # `b = a`, where the build fixed `a` as a `Symbol` or `nothing`.
            target isa _Name || throw(ArgumentError("a field cannot take $(_built_text(value)) here; " *
                "write the record anew, as in `r = (; r..., field=value)`"))
            _kernel_bind!(s, target.name, value.value, false, line)
            records = true
            continue
        end
        had = target isa _Name && _had_value(s, target.name, dest)
        # Asked before the line counts as one that gives the name a value.
        other_built = target isa _Name && !haskey(s.arguments, target.name) && _takes_other_built(s, target.name)
        target isa _Name && _note_set!(s, target.name)
        # A name for which a call gave a value of the build, or that starts anew, takes a quantity of its own.
        target isa _Name && !_is_held_apart(value) && (dest isa _Built || dest isa Symbol && _starts_anew(s, target.name)) &&
            (dest = _kernel_target(s, target.name))
        # `rec = p`, where the quantity `p` holds a named tuple as one value.
        dest isa NamedTuple && value isa Symbol && (value = _kernel_paired(s, value, dest))
        if _is_held_apart(value)
            records = true
            _read_rounds!(s.source, value)
            # Whether the line gives the name a record of its own, which has the fields of the value. `before` is
            # the record that a name of the update's own held until this line, where it takes another (`_own_anew`).
            fresh, before = false, nothing
            target isa _Name && dest isa Symbol && _check_unsure(s, target.name, dest, value)
            dest isa Symbol && (dest = _kernel_taking(s, target, dest, value))
            _ask_inside!(s, dest, value)
            # A named tuple of the caller's, or of the state that holds this one, takes its own fields and no others.
            target isa _Name && _check_other_record(s, target.name, dest, value)
            # Nor does a field that is written with a dot, or a value of the state by its name, where the line makes
            # the named tuple.
            isempty(said) || _check_fields_given(s, target, dest, value, said)
            if target isa _Name && !(dest isa Symbol) && _differs_built(dest, value)
                # The name held `nothing`, or a record with other fields fixed
                # at build: it stands for another record from here on.
                facts = s.source.build
                haskey(s.arguments, target.name) || other_built || throw(ArgumentError(
                    "`$(target.name)` holds a record with fields fixed when the method is built, and takes one here that " *
                    "fixes others: $(_other_built_said(dest, value)). Give that record another name"))
                facts.depth > facts.frame.floor &&
                    _built_refusal(s, target.name, nothing, "takes a record with other fields", line)
                # The words that wait for an argument which the call itself made, where nothing reads the name after
                # the line (`_kernel_unread`): they speak here as they do for other fields (`_made_anew`).
                waits = get(facts.frame.ofcall, target.name, nothing)
                isnothing(waits) || throw(ArgumentError(waits))
                dest = _said_anew!(s, _anew_name(s, target.name), target.name)
            elseif target isa _Name && _made_anew(s, target.name, dest, value)
                # An argument that the call itself made takes any named tuple: its name stands for another record
                # from here on.
                dest isa Symbol || (dest = _said_anew!(s, _anew_name(s, target.name), target.name))
            elseif target isa _Name && _own_anew(s, target.name, dest, value, !isempty(said))
                # A name that the update owns takes any named tuple, as in Julia: it stands for another record from
                # here on.
                before = dest
                dest = _said_anew!(s, _anew_name(s, target.name), target.name)
            end
            if dest isa Symbol
                target isa _Name && dest !== :self ||
                    throw(ArgumentError("cannot store a record in the field $(_said_bare(s.source, dest)), which holds one value"))
                # The state's equations read an input as it was declared.
                dest in s.source.entries && throw(ArgumentError(
                    "cannot assign a record to the input $(_said_bare(s.source, dest)) here; assign its fields, or a named " *
                    "tuple `(; ...)`"))
                # Nor does the name of an argument stand for one of the update's own where the caller's may be a named
                # tuple that the build knows no fields of.
                _check_told_unknown(s, target.name, value)
                # Nor does a name whose value has one place: an equation or another state reads it there.
                of = !isempty(said) ? said : one ? left : ""
                from = isempty(said) && one ? right : ""
                _check_held_value(s, target, dest, value, of, from, line, !isempty(said))
                # Nor does a name that holds one value come to stand for a named tuple under a condition of the run.
                had && _check_tuple_under_condition(s, target.name, dest, value, of, from, line)
                written = !isempty(said) && !isnothing(_kernel_update(s))
                marked = written || value in s.source.build.tuples
                # A named tuple that an update writes with `(; ...)` takes no equation of the fields it was made of.
                dest = _clone_record!(s, dest, value, written)
                # It is a record of values, and so is a copy of one (`_holds_state`). The mark is on the record that
                # the name has from here on: the named tuple of the line has the names of the values it was made of,
                # as another record may have them.
                marked && push!(s.source.build.tuples, dest)
                fresh = true
                bound = haskey(s.arguments, target.name) ? s.arguments : s.records
                bound[target.name] = dest
                # The name stands for a record of the update's own from here on, which takes any fields
                # (`_check_other_record`): it held `nothing`, a value of which the build knows no fields, or what the
                # call itself made (`_made_anew`).
                delete!(s.source.build.frame.told, target.name)
                delete!(s.source.build.frame.ofcall, target.name)
                # A read of a field that only the record before had is refused in words that name this line
                # (`_check_dropped_field`).
                if !isnothing(before)
                    wrote = !isempty(said) ? said : one && !isempty(left) ? left : String(target.name)
                    s.source.build.dropped[dest] = (target.name,
                        _line_said(s, wrote, isempty(said) && one ? right : "", line), fieldnames(typeof(before)))
                end
            end
            # A tuple has no names for the fields of a record that was there before the line, nor the other way round.
            fresh || (dest isa Tuple) == (value isa Tuple) ||
                throw(ArgumentError("cannot assign one value to a record; assign its fields, or a record with the same fields"))
            # Such a record takes the same fields, and no others.
            fresh || _check_assigned_fields(s, target, dest, value, !isempty(said) ? said : one ? left : "",
                isempty(said) && one ? right : "", line, !isempty(said))
            fresh || _note_given_state!(s, target isa _Name ? String(target.name) : one && !isempty(left) ? left : "the field", dest, value)
            # `gate = spare`, where `gate` is a state that another state holds: asked as `copy!(gate, spare)` is.
            _kernel_copy_asked(s, dest, value)
            paired = length(inputs)
            to, from = _kernel_paired(s, dest, value), _kernel_paired(s, value, dest)
            # Nor does a field that holds a named tuple take one value, or the other way round.
            fresh || _holds_state(s, dest) || isempty(said) && _holds_state(s, value) ||
                _check_inside(s, target, to, from, !isempty(said) ? said : one ? left : "",
                    isempty(said) && one ? right : "", line)
            _kernel_copy_fields!(s.source, outputs, inputs, to, from,
                _holds_state(s, dest) || _holds_state(s, value) ? apart : nothing)
            # A field of the record whose value the build knows gives that value, as in `copy!`.
            _kernel_copy_known!(s, outputs, inputs, paired + 1)
        elseif dest isa Symbol && value isa Symbol && value !== :self
            # `x = family`, where `constants` gives `family` a `Symbol` or `nothing`.
            fixed = value in s.source.entries ? _not_built : _constant_value(s, value)
            fixed isa Union{Symbol,Nothing} && throw(ArgumentError(_no_value_said(fixed, true)))
            value = _known_quantity(s, value)
            push!(outputs, _source_slot(s.source, dest))
            push!(inputs, _source_slot(s.source, value))
            push!(forced, value)
            push!(plain, last(outputs) => last(inputs))
        else
            # `r, rest = two`, where `two` has two numbers and `r` is held by its fields: one value of `two` for `r`.
            # The right side is a name for that value only where the line has one name on each side. In
            # `r, rest = (u, v), w` the build knows that the value for `r` is a tuple, and no name for it would help.
            dest isa NamedTuple && target isa _Name && value isa Symbol && value !== :self && !isempty(left) &&
                throw(ArgumentError(_one_value_said(s, dest, isempty(line) ? "`$left = $right`" : line, right,
                    String(target.name), one && Base.isidentifier(right))))
            throw(ArgumentError("cannot assign one value to a record; assign its fields, or a record with the same fields"))
        end
    end
    if !records
        length(outputs) == 1 && only(outputs) === only(inputs) && return Sequence()
        return _source_copy(s.source, Tuple(outputs), Tuple(inputs))
    end
    # The fields of a named tuple have their shapes where it was made. A plain name beside one has no other line.
    foreach(((to, from),) -> _layout_rule!(_BesideLayout(), s.source, (to,), (from,)), plain)
    _kernel_returned(s.source, asked, _copy_lanes(s.source, outputs, inputs, forced, apart))
end

# `(; a, b=x, r...)`: the fields are copied, as the values of a named tuple are. `said` is the left side of the line,
# and `line` the words for the whole of it where the author wrote no such left side, as in `return (; a, b=x)`.
Base.@nospecializeinfer function _kernel_literal!(s, target, @nospecialize(entries::Tuple), said::String="", line::String="",
        @nospecialize(given::Tuple=ntuple(Returns(nothing), nfields(entries))), place::String="")
    names, values = Symbol[], Any[]
    texts = Dict{Symbol,Union{Nothing,String}}()
    for i in 1:nfields(entries)
        entry, text = getfield(entries, i), getfield(given, i)
        name, value = first(entry), last(entry)
        # `(; at=kind)` in an update, where `constants` gives `kind` a `Symbol` or `nothing`: the field holds that.
        isnothing(name) || isnothing(_kernel_update(s)) || !_is_fixed_name(s, value) || (value = _Built(_constant_value(s, value)))
        # `(; on=false)`, and `(; on=flag)` where a call gave `flag` a literal: a later line can give the field another value.
        value isa _Built && value.literal && (value = _built_quantity(s, value.value))
        if isnothing(name)
            value = _kernel_unpack(s, value)
            for j in 1:nfields(value)
                field = fieldname(typeof(value), j)
                _set_field!(names, values, field, getfield(value, j))
                texts[field] = isnothing(text) ? nothing : "$text.$field"
            end
        else
            _set_field!(names, values, name, value)
            texts[name] = text
        end
    end
    stored = _kernel_store!(s, (target,), (NamedTuple{Tuple(names)}(Tuple(values)),), said, "", "", line)
    # A field has the value itself, which has a name already, where the text does not take a copy (kernel_names.jl).
    left = _is_made_name(s, Symbol(said)) ? "" : said
    _kernel_second!(s, (target,), Any[isnothing(texts[n]) ? _CopyOf(x) : x for (n, x) in zip(names, values)],
        String["$left.$n" for n in names], String[something(texts[n], "") for n in names], stored, place; fields=names)
end
function _set_field!(names, values, name, @nospecialize(value))
    i = findfirst(==(name), names)
    isnothing(i) ? (push!(names, name); push!(values, value)) : (values[i] = value)
end

# ---- Named tuples as single values ---------------------------------------

# An equation over the given ports, built when the method is.
function _record_equation(ctx, ports::Vector{Symbol}, value, names::Tuple)
    definition = Expr(:(=), Expr(:call, :record, ports...), Expr(:block, Expr(:(=), :value, value)))
    spec = ReactiveKernels._kernel_eval_definition(@__MODULE__, definition)
    _pure_kernel(spec, Tuple(ports), :value, _source_ports(ctx, Tuple(ports), names))
end

"""The quantity `x.field` of a quantity that holds a named tuple."""
function _project!(ctx, x::Symbol, field::Symbol)
    get!(ctx.projections, x => field) do
        T = _type_so_far(ctx, x; spare=false)
        T <: NamedTuple && T !== Union{} && !Base.isabstracttype(T) && field ∉ fieldnames(T) && !_can_have_more(ctx, T) &&
            throw(ArgumentError("$(_said_bare(ctx, x)) has no field $field; available fields: $(fieldnames(T))"))
        T === Nothing && throw(ArgumentError(
            "`.$field` is read of $(_said_name(ctx, x)), which is `nothing` here; read it under " *
            "`if !isnothing($(_plain_name(_text_name(ctx, x)) ? _text_name(ctx, x) : "..."))`, which the build decides"))
        isconcretetype(T) && !(T <: NamedTuple) && !_factor_field(T, field) &&
            throw(ArgumentError("no reactive fields declared for $(_said_bare(ctx, x)) (accessed .$field)"))
        _source_slot(ctx, x)
        name = _source_slot(ctx, _field_slot(ctx, Symbol(x, :_, field), field))
        _say_fields!(ctx, NamedTuple{(field,)}((name,)), _field_words(ctx, x))
        value = Expr(:., :x, QuoteNode(field))
        ctx.quantities[ctx.index[name]] = Quantity(name, (x,), _record_equation(ctx, [:x], value, (x,)))
        T <: NamedTuple && isconcretetype(T) && hasfield(T, field) && (ctx.types[name] = fieldtype(T, field))
        _layout_rule!(_MathLayout([:x], Any[value], @__MODULE__), ctx, (name,), (x,))
        name
    end
end

# The type of the named tuple that the quantity `x` holds, or `nothing` where it holds none that the build knows: the one
# that is known, or that of the example which the equations written so far give it. The example of an input that has only
# the name in common with the value has the fields of another one, so it is no answer to which fields `x` has. With
# `spare` it is taken too (`_layout_found`), by those who ask only whether `x` can be a named tuple: who is handed a
# write to a field of it, and whether it is a stream.
_whole_type(ctx, x::_Part; spare::Bool=false) = _whole_type(x.type)
function _whole_type(ctx, x::Symbol; spare::Bool=false)
    haskey(ctx.types, x) && return _whole_type(ctx.types[x])
    found = _declared(ctx, x) ? _layout_found(ctx, x; spare) : nothing
    isnothing(found) ? nothing : _whole_type(typeof(something(found)))
end
_whole_type(@nospecialize(T)) = T <: NamedTuple && isconcretetype(T) ? T : nothing
"""The quantity for entry `i` of the quantity `x`, which holds a tuple of the type `T`."""
function _tuple_entry!(ctx, x::Symbol, @nospecialize(T), i::Int)
    get!(ctx.projections, x => Symbol(i)) do
        name = _source_slot(ctx, _field_slot(ctx, Symbol(x, :_, i), i))
        value = Expr(:ref, :x, i)
        ctx.quantities[ctx.index[name]] = Quantity(name, (x,), _record_equation(ctx, [:x], value, (x,)))
        ctx.types[name] = fieldtype(T, i)
        push!(ctx.roots, name)
        _layout_rule!(_MathLayout([:x], Any[value], @__MODULE__), ctx, (name,), (x,))
        name
    end
end
# A tuple used by zip has one projection per part. As with named tuples,
# reads of the whole after a write must see the newly assembled value.
function _zip_parts!(ctx, x::Symbol)
    T = _type_so_far(ctx, x; spare=false)
    T <: Tuple && isconcretetype(T) || throw(ArgumentError(
        "`zip` needs tuples of parts of known length. Give $(_said_bare(ctx, x)) as a tuple"))
    get!(ctx.types, x, T)
    items = Any[]
    for i in 1:fieldcount(T)
        entry = _tuple_entry!(ctx, x, T, i)
        push!(items, _unpack!(ctx, entry))
    end
    parts = Tuple(items)
    ctx.packed[parts] = x
    parts
end
_zip_parts!(ctx, x::Tuple) = x
_zip_parts!(ctx, x) = throw(ArgumentError("`zip` needs tuples of parts of known length"))
_zipped(ctx, x) = haskey(ctx.projections, x => Symbol(1)) && get(ctx.types, x, Any) <: Tuple

# `x` as a record of its fields, also where its type is known by an example alone.
function _parts!(ctx, x::Symbol)
    _zipped(ctx, x) && return _zip_parts!(ctx, x)
    T = _whole_type(ctx, x)
    isnothing(T) && return x
    get!(ctx.types, x, T)
    _unpack!(ctx, x)
end

"""Hold the named tuple in `x` as a record whose fields can be written."""
function _unpack!(ctx, x::Symbol)
    T = _type_so_far(ctx, x; spare=false)
    T <: NamedTuple && isconcretetype(T) || return x
    record = NamedTuple{fieldnames(T)}(map(fieldnames(T)) do field
        name = _project!(ctx, x, field)
        # The field can have been read before the type of `x` was known.
        get!(ctx.types, name, fieldtype(T, field))
        push!(ctx.roots, name)
        _unpack!(ctx, name)
    end)
    ctx.packed[record] = x
    record
end
Base.@nospecializeinfer function _kernel_unpack(s, @nospecialize(x))
    # `(; whole..., a=1)`: a state that was handed whole has no list of fields to copy.
    x isa _KernelWhole && _kernel_slots(x)
    x isa Symbol || return x
    record = _parts!(s.source, x)
    record isa Symbol && throw(ArgumentError("$(_said_name(s.source, x)) is not a named tuple whose fields are known here" *
        (_unknown_value(s.source, x) ? ". $(_name_or_hint_said(x))" : "")))
    record
end

"""One quantity with the value of a record, for an ordinary function that takes it whole."""
Base.@nospecializeinfer function _pack!(ctx, @nospecialize(record))
    record isa Symbol && return record
    record isa _KernelWhole && _kernel_slots(record)
    foreach(slot -> _check_kept_given(ctx, slot), _record_slots(record))
    get!(ctx.packs, record) do
        slots = filter(n -> _declared(ctx, n), _record_slots(record))
        ports = Symbol[Symbol(:field_, i) for i in eachindex(slots)]
        port = Dict(zip(slots, ports))
        # What the build knows of a name without a quantity has its place in the named tuple: a number that `constants`
        # gives, whether or not an equation reads it too, and what an equation of a held state fixed, `nothing` and a
        # `Symbol` among it. `nothing` here stands for a name that no text has given a value.
        function fixed(x)
            x isa Symbol && !haskey(port, x) || return nothing
            known = _known_name(ctx, x)
            isnothing(known) && return _kept_built(ctx, x)
            value = _known_value(ctx, known)
            value isa Union{Bool,Integer,Symbol,Nothing} ? _Built(value) : nothing
        end
        function build(x)
            x isa Symbol && return haskey(port, x) ? port[x] : build(fixed(x))
            # A field fixed at build has that value in the named tuple.
            x isa _Built && return isnothing(x.value) ? :nothing : x.value isa Symbol ? QuoteNode(x.value) : x.value
            fields = Any[(x isa NamedTuple ? fieldname(typeof(x), i) : i) => getfield(x, i) for i in 1:nfields(x)]
            # The holder that a held state was given whole is no value that a function takes.
            filter!(f -> !(last(f) isa _KernelWhole) &&
                (!(last(f) isa Symbol) || haskey(port, last(f)) || !isnothing(fixed(last(f)))), fields)
            x isa NamedTuple ? Expr(:tuple, Expr(:parameters, (Expr(:kw, k, build(v)) for (k, v) in fields)...)) :
                Expr(:tuple, (build(v) for (_, v) in fields)...)
        end
        value = build(record)
        name = _source_slot(ctx, _free_slot(ctx, Symbol("#record", length(ctx.index) + 1)))
        kernel = _record_equation(ctx, ports, value, Tuple(slots))
        ctx.quantities[ctx.index[name]] = Quantity(name, Tuple(slots), kernel)
        infer = _MathLayout(ports, Any[value], @__MODULE__)
        _layout_rule!(infer, ctx, (name,), Tuple(slots))
        # A saved tuple still holds its arrays. Let the walk over names follow the equation back to them.
        if record isa Tuple && !isnothing(ctx.layouts)
            push!(get!(Vector{Any}, ctx.build.computed, getfield(kernel, :spec)), _LayoutRule(Tuple(slots), (name,), infer))
        end
        name
    end
end
# The record of an output without the fields that are `nothing` or a `Symbol` of the build, unless an equation reads them
# as a quantity. An output has no such field, as JAX cannot give a `Symbol` back from a compiled method.
Base.@nospecializeinfer function _output_fields(ctx, @nospecialize(record))
    record isa Union{NamedTuple,Tuple} || return record
    function left_out(x)
        x isa Symbol && !_declared(ctx, x) || return false
        known = _known_origin(ctx, x)
        !isnothing(known) && _known_value(ctx, known) isa Union{Symbol,Nothing}
    end
    fields = Any[getfield(record, i) for i in 1:nfields(record)]
    given = Any[_output_fields(ctx, x) for x in fields]
    kept = findall(!left_out, given)
    # The record itself where it has no such field: a function that takes it reads the same quantity.
    length(kept) == length(fields) && all(i -> given[i] === fields[i], kept) && return record
    values = Tuple(given[kept])
    record isa Tuple ? values : NamedTuple{Tuple(Symbol[fieldname(typeof(record), i) for i in kept])}(values)
end
# An argument such as `(x, y)` names two quantities. An equation that reads the argument needs one port, and so does a call
# of a bound function (`_kernel_argument`). A comprehension cell still checks the group itself (`_kernel_operand`).
Base.@nospecializeinfer function _kernel_tuple_value(s, @nospecialize(x::Tuple))
    for i in 1:nfields(x)
        entry = getfield(x, i)
        entry isa _KernelWhole && _kernel_slots(entry)
        entry isa Union{Tuple,NamedTuple} && _holds_state(s, entry) && throw(ArgumentError(
            "entry $i of the tuple argument holds a state. Give the entry a name of its own before reading its fields"))
    end
    # A missing entry cannot be left out as an unset field of a record can. That would move every entry after it.
    for n in _record_slots(x)
        _declared(s.source, n) && continue
        known = _known_name(s.source, n)
        !isnothing(known) && _known_value(s.source, known) isa Union{Bool,Integer} && continue
        throw(ArgumentError("the tuple argument names `$n`, which has no value here. Give it a value before the call"))
    end
    slot = _pack!(s.source, x)
    name = _record_name(s, x)
    isnothing(name) || get!(s.source.build.said, slot, name)
    slot
end
Base.@nospecializeinfer _kernel_single_slot(s, @nospecialize(x)) =
    x isa Tuple ? _kernel_tuple_value(s, x) : _kernel_slots(s, x)
Base.@nospecializeinfer _kernel_expression_value(s, @nospecialize(x)) =
    x isa Tuple ? _kernel_tuple_value(s, x) : _kernel_operand(s, x)
Base.@nospecializeinfer function _kernel_operand(s, @nospecialize(x))
    x isa NamedTuple || return _kernel_slots(s, x)
    # An expression that takes a state can give it back (`_states_without_equations`).
    state = _state_behind(s, x)
    slot = _pack!(s.source, x)
    isnothing(state) || push!(s.source.build.states_of, state)
    name = isnothing(state) ? _record_name(s, x) : Symbol(state.name)
    isnothing(name) || get!(s.source.build.said, slot, name)
    slot
end
# The name that the text has for the record `x`, or `nothing`.
Base.@nospecializeinfer function _record_name(s, @nospecialize(x))::Union{Nothing,Symbol}
    for names in (s.arguments, s.records)
        same = Symbol[n for (n, record) in names if (record isa _NamedQuantities ? record.fields : record) === x]
        isempty(same) || return _text_name(s.source, first(sort!(same)))
    end
    nothing
end

# ---- Phase points inside a state -----------------------------------------

@kernel _phase_identity(x) = begin
    value = x
end

"""`name = spec(args...; kws...)` in a state: a phase point with its own sources."""
Base.@nospecializeinfer function _kernel_instance!(s, name::Symbol, @nospecialize(spec), place::_TextPlace,
        @nospecialize(args::Tuple), @nospecialize(kws::NamedTuple), @nospecialize(inline::Tuple=()))
    ctx = s.source
    # The name without the note that `_kernel_ref` leaves for a text which is read as an extension's: this is no read.
    stem = _kernel_named(s, name)
    stem isa Symbol && _check_read_above(s, name, stem, false, inline, Symbol[])
    have = getfield(spec, :have_names)
    nfields(args) + nfields(kws) == length(have) && all(k -> k in have, keys(kws)) ||
        throw(ArgumentError("$(_said_holder(name)) needs the inputs $(Tuple(have)) of its phase point"))
    actual = Dict{Symbol,Any}(k => getfield(kws, k) for k in keys(kws))
    for (port, value) in zip(filter(n -> !haskey(actual, n), have), args)
        actual[port] = value
    end
    bindings, sources, callables = Pair{Symbol,Any}[], Symbol[], Any[]
    for port in have
        value = actual[port] = _given_value(s, name, port, actual[port])
        if value isa Symbol && isdefined(s.bindings, value)
            push!(callables, port => getfield(s.bindings, value))
            push!(bindings, last(callables))
        elseif value isa Symbol && !_declared(ctx, value) && _is_function_there(s, place, value)
            push!(callables, port => _value_called(value, place))
            push!(bindings, port => _sampler_binding(port, last(last(callables))))
        else
            push!(sources, port)
        end
    end
    key = (spec, callables)
    template = get(ctx.instances, key, nothing)
    record = if isnothing(template)
        ids = Dict{ReactiveKernels.ValueId,Symbol}()
        for (id, port) in _phase_names(spec)
            ids[id] = _field_slot(ctx, Symbol(name, :_, port), port; refuse=stem === name)
        end
        for port in sources
            _source_slot(ctx, ids[_field_id(spec, getfield(spec, :ports)[port])])
        end
        slot(port) = ids[_field_id(spec, getfield(spec, :ports)[port])]
        _attach_kernel!(ctx, spec, (; (slot(port) => f for (port, f) in bindings)...); names=ids, prefix=name)
        ctx.instances[key] = _phase_record(spec, ids, first.(bindings))
    else
        _clone_record!(s, name, template, false, stem === name)
    end
    # `hints=(; init=(; gradient=q))` gives examples for the fields of `init`.
    example = isnothing(ctx.layouts) || !haskey(ctx.layouts.values, name) ? nothing : _given_example(ctx.layouts, name)
    if example isa NamedTuple
        for field in keys(example)
            isdefined(record, field) || throw(ArgumentError("the hint for $name has no field $field to describe; fields: $(keys(record))"))
            _hand_example!(ctx, getfield(record, field), x -> getfield(_given_example(x, name), field))
        end
    end
    for port in sources
        slot = getfield(record, port)
        value = _pack!(ctx, actual[port])
        _source_slot(ctx, value)
        ctx.quantities[ctx.index[slot]] = Quantity(slot, (value,),
            _pure_kernel(_phase_identity, (:x,), :value, _source_ports(ctx, (:x,), (value,))))
        push!(ctx.roots, slot)
        _layout_rule!(only, ctx, (slot,), (value,))
    end
    s.records[name] = record
    _note_state!(ctx, name, record, key, sources)
    Sequence()
end
# Whether the place of a text has a value for the name `n`, which is no quantity. A variable of the block around the text
# can have the name of an input or of another value of the state, which then is the state's.
function _is_function_there(s, place::_TextPlace, n::Symbol)
    haskey(place.held, n) || return isdefined(place.author, n)
    build = s.source.build
    place.held[n] !== _unknown_layout && n ∉ build.assigned &&
        !any(state -> state isa _KernelState && n in _julia_names(state.inputs), build.states)
end
# ---- States inside a state -------------------------------------------------

"""
`name = state(args...; kws...)` in a state's equations, for a state with its
own updates. The inputs given name quantities of the enclosing state. Every
other input, and every field the state's equations and updates assign, is the
instance's own and is held as `name_field`: carried by the enclosing state
where that declares it, and otherwise an input's default or a local. Updates
are called on the instance, `fit!(name, x)`, and `name.field` reads a field.

An input whose name ends in `!` is an update that the enclosing state gives,
as in `path = walk(x; observe! = see!)`. The instance calls it by the input's
name, and it runs on the enclosing state's fields. Where the input is
`nothing` by default and none is given, the call does nothing.

A state that the instance holds in turn, `inner = other()` in its text, is
that state through the instance: `name.inner.field` reads and writes its
field, held as `name_inner_field`, and `fit!(name.inner, x)` calls its
update. In a text that is read as an extension's, an update is called on a
state by the name under which that text holds it. The same for a record that
the instance's equations make, such as a phase point `init = point(q)`:
`name.init.q` is its field. A record that an update of the instance makes
is read so from that update on, `name.right.position` after an update
assigned `right` (`_member_record`). It is not known where the instance is
set up, so a state that holds the enclosing one does not read it two names
deep.

The enclosing state itself can be given whole, `inner = part(__self__)`: a
field of that input, `owner.n` in the text of `part`, is the enclosing state's
value of the name.
"""
Base.@nospecializeinfer function _kernel_instance!(s, name::Symbol, @nospecialize(state::_KernelState), ::_TextPlace,
        @nospecialize(args::Tuple), @nospecialize(kws::NamedTuple), @nospecialize(inline::Tuple=()))
    # What `bindings` gives under the state's name with all that it needs is held in its place.
    bound = _bound_state(s, state.name)
    _hold_state!(s, name, isnothing(bound) ? state : bound.state, bound, args, kws, inline)
end
Base.@nospecializeinfer _kernel_instance!(s, name::Symbol, held::_ConfiguredState, ::_TextPlace, @nospecialize(args::Tuple),
    @nospecialize(kws::NamedTuple), @nospecialize(inline::Tuple=())) =
    _hold_state!(s, name, held.state, held, args, kws, inline)
Base.@nospecializeinfer function _hold_state!(s, name::Symbol, @nospecialize(state::_KernelState),
        held::Union{Nothing,_ConfiguredState}, @nospecialize(args::Tuple), @nospecialize(kws::NamedTuple),
        @nospecialize(inline::Tuple))
    ctx = s.source
    stem, said = _kernel_ref(s, name), _said_holder(name)
    stem isa Symbol && !haskey(s.arguments, name) ||
        throw(ArgumentError("$said already names a record or an argument here; give the state another name"))
    # A state bound under the name of this one is held in its place. Its text
    # names only what it takes, and so does that of a state which a text holds
    # that is itself read so (kernel_extensions.jl).
    reader = isnothing(held) ? _held_reader(s, state) : nothing
    isnothing(reader) || (state = reader.owner)
    inputs = _julia_names(state.inputs)
    # A listener at a point is given as an update among the inputs is.
    points = isnothing(held) ? Symbol[] : _julia_names(held.points)
    given = _julia_names(fieldnames(typeof(kws)))
    nfields(args) <= length(inputs) && issubset(given, union(inputs, points)) &&
        isdisjoint(given, inputs[1:nfields(args)]) ||
        throw(ArgumentError("$said takes the inputs $((state.inputs..., points...)) of its state, each at most once"))
    # The holder itself, given whole as an input, is the holder in the held state's text, as where it hands
    # itself to an update (`_kernel_handed`). It stands in the state's record as the value that carries the
    # holder's scope, and not as the marker `:self`. The record is read in other scopes too, by an update of
    # another held state that is handed it and two dots deep (`m.inner.owner.n`), and `:self` is another
    # state there. It is no quantity, so what walks the values of a record passes over it.
    args, kws = _kernel_handed(s, args), _kernel_handed(s, kws)
    actual = _kernel_arguments(Tuple(inputs[1:nfields(args)]), args)
    merge!(actual, _kernel_arguments(Tuple(given), kws))
    # The updates among the inputs join the instance's own updates. For a state
    # held in place of another they are those of the state that is held.
    methods = getfield(state, :methods)
    for n in [filter(_names_update, inputs); points]
        optional = n in points || isdefined(state.defaults, n)
        update = if haskey(actual, n)
            given = pop!(actual, n)
            # `observe! = nothing` where the state is held: the holder repeats the default of the state's header,
            # or names `nothing` where an update is required. `nothing` comes here as a plain name.
            given === :nothing && throw(ArgumentError(optional ?
                "the input $n of $said is an update, and `nothing` is none: $said is given no update by leaving " *
                "`$n` out" :
                "$said has no update for its input $n, and `nothing` is none; give it one, as in `$n = see!`"))
            _given_update(s, given)
        elseif optional
            _NoUpdate(n, true)
        else
            throw(ArgumentError("$said has no update for its input $n; give it one, as in `$n = see!`"))
        end
        update isa Union{_GivenMethod,_NoUpdate} || throw(ArgumentError(
            "the input $n of $said is an update; give it one by its name, as in `$n = see!`"))
        methods = merge(methods, NamedTuple{(n,)}((update,)))
    end
    filter!(!_names_update, inputs)
    for n in inputs
        haskey(actual, n) && (actual[n] = _given_value(s, name, n, actual[n]))
    end
    # The values of a state that came with what it needs have names of the build's own, whatever the holder calls its.
    start = isnothing(held) ? stem : _own_stem(s, stem)
    isnothing(held) || _held_phase!(s, held, name, start, actual)
    # A field that the holder offers to a state held in place of this one is given under its own name.
    # The inputs are the values by now: an update is given by its holder alone.
    isnothing(reader) || foreach(n -> n in reader.offered && !haskey(actual, n) && (actual[n] = _kernel_ref(s, n)), inputs)
    names = Symbol[inputs; _julia_names(state.fields)]
    # A field of the name that was read before this line. The text can name a value of the state by `name_field` for an
    # input that the line does not give, where the stem is the name: the state takes what the method has under that
    # name (below). Of the names that the state itself assigns not each is such a quantity: the name of a state or a
    # phase point that it holds is the stem of its slots, and a slot whose name `constants` has is renamed.
    _check_read_above(s, name, stem, true, inline, stem === name && isnothing(held) ?
        Symbol[n for n in inputs if !haskey(actual, n)] : Symbol[])
    # The slots of the instance's own values. An input that is not given takes what the method has under the name of
    # its slot, a name of `constants` among it (below). A value that the state assigns is its own whatever `constants`
    # has under that spelling, so it is held under another name there: `steps` of the state held as `warm` is not the
    # number of `constants=(; warm_steps=100)`. An extension that holds such a state is refused (`_check_slots`).
    slots = Symbol[Symbol(start, :_, n) for n in names]
    for (i, n) in enumerate(names)
        isnothing(s.reader) && n ∉ inputs && haskey(ctx.build.constants, slots[i]) || continue
        while haskey(ctx.build.constants, slots[i]) || _declared(ctx, slots[i]) || count(==(slots[i]), slots) > 1
            slots[i] = Symbol(slots[i], :_)
        end
    end
    # A text around this state that assigns the name of such a slot would write the state's value (`_field_slot`). The
    # state's equations say whether the name is one of a value (below).
    shared = Pair{Symbol,_TextName}[]
    for (n, slot) in zip(names, slots)
        own = n in inputs ? nothing : get(ctx.build.text_names, slot, nothing)
        isnothing(own) || isnothing(_holder_beside(own)) || push!(shared, n => own)
    end
    record = NamedTuple{Tuple(names)}(Tuple(Any[get(actual, n, slot) for (n, slot) in zip(names, slots)]))
    # What the line gives for an input is a value of the text around the state, under a name of that text.
    _note_text_names!(ctx, filter!(n -> !haskey(actual, n), _assigned_names(state)), record, _text_names((state,)))
    # Nor does it reach a quantity of the method through the name of a slot.
    isnothing(s.reader) || _check_slots(s, name, state, record, actual)
    # What the state keeps values in, for a state that it holds in turn.
    isnothing(reader) || _note_keeps!(reader, s, record, actual, names)
    scope = isnothing(held) ? _KernelScope(ctx, s.bindings, s.constants, record, methods, Dict{Symbol,Any}(), nothing,
        Dict{Symbol,Any}(), Dict{Symbol,Any}(), s.prologue, s.active, reader) :
        _configured_scope(s, held, start, record, methods)
    ctx.build.texts[scope.records] = state
    for n in inputs
        haskey(actual, n) && continue
        slot = getfield(record, n)::Symbol
        (_declared(ctx, slot) || isdefined(s.bindings, slot) || isdefined(s.constants, slot)) && continue
        isdefined(state.defaults, n) || throw(ArgumentError(!isnothing(s.reader) ? _held_lacks(s, said, state, n) :
            !isnothing(held) ? "$said is given no `$n`. Give it one in the line that makes it, as in `$n=value`" :
            "$said has no value for its input $n; pass it, give it a default, or " * (_kernel_is_scratch(s, name) ?
                "name the state, as in `part = $(state.name)(...)`, and carry it as `part_$n`" : "carry it as `$slot`") *
            ". A carried value that no update writes stays what it was at entry. $_CHANGING_INPUT"))
        getfield(state.defaults, n)(scope)
    end
    isnothing(held) || _held_layouts!(ctx, held, scope, name)
    getfield(state, :equations)(scope)
    # What the state holds in turn under a name, a state, a phase point or a named tuple, is no quantity: the name is the
    # beginning of those of its values, `outer_inner` of `outer_inner_total`.
    for (n, own) in shared
        _holds_record(_kernel_named(scope, n)) || throw(ArgumentError(_shared_said(own, n)))
    end
    # What an equation of the state fixed stays with the state's scope, and the name that its record has for the field
    # has no quantity. A text that reads the field asks for it here (`_held_fixed`), and so does a copy (`_known_name`).
    # The call can give an input under that very name. No equation of the state reads it, as where a state that nobody
    # holds fixes a name that the call gives, and no other text may take it for the field. So the record that the texts
    # around the state read has another name for the field, which no quantity has.
    beside = ctx.build.beside_input
    for n in names
        slot = getfield(record, n)
        fixed = get(scope.records, n, nothing)
        fixed isa _Built && !haskey(actual, n) || continue
        _declared(ctx, slot) && (slot = beside[slot] = _free_slot(ctx, slot))
        ctx.build.fixed[slot] = fixed
    end
    own = Symbol[getfield(record, n) for n in names if !haskey(actual, n)]
    foreach(m -> append!(own, m.own), values(scope.members))
    for (other, m) in s.members
        shared = other === name ? Symbol[] : intersect(own, m.own)
        isempty(shared) || throw(ArgumentError("$name and $other would both hold a value as `$(first(shared))`; " *
            "give one of the two states another name"))
    end
    # A state that this one holds in turn. Its record was set up under the bare `name_inner`, which is the
    # stem of its slots and no quantity. For the text that holds this state, and for one that is handed
    # this state's record, the name is the inner state's record, as it is in this state's own text
    # (`_kernel_named`): `name.inner.total` is the inner state's `total`, a write `name.inner.field = v` is
    # asked as a write one dot deep (`_kernel_whole`), `update!(name.inner)` finds the inner state
    # (`_kernel_member`), and a copy of the whole of this state copies the inner state's values with it.
    # Read by the bare name, `name.inner.total` was a field of a quantity `name_inner` that nothing has.
    # The same for a record that the state's equations made under one of its names, such as a phase point
    # `init = point(q)`: `name.init.q` is that record's `q`, and a copy of the whole of this state copies
    # the record's values with it (`_kernel_outward`).
    # The state's own scope keeps the record it was set up with: there the inner state is found first.
    outward = isempty(scope.members) && isempty(scope.records) ? record : NamedTuple{Tuple(names)}(Tuple(Any[
        _kernel_outward(scope, actual, n, haskey(actual, n) ? getfield(record, n) :
            get(beside, getfield(record, n), getfield(record, n))) for n in names]))
    s.members[name] = _KernelMember(scope, isnothing(held) ? state : _holders_view(held), outward, own, held)
    # A text that is handed the record finds the state by it, and asks that state's own scope what the
    # build knows of a field (`_kernel_held`).
    push!(ctx.build.held_states, name => s.members[name])
    Sequence()
end

"""
`parts = map(state, xs, ys)` in a state's equations: a held state for each entry of the lists, which are tuples of one length.
Entry n of each list is given to part n by position, and the part is held as `parts_n`. The name stands for the tuple of their
records, so a loop over `zip(parts, ...)` gives its name each of them in turn, and a call finds the state by its record.
"""
Base.@nospecializeinfer function _kernel_instances!(s, name::Symbol, @nospecialize(state), place::_TextPlace, @nospecialize(lists::Tuple))
    entries = Any[_zip_parts!(s.source, x) for x in lists]
    n = length(first(entries))
    all(xs -> length(xs) == n, entries) || throw(ArgumentError("`$name = map($(state.name), ...)` needs lists of the same " *
        "length, got $(join(length.(entries), ", "))"))
    records = Any[]
    for i in 1:n
        part = Symbol(name, :_, i)
        _kernel_instance!(s, part, state, place, Tuple(Any[xs[i] for xs in entries]), (;))
        push!(records, _member_record(s.members[part]))
    end
    s.records[name] = Tuple(records)
    Sequence()
end

# `c = counter(x, 0.0)` in an update (`_kr_state_here`). The build asks here when it writes the line, and before that when it
# collects what the update writes, so a state that is there under the name is taken where it was given the same.
# `values` are the values of the inputs `names` as far as the build can know them. One that the state does not assign and
# that the build knows is given to it, and can choose a branch of its updates. Every other input is a value of its own.
# In a part of a loop over `zip` the name is that of the part (`_part_slot`), and so is the state.
Base.@nospecializeinfer function _kernel_make_here!(s, name::Symbol, @nospecialize(state), @nospecialize(names::Tuple),
        @nospecialize(values::Tuple))
    isnothing(s.reader) && isnothing(_bound_state(s, state.name)) || throw(ArgumentError("`$name = $(state.name)(...)` in an " *
        "update makes a state of the module. In the text of an extension, and for a state that `bindings` gives, hold it with " *
        "an equation"))
    assigned = _assigned_names(state)
    known = Dict{Symbol,Any}(n => v for (n, v) in zip(names, values) if n ∉ assigned && _known_input(s, v))
    for (n, v) in zip(names, values)
        v isa _Built && isnothing(v.value) && n in assigned && throw(ArgumentError("`$name = $(state.name)(...)` gives `$n` the " *
            "value `nothing`, and the state assigns `$n`: the run holds no `nothing`, so give it a value of its kind"))
    end
    was = _state_by_name(s, name)
    isnothing(was) || was.state !== state || !all(names) do n
        value = getfield(was.record, n)
        haskey(known, n) ? value === known[n] : !_known_input(s, value)
    end || return nothing
    slot = get(s.arguments, name, nothing)
    key = slot isa Symbol ? slot : name
    taken(k) = haskey(s.members, k) || haskey(s.arguments, k) || k !== name && any(h -> first(h) === k, s.source.build.held_states)
    while taken(key)
        key = Symbol(key, :_)
    end
    stem = _kernel_ref(s, key)::Symbol
    _hold_state!(s, key, state, nothing, (),
        NamedTuple{names}(Tuple(Any[get(() -> _own_slot(s, Symbol(stem, :_, n)), known, n) for n in names])), ())
    member = s.members[key]
    if haskey(s.arguments, name)
        s.arguments[name] = _member_record(member)
        s.source.build.frame.states[name] = member
        delete!(s.members, key)
    elseif key !== name
        s.members[name] = member
        delete!(s.members, key)
    end
    nothing
end
_known_input(s, @nospecialize(x)) = x isa _Built || x isa Symbol && x !== :self && !isnothing(_known_name(s.source, x))
# Is the input `n` of the state `name` that an update makes a value of its own?
_takes_own(s, name::Symbol, n::Symbol) = !_known_input(s, getfield(_state_by_name(s, name).record, n))
function _kernel_made_writes!(writes, s, name::Symbol)
    record = _state_by_name(s, name).record
    foreach(n -> _takes_own(s, name, n) && _kernel_assign!(writes, getfield(record, n)), keys(record))
end

# `name.field` was read above the line `name = state(...)` that makes `name` a state which this one holds. There the
# name was no state yet, so the dot read a field of the quantity `stem` (`_kernel_field`, `_project!`): another value
# under the same name, which nothing has unless the call that builds the method gives one. Whoever was given
# `name.field`, as the state `lent` in `lent = part(name.a)`, was given that and not the held state's value. By the
# name of the value, `name_field`, the order of the two lines does not matter. With the dot it would, so the text is
# refused and not built as something else. `projections` has every field that was read of a quantity, and the state's
# stem is the name of none after the state is set up.
# The same for a phase point, `held` false: `name.field` above `name = point(q)`. There only the order is said, since
# the fields of a phase point have names of the build's own. For a state the name of the value is said only for a
# field in `own`, the inputs of the state that the line does not give and that the text can name so: a value that the
# line gives the state is the text's own under its own name, and `name_field` would be a value that nothing has.
#
# Two texts have words of their own. `inline` are the fields of the name that the line itself reads
# (`_kr_fields_of!`): where no other was read, nothing stands above the line, as in `name = part(name.a)`. And where
# the method is given a value under the name, as it is for an input of the text itself, Julia reads that value's field
# before the line and the state's after it: the name is two things, and one of them takes another name.
#
# In the text of a state that another holds, the stem is no name of that text: `outer_inner` for the `inner` of `outer`. The
# call gives the value under the stem, and the text around `outer` can have read it under that name as well.
function _check_read_above(s, name::Symbol, stem::Symbol, held::Bool, @nospecialize(inline::Tuple), own::Vector{Symbol})
    fields = Symbol[]
    for key in keys(s.source.projections)
        first(key) === stem && push!(fields, last(key))
    end
    isempty(fields) && return
    above = sort!(filter(f -> f ∉ inline, fields))
    fields = isempty(above) ? sort!(fields) : above
    read = join(("`$name.$f`" for f in fields), ", ")
    is = length(fields) == 1 ? "is" : "are"
    what = held ? "state" : "phase point"
    given = join(("`$stem.$f`" for f in fields), ", ")
    stem in s.source.entries && throw(ArgumentError("`$stem` names two things here: a value that the method is given, of " *
        "which $given $is read $(isempty(above) ? "in" : "above") the line `$name = ...`, and the $what that this line " *
        "makes. Give one of the two another name"))
    here = "that makes `$name` a $what$(held ? " held" : "") here"
    isempty(above) && throw(ArgumentError("$read $is read in the line `$name = ...` $here. In that line `$name` is no " *
        "$what yet, so the dot would read a field of another value under the name `$name`, and not the $what's. Give " *
        "that value or the $what another name"))
    named = findfirst(in(own), fields)
    throw(ArgumentError("$read $is read above the line `$name = ...` $here. There `$name` is no $what yet, so the dot " *
        "would read a field of another value under the name `$name`, and not the $what's. Write `$name = ...` above " *
        "the first line that reads a field of it" *
        (isnothing(named) ? "" : ", or name the state's value itself, as in `$(name)_$(fields[named])`")))
end

# What the text that holds a state has under the name `n` of that state, whose record has `slot` there.
# A state that it holds in turn is that state's record. A record that its equations made under a name of
# its own is that record: the bare name in the state's record is the stem of nothing that a quantity has,
# so a copy of the whole state paired two such names and left the record's values out without a word
# (`_record_lanes`). A name that the holder gave is the holder's, and what an equation of the state fixed
# (`_Built`) stays with the state's own scope, which is asked for it (`_kernel_whole`).
# A record that an update of the state makes later is not known where the state is set up.
Base.@nospecializeinfer function _kernel_outward(scope, actual::Dict{Symbol,Any}, n::Symbol, @nospecialize(slot))
    slot isa Symbol || return slot
    if haskey(scope.members, n)
        member = scope.members[n]
        return isnothing(member.held) ? member.record : _member_record(member)
    end
    haskey(actual, n) && return slot
    made = get(scope.records, n, nothing)
    made isa NamedTuple ? made : slot
end

function _phase_record(spec, names, bound)
    ports = filter(n -> n ∉ bound, unique([getfield(spec, :have_names); getfield(spec, :port_order)]))
    NamedTuple{Tuple(ports)}(map(n -> names[_field_id(spec, getfield(spec, :ports)[n])], Tuple(ports)))
end

# `leaf = (; position = z.position, error)` in a state's equations: `leaf`
# stands for those quantities, and `leaf.error` reads one of them. An update
# that is handed `leaf` reads the fields it needs.
Base.@nospecializeinfer function _kernel_names!(s, name::Symbol, @nospecialize(fields::NamedTuple), texts::Tuple)
    _kernel_ref(s, name) isa Symbol && !haskey(s.arguments, name) ||
        throw(ArgumentError("$name already names a record or an argument here; give the record another name"))
    s.records[name] = _NamedQuantities(_note_only_read!(s.source, name, fields, String[texts...]))
    Sequence()
end
# The type `Any` of its fields tells the record from another of the same quantities, `(; a=r.a, b=r.b)` from `r`.
Base.@nospecializeinfer function _note_only_read!(ctx, name::Symbol, @nospecialize(fields::NamedTuple), texts::Vector{String})
    fields = NamedTuple{fieldnames(typeof(fields)),NTuple{nfields(fields),Any}}(Tuple(fields))
    push!(ctx.build.only_read, (name, fields, texts))
    fields
end
# A record whose quantities are those of a state that another holds, of a phase point, or of a copy of one.
struct _StateRecord
    record::NamedTuple
    name::String             # as the text has it
    kind::Any                # a state's text, or what a phase point is made with: two of one kind have the same equations
    inputs::Vector{Symbol}
end
# What the build knows of the state or phase point with the record `x`, or `nothing` where `x` is none.
Base.@nospecializeinfer function _state_behind(s, @nospecialize(x::NamedTuple))::Union{Nothing,_StateRecord}
    held = _kernel_held(s, x)
    if !isnothing(held)
        state = (last(held)::_KernelMember).state
        return _StateRecord(x, String(first(held)::Symbol), state, _julia_names(state.inputs))
    end
    for state in s.source.build.states_of
        (state::_StateRecord).record === x && return state
    end
    nothing
end
_note_state!(ctx, name::Symbol, @nospecialize(record), @nospecialize(kind), inputs::Vector{Symbol}) =
    push!(ctx.build.states_of, _StateRecord(record, String(_text_name(ctx, name)), kind, inputs))
# A line gives the record `dest` the fields of `value`, and `name` is the left side. Where `value` is a state, `dest` keeps
# the equations that it has: those of a state of another kind, or none (`_states_without_equations`).
Base.@nospecializeinfer function _note_given_state!(s, name::String, @nospecialize(dest), @nospecialize(value))
    dest isa NamedTuple && value isa NamedTuple && dest !== value || return
    given, own = _state_behind(s, value), _state_behind(s, dest)
    if isnothing(given)
        for f in _julia_names(fieldnames(typeof(value)))
            isdefined(dest, f) && _note_given_state!(s, string(name, '.', f), getfield(dest, f), getfield(value, f))
        end
    elseif isnothing(own) || !_is_one_kind(own.kind, given.kind)
        push!(s.source.build.given_states, (name, dest, own, given))
    end
    nothing
end
# Whether each of `names` stands for a state here, for a copy of one or for a named tuple with states in it, and all have
# states of the same kinds in the same places. Nothing is read by it.
function _states_of_one_kind(s, names::Vector{Symbol})::Bool
    first_kinds = nothing
    for n in names
        kinds = _state_kinds!(Pair{Any,Any}[], s, haskey(s.arguments, n) ? _kernel_refers(s, n) : _kernel_named(s, n))
        isempty(kinds) && return false
        isnothing(first_kinds) && (first_kinds = kinds)
        length(kinds) == length(first_kinds) || return false
        all(i -> first(kinds[i]) == first(first_kinds[i]) && _is_one_kind(last(kinds[i]), last(first_kinds[i])), eachindex(kinds)) || return false
    end
    !isempty(names)
end
# The kind of the state `x`, or of each state in the named tuple `x`, after its place there.
Base.@nospecializeinfer function _state_kinds!(kinds::Vector{Pair{Any,Any}}, s, @nospecialize(x), place::Tuple=())
    x isa NamedTuple || return kinds
    state = _state_behind(s, x)
    isnothing(state) || return push!(kinds, place => state.kind)
    for f in _julia_names(fieldnames(typeof(x)))
        isdefined(x, f) && _state_kinds!(kinds, s, getfield(x, f), (place..., f))
    end
    kinds
end
# A phase point is made with its kernel and the functions that the kernel is given.
Base.@nospecializeinfer _is_one_kind(@nospecialize(a), @nospecialize(b)) =
    a === b || a isa Tuple && b isa Tuple && first(a) === first(b) && _same_functions(last(a), last(b))
_same_functions(a, b) = length(a) == length(b) &&
    all(i -> first(a[i]) === first(b[i]) && last(a[i]) === last(b[i]), eachindex(a))
# The quantities that the state with the record `x` was given for its inputs, and those of them that it was given for two.
Base.@nospecializeinfer function _given_slots(s, @nospecialize(x))
    slots, twice = Set{Symbol}(), Set{Symbol}()
    state = x isa NamedTuple ? _state_behind(s, x) : nothing
    isnothing(state) && return slots, twice
    for n in state.inputs
        slot = getfield(x, n)
        slot isa Symbol || continue
        push!(slot in slots ? twice : slots, slot)
    end
    slots, twice
end
# `copied` is a copy of the state with the record `x`, which was given each of `twice` for two inputs, or a copy of such a
# copy (`_copies_given_twice`).
Base.@nospecializeinfer function _note_given_twice!(s, stem::Symbol, @nospecialize(x), @nospecialize(copied), twice::Set{Symbol})
    x isa NamedTuple || return
    ctx = s.source
    name, pairs = String(_text_name(ctx, stem)), _slot_pairs!(Pair{Symbol,Symbol}[], x, copied)
    for old in copy(ctx.build.given_twice)
        (old::_GivenTwice).record === x && _note_given!(ctx, name, copied, pairs, first.(old.inputs), Symbol[old.first; old.follows])
    end
    isempty(twice) && return
    named = (_state_behind(s, x)::_StateRecord).inputs
    for slot in sort!(collect(twice))
        _note_given!(ctx, name, copied, pairs, Symbol[f for f in named if getfield(x, f) === slot], Symbol[slot])
    end
end
# The inputs `fields` of the copy were given one quantity, and `reads` are the ones that hold it in what was copied. The first
# field of a quantity has the copy that the equations read (`place`).
Base.@nospecializeinfer function _note_given!(ctx, name::String, @nospecialize(copied), pairs::Vector{Pair{Symbol,Symbol}},
        fields::Vector{Symbol}, reads::Vector{Symbol})
    inputs = Pair{Symbol,Symbol}[f => getfield(copied, f)::Symbol for f in fields]
    theirs = Symbol[to for (from, to) in pairs if from in reads]
    follows = filter(to -> all(input -> last(input) !== to, inputs), theirs)
    push!(ctx.build.given_twice, _GivenTwice(copied, name, inputs, first(theirs), follows))
end
# Each quantity of `x` with the one that stands in its place in `y`.
Base.@nospecializeinfer function _slot_pairs!(pairs::Vector{Pair{Symbol,Symbol}}, @nospecialize(x), @nospecialize(y))
    x isa Symbol && y isa Symbol && return push!(pairs, x => y)
    x isa Union{Tuple,NamedTuple} && y isa Union{Tuple,NamedTuple} && nfields(x) == nfields(y) || return pairs
    foreach(i -> _slot_pairs!(pairs, getfield(x, i), getfield(y, i)), 1:nfields(x))
    pairs
end
# The name, the record and the texts of its quantities, where the record `x` is one of these.
Base.@nospecializeinfer function _only_read(ctx, @nospecialize(x))
    x isa NamedTuple || return nothing
    for noted in ctx.build.only_read
        noted[2] === x && return noted
    end
    nothing
end
# The quantities that such names inside the record `x` name. One that stands elsewhere in the method says nothing of `x`.
Base.@nospecializeinfer function _read_inside(ctx, @nospecialize(x), read::Set{Symbol}=Set{Symbol}())
    x isa Union{Tuple,NamedTuple} || return read
    isnothing(_only_read(ctx, x)) || return union!(read, _record_slots(x))
    foreach(i -> _read_inside(ctx, getfield(x, i), read), 1:nfields(x))
    read
end
# The same for a state `x` that is copied, whole or as an entry. Two of its inputs that were given one quantity have a value
# each in the copy, and nothing says which of the two such a name reads there.
Base.@nospecializeinfer function _read_in_copy(ctx, @nospecialize(x))
    read = _read_inside(ctx, x)
    x isa NamedTuple && _names_inside(ctx, x) || return read
    for n in read
        both = Symbol[f for f in fieldnames(typeof(x)) if getfield(x, f) === n]
        length(both) < 2 || throw(ArgumentError("a copy of this state would have a value each for " *
            join(("`$f`" for f in both), ", ", " and ") * ", which were given one quantity, and an equation of the state " *
            "makes a name for reading it. Copy the values that you need, as in " *
            "`mine = (; $(join(("$f=state.$f" for f in both), ", ")))`"))
    end
    read
end
# Whether such a name among the fields of the record `x` names the quantities of a copy of `x` too, as in a state. A copy
# of a name for reading, or of a named tuple that an update wrote, has a value of its own in every field.
Base.@nospecializeinfer _names_inside(ctx, @nospecialize(x)) = x ∉ ctx.build.tuples && isnothing(_only_read(ctx, x))
# Such a name is for reading. An update that gives it another value, or one of its fields (`field`), would write the
# quantities. In Julia they stay as they are, and the name has a new named tuple from there on. So the line is refused, by
# whatever name the update has the record `x`. A write into an array that it names is one into the quantity's in Julia too.
Base.@nospecializeinfer function _check_only_read(s, @nospecialize(x), field::Union{Nothing,Symbol}=nothing)
    x isa NamedTuple || return
    names = fieldnames(typeof(x))
    isnothing(field) || field in names || return
    for (name, record, texts) in s.source.build.only_read
        record === x || continue
        update = _kernel_update(s)
        said(them) = join(("`$n`" for n in them), ", ", " and ")
        written = isnothing(field) ? texts : [texts[findfirst(==(field), names)::Int]]
        new = isnothing(field) ? join(("$n=..." for n in names), ", ") : "$name..., $field=..."
        throw(ArgumentError("$(isnothing(update) ? "a line" : "`$(update.name)`") gives " *
            "$(isnothing(field) ? "`$name`" : "the field `$field` of `$name`") another value. An equation of the state " *
            "makes `$name` a name for reading $(said(texts)), and the line would write $(said(written)), which Julia " *
            "leaves alone. To change what the state holds, assign $(said(written)); or give the new value a name of its " *
            "own, as in `mine = (; $new)`"))
    end
end

# `twin = d` in the state's equations gives the named tuple `d` a second name, where the build has the fields of `d` each as
# a quantity. A line that gives `twin` another value would write them too, so it is refused like one for a name for reading.
Base.@nospecializeinfer function _check_second_name(s, name::Symbol, @nospecialize(dest))
    dest isa NamedTuple && !haskey(s.arguments, name) && !_holds_state(s, dest) || return
    any(x -> first(x) === s.records && last(x) === name, s.source.build.second) || return
    update, names = _kernel_update(s), fieldnames(typeof(dest))
    old = _said_whole(s, dest, name)
    throw(ArgumentError("$(isnothing(update) ? "a line" : "`$(update.name)`") gives `$name` another value. An equation of the " *
        "state makes `$name` a second name for `$old`, and the line would write `$old`, which Julia leaves alone. To change " *
        "what the state holds, assign `$old`; or give the new value a name of its own, as in " *
        "`mine = (; $(join(("$n=..." for n in names), ", ")))`"))
end

# The name that the state has for the named tuple `x`, or for one that it is a part of, as `nest` for `nest.part`. Its
# quantities have names that no text has, as `d_low`. `but` is a second name, which the refusal has already said.
Base.@nospecializeinfer function _said_whole(s, @nospecialize(x), but::Union{Nothing,Symbol}=nothing)::String
    slots = _record_slots(x)
    second = Symbol[last(y) for y in s.source.build.second if first(y) === s.records]
    names = Symbol[n for (n, record) in s.records if n !== but && issubset(slots, _record_slots(record))]
    isempty(names) && return isempty(slots) ? "" : _said_bare(s.source, first(slots))
    String(first(sort!(names; by=n -> (s.records[n] !== x, n in second, n))))
end

# In a state's equations, `b = a` names the same phase point again, while
# `b = copy(a)` is a phase point that starts each step as a copy of `a`.
Base.@nospecializeinfer function _kernel_declare!(@nospecialize(fallback), s, name::Symbol, copied::Bool, @nospecialize(value))
    # `b = a`, where the build fixed `a`.
    value isa _Built && return _kernel_bind!(s, name, value.value, true)
    _holds_record(value) || return fallback()
    if copied
        push!(s.prologue, _kernel_store!(s, (_Name(name),), (value,)))
    else
        s.records[name] = value
        push!(s.source.build.second, s.records => name)
    end
    Sequence()
end

# ---- One slot for copies that always agree -------------------------------

_copies_records(x::CopyFields) = true
_copies_records(x::Sequence) = any(_copies_records, x.instructions)
_copies_records(x::Choose) = _copies_records(x.yes) || _copies_records(x.no)
_copies_records(x::Repeat) = _copies_records(x.body)
_copies_records(x::While) = _copies_records(x.body) || (!isnothing(x.test) && _copies_records(x.test))
_copies_records(::MethodInstruction) = false

# `z.momentum = momentum` as the first statement, when the caller's `momentum`
# is that field: the field has its value already. Nothing is copied and nothing
# is invalidated. (`z.momentum = z.momentum` in an update is a publication, as before.)
_kernel_own_value(x::Assign, slot) = x.destination === slot && x.source === slot ? Materialize(slot) : x
function _kernel_own_value(x::Sequence, slot)
    isempty(x.instructions) && return x
    line = _marked_line(x)                      # the line behind its mark (kernel_names.jl)
    if !isnothing(line)
        own = _kernel_own_value(last(line), slot)
        return own === last(line) ? x : Sequence(first(x.instructions), own)
    end
    head = _kernel_own_value(first(x.instructions), slot)
    head === first(x.instructions) ? x : Sequence(MethodInstruction[head; x.instructions[2:end]])
end
_kernel_own_value(x::MethodInstruction, slot) = x

_each_write(f, ::Materialize) = nothing
_each_write(f, x::Union{Assign,SetValue}) = f(x.destination)
_each_write(f, x::Transition) = foreach(f, x.outputs)
_each_write(f, x::Publish) = foreach(f, x.destinations)
_each_write(f, ::CopyFields) = nothing
_each_write(f, x::Supply) = f(x.quantity)
_each_write(f, x::Sequence) = foreach(i -> _each_write(f, i), x.instructions)
_each_write(f, x::Choose) = (_each_write(f, x.yes); _each_write(f, x.no))
_each_write(f, x::Repeat) = (isnothing(x.index) || f(x.index); _each_write(f, x.body))
_each_write(f, x::While) = (isnothing(x.test) || _each_write(f, x.test); _each_write(f, x.body))
_each_copy(f, x::CopyFields) = foreach(f, x.destinations, x.sources)
_each_copy(f, x::Sequence) = foreach(i -> _each_copy(f, i), x.instructions)
_each_copy(f, x::Choose) = (_each_copy(f, x.yes); _each_copy(f, x.no))
_each_copy(f, x::Repeat) = _each_copy(f, x.body)
_each_copy(f, x::While) = (isnothing(x.test) || _each_copy(f, x.test); _each_copy(f, x.body))
_each_copy(f, ::MethodInstruction) = nothing

# A state that was given `fast` of `constants` is saved and restored, `saved = gate` and `copy!(gate, saved)`. The
# build goes by `fast` for `gate.enabled`, before the restore and after it, so `saved.enabled` must hold the value of
# `fast` where the restore runs. Whether it does is a question of the order in which the statements run, and in a loop
# one that stands further down runs before the restore of the next round. So the restore leaves this mark where it
# stands, the finished body is asked, and the marks are taken out of it (`_check_returned`). They are the entries
# `first` to `last` of `_BuildFacts.returned`.
struct _KnownAgain <: MethodInstruction
    first::Int
    last::Int
end
_each_write(f, ::_KnownAgain) = nothing
# The copy `x`, with the mark for what it has asked since `before`, the number of the entries at its start.
function _kernel_returned(ctx, before::Int, x::MethodInstruction)
    last = length(ctx.build.returned)
    last == before ? x : Sequence(_KnownAgain(before + 1, last), x)
end

# The bodies without the marks, each of which was asked in its place.
function _check_returned(ctx, bodies)
    facts = ctx.build
    isempty(facts.returned) && return bodies
    for body in bodies
        # A name that a copy made stands here with what was copied, as if the copy had run.
        held = Dict{Symbol,Any}(name => last(kind) for (kind, name) in facts.literals)
        for n in Iterators.flatten((keys(facts.constants), keys(facts.fixed), keys(facts.kept)))
            known = _known_origin(ctx, n)
            isnothing(known) || (held[n] = _known_value(ctx, known))
        end
        _known_after!(ctx, held, body)
    end
    MethodInstruction[_without_marks(_KnownAgain, body) for body in bodies]
end
_without_marks(M, x::MethodInstruction) = x
_without_marks(M, x::Sequence) =
    Sequence(MethodInstruction[_without_marks(M, i) for i in x.instructions if !(i isa M)])
_without_marks(M, x::Choose) = Choose(x.condition, _without_marks(M, x.yes), _without_marks(M, x.no))
_without_marks(M, x::Repeat) = Repeat(x.count, _without_marks(M, x.body), x.index)
_without_marks(M, x::While) =
    While(x.condition, _without_marks(M, x.body), isnothing(x.test) ? nothing : _without_marks(M, x.test))

# `held` are the names that hold a value which the build knows, wherever the run comes from. Each statement changes it
# to what they hold after the statement, and a mark asks it.
function _known_after!(ctx, held, x::_KnownAgain)
    for (n, known, said) in @view ctx.build.returned[x.first:x.last]
        value = _known_value(ctx, known)
        get(held, n, _not_built) === value && continue
        name = _said_name(ctx, n)
        throw(ArgumentError("a copy gives `$said` the value of $name, and the build decides by `$said`, which is " *
            "$(repr(value)), fixed when the method is built. $(uppercasefirst(name)) was made as a copy of that value, " *
            "and a statement that can run before this copy gives it another one. Copy the fields that the run gives one " *
            "by one, as in `gate.field = value`, or give the other value another name"))
    end
    held
end
function _known_after!(ctx, held, x::Union{Publish,CopyFields})
    # All are read before one is written.
    values = Any[get(held, n, _not_built) for n in x.sources]
    foreach((d, value) -> _now_holds!(held, d, value), x.destinations, values)
    held
end
_known_after!(ctx, held, x::Assign) = _now_holds!(held, x.destination, get(held, x.source, _not_built))
_known_after!(ctx, held, x::SetValue) =
    get(held, x.destination, _not_built) == x.value ? held : _now_holds!(held, x.destination, x.value)
function _known_after!(ctx, held, x::Transition)
    # An entry of a bank: the array holds a value that the build knows while every entry does.
    x.kernel isa _ReadSlice && return _now_holds!(held, only(x.outputs), get(held, first(x.inputs), _not_built))
    if x.kernel isa _ReplaceSlice
        n = only(x.outputs)
        if x.kernel.add || get(held, n, _not_built) !== get(held, last(x.inputs), _not_built)
            delete!(held, n)
        end
        return held
    end
    foreach(n -> delete!(held, n), x.outputs)
    held
end
function _known_after!(ctx, held, x::MethodInstruction)
    _each_write(n -> delete!(held, n), x)
    held
end
_known_after!(ctx, held, x::Sequence) = (foreach(i -> _known_after!(ctx, held, i), x.instructions); held)
function _known_after!(ctx, held, x::Choose)
    other = _known_after!(ctx, copy(held), x.no)
    _known_after!(ctx, held, x.yes)
    _known_both!(held, other)
end
# A loop runs any number of rounds, also none. `held` only loses names, so this comes to an end.
function _known_after!(ctx, held, x::Repeat)
    while true
        count, round = length(held), copy(held)
        isnothing(x.index) || delete!(round, x.index)
        _known_both!(held, _known_after!(ctx, round, x.body))
        length(held) == count && return held
    end
end
function _known_after!(ctx, held, x::While)
    isnothing(x.test) || _known_after!(ctx, held, x.test)
    while true
        count, round = length(held), _known_after!(ctx, copy(held), x.body)
        isnothing(x.test) || _known_after!(ctx, round, x.test)
        _known_both!(held, round)
        length(held) == count && return held
    end
end
_now_holds!(held, n::Symbol, @nospecialize(value)) = (value === _not_built ? delete!(held, n) : (held[n] = value); held)
_known_both!(held, other) = filter!(p -> get(other, first(p), _not_built) === last(p), held)

# ---- A field that a copy left out ----------------------------------------

# `copy!(b, a)` leaves out a field that nothing has given a value where the copy is built (`_record_lanes`): `a.seen`,
# where the first statement that assigns it stands further down. In a loop that statement has run by the next round.
# The copy then leaves `b.seen` as it was, and whoever reads it gets the value of a round before, or none. The same
# without a loop, where `b.seen` is the name without a value: `snap = a` stands above the first value of `a.seen` and
# `copy!(snap, a)` below it.
#
# Giving the field its value takes the copy once more, with the names of the whole method.
# The copy leaves a mark where it stands, for the entries `first` to `last` of `_BuildFacts.left_out`. A walk of the
# finished body finds copies whose source can have a value and whose target is read, or returned, before it takes
# another one. Restore a previous round's field where that is safe, then refuse anything still missing.
struct _LeftOut <: MethodInstruction
    first::Int
    last::Int
end
_each_write(f, ::_LeftOut) = nothing
# The marks for the pairs of a copy that `_record_lanes` leaves out, and for those of `apart`: one mark, or none.
function _left_out!(ctx, outputs, inputs, apart)
    facts, before = ctx.build, length(ctx.build.left_out)
    append!(facts.left_out, apart)
    for (d, n) in zip(outputs, inputs)
        d === n || (_declared(ctx, n) && _declared(ctx, d)) || push!(facts.left_out, d => n)
    end
    last = length(facts.left_out)
    last == before ? () : (_LeftOut(before + 1, last),)
end

# What can be where the walk stands.
struct _Gaps
    given::Set{Symbol}           # the names that a statement can have given a value
    # What a read does not find as the text says, with a name for the refusal (`_gap_said`): a field that a copy can have
    # left as it was => the name that its source has for it. A value that is no named tuple and of which a field can have
    # been written since it was given => that field. A result of a kernel, where the named tuple of the results can have
    # been given a whole value => that named tuple.
    open::Dict{Symbol,Symbol}
    held::Set{Symbol}            # the names with an equation that hold what a statement gave them, wherever the run comes from
end
Base.copy(at::_Gaps) = _Gaps(copy(at.given), copy(at.open), copy(at.held))
# Either of two ways to come here. Whether that adds to `at` what it did not have.
function _either!(at::_Gaps, other::_Gaps)
    before = (length(at.given), length(at.open), length(at.held))
    union!(at.given, other.given)
    foreach(((d, n),) -> get!(at.open, d, n), other.open)
    intersect!(at.held, other.held)
    before != (length(at.given), length(at.open), length(at.held))
end

struct _GapWalk{C}
    ctx::C
    readers::Dict{Symbol,Vector{Symbol}}     # a name => those whose equation reads it
    whole::Dict{Symbol,Symbol}               # a field of a value => that value (`_wholes`)
    others::Dict{Symbol,String}              # a value that is no named tuple => the refusal of a read of it (`_no_parts`)
    fields::Set{Symbol}                      # the quantities that are a field of one of `others`, and no other property
    results::Dict{Symbol,Vector{Symbol}}     # a named tuple of a kernel's results => these (`_kernel_results`)
    parts::Dict{Symbol,Vector{Symbol}}       # a name that a copy left out => it, and the quantities of its fields (`_left_parts`)
    inside::Dict{Symbol,Vector{Pair{Symbol,Symbol}}}     # a named tuple among these => each of its fields that has a name, with it
    complete::Set{Symbol}                    # those of `inside` of which each field has a name
    needed::Union{Nothing,Set{Pair{Symbol,Symbol}}}  # first walk only, the missing copies a read can observe
end
function _GapWalk(ctx, whole=Dict{Symbol,Symbol}(), others=Dict{Symbol,String}(), fields=Set{Symbol}(),
        results=Dict{Symbol,Vector{Symbol}}(), parts=Dict{Symbol,Vector{Symbol}}(),
        inside=Dict{Symbol,Vector{Pair{Symbol,Symbol}}}(), complete=Set{Symbol}(); needed=nothing)
    readers = Dict{Symbol,Vector{Symbol}}()
    for q in ctx.quantities
        isnothing(q.kernel) || foreach(n -> push!(get!(Vector{Symbol}, readers, n), q.name), q.dependencies)
    end
    _GapWalk(ctx, readers, whole, others, fields, results, parts, inside, complete, needed)
end
const _NO_FIELDS = Pair{Symbol,Symbol}[]
_inside(w::_GapWalk, n::Symbol) = get(w.inside, n, _NO_FIELDS)
_has_equation(w::_GapWalk, n::Symbol) = _declared(w.ctx, n) && !isnothing(_quantity(w.ctx, n).kernel)
# The field left as it was that a read of `n` comes to, by itself or through equations, or `nothing`.
function _gap_behind(w::_GapWalk, at::_Gaps, n::Symbol, seen=Set{Symbol}())
    n in seen && return nothing
    push!(seen, n)
    haskey(at.open, n) && return n
    # A named tuple is read with each of its fields.
    for (_, p) in _inside(w, n)
        found = _gap_behind(w, at, p, seen)
        isnothing(found) || return found
    end
    (n in at.held || !_has_equation(w, n)) && return nothing
    # The named tuple of a kernel's results that one way to come here gave a whole value: it is that value or, on another
    # way, the one of its equation, and both are right.
    given = Symbol[r for r in get(w.results, n, ()) if get(at.open, r, nothing) === n]
    isempty(given) || (seen = union(seen, given))
    for d in _quantity(w.ctx, n).dependencies
        # Another field of a value of which one was written is as it was. A property that is no field, as `L` of a
        # Cholesky factor, is computed from the fields.
        haskey(w.others, d) && n in w.fields && continue
        # One field of a named tuple is read without the others.
        beside = _inside(w, d)
        found = _gap_behind(w, at, d, any(x -> last(x) === n, beside) ? union(seen, last.(beside)) : seen)
        isnothing(found) || return found
    end
    nothing
end
function _gap_said(w::_GapWalk, at::_Gaps, d::Symbol)
    haskey(w.others, d) && return w.others[d]
    if haskey(w.results, at.open[d])
        whole, result = _said_name(w.ctx, at.open[d]), _said_name(w.ctx, d)
        return "$(uppercasefirst(whole)) takes a whole value, and $result is read or returned after that. " *
            "$(uppercasefirst(whole)) is the named tuple of the results of a kernel. Each result is computed from the " *
            "kernel's arguments and not from $whole, so it would not be that of the whole value. Give the whole value a " *
            "name of its own"
    end
    wholes = map(n -> _whole_of(w.whole, n), (d, at.open[d]))
    to, from = map(n -> _said_name(w.ctx, n), wholes)
    # A named tuple that the build has as one value is written by its fields where an update makes it with `(; ...)`, and
    # copied whole. In an arm or a loop the resolver finds no value for it then. One that a function gives needs the `hints`.
    hinted = any(n -> haskey(w.inside, n) && !isnothing(_whole_type(w.ctx, n)), wholes) ? ". Leave out the `hints` for a " *
        "named tuple that an update makes with `(; ...)`: the update says which fields it has" : ""
    "a copy leaves out the field $to, which is read or returned after it. A copy takes the fields that have a value " *
        "in both states where it stands in the text, and there $from or $to has none. $(uppercasefirst(from)) can have " *
        "one when the copy runs, as in the next round of a loop, and $to would keep what it was. Give both fields a " *
        "value above the first copy between the two states$hinted"
end
function _asks!(w::_GapWalk, at::_Gaps, names)
    for n in names
        d = _gap_behind(w, at, n)
        isnothing(d) && continue
        isnothing(w.needed) && throw(ArgumentError(_gap_said(w, at, d)))
        push!(w.needed, d => at.open[d])
    end
end
# `n` has the value that a statement gave it, and so have the fields of a named tuple.
function _holds!(w::_GapWalk, at::_Gaps, n::Symbol)
    _has_equation(w, n) && push!(at.held, n)
    foreach(((_, p),) -> _holds!(w, at, p), _inside(w, n))
end
# A statement gives `names` a value. What is computed from them is computed again. `whole` says that it is no copy of a
# record: such a copy takes what a kernel's results are computed from with it.
function _gives!(w::_GapWalk, at::_Gaps, names; whole=true)
    union!(at.given, names)
    pending, seen = collect(Symbol, names), Set{Symbol}()
    while !isempty(pending)
        n = pop!(pending)
        n in seen && continue
        push!(seen, n)
        delete!(at.open, n)
        delete!(at.held, n)
        append!(pending, get(w.readers, n, ()))
    end
    # A named tuple of which each field has a value again has one too, and so has the one that it is a field of.
    again = !isempty(at.open)
    while again
        again = false
        for d in w.complete
            haskey(at.open, d) && !any(x -> haskey(at.open, last(x)), w.inside[d]) || continue
            delete!(at.open, d)
            again = true
        end
    end
    foreach(n -> _holds!(w, at, n), names)
    if whole
        for x in names, result in get(w.results, x, ())
            result in seen || (at.open[result] = x)
        end
        # One of them is written after that: the named tuple is made of all of them again.
        for (x, results) in w.results
            any(in(names), results) && x ∉ names && any(r -> get(at.open, r, nothing) === x, results) && (at.open[x] = x)
        end
    end
    isempty(w.others) && return at
    for field in names
        n = field
        while haskey(w.whole, n)
            n = w.whole[n]
            haskey(w.others, n) && (at.open[n] = field)
        end
    end
    at
end

# A field that holds a named tuple is given by its own fields, and read by them. The target can be a name without a
# quantity, as `saved_seen` where no line reads `saved.seen`. It is noted too: `copy!(a, saved)` takes the field from it.
function _gaps_after!(w, at, x::_LeftOut)
    for (d, n) in @view w.ctx.build.left_out[x.first:x.last]
        source = w.parts[n]
        given = findfirst(in(at.given), source)
        left = isnothing(given) ? findfirst(p -> haskey(at.open, p), source) : nothing
        isnothing(given) && isnothing(left) && continue
        from = source[something(given, left)]
        foreach(p -> at.open[p] = from, w.parts[d])
    end
    at
end
# A value that is computed early is no read of its own: whoever reads it is asked.
_gaps_after!(w, at, x::Materialize) = at
_gaps_after!(w, at, x::Assign) = (_asks!(w, at, (x.source,)); _gives!(w, at, (x.destination,)))
_gaps_after!(w, at, x::Transition) = (_asks!(w, at, x.inputs); _gives!(w, at, x.outputs))
_gaps_after!(w, at, x::Publish) = (_asks!(w, at, x.sources); _gives!(w, at, x.destinations))
# A copy of a record hands on what its source has, also a field that was left as it was. So whoever reads the copy is
# asked, and not the copy itself. A value that is no named tuple is refused here: its fields would not go with it.
function _gaps_after!(w, at, x::CopyFields)
    found = Any[_gap_behind(w, at, n) for n in x.sources]
    for gap in found
        !isnothing(gap) && haskey(w.others, gap) && throw(ArgumentError(_gap_said(w, at, gap)))
    end
    left, kept = Pair{Symbol,Symbol}[], Symbol[]
    foreach(((d, n),) -> _copied_gaps!(left, kept, w, at, d, n), zip(x.destinations, x.sources))
    given = Symbol[d for (d, n) in zip(x.destinations, x.sources) if any(r -> haskey(at.open, r), get(w.results, n, ()))]
    _gives!(w, at, x.destinations; whole=false)
    for d in given, result in get(w.results, d, ())
        at.open[result] = d
    end
    for (d, n) in left
        at.open[d] = n
    end
    foreach(p -> _holds!(w, at, p), kept)
    foreach(((d, _),) -> delete!(at.held, d), left)
    at
end
# What a copy of `n` onto `d` leaves open, with a name for the refusal. A named tuple that is copied as one value is open with
# its fields, or the next line would find each of them given (`_gives!`). A field that its source has is not: `kept`.
function _copied_gaps!(left, kept, w, at, d::Symbol, n::Symbol)
    gap = _gap_behind(w, at, n)
    isnothing(gap) && return push!(kept, d)
    push!(left, d => at.open[gap])
    for (field, p) in _inside(w, d)
        k = findfirst(x -> first(x) === field, _inside(w, n))
        # A field without a name in `n` has the value that `n` was given whole, or none.
        isnothing(k) ? haskey(at.open, n) ? _open_whole!(left, w, p, at.open[n]) : push!(kept, p) :
            _copied_gaps!(left, kept, w, at, p, last(_inside(w, n)[k]))
    end
end
function _open_whole!(left, w, d::Symbol, from::Symbol)
    push!(left, d => from)
    foreach(((_, p),) -> _open_whole!(left, w, p, from), _inside(w, d))
end
function _gaps_after!(w, at, x::MethodInstruction)
    names = Symbol[]
    _each_write(n -> push!(names, n), x)
    _gives!(w, at, names)
end
_gaps_after!(w, at, x::Sequence) = (foreach(i -> _gaps_after!(w, at, i), x.instructions); at)
function _gaps_after!(w, at, x::Choose)
    _asks!(w, at, (x.condition,))
    other = _gaps_after!(w, copy(at), x.no)
    _gaps_after!(w, at, x.yes)
    _either!(at, other)
    at
end
# A loop runs any number of rounds, also none. Each pass adds to what can be, so this comes to an end.
function _gaps_after!(w, at, x::Repeat)
    _asks!(w, at, (x.count,))
    while true
        round = copy(at)
        isnothing(x.index) || _gives!(w, round, (x.index,))
        _either!(at, _gaps_after!(w, round, x.body)) || return at
    end
end
function _gaps_after!(w, at, x::While)
    test!(at) = (isnothing(x.test) || _gaps_after!(w, at, x.test); _asks!(w, at, (x.condition,)); at)
    test!(at)
    while true
        _either!(at, test!(_gaps_after!(w, copy(at), x.body))) || return at
    end
end

# What the pairs that a copy left out stand for at the end of the build. `whole` is the quantity of a field => the name of
# the named tuple that it is a field of: a quantity that holds it (`_wholes`), or a name of a held state that an update
# came to give one (`_made_record`). `parts` has each name of a pair, with the quantities of its fields at every depth.
# `inside` has the named tuples among all these names, each with its own fields that have a name. `complete` are those of
# which each field has one. No line gives a field without a name a value by itself, so it can only have one with the whole.
function _left_parts(ctx, pairs)
    whole, parts = _wholes(ctx), Dict{Symbol,Vector{Symbol}}()
    inside, complete = Dict{Symbol,Vector{Pair{Symbol,Symbol}}}(), Set{Symbol}()
    for ((n, field), slot) in ctx.projections
        haskey(whole, slot) && !isnothing(_whole_type(ctx, n)) &&
            push!(get!(Vector{Pair{Symbol,Symbol}}, inside, n), field => slot)
    end
    foreach(((n, fields),) -> length(fields) == fieldcount(_whole_type(ctx, n)) && push!(complete, n), inside)
    for (_, member) in ctx.build.held_states, field in _julia_names(fieldnames(typeof(member.record)))
        name, made = getfield(member.record, field), _made_record(member, field)
        name isa Symbol && !isnothing(made) || continue
        slots = Symbol[slot for slot in _record_slots(made) if slot !== name && !haskey(whole, slot)]
        isempty(slots) && continue
        foreach(slot -> whole[slot] = name, slots)
        inside[name] = Pair{Symbol,Symbol}[slot => slot for slot in slots]
        push!(complete, name)
    end
    asked = Set{Symbol}()
    foreach(((d, n),) -> push!(asked, _whole_of(whole, d), _whole_of(whole, n), d, n), pairs)
    foreach(n -> parts[n] = [n], asked)
    for slot in keys(whole)
        n = slot
        while haskey(whole, n)
            n = whole[n]
            n in asked && push!(parts[n], slot)
        end
    end
    whole, parts, inside, complete
end
function _whole_of(whole::Dict{Symbol,Symbol}, n::Symbol)
    while haskey(whole, n)
        n = whole[n]
    end
    n
end
# A test of this loop's own index against an integer literal. The first
# index is always Int(1), even for a count of another integer type. Never
# use a predicate's example value, or call a function of the author here.
function _first_round(ctx, index, condition)
    haskey(ctx.predicates, condition) || return nothing
    q = _quantity(ctx, condition)
    q.dependencies == (index,) && q.kernel isa PureKernel || return nothing
    rules = get(ctx.build.computed, getfield(q.kernel, :spec), ())
    for r in rules
        r.outputs == (condition,) && r.inputs == (index,) && r.infer isa _MathLayout || continue
        m = r.infer
        length(m.expressions) == length(m.ports) == 1 || continue
        x = only(m.expressions)
        Meta.isexpr(x, :call, 3) || continue
        f, a, b = x.args
        f isa Symbol && !haskey(m.held, f) || continue
        op = _function_named(f, m.author)
        any(t -> t === op, (>, >=, <, <=, ==, !=)) || continue
        a === only(m.ports) && b isa Int && return op(1, b)
        b === only(m.ports) && a isa Int && return op(a, 1)
    end
    nothing
end

# A loop can run zero times. Count direct writes on every path, leaving
# out copies, which can themselves have missing fields.
function _assigned_fields!(given, x)
    if x isa Sequence
        foreach(i -> _assigned_fields!(given, i), x.instructions)
    elseif x isa Choose
        other = _assigned_fields!(copy(given), x.no)
        intersect!(_assigned_fields!(given, x.yes), other)
    elseif x isa Union{Assign,Transition,Publish,SetValue}
        _each_write(n -> push!(given, n), x)
    end
    given
end

# Which omitted pairs may read a value already changed in this round?
# A copy to a field that has no quantity yet still counts as a possible
# write. The two arms start with the same writes. After the branch, a
# write in either arm counts, as does a write inside a nested loop.
function _earlier_writes!(written, changed, x, pairs)
    if x isa Sequence
        foreach(i -> _earlier_writes!(written, changed, i, pairs), x.instructions)
    elseif x isa Choose
        other = copy(written)
        _earlier_writes!(written, changed, x.yes, pairs)
        _earlier_writes!(other, changed, x.no, pairs)
        union!(written, other)
    elseif x isa Repeat
        isnothing(x.index) || push!(written, x.index)
        _earlier_writes!(written, changed, x.body, pairs)
    elseif x isa While
        isnothing(x.test) || _earlier_writes!(written, changed, x.test, pairs)
        _earlier_writes!(written, changed, x.body, pairs)
    elseif x isa _LeftOut
        for i in x.first:x.last
            last(pairs[i]) in written && push!(changed, i)
        end
        for i in x.first:x.last
            push!(written, first(pairs[i]))
        end
    else
        _each_write(n -> push!(written, n), x)
        _each_copy((d, _) -> push!(written, d), x)
    end
    nothing
end

# The resolver considers both arms even on the first round, when the
# source has no value. Carry a private previous value instead. It starts
# with the destination's already assigned value and is written only after
# the source has been assigned on every path. No first round reads the
# source early and no zero-trip path changes either field.
function _guarded_round(ctx, loop, before, needed)
    index = loop.index
    isnothing(index) && return loop
    written, changed = Set{Symbol}(), BitSet()
    _earlier_writes!(written, changed, loop.body, ctx.build.left_out)
    index in written && return loop
    assigned = _assigned_fields!(Set{Symbol}(), loop.body)
    start, finish = MethodInstruction[], MethodInstruction[]
    function replace(x, later)
        if x isa Sequence
            return Sequence(MethodInstruction[replace(i, later) for i in x.instructions])
        elseif x isa Choose
            # Some targets run an only_saves_work arm unconditionally.
            _is_guard(x.condition) && return x
            onfirst = _first_round(ctx, index, x.condition)
            return Choose(x.condition, replace(x.yes, later || onfirst === false), replace(x.no, later || onfirst === true))
        end
        later && x isa _LeftOut || return x
        steps = MethodInstruction[]
        for i in x.first:x.last
            pair = ctx.build.left_out[i]
            d, n = pair
            # Keep the mark for the final refusal walk if another copy
            # may have replaced the previous round's value of n.
            if pair in needed && d in before && n in assigned && i ∉ changed
                prev = _free_slot(ctx, Symbol("#previous_", n))
                push!(start, _source_copy(ctx, prev, d))
                push!(steps, CopyFields((d,), (prev,)))
                push!(finish, _source_copy(ctx, prev, n))
            else
                push!(steps, _LeftOut(i, i))
            end
        end
        Sequence(steps)
    end
    body = replace(loop.body, false)
    isempty(start) && return loop
    Sequence(start..., Repeat(loop.count, Sequence(body, finish...), index))
end

function _guarded_copies(ctx, body, needed, before=Set{Symbol}())
    if body isa Sequence
        return Sequence(MethodInstruction[_guarded_copies(ctx, x, needed, before) for x in body.instructions])
    elseif body isa Repeat
        return _guarded_round(ctx, body, before, needed)
    elseif body isa Choose
        yes, no = copy(before), copy(before)
        result = Choose(body.condition, _guarded_copies(ctx, body.yes, needed, yes),
            _guarded_copies(ctx, body.no, needed, no))
        union!(before, intersect(yes, no))
        return result
    end
    _assigned_fields!(before, body)
    body
end

# The bodies without the marks. Each was walked, if one of them gives a value to a name that a copy left out. A field
# that is only returned is refused where the caller asks for it (`_output_slot`).
function _check_left_out!(ctx, bodies, outputs::Dict{Symbol,Any})
    pairs = ctx.build.left_out
    isempty(pairs) && return bodies
    given = Set{Symbol}()
    for body in bodies
        _each_write(n -> push!(given, n), body)
        _each_copy((d, _) -> push!(given, d), body)
    end
    whole, parts, inside, complete = _left_parts(ctx, pairs)
    if any(((_, n),) -> any(in(given), parts[n]), pairs)
        walk(needed) = _GapWalk(ctx, whole, Dict{Symbol,String}(), Set{Symbol}(), Dict{Symbol,Vector{Symbol}}(),
            parts, inside, complete; needed)
        # A pair of plain slots gives the whole field. A missing named
        # tuple can instead stand for several different projections.
        plain(n) = _declared(ctx, n) && isnothing(_quantity(ctx, n).kernel) &&
            !haskey(whole, n) && !haskey(inside, n) && isnothing(_whole_type(ctx, n))
        if !isnothing(ctx.layouts) && any(p -> all(plain, p), pairs)
            needed = Set{Pair{Symbol,Symbol}}()
            _walk_gaps!(walk(needed), bodies, outputs)
            filter!(p -> p in pairs && all(plain, p), needed)
            isempty(needed) || (bodies = MethodInstruction[_guarded_copies(ctx, body, needed) for body in bodies])
        end
        _walk_gaps!(walk(nothing), bodies, outputs)
    end
    MethodInstruction[_without_marks(_LeftOut, body) for body in bodies]
end
# Walks each body, and puts the refusal in the place of an output that is read from what is left open at its end.
function _walk_gaps!(w::_GapWalk, bodies, outputs::Dict{Symbol,Any})
    for body in bodies
        at = _gaps_after!(w, _Gaps(Set{Symbol}(), Dict{Symbol,Symbol}(), Set{Symbol}()), body)
        isempty(at.open) && continue
        asked = Pair{Symbol,Symbol}[n => x for (n, x) in outputs if x isa Symbol]
        for q in w.ctx.quantities
            # A name of the build's own is no output.
            haskey(outputs, q.name) || startswith(String(q.name), '#') || push!(asked, q.name => q.name)
        end
        for (n, x) in asked
            gap = _gap_behind(w, at, x)
            isnothing(gap) && continue
            if isnothing(w.needed)
                outputs[n] = _NoOutput(_gap_said(w, at, gap))
            elseif isnothing(w.ctx.build.given_back) || n in w.ctx.build.given_back
                push!(w.needed, gap => at.open[gap])
            end
        end
    end
end

_rename(r, x::Materialize) = Materialize(r(x.quantity))
_rename(r, x::Assign) = Assign(r(x.destination), r(x.source))
_rename(r, x::Transition) = Transition(map(r, x.outputs), x.kernel, map(r, x.inputs))
_rename(r, x::Publish) = Publish(map(r, x.destinations), map(r, x.sources))
_rename(r, x::Supply) = Supply(r(x.quantity), r(x.joint), r(x.second))
_rename(r, x::SetValue) = SetValue(r(x.destination), x.value)
_rename(r, x::Sequence) = Sequence(MethodInstruction[_rename(r, i) for i in x.instructions])
_rename(r, x::Choose) = Choose(r(x.condition), _rename(r, x.yes), _rename(r, x.no))
_rename(r, x::Repeat) = Repeat(r(x.count), _rename(r, x.body), isnothing(x.index) ? nothing : r(x.index))
_rename(r, x::While) = While(r(x.condition), _rename(r, x.body), isnothing(x.test) ? nothing : _rename(r, x.test))
function _rename(r, x::CopyFields)
    lanes = unique([r(d) => r(n) for (d, n) in zip(x.destinations, x.sources) if r(d) !== r(n)])
    isempty(lanes) ? Sequence() : CopyFields(Tuple(first.(lanes)), Tuple(last.(lanes)))
end

# A field that no update writes, such as the inverse mass, has one value in a
# phase point and all its copies: keep one quantity. Start from the largest
# classes of quantities that could agree, and take apart each class that does
# not, until the rest are consistent. Sources agree if only one of them has a
# value of its own; equations agree if their operands do.
_is_identity(kernel) = kernel isa PureKernel && kernel.spec === _phase_identity
function _merge_copies!(ctx, bodies::Vector)
    isnothing(ctx.layouts) && return bodies, identity
    any(_copies_records, bodies) || !isempty(ctx.roots) || return bodies, identity
    separate, copies = Set{Symbol}(), Pair{Symbol,Symbol}[]
    for body in bodies
        _each_write(n -> push!(separate, n), body)
        _each_copy((d, n) -> push!(copies, d => n), body)
    end
    # The equation of a root says what it starts from. The other named tuples
    # and phase points built from unwritten roots are the values they came from.
    starts = [n => only(_quantity(ctx, n).dependencies) for n in ctx.roots if !isnothing(_quantity(ctx, n).kernel)]
    identities = filter(p -> _is_identity(_quantity(ctx, first(p)).kernel), starts)
    packs = [name => ctx.packed[record] for (record, name) in ctx.packs if haskey(ctx.packed, record)]
    is_pack = Set(first.(packs))
    projected = Set(setdiff(first.(starts), first.(identities)))
    parent = Dict{Symbol,Symbol}()
    find(n) = (p = get(parent, n, n); p === n ? n : (parent[n] = find(p)))
    is_origin(n) = n in ctx.entries || n in projected
    is_source(n) = n in is_pack || _is_root(ctx, n)
    function agree(names)
        any(is_source, names) && return all(is_source, names) && count(is_origin, names) <= 1
        head = _quantity(ctx, first(names))
        all(names) do n
            q = _quantity(ctx, n)
            q.kernel === head.kernel && map(find, q.dependencies) == map(find, head.dependencies)
        end
    end
    classes = Dict{Symbol,Vector{Symbol}}()
    # A named tuple that holds a copy is a value of its own where the text writes a field of it, at any depth: with one
    # quantity for both, the next copy would not give that field its value again.
    taken, whole = Set(first.(copies)), _wholes(ctx)
    while true
        count = length(separate)
        for n in collect(separate)
            while haskey(whole, n)
                n = whole[n]
                n in taken && push!(separate, n)
            end
        end
        for (n, from) in Iterators.flatten((copies, starts))
            from in separate && push!(separate, n)
        end
        # What is packed from written fields is a value of its own, also where the named tuple itself was given a value.
        for (name, pack) in packs
            (pack in separate || any(in(separate), _quantity(ctx, name).dependencies)) && push!(separate, name)
        end
        empty!(parent)
        for (a, b) in Iterators.flatten((copies, identities, packs))
            a in separate || b in separate || (parent[find(a)] = find(b))
        end
        empty!(classes)
        for q in ctx.quantities
            push!(get!(Vector{Symbol}, classes, find(q.name)), q.name)
        end
        for names in values(classes)
            length(names) == 1 || agree(names) || union!(separate, names)
        end
        length(separate) == count && break
    end
    keep = Dict{Symbol,Symbol}()
    for names in values(classes)
        i = findfirst(is_origin, names)
        for n in names
            keep[n] = names[something(i, 1)]
        end
    end
    kept(n) = get(keep, n, n)
    all(kept(q.name) === q.name for q in ctx.quantities) && return bodies, identity
    quantities = [Quantity(q.name, map(kept, q.dependencies), q.kernel) for q in ctx.quantities if kept(q.name) === q.name]
    append!(empty!(ctx.quantities), quantities)
    empty!(ctx.index)
    for (i, q) in enumerate(ctx.quantities)
        ctx.index[q.name] = i
    end
    seconds = Dict(n => kept(second) for (n, second) in ctx.seconds if kept(n) === n)
    merge!(empty!(ctx.seconds), seconds)
    MethodInstruction[_rename(kept, body) for body in bodies], kept
end

# ---- A named tuple that is written in parts ------------------------------

# A named tuple can be one value: an input of the caller, a random stream, or the result of a function. A text that
# writes a field of it, `p.n = v`, or draws from it, gives a value to the quantity of that field (`_project!`), and the
# quantity `p` stays as it was. Where the text of a state itself writes a field, `p` is held as a record from the start
# (`_unpack_arguments!`) and no one reads `p`. The write can stand elsewhere: in a method without `!`, in a state that
# another one holds, in the default of an argument. If `p` were read there, the method would return it as it came in,
# and a function that takes `p` whole would not see the write.
#
# So the finished method is asked. `ctx.projections` has every quantity that is a field of a named tuple, whatever text
# the write stands in. Where one of them is written, whoever reads the named tuple whole reads the one that is made of
# its fields as they are (`_pack!`): an instruction, an equation, the caller. An assignment to `p` itself needs
# nothing. It takes the value, and the fields are computed from it again. That does not hold for the results of a kernel
# that names them (`_kernel_results`): a read of one after such an assignment is refused.

# The quantities that are a field of another one, each with that one. The results of a kernel that names them are
# none: there the named tuple is computed from them (`_kernel_bound_equation`).
function _wholes(ctx)
    whole = Dict{Symbol,Symbol}()
    for ((x, _), field) in ctx.projections
        _quantity(ctx, field).dependencies == (x,) && (whole[field] = x)
    end
    whole
end
# The named tuples that a kernel's named results make, of those that the method gives a whole value, each with them.
function _kernel_results(ctx, whole::Dict{Symbol,Symbol}, written)
    results = Dict{Symbol,Vector{Symbol}}()
    for ((x, _), result) in ctx.projections
        x in written && !haskey(whole, result) && push!(get!(Vector{Symbol}, results, x), result)
    end
    results
end
# The named tuples with a field among `writes`, at any depth.
function _partly_written(whole::Dict{Symbol,Symbol}, writes)
    partly = Set{Symbol}()
    for n in writes
        while haskey(whole, n) && whole[n] ∉ partly
            n = whole[n]
            push!(partly, n)
        end
    end
    partly
end

# The bodies in which each named tuple that they write in parts is read as the parts are. `outputs` are the quantities
# in which the caller finds the values of the method's names. A method that writes no part comes back as it is.
function _join_parts!(ctx, bodies, outputs::Dict{Symbol,Any})
    isempty(ctx.projections) && return bodies
    whole, written = _wholes(ctx), Set{Symbol}()
    for body in bodies
        _each_write(n -> push!(written, n), body)
        _each_copy((d, _) -> push!(written, d), body)
    end
    partly, results = _partly_written(whole, written), _kernel_results(ctx, whole, written)
    isempty(partly) && isempty(results) && return bodies
    # What is no named tuple stays as it is, and a read of it after the write is refused.
    # Nor is a value made whole again of which the build knows no fields but by the example of an input that shares its
    # name: a field that the example lacks would be gone. Its fields are read one by one as before.
    others, fields = Dict{Symbol,String}(), Set{Symbol}()
    # What holds another value comes first: a write into a part of `F.U` is refused as one to a property of `F`.
    depth(n::Symbol) = haskey(whole, n) ? 1 + depth(whole[n]) : 0
    for n in sort!(collect(partly); by=n -> (depth(n), n))
        _zipped(ctx, n) && continue
        T = _no_parts(ctx, n)
        spare = isnothing(T) && _parts_by_spare(ctx, n)
        isnothing(T) && !spare && continue
        # That example does not say what the value is, and Julia says it where it infers the type of what gives the value.
        spare && (T = _made_type(ctx, n))
        known = isconcretetype(T)
        others[n] = known && !(T <: NamedTuple) ? _no_parts_said(ctx, n, T) : _spare_parts_said(ctx, n)
        used = Pair{Symbol,Symbol}[field => slot for ((x, field), slot) in ctx.projections if x === n]
        for (field, slot) in sort!(used)
            writes = slot in written || slot in partly
            alone = !writes || !known || T <: NamedTuple ||
                _has_one_name(ctx, bodies, outputs, n, T, field => slot, whole, written)
            if known && hasfield(T, field)
                alone || throw(ArgumentError(_second_name_said(ctx, n, T, field)))
                push!(fields, slot)
                other = writes ? findfirst(((f, _),) -> f !== field && _fields_share(T, field, f), used) : nothing
                isnothing(other) || throw(ArgumentError(_shared_fields_said(ctx, n, T, field, first(used[other]))))
            elseif writes
                # What is written to a property that Julia computes, or into a part of one, does not reach the fields.
                copied = _copy_advised(T, field)
                throw(ArgumentError(!known ? _unknown_written_said(ctx, n, field) : _no_field_said(ctx, n, T, field) *
                    (alone ? "" : ". Another name can have this value too, so " * (isnothing(copied) ?
                        "let a function of your own make the new one, as in `F = changed(F)`" :
                        "do it with a copy, as in `q = $copied(F)`"))))
            end
        end
    end
    setdiff!(partly, keys(others))
    joined = Dict{Symbol,Symbol}()
    join(n::Symbol) = n in partly ? get!(() -> _joined!(ctx, n), joined, n) : n
    # The equation of a field says what it has before anything writes it: what the named tuple came in with.
    for i in eachindex(ctx.quantities)
        q = ctx.quantities[i]
        isnothing(q.kernel) || haskey(whole, q.name) || !any(in(partly), q.dependencies) ||
            (ctx.quantities[i] = Quantity(q.name, map(join, q.dependencies), q.kernel))
    end
    for (n, x) in outputs
        x isa Symbol && (outputs[n] = join(x))
    end
    for n in partly
        # A part of an input can be asked for too, as `pack_rng`. A name of the build's own, as `#update!_12_name`, is no
        # output.
        haskey(outputs, n) || startswith(String(n), '#') || (outputs[n] = join(n))
    end
    reads = MethodInstruction[_joining(ctx, join, body) for body in bodies]
    isempty(joined) && (reads = bodies)
    isempty(others) && isempty(results) || _walk_gaps!(_GapWalk(ctx, whole, others, fields, results), reads, outputs)
    reads
end
# One quantity with the fields of `x` as they are. `x` itself, where nothing says what fields it has: a source that has
# types alone knows none of a value which the method computes, and one with examples refuses such a method
# (`_resolve_layouts!`).
_joined!(ctx, x::Symbol) = _pack!(ctx, _parts_within!(ctx, _parts!(ctx, x)))
# An entry or a field that is a tuple with parts of its own (`_zip_parts!`) is the tuple of these.
Base.@nospecializeinfer function _parts_within!(ctx, @nospecialize(x))
    x isa Symbol && return _zipped(ctx, x) ? _parts_within!(ctx, _zip_parts!(ctx, x)) : x
    x isa Union{Tuple,NamedTuple} || return x
    parts = Tuple(Any[_parts_within!(ctx, getfield(x, i)) for i in 1:nfields(x)])
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(parts) : parts
end
# The type of a value whose fields are written and that is no named tuple, as a `struct` that a function returned, or
# `nothing`. This is asked when the bodies are built, so every equation that can give an example of `x` is there.
function _no_parts(ctx, x::Symbol)
    isnothing(_whole_type(ctx, x)) && !isnothing(ctx.layouts) || return nothing
    found = _layout_found(ctx, x; again=true, spare=false)
    isnothing(found) && return nothing
    T = typeof(something(found))
    T <: NamedTuple && return (ctx.types[x] = T; nothing)
    T
end
# The lines of the method as the rules of the values that they give (`_layout_rule!`), and the copies of fields that need none.
function _lines_built(ctx, bodies)
    isnothing(ctx.layouts) && return _LayoutRule[]
    lines = copy(ctx.layouts.rules)
    ends = Set{Any}((line.inputs, line.outputs) for line in lines)
    foreach(body -> _each_copy((d, n) -> ((n,), (d,)) in ends || push!(lines, _LayoutRule((n,), (d,), only)), body), bodies)
    lines
end
# The names that the method reads, by itself or through equations, those that it writes, and its outputs. One of the build's
# own, as the copy that a call makes for an argument, counts only where something reads it.
function _names_used(ctx, bodies, written, outputs)
    own(n) = startswith(String(n), '#')
    pending = Symbol[n for n in values(outputs) if n isa Symbol && !own(n)]
    foreach(body -> _joining(ctx, n -> (push!(pending, n); n), body), bodies)
    union!(_with_equations(ctx, pending), filter(!own, written))
end
# The names of `pending`, and all that their equations read.
function _with_equations(ctx, pending::Vector{Symbol})
    seen = Set{Symbol}()
    while !isempty(pending)
        n = pop!(pending)
        n in seen && continue
        push!(seen, n)
        _declared(ctx, n) && append!(pending, _quantity(ctx, n).dependencies)
    end
    seen
end
# The names that a finished method needs a shape for: each that a line of it reads or writes, its outputs, and what the
# equations of those read.
function _names_needed(ctx, bodies, outputs)
    named = Symbol[outputs...]
    for body in bodies
        _joining(ctx, n -> (push!(named, n); n), body)
        _each_test(n -> push!(named, n), body)
        _each_write(n -> push!(named, n), body)
        _each_copy((d, _) -> push!(named, d), body)
    end
    _with_equations(ctx, named)
end
# Whether `x`, a `T` that is no named tuple and of which the method writes a field, has one name in the method. `place` is the
# name of that field and its quantity. In Julia `q = F` and the `a` of `(; a=F)` are the factor `F`, and in the build each is
# a copy: what is written to one does not reach the other. So one of the `lines` that computes from `x`, by whatever
# function, a value that can hold a `T` refuses the write, and so does a name for the array of the field or for a view of
# it, as `m = F.factors`. The order of the lines is not asked. `whole` says of what a quantity is a field, and `written`
# which ones the method writes. A method that writes no field of such a value does not come here.
Base.@nospecializeinfer function _has_one_name(ctx, bodies, outputs, x::Symbol, @nospecialize(T), place::Pair, whole, written)
    (field, slot) = place
    lines, names = _lines_built(ctx, bodies), _names_used(ctx, bodies, written, outputs)
    # The value with the named tuples around it, and what is read of it: these stand for one place.
    around = Symbol[x]
    while haskey(whole, last(around))
        push!(around, whole[last(around)])
    end
    parts = Symbol[part for ((of, f), part) in ctx.projections if of === x && (part === slot || !hasfield(T, f))]
    # A field of what stands around `x` is that place too, for a line that reads it from there. A line that gives one field
    # another one's value, as `n = (; n..., b=n.a)`, makes a second name.
    inside(y, n) = haskey(whole, y) && (whole[y] === n || inside(whole[y], n))
    same(y, n) = y in around || y in parts || inside(y, n)
    hands_on(n) = any(lines) do line
        n in line.inputs && any(line.outputs) do y
            y in names && !same(y, n) && !_makes_new(ctx, line, y, field) &&
                (_can_have(_made_type(ctx, y), T) || n in _arrays_from(ctx, line, y))
        end
    end
    !any(hands_on, around) && !any(hands_on, parts) && all(n -> _has_itself(ctx, lines, n, field, whole, written), around)
end
_lines_reading(lines, n::Symbol) = count(line -> n in line.inputs && !_goes_back(line.infer), lines)
# Whether each line that gives `x` makes a new value, as far as a write to `field` asks, or is given no array that the value
# could hold. An input that no line gives has its own. A name that the build made on the way, as for `cholesky(A)` in
# `(; F=cholesky(A))`, hands on what it holds where one line alone reads it.
function _has_itself(ctx, lines, x::Symbol, field::Symbol, whole, written)
    given = [line for line in lines if x in line.outputs && !_goes_back(line.infer) && line.inputs != (get(whole, x, nothing),)]
    isempty(given) && return haskey(whole, x) || x ∉ written
    all(given) do line
        _makes_new(ctx, line, x, field) && return true
        from = Symbol[n for n in line.inputs if !_holds_no_array(_made_type(ctx, n))]
        isempty(from) || line.infer === only && startswith(String(only(from)), '#') && _lines_reading(lines, only(from)) == 1 &&
            _has_itself(ctx, lines, only(from), field, whole, written)
    end
end
# Whether a write to `field` of the `copy` of a `T` leaves the value as it is. The `copy` of a list, a table or a `struct` of
# the author's can hold what the value held, as that of `[F, G]` holds `F`. That of a named tuple is the build's own and
# copies each field. That of a factorization copies its arrays, but for `piv` of a pivoted Cholesky factor, from which `p` and
# `P` come, and those of a sparse LU factor, which is no type of `LinearAlgebra` and can be the `parent` of one.
Base.@nospecializeinfer function _copied_apart(@nospecialize(T), field::Symbol)
    isconcretetype(T) || return false
    T <: NamedTuple && return all(t -> isbitstype(t) || _copied_apart(t, field), fieldtypes(T))
    T <: LinearAlgebra.CholeskyPivoted && return field ∉ (:piv, :p, :P)
    T <: LinearAlgebra.Factorization && return parentmodule(T) === LinearAlgebra && !hasfield(T, :parent)
    T <: AbstractArray && isbitstype(eltype(T))
end
# What gives an author a `T` whose `field` is its own. Julia has no `copy` for some, as an SVD, and that of others is of
# another type, as a `Matrix` for `A'`. It is `nothing` for a factorization of another package: that of a sparse matrix has
# memory of C, which `deepcopy` does not copy either.
Base.@nospecializeinfer function _copy_advised(@nospecialize(T), field::Symbol)
    T <: LinearAlgebra.Factorization && parentmodule(T) !== LinearAlgebra && return nothing
    _copied_apart(T, field) && Base.promote_op(copy, T) === T ? "copy" : "deepcopy"
end
# Whether `line` gives `y` a value of which a write to `field` reaches no other one: a factor that Julia computes, or a copy.
function _makes_new(ctx, line::_LayoutRule, y::Symbol, field::Symbol)
    infer, apart = line.infer, _copied_apart(_made_type(ctx, y), field)
    (_goes_back(infer) || infer === _copied_deep) && return true
    infer === _copied && return apart
    made = apart ? (LinearAlgebra.cholesky, deepcopy, copy) : (LinearAlgebra.cholesky, deepcopy)
    infer isa _CallLayout && return infer.own isa _CallableLayout && infer.own.callable in made
    infer isa _MathLayout && length(infer.expressions) == length(line.outputs) || return false
    x = infer.expressions[findfirst(==(y), line.outputs)]
    Meta.isexpr(x, :call) && first(x.args) ∉ infer.ports && _function_named(first(x.args), infer.author) in made
end
# The names of which `line` hands on an array to `y`, as `F_factors` in `y = vec(F.factors)` (`_given_places!`).
function _arrays_from(ctx, line::_LayoutRule, y::Symbol)
    infer = line.infer
    given = Any[_HeldPlace(n, _Part(n, _made_type(ctx, n))) for n in line.inputs]
    if infer isa _MathLayout
        k = length(infer.expressions) == length(line.outputs) ? findfirst(==(y), line.outputs) : 1
        value = _with_calls(_typed_text(infer.expressions[k], Dict{Symbol,Any}(zip(infer.ports, given)), infer.author), infer.author)
    elseif infer isa _CallLayout
        own = infer.own isa Union{_EquationLayout,_CallableLayout} ? infer.own : _own_layout(infer.own)
        value = own isa _CallableLayout ? _applied(own.callable, given) : _HeldCall(nothing, nothing, given, Pair{Symbol,Any}[])
    else
        return _holds_no_array(_made_type(ctx, y)) ? Symbol[] : collect(Symbol, line.inputs)
    end
    Symbol[place.said for place in _given_places!(Any[], ctx, value, A -> !_holds_no_array(A))]
end
# The text `x` with each call of a function that is not Julia's own as a call that can hand on what it is given.
function _with_calls(@nospecialize(x), author::Module)
    x isa Expr || return x
    args = Any[_with_calls(a, author) for a in x.args]
    x.head === :call && !_makes_values(first(x.args), author) || return Expr(x.head, args...)
    keywords = Pair{Symbol,Any}[first(a.args) => last(a.args) for a in args[2:end] if Meta.isexpr(a, :kw)]
    _HeldCall(_function_named(first(x.args), author), nothing, filter(a -> !Meta.isexpr(a, :kw), args[2:end]), keywords)
end
Base.@nospecializeinfer function _second_name_said(ctx, x::Symbol, @nospecialize(T), field::Symbol)
    copied = _copy_advised(T, field)
    "the method writes `.$field` of $(_said_name(ctx, x)), a $T, and another name can have the same value: what is written " *
        "would not reach it, as it does in Julia. " *
        # Of the inputs that are no named tuple, only a dense factor has fields that a method can write.
        (T <: _DenseCholesky ? "Write the field under the name that has the value itself, as in `F.$field .= ...`, and " *
            "give an update that value itself, as in `rescale!(F)` and not in `rescale!((; a=F))`. " : "") *
        (isnothing(copied) ? "Let a function of your own make the new value, as in `F = changed(F)`" :
            "For a value of its own, take a copy in a line, `q = $copied(F)`, and then write `q.$field` or call " *
            "`rescale!(q)`")
end
# Whether nothing but the example of an input that shares its name says what `x` is, a value whose fields are written:
# `_no_parts` has asked the equations. Without such an example the end of the build refuses the value.
_parts_by_spare(ctx, x::Symbol) = isnothing(_whole_type(ctx, x)) && !isnothing(ctx.layouts) && !isnothing(_layout_found(ctx, x; again=true))
# The refusals of a read of each.
function _spare_parts_said(ctx, x::Symbol)
    name, whose = _said_name(ctx, x), _lender_said(ctx, first(ctx.layouts.told[x]))
    "the method writes a field of $name, and $name is read whole after that or returned. The build does not know which " *
        "fields $name has: no line of the text says them, and the example of $whose is that of another value " *
        "with the same name. $(_name_or_hint_said(x))"
end
# The type of `x`, a value of which nothing but the example of an input with its name says anything (`_parts_by_spare`), as
# Julia infers it from the lines that give it. It is `Any` where Julia infers none or the build cannot ask it, as for a
# function that is written in the call, and no concrete type where two lines give two. A field that the value has by this type has storage of its own, and any other property is computed.
# `held` has the values that are being asked for, each with its type so far, and `again` those of them that a line reads: a
# round can make `x` from the `x` of the round before. Such a value is asked for again until its type stays.
function _made_type(ctx, x::Symbol, held::Dict{Symbol,Any}=Dict{Symbol,Any}(), again::Set{Symbol}=Set{Symbol}())
    found = _layout_found(ctx, x; again=true, spare=false)
    isnothing(found) || return typeof(something(found))
    haskey(held, x) && (push!(again, x); return held[x])
    of = findfirst(==(x), ctx.projections)
    if !isnothing(of)
        T = _made_type(ctx, first(of), held, again)
        T === Union{} && return T
        return isconcretetype(T) && hasfield(T, last(of)) ? fieldtype(T, last(of)) : Any
    end
    # The rule from a copy back to what is copied gives nothing.
    lines = [rule for rule in ctx.layouts.rules if x in rule.outputs && !_goes_back(rule.infer)]
    given() = Union{Any[_given_type(ctx, rule, x, held, again) for rule in lines]...}
    held[x] = Union{}
    T = given()
    while x in again && isconcretetype(T) && T !== held[x]
        held[x] = T
        T = given()
    end
    delete!(held, x)
    delete!(again, x)
    T === Union{} && isempty(held) ? Any : T
end
# The type that the equation or the copy `rule` gives its output `x`. It is `Union{}` while that of an input is.
function _given_type(ctx, rule::_LayoutRule, x::Symbol, held::Dict{Symbol,Any}, again::Set{Symbol})
    types = Any[_made_type(ctx, n, held, again) for n in rule.inputs]
    any(==(Union{}), types) ? Union{} : _type_given(ctx, rule, x, types)
end
# The same from the types of the inputs.
function _type_given(ctx, rule::_LayoutRule, x::Symbol, types::Vector{Any})
    infer, k = rule.infer, findfirst(==(x), rule.outputs)
    _gives_same(infer) && return only(types)
    if infer isa _MathLayout
        several = length(infer.expressions) == length(rule.outputs)
        T = _type_held(ctx, _typed_text(infer.expressions[several ? k : 1], Dict{Symbol,Any}(zip(infer.ports, types)), infer.author))
        T === Any && length(infer.expressions) == 1 && (T = _equation_type(ctx, rule, types))
        several && return T
    else
        infer isa _CallLayout || return Any
        own = infer.own isa Union{_EquationLayout,_CallableLayout} ? infer.own : _own_layout(infer.own)
        own isa _CallableLayout || return Any
        T = _inferred(own.callable, types)
    end
    length(rule.outputs) == 1 && return T
    T <: Tuple && isconcretetype(T) && fieldcount(T) == length(rule.outputs) ? fieldtype(T, k) : Any
end
# The type that Julia infers for the function of the equation `rule`, as for a `let` or a `do` block, of which `_type_held`
# knows none.
function _equation_type(ctx, rule::_LayoutRule, types::Vector{Any})
    for (spec, rules) in ctx.build.computed
        any(r -> r.infer === rule.infer, rules) || continue
        recipes = ReactiveKernels.kernel_graph(spec).recipes
        length(recipes) == 1 || return Any
        recipe, of = only(recipes), Dict{Symbol,Any}(zip(rule.infer.ports, types))
        all(v -> haskey(of, v.name), recipe.inputs) || return Any
        return _inferred(recipe.op, Any[of[v.name] for v in recipe.inputs])
    end
    Any
end
# The expression `x` of an equation with the type of each value in the place of its name, as `_type_held` reads it.
function _typed_text(@nospecialize(x), types::Dict{Symbol,Any}, author::Module)
    x isa Symbol && haskey(types, x) && return types[x] isa _HeldPlace ? types[x] : Expr(:kr_new, types[x])
    x isa Symbol && return GlobalRef(author, x)
    x isa Expr || return x
    typed(@nospecialize(a)) = _typed_text(a, types, author)
    head, args = x.head, x.args
    head === :kw && return Expr(:kw, first(args), typed(last(args)))
    head === :block && (lines = filter(a -> !(a isa LineNumberNode), args); length(lines) == 1 && return typed(only(lines)))
    if head === :call && Meta.isexpr(get(args, 2, nothing), :parameters)
        return typed(Expr(:call, first(args), args[3:end]..., args[2].args...))
    elseif head === :call && first(args) isa Symbol && startswith(String(first(args)), '.') && Base.isoperator(first(args))
        # `2 .* A` is a call of `.*`, and `f.(A)` is none.
        return Expr(:., GlobalRef(author, Symbol(String(first(args))[2:end])), Expr(:tuple, Any[typed(a) for a in args[2:end]]...))
    elseif head === :. && first(args) isa Symbol && last(args) isa QuoteNode && !haskey(types, first(args)) &&
            isdefined(author, first(args)) && getglobal(author, first(args)) isa Module
        return GlobalRef(getglobal(author, first(args)), last(args).value)
    end
    Expr(head, Any[typed(a) for a in args]...)
end
# Whether two fields of a `T` that is no named tuple can be one array, by their types: the array of one is in the other, as
# in `H` of a Hessenberg factor, which holds its `factors`. Two arrays of one type are taken for two, as in a named tuple.
Base.@nospecializeinfer _fields_share(@nospecialize(T), a::Symbol, b::Symbol) = !(T <: NamedTuple) && hasfield(T, b) &&
    (_can_wrap(fieldtype(T, a), fieldtype(T, b)) || _can_wrap(fieldtype(T, b), fieldtype(T, a)))
Base.@nospecializeinfer function _can_wrap(@nospecialize(A), @nospecialize(B), seen=Base.IdSet{Any}())
    typeintersect(B, AbstractArray) === Union{} && return false
    isconcretetype(A) || return typeintersect(A, AbstractArray) !== Union{}
    (A <: Union{Array,Number} || A in seen) && return false
    push!(seen, A)
    any(F -> typeintersect(F, B) !== Union{} || _can_wrap(F, B, seen), fieldtypes(A))
end
Base.@nospecializeinfer _shared_fields_said(ctx, x::Symbol, @nospecialize(T), field::Symbol, other::Symbol) =
    "the method writes `.$field` of $(_said_name(ctx, x)) and uses `.$other` of it. $(_said_name(ctx, x)) is a $T, whose two " *
        "fields can share memory, and what is written to one of them would not reach the other. Write and read one of them alone"
# The refusal of a write to a property of a value of which the build does not know what it is.
function _unknown_written_said(ctx, x::Symbol, property::Symbol)
    name, whose = _said_name(ctx, x), _lender_said(ctx, first(ctx.layouts.told[x]))
    "the method writes `.$property` of $name, and the build does not know what $name is: it finds no type for it, and " *
        "the example of $whose is that of another value with the same name. If `$property` is no field of $name, as `U` " *
        "is none of a factor of a matrix, what is written would be lost. Give $name by a call of a function by its name, as " *
        "in `r = f(x)`, for which Julia infers what it returns, or, for a named tuple, tell the build what it is. " *
        "$(_name_or_hint_said(x))"
end
# Whose example a value was given for its name alone (`told`). A name of the state can have one too, from a hint for the
# function that gives it (`_spare_hinted`).
_lender_said(ctx, other::Symbol) = other in ctx.entries ? "the input `$other`" : "`$other` of the state"
Base.@nospecializeinfer _no_parts_said(ctx, x::Symbol, @nospecialize(T)) =
    "the method writes a field of $(_said_name(ctx, x)), and $(_said_name(ctx, x)) is read whole after that or returned, " *
        "or a property that is no field of it is read. It is a $T, and only a named tuple is made of its fields again. " *
        "Give the new value a name of its own"
# The refusal of a write to a property that is no field, as `F.U .= v` for a Cholesky factor, or into a part of one, as
# `F.U.data .= v`. Julia writes the matrix that `F.U` is a view of. The build has a quantity of its own for `F.U`, and no
# field of `F` would have what was written. The words give no path to `F`: in a named tuple `pack` it is `pack_F` here and
# `pack.F` in the text.
Base.@nospecializeinfer _no_field_said(ctx, x::Symbol, @nospecialize(T), property::Symbol) =
    "the method writes `.$property` of $(_said_name(ctx, x)), which is no field. $(_said_name(ctx, x)) is a $T with the " *
        "fields $(fieldnames(T)). What it computes from them is made anew for each read, so what is written to it would " *
        "not reach them. Write the fields themselves, and read them after it"
# In the place of an output that a method cannot give (`_output_slot`).
struct _NoOutput
    words::String
end
# The quantity in which the caller finds the output `n`.
_output_slot(slots::Dict{Symbol,Any}, n::Symbol) = (slot = get(slots, n, n); slot isa _NoOutput ? throw(ArgumentError(slot.words)) : slot)

# `x` with `r(n)` in place of each name `n` that it reads, and with every name that it writes.
function _joining(ctx, r, x::Materialize)
    # A quantity without an equation has its value already.
    _declared(ctx, x.quantity) && !isnothing(_quantity(ctx, x.quantity).kernel) ? Materialize(r(x.quantity)) : x
end
_joining(ctx, r, x::Assign) = Assign(x.destination, r(x.source))
_joining(ctx, r, x::Transition) = Transition(x.outputs, x.kernel, map(r, x.inputs))
_joining(ctx, r, x::Publish) = Publish(x.destinations, map(r, x.sources))
function _joining(ctx, r, x::CopyFields)
    sources = map(r, x.sources)
    made = Symbol[to for (n, to) in zip(x.sources, sources) if n !== to]
    isempty(made) ? x : Sequence(Materialize.(unique!(made))..., CopyFields(x.destinations, sources))
end
_joining(ctx, r, x::Union{Supply,SetValue}) = x
_joining(ctx, r, x::Sequence) = Sequence(MethodInstruction[_joining(ctx, r, i) for i in x.instructions])
_joining(ctx, r, x::Choose) = Choose(x.condition, _joining(ctx, r, x.yes), _joining(ctx, r, x.no))
_joining(ctx, r, x::Repeat) = Repeat(x.count, _joining(ctx, r, x.body), x.index)
_joining(ctx, r, x::While) = While(x.condition, _joining(ctx, r, x.body), isnothing(x.test) ? nothing : _joining(ctx, r, x.test))
# The conditions and the numbers of rounds in `x`, which `_joining` leaves alone.
_each_test(f, ::MethodInstruction) = nothing
_each_test(f, x::Sequence) = foreach(i -> _each_test(f, i), x.instructions)
_each_test(f, x::Choose) = (f(x.condition); _each_test(f, x.yes); _each_test(f, x.no))
_each_test(f, x::Repeat) = (f(x.count); _each_test(f, x.body))
_each_test(f, x::While) = (f(x.condition); _each_test(f, x.body); isnothing(x.test) || _each_test(f, x.test))

# ---- Evaluate a field before the copy that will need it ------------------

# A copy leaves a field that is not current to be computed later, from the
# copied sources. If the original computes it anyway, or every path reads one
# of the two while its value still holds, compute it before the copy, so that
# both have it. `_before_copies` inserts exactly those reads.
struct _Demands
    graph::MethodGraph
    fixed::Set{Symbol}                    # equations that a value can replace
    behind::Dict{Symbol,Set{Symbol}}      # what a read of a stale field evaluates
    after::Dict{Symbol,Set{Symbol}}       # what a write makes stale
end
function _demanded(d::_Demands, n)
    get!(d.behind, n) do
        q = d.graph.quantities[d.graph.index[n]]
        out = Set{Symbol}((n,))
        isnothing(q.kernel) || n in d.fixed || foreach(m -> union!(out, _demanded(d, m)), q.dependencies)
        out
    end
end
_stale_after(d::_Demands, n) = get!(() -> Set{Symbol}(invalidated_by(d.graph, n)), d.after, n)

# `true`: every path has read one of `held`. `false`: some path has lost them.
# Otherwise: the names that still hold the value on every path without a read.
const _Held = Union{Bool,Set{Symbol}}
_reads(d, held, names) = any(n -> !isdisjoint(_demanded(d, n), held), names)
function _after_writes(d, held, names)
    left = Set{Symbol}(h for h in held if h ∉ names && !any(n -> h in _stale_after(d, n), names))
    isempty(left) ? false : left
end
_meet(a::_Held, b::_Held) = a === false || b === false ? false : a === true ? b : b === true ? a :
    (both = intersect(a, b); isempty(both) ? false : both)
_step(d, x::Materialize, held) = _reads(d, held, (x.quantity,)) ? true : held
_step(d, x::Assign, held) = _reads(d, held, (x.source,)) ? true : _after_writes(d, held, (x.destination,))
_step(d, x::Supply, held) = held
_step(d, x::SetValue, held) = _after_writes(d, held, (x.destination,))
_step(d, x::Transition, held) = _reads(d, held, x.inputs) ? true : _after_writes(d, held, x.outputs)
_step(d, x::Publish, held) = _reads(d, held, x.sources) ? true : _after_writes(d, held, x.destinations)
function _step(d, x::CopyFields, held)
    forced = [n for (m, n) in zip(x.destinations, x.sources) if isnothing(d.graph.quantities[d.graph.index[m]].kernel)]
    _reads(d, held, forced) && return true
    left = _after_writes(d, held, x.destinations)
    gained = Set{Symbol}(m for (m, n) in zip(x.destinations, x.sources) if n in held)
    isempty(gained) ? left : left === false ? gained : union!(left, gained)
end
function _step(d, x::Sequence, held)
    for i in x.instructions
        held = _step(d, i, held)
        held isa Bool && return held
    end
    held
end
function _step(d, x::Choose, held)
    _reads(d, held, (x.condition,)) && return true
    _meet(_step(d, x.yes, held), _step(d, x.no, held))
end
function _step(d, x::Repeat, held)
    _reads(d, held, (x.count,)) && return true
    while true
        start = isnothing(x.index) ? held : _after_writes(d, held, (x.index,))
        next = _meet(held, start === false ? false : _step(d, x.body, start))
        (next isa Bool || next == held) && return next
        held = next
    end
end
function _step(d, x::While, held)
    while true
        tested = isnothing(x.test) ? held : _step(d, x.test, held)
        tested isa Bool && return tested
        _reads(d, tested, (x.condition,)) && return true
        next = _meet(held, _step(d, x.body, tested))
        next isa Bool && return next === true ? tested : false
        next == held && return tested
        held = next
    end
end

# Whether some path reads the copied value while it holds.
_may(d, x::MethodInstruction, held) = _step(d, x, held) === true
function _may(d, x::Sequence, held)
    for i in x.instructions
        _may(d, i, held) && return true
        held = _possible(d, i, held)
        isempty(held) && return false
    end
    false
end
_may(d, x::Choose, held) = _reads(d, held, (x.condition,)) || _may(d, x.yes, held) || _may(d, x.no, held)
_may(d, x::Repeat, held) = _reads(d, held, (x.count,)) || _may(d, x.body, _possible(d, x, held))
function _may(d, x::While, held)
    held = _possible(d, x, held)
    (!isnothing(x.test) && _may(d, x.test, held)) || _reads(d, held, (x.condition,)) || _may(d, x.body, held)
end
# The names that hold the value on some path.
function _possible(d, x::MethodInstruction, held)
    next = _step(d, x, held)
    next === true ? held : next === false ? Set{Symbol}() : next
end
_possible(d, x::Sequence, held) = foldl((h, i) -> isempty(h) ? h : _possible(d, i, h), x.instructions; init=held)
_possible(d, x::Choose, held) = union(_possible(d, x.yes, held), _possible(d, x.no, held))
function _possible(d, x::Union{Repeat,While}, held)
    while true
        next = union(held, _possible(d, x.body, held))
        x isa While && !isnothing(x.test) && union!(next, _possible(d, x.test, next))
        next == held && return held
        held = next
    end
end

# `rest(held)` is what the instructions after `x` do with a value, for `_step`,
# and `later(held)` the same for `_may`.
function _before_copies(d, x::CopyFields, rest, later)
    early = Symbol[]
    for (m, n) in zip(x.destinations, x.sources)
        isnothing(d.graph.quantities[d.graph.index[n]].kernel) && continue
        held = Set{Symbol}((m, n))
        rest(held) === true && later(Set{Symbol}((m,))) && push!(early, n)
    end
    isempty(early) ? x : Sequence(Materialize.(early)..., x)
end
function _before_copies(d, x::Sequence, rest, later)
    out = MethodInstruction[]
    for (i, instruction) in enumerate(x.instructions)
        tail = Sequence(x.instructions[i+1:end])
        push!(out, _before_copies(d, instruction,
            held -> (next = _step(d, tail, held); next isa Bool ? next : rest(next)),
            held -> _may(d, tail, held) || later(_possible(d, tail, held))))
    end
    Sequence(out)
end
_before_copies(d, x::Choose, rest, later) =
    Choose(x.condition, _before_copies(d, x.yes, rest, later), _before_copies(d, x.no, rest, later))
# After one iteration comes another, or what follows the loop.
function _around(d, x, rest, later)
    again(held) = (next = _step(d, x, held); next isa Bool ? next : rest(next))
    again, held -> _may(d, x, held) || later(_possible(d, x, held))
end
function _before_copies(d, x::Repeat, rest, later)
    _copies_records(x) || return x
    Repeat(x.count, _before_copies(d, x.body, _around(d, x, rest, later)...), x.index)
end
function _before_copies(d, x::While, rest, later)
    _copies_records(x) || return x
    again, after = _around(d, x, rest, later)
    body = _before_copies(d, x.body, again, after)
    isnothing(x.test) && return While(x.condition, body)
    tested(held) = _reads(d, held, (x.condition,)) ? true :
        (next = _step(d, x.body, held); _meet(rest(held) , next isa Bool ? next : again(next)))
    test = _before_copies(d, x.test, tested,
        held -> _reads(d, held, (x.condition,)) || later(held) || _may(d, x.body, held) || after(_possible(d, x.body, held)))
    While(x.condition, body, test)
end
_before_copies(d, x::MethodInstruction, rest, later) = x

# A field that the caller supplies or an update writes may hold that value
# without its equation. So may the field of a copy.
function _Demands(method::MethodSpec, inputs)
    fixed = Set{Symbol}(inputs)
    _each_write(n -> push!(fixed, n), method.body)
    copies = Pair{Symbol,Symbol}[]
    _each_copy((d, n) -> push!(copies, d => n), method.body)
    count = 0
    while count != length(fixed)
        count = length(fixed)
        foreach(((d, n),) -> n in fixed && push!(fixed, d), copies)
    end
    _Demands(method.graph, fixed, Dict{Symbol,Set{Symbol}}(), Dict{Symbol,Set{Symbol}}())
end

function _before_copies(method::MethodSpec, inputs, outputs)
    _copies_records(method.body) || return method
    graph = method.graph
    d = _Demands(method, inputs)
    body = _before_copies(d, method.body, held -> _reads(d, held, outputs), held -> _reads(d, held, outputs))
    MethodSpec(graph, body)
end

# ---- Choose between two producers of a field -----------------------------

# A read of a stale field evaluates the joint result by default, because its
# other parts come with it. If a path from here overwrites the inputs before
# any of those parts is read, as at a trial position of an implicit solver,
# the field alone is enough: take it from its second producer.
function _choose_producers(method::MethodSpec, inputs, outputs)
    graph = method.graph
    isempty(graph.seconds) && return method
    d = _Demands(method, inputs)
    fields = map(sort!(collect(graph.seconds); by=p -> graph.index[first(p)])) do (n, second)
        joint = only(dependencies(graph, n))
        parts = Set{Symbol}(graph.quantities[i].name for i in graph.dependents[graph.index[joint]])
        (; n, joint, second, parts=delete!(parts, n))
    end
    filter!(f -> f.n ∉ d.fixed, fields)
    # What to supply before `x`, which continues with `rest`.
    function supplies(x, names, rest)
        MethodInstruction[Supply(f.n, f.joint, f.second) for f in fields
            if any(n -> f.n in _demanded(d, n), names) &&
                (next = _step(d, x, copy(f.parts)); next isa Set ? rest(next) : next) === false]
    end
    # Unlike a copy, a value that is still held at the end is not lost.
    finish(held) = _reads(d, held, outputs) ? true : held
    body = _supply(d, method.body, finish, supplies)
    MethodSpec(graph, body)
end
_then(d, x, rest) = held -> (next = _step(d, x, held); next isa Bool ? next : rest(next))
_read_names(x::Materialize) = (x.quantity,)
_read_names(x::Assign) = (x.source,)
_read_names(x::Transition) = x.inputs
_read_names(x::Publish) = x.sources
_read_names(x::Choose) = (x.condition,)
_read_names(x::Repeat) = (x.count,)
_read_names(::MethodInstruction) = ()
function _supply(d, x::MethodInstruction, rest, supplies)
    before = supplies(x, _read_names(x), rest)
    isempty(before) ? x : Sequence(before..., x)
end
function _supply(d, x::Sequence, rest, supplies)
    Sequence(MethodInstruction[_supply(d, step, _then(d, Sequence(x.instructions[i+1:end]), rest), supplies)
        for (i, step) in enumerate(x.instructions)])
end
function _supply(d, x::Choose, rest, supplies)
    before = supplies(x, _read_names(x), rest)
    choice = Choose(x.condition, _supply(d, x.yes, rest, supplies), _supply(d, x.no, rest, supplies))
    isempty(before) ? choice : Sequence(before..., choice)
end
function _supply(d, x::Repeat, rest, supplies)
    before = supplies(x, _read_names(x), rest)
    loop = Repeat(x.count, _supply(d, x.body, _then(d, x, rest), supplies), x.index)
    isempty(before) ? loop : Sequence(before..., loop)
end
function _supply(d, x::While, rest, supplies)
    again = _then(d, x, rest)
    leave_or_run = Choose(x.condition, x.body, Sequence())
    # After the condition: out of the loop, or the body and then the loop again.
    decided(held) = _reads(d, held, (x.condition,)) ? true :
        (next = _step(d, x.body, held); _meet(rest(held), next isa Bool ? next : again(next)))
    before = supplies(leave_or_run, (x.condition,), rest)
    test = isnothing(x.test) ? Sequence() : _supply(d, x.test, decided, supplies)
    isempty(before) || (test = Sequence(test, before...))
    While(x.condition, _supply(d, x.body, again, supplies), isnothing(x.test) && isempty(before) ? nothing : test)
end
