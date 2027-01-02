# A bank: a fixed number of values of one shape, addressed by an index that
# the update computes.
#
#     pending = Vector{typeof(b)}(undef, max_depth)    # one entry per level
#     pending[level + 1] = b
#     a = pending[level + 1]
#
# The index is an expression for one entry, counted from one.
# `b` can be a number, an array or a named tuple of those. Every field of the
# entries is one array with the entry index as its first axis, so an entry of
# vectors is a row of a matrix. The number of entries is fixed when the method
# is built: it is the value of `max_depth` in the example inputs. It can also
# be an integer, or a power of an entry value, as in `2^max_depth`. No other
# number is a length (`_check_bank_lengths`).
struct _KernelBank
    slots::Any      # the array of each field, in the shape of an entry
    like::Any       # the fields of the entry it was declared with
    capacity::Any   # the number of entries: a quantity, an integer or a `_BankPower`
end
# `base^exponent` entries, for an entry value `exponent`.
struct _BankPower
    base::Int
    exponent::Symbol
end

# Keep the length expression with the rule. The checked entry at the end
# of a chain of copies is available once the whole method has been built.
struct _BankLayout <: Function
    capacity::Union{Integer,Symbol,_BankPower}
    name::Symbol
    source::Any
    field::Symbol
end
(rule::_BankLayout)(args) = _bank_shape(rule, args, nothing)
function _bank_shape(rule::_BankLayout, args, origin)
    capacity, x = rule.capacity, args[1]
    n = capacity isa Symbol ? args[2] : capacity isa _BankPower ? capacity.base^args[2] : capacity
    n isa Integer || throw(ArgumentError("the number of entries of the bank $(rule.name) must be an integer"))
    n = max(Int(n), 1)
    x isa AbstractArray || x isa Number && isbits(x) || throw(ArgumentError(
        "an entry of the bank $(rule.name) must hold numbers and arrays; $(_said_bare(rule.source, rule.field)) is a $(typeof(x))"))
    T = x isa AbstractArray ? eltype(typeof(x)) : typeof(x)
    isnothing(origin) && return zeros(T, n, size(x)...)
    extent = capacity isa Integer ? n : origin()
    capacity isa _BankPower && (extent = _axis_calculation(:^, capacity.base, extent))
    count = extent isa Int ? max(1, extent) : _axis_calculation(:max, 1, extent)
    _shape_array(T, (_NamedExtent(n, count), axes(x)...))
end
# The number of entries as a refusal says it.
_capacity_said(ctx, n::Symbol) = _said_bare(ctx, n)
_capacity_said(ctx, n::_BankPower) = "$(n.base)^$(_said_bare(ctx, n.exponent))"
_capacity_said(ctx, n) = string(n)
# An entry in an expression, `2 .* rows[i]`: the bank has no array of its own.
_kernel_slots(::_KernelBank) = _kernel_nested_entry("an entry of a bank")

_kernel_is_bank(s, name::Symbol) = _kernel_ref(s, name) isa _KernelBank

function _bind_name!(s, name::Symbol, @nospecialize(value))
    (haskey(s.arguments, name) ? s.arguments : s.records)[name] = value
end

# ---- The length of a bank -----------------------------------------------------

# A bank has as many entries as its length counts at the example, so a length
# is a number that every run has as the example has it. The build looks for the
# end of the name in the declaration: it goes back through every instruction
# and every equation that gives the name a value, over copies and fields, to an
# integer of the text or to an entry, or a field of one, that no instruction
# writes. A name with another end, or with two that differ, is no length. This
# says which numbers are taken and not which are refused, so a new way to
# compute one is refused too.
#
# An end is a tuple: `(4,)` for an integer, and `(:sizes, 2)` for the second
# field of the entry `sizes`, whether the text reads it by its name or by its
# place. It is `nothing` for a number that is no length, and `missing` where a
# name leads back to itself and nowhere else.
struct _LengthTrace{S}
    source::S
    entries::Set{Symbol}
    writes::Dict{Symbol,Vector{Any}}   # what `_number_writes!` notes of each quantity
    way::Vector{Symbol}                # every quantity that a trace went through, in the order it met them
end
_LengthTrace(source, entries, writes) = _LengthTrace(source, entries, writes, Symbol[])
# A declaration by a name: the bank, the quantity of its length, and the text. `slots` are the quantities of its
# entries, and `base` is that of a power of the number, or 0.
struct _BankLength
    bank::Symbol
    counted::Symbol
    written::Expr
    slots::Vector{Symbol}
    base::Int
end
# Result `place` of the `results` that an equation gives.
struct _NumberEquation
    kernel::Any
    inputs::Tuple{Vararg{Symbol}}
    place::Int
    results::Int
end

# What each instruction gives a quantity: the name it copies, an integer, a
# result of an equation, or `nothing` for any other value.
Base.@nospecializeinfer function _number_writes!(writes::Dict{Symbol,Vector{Any}}, @nospecialize(x))
    from!(d::Symbol, @nospecialize(how)) = push!(get!(Vector{Any}, writes, d), how)
    if x isa Sequence
        for i in x.instructions
            _number_writes!(writes, i)
        end
    elseif x isa Assign
        from!(x.destination, x.source)
    elseif x isa Transition
        for (k, o) in enumerate(x.outputs)
            from!(o, _NumberEquation(x.kernel, x.inputs, k, length(x.outputs)))
        end
    elseif x isa Union{Publish,CopyFields}
        for (d, n) in zip(x.destinations, x.sources)
            from!(d, n)
        end
    elseif x isa Supply
        from!(x.quantity, x.second)
    elseif x isa SetValue
        from!(x.destination, x.value isa Int ? x.value : nothing)
    elseif x isa Choose
        _number_writes!(writes, x.yes)
        _number_writes!(writes, x.no)
    elseif x isa Repeat
        isnothing(x.index) || from!(x.index, nothing)
        _number_writes!(writes, x.body)
    elseif x isa While
        isnothing(x.test) || _number_writes!(writes, x.test)
        _number_writes!(writes, x.body)
    end
    writes
end

# Two ends of one name: `===` compares the tuples by what they hold.
_same_end(@nospecialize(a), @nospecialize(b)) = a === missing ? b : b === missing || a === b ? a : nothing

# The end of the value at `path`, the fields read of it, in the quantity `n`.
# `open` has the names on the way here, each followed by the path it was asked
# for: a name is put at its end on the way in and taken off on the way out. It
# is a `Vector{Any}` and no dictionary with values of the type `Tuple`: the
# `delete!` of such a dictionary is compiled with this package and holds a call
# of `convert` on a value of no known type, so another package's `convert`
# method drops it from the package image, and this function with it
# (`test/image_invalidation.jl`).
function _length_end(t::_LengthTrace, n::Symbol, path::Tuple, open::Vector{Any}=Any[])
    for k in 1:2:length(open)
        open[k] === n && return open[k+1] === path ? missing : nothing
    end
    i = get(t.source.index, n, 0)
    derived = i != 0 && !isnothing(t.source.quantities[i].kernel)
    n in t.entries || derived || haskey(t.writes, n) || return nothing
    push!(open, n)
    push!(open, path)
    n in t.way || push!(t.way, n)
    found::Any = n in t.entries ? _entry_end(t.source, n, path) : missing
    if derived
        q = t.source.quantities[i]
        found = _same_end(found, _equation_end(t, _NumberEquation(q.kernel, q.dependencies, 1, 1), path, open))
    end
    for how in get(Vector{Any}, t.writes, n)
        found = _same_end(found, how isa Symbol ? _length_end(t, how, path, open) :
            how isa Int ? (isempty(path) ? (how,) : nothing) :
            how isa _NumberEquation ? _equation_end(t, how, path, open) : nothing)
    end
    pop!(open)
    pop!(open)
    found
end

# The field `path` of the entry `n`, each step by its place.
function _entry_end(s, n::Symbol, path::Tuple)
    value, places = s.layouts.values[n], Int[]
    for field in path
        value isa Union{Tuple,NamedTuple} || return nothing
        k = field isa Int ? field : value isa NamedTuple ? findfirst(==(field), fieldnames(typeof(value))) : nothing
        !isnothing(k) && 1 <= k <= nfields(value) || return nothing
        push!(places, k)
        value = getfield(value, k)
    end
    (n, places...)
end

# The end of the value at `path` in what an equation gives. Its ports and its
# results are told by their places, so there is none where the counts differ.
function _equation_end(t::_LengthTrace, x::_NumberEquation, path::Tuple, open::Vector{Any})
    kernel, place = x.kernel, x.place
    kernel isa PureKernel || return nothing
    part = _part_index(kernel)
    isnothing(part) || return x.results == 1 ? _length_end(t, only(x.inputs), (part, path...), open) : nothing
    spec, want = getfield(kernel, :spec), getfield(kernel, :want)
    spec isa ReactiveKernels.KernelSpec || return nothing
    if want isa Tuple
        # Each quantity takes a result of its own, or one quantity takes them all.
        if x.results == 1
            length(want) > 1 && !isempty(path) && first(path) isa Int || return nothing
            place, path = first(path), Base.tail(path)
        elseif x.results != length(want)
            return nothing
        end
        1 <= place <= length(want) || return nothing
        want = want[place]
    elseif x.results > 1
        # The quantities take the parts of one result.
        path = (place, path...)
    end
    ports, have = getfield(spec, :ports), _julia_names(getfield(kernel, :have))
    want isa Symbol && length(have) == length(x.inputs) || return nothing
    given = Dict{ReactiveKernels.ValueId,Symbol}(
        _field_id(spec, ports[h]) => n for (h, n) in zip(have, x.inputs))
    _value_end(t, spec, given, _field_id(spec, ports[want]), path, open)
end

# The end of one value in the graph of `spec`: an input, or what the source of
# the one recipe that makes it says.
Base.@nospecializeinfer function _value_end(t::_LengthTrace, @nospecialize(spec::ReactiveKernels.KernelSpec),
        given::Dict{ReactiveKernels.ValueId,Symbol}, id::ReactiveKernels.ValueId, path::Tuple, open::Vector{Any})
    haskey(given, id) && return _length_end(t, given[id], path, open)
    made(v) = _field_id(spec, v) == id
    makers = [r for r in getfield(spec, :graph).recipes if any(made, r.outputs)]
    length(makers) == 1 || return nothing
    recipe = only(makers)
    length(recipe.outputs) == 1 || (path = (findfirst(made, recipe.outputs)::Int, path...))
    ids = Dict{Symbol,ReactiveKernels.ValueId}(
        n => _field_id(spec, v) for (n, v) in zip(_recipe_parameters(recipe), recipe.inputs))
    _source_end(recipe.source, path, (n, rest) -> haskey(ids, n) ? _value_end(t, spec, given, ids[n], rest, open) : nothing)
end

# The end of the value at `path` in the expression `x`. `named(n, path)` is
# that of a name. A call computes its value, whatever it calls.
function _source_end(@nospecialize(x), path::Tuple, named::Function)
    x isa GlobalRef && isdefined(x.mod, x.name) && isconst(x.mod, x.name) && (x = getglobal(x.mod, x.name))
    x isa Integer && !(x isa Bool) && return isempty(path) ? (x,) : nothing
    x isa Symbol && return named(x, path)
    x isa Expr || return nothing
    if x.head === :block
        body = filter(y -> !(y isa LineNumberNode), x.args)
        return length(body) == 1 ? _source_end(only(body), path, named) : nothing
    elseif x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        return _source_end(x.args[1], (x.args[2].value, path...), named)
    elseif x.head === :ref && length(x.args) == 2 && x.args[2] isa Int
        return _source_end(x.args[1], (x.args[2], path...), named)
    elseif x.head === :tuple && !isempty(path)
        fields, field, rest = x.args, first(path), Base.tail(path)
        if !isempty(fields) && Meta.isexpr(first(fields), :parameters)
            fields = first(fields).args
            all(y -> Meta.isexpr(y, :kw, 2), fields) || return nothing
            k = field isa Int ? field : findfirst(y -> y.args[1] === field, fields)
            return !isnothing(k) && k <= length(fields) ? _source_end(fields[k].args[2], rest, named) : nothing
        end
        return field isa Int && field <= length(fields) ? _source_end(fields[field], rest, named) : nothing
    end
    nothing
end

# The number at an end, at the example.
function _end_number(s, found::Tuple)
    root = first(found)
    root isa Symbol ? foldl(getfield, Base.tail(found); init=s.layouts.values[root]) : root
end

# The banks of a method whose instructions are `bodies`. The refusal comes when
# they are all built, since a later line of the text may give a length another
# value. The number has to be the one the bank was made with, too. What the
# check found of each length is what the graph keeps of it (`_KeptLength`).
function _check_bank_lengths(s, bodies)
    # A source can serve another build, whose instructions say nothing of these.
    lengths = splice!(s.build.lengths, eachindex(s.build.lengths))
    isnothing(s.layouts) || isempty(lengths) ? _KeptLength[] : _check_bank_lengths(s, bodies, lengths)
end
function _check_bank_lengths(s, bodies, lengths)
    writes = Dict{Symbol,Vector{Any}}()
    for body in bodies
        _number_writes!(writes, body)
    end
    renamed = s.build.renamed
    t = _LengthTrace(s, Set{Symbol}(renamed(n) for n in s.entries), writes)
    kept = _KeptLength[]
    for x in lengths
        empty!(t.way)
        counted = renamed(x.counted)::Symbol
        found = _length_end(t, counted, ())
        if found isa Tuple && _end_number(s, found) == s.layouts.values[x.counted]
            way = Pair{Symbol,Vector{Any}}[n => copy(get(Vector{Any}, writes, n)) for n in t.way]
            push!(kept, _KeptLength(x.bank, x.written, counted, found::Tuple, way, Symbol[renamed(n) for n in x.slots], x.base))
            continue
        end
        n = last(x.written.args)
        throw(ArgumentError(
            "`$(x.bank) = $(x.written)`: the build has no number of entries for this array. The text gives " *
            "`$(Meta.isexpr(n, :call, 3) ? last(n.args) : n)` a value that the build does not know. The length is an " *
            "integer, an input as `max_depth`, or a power of an input as `2^max_depth`. A name can stand for one of " *
            "these if the text gives it no other value, and an input is a length if the text does not assign it. An " *
            "array in the shape of another value starts from that value, as `zero(x)`"))
    end
    kept
end

# A length that comes from an entry can be another number in each call, and the array is made before it, so each run asks
# whether the array has room (`_EntryRoom`). Without that an index past the end stops a run in Julia only where a run
# gets there, and JAX reads and writes the last entry in its place.
function _room_conditions(s, lengths::Vector{_KeptLength})
    out = _EntryRoom[]
    for x in lengths
        # One entry is enough for every power of 1 or 0.
        first(x.found) isa Symbol && (x.base == 0 || x.base > 1) || continue
        value = _end_path(s, x.found)
        for slot in x.slots
            c = _EntryRoom(value, x.base, slot)
            haskey(s.index, slot) && isnothing(s.quantities[s.index[slot]].kernel) && c ∉ out && push!(out, c)
        end
    end
    out
end
# The entry, or the field of one, where a length ends, with the names of the fields.
function _end_path(s, found::Tuple)
    root, places = first(found)::Symbol, Int[Base.tail(found)...]
    value, fields = s.layouts.values[root], Any[]
    for k in places
        push!(fields, value isa NamedTuple ? fieldname(typeof(value), k) : k)
        value = getfield(value, k)
    end
    _EntryPath(root, Tuple(fields), Tuple(places))
end

# ---- An instruction that is attached to a built method --------------------------

# `MethodSpec(graph, body)` over the graph of a built method, and the `between`
# and the `synchronize` of a `QuorumMethod`, put instructions on a graph whose
# build has not seen them. The build followed each declared length through the
# instructions it was given. So an instruction that comes later may write a
# quantity on the way of a length only as those instructions write it: what
# `_number_writes!` notes of the write is `===` to what it noted of one of
# theirs. That holds for the build's own instructions, also inside a body that
# the package has rewritten, and for an instruction made by hand that copies the
# same name, sets the same integer or calls the same kernel on the same inputs.
#
# Every other write of such a quantity is refused, also one that would give it
# the value it has. To take it, the build would have to follow the length again
# through every instruction that was ever attached to the graph, and its answer
# would depend on their order.
#
# A quantity may be taken from its second producer: the graph names that
# producer itself, and it computes what the quantity's own equation gives.
# `_choose_producers` adds such a `Supply` to a body that the build has seen.
function _check_kept_lengths(graph::MethodGraph, @nospecialize(body), kind::Symbol)
    isempty(graph.lengths) && return nothing
    writes = _number_writes!(Dict{Symbol,Vector{Any}}(), body)
    for kept in graph.lengths, (name, seen) in kept.way
        for how in get(Vector{Any}, writes, name)
            _seen_write(seen, how) && continue
            how isa Symbol && get(graph.seconds, name, nothing) === how && continue
            throw(ArgumentError(_kept_length_said(kept, name, seen, how, body, kind)))
        end
    end
    nothing
end
function _seen_write(seen::Vector{Any}, @nospecialize(how))
    for old in seen
        old === how && return true
    end
    false
end

# The first instruction in `x` that itself gives `name` the value `how`, for the words of a refusal.
function _length_writer(@nospecialize(x), name::Symbol, @nospecialize(how))
    inner = x isa Sequence ? x.instructions : x isa Choose ? (x.yes, x.no) :
        x isa While ? (isnothing(x.test) ? (x.body,) : (x.test, x.body)) : nothing
    if isnothing(inner)
        x isa Repeat && x.index === name && isnothing(how) && return x
        x isa Repeat && return _length_writer(x.body, name, how)
        noted = get(Vector{Any}, _number_writes!(Dict{Symbol,Vector{Any}}(), x), name)
        return _seen_write(noted, how) ? x : nothing
    end
    for i in inner
        found = _length_writer(i, name, how)
        isnothing(found) || return found
    end
    nothing
end

# An instruction that writes a quantity, as the text of a method has it (`method_text`). A kernel is not written
# out: the words of a refusal name what the instruction writes and what it reads.
function _instruction_said(@nospecialize(x))
    listed(names) = length(names) == 1 ? string(only(names)) : "(" * join(names, ", ") * ")"
    x isa Assign && return string("copy ", x.destination, " = ", x.source)
    x isa SetValue && return string("set ", x.destination, " = ", repr(x.value))
    x isa Supply && return string("supply ", x.quantity, " = ", x.second)
    x isa Publish && return string("copy ", listed(x.destinations), " = ", listed(x.sources))
    x isa CopyFields && return string("copy fields ", listed(x.destinations), " = ", listed(x.sources))
    x isa Transition && return string("update ", listed(x.outputs), " = kernel(", join(x.inputs, ", "), ")")
    x isa Repeat && return string("repeat ", x.count, " times, ", x.index, " = 1, 2, ...")
    string(nameof(typeof(x)))
end

# The end of a length in words: an integer, an input, or a field of one by its places.
function _end_said(found::Tuple)
    root = first(found)
    root isa Symbol || return "the integer $root"
    said = "the input `$root`"
    for place in Base.tail(found)
        said = "field $place of " * said
    end
    said
end

@noinline function _kept_length_said(kept::_KeptLength, name::Symbol, seen::Vector{Any}, @nospecialize(how),
        @nospecialize(body), kind::Symbol)
    writer = _length_writer(body, name, how)
    instruction = isnothing(writer) ? "an instruction" : "the instruction `$(_instruction_said(writer))`"
    who = kind === :between ? "`QuorumMethod`: the step between rounds (`between`) has $instruction, which" :
        kind === :synchronize ? "`QuorumMethod`: the synchronization (`synchronize`) has $instruction, which" :
        "`MethodSpec`: $instruction"
    declared = "`$(kept.array) = $(kept.written)`"
    counts = name === kept.counted ? "$declared takes its number of entries from `$name`" :
        "$declared takes its number of entries from `$(kept.counted)`, whose value comes from `$name`"
    advice = kind === :synchronize ?
        "A synchronization writes what the chains share after a round, and no array of a chain takes its length " *
        "from that: leave `$name` out of its outputs" :
        "Write the step as a method of the same text and build it together with " *
        (kind === :between ? "the round" : "the method") * ", so that the build follows the length through it as well"
    string(who, " gives `", name, "` a value that the build of the method has not checked. ", counts,
        ". The build followed that number through the instructions it was given, to ", _end_said(kept.found),
        ", and the array has that many entries in every run. An instruction that is attached to the built method ",
        "may write `", name, "` only as those instructions write it", isempty(seen) ? ", and none of them does" : "",
        ". ", advice)
end

# A `between` that is given as a method of another graph than the round's.
@noinline function _other_graph_said(round::MethodGraph, between::MethodGraph)
    ours, theirs = Symbol[q.name for q in round.quantities], Symbol[q.name for q in between.quantities]
    function listed(names)
        shown = join(("`$n`" for n in Iterators.take(names, 4)), ", ")
        length(names) > 4 ? "$shown and $(length(names) - 4) more" : shown
    end
    only_ours, only_theirs = setdiff(ours, theirs), setdiff(theirs, ours)
    differ = isempty(only_ours) && isempty(only_theirs) ?
        "The two graphs have the same $(length(ours)) quantities by name and are two builds: a build checks the " *
        "methods that it is given together, and each build makes a graph of its own" :
        "The graph of the round's method has $(length(ours)) quantities and that of the method given as `between` " *
        "has $(length(theirs))" * (isempty(only_ours) ? "" : "; only the round's has $(listed(only_ours))") *
        (isempty(only_theirs) ? "" : "; only that of `between` has $(listed(only_theirs))")
    "`QuorumMethod`: `between` is a method of another graph than the round's. The step between rounds runs on the " *
        "state of the round, so the two are methods of one graph, built together. $differ. Write the step as a " *
        "method of the same text as the round and build the two together"
end

# ---- Declaration, reads and writes ---------------------------------------------

# The storage for entries like `like`. `capacity` is a quantity or an integer,
# and `written` the right side of the declaration, for a refusal.
Base.@nospecializeinfer function _kernel_bank!(s, name::Symbol, @nospecialize(like), capacity, written::Expr)
    ctx = s.source
    stem = _kernel_ref(s, name)
    if stem isa _KernelBank
        # A method that is called at two places declares its bank at both.
        stem.like == like || throw(ArgumentError("the bank $name is declared twice, with different entries"))
        stem.capacity == capacity || throw(ArgumentError(
            "the bank $name is declared twice, with $(_capacity_said(ctx, stem.capacity)) and with " *
            "$(_capacity_said(ctx, capacity)) entries"))
        return stem
    end
    stem isa Symbol && stem !== :self ||
        throw(ArgumentError("$name already names a record, so it cannot also be a bank"))
    counted = capacity isa _BankPower ? capacity.exponent : capacity
    rows = Symbol[]
    function declare(field::Symbol, slot::Symbol, at::Union{Nothing,Symbol,Int})
        # A field that the build knows, as one that stands for a name of `constants`: its number is stored.
        known = _known_origin(ctx, field)
        field = _known_quantity(s, field)
        isnothing(known) || (_declared(ctx, field) && isnothing(_known_name(ctx, field))) || throw(ArgumentError(
            "an entry of the bank $name holds numbers and arrays; $(_said_bare(ctx, field)) is $(repr(_known_value(ctx, known))), " *
            "fixed when the method is built, so store a named tuple of the values to keep, such as `(; z.position, z.momentum)`"))
        _declared(ctx, field) && _is_root(ctx, field) || throw(ArgumentError(
            "an entry of the bank $name must hold values; $(_said_bare(ctx, field)) is computed from other fields, " *
            "so store a named tuple of the values to keep, such as `(; z.position, z.momentum)`"))
        slot = _source_slot(ctx, isnothing(at) ? _free_slot(ctx, slot) : _field_slot(ctx, slot, at; entry=true))
        if isnothing(ctx.layouts)
            T = get(ctx.types, field, Any)
            T isa Type && isconcretetype(T) && (ctx.types[slot] = T <: AbstractArray ? Array{eltype(T),ndims(T) + 1} : Vector{T})
        else
            sized = capacity isa Symbol ? (field, capacity) : capacity isa _BankPower ? (field, capacity.exponent) : (field,)
            _layout_rule!(_BankLayout(capacity, name, ctx, field), ctx, (slot,), sized)
        end
        isnothing(known) || (ctx.build.kept[slot] = known)
        push!(rows, slot)
        slot
    end
    # Each field has an array of its own, but for a quantity of a state (`state`) that has a name for reading in it: that
    # name names the entry's own quantities, as in a copy of the state (`_clone_record!`).
    arrays, read = Dict{Symbol,Symbol}(), _read_in_copy(ctx, like)
    function slots(@nospecialize(x), path::Symbol, state::Bool=false, at::Union{Nothing,Symbol,Int}=nothing)
        x isa Symbol && return state && x in read ? get!(() -> declare(x, path, at), arrays, x) : declare(x, path, at)
        # A value fixed when the method is built is the same in every entry (`_kernel_bank_transfers!`).
        x isa _Built && return x
        for i in 1:nfields(x)
            getfield(x, i) isa _KernelWhole && throw(ArgumentError(
                "the bank $name is declared like a state that was given its holder whole, in `$(fieldname(typeof(x), i))`, " *
                "and an entry of a bank holds numbers and arrays; declare it like a named tuple of the values to keep, such " *
                "as `(; z.position, z.momentum)`"))
        end
        state = _names_inside(ctx, x) || state && !isnothing(_only_read(ctx, x))
        field(i) = x isa NamedTuple ? fieldname(typeof(x), i) : i
        values = Tuple(Any[slots(getfield(x, i), Symbol(path, :_, field(i)), state, field(i)) for i in 1:nfields(x)])
        x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(values) : values
    end
    bank = _KernelBank(slots(like, stem), like, capacity)
    counted isa Symbol &&
        push!(ctx.build.lengths, _BankLength(name, counted, written, rows, capacity isa _BankPower ? capacity.base : 0))
    # A name of the call's own is gone with the call, and the bank's arrays are still to be given at entry.
    haskey(s.arguments, name) && push!(ctx.build.own_banks, bank)
    _bind_name!(s, name, bank)
end

# `name = Vector{typeof(like)}(undef, capacity)`.
Base.@nospecializeinfer function _kernel_bank_declare!(s, name::Symbol, @nospecialize(like), capacity, written::Expr)
    capacity isa Union{Symbol,Integer,_BankPower} || throw(ArgumentError(
        "the number of entries of the bank $name must be a name, an integer or a power of a name such as `2^n`"))
    _kernel_bank!(s, name, like, capacity, written)
    Sequence()
end

# Whether `value` has the fields of an entry whose arrays are `bank`, in the order of the declaration, with the same value
# where one is fixed when the method is built.
Base.@nospecializeinfer function _entry_fits(@nospecialize(bank), @nospecialize(value))
    bank isa Symbol && value isa Symbol && return true
    bank isa _Built && return bank === value
    (bank isa Union{Symbol,_KernelWhole} || value isa Union{Symbol,_Built,_KernelWhole}) && return false
    nfields(bank) == nfields(value) && (bank isa NamedTuple) == (value isa NamedTuple) || return false
    bank isa NamedTuple && fieldnames(typeof(bank)) != fieldnames(typeof(value)) && return false
    for i in 1:nfields(bank)
        _entry_fits(getfield(bank, i), getfield(value, i)) || return false
    end
    true
end
Base.@nospecializeinfer function _kernel_bank_transfers!(@nospecialize(f), out, name, @nospecialize(bank), @nospecialize(value))
    _entry_fits(bank, value) || throw(ArgumentError("every entry of the bank $name must have the fields it was declared with"))
    if bank isa Symbol
        step = f(bank, value)
        isnothing(step) || push!(out, step)
    elseif !(bank isa _Built)
        # A value fixed when the method is built is the same in every entry.
        for i in 1:nfields(bank)
            _kernel_bank_transfers!(f, out, name, getfield(bank, i), getfield(value, i))
        end
    end
    out
end

function _kernel_bank_of(s, name::Symbol)
    bank = _kernel_ref(s, name)
    bank isa _KernelBank || throw(ArgumentError(
        "$name is not a bank here; declare it first, as in `$name = Vector{typeof(x)}(undef, n)`"))
    bank
end

# `target = name[level]`, or `name[level + 1]` with `origin = 0`. The entry is read where the name keeps it: into the record
# that the name stands for, where that has these fields, and into a new one, where the line gives the name its first value.
# Any other name takes the entry as it takes any other named tuple (`_kernel_store!`), from a record of its own: a name that
# holds one value, or a named tuple with other fields, and one whose value somebody else holds or reads. So does one from
# whose fields the index is computed: the entry is read by a step for each field, and each reads the index.
Base.@nospecializeinfer function _kernel_bank_load!(s, target::Symbol, name::Symbol, level::Symbol, origin::Int)
    bank = _kernel_bank_of(s, name)
    dest = _kernel_there(s, target)
    # A name that held a value of the build takes a quantity again (kernel_known.jl).
    dest = !(dest isa Union{_Built,_Unlike}) ? _kernel_ref(s, target) :
        _holds_record(bank.like) ? _leave_known!(s, target, dest; record=true) : _kernel_target(s, target)
    # The entry would go into the fields of what the caller holds. Any other argument is asked by `_kernel_store!`.
    dest isa NamedTuple && _check_state_argument(s, target, dest)
    # The line gives the name a new value, as `target = (; ...)` does, and writes no field of the one that it had.
    renews(line) = _kernel_second!(s, (_Name(target),), Any[], String[], String[], line)
    if _holds_record(bank.like) && (!_entry_fits(bank.slots, dest) || _moves_index(s.source, dest, level))
        dest === :self && throw(ArgumentError("cannot assign an entry of $name to the state"))
        if !_first_value(s, target, dest)
            entry = _clone_record!(s, _said_anew!(s, _anew_name(s, target), target), bank.like)
            return Sequence(_kernel_bank_read(s, target, name, bank, entry, level, origin),
                renews(_kernel_store!(s, (_Name(target),), (entry,), "", String(target), "$name[...]")))
        end
        dest = _clone_record!(s, dest, bank.like)
        _bind_name!(s, target, dest)
    end
    dest isa Symbol && _own_assigned!(s, target, dest)
    _note_set!(s, target)
    renews(_kernel_bank_read(s, target, name, bank, dest, level, origin))
end
# Whether a line gives `target`, which stands for `dest`, the first value that it has, and nobody else holds or reads one
# there: an argument that the call gave, an input, or a value with one place (`_one_place`).
Base.@nospecializeinfer function _first_value(s, target::Symbol, @nospecialize(dest))
    dest isa Symbol && !_had_value(s, target, dest) || return false
    frame = s.source.build.frame
    !(haskey(frame.told, target) || haskey(frame.ofcall, target) || dest in s.source.entries || _one_place(s, _Name(target), dest))
end
# Whether a line that writes the fields of the record `dest` changes the value of `level`, the index in that line.
Base.@nospecializeinfer _moves_index(ctx, @nospecialize(dest), level::Symbol) =
    _kernel_affected(ctx, level, Set{Symbol}(_record_slots(dest)), _wholes(ctx))
# The steps that read the entry into `dest`, for the line that gives it to `target`.
Base.@nospecializeinfer function _kernel_bank_read(s, target::Symbol, name::Symbol, bank::_KernelBank, @nospecialize(dest),
        level::Symbol, origin::Int)
    ctx = s.source
    # An entry is copied into a record as `copy!` copies one, so its fields are asked what the build knows of them.
    asked, given, read = length(ctx.build.returned), Dict{Symbol,Symbol}(), _read_inside(ctx, dest)
    _kernel_copy_asked(s, dest, bank.slots)
    steps = _kernel_bank_transfers!(MethodInstruction[], name, bank.slots, dest) do from, to
        isnothing(_kernel_copied(s, to, from)) && return nothing
        _first_pair!(ctx, given, to, from, to ∉ read) || return nothing
        _declared(ctx, to) && !_is_root(ctx, to) && throw(ArgumentError(
            "cannot assign an entry of $name to $target: its field $(_said_bare(ctx, to)) is computed from other fields"))
        _source_recipe(ctx, false, _source_slot(ctx, to), _ReadSlice{1}(origin), (from, level))
    end
    _kernel_returned(ctx, asked, Sequence(steps...))
end

# `name[level] = value`.
Base.@nospecializeinfer function _kernel_bank_store!(s, name::Symbol, level::Symbol, origin::Int, @nospecialize(value))
    ctx, given = s.source, Dict{Symbol,Symbol}()
    bank = _kernel_bank_of(s, name)
    Sequence(_kernel_bank_transfers!(MethodInstruction[], name, bank.slots, value) do to, from
        from = _kernel_copied(s, to, from)::Symbol
        _first_pair!(ctx, given, to, from) || return nothing
        _source_recipe(ctx, false, to, _ReplaceSlice{1}(origin), (to, level, from))
    end...)
end

# ---- The three statements, where `_kr_block` meets them ------------------

function _kr_bank_declaration(x)
    Meta.isexpr(x, :call, 3) && x.args[2] === :undef || return nothing
    T = x.args[1]
    Meta.isexpr(T, :curly, 2) && T.args[1] === :Vector || return nothing
    like = T.args[2]
    Meta.isexpr(like, :call, 2) && like.args[1] === :typeof && _is_dotted_name(like.args[2]) || return nothing
    like.args[2], x.args[3]
end

# Only for the bank branch, put back the ends that `_with_its_ends` wrote
# out for ordinary arrays. In `rows[order[end]]` the end belongs to order.
# Leave an index without such a call intact.
function _kr_bank_index(bank, i)
    i isa Expr && i.head ∉ (:quote, :inert) || return i
    if Meta.isexpr(i, :call, 2) && i.args[2] === bank
        i.args[1] === GlobalRef(Base, :firstindex) && return :begin
        i.args[1] === GlobalRef(Base, :lastindex) && return :end
    end
    index = i
    for (j, part) in enumerate(i.args)
        i.head === :ref && j > 1 && break
        written = _kr_bank_index(bank, part)
        written === part && continue
        index === i && (index = Expr(i.head, i.args...))
        index.args[j] = written
    end
    index
end

# `bank[i]` or `bank[i + 1]`: the bank, the index and where it counts from. Any
# other index has no quantity yet, and `nothing` stands for where it counts from.
function _kr_bank_entry(x)
    Meta.isexpr(x, :ref, 2) && x.args[1] isa Symbol || return nothing
    i = x.args[2]
    i isa Symbol && !_kr_is_open_index(i) && return x.args[1], i, 1
    Meta.isexpr(i, :call, 3) && i.args[1] === :+ && i.args[2] isa Symbol && i.args[3] === 1 &&
        !_kr_is_open_index(i) || return x.args[1], _kr_bank_index(x.args[1], i), nothing
    x.args[1], i.args[2], 0
end
# Does the index need the length of what it indexes, as `end` and `:` do?
# (`rows[order[end]]` asks for the length of `order`.)
_kr_is_open_index(i) = i in (:end, :begin, :(:)) ||
    i isa Expr && (i.head === :ref ? _kr_is_open_index(i.args[1]) : any(_kr_is_open_index, i.args))
_kernel_open_index(bank::Symbol, @nospecialize(index)) = throw(ArgumentError(
    "$bank[$index]: a bank has no `end`, `begin` or `:`; index it with an expression for one entry, " *
    "such as `$bank[i]`, `$bank[i + 1]` or `$bank[n - i]`"))

# `f(scope, level, origin)` for an index: an index that is no quantity yet is
# computed first and named, as in `rows[n - i] = v`.
function _kr_bank_level(f, bank, index, origin, env, assign)
    isnothing(origin) || return f(env, index, origin)
    _kr_is_open_index(index) && return _kr_call(:_kernel_open_index, QuoteNode(bank), QuoteNode(index))
    scope, level = gensym(:entry), gensym(:index)
    _kr_call(:_kernel_temps, Expr(:->, scope, _kr_call(:Sequence, assign(level, index, scope), f(scope, level, 1))),
        env, QuoteNode((level,)), QuoteNode((nothing,)))
end

# `plain` builds the assignment as it is without a bank, and `assign(name,
# value, scope)` the assignment of an expression to a temporary.
function _kr_bank_assignment(lhs, rhs, env, plain, assign)
    declared = lhs isa Symbol ? _kr_bank_declaration(rhs) : nothing
    if !isnothing(declared)
        like, n = declared
        power = Meta.isexpr(n, :call, 3) && n.args[1] === :^ && n.args[2] isa Integer && _is_dotted_name(n.args[3])
        capacity = n isa Integer ? n : power ? _kr_call(:_BankPower, n.args[2], _kr_call(:_kernel_slots, _kr_member(n.args[3], env))) :
            _kr_call(:_kernel_slots, _kr_member(n, env))
        return _kr_call(:_kernel_bank_declare!, env, QuoteNode(lhs), _kr_member(like, env), capacity, QuoteNode(rhs))
    end
    entry = _kr_bank_entry(lhs)
    if !isnothing(entry)
        bank, index, origin = entry
        stored = _kr_bank_level(bank, index, origin, env, assign) do outer, level, origin
            store(scope, value) = _kr_call(:_kernel_bank_store!, scope, QuoteNode(bank),
                _kr_call(:_kernel_slots, _kr_member(level, scope)), origin, _kr_member(value, scope))
            # An entry takes its value from a quantity. Name a value that is not one
            # yet, as in `rows[i] = i .* v`.
            _is_dotted_name(rhs) && return store(outer, rhs)
            scope, value = gensym(:entry), gensym(:value)
            _kr_call(:_kernel_temps, Expr(:->, scope, _kr_call(:Sequence, assign(value, rhs, scope), store(scope, value))),
                outer, QuoteNode((value,)), QuoteNode((nothing,)))
        end
        return :($(_kr_call(:_kernel_is_bank, env, QuoteNode(bank))) ? $stored : $(plain()))
    end
    entry = lhs isa Symbol ? _kr_bank_entry(rhs) : nothing
    if !isnothing(entry)
        bank, index, origin = entry
        load = _kr_bank_level(bank, index, origin, env, assign) do scope, level, origin
            _kr_call(:_kernel_bank_load!, scope, QuoteNode(lhs), QuoteNode(bank),
                _kr_call(:_kernel_slots, _kr_member(level, scope)), origin)
        end
        return :($(_kr_call(:_kernel_is_bank, env, QuoteNode(bank))) ? $load : $(plain()))
    end
    plain()
end

# A write of an entry writes the bank's arrays.
_kernel_write!(writes, bank::_KernelBank) = _kernel_write!(writes, bank.slots)

# The arrays of the banks that a scope declared, by the banks' names, and then
# those of the banks that a call has to itself, in a method without `!` or in
# an update outside a state, in the order of the calls. The declaration
# allocates nothing: these arrays are values of the method like any other, and
# a caller gives them at entry.
function _kernel_storage(s, rename=identity)
    slots = Symbol[]
    add!(x::Symbol) = push!(slots, rename(x))
    add!(@nospecialize(x)) = x isa _Built ? nothing : foreach(add!, x)
    _each_bank(bank -> add!(bank.slots), s)
    foreach(bank -> add!(bank.slots), s.source.build.own_banks)
    unique!(slots)
end
# The banks of a state, then those of the states inside it, each in the order of their names.
function _each_bank(f, s)
    for name in sort!(Symbol[n for (n, x) in s.records if x isa _KernelBank])
        f(s.records[name])
    end
    for name in sort!(collect(Symbol, keys(s.members)))
        _each_bank(f, s.members[name].scope)
    end
end
# The entry of a compiled transition: its inputs, then the storage it declares.
_entry_with_storage(inputs, storage) = (inputs..., (n for n in storage if n ∉ inputs)...)

# `bank[i].field` is entry i of that field's array (`_kr_bank`).
_kernel_field(s, bank::_KernelBank, field::Symbol) = _kernel_field(s, bank.slots, field)
