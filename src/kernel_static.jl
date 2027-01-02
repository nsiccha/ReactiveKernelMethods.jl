# What the build of a method decides.
#
# A branch whose condition is known when the method is built is decided then,
# and only the chosen arm is built. The arms may therefore differ in shape, or
# read a part that is not there. `if`, `c ? a : b` and `c && return ...` mean
# the same, and after a `return` that the build takes the rest is not built.
# Known at build are
#
#   1. a name or a path given in `constants`, with a `Bool`, an integer or a
#      `Symbol` for its value. `constants=(; bucket=(; structured=true))` fixes
#      `bucket.structured`, and the other fields of an input `bucket` stay
#      values of the run. A `Symbol` names a field: `values[family.scale]`;
#   2. `isnothing(x)` and `x isa T`: every quantity has one type, that of its example.
#      `x === nothing` and `x !== nothing` are `isnothing(x)` and `!isnothing(x)`;
#   3. a size compared with a fixed integer: `size(x, d) > 0`, `length(x) == 0`.
#      With `size_comparisons=:static` this includes two sizes, as in
#      `length(rows) < length(gradient)`. A size is an `Int`, so `length(x) === 0`
#      is `length(x) == 0`.
#      What 2 and 3 decide holds for the example. The method tests at entry
#      that what it is given decides the same way (`_entry_conditions`);
#   4. a parameter that the call leaves out and whose default is `nothing`, and
#      a name that an equation of the state gives `nothing`: `x = nothing`, or
#      a choice that 2 decides, as in `isnothing(prior) ? nothing : prior.shift`;
#   5. two values of 1 and 4 compared, or one of them and a literal, with
#      Julia's meaning: two integers with `<`, `<=`, `>` and `>=`, and any two
#      with `==`, `!=`, `===` and `!==`, as in `family === :normal`.
#      `flag == 1` holds where `flag` is `true`, and `flag === 1` does not;
#   6. `!`, `&&` and `||` of these.
#
# `===` between two values of the run is not decided here. Between two numbers
# it is computed when the method runs, as Julia computes it: by their bits, so
# `-0.0 === 0.0` is false and `NaN === NaN` is true. Where the build does not
# know both sides to be numbers it is refused (`_kernel_identity!`).
#
# Nothing else is. A `Bool` or an integer of a table that `constants` does not
# name is a value of the run, and its branch has both arms. So is every name
# that an update assigns, also from a size or from one of the conditions
# above: the build takes no knowledge of a number from an assignment. A literal
# `true` or `false` that a call hands to an update is known there. An assignment
# to a name of `constants`, or to a name that an equation of the state fixed, is
# refused (`_kernel_unfixed`, `_kernel_target`).
#
# `nothing` is a value of the build, and so is a `Symbol` of `constants`. A name
# or a field of a record holds it as `_Built(nothing)`, and no quantity stands
# for it. A name to which an update gives such a value has it for the lines that
# every way of the run reaches through that one (kernel_known.jl).

const _BuiltValue = Union{Bool,Integer,Symbol,Nothing}

_built_text(@nospecialize(x)) = x isa _Built ? "$(repr(x.value)), fixed when the method is built," : "a value of the run"

# ---- What a name stands for --------------------------------------------------

# The example of a value of the run that has no quantity of its own: the field
# `fields` of the named tuple in the quantity `root`. Where `lent` names an
# input, only the example of that input would answer, and the input has nothing
# but the name in common with the value. That says nothing of what the value is,
# so no condition is decided by it (`_LentTest`).
struct _Example
    value::Any
    root::Symbol
    fields::Tuple{Vararg{Symbol}}
    lent::Union{Nothing,Symbol}
end

# The example of the quantity `x`, as far as the equations written so far give it.
function _known_example(s, x::Symbol)
    ctx = s.source
    isnothing(ctx.layouts) && return _not_built
    told, before = ctx.layouts.told, haskey(ctx.layouts.told, x)
    found = _layout_found(ctx, x)
    isnothing(found) && return _not_built
    haskey(told, x) || return _Example(something(found), x, (), nothing)
    # An answer that rests on the example of an input is kept in `told`. Nothing is decided by it, so it is taken out. The
    # equations and `hints` are asked alone after that, and an answer that rests on a hint is kept there as well.
    lender = first(told[x])
    before || delete!(told, x)
    own = _layout_found(ctx, x; again=true, spare=false)
    isnothing(own) || return _Example(something(own), x, (), nothing)
    # A field that a line has read is a quantity. It is said as the text has it.
    root, fields = x, ()
    while true
        k = findfirst(==(root), ctx.projections)
        isnothing(k) && break
        root, fields = first(k), (last(k), fields...)
    end
    _Example(something(found), root, fields, lender)
end

# The same where a condition asks for a size. An array that is made from sizes, as `zeros(0)` is, has its example in the
# second pass alone. No other example of that pass decides a condition: a length can follow from values there.
function _sized_example(s, x::Symbol)
    known = _known_example(s, x)
    known === _not_built && _all_from_sizes(s.source, x) || return known
    found = _layout_found(s.source, x; again=true, spare=false)
    isnothing(found) ? known : _Example(something(found), x, (), nothing)
end

# What `x.field` stands for. This declares nothing: a condition that the build
# decides leaves no quantity behind.
Base.@nospecializeinfer function _kernel_known_field(s, @nospecialize(x), field::Symbol, reads::Bool=true)
    # A state that handed itself to an update of a state it holds: its own value of the name (`_KernelWhole`).
    x isa _KernelWhole && return _kernel_own(x.scope, field)
    if x isa NamedTuple
        return isdefined(x, field) ? _record_field(s, x, field, reads) : _not_built
    elseif x isa Symbol
        # The state's own value of the name, as where the field is read (`_kernel_own`): in a text that is
        # read as an extension's the reader is asked, and a field of a held state is that state's slot.
        x === :self && return _kernel_own(s, field)
        slot = get(s.source.projections, x => field, nothing)
        isnothing(slot) || return slot
        x = _known_example(s, x)
    end
    x isa _Example || return _not_built
    isnothing(x.lent) || return _Example(nothing, x.root, (x.fields..., field), x.lent)
    x.value isa NamedTuple && isdefined(x.value, field) || return _not_built
    _Example(getfield(x.value, field), x.root, (x.fields..., field), nothing)
end

# The same while the writes of lines are collected that are not built yet: one of them can give the field of a copy a value
# of the run, so what the build knows of that field decides nothing there, and both arms are collected (`_kr_effects`).
Base.@nospecializeinfer _kernel_known_early(s, @nospecialize(x), field::Symbol) = _kernel_known_field(s, x, field, false)
# And for a name alone. `()` is a name of which the build knows nothing so far.
function _kernel_ref_early(s, n::Symbol)
    x = _kernel_ref(s, n)
    x isa Symbol && _is_kept(s.source, x) ? () : x
end

# What `constants` gives by name. A table of it is a record (`_bind_tables!`).
function _constant_value(s, x::Symbol)
    value = _record_get(s.constants, x, _not_built)
    value isa Union{NamedTuple,Tuple} ? _not_built : value
end

# Whether `constants` gives the name `x` a `Symbol` or `nothing`, which decides branches and is no value of the run.
Base.@nospecializeinfer _is_fixed_name(s, @nospecialize(x)) =
    x isa Symbol && x !== :self && x ∉ s.source.entries && _constant_value(s, x) isa Union{Symbol,Nothing}

# What the build knows of the name `n` for the whole method, or `nothing`: `n` itself where `constants` gives it one
# value, and a `_Built` where an equation of a held state fixed the field that has this name in the state's record. No
# text writes a value of the run to such a name. A name that the caller gives a value is a quantity of the run, and
# the names that the build makes are none of `constants` (`_free_slot`).
function _known_name(ctx, n::Symbol)
    n in ctx.entries && return nothing
    haskey(ctx.build.constants, n) ? n : get(ctx.build.fixed, n, nothing)
end
# The same, and also for the name that a copy made for such a field, `snap.enabled` after `snap = gate`: what the build
# knew of the field that was copied. That name is the copy's own, and a text can give it another value.
function _known_origin(ctx, n::Symbol)
    known = _known_name(ctx, n)
    isnothing(known) ? get(ctx.build.kept, n, nothing) : known
end
_known_value(ctx, @nospecialize(known)) = known isa _Built ? known.value : ctx.build.constants[known]
# The quantity from which the run reads the name `n`: for a number that the build knows, the one that holds it.
function _known_quantity(s, n::Symbol)
    known = _known_name(s.source, n)
    value = isnothing(known) ? nothing : _known_value(s.source, known)
    value isa Union{Bool,Integer} ? _built_quantity(s, value) : n
end

"""The value that the build knows `x` to have, or `_not_built`."""
Base.@nospecializeinfer function _kernel_static(s, @nospecialize(x))
    x isa _Built && return x.value
    x isa Symbol || return _not_built
    # The field of a copy under the name that the method gives it, as `snap_centering` for `snap.centering`.
    if _is_kept(s.source, x)
        kept = _copied_field(s, x)
        kept isa _Built && return kept.value
    end
    facts = s.source.build
    known = facts.frame.values
    if haskey(known, x)
        value, sizes = known[x]::Pair
        append!(facts.reading, sizes)
        return value
    end
    _constant_value(s, x)
end

_static_begin(s) = (empty!(s.source.build.reading); nothing)
# A part of a condition that asks what the build does not know, and that the run cannot decide either (`_LentTest`),
# stands for the condition unless another part decides that.
_static_not(@nospecialize(a)) = a isa Bool ? !a : a isa _LentTest ? a : _not_built
function _static_and(@nospecialize(a), @nospecialize(b))
    (a === false || b === false) && return false
    a === true && b === true ? true : _static_asks(a, b)
end
function _static_or(@nospecialize(a), @nospecialize(b))
    (a === true || b === true) && return true
    a === false && b === false ? false : _static_asks(a, b)
end
_static_asks(@nospecialize(a), @nospecialize(b)) = a isa _LentTest ? a : b isa _LentTest ? b : _not_built

# `x isa type` as it was at the example when the build asked, for the value
# `fields` of the quantity `root`; `isnothing(x)` is `x isa Nothing`. Like a
# comparison of sizes, it is kept where it decides a branch (`_keep_sizes!`),
# for the method to test at entry.
struct _TypeTest
    root::Symbol
    fields::Tuple{Vararg{Symbol}}
    type::Type
    holds::Bool
end
# What a condition asks of a value for which only the example of an input that shares its name would answer (`_Example`).
# The question stands in the place of its answer, and is refused where it comes to decide the condition (`_check_lent`).
struct _LentTest
    value::_Example
    before::String               # the question, up to the value
    after::String                # and after it
    like::String                 # an example of a value of the kind that is asked for, for the words
end
Base.@nospecializeinfer function _example_isa(s, x::_Example, @nospecialize(T))
    isnothing(x.lent) || return _LentTest(x, "whether ", T === Nothing ? " is `nothing`" : " is of the type `$T`", "0.0")
    holds = x.value isa T
    push!(s.source.build.reading, _TypeTest(x.root, x.fields, T, holds))
    holds
end

Base.@nospecializeinfer function _static_isnothing(s, @nospecialize(x))
    x === () && return _not_built                          # a local, while collecting what an update can write
    x isa Union{NamedTuple,Tuple} && return false          # a record is there
    x isa _Built && return isnothing(x.value)
    x isa _Example && return _example_isa(s, x, Nothing)
    x isa Symbol || return _not_built
    value = _kernel_static(s, x)
    value === _not_built || return isnothing(value)
    example = _known_example(s, x)
    example isa _Example ? _example_isa(s, example, Nothing) : _not_built
end

Base.@nospecializeinfer function _static_isa(s, @nospecialize(x), @nospecialize(T))
    T isa Type && x !== () || return _not_built
    if x isa Union{NamedTuple,Tuple}
        # A record: its names are known, the types of its fields are not asked for.
        S = x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))} : NTuple{nfields(x),Any}
        return S <: T ? true : typeintersect(S, T) === Union{} ? false : _not_built
    end
    x isa _Built && return x.value isa T
    x isa _Example && return _example_isa(s, x, T)
    x isa Symbol || return _not_built
    value = _kernel_static(s, x)
    value === _not_built || return _size_number(value) isa T
    example = _known_example(s, x)
    example isa _Example ? _example_isa(s, example, T) : _not_built
end

# Whether each of `xs` is a tuple whose entries the build knows, for the front end's own question about a `map` (`_maps_names`).
Base.@nospecializeinfer _static_lists(s, @nospecialize(xs::Tuple)) = all(xs) do x
    x isa _Example && return x.value isa Tuple
    x isa Symbol || return x isa Tuple
    T = _type_so_far(s.source, x; spare=false)
    T <: Tuple && isconcretetype(T)
end

# `size(x, axis)`, and `length(x)` as axis 0, of an array of the run, at the
# example: of the quantity `root`, or of the field `fields` of the named tuple
# it holds. The number goes nowhere into the program: a name assigned from a
# size reads it from the array when the method runs. The build only compares
# it, and keeps each comparison that decided a branch as it held
# (`_SizeTest`), for the method to test at entry.
struct _BuiltSize
    n::Int
    root::Symbol
    fields::Tuple{Vararg{Symbol}}
    axis::Int
end
# `op(left, right)` held when the build decided by it. A side is an integer or a size.
struct _SizeTest
    op::Symbol
    left::Union{Int,_BuiltSize}
    right::Union{Int,_BuiltSize}
end
const _SIZE_OPPOSITES = Dict(:(==) => :(!=), :(!=) => :(==), :< => :(>=), :(>=) => :<, :> => :(<=), :(<=) => :>)
_size_number(@nospecialize(x)) = x isa _BuiltSize ? x.n : x

Base.@nospecializeinfer function _static_size(s, @nospecialize(x), axis::Int)
    x isa Symbol && (x = _sized_example(s, x))
    x isa _Example && !isnothing(x.lent) &&
        return _LentTest(x, "for a size of ", "", axis > 1 ? "zeros($(join(2:axis+1, ", ")))" : "zeros(3)")
    x isa _Example && x.value isa AbstractArray && 0 <= axis <= ndims(x.value) || return _not_built
    _BuiltSize(axis == 0 ? length(x.value) : size(x.value, axis), x.root, x.fields, axis)
end

Base.@nospecializeinfer function _static_compare(s, op, @nospecialize(a), @nospecialize(b))
    (a === _not_built || b === _not_built) && return _not_built       # beside a value of the run, the run compares
    (a isa _LentTest || b isa _LentTest) && return _static_asks(a, b)
    # Leave both arms in the program. Only a comparison that chose an arm needs an entry check.
    a isa _BuiltSize && b isa _BuiltSize && s.source.build.size_comparisons === :runtime && return _not_built
    identical = op === (===) || op === (!==)
    if a isa _BuiltSize || b isa _BuiltSize
        if identical
            # A size is an `Int`. Nothing of another type is `===` to it, whatever the size is: no `Bool`, no
            # integer of another type, no `Symbol`. Of two `Int`s `===` is `==`, and that is the comparison the
            # method tests at entry.
            all(x -> x isa Union{_BuiltSize,Int}, (a, b)) || return op === (!==)
            op = op === (===) ? (==) : (!=)
        end
        sized(x) = x isa _BuiltSize || (x isa Integer && !(x isa Bool))
        sized(a) && sized(b) || return _not_built
        holds = op(_size_number(a), _size_number(b))::Bool
        side(x) = x isa _BuiltSize ? x : Int(x)
        push!(s.source.build.reading, _SizeTest(holds ? nameof(op) : _SIZE_OPPOSITES[nameof(op)], side(a), side(b)))
        return holds
    end
    # `true == 1` holds and `true === 1` does not: each operator has Julia's meaning.
    a isa Integer && b isa Integer && return op(a, b)::Bool
    (identical || op === (==) || op === (!=)) && a isa _BuiltValue && b isa _BuiltValue && return op(a, b)::Bool
    _not_built
end

_static_is_name(s, @nospecialize(x)) = _kernel_static(s, x) isa Symbol
_kernel_symbol(s, @nospecialize(x)) = _kernel_static(s, x)::Symbol

# The comparisons of sizes and the tests of a type that the condition just decided were made of.
function _keep_sizes!(facts::_BuildFacts)
    for test in facts.reading
        test in facts.sizes || push!(facts.sizes, test)
    end
    empty!(facts.reading)
    nothing
end
# The build does not decide the condition `flag`, and would with the example of an input that shares the name of a value
# in it. The run cannot decide it: the end of the build gives the value the layout of that example, so a part of it that
# the example has as `nothing` would be none in the program either.
Base.@nospecializeinfer function _check_lent(s, @nospecialize(flag))
    flag isa _LentTest || return
    ctx, x, path = s.source, flag.value.root, join(flag.value.fields, ".")
    plain = !(get(ctx.build.said, x, nothing) isa String)
    name = _said_name(ctx, x)
    asked = isempty(path) ? name : plain ? "`$(_text_name(ctx, x)).$path`" : "`$path` of $name"
    advice = isempty(path) && Base.isidentifier(x) ?
        "Give an example of `$x` with `hints`, as in `hints=(; $x=$(flag.like))`" : _name_or_hint_said(x)
    whose = _lender_said(ctx, flag.value.lent::Symbol)
    throw(ArgumentError("A condition asks $(flag.before)$asked$(flag.after), and the build decides that. It does not know " *
        "what $name is: no line of the text says it, and the example of $whose is that of another value with the same " *
        "name. $advice"))
end

# ---- What holds at entry -------------------------------------------------------

# For each quantity that an instruction gives a new value: what that value is
# made from. A write of one slice keeps the shape of its array and is left out.
Base.@nospecializeinfer function _shape_writes!(writes, @nospecialize(x))
    from!(d, sources) = append!(get!(Vector{Symbol}, writes, d), sources)
    if x isa Sequence
        foreach(i -> _shape_writes!(writes, i), x.instructions)
    elseif x isa Assign
        from!(x.destination, (x.source,))
    elseif x isa Transition
        x.kernel isa _ReplaceSlice && x.outputs == (first(x.inputs),) || foreach(o -> from!(o, x.inputs), x.outputs)
    elseif x isa Union{Publish,CopyFields}
        foreach((d, n) -> from!(d, (n,)), x.destinations, x.sources)
    elseif x isa Supply
        from!(x.quantity, (x.second,))
    elseif x isa SetValue
        from!(x.destination, ())
    elseif x isa Choose
        _shape_writes!(writes, x.yes)
        _shape_writes!(writes, x.no)
    elseif x isa Repeat
        isnothing(x.index) || from!(x.index, ())
        _shape_writes!(writes, x.body)
    elseif x isa While
        isnothing(x.test) || _shape_writes!(writes, x.test)
        _shape_writes!(writes, x.body)
    end
    writes
end

"""
What the entries have to satisfy for the branches that the build of `s`
decided by a size or by a type (`isnothing`, `isa`). `bodies` are the
instructions of its methods.

A size of an entry, or of a field of an entry that is a named tuple, is the
same at every point of the method unless an instruction gives that array a new
value (a write of one slice does not). Its comparison is tested at entry as it
was written, so a method built at 2 for `size(x, 1) > 0` takes 3 and refuses 0.
The type of such a value is tested in the same way: built with `nothing`, the
method refuses a value there, and the other way round.

Any other size or type is that of a value that the method computes. Its test
cannot be made before the method runs, so every array of an entry that the
value is made from has to have the size of the example, and for a type every
value of an entry that it is made from the type of the example. That is right
for a size that follows from the sizes of the entries, and for a type that
follows from their types. A length that follows from their values, as that of
a filtered array does, the build cannot tell apart, and no condition covers it.
One such case it can tell: a size that no array of an entry gives, of a value
made from a number of an entry, as `zeros(n)`. The build refuses a branch on it.

A field that a table of `constants` fixed has to keep that value.
"""
function _entry_conditions(s, bodies)
    out = _EntryCondition[]
    tests, tables = s.build.sizes, s.build.tables
    isempty(tests) && isempty(s.build.ranges) && isempty(tables) && return out
    renamed = s.build.renamed
    writes = Dict{Symbol,Vector{Symbol}}()
    foreach(body -> _shape_writes!(writes, body), bodies)
    entries = Set{Symbol}(renamed(n) for n in s.entries)
    quantity(n) = s.quantities[s.index[n]]
    example(n) = s.layouts.values[n]
    # A field of a record: its quantity => the record and the field.
    parent = Dict{Symbol,Pair{Symbol,Union{Symbol,Int}}}()
    for ((x, field), name) in s.projections
        # A part of a tuple has its place there (`_zip_parts!`).
        _zipped(s, x) && (field = parse(Int, String(field)))
        x, name = renamed(x), renamed(name)
        haskey(s.index, name) && quantity(name).dependencies == (x,) && (parent[name] = x => field)
    end
    function array(name, fields)
        value, places = example(name), Int[]
        for f in fields
            push!(places, f isa Int ? f : findfirst(==(f), fieldnames(typeof(value)))::Int)
            value = getfield(value, f)
        end
        _EntryPath(name, Tuple(fields), Tuple(places)), value
    end
    # The value `fields` of the quantity `root` as one of an entry, with its
    # example, where no instruction gives a new value to it or to a record
    # that holds it.
    function place(root, fields)
        q, fields = renamed(root), Any[fields...]
        while !(q in entries)
            (haskey(writes, q) || !haskey(parent, q)) && return nothing
            q, field = parent[q]
            pushfirst!(fields, field)
        end
        haskey(writes, q) ? nothing : array(q, fields)
    end
    function direct(side)
        found = place(side.root, side.fields)
        isnothing(found) && return nothing
        a, value = found
        value isa AbstractArray ? _EntrySize(a, side.axis, side.n) : nothing
    end
    # The arrays of a value of an entry, or with `every` each of its values that is no record.
    function leaves!(found, name, fields, @nospecialize(value), every)
        if value isa Union{NamedTuple,Tuple}
            for i in 1:nfields(value)
                leaves!(found, name, Any[fields..., value isa NamedTuple ? fieldname(typeof(value), i) : i],
                    getfield(value, i), every)
            end
        elseif every || value isa AbstractArray
            a = first(array(name, fields))
            a in found || push!(found, a)
        end
        found
    end
    # Every array (with `every`, every value) of an entry that the value of `q` is made from.
    function made_from!(found, q, seen, every)
        (q in seen || !haskey(s.index, q)) && return found
        push!(seen, q)
        foreach(n -> made_from!(found, n, seen, every), get(writes, q, ()))
        if q in entries
            leaves!(found, q, Any[], example(q), every)
        elseif haskey(parent, q)
            # Of the record that holds it, this field alone.
            fields = Any[]
            while haskey(parent, q) && !(q in entries)
                q, field = parent[q]
                pushfirst!(fields, field)
                foreach(n -> made_from!(found, n, seen, every), get(writes, q, ()))
            end
            q in entries ? leaves!(found, q, fields, foldl(getfield, fields; init=example(q)), every) :
                made_from!(found, q, seen, every)
        elseif !isnothing(quantity(q).kernel)
            foreach(n -> made_from!(found, n, seen, every), quantity(q).dependencies)
        end
        found
    end
    keep!(c) = c in out || push!(out, c)
    for test in tests
        if test isa _TypeTest
            found = place(test.root, test.fields)
            if isnothing(found)
                root = renamed(test.root)
                for a in made_from!(_EntryPath[], root, Set{Symbol}(), true)
                    keep!(_EntryKind(a, typeof(_entry_value(a, example)), root))
                end
            else
                keep!(_EntryType(first(found), test.type, test.holds, typeof(last(found))))
            end
            continue
        end
        sides = (test.left, test.right)
        entry = map(x -> x isa _BuiltSize ? direct(x) : x, sides)
        if !any(isnothing, entry)
            keep!(_EntryComparison(test.op, entry...))
            continue
        end
        for side in sides
            side isa _BuiltSize || continue
            root = renamed(side.root)
            arrays = made_from!(_EntryPath[], root, Set{Symbol}(), false)
            if isempty(arrays)
                # No array of an entry gives this size. Made from a number of
                # an entry, as `zeros(n)` is, it follows from that number's
                # value, which no test at entry can hold on every target: a
                # trace knows the sizes of its inputs and not their values.
                numbers = made_from!(_EntryPath[], root, Set{Symbol}(), true)
                isempty(numbers) || throw(ArgumentError(
                    "a size of $(_said_name(s, root)) decided a branch when the method was built, and no array that the " *
                    "method is given has that size: it follows from the value of $(join(map(_entry_text, numbers), ", ")), " *
                    "which the method knows only when it runs. Test that value in place of the size, or give it in `constants`"))
            end
            for a in arrays
                keep!(_EntryShape(a, size(_entry_value(a, example)), root))
            end
        end
    end
    isempty(s.build.ranges) || foreach(keep!, _range_conditions(s, bodies, entries))
    # Each field that a table of `constants` fixed. The example can leave it out where a call gives it, and has no place for it.
    function fixed!(at::_EntryPath, @nospecialize(fixed), @nospecialize(given))
        fixed isa Union{NamedTuple,Tuple} || return keep!(_EntryFixed(at, fixed))
        for i in 1:nfields(fixed)
            key = fixed isa NamedTuple ? fieldname(typeof(fixed), i) : i
            there = given isa Union{NamedTuple,Tuple} && isdefined(given, key)
            k = key isa Int ? key : there ? Base.fieldindex(typeof(given), key) : 0
            fixed!(_EntryPath(at.name, (at.fields..., key), (at.places..., k)), getfield(fixed, i),
                there ? getfield(given, key) : _EntryMissing())
        end
    end
    foreach(((name, table),) -> (q = renamed(name); fixed!(_EntryPath(q, (), ()), table, example(q))), tables)
    out
end

# The conditions on the integers that a held state needs in a range. As the length of an array does (`_LengthTrace`), such
# an integer comes over copies and equations from a number of the text, which is tested here, or from an entry value that
# nothing writes. One that the run computes could leave the range where nothing tests it, and is refused.
function _range_conditions(s, bodies, entries::Set{Symbol})
    writes, out = Dict{Symbol,Vector{Any}}(), _EntryRange[]
    foreach(body -> _number_writes!(writes, body), bodies)
    trace = _LengthTrace(s, entries, writes)
    for (name, range, said) in s.build.ranges
        found = _length_end(trace, s.build.renamed(name), ())
        found isa Tuple || throw(ArgumentError("`$said` must be in $range. That is tested when the method is built or at " *
            "entry, and here an equation or an update computes the value. Give the state a number, or an input that no " *
            "line assigns"))
        root = first(found)
        if root isa Symbol
            push!(out, _EntryRange(_end_path(s, found), range))
        else
            root in range || throw(ArgumentError("`$said` must be in $range, and the text gives it $root"))
        end
    end
    out
end

# ---- The condition as written -------------------------------------------------

# The comparisons decided here are those a build condition is written with
# (`_SIZE_COMPARISONS`, kernel_syntax.jl): one list, so that the two cannot differ.
_is_not_built(code) = code isa GlobalRef && code.name === :_not_built

# What a name or a path stands for when the method is built.
_kr_known(x, env) = x isa Symbol ? _kr_call(:_kernel_ref, env, QuoteNode(x)) :
    _kr_call(:_kernel_known_field, env, _kr_known(x.args[1], env), x.args[2])

"""
The code that gives the value of `x` when the method is built, or `_not_built`
there. A form that the build never knows gives the bare `_not_built`, which
`_is_not_built` recognises while the update is still being rewritten.
"""
function _kr_static(x, env)
    x = _kr_condition(x)
    # What the build knows of a guard is what it knows of the guard's condition.
    _kr_guarded(x) && return _kr_static(x.args[2], env)
    unknown = _src_ref(:_not_built)
    x isa Union{Bool,Integer} && return x
    x === :nothing && return :nothing
    x isa QuoteNode && return x.value isa Symbol ? x : unknown
    _is_dotted_name(x) && return _kr_call(:_kernel_static, env, _kr_known(x, env))
    x isa Expr || return unknown
    if x.head === :call
        f, args = x.args[1], x.args[2:end]
        if f === _ALL_LISTS
            return _kr_call(:_static_lists, env, Expr(:tuple, (_kr_known(a, env) for a in args)...))
        elseif f === :! && length(args) == 1
            inner = _kr_static(args[1], env)
            return _is_not_built(inner) ? unknown : _kr_call(:_static_not, inner)
        elseif f === :isnothing && length(args) == 1 && _is_dotted_name(args[1])
            return _kr_call(:_static_isnothing, env, _kr_known(args[1], env))
        elseif f === :isa && length(args) == 2 && _is_dotted_name(args[1])
            return _kr_call(:_static_isa, env, _kr_known(args[1], env), args[2])
        elseif f === :size && length(args) == 2 && args[2] isa Integer && _is_dotted_name(args[1])
            return _kr_call(:_static_size, env, _kr_known(args[1], env), args[2])
        elseif f === :length && length(args) == 1 && _is_dotted_name(args[1])
            return _kr_call(:_static_size, env, _kr_known(args[1], env), 0)
        elseif f in _IDENTITY_COMPARISONS && length(args) == 2 && :nothing in args && any(_is_dotted_name, args)
            # `x === nothing` is `isnothing(x)`, also for a quantity of the run, of which it is false.
            known = _kr_call(:_static_isnothing, env, _kr_known(args[findfirst(_is_dotted_name, args)], env))
            return f in (:(===), :≡) ? known : _kr_call(:_static_not, known)
        elseif f in _SIZE_COMPARISONS && length(args) == 2
            a, b = _kr_static(args[1], env), _kr_static(args[2], env)
            (_is_not_built(a) || _is_not_built(b)) && return unknown
            return _kr_call(:_static_compare, env, GlobalRef(Base, f), a, b)
        end
    elseif x.head in (:&&, :||)
        a, b = _kr_static(x.args[1], env), _kr_static(x.args[2], env)
        _is_not_built(a) && _is_not_built(b) && return unknown
        return _kr_call(x.head === :&& ? :_static_and : :_static_or, a, b)
    end
    unknown
end
_kr_begin_static(env, code) = Expr(:block, _kr_call(:_static_begin, env), code)
# The code of a condition for a place that stands before the lines which it asks about (`_kernel_known_early`).
_kr_early(x) = x isa Expr ? Expr(x.head, Any[_kr_early(a) for a in x.args]...) : !(x isa GlobalRef) ? x :
    x.name === :_kernel_known_field ? GlobalRef(x.mod, :_kernel_known_early) :
    x.name === :_kernel_ref ? GlobalRef(x.mod, :_kernel_ref_early) : x

# The parts of `a && b && c` or `a || b || c`, when the build could know one.
function _kr_leaves(c)
    c = _kr_condition(c)
    c isa Expr && c.head in (:&&, :||) || return nothing
    leaves = Any[]
    flatten(x) = (x = _kr_condition(x); Meta.isexpr(x, c.head) ? foreach(flatten, x.args) : push!(leaves, x))
    flatten(c)
    leaves
end

# ---- `a === b` that the build does not decide ------------------------------------
#
# Julia's `===` asks of two numbers whether they are of one type and have the same bits, and of two arrays or two
# records whether they are one object. A run can say the first. A kernel text has no answer to the second: every value
# is a copy here, so `v = w` gives `v` an array of its own where Julia hands on the same one. So `===` and `!==` are
# built between two numbers alone, and are refused everywhere else.
#
# A record is known where the equation is built, and is refused there (`_kernel_compares_records`). Any other side is
# asked for its example, by a rule of the layouts that has no result (`_IdentityRule`): it waits for the examples of
# the names in both sides, wherever the equations that give them stand. A build without examples asks nothing of it.
# That is the first of the two builds of a free update, which finds the fields that the update reads
# (`_requested_fields`) and is never run. The second one asks.
#
# An equation of a kernel without methods is asked in the same way where a method takes it in
# (`_recipe_identities!`): each of its values has storage of its own there, as a value of the method has. And a kernel
# that an equation calls is asked with what the call hands it (`_CalledRule`): Julia hands on the arrays themselves,
# and a method hands on its copies.
#
# Every place of a text that names `===`, or a kernel that compares, is one of three things: a comparison whose two sides
# are asked, the call of a kernel whose equations are asked, or a name that is handed on, of which nobody knows what it
# is given. The last is refused, so that no form of a text is passed over (`_Question`).

# Functions of Base that hand an anonymous function the entries of what stands after it, one by one. The build knows
# what these hand on. It says nothing of the arguments of a function that is given to any other, as to `mapreduce`.
const _OVER_ENTRIES = (:map, :sum, :prod, :maximum, :minimum, :any, :all, :count, :findfirst, :findlast, :findall, :filter)

# What a text asks at one place, with `around`, what binds names there (`_identities!`). `op` says what it is:
# - an operator, as `===` or `.!==`: `written` compares the two `sides`;
# - `:kernel`: `written` calls a kernel that compares in an equation of its own;
# - `:handed`: the operator or the kernel `written` is handed on by its name in the text `only(sides)`.
# `asked_before` says that the text has the operator itself there, which a method asks in front of its equation
# (`_kr_identities`). Every other place is asked where the build has the functions that the names stand for.
struct _Question
    op::Symbol
    written::Any
    sides::Tuple
    around::Tuple
    asked_before::Bool
end
# What is known of the names of an equation there, where `examples` are those of its `ports`.
_names_known(place::_TextPlace, ports, examples) = merge(place.held, _kernel_arguments(ports, examples))
# A name of a text, also `Base.:(===)` and `kernels.same`, or what stands in the place of one.
_is_name(@nospecialize(x)) = !(x isa Expr) || Meta.isexpr(x, :., 2) && last(x.args) isa QuoteNode && _is_name(first(x.args))
# What the name `f` stands for in a text at `place`: the operator of a comparison, `:kernel` for a kernel that compares,
# `:kernels` for a collection with one, or `nothing`. `taken` says which names hold a value of the equation.
function _compares_as(@nospecialize(f), place::_TextPlace, taken)
    op = _written_comparison(f)
    isnothing(op) || return op
    f isa Union{Symbol,Expr} && taken(_kr_root(f)) && return nothing
    as = _value_compares(_value_called(f, place))
    # `a .≅ b` calls what `≅` stands for, with the entries of both.
    f isa Symbol && _kr_undotted(f) !== f || return as
    as === :(===) ? :.=== : as === :(!==) ? :.!== : isnothing(as) ? nothing : :kernels
end
# `seen` holds the kernels and the collections that were asked before.
function _value_compares(@nospecialize(value), seen=Base.IdSet{Any}())
    value === (===) && return :(===)
    value === (!==) && return :(!==)
    parts = _collected(value)
    isnothing(parts) && return _compares(value, seen) ? :kernel : nothing
    value in seen && return nothing
    push!(seen, value)
    any(part -> !isnothing(_value_compares(part, seen)), parts) ? :kernels : nothing
end
# What a tuple, an array, a dictionary or a reference of Julia's holds, as a text calls one by `kernels[1](a, b)`, or
# `nothing` for any other value. Numbers and words are not read.
function _collected(@nospecialize(value))
    value isa Union{Tuple,NamedTuple} && return values(value)
    value isa Base.RefValue && return isassigned(value) ? Any[value[]] : Any[]
    value isa Union{Array,Dict} || return nothing
    (value isa Dict ? valtype(value) : eltype(value)) <: Union{Number,AbstractString,Symbol} && return Any[]
    value isa Dict ? values(value) : Any[value[i] for i in eachindex(value) if isassigned(value, i)]
end

# Every place of the right side `x` that names `===` or a kernel that compares, as a `_Question`. What binds names around
# such a place is told the outermost first. Each of these is a tuple of the names; of what stands for each, or `nothing`
# where that is not known; and of whether a name has that value itself, as in a `let` or after a line of a block, or an
# entry of it, as in an anonymous function or a generator.
#
# With `values`, the names that hold a value in this equation, a function is known by what its name stands for: a name of
# `values` is no kernel's, whatever the module has under it. Without them the operators alone are found. `scopes` are the
# scopes around `x`, the innermost first, each with the names that it binds, `nothing` for the whole equation, and with
# every assignment that can reach one of them. `inside_of` is the part of the text that `x` stands in.
function _identities!(found, x, place::_TextPlace, around=(); values=nothing, scopes=((nothing, _equation_names!(Symbol[], x)),), inside_of=x)
    taken(n) = n in values || any(part -> n in part[1], around)
    named(f) = isnothing(values) ? _written_comparison(f) : _compares_as(f, place, taken)
    if _is_name(x)
        isnothing(named(x)) || push!(found, _Question(:handed, x, (inside_of,), around, !isnothing(_written_comparison(x))))
        return found
    end
    x.head in (:quote, :kr_map) && return found
    # A refusal shows the call that a name is handed to, and not the keyword alone.
    shown = x.head in (:kw, :parameters, :...) ? inside_of : x
    walk(part, around, scopes=scopes) = _identities!(found, part, place, around; values, scopes, inside_of=shown)
    function inside(part, names, over)
        within = (around..., (names, over, false))
        # A name that the function gives another value itself holds no entry after that.
        assigned = _equation_names!(Set{Symbol}(), part)
        anew = filter(in(assigned), names)
        walk(part, isempty(anew) ? within : (within..., (anew, nothing, false)))
    end
    # A name with two assignments can hold either value where the lines do not run one after the other.
    once(n, scopes) = count(==(n), last(scopes[findfirst(scope -> isnothing(scope[1]) || n in scope[1], scopes)])) == 1
    function given(target, value, scopes)
        parts = _given_values(target, value)
        all(part -> all(n -> once(n, scopes), part[1]), parts) ? parts : ()
    end
    if x.head === :generator
        term, condition, variables, ranges = _generator_parts(x)
        names, over = _generator_names(x), all(v -> v isa Symbol, variables) ? ranges : nothing
        inside(term, names, over)
        inside(condition, names, over)
        foreach(range -> walk(range, around), ranges)
        return found
    elseif _is_function(x)
        header = _kr_signature_call(first(x.args))
        names = _bound_names!(Symbol[], Meta.isexpr(header, :call) ? Expr(:tuple, header.args...) : header)
        foreach(part -> inside(part, names, nothing), Any[_header_defaults(header); last(x.args)])
        return found
    elseif x.head === :let
        body, within, own = x.args[2], around, _let_names(x)
        inner = ((own, _let_assigned(x)), scopes...)
        for line in _let_lines(x)
            bound = Meta.isexpr(line, :(=), 2)
            bound && walk(_is_function(line) ? line : line.args[2], within, inner)
            known = bound ? given(line.args[1], line.args[2], inner) : ()
            within = (within..., (isempty(known) ? ((_let_targets(line), nothing, false),) : known)...)
        end
        hidden = union(_equation_names!(Symbol[], body), _let_locals(x))
        isempty(hidden) || (within = (within..., (hidden, nothing, false)))
        return walk(body, within, inner)
    elseif x.head === :block
        within = around
        for line in x.args
            walk(line, within)
            Meta.isexpr(line, :(=), 2) && !_is_function(line) && (within = (within..., given(line.args[1], line.args[2], scopes)...))
        end
        return found
    elseif x.head === :for
        # The variable of a loop holds an entry in each round, and a later range can read it.
        within = around
        for range in _loop_ranges(x)
            variable, over = range.args
            walk(over, within)
            known = variable isa Symbol && once(variable, scopes)
            within = (within..., (_bound_names!(Symbol[], variable), known ? Any[over] : nothing, false))
        end
        return walk(last(x.args), within)
    elseif x.head === :comparison
        for i in 2:2:length(x.args)-1
            f = x.args[i]
            pair = Expr(:call, f, x.args[i-1], x.args[i+1])
            _compared!(found, named(f), pair, around) || walk(f, around)
        end
        foreach(a -> walk(a, around), x.args[1:2:end])
        return found
    elseif x.head === :kw
        return walk(last(x.args), around)
    elseif x.head === :tuple
        # `(a=1, b=2)` is a named tuple.
        foreach(a -> walk(Meta.isexpr(a, :(=), 2) ? last(a.args) : a, around), x.args)
        return found
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return walk(macroexpand(place.author, x), around)
    elseif x.head === :do && Meta.isexpr(x.args[1], :call)
        x = _do_as_call(x)
    end
    # The parts that a question takes, and the function that the call hands the entries of its other arguments, one by one.
    asked, mapper, over = Any[], nothing, Any[]
    if x.head === :call
        f = first(x.args)
        given_to(xs) = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), xs)
        as = _is_name(f) ? named(f) : nothing
        if as === :kernel
            push!(found, _Question(:kernel, x, (), around, false))
            push!(asked, f)
        elseif length(x.args) == 3 && !any(a -> Meta.isexpr(a, (:..., :parameters, :kw)), x.args) && _compared!(found, as, x, around)
            push!(asked, f)
        elseif f isa Symbol && f in _OVER_ENTRIES && length(given_to(x.args[2:end])) >= 2 &&
                _layout_names_base(f, place.held, place.author)
            mapper, over = first(given_to(x.args[2:end])), given_to(x.args[2:end])[2:end]
        end
    elseif x.head === :. && Meta.isexpr(last(x.args), :tuple)
        mapper, over = first(x.args), filter(a -> !Meta.isexpr(a, (:parameters, :kw)), last(x.args).args)
    end
    if Meta.isexpr(mapper, :->) && isempty(_header_defaults(first(mapper.args)))
        header = mapper.args[1]
        # Which argument holds which entry is known where each is a plain name, and where no part hands on several.
        plain = (header isa Symbol || Meta.isexpr(header, :tuple) && all(a -> a isa Symbol, header.args)) &&
            !any(a -> Meta.isexpr(a, :...), over)
        inside(mapper.args[2], _bound_names!(Symbol[], header), plain ? over : nothing)
        push!(asked, mapper)
    elseif !isnothing(mapper) && _is_name(mapper) && !any(a -> Meta.isexpr(a, :...), over)
        as = named(mapper)
        if as === :kernel
            sides, within = _entries(over, around)
            push!(found, _Question(:kernel, Expr(:call, mapper, sides...), (), within, false))
            push!(asked, mapper)
        elseif as in _IDENTITY_COMPARISONS && length(over) == 2
            sides, within = _entries(over, around)
            push!(found, _Question(as, x, sides, within, !isnothing(_written_comparison(mapper))))
            push!(asked, mapper)
        end
    end
    # `f.(a, b)` keeps what it is given in a tuple, and `f(a).field` has a name there.
    dotted = x.head === :. && Meta.isexpr(last(x.args), :tuple)
    for a in (dotted ? Any[first(x.args); last(x.args).args] : x.args)
        any(b -> b === a, asked) || walk(a, around)
    end
    found
end
# The question of `written`, a call `a === b` or `a .=== b` of what compares as `op`. Gives whether it is one.
function _compared!(found, op, written::Expr, around)
    op in _IDENTITY_COMPARISONS || op in _DOTTED_IDENTITIES || return false
    f, sides = written.args[1], (written.args[2], written.args[3])
    f isa Union{Symbol,Expr} || (written = Expr(:call, op, sides...))
    op in _DOTTED_IDENTITIES && ((sides, around) = _entries(sides, around))
    push!(found, _Question(op, written, sides, around, !isnothing(_written_comparison(f))))
    true
end
# The entries that a call hands on from each of `over`, one by one, each under a name, and what is around them then. A
# number or `nothing` that is written there is itself.
function _entries(over, around)
    entries = Symbol[Symbol("#entry", i) for i in eachindex(over)]
    written(@nospecialize(x)) = x isa Union{Number,QuoteNode} || x === :nothing || x === :missing
    held = Int[i for i in eachindex(over) if !written(over[i])]
    Tuple(Any[written(over[i]) ? over[i] : entries[i] for i in eachindex(entries)]),
        (around..., (entries[held], Any[over[i] for i in held], false))
end
# The lines in the head of a `let`, as `a = u` and `b` in `let a = u, b`; the names that such a line binds; the `local`
# names of its body; the names that it binds in all; and every assignment to a name in it, once for each.
_let_lines(x) = Meta.isexpr(x.args[1], :block) ? x.args[1].args : Any[x.args[1]]
_let_targets(line) = _bound_names!(Symbol[], _is_function(line) ? first(_kr_signature_call(first(line.args)).args) :
    Meta.isexpr(line, :(=), 2) ? line.args[1] : line)
_let_locals(x) = _declared_names!(Symbol[], x.args[2])
_let_names(x) = foldl((names, line) -> append!(names, _let_targets(line)), _let_lines(x); init=_let_locals(x))
function _let_assigned(x)
    names = Symbol[]
    for line in _let_lines(x)
        Meta.isexpr(line, :(=), 2) || continue
        append!(names, _let_targets(line))
        _equation_names!(names, line.args[2])
    end
    _equation_names!(names, x.args[2])
end
# The names that `target = value` gives values, as a part of what `_identities!` hands on, or none.
function _given_values(target, value)
    Meta.isexpr(target, :(::), 2) && (target = target.args[1])
    target isa Symbol && return ((Symbol[target], Any[value], true),)
    Meta.isexpr(target, :tuple) && all(n -> n isa Symbol, target.args) || return ()
    ((Symbol[target.args...], Any[Expr(:ref, value, i) for i in eachindex(target.args)], true),)
end

# Whether `a === b` has Julia's value whatever the sides are. A comparison with `nothing`, `missing` or a `Symbol` that
# the text writes has it for every value of the run: false for a number, an array or a record, and true for an input
# that is given as that very thing, and where a call gives it, as `findfirst` gives `nothing`. And one name is one
# object in Julia and one value here, so `w === w` holds in both.
function _same_everywhere(@nospecialize(a), @nospecialize(b))
    written(@nospecialize(x)) = x isa QuoteNode || x === :nothing || x === :missing
    written(a) || written(b) || a isa Symbol && a === b || a isa Expr && b isa Expr && a == b && _is_dotted_name(a)
end

# The code that asks the build about every `a === b` in `rhs`, in front of the equation that holds it.
#
# What is not asked: `_same_everywhere`. What the build alone knows to be `nothing` or a `Symbol` is no value of the
# run, and an equation that reads it is refused (`_built_quantity`).
function _kr_identities(rhs, env, caller)
    asked, place = Any[], _src_place(rhs, caller)
    for question in _identities!(_Question[], rhs, _TextPlace(caller))
        written, around = question.written, question.around
        if question.op === :handed
            push!(asked, _kr_call(:_kernel_handed_on, env, QuoteNode(written), QuoteNode(only(question.sides))))
            continue
        end
        a, b = question.sides
        _same_everywhere(a, b) && continue
        bound = Symbol[]
        foreach(part -> append!(bound, part[1]), around)
        outer(x) = _is_dotted_name(x) && _kr_root(x) ∉ bound
        known(x) = outer(x) ? _kr_known(x, env) : x isa Number ? x : _src_ref(:_not_built)
        (outer(a) || outer(b)) &&
            push!(asked, _kr_call(:_kernel_compares_records, env, QuoteNode(question.op), QuoteNode(written),
                known(a), known(b)))
        # The two sides, and what stands for the names around them, with ports in the place of the quantities, as an
        # equation has them (`_src_math`). The names of the functions called are all known before a port gets one.
        names, ports, used, own = Any[], Symbol[], Set{Symbol}(bound), Symbol[]
        operand(x) = (x = _kr_expr(x, env, caller, Tuple(own)); _src_globals!(used, x); x)
        entries = Any[]
        for (inner, over, whole) in around
            before = Tuple(own)
            push!(entries, (Tuple(inner), isnothing(over) ? nothing : Any[operand(x) for x in over], whole, before))
            append!(own, inner)
        end
        sides = Any[operand(a), operand(b)]
        ported(x, own) = _src_operands(x, names, ports, used, caller, own)
        entries = Any[(inner, isnothing(over) ? nothing : Tuple(Any[ported(x, before) for x in over]), whole)
            for (inner, over, whole, before) in entries]
        sides = Any[ported(x, Tuple(own)) for x in sides]
        push!(asked, _kr_call(:_kernel_identity!, env, QuoteNode(question.op), QuoteNode(written), QuoteNode(Tuple(ports)),
            Expr(:tuple, names...), QuoteNode(Tuple(sides)), QuoteNode(Tuple(entries)), place))
    end
    asked
end

# The names that the lowering made in `code` and what the author wrote in the place of each, told to the build ahead of
# it. A text without `===` tells none.
function _kr_told_written(texts, env, code)
    isempty(texts) && return code
    names, written = Symbol[], Any[]
    for (name, text) in texts
        push!(names, name)
        push!(written, text)
    end
    Expr(:block, _kr_call(:_kernel_written!, env, QuoteNode(Tuple(names)), QuoteNode(Tuple(written))), code)
end
Base.@nospecializeinfer function _kernel_written!(s, @nospecialize(names::Tuple), @nospecialize(texts::Tuple))
    written = s.source.build.frame.written
    for i in 1:nfields(names)
        written[getfield(names, i)::Symbol] = getfield(texts, i)
    end
    nothing
end
# `x` as the author wrote it: each name that the lowering made gives way to the text that it stands for.
function _with_texts(written::Dict{Symbol,Any}, @nospecialize(x))
    x isa Symbol && return haskey(written, x) ? _with_texts(written, written[x]) : x
    x isa Expr || return x
    args = Any[_with_texts(written, a) for a in x.args]
    x.head === :kr_at && return Expr(:ref, args...)
    x.head === :call && args[1] in values(_DRAW_METHODS) || return Expr(x.head, args...)
    # The syntax pass calls a draw by its form, as `randn(rng, length(x))`, with the stream and `x` after it.
    stands = Dict{Symbol,Any}(:rng => args[2])
    length(args) == 3 && (stands[:x] = stands[:n] = args[3])
    _with_names(Meta.parse(String(args[1])), stands)
end

# The type of what a name stands for, `Any` where the equations written so far do not say it.
Base.@nospecializeinfer function _known_type(s, @nospecialize(x))
    x isa Symbol && (x = _known_example(s, x))
    x isa Union{_Built,_Example} && return typeof(x.value)
    x isa Union{Number,NamedTuple,Tuple} ? typeof(x) : Any
end

# What `===` between two sides comes to. An abstract type can be a number too, as `Union{Int,Float64}` is. Of a side
# that is one of two things, as a choice can be, an array or a record among them is enough to refuse it.
function _compared_kind(@nospecialize(T))
    T === Union{} && return :unknown
    T <: Number && return :number
    T <: AbstractArray && return :array
    T <: Union{NamedTuple,Tuple} && return :record
    if T isa Union
        kinds = (_compared_kind(T.a), _compared_kind(T.b))
        return :array in kinds ? :array : :record in kinds ? :record : :unknown
    end
    isconcretetype(T) ? :other : :unknown
end

# The words that refuse `written`, a comparison by `op`, whose sides are of the types `T` and `U`, or `nothing` for two
# numbers. `free` is a name that the method does not have, for the advice, or `nothing` inside a function, where no line
# can stand before.
function _identity_refused(op::Symbol, written::Expr, @nospecialize(T), @nospecialize(U), free)
    kinds = (_compared_kind(T), _compared_kind(U))
    kinds === (:number, :number) && return nothing
    said = _text_said(written)
    # `a === b`, or the comparison of the entries of two values, as `a .=== b` and `map(===, a, b)`.
    whole = Meta.isexpr(written, :call, 3) && op in _IDENTITY_COMPARISONS
    given = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), Meta.isexpr(written, :.) ? last(written.args).args : written.args)
    a, b = given[end-1:end]
    if :array in kinds || :record in kinds
        a_kind(kind) = kind === :array ? "an array" : kind === :record ? "a record" : kind === :number ? "a number" : "another value"
        asks = kinds[1] !== kinds[2] ? "$(a_kind(kinds[1])) and $(a_kind(kinds[2]))" : "two $(kinds[1])s"
        words = "`$said` asks whether $asks are one object, and a kernel text has no answer to that: every value is a copy " *
            "here, so after `v = w` the two are equal and are not the same"
        equal(x, y) = _text_said(Expr(:call, _equal_for(op), x, y))
        if kinds === (:record, :record)
            part = whole ? _common_part(T, U) : nothing
            return isnothing(part) ? words :
                "$words. Compare what they hold, field by field, as in `$(equal(part(a), part(b)))`"
        end
        # An array is equal to no number and to no record, so there the words advise nothing.
        (:number in kinds || :record in kinds) && return words
        same = Meta.isexpr(written, :call, 3) ? equal(a, b) : _text_said(_as_equal(op, written))
        return "$words. Compare what they hold, as in `$same`"
    end
    # The first side that is not known to be a number.
    side, kind = kinds[1] === :number ? (b, kinds[2]) : (a, kinds[1])
    shown = whole ? "`$(_text_said(side))`" : "an entry of `$(_text_said(side))`"
    kind === :other && return "`$said`: `$op` is built between two numbers alone, and $shown is none"
    words = "`$said`: `$op` is built between two numbers alone, and the build does not know here whether $shown is a number"
    isnothing(free) || _is_dotted_name(side) ? words : "$words. Give it a name in a line before, as in `$free = $(_text_said(side))`, " *
        "and compare `$free`: where the build has no shape for it, its refusal says how to give one"
end
# `==` for `===` and `.!=` for `.!==`, and the text `map(===, a, b)` or `(===).(a, b)` with it.
_equal_for(op::Symbol) = (op in _DOTTED_IDENTITIES ? (:.==, :.!=) : (:(==), :(!=)))[op in (:(===), :≡, :.===, :.≡) ? 1 : 2]
function _as_equal(op::Symbol, written::Expr)
    args = copy(written.args)
    i = written.head === :. ? 1 : 1 + findfirst(a -> !Meta.isexpr(a, (:parameters, :kw)), args[2:end])
    args[i] = _equal_for(op)
    Expr(written.head, args...)
end
# The words that refuse the text `inside_of`, which hands on `===` or a kernel that compares.
function _handed_refused(@nospecialize(f), @nospecialize(inside_of))
    said = f isa Union{Symbol,Expr} ? "`$(_text_said(f))`" : "a kernel"
    operator = !isnothing(_written_comparison(f))
    "`$(_text_said(inside_of))`: the build does not know what $said is given there, and " *
        (operator ? "it is built between two numbers alone. Write the comparison with its two sides, as in `a === b`" :
            "it compares by `===`, which is built between two numbers alone. Call the kernel by its name, with its arguments")
end
# How to read the first field that two records have, or `nothing` where they share none.
function _common_part(@nospecialize(T), @nospecialize(U))
    isconcretetype(T) && isconcretetype(U) || return nothing
    if T <: NamedTuple && U <: NamedTuple
        theirs = _julia_names(fieldnames(U))
        shared = filter(n -> n in theirs, _julia_names(fieldnames(T)))
        return isempty(shared) ? nothing : x -> Expr(:., x, QuoteNode(first(shared)))
    end
    T <: Tuple && U <: Tuple && fieldcount(T) > 0 && fieldcount(U) > 0 ? x -> Expr(:ref, x, 1) : nothing
end
# A part of the text in the words of a refusal. Julia prints `c ? a : b` as an `if` of five lines, and `a -> 2a` with a
# `begin` around its body. On one line a `do` block has no end between its names and its text, so it is said as the call
# that it is. A draw stands in the text as the call of an update that is named by its form (`_DRAW_METHODS`).
function _text_said(@nospecialize(x))
    choices = Pair{String,String}[]
    function named(y)
        # ReactiveKernels puts a function or a kernel itself into the text of an arm.
        if y isa QuoteNode && !(y.value isa Symbol)
            isnothing(_kernel_equations(y.value)) && !_is_equation(y.value) || return :a_kernel
            return y.value isa Function ? nameof(y.value) : y
        end
        y isa GlobalRef && return _short_names(y)
        y isa Expr || return y
        Meta.isexpr(y, :do) && (Meta.isexpr(first(y.args), :call) ? (y = _do_as_call(y)) : return y)
        y = Expr(y.head, Any[named(a) for a in y.args]...)
        y.head === :call && first(y.args) in values(_DRAW_METHODS) && return _draw_said(y)
        if Meta.isexpr(y, :->, 2)
            names = y.args[1]      # `do a` has the one name in a tuple
            return Expr(:->, Meta.isexpr(names, :tuple, 1) && only(names.args) isa Symbol ? only(names.args) : names, _strip_block(y.args[2]))
        end
        Meta.isexpr(y, :if, 3) && !any(a -> Meta.isexpr(a, :block), y.args) || return y
        push!(choices, "choice_$(length(choices) + 1)_of_the_text" => "($(y.args[1]) ? $(y.args[2]) : $(y.args[3]))")
        Symbol(first(last(choices)))
    end
    said = _statement_said(named(x))
    for (name, choice) in Iterators.reverse(choices)
        said = replace(said, name => choice)
    end
    said
end
# The draw `x` as its author wrote it: its form with the generator, the vector or the count of the call.
function _draw_said(x::Expr)
    given(y) = y === :rng ? x.args[2] : y in (:x, :n) ? x.args[3] : y isa Expr ? Expr(y.head, Any[given(a) for a in y.args]...) : y
    given(Meta.parse(String(first(x.args))))
end

# `a === b` where one of the two names stands for a record of several quantities. That is no value of an equation, so
# it is refused before the equation is built. A named tuple in one quantity has an example, as an array has.
Base.@nospecializeinfer function _kernel_compares_records(s, op::Symbol, written::Expr, @nospecialize(a), @nospecialize(b))
    record(x) = x isa Union{NamedTuple,Tuple} && x !== ()       # `()` is a local, while collecting what an update can write
    record(a) || record(b) || return nothing
    written = _with_texts(s.source.build.frame.written, written)
    throw(ArgumentError(_identity_refused(op, written, _known_type(s, a), _known_type(s, b), nothing)))
end
# `===` that the text hands on. As with every other question, a build without examples asks nothing.
Base.@nospecializeinfer function _kernel_handed_on(s, @nospecialize(f), @nospecialize(inside_of))
    isnothing(s.source.layouts) && return nothing
    throw(ArgumentError(_handed_refused(f, _with_texts(s.source.build.frame.written, inside_of))))
end

"""
Ask of `a === b` or `a !== b` whether both sides are numbers, once the build has an example of every name in them.

`written` is the comparison as the text has it, by the operator `op`. `sides`
are its two sides with `ports` in the place of the quantities `names`, `around`
what it stands in, as `_identities!` gives it, and `place` where the text stands.
"""
Base.@nospecializeinfer function _kernel_identity!(s, op::Symbol, written::Expr, @nospecialize(ports::Tuple), @nospecialize(names::Tuple),
        @nospecialize(sides::Tuple), @nospecialize(around::Tuple), place::_TextPlace)
    ctx = s.source
    isnothing(ctx.layouts) && return nothing
    for i in 1:nfields(names)
        # What is no quantity is refused where the equation reads it.
        getfield(names, i) isa Symbol || return nothing
    end
    written = _with_texts(ctx.build.frame.written, written)
    free = isempty(around) ? _advised_name(written, n -> _declared(ctx, n)) : nothing
    _layout_rule!(_IdentityRule(op, written, _julia_names(ports), sides, around, place, free), ctx, (), names)
end
# A name for a line that the author can write before `written`: none that stands there, and none that is `taken`.
function _advised_name(written::Expr, taken)
    free, used = :t, _syntax_names!(Set{Symbol}(), written)
    while free in used || taken(free)
        free = Symbol(free, :_)
    end
    free
end

# The same questions for one equation of a kernel without methods, where a method takes the kernel in. Its text has the
# names of `_recipe_parameters` for the quantities `inputs`. `taken` says which names the kernel has.
function _recipe_identities!(ctx, recipe, inputs, taken)
    (isnothing(ctx.layouts) || !_recipe_compares(recipe)) && return nothing
    # The build has no example of a cell of a `plate`, nor of a round of a scan.
    cell = _recipe_cell(recipe)
    isnothing(cell) || return _ask_called(cell, Any[], Dict{Symbol,Any}(), nothing)
    params, place, text = _recipe_parameters(recipe), _asked_place(recipe), _asked_text(recipe)
    own = unique!(_equation_names!(Symbol[], text))
    first_around = isempty(own) ? () : ((own, nothing, false),)
    for q in _identities!(_Question[], text, place, first_around; values=Set{Symbol}([params; own]))
        free = q.around === first_around && !(q.op in (:kernel, :handed)) ?
            _advised_name(q.written, n -> taken(n) || n in own) : nothing
        _question_rule!(ctx, q, params, inputs, place, free)
    end
end
# The rule that asks one question of an equation, whose text has the names `params` for the quantities `inputs`.
function _question_rule!(ctx, q::_Question, params, inputs, place::_TextPlace, free)
    q.op === :handed && throw(ArgumentError(_handed_refused(q.written, only(q.sides))))
    q.op === :kernel && return _called_rule!(ctx, q.written, q.around, params, inputs, place)
    _same_everywhere(q.sides...) && return nothing
    asked = _read_by(params, Expr(:tuple, q.sides...), q.around)
    # What is no quantity is refused where the equation reads it.
    all(i -> inputs[i] isa Symbol, asked) || return nothing
    _layout_rule!(_IdentityRule(q.op, q.written, params[asked], q.sides, q.around, place, free), ctx, (), Tuple(inputs[asked]))
end
# Which of `params` the part `x` of an equation reads, itself or in what stands around it. A callable field among the
# inputs of an equation is no quantity, and is not asked for.
function _read_by(params, x, around)
    read = _syntax_names!(Set{Symbol}(), x)
    for part in around
        isnothing(part[2]) || foreach(y -> _syntax_names!(read, y), part[2])
    end
    Int[i for i in eachindex(params) if params[i] in read]
end
# The names that an equation of a kernel gives values itself, each as often as it does: in a line of a block, in a loop
# or as a function with its arguments. The name of a field in `(a=1, b=2)` is none. Those of a generator and of a `let`
# are names there alone, and `_identities!` finds what they are.
function _equation_names!(names, @nospecialize(x))
    x isa Expr && x.head !== :quote || return names
    if x.head === :generator
        term, condition, _, ranges = _generator_parts(x)
        foreach(a -> _equation_names!(names, a), Any[term, condition, ranges...])
        return names
    elseif x.head === :let
        # A function in the head binds its own name there, and a `local` line the names that it gives values. The names
        # that either only reads are those around the `let`.
        own = _let_names(x)
        foreach(line -> Meta.isexpr(line, :(=), 2) && _equation_names!(names, line.args[2]), _let_lines(x))
        foreach(n -> n in own || push!(names, n), _equation_names!(Symbol[], x.args[2]))
        return names
    end
    if x.head === :tuple
        foreach(a -> _equation_names!(names, Meta.isexpr(a, :(=), 2) ? a.args[2] : a), x.args)
        return names
    end
    # `=`, `+=`, `.=` and every other operator with `=`.
    (x.head === :function || endswith(String(x.head), "=")) && _syntax_names!(names, x.args[1])
    foreach(a -> _equation_names!(names, a), x.args)
    names
end

struct _IdentityRule <: Function
    op::Symbol
    written::Expr
    ports::Vector{Symbol}
    sides::Tuple
    around::Tuple
    place::_TextPlace
    free::Union{Nothing,Symbol}
end
function (r::_IdentityRule)(examples)
    env, types = _names_known(r.place, r.ports, examples), Dict{Symbol,Any}()
    _bind_around!(env, types, r.around, r.place)
    refused = _identity_refused(r.op, r.written, _side_type(r.sides[1], env, types, r.place.author),
        _side_type(r.sides[2], env, types, r.place.author), r.free)
    isnothing(refused) || throw(ArgumentError(refused))
    ()
end

# What is known of the names that stand around a part of an equation (`_identities!`), put into `env` and `types`.
function _bind_around!(env::Dict{Symbol,Any}, types::Dict{Symbol,Any}, @nospecialize(around), place::_TextPlace)
    author = place.author
    # Where the block around the text has a `map` or a `sum` of its own, nobody knows what that hands on.
    replaced = any(f -> haskey(place.held, f), _OVER_ENTRIES)
    for part in around
        names, over, whole = _julia_names(Tuple(part[1])), part[2], part[3]
        # All of them are read before a name of this part is there.
        found = Any[]
        for i in eachindex(names)
            if isnothing(over) || i > length(over) || replaced && !whole
                push!(found, _NOTHING_KNOWN)
            elseif whole
                push!(found, _side_known(over[i], env, types, author))
            else
                push!(found, (_layout_range_entry(over[i], env, author),
                    _side_type(Expr(:call, GlobalRef(@__MODULE__, :_one_entry), over[i]), env, types, author)))
            end
        end
        for i in eachindex(names)
            env[names[i]], types[names[i]] = found[i]
        end
    end
end

# What a loop over `xs` hands on, for Julia's inference alone: any of the entries, since it cannot tell which. The type of
# `first(xs)` would say it of a tuple's first part only, as of the number in `(u, w)`.
function _one_entry(xs)
    for x in xs
        Base.inferencebarrier(true)::Bool && return x
    end
    throw(ArgumentError("no entry"))
end

# The type of a side, `Any` where nothing says it. `env` has the examples of the names in it, and `types` the types of
# the names without one. An example says it where the side has a layout, in the first pass or in the second. Of any other
# side Julia's inference says what a function of those names gives. It reads the code and runs nothing.
_side_type(@nospecialize(x), env::Dict{Symbol,Any}, types::Dict{Symbol,Any}, author::Module) =
    last(_side_known(x, env, types, author))
# The example of a side, where there is one, and its type.
function _side_known(@nospecialize(x), env::Dict{Symbol,Any}, types::Dict{Symbol,Any}, author::Module)
    x = _strip_block(x)
    known(n) = env[n] === _unknown_layout ? get(types, n, Any) : Core.Typeof(env[n])
    x isa Symbol && haskey(env, x) && return (env[x], known(x))
    found = _layout_expr(x, env, author)
    found === _unknown_layout && (found = _layout_expr(x, merge(env, Dict{Symbol,Any}(_SECOND_PASS => true)), author))
    found === _unknown_layout || return (found, typeof(found))
    # A name that the equation does not have is one of the module, as a constant's.
    x isa Union{Symbol,Expr} || return _NOTHING_KNOWN
    names = Symbol[n for n in _syntax_names!(Set{Symbol}(), x) if haskey(env, n)]
    f = ReactiveKernels._constructor_closure(author, Expr(:->, Expr(:tuple, names...), x))
    # Julia's world has the function from now on, and this code runs in the world before it.
    T = Base.invokelatest(Base.promote_op, f, Any[known(n) for n in names]...)
    (_unknown_layout, T === Union{} ? Any : T)
end

# ---- `a === b` in a kernel that an equation calls ----------------------------------
#
# ReactiveKernels keeps the equations of its kernels, and runs a kernel as Julia runs a function. So a comparison in it
# has Julia's value for the arrays that the call hands over, which are the method's copies. It is therefore asked like
# one of the method's own, with what the call hands over: each equation of the call's plan in turn, and what each gives
# for the next one. Of a function of Julia nobody has the text here.

# What `f`, the head of a call in an equation at `place`, stands for. ReactiveKernels writes the callable itself into the
# text where it puts a kernel's equations into an arm of a choice or into a function.
function _value_called(@nospecialize(f), place::_TextPlace)
    bound(mod, name) = isdefined(mod, name) ? getglobal(mod, name) : nothing
    f isa QuoteNode && return f.value
    f isa GlobalRef && return bound(f.mod, f.name)
    if Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode && f.args[2].value isa Symbol
        owner, name = _value_called(f.args[1], place), f.args[2].value
        owner isa Module && return bound(owner, name)
        # A kernel in a named tuple, or in a field of another constant. `getproperty` could run code of the author.
        return name in fieldnames(typeof(owner)) && isdefined(owner, name) ? getfield(owner, name) : nothing
    end
    f isa Symbol || return f isa Expr ? nothing : f
    f = _kr_undotted(f)
    haskey(place.held, f) ? place.held[f] : bound(place.author, f)
end

# What ReactiveKernels has of the callable `f`: the recipes that a call can run, its inputs in the order of the call,
# and a function that gives the plan of the call. `nothing` for any other callable. Every kernel has types of its own, and
# `getfield` is compiled for none of them.
struct _KernelEquations
    recipes::Vector{ReactiveKernels.Recipe}
    have::Vector{Any}
    plan::Any
end
function _kernel_equations(@nospecialize(f))
    rk = ReactiveKernels
    f isa rk._KernelPreparedChild && (f = getfield(f, :kernel))
    f isa rk._KernelSignatureCallable && (f = getfield(f, :target))
    have = want = nothing
    if f isa PureKernel
        want = getfield(f, :want)
        want = want isa Symbol ? (want,) : Tuple(want)
        spec = getfield(f, :spec)
        spec isa rk.KernelSpec && all(n -> n isa Symbol, Any[want...]) || return _kernel_equations(getfield(f, :prepared))
        f, have = spec, getfield(f, :have)
    elseif f isa rk.ADDerivativeKernel
        f, want = getfield(f, :spec), (getfield(f, :want),)
    end
    if f isa rk.PreparedKernel
        plan = getfield(f, :plan)::rk.Plan
        return _KernelEquations(plan.recipes, Any[v.name => v for v in plan.have], () -> plan)
    end
    f isa rk.KernelSpec || return nothing
    ports = getfield(f, :ports)
    takes = _julia_names(Tuple(something(have, getfield(f, :have_names))))
    gives = _julia_names(Tuple(something(want, getfield(f, :want_names))))
    _KernelEquations(getfield(f, :graph).recipes, Any[n => ports[n] for n in takes], () -> rk.plan(f; have=takes, want=gives))
end
# An equation of ReactiveKernels as an operation, which keeps its text and the module of that.
_is_equation(@nospecialize(op)) = op isa ReactiveKernels._KernelSourceOp

# Whether a call of `f` runs an equation with `===`, as far as ReactiveKernels has its equations. `seen` holds the
# kernels asked before: a name in an equation can be a value there and a kernel in the module.
function _compares(@nospecialize(f), seen=Base.IdSet{Any}())
    _is_equation(f) && return _text_compares(_without_macros(getfield(f, :source), f), _asked_place(f), seen)
    equations = _kernel_equations(f)
    (isnothing(equations) || f in seen) && return false
    push!(seen, f)
    any(r -> _recipe_compares(r, seen), equations.recipes)
end
_recipe_compares(recipe, seen=Base.IdSet{Any}()) = _compares(_recipe_cell(recipe), seen) ||
    _text_compares(_asked_text(recipe), _asked_place(recipe), seen)
function _text_compares(@nospecialize(x), place::_TextPlace, seen=Base.IdSet{Any}())
    _is_name(x) || return any(a -> _text_compares(a, place, seen), x.args)
    !isnothing(_written_comparison(x)) || !isnothing(_value_compares(_value_called(x, place), seen))
end

# The kernel that a `plate` or a scan runs for each of its cells or rounds, or `nothing`.
function _recipe_cell(recipe)
    op = recipe.op
    (_is_equation(op) || parentmodule(typeof(op)) !== ReactiveKernels || !hasproperty(op, :kernel)) && return nothing
    cell = op.kernel
    cell isa ReactiveKernels.PreparedKernel ? cell : nothing
end
# The module of the text of a recipe, or of an equation as an operation.
_asked_module(recipe::ReactiveKernels.Recipe) = _is_equation(recipe.op) ? _asked_module(recipe.op) : _recipe_module(recipe)
function _asked_module(@nospecialize(op))
    mod = getfield(op, :mod)
    mod isa Module ? mod : Base
end
# The names that an equation captured from the block around its kernel, with the values they have now. One that the block
# can assign again is in a `Core.Box`, and has `_unknown_layout` before its first value. `recipe_source` has the same of a
# recipe, and of an operation only with the number of its arguments, which a question about the operation itself has not.
function _equation_captures(@nospecialize(op))
    held = Dict{Symbol,Any}()
    isnothing(op) && return held
    record = ReactiveKernels._source_record(_is_equation(op) ? getfield(op, :f) : op)
    isnothing(record) && return held
    for (name, value) in pairs(ReactiveKernels._source_captures(record))
        held[name] = value isa Core.Box ? (isdefined(value, :contents) ? value.contents : _unknown_layout) : value
    end
    held
end
# Where the text of a recipe or of an equation stands. The equation has captured each name that it reads of the block
# around the kernel. One that the block gives more than one value is in a `Core.Box`.
_asked_place(recipe::ReactiveKernels.Recipe) = _is_equation(recipe.op) ? _asked_place(recipe.op) : _TextPlace(_asked_module(recipe))
_asked_place(@nospecialize(op)) = _TextPlace(_asked_module(op), _equation_captures(op))

# The text `x` of the equation `op` with what each macro in it stands for, as ReactiveKernels runs it.
function _without_macros(@nospecialize(x), op)
    mod = getfield(op, :mod)
    mod isa Module && _calls_macro(x) ? macroexpand(mod, x) : x
end
_calls_macro(@nospecialize(x)) = x isa Expr && x.head !== :quote && (x.head === :macrocall || any(_calls_macro, x.args))

# The text of an equation of a kernel. Of a bare call `y = g(a, b)` ReactiveKernels keeps `g` itself and not the module
# of the text, so a `g` that compares stands there in the place of its name.
function _asked_text(recipe)
    x = recipe.source
    _is_equation(recipe.op) && return _without_macros(x, recipe.op)
    Meta.isexpr(x, :call) && isnothing(_written_comparison(first(x.args))) &&
        !isnothing(_value_compares(recipe.op)) || return x
    Expr(:call, QuoteNode(recipe.op), x.args[2:end]...)
end

"""
Ask a kernel, where an equation calls it, of each `a === b` in its own equations, once the build has an example of
everything that the call hands over. `call` has `ports` in the place of the quantities, `around` is what it stands in,
as `_identities!` gives it, and `kernel` says in a refusal which kernel it is (`_kernel_said`). For a kernel that is
mapped over slices, `ranks` has the number of axes of each argument, 0 for one that is handed over whole.
"""
struct _CalledRule <: Function
    call::Expr
    ports::Vector{Symbol}
    around::Tuple
    place::_TextPlace
    kernel::String
    ranks::Union{Nothing,Tuple}
end
# A called kernel in the words of a refusal, by the head of its call. It has no name where the text holds the kernel itself.
_kernel_said(@nospecialize(f)) = f isa QuoteNode ? "a kernel that is called here" : "the kernel `$(_text_said(f))`, which is called here"
function (r::_CalledRule)(examples)
    if !isnothing(r.ranks)
        sliced(a, rank) = rank == 0 || a isa AbstractArray && ndims(a) == rank && size(a, rank) > 0
        # The layout of the call refuses anything else (`_MappedLayout`).
        all(i -> sliced(examples[i], r.ranks[i]), eachindex(examples)) || return ()
        examples = Any[rank == 0 ? a : _mapped_slice(a, 1) for (a, rank) in zip(examples, r.ranks)]
    end
    env, types = _names_known(r.place, r.ports, examples), Dict{Symbol,Any}()
    _bind_around!(env, types, r.around, r.place)
    _ask_call(r.call, env, types, r.place, r.kernel)
    ()
end
function _called_rule!(ctx, call::Expr, around, params, inputs, place::_TextPlace)
    asked = _read_by(params, call, around)
    # What is no quantity is refused where the equation reads it.
    all(i -> inputs[i] isa Symbol, asked) || return nothing
    said = _kernel_said(first(call.args))
    _layout_rule!(_CalledRule(call, params[asked], around, place, said, nothing), ctx, (), Tuple(inputs[asked]))
end

# The kernels that an equation of a method calls. Its own comparisons are asked in front of it (`_kr_identities`).
Base.@nospecializeinfer function _called_identities!(ctx, @nospecialize(expressions::Tuple), @nospecialize(ports::Tuple),
        @nospecialize(names::Tuple), place::_TextPlace)
    isnothing(ctx.layouts) && return nothing
    params, inputs, written = _julia_names(ports), Any[names...], ctx.build.frame.written
    # A port that stands for a name of the lowering shows what the author wrote there.
    made = Dict{Symbol,Symbol}(p => n for (p, n) in zip(params, inputs) if n isa Symbol && haskey(written, n))
    said(@nospecialize(x)) = _with_texts(written, _with_names(x, made))
    for x in Any[expressions...]
        _text_compares(x, place) || continue
        own = unique!(_equation_names!(Symbol[], x))
        around = isempty(own) ? () : ((own, nothing, false),)
        for q in _identities!(_Question[], x, place, around; values=Set{Symbol}([params; own]))
            q.asked_before && continue
            q.op === :kernel || (q = q.op === :handed ? _Question(q.op, q.written, (said(only(q.sides)),), q.around, false) :
                _Question(q.op, said(q.written), q.sides, q.around, false))
            _question_rule!(ctx, q, params, inputs, place, nothing)
        end
    end
end

# A kernel of `bindings`, or one of the module, that is the whole right side of a line. `args` are quantities, and
# functions that the call hands it as they are, each in a `QuoteNode`.
Base.@nospecializeinfer function _whole_identities!(ctx, @nospecialize(name), @nospecialize(kernel), @nospecialize(args::Tuple);
        ranks::Union{Nothing,Tuple}=nothing)
    isnothing(ctx.layouts) && return nothing
    f = kernel isa BlackBoxKernel ? getfield(getfield(kernel, :native), :callable) : kernel
    as = _value_compares(f)
    isnothing(as) && return nothing
    params, inputs, call = Symbol[], Symbol[], Expr(:call, QuoteNode(f))
    for a in args, n in (a isa QuoteNode ? (a,) : _source_names(ctx, a))
        n isa QuoteNode && (push!(call.args, n); continue)
        push!(params, Symbol(:given_, length(params) + 1))
        push!(inputs, n)
        push!(call.args, last(params))
    end
    rule = if as === :kernel
        _CalledRule(call, params, (), _TextPlace(@__MODULE__), _kernel_said(something(name, first(call.args))), ranks)
    else
        # `===` itself, given in `bindings`.
        written = Expr(:call, something(name, as), inputs...)
        length(params) == 2 == length(args) || throw(ArgumentError(_handed_refused(as, written)))
        _IdentityRule(as, written, params, Tuple(params), (), _TextPlace(@__MODULE__), nothing)
    end
    _layout_rule!(rule, ctx, (), Tuple(inputs))
end

# The kernel of `call` with what is known of each of its arguments. A call in a called kernel is part of that one.
function _ask_call(call::Expr, env, types, place::_TextPlace, kernel::String)
    given, named, ordered, author = Any[], Dict{Symbol,Any}(), true, place.author
    for a in call.args[2:end]
        for part in (Meta.isexpr(a, :parameters) ? a.args : Any[a])
            if Meta.isexpr(part, :kw, 2)
                named[part.args[1]] = _side_known(part.args[2], env, types, author)
            elseif Meta.isexpr(a, :parameters)
                part isa Symbol && (named[part] = _side_known(part, env, types, author))
            elseif Meta.isexpr(part, :...)
                ordered = false      # which argument holds what is not known from here on
            elseif ordered
                push!(given, _side_known(part, env, types, author))
            end
        end
    end
    _ask_called(_value_called(call.args[1], place), given, named, kernel)
end
function _ask_called(@nospecialize(f), given::Vector{Any}, named::Dict{Symbol,Any}, kernel)
    rk = ReactiveKernels
    if _is_equation(f)
        # One equation, which ReactiveKernels has put into the text of another one. A recipe says how it names its inputs.
        inputs = Tuple(Any[rk.Value(Symbol(:argument_, i), Any) for i in eachindex(given)])
        recipe = rk.Recipe(0, inputs, (), f, 0.0, nothing, false, getfield(f, :source))
        return _ask_equation(recipe, given, kernel)
    end
    equations = _kernel_equations(f)
    plan = equations.plan()
    id(v) = rk.canon_id(plan.graph, v.id)
    known = Dict{rk.ValueId,Any}()
    for (i, (name, v)) in enumerate(equations.have)
        known[id(v)] = i <= length(given) ? given[i] : get(named, name, _NOTHING_KNOWN)
    end
    for r in plan.recipes
        env, types = _ask_equation(r, Any[_port_known(v, get(known, id(v), _NOTHING_KNOWN)) for v in r.inputs], kernel)
        text, author = _asked_text(r), _asked_module(r)
        for (i, v) in enumerate(r.outputs)
            get(plan.producer, id(v), nothing) === r || continue
            known[id(v)] = text isa Union{Expr,Symbol,Number} ?
                _side_known(length(r.outputs) == 1 ? text : Expr(:ref, text, i), env, types, author) : _NOTHING_KNOWN
        end
    end
end
# What a kernel declares of a value, where nothing else says its type.
_port_known(v, known) = known === _NOTHING_KNOWN ? (_unknown_layout, _port_type(v)) : known
# One equation of a called kernel, or of the cell of a `plate`, for which `kernel` is `nothing`, with what is known of each
# of its inputs. Gives that back under the names of its text.
function _ask_equation(recipe, given::Vector{Any}, kernel)
    params, place, text = _recipe_parameters(recipe), _asked_place(recipe), _asked_text(recipe)
    env, types, author = copy(place.held), Dict{Symbol,Any}(), place.author
    for (n, known) in zip(params, given)
        env[n], types[n] = known
    end
    _recipe_compares(recipe) || return env, types
    cell = _recipe_cell(recipe)
    if !isnothing(cell)
        _ask_called(cell, Any[], Dict{Symbol,Any}(), kernel)
        return env, types
    end
    own = unique!(_equation_names!(Symbol[], text))
    made_by(words) = isnothing(kernel) ? words : "$words. The comparison is made by $kernel"
    for q in _identities!(_Question[], text, place, isempty(own) ? () : ((own, nothing, false),); values=Set{Symbol}([params; own]))
        q.op === :handed && throw(ArgumentError(made_by(_handed_refused(q.written, only(q.sides)))))
        inner, kinds = copy(env), copy(types)
        _bind_around!(inner, kinds, q.around, place)
        if q.op === :kernel
            _ask_call(q.written, inner, kinds, place, something(kernel, _kernel_said(q.written.args[1])))
        elseif !_same_everywhere(q.sides...)
            a, b = q.sides
            refused = _identity_refused(q.op, q.written, _side_type(a, inner, kinds, author),
                _side_type(b, inner, kinds, author), nothing)
            isnothing(refused) || throw(ArgumentError(made_by(refused)))
        end
    end
    env, types
end

# ---- The branch ----------------------------------------------------------------

"""
`if`: the arm that the build chooses, or the branch of the run. `leaves` are
the parts of a condition written with `&&` or `||`, each with what the build
knows of it and with its own test: where the build knows all but one of them,
the run tests that one alone.
"""
Base.@nospecializeinfer function _kernel_decide(s, @nospecialize(flag), derived, inverted, @nospecialize(test),
        @nospecialize(yes), @nospecialize(no), @nospecialize(leaves=nothing))
    facts = s.source.build
    if flag isa Bool
        _keep_sizes!(facts)
        return flag ? yes() : no()
    end
    _check_lent(s, flag)
    flag === _not_built || throw(ArgumentError("a kernel branch constant must be a Bool"))
    derived && throw(ArgumentError("a conditional group of equations requires a Boolean construction constant"))
    open = isnothing(leaves) ? Int[] : Int[i for i in 1:nfields(leaves) if getfield(leaves, i)[1] === _not_built]
    if length(open) == 1
        # What the build knows of the other parts decided that this one is the test.
        _, inverted, test = getfield(leaves, only(open))
        _keep_sizes!(facts)
    else
        empty!(facts.reading)
    end
    cond = test()
    facts.depth += 1
    mark = length(facts.changes)
    one = inverted ? no() : yes()
    known = _undo_known!(facts, mark)
    given, first_given = _own_left!(s), _first_given_left!(facts)
    other = inverted ? yes() : no()
    other_known = _undo_known!(facts, mark)
    intersect!(given, _own_left!(s))
    intersect!(first_given, _first_given_left!(facts))
    facts.depth -= 1
    _join_known!(s, known, other_known, _BY_CONDITION)
    foreach(name -> facts.given[name] = facts.depth, first_given)
    # A name that both arms give a value of the method's own has one after them.
    foreach(slot -> _own_given!(s, slot), given)
    Choose(cond, one, other)
end

# `x = c ? a : b`: with a `c` that the build knows, `x = a` or `x = b`; with
# any other, the equation as written.
Base.@nospecializeinfer function _kernel_choice(s, @nospecialize(flag), @nospecialize(yes), @nospecialize(no),
        @nospecialize(written))
    facts = s.source.build
    if flag isa Bool
        _keep_sizes!(facts)
        return flag ? yes() : no()
    end
    _check_lent(s, flag)
    empty!(facts.reading)
    flag === _not_built || throw(ArgumentError(
        "the condition of `c ? a : b` is $(repr(flag)), fixed when the method is built, and is no `Bool`"))
    written()
end

# `on = isnothing(prior)`, which only asks whether a value is there. Where the build knows, the line gives the answer
# itself: the run has no value to ask where none is there, and cannot compare a record with `nothing`. Where the build does
# not know, the run asks, as the line says.
Base.@nospecializeinfer function _kernel_presence(s, @nospecialize(flag), @nospecialize(yes), @nospecialize(no),
        @nospecialize(written))
    facts = s.source.build
    if flag isa Bool
        _keep_sizes!(facts)
        return flag ? yes() : no()
    end
    empty!(facts.reading)
    written()
end
# What `x` asks, as `isnothing(name)`, and what `x` is where that holds: `false` for `!isnothing(name)` and for
# `name !== nothing`. `nothing` where `x` is no such question alone.
function _kr_asks_nothing(x)
    x = _strip_block(x)
    Meta.isexpr(x, :call) || return nothing
    f, args = x.args[1], x.args[2:end]
    if f === :! && length(args) == 1
        inner = _kr_asks_nothing(args[1])
        return isnothing(inner) ? nothing : (inner[1], !inner[2])
    elseif f === :isnothing && length(args) == 1 && _is_dotted_name(args[1])
        return x, true
    elseif f in _IDENTITY_COMPARISONS && length(args) == 2 && :nothing in args && any(_is_dotted_name, args)
        return Expr(:call, :isnothing, args[findfirst(_is_dotted_name, args)]), f in (:(===), :≡)
    end
    nothing
end

# The body of a loop of the run.
function _kernel_enter(s)
    facts = s.source.build
    push!(facts.loops, length(facts.changes))
    facts.depth += 1
    nothing
end
Base.@nospecializeinfer function _kernel_looped(s, ::Nothing, @nospecialize(body))
    _own_left!(s)
    _first_given_left!(s.source.build)
    facts = s.source.build
    known = _undo_known!(facts, pop!(facts.loops))
    facts.depth -= 1
    _join_known!(s, known, empty(known), _BY_LOOP)
    body
end

# ---- Names that hold a value of the build ------------------------------------

"""
`name = true` or `name = false`, where the syntax pass made `name` for a
literal that a call hands to an update, as in `f(x; whole=true)`: the update
that is given the name knows the value, and has one arm of a branch on it. A
name that the author assigns is a value of the run, and so is a parameter that
its update assigns again.
"""
Base.@nospecializeinfer function _kernel_noted(s, name::Symbol, @nospecialize(value), @nospecialize(written))
    value isa Bool || return written()
    # The name of an argument, which one call reads. The value that a method returns goes to a name of the author's.
    haskey(s.arguments, name) && name ∉ _kernel_update(s).returns && return _bind_known!(s, name, _Built(value, true))
    slot = _kernel_target(s, name)
    slot isa Symbol ? _source_literal(s.source, slot, value) : written()
end

# `line` is the author's line where `name` is one that the syntax pass gave (`_said_taker`): no line of the text can assign
# that before, or give it another name.
function _built_refusal(s, name::Symbol, @nospecialize(value), what::String, line::String="")
    taker = "$(_said_taker(s, name, line)) $what under a condition or in a loop that the run decides"
    # Either of the two can be the fixed one: the value that the place holds, or the one that `line` gives.
    throw(ArgumentError(_is_made_name(s, name) ? "$taker, and one of the two values there is fixed when the method is " *
        "built, as `nothing`, or has a part that is. Which of the two stands there is decided when the method is built. " *
        "Give that place values of the run alone" :
        "$taker, and whether `$name` is $(repr(value)) is decided when the method is built; assign it before the condition " *
        "or the loop, or give the two cases two names. What stands after a `return` or a `continue` that the run can take is " *
        "under a condition"))
end

"""
`name = nothing`, and a name that takes a value fixed at build from another,
in the equations of a state: the name is the state's, for every method.

In an update the name holds the value for the lines that every way of the run
reaches through this one (`_bind_known!`, kernel_known.jl). `line` is the
author's line where `name` is one that the syntax pass gave.
"""
Base.@nospecializeinfer function _kernel_bind!(s, name::Symbol, @nospecialize(value), derived::Bool=false, line::String="")
    new = _Built(value)
    derived || return _kernel_there(s, name) === new ? Sequence() : _bind_known!(s, name, new, line)
    _kernel_ref(s, name) === new && return Sequence()
    s.source.build.depth > 0 && _built_refusal(s, name, value, "takes $(repr(value))", line)
    s.records[name] = new
    Sequence()
end

# The build is told the names in which the syntax pass holds what a call reads before a step, and those among them
# that hold a name where the text keeps a name: an argument of an update, a field of a named tuple and a value of a
# `return` of several values (`_hold_name!`).
Base.@nospecializeinfer function _kernel_early!(s, @nospecialize(names::Tuple), @nospecialize(kept::Tuple)=())
    frame = s.source.build.frame
    union!(frame.early, _julia_names(names))
    union!(frame.kept, _julia_names(kept))
    nothing
end
# What a name of `kept` stands for, held before a later step from a name that stood for `value`. Julia hands on the same
# object where the name is a record, a stream, a state or a function, so the held name stands for that itself: a draw
# or a write between the hold and the call is seen through it, as through the name. So it is with another value that has
# fields, as a Cholesky factor: a write of the call into a field is the caller's (`_check_held_copy`). A value fixed
# at build is itself (`_kernel_bind!`). A name that the method has no quantity for has no value to copy: a function of
# `bindings`, or an update that is handed on. A number or an array of the run is copied, as every other held value is:
# `false`.
Base.@nospecializeinfer function _kernel_keeps(s, @nospecialize(value))
    value isa Symbol || return _holds_record(value) || value isa Union{_Built,_KernelWhole}
    value === :self || !_declared(s.source, value) || !isnothing(_whole_type(s.source, value)) || _has_fields(s.source, value)
end
# Whether the quantity `x` holds a value with fields that is no number, array or tuple. It is known by an example alone:
# `false` where the equations written so far give none. The second pass is asked where the first has no answer, as for
# the numbers under names that a function returns.
function _has_fields(ctx, x::Symbol)
    found = _layout_found(ctx, x; again=true)
    isnothing(found) && return false
    T = typeof(something(found))
    isstructtype(T) && fieldcount(T) > 0 && !(T <: Union{Number,AbstractArray,Tuple})
end

"""
Ask whether what the call gets for `name`, which stands before the later step `step` in one expression, is what Julia
hands on. `values` are the value that the name stands for and those of what holds it, and `collected` has the quantities
that the step can write. The rest is what the syntax pass found (`_asked_beside`).

- **`assigned`:** the step gives the name another value on some path, and writes into the old one at most where that is
  a record. A number or an array that is held is the value from before, which is Julia's. The hold of a record is a
  copy, and what the step or the call writes into the record would be lost or would come too late. It is refused.
- **`unread`:** the pass cannot say what the step does to the value, so whatever the step can write counts. So it is with
  `as_own` where the name stands for a state that this one holds and that has an update of its own by a name of this one's
  (`_runs_theirs`).
- **`handed`:** the step gives the name to an update whose text the pass does not have. That can write into an array, and
  then the step counts with what it writes into the values that it was given (`reach` in `_Writes`).
- **Otherwise** the pass has read what the step does under this name, and what counts is what the step writes under one of
  `others` that stands for the same value: a record under a second name, an input of a held state.

What counts can be a write into the value, which Julia's call sees, or a new value, which it does not. A held copy
(`held`) has neither. That is right for a number, and for an array or a record that is only computed anew by an
equation. A record that the call has as itself is right where the step leaves one of its fields alone and no equation
computes another anew from what the step writes outside the record, and a state always. Anything else is refused.

With `held === :result` the call does not get the name's value but `result`, which holds what `call` returned for it, as
`keep(m)` does. That can be the value itself. A number is one of its own, and so are several numbers in a tuple, and in a
named tuple that by its fields can be neither the value nor a part of it. Anything else is refused.

With `held === :late` or `:moved` the pass took the step for a call that changes nothing (`_late_beside`).

With `held === :onto` the name is the target of a copy (`_copied_onto!`) and stands as itself, as with `:name`, and with
`:onto_copy` it is held as with `:copy`. The refusal then names another way out. The same with `:fill` and `:fill_copy`,
where the line writes the entries of the name's array (`_filled_beside!`). What the step writes into that array is no matter
there, since the line writes after it, and only another array counts (`_Writes`). With `:fill_maybe` some paths of the step
give the name another array and the others leave it alone. What the step writes says whether the build has one of the first.
"""
Base.@nospecializeinfer function _kernel_beside(s, collected::_Writes, @nospecialize(name), @nospecialize(values::Tuple),
        held::Symbol, unread::Bool, as_own::Bool, handed::Bool, through::Bool, assigned::Bool, @nospecialize(others::Tuple), step::String,
        @nospecialize(result=nothing), call::String="")
    value = getfield(values, 1)
    held in (:late, :moved) && return _late_beside(s, collected.slots, name, value, held, step)
    filled = held in (:fill, :fill_copy, :fill_maybe)
    writes = filled && !through ? collected.anew : collected.slots
    instead = held in (:onto, :onto_copy) ? _say_copy_after(name) : filled ? _say_fill_after(name) : _say_which(name)
    maybe = held === :fill_maybe
    held = held in (:onto, :fill, :fill_maybe) ? :name : held in (:onto_copy, :fill_copy) ? :copy : held
    # An update or a function that is handed on is no quantity, and no step changes what the build fixed. One that
    # assigns a name of `constants` is refused by itself (`_kernel_unfixed`).
    value isa Union{Symbol,_Part,Tuple,NamedTuple,_KernelWhole} || return nothing
    value isa Symbol && _constant_value(s, value) !== _not_built && return nothing
    # A number or an array of the run, which a hold copies. That can ask an equation for its shape again, so it is asked
    # only where it matters.
    is_of_run() = value isa Symbol && !_kernel_keeps(s, value)
    words = filled ? "a line writes into the array that `$name` has before the later step `$step` of the line, which " :
        "`$name` is read before the later step `$step` of the same statement, which "
    assigned && !maybe && (held === :no || !is_of_run()) && throw(ArgumentError(words * "gives the name another value, and " *
        "`$name` holds a named tuple, a stream or a state here; " * instead))
    # A state, this one or one that it holds, is given no other value: what a step writes, the call sees through it.
    held in (:no, :name) && (value === :self || value isa _KernelWhole || _on_held_state(s, (value,))) && return nothing
    # What the build fixed is no value of the name.
    held === :result && result isa _Built && return nothing
    of_call = held === :result
    slots, whole = _slots_of(s, value), _wholes(s.source)
    counts = unread || maybe || as_own && _runs_theirs(s, values) ? writes : _written_as(writes, others, slots, whole)
    # An array has one place, so a line of the update that writes into it is there among the writes under the name itself.
    into = handed && !filled && any(in(collected.reach), slots) && is_of_run()
    into && (counts = union(counts, intersect(collected.reach, slots)))
    isempty(counts) && return nothing
    of_run = !of_call && is_of_run()
    # A place that keeps a name has the record, the stream or the state itself (`_kernel_keeps`).
    copied = held === :copy || of_call || held === :name && of_run
    partly = _partly_written(whole, counts)
    assigned_anew(slot) = any(in(counts), _slot_and_holders(whole, slot))
    written(slot) = slot in partly || assigned_anew(slot)
    # An equation computes the name anew from what the step writes: in Julia that is another value, and the call has the
    # old one, as a copy does. A field of the name itself is no such value: where the step writes one, the call sees it and
    # what follows from it. `through`: an equation can hand another value on as it is, so a write into that one is a write
    # into this one.
    beyond = setdiff(counts, slots)
    computed = (!copied || through) &&
        any(slot -> !written(slot) && _kernel_affected(s.source, slot, beyond, whole), slots)
    # A result that can be any quantity of the state, for which the name is the state itself.
    any_quantity = of_call && (value === :self || value isa _KernelWhole)
    computed || any_quantity || any(written, slots) || return nothing
    # Where the name stands as it is, the call reads the array after the step, with what the step wrote into it.
    into && !copied && !computed && isdisjoint(collected.anew, slots) && return nothing
    # An assignment gives a record all its fields. A step that leaves one of them alone writes into the record, and the
    # call, which has the record itself, sees that.
    !computed && !copied && _kernel_keeps(s, value) && !all(assigned_anew, slots) && return nothing
    if held === :result
        words = "`$call` is computed before the later step `$step` of the same statement, which can write into `$name`, and " *
            "what `$call` gives can be the value of `$name` itself, where Julia's call sees the write; write the step in a " *
            "statement before this one"
        asked, or_copied = (result, value), ", or `copy($call)` for the value from before the step"
    else
        words *= (filled ? "can give the name another array; " : "can write into it or give the name another value; ") * instead
        asked, or_copied = copied && of_run ? (value,) : (), ""
    end
    asked = filter(x -> x isa Symbol && x !== :self, asked)
    isempty(asked) && throw(ArgumentError(words * or_copied))
    # Whether one of them is a number is known with the layouts.
    _layout_rule!(_BesideRule(words, or_copied), s.source, (), asked)
end
# The pass reads the calls of some of Julia's functions itself (`_READ_BY_NAME`), and `names` are those that a text has.
# `theirs` is what the pass took each for, and `place` has what the block around the text gives it. `bindings` goes first.
# `text` names the update or the state for the refusal.
Base.@nospecializeinfer function _kernel_reads_julia(s, text::String, @nospecialize(names::Tuple), @nospecialize(theirs::Tuple),
        place::_TextPlace)
    for i in 1:nfields(names)
        name = getfield(names, i)::Symbol
        bound = _kernel_has_binding(s, name)
        given = bound ? getfield(s.bindings, _kernel_called(s, name)::Symbol) : get(place.held, name, _not_built)
        (given === _not_built || given === getfield(theirs, i)) && continue
        getfield(theirs, i) isa Type && throw(ArgumentError(
            "$text uses Julia's type `$name`, but " * (bound ? "`bindings` gives" : "the block around the text gives") *
            " that name another value. Give that one another name"))
        throw(ArgumentError(
            "$text calls `$name`, and this package reads that call as one of the function that Julia has under the name: when " *
            "the call runs and what it hands on follow from what that function does. Here " *
            (bound ? "`bindings` gives" : "the block around the text gives") * " the name `$name` another value. Give that " *
            "one another name"))
    end
end
# The call `step` has the name of a method of this state that changes nothing, and it can run one of a state that this one
# holds (`_can_run_held`). What stands before it in the expression is read after it: `name`, which stands for `value`
# (`:late`). Or Julia would not run it once in front of the line (`:moved`). Where the method that runs writes nothing,
# or nothing that `value` is computed from, that is all the same.
Base.@nospecializeinfer function _late_beside(s, writes::Set{Symbol}, @nospecialize(name), @nospecialize(value), held::Symbol,
        step::String)
    isempty(writes) && return nothing
    words = "`$step` runs a method of a state that this one holds, which draws or writes. "
    held === :moved && throw(ArgumentError(words * "It stands in a loop, a function or a chained comparison of an " *
        "expression, where Julia can run it more than once or not at all; write the call in a statement of its own"))
    value isa Union{Symbol,_Part,Tuple,NamedTuple,_KernelWhole} || return nothing
    value isa Symbol && value !== :self && _constant_value(s, value) !== _not_built && return nothing
    slots, whole = _slots_of(s, value), _wholes(s.source)
    changes(slot) = any(in(writes), _slot_and_holders(whole, slot)) || _kernel_affected(s.source, slot, writes, whole)
    any(changes, slots) || return nothing
    throw(ArgumentError(words * "`$name` can be read before it in the same expression and would have the value from after it; " *
        "compute what reads `$name` in a statement before this one"))
end
# The quantities that `value` stands for, what a name reads. A field that no line has read yet is a part of a value of
# which the build may know nothing, and then a write into that value can be one into the field (`_kernel_peek`).
Base.@nospecializeinfer function _slots_of(s, @nospecialize(value))
    found = _no_writes()
    _kernel_write!(found, value isa _KernelWhole ? value.scope.groups : value === :self ? s.groups : value)
    union!(found.slots, found.open)
end
# The quantity `slot`, and the named tuples that it is a field of, one in the other.
function _slot_and_holders(whole::Dict{Symbol,Symbol}, slot::Symbol)
    found = Symbol[slot]
    while haskey(whole, slot) && whole[slot] ∉ found
        slot = whole[slot]
        push!(found, slot)
    end
    found
end
# What the name `root.field` stands for that a step writes or hands on, for `others` above. The pass reads every arm of
# the step's text, so the name can be one that this build does not have: `()`. The text of the step is asked for what it
# reads where it is built, and not here. An update that the name holds can be a method of the state, which writes any of
# the state's fields.
function _kernel_other(s, root::Symbol, fields::Symbol...)
    # An argument that is a held state has the records that the state made so far (`_kernel_ref`).
    x = haskey(s.arguments, root) ? _kernel_ref(s, root) : _kernel_named(s, root)
    x isa Union{_KernelRoutine,_KernelLayer,_MemberMethod} && return :self
    for field in fields
        x = x === :self ? _kernel_named(s, field) : x isa _KernelWhole ? _kernel_named(x.scope, field) :
            x isa NamedTuple ? (isdefined(x, field) ? getfield(x, field) : ()) :
            x isa Union{Symbol,_Part} ? _kernel_peek(s, x, field) : ()
    end
    x
end
# Those of `writes` that are, or are a field of, what one of `others` stands for. Such a name can be a part of a named
# tuple that has no quantity so far (`_Part`). Of a named tuple that also holds the name asked about, whose quantities are
# `slots`, that is another field. A state that was handed whole has every quantity.
Base.@nospecializeinfer function _written_as(writes::Set{Symbol}, @nospecialize(others::Tuple), slots::Set{Symbol},
        whole::Dict{Symbol,Symbol})
    around = Set{Symbol}()
    foreach(slot -> union!(around, _slot_and_holders(whole, slot)[2:end]), slots)
    found = Set{Symbol}()
    for i in 1:nfields(others)
        _name_slots!(found, getfield(others, i), around) || return writes
    end
    Set{Symbol}(n for n in writes if any(in(found), _slot_and_holders(whole, n)))
end
# The quantities that `x` stands for, for `_written_as`: `false` where they are all that a state has.
Base.@nospecializeinfer function _name_slots!(found::Set{Symbol}, @nospecialize(x), around::Set{Symbol})
    (x === :self || x isa _KernelWhole) && return false
    if x isa Symbol
        push!(found, x)
    elseif x isa _Part
        x.of in around || push!(found, x.of)
    elseif x isa Union{Tuple,NamedTuple}
        for i in 1:nfields(x)
            _name_slots!(found, getfield(x, i), around) || return false
        end
    end
    true
end
Base.@nospecializeinfer function _on_held_state(s, @nospecialize(values::Tuple))
    for i in 1:nfields(values)
        value = getfield(values, i)
        value isa NamedTuple && !isnothing(_kernel_held(s, value)) && return true
    end
    false
end
# Whether one of `values` is a state that this one holds with an update that has the name of one of this state's: a call by that
# name on the held state runs the held state's own (`_kernel_callee`).
Base.@nospecializeinfer function _runs_theirs(s, @nospecialize(values::Tuple))
    for i in 1:nfields(values)
        value = getfield(values, i)
        held = value isa NamedTuple ? _kernel_held(s, value) : nothing
        isnothing(held) || isdisjoint(keys(getfield(last(held).state, :methods)), keys(s.methods)) || return true
    end
    false
end
struct _BesideRule <: Function
    words::String
    or_copied::String      # what else can be written where the build knows a shape for the result of a call
end
# The build copies no result without a shape. The way out that is left gives a function that makes a new value of what it reads
# another argument than the line did, so the words say it.
const _READS_THE_STEP = ", and the call then reads what the step wrote"
function (r::_BesideRule)(examples)
    any(_only_numbers, examples) && return ()
    known = all(_layout_known, examples)
    known && length(examples) == 2 && _is_apart(examples...) && return ()
    throw(ArgumentError(r.words * (known || isempty(r.or_copied) ? r.or_copied : _READS_THE_STEP)))
end
# Whether the result `x` of a call shares nothing with `of`, which the call was given or can read: it holds no array, and by
# its type it is not `of` and neither of the two is a part of the other.
Base.@nospecializeinfer _is_apart(@nospecialize(x), @nospecialize(of)) = _holds_no_array(typeof(x)) &&
    !_can_have(typeof(x), typeof(of)) && !_can_have(typeof(of), typeof(x))
# What a function of Julia returns for an array has no layout. Where a later step can write into that array, this is said
# before the missing layout is: a line with the step in front of it needs none.
function _ask_before_the_stop(layouts, missing::Vector{Int})
    known(n) = haskey(layouts.values, n)
    for (i, rule) in enumerate(layouts.rules)
        rule.infer isa _BesideRule && !isempty(rule.infer.or_copied) && !iszero(missing[i]) &&
            all(known, Iterators.drop(rule.inputs, 1)) || continue
        rule.infer(Any[known(n) ? layouts.values[n] : _unknown_layout for n in rule.inputs])
    end
end
_only_numbers(@nospecialize(x)) = x isa Number || x isa Tuple && all(_only_numbers, x)

"""
Whether the call of `name`, an update or, with `update === false`, a function, can return what it is given at `at`, a place
or a keyword, or hold it. An update has its text read where it is defined, and a kernel, of the module or of `bindings`, has
its equations. Of any other function nobody has the text here, so it can. `on` is the first argument of an update: on a state
that this one holds, the call runs that state's update, for which the first argument is the state itself. With
`update === :held` no other update counts: the syntax pass has read the text of this state's own. With `update === :bound`
only a function of `bindings` or of the block around the text counts: what Julia has under the name returns a new value.
`outer` is what the name stands for around the text (`_kernel_outer`), and with `:bound` what the block alone gives it.
`asked` holds the updates and kernels that are being asked, one inside the other: one that calls itself hands on nothing by
that call that it does not hand on by another way.
"""
Base.@nospecializeinfer function _kernel_hands_on(s, name::Symbol, update::Union{Bool,Symbol}, @nospecialize(outer),
        @nospecialize(on), @nospecialize(at), asked::Vector{Any}=Any[])
    if update in (false, :bound)
        # The call looks a name up in `bindings` first and around the text second (`_kernel_named_call`).
        bound = _kernel_has_binding(s, name)
        bound || update === false || outer !== _not_built || return false
        return _equations_hand_on(bound ? getfield(s.bindings, _kernel_called(s, name)::Symbol) :
            _kernel_of_module(s, outer, name), at, asked)
    end
    f = _kernel_callee(s, name, outer, on)
    f isa _MemberMethod ? _member_hands_on(f, at, asked) : update === true && _routine_hands_on(s, f, at, asked)
end
# An update of a held state has the state itself in the place of its first argument.
_member_hands_on(f::_MemberMethod, @nospecialize(at), asked::Vector{Any}) =
    _routine_hands_on(f.scope, f.routine, at === 1 ? :__self__ : at isa Int ? at - 1 : at, asked)
# Whether `x`, what a name stands for, is a tuple or a named tuple, whose entries a function can hand on.
Base.@nospecializeinfer function _kernel_has_entries(s, @nospecialize(x))
    x isa Symbol && x !== :self || return true
    haskey(s.source.types, x) && return s.source.types[x] <: Union{Tuple,NamedTuple}
    found = _declared(s.source, x) ? _layout_found(s.source, x) : nothing
    !isnothing(found) && something(found) isa Union{Tuple,NamedTuple}
end
Base.@nospecializeinfer function _routine_hands_on(s, @nospecialize(f), @nospecialize(at), asked::Vector{Any})
    # One that a holder gave to this state runs in the holder's scope, and one that was left out returns nothing.
    f isa _GivenMethod && return _routine_hands_on(f.scope, f.routine, at, asked)
    f isa _NoUpdate && return false
    f isa _KernelRoutine || return true
    name = at isa Int ? get(f.positional, at, nothing) : at
    # A text that calls `next` is read in two ways, and which one runs is not asked here.
    isnothing(name) || _gives_back(s, f.gives, name, asked) ||
        (f.layered isa _KernelRoutine && _gives_back(s, f.layered.gives, name, asked))
end
# Whether the update can return what it was given as `name`. The calls in its text are looked up as where that is built: in
# the scope `s`, without the names that the caller's arguments have.
Base.@nospecializeinfer function _gives_back(s, gives::_Gives, name::Symbol, asked::Vector{Any})
    at = findfirst(==(name), gives.names)
    isnothing(at) && return false
    any(a -> a[1] === gives && a[2] === name, asked) && return false
    push!(asked, (gives, name))
    inside = isempty(gives.calls) ? s : _kernel_subscope(s, Dict{Symbol,Any}(), nothing)
    answer = _comes_back(gives.table, at, function (i)
        f, update, on, place = gives.calls[i]
        update in (true, :held) || return _kernel_hands_on(inside, f, update, _outer_of(gives, f, update), nothing, place, asked)
        # What `on` stands for depends on the call of this update. It can be any state that one of the method holds, and an
        # update `f` of that state then runs.
        of_state = false
        for (_, member) in (isnothing(on) ? () : s.source.build.held_states)
            methods = getfield(member.state, :methods)
            isdefined(methods, f) || continue
            of_state = true
            _member_hands_on(_MemberMethod(member.scope, getfield(methods, f)), place, asked) && return true
        end
        update === true || return false
        other = _routine_by_name(inside, f, _outer_of(gives, f, update))
        isnothing(other) ? !of_state : _routine_hands_on(inside, other, place, asked)
    end)
    pop!(asked)
    answer
end
# The same for a kernel of ReactiveKernels, whose plan has its equations in their order: an equation hands on an input
# that its text can give back, and its results can then be that input.
Base.@nospecializeinfer function _equations_hand_on(@nospecialize(f), @nospecialize(at), asked::Vector{Any})
    equations = isnothing(f) ? nothing : _kernel_equations(f)
    isnothing(equations) && return true
    place = at isa Int ? at : findfirst(h -> first(h) === at, equations.have)
    place isa Int && place in eachindex(equations.have) || return true
    any(a -> a[1] === f && a[2] === place, asked) && return false
    push!(asked, (f, place))
    plan = equations.plan()
    id(v) = ReactiveKernels.canon_id(plan.graph, v.id)
    can_be = Set{Any}([id(last(equations.have[place]))])
    for r in plan.recipes
        given = Symbol[n for (n, v) in zip(_recipe_parameters(r), r.inputs) if id(v) in can_be]
        !isempty(given) && _equation_hands_on(r, given, asked) && union!(can_be, Any[id(v) for v in r.outputs])
    end
    pop!(asked)
    any(v -> id(v) in can_be, plan.want)
end
# `given` are the names in the text that stand for the input. A `plate` and a scan make new arrays.
function _equation_hands_on(recipe, given::Vector{Symbol}, asked::Vector{Any})
    isnothing(_recipe_cell(recipe)) || return false
    text, place = _asked_text(recipe), _asked_place(recipe)
    text isa Union{Expr,Symbol} || return !(text isa Number)
    author = place.author
    # Of a bare call, as `y = sum(v)`, ReactiveKernels keeps the function and not the module of the text.
    if !_is_equation(recipe.op)
        f = Meta.isexpr(text, :call) ? first(text.args) : nothing
        f isa Symbol && any(m -> isdefined(m, f) && getglobal(m, f) === recipe.op, (Base, LinearAlgebra)) || return true
        author = LinearAlgebra
    end
    s = _SyntaxScope(author, [_recipe_parameters(recipe); collect(Symbol, keys(place.held))])
    table, calls = _way_table([Any[w.calls for w in _ways(s, text) if first(_name_parts(w.name)) in given]])
    _comes_back(table, 1, i -> _module_hands_on(s, calls[i], asked))
end
# The same for a call in the text of an equation, by what the module of that text has under its name. The equations of a
# kernel see nothing of `bindings`. An equation can be given a function under a name of its own, and then can be anything.
_module_hands_on(s, arm::Pair, asked::Vector{Any}) = true
function _module_hands_on(s, (f, update, on, at)::Tuple, asked::Vector{Any})
    update in (nothing, :bound) && return false
    f ∉ s.formals && update === false || return true
    _equations_hand_on(_named_there(s.caller, f), at, asked)
end

# Julia reads `names` and `heads` before a later step of the same statement, and the module of the text defines each of
# them. The text does not say that one is a quantity, so the syntax pass left it where it stands (`_hold!`). There the
# equation reads one of `names` after the step, and one of `heads`, the names in the head of a call, from the module.
# `build` builds the step, and `collect!` puts the quantities that it can write into a set. A name that is a quantity here, as
# one of another state of the build is, and that changes with them is refused (`_asked_twice`).
Base.@nospecializeinfer function _kernel_unheld(@nospecialize(build), @nospecialize(collect!), s, @nospecialize(names::Tuple),
        @nospecialize(heads::Tuple))
    # What each name stands for before the step, which can give it another value.
    before(name) = (slots = Set{Symbol}(); _kernel_write!(slots, _kernel_ref(s, name)); name => slots)
    read = Pair{Symbol,Set{Symbol}}[before(name) for name in _julia_names(names)]
    called = Pair{Symbol,Set{Symbol}}[before(name) for name in _julia_names(heads)]
    said(name) = "`$name` is read before a later step of the same statement, and that step can change it. `$name` is a " *
        "quantity of this method, and the module of the text defines the name too. The text does not say which of the two it "
    _asked_twice(build, collect!) do writes
        whole = _wholes(s.source)
        changes(slots) = any(slot -> _kernel_affected(s.source, slot, writes.slots, whole), slots)
        for (name, slots) in read
            changes(slots) && throw(ArgumentError(said(name) * "reads, so the build would compute with the value after the " *
                "step. Give the value a name in a statement before it, as in `before = $name`"))
        end
        for (name, slots) in called
            changes(slots) && throw(ArgumentError(said(name) * "reads in the head of a call, and the build would take the " *
                "module's. Call a function of the module that takes `$name` as an argument, in a statement before it"))
        end
    end
end

# The build is told the names in which the syntax pass holds what an argument of a call made itself, as the result of
# `g(x)` in `f!(g(x))`, the literal in `f!((; a=1.0))` and the copy in `f!(copy(x))`. Nobody else holds such a value, and
# where `g(x)` can be `x` itself, an update that writes it is refused (`_kernel_tells_no_part`). So one that is told such a
# value loses nothing of a caller's where it gives the name of its argument another value (`_check_told_unknown`,
# `_made_anew`). The frame keeps the names with the table in which the update's scope has
# what they stand for, a quantity or a record: the call of a held state's update is built in that state's scope,
# which does not have them.
Base.@nospecializeinfer function _kernel_made!(s, @nospecialize(names::Tuple))
    push!(s.source.build.frame.made, (s.arguments, _julia_names(names)))
    nothing
end
# Whether `value`, a quantity or a record, is what an argument of a call made itself in the update of `frame`.
Base.@nospecializeinfer function _made_by_call(frame::_BuildFrame, @nospecialize(value))
    for (arguments, names) in frame.made, n in names
        get(arguments, n, nothing) === value && return true
    end
    false
end

# A parameter that the call leaves out and whose default is `nothing`: the name is `nothing` in that
# update, until the update assigns it (`_kernel_target`).
function _kernel_absent!(s, name::Symbol)
    frame = s.source.build.frame
    haskey(frame.homes, name) || (frame.homes[name] = _BoundName(get(s.arguments, name, nothing), s.source.build.depth))
    s.arguments[name] = _Built(nothing)
    Sequence()
end

# What the build knows of a name, no text writes while the method runs. `held` is what `name` stands for
# where it is written (`_kernel_ref`): the quantity that `_kernel_static` asks `constants` about, so a
# parameter that was handed a name of `constants` is asked as that name is. A quantity that is the one of
# a name which an equation of the state fixed is that equation's, reached by another name of `groups`
# (`_kernel_fixed_at`). The build's own literal for a name of `constants` does not come here
# (`_read_quantity`, `_kernel_expand`). `more` is what the refusal says after these words where the write
# is one of several that a single statement makes (`_kernel_copy_asked`).
Base.@nospecializeinfer function _kernel_unfixed(s, name::Symbol, @nospecialize(held), more::String="")
    held isa _Built && throw(ArgumentError(
        "$(_said_name(s.source, name)) is $(repr(held.value)), fixed when the method is built, and takes a value of the run here; " *
        "give the value of the run another name" * more))
    held isa Symbol || return held
    fixed = _kernel_fixed_at(s, held)
    isnothing(fixed) || _kernel_unfixed(s, name, fixed, more)
    value = _constant_value(s, held)
    value === _not_built && return held
    throw(ArgumentError(
        "$(_said_name(s.source, name)) takes a value of the run here, and `constants` gives " *
        (held === name ? "it" : "$(_said_name(s.source, held)), which it stands for here,") *
        " as $(repr(value)), fixed when the method is built: " *
        "the build decides by that value, so no update assigns the name. Give the value of the run another name" * more))
end

# What an equation of the state fixed under a name whose quantity is `slot`, or `nothing`. The records are
# by the names of the state, and a quantity is spelt as its name only where `groups` gives the name no
# other: in a state that another state holds, every name has a quantity of the holder's
# (`_kernel_instance!`). So the records are not asked by the spelling of a quantity. Asked so, a held
# state that fixed `mode` and was given its holder's quantity `mode` under another name was refused the
# write to that other name.
function _kernel_fixed_at(s, slot::Symbol)
    for (n, fixed) in s.records
        fixed isa _Built && _record_get(s.groups, n, n) === slot && return fixed
    end
    nothing
end

# `t.field = value`: the record `base` whose field is written. Where the update was given the state whole
# (`__self__`), `field` is a name of the state, and a field of a table of `constants` is that table's.
# The question goes to what the name stands for where it is written (`_kernel_own`): what an equation of
# the state fixed, or the quantity of the name. In a text that is read as an extension's the reader is
# asked first, as for the name alone, and a field of a held state is that state's slot (`passes_record`),
# which a name of `constants` with the field's spelling (`record`) says nothing about.
#
# Where `t` is the record of a state that another state holds, the field is a name of the held state, and
# that state's own scope is asked (`_kernel_held`): there an equation of the held state fixed the name, or
# the name stands for one of `constants` that the state was given. The text that writes has the record's
# quantity for the field and no name of its own for it: it is the holder's, or a free update that was
# handed the record.
Base.@nospecializeinfer function _kernel_whole(s, @nospecialize(base), field::Symbol)
    if base isa NamedTuple
        # The line gives the field of a copy a value of the run, so the name has a quantity from here on (`_kept_built`).
        slot = isdefined(base, field) ? getfield(base, field) : nothing
        slot isa Symbol && _note_kept_given!(s, slot)
        held = isdefined(base, field) ? _kernel_held(s, base) : nothing
        if !isnothing(held)
            name, member = held
            _check_told_write(name, member, field)
            fixed = get(member.scope.records, field, nothing)
            _check_written_whole(member.scope, field)
            _kernel_unfixed(member.scope, Symbol(name, :., field), fixed isa _Built ? fixed : getfield(base, field))
        end
        isdefined(base, field) && _check_owned_record(s.source, getfield(base, field))
        return base
    end
    # The state that handed itself to an update of a state it holds: the name is asked in the scope in which
    # `__self__` was written, as the read of the field is (`_KernelWhole`).
    if base isa _KernelWhole
        _check_written_whole(base.scope, field)
        _kernel_unfixed(base.scope, field, _kernel_own(base.scope, field))
        return base
    end
    base isa Symbol || return base
    _check_owned_write(s.source, base)
    if base === :self
        _check_written_whole(s, field)
        _kernel_unfixed(s, field, _kernel_own(s, field))
    else
        table = get(s.records, base, nothing)
        table isa NamedTuple && isdefined(table, field) && getfield(table, field) isa _Built &&
            _kernel_unfixed(s, Symbol(base, :., field), getfield(table, field))
    end
    base
end

# The state held in this method whose record is `record`, as its name where it is held => the state as it
# is held (`_KernelMember`), or `nothing` for a record of another kind. The build keeps every held state of
# the method (`_BuildFacts`), since a record is handed on: to a free update, and to an update of another
# held state, whose scope does not hold this one. Two held states with the same names for the same
# quantities have one record, and this gives the first. For a field that is read, written or copied that
# is right: they own no field, so no equation of theirs fixed one, and what `constants` gives is asked by
# the quantity. For the call of an update it is not. A call knows a state by the names that its text gives
# it (`_kernel_handing`), and comes here only with a record that reached it with no name of a state: there
# it is refused where the two states have different texts (`_check_one_held`).
Base.@nospecializeinfer function _kernel_held(s, @nospecialize(record::NamedTuple))
    for held in s.source.build.held_states
        # A holder hands the record on with the records that the state has made so far in the place of
        # their fields (`_member_record`), and it is still that state's (`_reads_member`).
        _reads_member(last(held), record) && return held
    end
    nothing
end

# A copy of a whole record into `dest`, as `copy!(gate, spare)` and `gate = spare` make it, and
# `copy!(t, other)` in a free update that was handed the records. Where `dest` is the record of a state
# that another state holds, the copy writes each field that it pairs with one of `src`, and each is asked
# as the write of that one field is (`_kernel_whole`): the held state's own scope says what an equation of
# it fixed, and whether the field stands for a name of `constants`. Not asked so, the copy left such a
# field out without a word, since no quantity of the run stands for it (`_record_lanes`), and the updates
# of the held state kept the arm that the build had chosen.
#
# A field that is the same in both is not written, and neither is one that an equation of each of two
# held states fixed to the same value: what the build knows there is the same before and after. So two
# states that were given the same name of `constants` are copied, one into the other. The same where `src` is a copy
# that was made of such a state, as in `saved = gate` and later `copy!(gate, saved)`: what it kept for the field is
# what the build knows, unless a statement that runs before the copy gives it another value, which the finished body
# tells (`_check_returned`).
#
# The fields are paired as the copy pairs them (`_kernel_copy_fields!`), and a record inside a record is
# asked in turn, so a state that a held state holds is asked by its own scope.
#
# Every line that writes a whole record asks here first: a copy (`_kernel_copy_record`), a store (`_kernel_store!`) and
# the read of an entry (`_kernel_bank_read`). So `dest` itself is asked here whether it is a name for reading. Inside
# a state that takes the copy, such a name follows the state's quantities.
Base.@nospecializeinfer function _kernel_copy_asked(s, @nospecialize(dest), @nospecialize(src))
    _check_only_read(s, dest)
    _check_bound_copy(s, dest)
    _check_bound_copy(s, src)
    _kernel_fields_asked(s, dest, src)
end
Base.@nospecializeinfer function _kernel_fields_asked(s, @nospecialize(dest), @nospecialize(src))
    dest isa Union{Tuple,NamedTuple} && src isa Union{Tuple,NamedTuple} || return
    named = dest isa NamedTuple && src isa NamedTuple
    # Two records that cannot be paired are refused where the copy is made.
    named || nfields(dest) == nfields(src) || return
    held = dest isa NamedTuple ? _kernel_held(s, dest) : nothing
    for i in 1:nfields(dest)
        field = dest isa NamedTuple ? fieldname(typeof(dest), i) : nothing
        named && !isdefined(src, field) && continue
        mine, theirs = getfield(dest, i), named ? getfield(src, field) : getfield(src, i)
        mine === theirs && continue
        # A field that the record itself holds as fixed is refused where the fields are paired.
        if !isnothing(held) && !(mine isa _Built)
            name, member = held
            _check_told_write(name, member, field)
            said = Symbol(name, :., field)
            fixed = get(member.scope.records, field, nothing)
            known = fixed isa _Built ? fixed : mine isa Symbol ? _known_name(s.source, mine) : nothing
            if isnothing(known) || !(theirs isa Symbol) || !_known_again!(s.source, theirs, known, said)
                _kernel_unfixed(member.scope, said, fixed isa _Built ? fixed : mine,
                    ". The copy writes every field of `$name`: assign the fields that the run gives one by one, " *
                    "as in `$name.field = value`")
            end
        end
        _kernel_fields_asked(s, mine, theirs)
    end
    nothing
end

# A copy gives the target the value of every field. The pairs from `from` on are those of one copy, each
# the quantity that is written and the name that the source has for the field (`_kernel_copy_fields!`).
# A field that the build knows has no quantity unless an equation reads it as a number, and a copy takes a
# quantity from a quantity: `_record_lanes` leaves out a pair in which one of the two names has none. So each
# pair is asked here what the build knows of its names (`_kernel_copied`). Not asked so, `gate` with a value of
# the run for `enabled`, copied from a `spare` that was given `fast` of `constants`, kept the value it had.
function _kernel_copy_known!(s, outputs::Vector{Symbol}, inputs::Vector{Symbol}, from::Int)
    for i in from:length(inputs)
        source = _kernel_copied(s, outputs[i], inputs[i])
        # A pair of one name is no copy (`_record_lanes`).
        inputs[i] = isnothing(source) ? outputs[i] : source
    end
    nothing
end

# The quantity from which a copy gives `d` the value of the field that its source has as `n`, or `nothing` where
# `d` has that value already, or no quantity to take it.
#
# Where the build knows `d`, `n` has to be known as the same value: any other is one that the updates of the
# state would not go by. Where it knows `n`, the number is written, from the quantity that holds it
# (`_built_quantity`). A `Symbol` or `nothing` is no value of the run, so no quantity can take it, and such a
# copy is refused. A copy under a new name keeps it (`_clone_record!`), for a copy back.
function _kernel_copied(s, d::Symbol, n::Symbol)
    ctx = s.source
    d === n && return n
    mine = _known_name(ctx, d)
    if !isnothing(mine)
        _known_again!(ctx, n, mine, d) || _kernel_unfixed(s, d, mine)
        return nothing
    end
    known = _known_origin(ctx, n)
    if isnothing(known) || (_declared(ctx, n) && isnothing(_known_name(ctx, n)))
        # A quantity of the run, or a name that nothing has given a value. The field of a copy that was made
        # without a quantity takes one here, as where a text assigns it.
        if _declared(ctx, n) && haskey(ctx.build.kept, d)
            _check_kept_given(ctx, n)
            fresh = !_declared(ctx, d)
            _note_kept_given!(s, d)
            fresh && _slot_like!(ctx, d, n)
        end
        return n
    end
    value = _known_value(ctx, known)
    if value isa Union{Bool,Integer}
        source = _built_quantity(s, value)
        _declared(ctx, d) || _slot_like!(ctx, d, source)
        return source
    end
    _declared(ctx, d) || get(ctx.build.kept, d, known) !== known || return nothing
    target, name = _said_name(ctx, d), _said_name(ctx, n)
    throw(ArgumentError("a copy gives $target the value of $name, " * (known isa _Built ?
        "which is $(repr(value)), fixed when the method is built, and no value of the run" :
        (known === n ? "" : "a copy of `$known`, ") * "and `constants` gives `$known` as $(repr(value)), fixed when the " *
        "method is built, which is no value of the run") *
        ". Copy the fields that the run gives one by one, as in `gate.field = spare.field`"))
end

# Whether the name `n` stands for the value that the build knows as `known`. The two can be known in two ways, as two
# names of `constants` with one value, or one of them and what an equation of a held state fixed. The build decides by
# the value, so the value is compared. A name that a copy made can be given another value by any text of the method,
# also by one that is built later and runs earlier, in a loop. So it is noted here, with `said` for the field that
# takes the value, the copy leaves a mark where it stands (`_kernel_returned`), and the finished body is asked
# (`_check_returned`).
function _known_again!(ctx, n::Symbol, @nospecialize(known), said::Symbol)
    origin = _known_origin(ctx, n)
    !isnothing(origin) && _known_value(ctx, origin) === _known_value(ctx, known) || return false
    isnothing(_known_name(ctx, n)) && push!(ctx.build.returned, (n, known, said))
    true
end

# The quantity that an assignment to `name` writes. A name that held `nothing`
# stands for a quantity again from here on. With `part`, the line writes one
# entry or slice of what the name holds.
_kernel_part_target(s, name::Symbol) = _kernel_target(s, name; part=true)
function _kernel_target(s, name::Symbol; part::Bool=false)
    held = _leave_known!(s, name, _kernel_there(s, name); part)
    _check_only_read(s, held)
    _check_state_argument(s, name, held)
    facts = s.source.build
    _note_set!(s, name)
    _note_first_given!(s, held)
    held isa Symbol && _own_assigned!(s, name, held)
    if !(held isa _Built)
        slots = _kernel_unfixed(s, name, held)
        return _kernel_slots(!part && slots isa Symbol && _starts_anew(s, name) ? _start_anew!(s, name, slots) : slots)
    end
    isnothing(held.value) || throw(ArgumentError(
        "`$name` is $(repr(held.value)), fixed when the method is built, and takes a value of the run here; " *
        "give the value of the run another name"))
    haskey(s.arguments, name) || throw(ArgumentError(
        "`$name` of the state is `nothing`, fixed when the method is built, and an update gives it a value; " *
        "give the value of the update another name"))
    facts.depth > facts.frame.floor && _built_refusal(s, name, nothing, "takes a value of the run")
    s.arguments[name] = _said_anew!(s, _free_slot(s.source, _anew_name(s, name)), name)
    slots = _kernel_slots(_kernel_refers(s, name))
    slots isa Symbol && push!(facts.rebound, slots)
    slots
end

# Whether an assignment gives `name` a quantity of its own: in a part of a loop over `zip`, a name that was `nothing`
# before the loop, as each part can give it a value of another size. Under a condition of the run the name keeps the
# quantity that it has, as the run can leave the old value there.
function _starts_anew(s, name::Symbol)
    facts = s.source.build
    name in facts.frame.anew && facts.depth == facts.frame.floor
end
# The left side is built before the right side, which reads what the name held: `last = last + x`.
function _start_anew!(s, name::Symbol, held::Symbol)
    slot = _said_anew!(s, _free_slot(s.source, _anew_name(s, name)), name)
    s.source.build.frame.before[slot] = held
    s.arguments[name] = slot
end
# What a name stands for that has such a quantity: the one before it, until the line has given the new one its value.
_until_given(s, @nospecialize(x)) = x
function _until_given(s, x::Symbol)
    before = s.source.build.frame.before
    isempty(before) || !haskey(before, x) || _declared(s.source, x) ? x : before[x]
end

# What a `Symbol` or `nothing` that the build knows is refused with where it is read as a value. With `alone` it stands
# under a name of its own, and only a dotted name, as `family.scale`, can name a field (`_is_choice_of_field`).
Base.@nospecializeinfer _no_value_said(@nospecialize(value), alone::Bool) = isnothing(value) ?
    "a part that is `nothing` here is read as a value; read it under `if !isnothing(...)`, which the build decides" :
    "$(repr(value)) is fixed when the method is built and is no value of the run; it decides a branch" *
    (alone ? "" : ", or names a field as in `values[family.scale]`")

# The quantity that holds a number fixed at build where an equation reads it.
# It is set once, before the first step.
function _built_quantity(s, @nospecialize(value))
    # Under the name of an argument it names no field, as the field of a table does.
    value isa Union{Bool,Integer} || throw(ArgumentError(
        _no_value_said(value, any(held -> held isa _Built && held.value === value, values(s.arguments))) * _holders_said(s, value)))
    ctx = s.source
    get!(ctx.build.literals, (typeof(value), value)) do
        name = _free_slot(ctx, Symbol("#built_", value))
        push!(s.prologue, _source_literal(ctx, name, value))
        name
    end
end
_kernel_slots(::_Built) = throw(ArgumentError(
    "a name or a field that is fixed when the method is built stands where a quantity of the run is written; " *
    "give the value of the run another name"))
# The same for the field that the text writes as `said`, as `t.inner.fast` in `t.inner.fast = value`.
Base.@nospecializeinfer _kernel_written_slots(said::String, @nospecialize(x)) =
    x isa _Built && !occursin('#', said) ? throw(ArgumentError(
        "`$said` is $(repr(x.value)), fixed when the method is built, and takes a value of the run here; " *
        "give the value of the run another name")) : _kernel_slots(x)

# A quantity where an equation reads it, and one of `constants` where a call is told its name (`_kernel_expand`).
function _read_quantity(s, x::Symbol)
    ctx = s.source
    if isdefined(s.constants, x)
        x in ctx.entries && return x
        value = getfield(s.constants, x)
        # The example that `hints` can have under the name is no value of the run, and gives it none.
        value isa Union{Symbol,Nothing} && throw(ArgumentError(_no_value_said(value, true)))
        # A number given by name in `constants` is set before the first step, once. The place that reads it can stand in
        # a branch or a loop that the run does not take, and any other place reads the same quantity.
        value isa Union{Bool,Integer} && !isnothing(ctx.layouts) && get!(ctx.build.literals, (x, value)) do
            push!(s.prologue, _source_literal(ctx, x, value))
            x
        end
    elseif x in ctx.build.rebound && !_declared(ctx, x)
        throw(ArgumentError("$(uppercasefirst(_said_name(ctx, x))) is read in the assignment that gives it its first " *
            "value of the run; until then it is `nothing`, which is no value of the run"))
    end
    x
end

# ---- Tables of `constants` ------------------------------------------------------

# `constants=(; bucket=(; structured=true))` fixes `bucket.structured`, and the
# other fields of the input `bucket` stay values of the run. A table without an
# input of its name holds only what the build fixes.
function _bind_tables!(s)
    ctx = s.source
    for name in _julia_names(fieldnames(typeof(s.constants)))
        table = getfield(s.constants, name)
        table isa Union{NamedTuple,Tuple} || (ctx.build.constants[name] = table; continue)
        given = name in ctx.entries
        s.records[name] = _built_record(ctx, given ? name : nothing, table, String(name))
        given && push!(ctx.build.tables, name => table)
    end
end

Base.@nospecializeinfer function _built_record(ctx, slot, @nospecialize(table), path::String)
    if table isa Tuple
        isnothing(slot) && return Tuple(Any[_built_field(ctx, nothing, getfield(table, i), "$path[$i]") for i in 1:nfields(table)])
        # One entry of the input for each entry of the list. An entry with fields of both kinds is a record as a table is.
        T = get(ctx.types, slot, Any)
        T <: Tuple && isconcretetype(T) || throw(ArgumentError(
            "`constants` fixes entries of $path, and the input $path is no tuple"))
        fieldcount(T) == nfields(table) || throw(ArgumentError(
            "`constants` gives $path $(nfields(table)) entries, and the input gives it $(fieldcount(T)); give one for each"))
        example = _table_example(ctx, slot)
        return Tuple(Any[_fixed_part(ctx, () -> _tuple_entry!(ctx, slot, T, i), getfield(table, i),
            example isa Tuple ? getfield(example, i) : getfield(table, i), "$path[$i]") for i in 1:nfields(table)])
    end
    names, values = Symbol[], Any[]
    if !isnothing(slot)
        T = get(ctx.types, slot, Any)
        T <: NamedTuple && isconcretetype(T) || throw(ArgumentError(
            "`constants` fixes fields of $path, and the input $path is no named tuple"))
        example = _table_example(ctx, slot)
        for field in fieldnames(T)
            push!(names, field)
            push!(values, !isdefined(table, field) ? _project!(ctx, slot, field) :
                _fixed_part(ctx, () -> _project!(ctx, slot, field), getfield(table, field),
                    example isa NamedTuple ? getfield(example, field) : getfield(table, field), "$path.$field"))
        end
    end
    for field in _julia_names(fieldnames(typeof(table)))
        field in names && continue
        push!(names, field)
        push!(values, _built_field(ctx, nothing, getfield(table, field), "$path.$field"))
    end
    NamedTuple{Tuple(names)}(Tuple(values))
end
# What the build knows of the value of an input that a table of `constants` has too, or `nothing`.
function _table_example(ctx, slot::Symbol)
    found = isnothing(ctx.layouts) ? nothing : _layout_found(ctx, slot)
    isnothing(found) ? nothing : something(found)
end
# A field or an entry that the table fixes, of an input that gives it `given`. `quantity` makes the quantity for it, which only
# a table or a list inside needs.
Base.@nospecializeinfer function _fixed_part(ctx, quantity::Function, @nospecialize(fixed), @nospecialize(given), path::String)
    fixed isa Union{NamedTuple,Tuple} && return _built_record(ctx, quantity(), fixed, path)
    isequal(given, fixed) || throw(ArgumentError(
        "`constants` fixes $path to $(repr(fixed)), and the input gives $(repr(given))"))
    _built_leaf(fixed, path)
end
_built_field(ctx, slot, @nospecialize(value), path) = value isa Union{NamedTuple,Tuple} ?
    _built_record(ctx, slot, value, path) : _built_leaf(value, path)
_built_leaf(@nospecialize(value), path) = value isa _BuiltValue ? _Built(value) : throw(ArgumentError(
    "`constants` fixes $path to $(repr(value)); a value fixed when the method is built is a `Bool`, an integer, a `Symbol` or `nothing`"))

# Whether two records differ in what the build fixed: a field is fixed in one
# and is a value of the run, or another fixed value, in the other.
Base.@nospecializeinfer function _differs_built(@nospecialize(a), @nospecialize(b))
    (a isa _Built || b isa _Built) && return a !== b
    # By loops: a closure over the two records would be of a type of its own for each tuple of names.
    if a isa NamedTuple && b isa NamedTuple
        for n in _julia_names(fieldnames(typeof(a)))
            isdefined(b, n) && _differs_built(getfield(a, n), getfield(b, n)) && return true
        end
    elseif a isa Tuple && b isa Tuple
        for i in 1:min(nfields(a), nfields(b))
            _differs_built(getfield(a, i), getfield(b, i)) && return true
        end
    end
    false
end

# Whether a value of a state or a result of an update is a value of the run.
_runs(@nospecialize(x)) = x isa Symbol || (x isa Union{NamedTuple,Tuple} && !isempty(_record_slots(x)))
