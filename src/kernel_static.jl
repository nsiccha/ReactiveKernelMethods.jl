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
#   2. `isnothing(x)` and `x isa T`: every quantity has one type, that of its example;
#   3. a size compared with an integer or with another size: `size(x, d) > 0`,
#      `length(x) == 0`, `length(rows) < length(gradient)`.
#      What 2 and 3 decide holds for the example. The method tests at entry
#      that what it is given decides the same way (`_entry_conditions`);
#   4. a parameter that the call leaves out and whose default is `nothing`, and
#      a name that an equation of the state gives `nothing`: `x = nothing`, or
#      a choice that 2 decides, as in `isnothing(prior) ? nothing : prior.shift`;
#   5. `!`, `&&` and `||` of these.
#
# Nothing else is. A `Bool` or an integer of a table that `constants` does not
# name is a value of the run, and its branch has both arms. So is every name
# that an update assigns, also from a size or from one of the conditions
# above, and a literal `true` or `false` that a call hands to an update: the
# build takes no knowledge from an assignment. What it knows, no text writes
# while the method runs: an assignment to a name of `constants`, or to a name
# that an equation of the state fixed, is refused (`_kernel_unfixed`,
# `_kernel_target`). A parameter that is `nothing` by its default takes a
# quantity where its update assigns it.
#
# `nothing` is a value of the build. A name or a field of a record holds it as
# `_Built(nothing)`, and no quantity stands for it. An update gives no name
# such a value (`_kernel_bind!`).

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

# What `x.field` stands for. This declares nothing: a condition that the build
# decides leaves no quantity behind.
Base.@nospecializeinfer function _kernel_known_field(s, @nospecialize(x), field::Symbol)
    # A state that handed itself to an update of a state it holds: its own value of the name (`_KernelWhole`).
    x isa _KernelWhole && return _kernel_own(x.scope, field)
    if x isa NamedTuple
        return isdefined(x, field) ? getfield(x, field) : _not_built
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

# What `constants` gives by name. A table of it is a record (`_bind_tables!`).
function _constant_value(s, x::Symbol)
    value = _record_get(s.constants, x, _not_built)
    value isa Union{NamedTuple,Tuple} ? _not_built : value
end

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
    x isa Symbol && (x = _known_example(s, x))
    x isa _Example && !isnothing(x.lent) &&
        return _LentTest(x, "for a size of ", "", axis > 1 ? "zeros($(join(2:axis+1, ", ")))" : "zeros(3)")
    x isa _Example && x.value isa AbstractArray && 0 <= axis <= ndims(x.value) || return _not_built
    _BuiltSize(axis == 0 ? length(x.value) : size(x.value, axis), x.root, x.fields, axis)
end

Base.@nospecializeinfer function _static_compare(s, op, @nospecialize(a), @nospecialize(b))
    (a === _not_built || b === _not_built) && return _not_built       # beside a value of the run, the run compares
    (a isa _LentTest || b isa _LentTest) && return _static_asks(a, b)
    if a isa _BuiltSize || b isa _BuiltSize
        sized(x) = x isa _BuiltSize || (x isa Integer && !(x isa Bool))
        sized(a) && sized(b) || return _not_built
        holds = op(_size_number(a), _size_number(b))::Bool
        side(x) = x isa _BuiltSize ? x : Int(x)
        push!(s.source.build.reading, _SizeTest(holds ? nameof(op) : _SIZE_OPPOSITES[nameof(op)], side(a), side(b)))
        return holds
    end
    a isa Integer && b isa Integer && return op(a, b)::Bool
    (op === (==) || op === (!=)) && a isa _BuiltValue && b isa _BuiltValue && return op(a, b)::Bool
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
"""
function _entry_conditions(s, bodies)
    out = _EntryCondition[]
    tests = s.build.sizes
    isempty(tests) && return out
    renamed = s.build.renamed
    writes = Dict{Symbol,Vector{Symbol}}()
    foreach(body -> _shape_writes!(writes, body), bodies)
    entries = Set{Symbol}(renamed(n) for n in s.entries)
    quantity(n) = s.quantities[s.index[n]]
    example(n) = s.layouts.values[n]
    # A field of a record: its quantity => the record and the field.
    parent = Dict{Symbol,Pair{Symbol,Symbol}}()
    for ((x, field), name) in s.projections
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
        if f === :! && length(args) == 1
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

# The parts of `a && b && c` or `a || b || c`, when the build could know one.
function _kr_leaves(c)
    c = _kr_condition(c)
    c isa Expr && c.head in (:&&, :||) || return nothing
    leaves = Any[]
    flatten(x) = (x = _kr_condition(x); Meta.isexpr(x, c.head) ? foreach(flatten, x.args) : push!(leaves, x))
    flatten(c)
    leaves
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
    one = inverted ? no() : yes()
    given = _own_left!(s)
    other = inverted ? yes() : no()
    intersect!(given, _own_left!(s))
    facts.depth -= 1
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

# The body of a loop of the run.
_kernel_enter(s) = (s.source.build.depth += 1; nothing)
Base.@nospecializeinfer _kernel_looped(s, ::Nothing, @nospecialize(body)) = (_own_left!(s); s.source.build.depth -= 1; body)

# ---- Names that hold a value of the build ------------------------------------

"""
`name = true` or `name = false`, where the syntax pass made `name` for a
literal that a call hands to an update, as in `f(x; whole=true)`: the quantity
is set for the run. The build takes no knowledge from it, nor from any other
assignment, so nothing writes the table of the frame (`_BuildFrame`), and the
update that is given the name has both arms of a branch on it.
"""
Base.@nospecializeinfer function _kernel_noted(s, name::Symbol, @nospecialize(value), @nospecialize(written))
    value isa Bool || return written()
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
        "or the loop, or give the two cases two names"))
end

"""
`name = nothing`, and a name that takes a value fixed at build from another,
in the equations of a state: the name is the state's, for every method.

An update gives no name such a value. The run would hold no quantity for it,
so the build alone would know it, and another update, a condition or a loop of
the run could leave the name with another value than the build decides by.

The one exception is a name in which the syntax pass holds what a call reads
before a later step (`_hold!`). The statement after it reads it and nothing
else does, so it can stand for the value, while it stands for nothing else: a
condition of the run that gives it two values is refused. `line` is the author's
line where `name` is one that the syntax pass gave.
"""
Base.@nospecializeinfer function _kernel_bind!(s, name::Symbol, @nospecialize(value), derived::Bool=false, line::String="")
    held = _kernel_ref(s, name)
    new = _Built(value)
    held === new && return Sequence()
    frame = s.source.build.frame
    if !derived && name in frame.early && held isa Symbol && name ∉ frame.set
        s.arguments[name] = new
        return Sequence()
    end
    derived || throw(ArgumentError(
        "$(_said_taker(s, name, line)) takes $(repr(value)) in an update, as a name, as an argument of a call or as a field " *
        "of a named tuple, and " *
        "$(repr(value)) is fixed when the method is built: that is not taken yet. A name holds such a value where an " *
        "equation of the state gives it, or as a parameter with the default `nothing` that the call leaves out. " *
        "Leave the argument or the field out, or ask where the value is read what decided it"))
    s.source.build.depth > 0 && _built_refusal(s, name, value, "takes $(repr(value))", line)
    s.records[name] = new
    Sequence()
end

# The build is told the names in which the syntax pass holds what a call reads before a step.
Base.@nospecializeinfer function _kernel_early!(s, @nospecialize(names::Tuple))
    union!(s.source.build.frame.early, _julia_names(names))
    nothing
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
        changes(slots) = any(slot -> _kernel_affected(s.source, slot, writes, whole), slots)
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
    haskey(frame.homes, name) || (frame.homes[name] = get(s.arguments, name, nothing))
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
        held = isdefined(base, field) ? _kernel_held(s, base) : nothing
        if !isnothing(held)
            name, member = held
            fixed = get(member.scope.records, field, nothing)
            _kernel_unfixed(member.scope, Symbol(name, :., field), fixed isa _Built ? fixed : getfield(base, field))
        end
        return base
    end
    # The state that handed itself to an update of a state it holds: the name is asked in the scope in which
    # `__self__` was written, as the read of the field is (`_KernelWhole`).
    if base isa _KernelWhole
        _kernel_unfixed(base.scope, field, _kernel_own(base.scope, field))
        return base
    end
    base isa Symbol || return base
    _check_owned_write(s.source, base)
    if base === :self
        _kernel_unfixed(s, field, _kernel_own(s, field))
    else
        table = get(s.records, base, nothing)
        table isa NamedTuple && isdefined(table, field) && getfield(table, field) isa _Built && _kernel_slots(getfield(table, field))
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
Base.@nospecializeinfer function _kernel_copy_asked(s, @nospecialize(dest), @nospecialize(src))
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
            said = Symbol(name, :., field)
            fixed = get(member.scope.records, field, nothing)
            known = fixed isa _Built ? fixed : mine isa Symbol ? _known_name(s.source, mine) : nothing
            if isnothing(known) || !(theirs isa Symbol) || !_known_again!(s.source, theirs, known, said)
                _kernel_unfixed(member.scope, said, fixed isa _Built ? fixed : mine,
                    ". The copy writes every field of `$name`: assign the fields that the run gives one by one, " *
                    "as in `$name.field = value`")
            end
        end
        _kernel_copy_asked(s, mine, theirs)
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
        _declared(ctx, n) && !_declared(ctx, d) && haskey(ctx.build.kept, d) && _slot_like!(ctx, d, n)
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
# stands for a quantity again from here on.
function _kernel_target(s, name::Symbol)
    held = _kernel_ref(s, name)
    facts = s.source.build
    frame = facts.frame
    push!(frame.set, name)
    held isa Symbol && _own_assigned!(s, name, held)
    held isa _Built || return _kernel_slots(_kernel_unfixed(s, name, held))
    isnothing(held.value) || throw(ArgumentError(
        "`$name` is $(repr(held.value)), fixed when the method is built, and takes a value of the run here; " *
        "give the value of the run another name"))
    haskey(s.arguments, name) || throw(ArgumentError(
        "`$name` of the state is `nothing`, fixed when the method is built, and an update gives it a value; " *
        "give the value of the update another name"))
    facts.depth > frame.floor && _built_refusal(s, name, nothing, "takes a value of the run")
    home = pop!(frame.homes, name, _not_built)
    if home isa Symbol
        s.arguments[name] = home
    elseif isnothing(home)
        # A field of the state, which held `nothing` in this update only.
        delete!(s.arguments, name)
    else
        s.arguments[name] = _said_anew!(s, _free_slot(s.source, _anew_name(s, name)), name)
    end
    slots = _kernel_slots(_kernel_ref(s, name))
    slots isa Symbol && push!(facts.rebound, slots)
    slots
end

# The quantity that holds a number fixed at build where an equation reads it.
# It is set once, before the first step.
function _built_quantity(s, @nospecialize(value))
    value isa Union{Bool,Integer} || throw(ArgumentError(isnothing(value) ?
        "a part that is `nothing` here is read as a value; read it under `if !isnothing(...)`, which the build decides" :
        "$(repr(value)) is fixed when the method is built and is no value of the run; " *
        "it decides a branch, or names a field as in `values[family.scale]`"))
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

# A quantity where an equation reads it, and one of `constants` where a call is told its name (`_kernel_expand`).
function _read_quantity(s, x::Symbol)
    ctx = s.source
    if isdefined(s.constants, x)
        # A number given by name in `constants` is set before the first step, once. The place that reads it can stand in
        # a branch or a loop that the run does not take, and any other place reads the same quantity.
        value = getfield(s.constants, x)
        value isa Union{Bool,Integer} && !isnothing(ctx.layouts) && !haskey(ctx.layouts.values, x) &&
            push!(s.prologue, _source_literal(ctx, x, value))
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
        s.records[name] = _built_record(ctx, name in ctx.entries ? name : nothing, table, String(name))
    end
end

Base.@nospecializeinfer function _built_record(ctx, slot, @nospecialize(table), path::String)
    if table isa Tuple
        isnothing(slot) || throw(ArgumentError(
            "`constants` gives $path as a list, and $path is an input too; a list of parts with fields of both kinds is not taken yet"))
        return Tuple(Any[_built_field(ctx, nothing, getfield(table, i), "$path[$i]") for i in 1:nfields(table)])
    end
    names, values = Symbol[], Any[]
    if !isnothing(slot)
        T = get(ctx.types, slot, Any)
        T <: NamedTuple && isconcretetype(T) || throw(ArgumentError(
            "`constants` fixes fields of $path, and the input $path is no named tuple"))
        found = isnothing(ctx.layouts) ? nothing : _layout_found(ctx, slot)
        example = isnothing(found) ? nothing : something(found)
        for field in fieldnames(T)
            push!(names, field)
            if !isdefined(table, field)
                push!(values, _project!(ctx, slot, field))
                continue
            end
            fixed = getfield(table, field)
            if fixed isa Union{NamedTuple,Tuple}
                push!(values, _built_record(ctx, _project!(ctx, slot, field), fixed, "$path.$field"))
            else
                given = example isa NamedTuple ? getfield(example, field) : fixed
                isequal(given, fixed) || throw(ArgumentError(
                    "`constants` fixes $path.$field to $(repr(fixed)), and the input gives $(repr(given))"))
                push!(values, _built_leaf(fixed, "$path.$field"))
            end
        end
    end
    for field in _julia_names(fieldnames(typeof(table)))
        field in names && continue
        push!(names, field)
        push!(values, _built_field(ctx, nothing, getfield(table, field), "$path.$field"))
    end
    NamedTuple{Tuple(names)}(Tuple(values))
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
