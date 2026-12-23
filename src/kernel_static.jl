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
#   3. a comparison of sizes with integers: `size(x, d) > 0`, `length(x) == 0`;
#   4. a literal `true`, `false` or `nothing` handed to a method that does not assign it;
#   5. `!`, `&&` and `||` of these, and a name whose only assignment in its
#      method is one of these or a size.
#
# Nothing else is. A `Bool` or an integer of a table that `constants` does not
# name is a value of the run, and its branch has both arms.
#
# `nothing` is a value of the build. A name or a field of a record holds it as
# `_Built(nothing)`, and no quantity stands for it.

const _BuiltValue = Union{Bool,Integer,Symbol,Nothing}

_built_text(@nospecialize(x)) = x isa _Built ? "$(repr(x.value)), fixed when the method is built," : "a value of the run"

# ---- What a name stands for --------------------------------------------------

# The example of a value of the run that has no quantity of its own: the field
# `fields` of the named tuple in the quantity `root`.
struct _Example
    value::Any
    root::Symbol
    fields::Tuple{Vararg{Symbol}}
end

# The example of the quantity `x`, as far as the equations written so far give it.
function _known_example(s, x::Symbol)
    ctx = s.source
    isnothing(ctx.layouts) && return _not_built
    found = _layout_found(ctx, x)
    isnothing(found) ? _not_built : _Example(something(found), x, ())
end

# What `x.field` stands for. This declares nothing: a condition that the build
# decides leaves no quantity behind.
Base.@nospecializeinfer function _kernel_known_field(s, @nospecialize(x), field::Symbol)
    if x isa NamedTuple
        return isdefined(x, field) ? getfield(x, field) : _not_built
    elseif x isa Symbol
        x === :self && return field
        slot = get(s.source.projections, x => field, nothing)
        isnothing(slot) || return slot
        x = _known_example(s, x)
    end
    x isa _Example && x.value isa NamedTuple && isdefined(x.value, field) &&
        return _Example(getfield(x.value, field), x.root, (x.fields..., field))
    _not_built
end

# What `constants` gives by name. A table of it is a record (`_bind_tables!`).
function _constant_value(s, x::Symbol)
    value = _record_get(s.constants, x, _not_built)
    value isa Union{NamedTuple,Tuple} ? _not_built : value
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
_static_not(@nospecialize(a)) = a isa Bool ? !a : _not_built
function _static_and(@nospecialize(a), @nospecialize(b))
    (a === false || b === false) && return false
    a === true && b === true ? true : _not_built
end
function _static_or(@nospecialize(a), @nospecialize(b))
    (a === true || b === true) && return true
    a === false && b === false ? false : _not_built
end

Base.@nospecializeinfer function _static_isnothing(s, @nospecialize(x))
    x === () && return _not_built                          # a local, while collecting what an update can write
    x isa Union{NamedTuple,Tuple} && return false          # a record is there
    x isa Union{_Example,_Built} && return isnothing(x.value)
    x isa Symbol || return _not_built
    value = _kernel_static(s, x)
    value === _not_built || return isnothing(value)
    example = _known_example(s, x)
    example isa _Example ? isnothing(example.value) : _not_built
end

Base.@nospecializeinfer function _static_isa(s, @nospecialize(x), @nospecialize(T))
    T isa Type && x !== () || return _not_built
    if x isa Union{NamedTuple,Tuple}
        # A record: its names are known, the types of its fields are not asked for.
        S = x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))} : NTuple{nfields(x),Any}
        return S <: T ? true : typeintersect(S, T) === Union{} ? false : _not_built
    end
    x isa Union{_Example,_Built} && return x.value isa T
    x isa Symbol || return _not_built
    value = _kernel_static(s, x)
    value === _not_built || return value isa T
    example = _known_example(s, x)
    example isa _Example ? example.value isa T : _not_built
end

# `size(x, axis)`, and `length(x)` as axis 0, of an array of the run. The size
# is that of the example. A branch it decides is right for that size only, so
# the method checks it at entry (`facts.sizes`).
Base.@nospecializeinfer function _static_size(s, @nospecialize(x), axis::Int)
    x isa Symbol && (x = _known_example(s, x))
    x isa _Example && x.value isa AbstractArray && axis <= ndims(x.value) || return _not_built
    n = axis == 0 ? length(x.value) : size(x.value, axis)
    push!(s.source.build.reading, (x.root, x.fields, axis) => n)
    n
end

Base.@nospecializeinfer function _static_compare(op, @nospecialize(a), @nospecialize(b))
    (a === _not_built || b === _not_built) && return _not_built
    a isa Integer && b isa Integer && return op(a, b)::Bool
    (op === (==) || op === (!=)) && a isa _BuiltValue && b isa _BuiltValue && return op(a, b)::Bool
    _not_built
end

_static_is_name(s, @nospecialize(x)) = _kernel_static(s, x) isa Symbol
_kernel_symbol(s, @nospecialize(x)) = _kernel_static(s, x)::Symbol

function _keep_sizes!(facts::_BuildFacts)
    for (key, n) in facts.reading
        facts.sizes[key] = n
    end
    empty!(facts.reading)
    nothing
end

# ---- The condition as written -------------------------------------------------

const _STATIC_COMPARISONS = (:(==), :(!=), :≠, :<, :(<=), :≤, :>, :(>=), :≥)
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
        elseif f in _STATIC_COMPARISONS && length(args) == 2
            a, b = _kr_static(args[1], env), _kr_static(args[2], env)
            (_is_not_built(a) || _is_not_built(b)) && return unknown
            return _kr_call(:_static_compare, GlobalRef(Base, f), a, b)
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
    choice = inverted ? Choose(cond, no(), yes()) : Choose(cond, yes(), no())
    facts.depth -= 1
    choice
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
    empty!(facts.reading)
    flag === _not_built || throw(ArgumentError(
        "the condition of `c ? a : b` is $(repr(flag)), fixed when the method is built, and is no `Bool`"))
    written()
end

# The body of a loop of the run.
_kernel_enter(s) = (s.source.build.depth += 1; nothing)
Base.@nospecializeinfer _kernel_looped(s, ::Nothing, @nospecialize(body)) = (s.source.build.depth -= 1; body)

# ---- Names that hold a value of the build ------------------------------------

"""
`name = value`, where `name` has this one assignment in its method and the
value may be known when the method is built: a condition of the closed list, a
size, or a name that holds one. The quantity is set for the run, and the build
knows it to the end of the update, as does an update that is given it.
"""
Base.@nospecializeinfer function _kernel_noted(s, name::Symbol, @nospecialize(value), @nospecialize(written))
    facts = s.source.build
    known = facts.frame.values
    if value isa Bool
        slot = _kernel_target(s, name)
        if slot isa Symbol
            # The quantity holds what these sizes gave, so they are checked like those of a branch.
            known[slot] = value => copy(facts.reading)
            _keep_sizes!(facts)
            return _source_literal(s.source, slot, value)
        end
    elseif value isa Union{Symbol,Nothing}
        empty!(facts.reading)
        return _kernel_bind!(s, name, value)
    end
    sizes = copy(facts.reading)
    empty!(facts.reading)
    step = written()
    if value isa Integer
        # A size is read when the method runs. A branch on it is decided for the size of the example.
        slot = _kernel_ref(s, name)
        slot isa Symbol && (known[slot] = value => sizes)
    end
    step
end

_built_refusal(name, value, what) = throw(ArgumentError(
    "`$name` $what under a condition or in a loop that the run decides, and whether `$name` is $(repr(value)) is " *
    "decided when the method is built; assign it before the condition or the loop, or give the two cases two names"))

"""
`name = nothing`, and a name that takes a value fixed at build from another.
In the equations of a state the name is the state's. In an update it holds to
the end of that update.
"""
Base.@nospecializeinfer function _kernel_bind!(s, name::Symbol, @nospecialize(value), derived::Bool=false)
    held = _kernel_ref(s, name)
    new = _Built(value)
    held === new && return Sequence()
    facts = s.source.build
    frame = facts.frame
    if derived
        facts.depth > 0 && _built_refusal(name, value, "takes $(repr(value))")
        s.records[name] = new
        return Sequence()
    end
    # In a round of a loop, the first assignment of a name is the same in every round.
    facts.depth > frame.floor && (name in frame.set || !(held isa Symbol)) &&
        _built_refusal(name, value, "takes $(repr(value))")
    haskey(frame.homes, name) || (frame.homes[name] = get(s.arguments, name, nothing))
    s.arguments[name] = new
    Sequence()
end

# The quantity that an assignment to `name` writes. A name that held `nothing`
# stands for a quantity again from here on.
function _kernel_target(s, name::Symbol)
    held = _kernel_ref(s, name)
    facts = s.source.build
    frame = facts.frame
    push!(frame.set, name)
    held isa _Built || return _kernel_slots(held)
    isnothing(held.value) || throw(ArgumentError(
        "`$name` is $(repr(held.value)), fixed when the method is built, and takes a value of the run here; " *
        "give the value of the run another name"))
    haskey(s.arguments, name) || throw(ArgumentError(
        "`$name` of the state is `nothing`, fixed when the method is built, and an update gives it a value; " *
        "give the value of the update another name"))
    facts.depth > frame.floor && _built_refusal(name, nothing, "takes a value of the run")
    home = pop!(frame.homes, name, _not_built)
    if home isa Symbol
        s.arguments[name] = home
    elseif isnothing(home)
        # A field of the state, which held `nothing` in this update only.
        delete!(s.arguments, name)
    else
        s.arguments[name] = _free_slot(s.source, Symbol("#", name, "_", length(s.source.index) + 1))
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

# A quantity where an equation reads it.
function _read_quantity(s, x::Symbol)
    ctx = s.source
    if isdefined(s.constants, x)
        # A number given by name in `constants` that nothing has set is set before the first step.
        value = getfield(s.constants, x)
        value isa Union{Bool,Integer} && !isnothing(ctx.layouts) && !haskey(ctx.layouts.values, x) &&
            push!(s.prologue, _source_literal(ctx, x, value))
    elseif x in ctx.build.rebound && !_declared(ctx, x)
        throw(ArgumentError("`$(_local_name(x))` is read in the assignment that gives it its first value of the run; " *
            "until then it is `nothing`, which is no value of the run"))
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
        table isa Union{NamedTuple,Tuple} || continue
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
    if a isa NamedTuple && b isa NamedTuple
        return any(n -> isdefined(b, n) && _differs_built(getfield(a, n), getfield(b, n)), fieldnames(typeof(a)))
    elseif a isa Tuple && b isa Tuple
        return any(i -> _differs_built(getfield(a, i), getfield(b, i)), 1:min(nfields(a), nfields(b)))
    end
    false
end

# Whether a value of a state or a result of an update is a value of the run.
_runs(@nospecialize(x)) = x isa Symbol || (x isa Union{NamedTuple,Tuple} && !isempty(_record_slots(x)))
