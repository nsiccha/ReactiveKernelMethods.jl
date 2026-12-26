# Ordinary Julia in an update body, rewritten to the few statements that
# `_kr_block` compiles: assignments, calls of update methods, `if`, `while` and
# counted loops. The pass moves expressions only. It evaluates nothing, and a
# body that already uses those statements comes back as it was written.
#
# The private forms carry what Julia's syntax has no head for:
#   Expr(:kr_call, targets, call)       assign the values a method returns
#   Expr(:kr_while, test, flag, body)   run `test` before each check of `flag`
#   Expr(:kr_record, name => value...)  a named tuple; `nothing => r` splats `r`
#   Expr(:kr_map, cell, arguments, ranks, results, numbers)
#                                       a kernel at every slice of a last axis
#   Expr(:kr_unheld, statements, names, heads)
#                                       steps, the names read before them that the pass took for the module's, and
#                                       those among them that stand in the head of a call
#   Expr(:kr_picks, index, part, said)  before the statement `said`, which writes into `part`, a `values[index]`
#   Expr(:kr_told, call, name, part, ways, value)  before `call` of an update, which is told `part` under `name`, a value
#                                       of its own that can be what a place of the text holds (`_value_ways`), or what a
#                                       call or a tuple hands on (`value`, `_asked_value`)
#   Expr(:kr_given, value, part, said)  before the statement `said`, which writes into `part`, the value of a call (`_ask_given`)

struct _SyntaxScope
    caller::Module
    formals::Set{Symbol}
    methods::Set{Symbol}          # methods of the enclosing state
    pure::Set{Symbol}             # those among them that write nothing
    given::Set{Symbol}            # names to which the text or its state gives a value, and their arguments
    used::Set{Symbol}             # names the author wrote
    fresh::Vector{Symbol}         # names this pass added; they are private locals
    early::Vector{Symbol}         # those among them that hold what a call reads before a later step (`_hold!`)
    made::Vector{Symbol}          # those among them that hold what an argument of a call made itself (`_method_call!`)
    results::Vector{Symbol}       # where `return` leaves its values
    returned::Base.RefValue{Union{Nothing,Symbol}}
    # For the words of a refusal: one of `fresh` => the expression whose value it holds, and a draw as this pass writes it =>
    # the author's call (`_made_text`, `_as_written`); the statement being lowered; and the last expressions of the method
    # that `_implicit_return` made a `return` (`_Authored`).
    texts::Dict{Any,Any}
    said::Base.RefValue{Union{Nothing,Expr}}
    ends::IdDict{Any,Expr}
end

# The flags of the loop around a statement: `more` ends it, `skip` leaves the
# rest of one iteration.
struct _SyntaxLoop
    more::Symbol
    skip::Symbol
end

function _syntax_names!(names, x)
    x isa Symbol && push!(names, x)
    x isa QuoteNode && x.value isa Symbol && push!(names, x.value)
    x isa Expr && foreach(a -> _syntax_names!(names, a), x.args)
    names
end

function _fresh!(s::_SyntaxScope, stem::Symbol)
    name, i = stem, 1
    while name in s.used
        i += 1
        name = Symbol(stem, "_", i)
    end
    push!(s.used, name)
    push!(s.fresh, name)
    name
end

_refuse(what, instead) = throw(ArgumentError("a kernel update cannot use $what; $instead"))

const _KERNEL_CONSTANTS = (:Inf, :NaN, :π, :nothing, :missing, Symbol(":"))
_is_dotted_name(x) = (x isa Symbol && x ∉ _KERNEL_CONSTANTS) || (Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && _is_dotted_name(x.args[1]))
_strip_block(x) = Meta.isexpr(x, :block) && count(a -> !(a isa LineNumberNode), x.args) == 1 ?
    _strip_block(only(filter(a -> !(a isa LineNumberNode), x.args))) : x
# The statements of a body, of an arm or of a loop. A `begin ... end` that stands among them is read as its own
# statements in its place, at any depth: a block opens no scope in Julia, so the text means the same with it and
# without it. A body that is filled with a quoted block, as in `@eval @kernel name(x) = $BLOCK`, arrives with the
# block inside the block of the body. Whoever looks for something among the statements of a body asks here: the
# methods and the equations of a state (`@kernel`), the last expression that is a method's value (`_implicit_return`),
# and what follows a `return` under an `if` (`_lower_statements!`). A block without a statement stays as it is.
_statements(x) = Meta.isexpr(x, :block) ? _open_blocks!(Any[], x.args) : Any[x]
function _open_blocks!(out, xs)
    for x in xs
        Meta.isexpr(x, :block) && any(a -> !(a isa LineNumberNode), x.args) ? _open_blocks!(out, x.args) : push!(out, x)
    end
    out
end
_block(xs) = Expr(:block, xs...)

const _COPIES = (:copy!, :copy!!, :copyto!)
# A function or a type of the module. A name that the text or its state gives a value is a quantity, whatever the
# module has under that name: Base alone has a function `position`, `count`, `first`, `last` and `step`.
_is_function_name(s, x) = x isa Symbol && x ∉ s.given && isdefined(s.caller, x) && getglobal(s.caller, x) isa Union{Function,Type}

# The names to which the text `x` gives a value: `a`, `a, b`, `(; a, b)`, the `a` of `a[i]` and of `a.b`, and the
# variables of its loops.
function _given_names!(names, x)
    x isa Expr && x.head ∉ (:->, :generator, :quote) || return names
    (x.head in (:(=), :.=) || haskey(_kr_updates, x.head)) && _target_names!(names, first(x.args))
    foreach(a -> _given_names!(names, a), x.args)
    names
end
function _target_names!(names, t)
    t isa Symbol && t !== :_ && push!(names, t)
    Meta.isexpr(t, (:., :ref)) && _target_names!(names, first(t.args))
    Meta.isexpr(t, (:tuple, :parameters)) && foreach(a -> _target_names!(names, a), t.args)
    names
end

# ---- What a refusal says -------------------------------------------------

# An assignment that this pass makes of a part of a statement is none of the author's, and a refusal of it says what the
# author wrote. This stands in front of such an assignment, or of an `if` whose condition is not as written. It is no
# expression, so a walk over the body goes past it as past a line number, and `_kr_block` alone reads it.
#
# `said` is `Expr(:kr_arm, written, arm, made...)`: the author's statement, or the condition or the range that is
# lowered; the arm of a choice in it that the assignment is, or nothing; and `name = expression` for each name of this
# pass in the assignment, with what the author wrote there.
struct _Authored
    said::Expr
end

# `x` as the author wrote it: without the names and the draws of this pass.
function _as_written(s, x)
    x isa Symbol && return haskey(s.texts, x) ? _as_written(s, s.texts[x]) : x
    x isa Expr || return x
    x.head === :call && first(x.args) in values(_DRAW_METHODS) && haskey(s.texts, x) && (x = s.texts[x])
    Expr(x.head, Any[_as_written(s, a) for a in x.args]...)
end
function _names_made!(made, s, x)
    x isa Symbol && haskey(s.texts, x) && push!(made, Expr(:(=), x, _as_written(s, x)))
    x isa Expr && foreach(a -> _names_made!(made, s, a), x.args)
    made
end
# `built` is about to be a statement, and `computed` is the part of it that is computed. A number is refused for nothing,
# and a flag too, which is a condition by its name (`_branch!`). A name can be: where it holds one value, a name that
# holds a named tuple does not take it. `names` is the part whose names of this pass a refusal can show, and `made` is
# what the author wrote for one that `texts` does not have.
function _tell_written!(s, out, built, computed=built, made...; names=computed)
    said = s.said[]
    (isnothing(said) || !(computed isa Union{Expr,Symbol})) && return
    written, arm = _as_written(s, said.args[1]), said.args[2]
    isnothing(arm) && written == built && return
    push!(out, _Authored(Expr(:kr_arm, written, _as_written(s, arm), _names_made!(Any[], s, names)..., made...)))
end
function _assign!(s, out, lhs, rhs, made...)
    built = Expr(:(=), lhs, rhs)
    _tell_written!(s, out, built, rhs, made...)
    push!(out, built)
end
function _branch!(s, out, condition, arms...)
    condition isa Symbol || _tell_written!(s, out, _condition_said(condition), condition)
    push!(out, Expr(:if, condition, arms...))
end
# A condition is said without the `!` in front, as `_kr_block` builds its test.
_condition_said(c) = (c = _strip_block(c); Meta.isexpr(c, :call, 2) && c.args[1] === :! ? c.args[2] : c)
_said_alone(x) = Expr(:kr_arm, x, nothing)

# Lower the arm of a choice whose value `f` takes. An arm of one expression is said as the arm of the statement, also
# one inside another arm. One of several statements has its value on a line of its own, which is said by itself.
function _in_arm!(f, s, arm)
    body = Any[]
    statements = _statements(arm)
    _lower_statements!(s, body, statements[1:end-1], nothing)
    before, value = s.said[], statements[end]
    alone = count(x -> !(x isa LineNumberNode), statements) == 1
    shown = Meta.isexpr(value, :elseif) ? Expr(:if, value.args...) : value
    s.said[] = alone && !isnothing(before) ? Expr(:kr_arm, first(before.args), shown) : _said_alone(shown)
    f(body, value)
    s.said[] = before
    _block(body)
end

# ---- Draws ---------------------------------------------------------------

# `rand(rng)`, `randn(rng, length(x))` and `randexp(rng)` take a value from the
# generator `rng` and advance it, so each is a call of an update on `rng`. The
# pass gives the call the name of that update. What the update does depends on
# what `rng` is, and is chosen when the method is built (random_draws.jl).
const _DRAW_FUNCTIONS = (:rand, :randn, :randexp)
const _DRAW_METHODS = (uniform=Symbol("rand(rng)"), bool=Symbol("rand(rng, Bool)"),
    uniforms=Symbol("rand(rng, length(x))"), normal=Symbol("randn(rng)"),
    normals=Symbol("randn(rng, length(x))"), exponential=Symbol("randexp(rng)"), index=Symbol("rand(rng, 1:n)"),
    uniforms64=Symbol("rand(rng, Float64, length(x))"), normals64=Symbol("randn(rng, Float64, length(x))"))
# The names are the forms as they are written, and a refusal lists them. The
# page on draws has the same list, which a test compares.
const _DRAW_FORMS = join(("`$form`" for form in values(_DRAW_METHODS)), ", ", " or ")

# `x` with each draw as the author writes it.
function _as_drawn(x)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    args = Any[_as_drawn(a) for a in x.args]
    x.head === :call && first(args) in values(_DRAW_METHODS) || return Expr(x.head, args...)
    put(a) = a === :rng ? args[2] : a in (:x, :n) ? args[3] : a isa Expr ? Expr(a.head, map(put, a.args)...) : a
    put(Meta.parse(String(first(args))))
end

# The first argument of a draw names its generator: an argument or a local of
# the update. `rand(Float64)` and `rand(values)` of a global draw from Julia's
# own generator and stay ordinary calls.
function _is_generator_name(s, g)
    _is_dotted_name(g) || return false
    while g isa Expr
        g = first(g.args)
    end
    g in s.formals || !isdefined(s.caller, g)
end

function _draw_call(s, x)
    f, g, shape... = x.args
    type = nothing
    if !isempty(shape) && first(shape) isa Symbol && first(shape) ∉ s.formals && isdefined(s.caller, first(shape)) &&
            getglobal(s.caller, first(shape)) isa Type
        type, shape = getglobal(s.caller, first(shape)), shape[2:end]
    end
    unsupported() = _refuse("`$x`", "draw with $_DRAW_FORMS")
    kind = if isempty(shape)
        type === Bool && f === :rand ? :bool :
            type in (nothing, Float64) ? (f === :rand ? :uniform : f === :randn ? :normal : :exponential) : unsupported()
    elseif length(shape) == 1 && isnothing(type) && f === :rand && Meta.isexpr(only(shape), :call, 3) &&
            first(only(shape).args) === :(:) && only(shape).args[2] === 1
        # A uniform index in 1:n. The count is a value of the step and may differ from call to call.
        shape = Any[last(only(shape).args)]
        :index
    elseif length(shape) == 1 && type in (nothing, Float64) && f !== :randexp
        # The length is that of a quantity, which every backend knows when it compiles.
        n = only(shape)
        Meta.isexpr(n, :call, 2) && first(n.args) === :length && _is_dotted_name(last(n.args)) || unsupported()
        shape = Any[last(n.args)]
        # A written `Float64` is kept: the vector is then 64-bit numbers
        # whatever the type of the vector whose length it takes.
        isnothing(type) ? (f === :rand ? :uniforms : :normals) : (f === :rand ? :uniforms64 : :normals64)
    else
        unsupported()
    end
    Expr(:call, getfield(_DRAW_METHODS, kind), g, shape...)
end

function _mark_draws(s, x)
    x isa Expr || return x
    x.head === :-> && return x
    x = Expr(x.head, (_mark_draws(s, a) for a in x.args)...)
    x.head === :call && first(x.args) in _DRAW_FUNCTIONS && length(x.args) >= 2 &&
        !Meta.isexpr(x.args[2], :parameters) && _is_generator_name(s, x.args[2]) || return x
    call = _draw_call(s, x)
    s.texts[call] = x
    call
end

# A name that ends in `!` names an update. An operator does not: `!done` and
# `.!flags` negate.
_names_update(name::Symbol) = Base.isidentifier(name) && endswith(String(name), "!")

"""Is `name(...)` a call of an update method, rather than of an ordinary Julia function?"""
function _is_method(s::_SyntaxScope, name)
    name isa Symbol || return false
    name in s.methods && return true
    name in values(_DRAW_METHODS) && return true
    name in _COPIES && return false
    isdefined(s.caller, name) && name ∉ s.formals && return getglobal(s.caller, name) isa _KernelRoutine
    _names_update(name)
end
_is_method_call(s, x) = Meta.isexpr(x, :call) && _is_method(s, first(x.args))
_broadcasts_method(s, x) = Meta.isexpr(x, :., 2) && Meta.isexpr(last(x.args), :tuple) && _is_method(s, first(x.args))
# `rows[i].moment`: a field of one entry of a bank, or of a record of arrays.
_is_entry_field(x) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && Meta.isexpr(x.args[1], :ref, 2)
# Does `x` hold a step of its own: a method call, or the read of an entry's field?
function _holds_step(s, x)
    x isa Expr || return false
    x.head === :-> && return false
    _is_method_call(s, x) || _broadcasts_method(s, x) || _is_entry_field(x) || any(a -> _holds_step(s, a), x.args)
end
_writes_state(s, x) = x isa Expr && x.head !== :-> &&
    ((_is_method_call(s, x) && first(x.args) ∉ s.pure) || any(a -> _writes_state(s, a), x.args))

# ---- What a function `f!` is given ---------------------------------------

# Julia lets `f!` write into an array that the statement made itself, as the copy in `sort!(copy(x))`. The front end
# takes parts out of a statement and gives them names: this pass a draw, the value of a method, what is read before a
# step and a choice that the build decides, and `_kr_assign` the calls of a right side. An equation reads such a name
# as an input, and ReactiveKernels refuses a kernel that writes into one. So `f!` is given `_own_value(name)`: an array
# in a copy, a tuple or an array of arrays with a copy of each, and any other value as it is. The refusals of this package
# leave the call out (`_without_own_values`). That of ReactiveKernels for a write shows it, beside the names of the parts.
#
# A name of the text gets no copy. `sort!(x)` writes into the quantity `x`, and stays refused. Both follow what
# ReactiveKernels takes for a write into a name (its `src/statement_writes.jl`).
@traceable _own_value(x) = x
@traceable _own_value(x::AbstractArray) = copy(x)
@traceable _own_value(x::AbstractArray{<:Union{AbstractArray,Tuple,NamedTuple}}) = map(_own_value, x)
@traceable _own_value(x::Union{Tuple,NamedTuple}) = map(_own_value, x)
# In an update a name of a line has its value anew each time the line runs. In an equation of a state it is a quantity,
# which the next value of the equation reads again. So there `f!` is given `_own_quantity(name)`: a copy of any value that
# can hold an array, as the factor in `lowrankupdate!(cholesky(A), v)`.
@traceable _own_quantity(x) = deepcopy(x)
@traceable _own_quantity(x::Union{Number,Symbol,AbstractString,Nothing}) = x
@traceable _own_quantity(x::AbstractArray{<:Number}) = copy(x)
@traceable _own_quantity(x::AbstractArray{<:Union{AbstractArray,Tuple,NamedTuple}}) = map(_own_quantity, x)
@traceable _own_quantity(x::Union{Tuple,NamedTuple}) = map(_own_quantity, x)
const _OWN_VALUE = GlobalRef(@__MODULE__, :_own_value)
const _OWN_QUANTITY = GlobalRef(@__MODULE__, :_own_quantity)

# The name of a function that is called by its name, as `f` or `M.f`; or what stands there instead.
_called_name(f) = f isa GlobalRef ? f.name : Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode ? f.args[2].value : f
_is_writing_name(f) = (name = _called_name(f); name isa Symbol && name ∉ (:!, :.!) && endswith(String(name), "!"))
# Does the call with the parts `args`, the function first, write into an argument? `f!(a)` does by Julia's convention. So
# does a call of another function that writes, as `(v -> maximum(f!(v)))(a)`, and one that is handed such a function at any
# place, as `map(f!, a)`, `a |> f!` and `mapreduce(g, (u, v) -> u .+= v, a)`.
_writes_arguments(args, caller) = any(a -> _writes_given(a, caller), args)
# Whether the value of `f` can be a function that writes into what it is given: `f!`, `v -> maximum(f!(v))`, `sum ∘ f!`.
function _writes_given(f, caller)
    _is_writing_name(f) && return true
    f isa Expr && f.head ∉ (:quote, :inert) || return false
    again(x) = _writes_given(x, caller)
    f.head === :do && return again(_do_as_call(f))
    f.head in (:->, :function) && return _can_write(last(f.args), caller) || again(last(f.args))
    f.head === :call || _is_dotted_call(f) || return any(again, f.args)
    # The function that a call names is called there. One that the call is given can come back from it. But of a function that
    # Julia's `sum`, `map` and the like are given, only what it returns comes back.
    returned(g) = Meta.isexpr(g, (:->, :function)) ? again(last(g.args)) :
        !(_is_writing_name(g) || (Meta.isexpr(g, :call) && _julias_name(first(g.args), caller) === :∘)) && again(g)
    given = _given_in(f)
    called = _called_places(_julias_name(first(f.args), caller), given)
    any(((i, a),) -> i in called ? returned(a) : again(a), enumerate(given))
end
# Which of the arguments `given` Julia's function `name` calls, without ever handing them on.
function _called_places(name, given)
    places = findall(!_is_keyword, given)
    name === :|> ? last(places, 1) : first(places, name in _MAP_REDUCING ? 2 : name in _CALLING ? 1 : 0)
end
# Whether `x` has a write in it, or a call that is handed a function that writes.
_can_write(x, caller) = x isa Expr && x.head ∉ (:quote, :inert, :kr_gives) && (_is_write(x) ||
    (x.head in (:call, :.) && _writes_arguments(x.args[2:end], caller)) || any(a -> _can_write(a, caller), x.args))
_has_write(x) = x isa Expr && x.head !== :kr_gives && (_is_write(x) || any(_has_write, x.args))
_is_write(x) = x.head in (:call, :.) ? _is_writing_name(first(x.args)) :
    (x.head in (:(=), :.=) || haskey(_kr_updates, x.head)) &&
        (startswith(String(x.head), ".") || any(a -> Meta.isexpr(a, (:ref, :.)), _targets(first(x.args))))
# What `a = ...` and `(a, b[1]) = ...` write to.
_targets(x) = Meta.isexpr(x, :tuple) ? x.args : Any[x]
# `x` with its calls that write into an argument, where each argument that is one of the names `made`, or is read from
# one, is a value of its own by the function `own`. Every argument is asked: `map!(f, a, b)` writes into its second. An
# anonymous function and a generator run more than once and hold no such name.
function _own_writes(x, made, caller, own=_OWN_VALUE)
    x isa Expr && x.head ∉ (:quote, :inert, :macrocall, :->, :generator) || return x
    args = Any[_own_writes(a, made, caller, own) for a in x.args]
    owned(given) = Any[_own_argument(a, made, caller, own) for a in given]
    if x.head === :do
        f, given... = first(args).args
        _writes_arguments(Any[f, last(args), given...], caller) && (args[1] = Expr(:call, f, owned(given)...))
    elseif x.head === :call
        _writes_arguments(args, caller) && (args = Any[first(args), owned(args[2:end])...])
    elseif _is_dotted_call(x)
        given = last(args).args
        _writes_arguments(Any[first(args), given...], caller) && (args[2] = Expr(:tuple, owned(given)...))
    end
    Expr(x.head, args...)
end
# `f(a) do v ... end` as the call that it is, `f(v -> ..., a)`.
_do_as_call(x) = ((f, given...) = first(x.args).args; Expr(:call, f, last(x.args), given...))
# Functions whose value is a view of an argument, or that argument: a write into the one is a write into the other.
const _VIEWS = (:view, :reshape, :vec, :transpose, :adjoint, :parent, :identity, :selectdim, :eachcol, :eachrow,
    :eachslice, :PermutedDimsArray, :reinterpret, :Transpose, :Adjoint, :Symmetric, :Hermitian, :Diagonal,
    :LowerTriangular, :UpperTriangular, :UnitLowerTriangular, :UnitUpperTriangular)
# Which part of `x` is what `x` is a view of, as the second of `vec(a)`; nothing where `x` is no view.
function _viewed_place(x)
    Meta.isexpr(x, (Symbol("'"), :(::))) && return 1
    Meta.isexpr(x, :call) && _called_name(first(x.args)) in _VIEWS || return nothing
    # The array follows a type in `reinterpret(T, a)`.
    find = _called_name(first(x.args)) === :reinterpret ? findlast : findfirst
    place = find(a -> !Meta.isexpr(a, (:parameters, :kw)), x.args[2:end])
    isnothing(place) ? nothing : place + 1
end
# `a` with `change` made of each part that its value can be, hold or share memory with: `vec(change(x))` for `vec(x)`,
# `(change(x), change(y))[1]` for `(x, y)[1]`, and `f(change(x))` for a function `f` that can hand on what it is given.
function _change_parts(change, a, caller)
    a isa Expr || return change(a)
    again(x) = _change_parts(change, x, caller)
    each(from) = Expr(a.head, Any[i < from ? x : again(x) for (i, x) in enumerate(a.args)]...)
    place = _viewed_place(a)
    if _is_own_value(a)
        change(a)
    elseif !isnothing(place)
        Expr(a.head, Any[i == place ? again(x) : x for (i, x) in enumerate(a.args)]...)
    elseif a.head in (:tuple, :vect, :parameters, :..., :block, :let, :if, :elseif, :&&, :||, :try)
        each(1)
    elseif a.head in (:kw, :(=))
        each(2)
    elseif a.head === :do
        f, _, given... = again(_do_as_call(a)).args
        Expr(:do, Expr(:call, f, given...), last(a.args))
    elseif a.head === :call || _is_dotted_call(a)
        given = _given_in(a)
        # A call that writes was given values of its own.
        _writes_arguments(Any[first(a.args), given...], caller) && return a
        _can_hold_entries(a, caller) || _is_asked(a, caller) || return a
        a.head === :call ? each(2) : Expr(:., first(a.args), Expr(:tuple, map(again, given)...))
    elseif _is_typed_list(a, caller)
        each(2)
    elseif _is_read_from_name(a, caller)
        change(a)
    elseif a.head in (:., :ref, :kr_at)
        Expr(a.head, again(first(a.args)), a.args[2:end]...)
    else
        a
    end
end
# Whether `x` is a name, or a field or an entry of what a name holds, as `p.q[1]`.
_is_read_from_name(x, caller) = x isa Symbol || (Meta.isexpr(x, (:., :ref, :kr_at)) && !_is_dotted_call(x) &&
    !_is_typed_list(x, caller) && _is_read_from_name(first(x.args), caller))
_is_own_value(x) = Meta.isexpr(x, :call, 2) && first(x.args) in (_OWN_VALUE, _OWN_QUANTITY)
_own_argument(a, made, caller, own) = _change_parts(x -> _kr_root(x) in made ? Expr(:call, own, x) : x, a, caller)
# The argument as it was before, for a function of `bindings`, which is called and not written into an equation.
_given_argument(a, caller) = _change_parts(x -> _is_own_value(x) ? last(x.args) : x, a, caller)
_without_own_values(x) = !(x isa Expr) ? x : _is_own_value(x) ?
    _without_own_values(last(x.args)) : Expr(x.head, Any[_without_own_values(a) for a in x.args]...)

# The rewritten `body` of an update, in which `fresh` are the names that this pass added, and `counting` those that count
# a loop of the text. A name that holds what the text names, as `x` before the draw in `append!(x, randn(rng, length(x)))`,
# gets no copy, and the line is refused like `append!(x, y)`.
function _own_arguments(body, fresh, counting, known, caller, texts)
    named, chosen = Set{Symbol}(), Dict{Symbol,Vector{Any}}()
    function look(x)
        x isa Expr || return
        x.head === :for && Meta.isexpr(first(x.args), :(=)) && _syntax_names!(counting, first(first(x.args).args))
        if x.head === :(=) && first(x.args) in fresh
            value = _ValueNames(_spelled_out(last(x.args), caller), counting)
            all(n -> n in fresh && n ∉ named, value.names) || push!(named, first(x.args))
            fields = get!(Vector{Any}, chosen, first(x.args))
            append!(fields, value.fields)
            foreach(n -> append!(fields, copy(get(Vector{Any}, chosen, n))), value.names)
        end
        foreach(look, x.args)
    end
    look(body)
    isempty(fresh) && return body
    said = _values_said!(Dict{Symbol,Any}(), body, fresh, texts)
    told(n) = haskey(said, n) ? (said[n], _value_ways(said[n], counting, known, caller), _asked_value(said[n], caller)) : nothing
    # A name that the pass made is no part of what the author wrote, on the left side either.
    shown(x) = _put_back(Meta.isexpr(x, :(=)) && haskey(said, first(x.args)) ? last(x.args) : x, said)
    _own_statements(body, setdiff(fresh, named), chosen, told, shown, caller)
end
# The value of each name in `fresh`, in the author's words. Where the lowering put `argument = p` and `argument = q` into the
# branches of an `if`, that is `c ? p : q` again. `texts` has what the author wrote for a name (`_SyntaxScope`).
function _values_said!(said, x, fresh, texts)
    x isa Expr || return said
    if x.head === :(=) && first(x.args) in fresh
        said[first(x.args)] = _put_back(_record_copies(last(x.args), get(texts, first(x.args), nothing)), said)
    elseif x.head === :kr_call
        targets, call = x.args
        call = _as_drawn(_put_back(call, said))
        for (i, n) in enumerate(targets)
            n in fresh && (said[n] = length(targets) == 1 ? call : Expr(:ref, call, i))
        end
    elseif x.head === :if && length(x.args) == 3
        yes, no = (_values_said!(copy(said), x.args[i], fresh, _arm_texts(texts, x, i)) for i in 2:3)
        for n in union(keys(yes), keys(no))
            a, b = get(yes, n, nothing), get(no, n, nothing)
            said[n] = a == b || isnothing(b) ? a : isnothing(a) ? b : Expr(:if, _put_back(first(x.args), said), a, b)
        end
    else
        foreach(a -> _values_said!(said, a, fresh, texts), x.args)
    end
    said
end
# The texts of the names in the arm `i` of the `if` statement `x`. The lowering writes the choice `n = c ? a : b` as such an
# `if`, in which both arms give `n` its value, and `texts` has the whole choice for `n`.
function _arm_texts(texts, x, i)
    split(n) = Meta.isexpr(texts[n], (:if, :elseif), 3) && all(a -> _gives_value(a, n), x.args[2:3])
    names = filter(split, collect(keys(texts)))
    isempty(names) ? texts : merge(texts, Dict{Symbol,Any}(n => _strip_block(texts[n].args[i]) for n in names))
end
_gives_value(x, n) = x isa Expr && ((x.head === :(=) && first(x.args) === n) || any(a -> _gives_value(a, n), x.args))
# The named tuple `x` with each `copy(p)` that its `text` gives a field. The lowering puts `p` there, since a new named
# tuple has a copy of what it is given (`_record_literal`).
function _record_copies(x, text)
    Meta.isexpr(x, :kr_record) && _is_record(text) || return x
    entries = Meta.isexpr(first(text.args), :parameters) ? first(text.args).args : text.args
    length(entries) == length(x.args) || return x
    given = Any[Meta.isexpr(e, :...) ? only(e.args) : last(_entry_pair(e)) for e in entries]
    Expr(:kr_record, (k => (_is_copy(v) && last(v.args) == value ? v : value) for ((k, value), v) in zip(x.args, given))...)
end
function _put_back(x, said)
    x isa Symbol && return get(said, x, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    x.head === :kr_record || return Expr(x.head, Any[_put_back(a, said) for a in x.args]...)
    entry((name, value)) = (value = _put_back(value, said); isnothing(name) ? Expr(:..., value) : Expr(:kw, name, value))
    Expr(:tuple, Expr(:parameters, map(entry, x.args)...))
end
# The places of the text that `x` can be, for each way that its choices can go: `p` where `c` holds and `q` where it does
# not, for `c ? p : q`. `known` are the names of quantities. An entry stays as it is written, `bank[i]`: it is a copy
# wherever it is read, and the build looks at what `bank` holds.
function _value_ways(x, counting, known, caller, conditions=())
    choice = _first_choice(x)
    if isnothing(choice)
        spelled = _spelled_out(x, caller, true)
        Meta.isexpr(x, :ref) && Meta.isexpr(spelled, :ref) &&
            return _is_dotted_name(first(spelled.args)) && _kr_root(spelled) in known ? Any[(conditions, Any[x])] : Any[]
        places = filter!(place -> _kr_root(place) in known, unique(_ValueNames(spelled, counting).places))
        return isempty(places) ? Any[] : Any[(conditions, places)]
    end
    c, yes, no = choice.args
    way(arm, holds) = _value_ways(_replace_node(x, choice, _strip_block(arm)), counting, known, caller,
        (conditions..., (c, holds)))
    append!(way(yes, true), way(no, false))
end
function _first_choice(x)
    x isa Expr && x.head ∉ (:->, :comprehension, :typed_comprehension, :generator, :quote, :inert) || return nothing
    x.head in (:if, :elseif) && length(x.args) == 3 && return x
    for a in x.args
        found = _first_choice(a)
        isnothing(found) || return found
    end
    nothing
end
# The right sides and the conditions are equations. A call that is a statement calls an update, which takes names. The
# pass has written every `elseif` as an `if` inside the `else` by now, so a statement can stand in front of each condition.
# `chosen` has, for a name, each `values[p.q]` that its value can be: the entry of the author's `values` where the build
# knows `p.q` as the name of a field (`_kr_chosen`), and an array of its own where `p.q` holds indices. So a statement
# that writes into such a name follows one that asks the build (`_kernel_picks_no_field`). `told` gives, for a name,
# its value as the author wrote it, the places of the text that it can be, and the text of a call that it can come from.
# The call of an update that is told such a name follows a question too: the build knows whether the update writes there
# (`_kernel_tells_no_part`). `shown` puts the author's words back into a statement, in the place of the names of this pass.
function _own_statements(x, made, chosen, told, shown, caller)
    x isa Expr || return x
    if x.head in (:call, :kr_call)
        call = x.head === :call ? x : last(x.args)
        # A method without `!` writes nothing that it is given (`_check_given_argument`). A draw does, and `next` can.
        called = first(call.args)
        called isa Symbol && !endswith(String(called), "!") && called !== :next && called ∉ values(_DRAW_METHODS) && return x
        asked = Any[]
        for n in sort!(collect(_syntax_names!(Set{Symbol}(), Expr(:tuple, call.args[2:end]...))))
            part, ways, value = something(told(n), (nothing, (), nothing))
            isempty(ways) && isnothing(value) || push!(asked, Expr(:kr_told, QuoteNode.((call, n, part, ways, value))...))
        end
        return isempty(asked) ? x : Expr(:block, asked..., x)
    end
    assigns = x.head in (:(=), :.=) || haskey(_kr_updates, x.head)
    assigns || x.head in (:if, :elseif) ||
        return Expr(x.head, Any[_own_statements(a, made, chosen, told, shown, caller) for a in x.args]...)
    value = assigns ? last(x.args) : first(x.args)
    given = _own_writes(value, made, caller)
    statement = assigns ? Expr(x.head, first(x.args), given) :
        Expr(x.head, given, Any[_own_statements(a, made, chosen, told, shown, caller) for a in x.args[2:end]]...)
    asked = Any[Expr(:kr_picks, last(field.args), QuoteNode(field),
        QuoteNode(shown(_replace_node(assigns ? x : value, n, field)))) for n in _owned_names!(Symbol[], given)
        for field in unique(get(Vector{Any}, chosen, n))]
    isempty(asked) ? statement : Expr(:block, asked..., statement)
end
function _owned_names!(names, x)
    x isa Expr || return names
    _is_own_value(x) && push!(names, _kr_root(last(x.args)))
    foreach(a -> _owned_names!(names, a), x.args)
    unique!(names)
end

# The names whose array the value of an expression is, or is read from, by ReactiveKernels' rule: a name, a field, one
# entry or a view of it. None where the statement makes the value. `counting` are the names that count a loop.
# `places` has each as the text reads it, as `z.A` for the name `z`, and `fields` are the `values[p.q]` of the expression.
struct _ValueNames
    names::Vector{Symbol}
    places::Vector{Any}
    fields::Vector{Any}
end
_ValueNames(x, counting) = _value_names!(_ValueNames(Symbol[], Any[], Any[]), x, counting)
function _value_names!(found::_ValueNames, x, counting)
    follow(a) = _value_names!(found, a, counting)
    name(n, place) = (push!(found.names, n); push!(found.places, place); found)
    x isa Symbol && return name(x, x)
    x isa Expr || return found
    place = _viewed_place(x)
    if !isnothing(place)
        follow(x.args[place])
    elseif x.head in (:if, :elseif)
        foreach(follow, x.args[2:end])
    elseif x.head in (:&&, :||)
        foreach(follow, x.args)
    elseif x.head === :block
        follow(last(x.args))
    elseif x.head === :ref       # `x[1:2]`, `A[:, 1]` and `x[order]` are arrays of their own
        all(i -> _is_one_index(i, counting), x.args[2:end]) && follow(first(x.args))
        _is_choice_of_field(x) && push!(found.fields, x)
    elseif x.head === :. && !Meta.isexpr(last(x.args), :tuple)       # `bank[i].p` is a field of one entry
        root = _kr_root(x)
        root isa Symbol ? name(root, x) : follow(root)
    end
    found
end
# `values[family.scale]`, which the build reads as a field where it knows the name `family.scale`.
_is_choice_of_field(x) = Meta.isexpr(x, :ref, 2) && Meta.isexpr(x.args[2], :., 2) && _is_dotted_name(x.args[2]) &&
    _kr_isfield(x.args[1])
# Whether the index `i` takes one entry, as far as its spelling says, by the rule of ReactiveKernels.
function _is_one_index(i, counting)
    i isa Symbol && return i in counting || i in (:end, :begin)
    Meta.isexpr(i, :call) || return i isa Integer
    name = _called_name(first(i.args))
    name in (:length, :firstindex, :lastindex) || (name === :size && length(i.args) == 3) ||
        (name in (:+, :-, :*, :÷, :%, :div, :rem, :mod, :mod1, :min, :max) &&
            all(a -> _is_one_index(a, counting), i.args[2:end]))
end

# ---- A write into what the text names ------------------------------------

# Julia's own functions whose value can be an argument as it is, one entry of it, or an array on its memory. For
# ReactiveKernels such a value is an array of its own, so a write into it would be lost or would change a quantity
# behind the build. `_spelled_out` writes such a call as what it can hand on: `flag ? x : w` for `ifelse(flag, x, w)`.
#
# The list was held against the functions that Base, LinearAlgebra, Random and Statistics of Julia 1.10.12 export, but for
# those of files, tasks and printing: each was called with arrays in 38 forms, and asked whether the result is an
# argument, or changes one when it is written into. Left out are the views that ReactiveKernels follows itself
# (`_VIEWS`), and those that hand on an entry of a tuple or of an array of arrays, or the value of a function that they are
# given, which the build answers by the types (`_can_hold_entries`).
#
# The refusal goes by the call, not by the types: `float(x)` of whole numbers and `permutedims(A)` of a matrix are arrays
# of their own in Julia, and are refused with the others.
const _HANDS_ON_LAST = (:oftype, :convert)
const _HANDS_ON_ONLY = (:float, :real, :conj, :values, :dropdims, :permutedims, :UpperHessenberg, :htol, :ltoh)
const _HANDS_ON_ANY = (:something, :coalesce, :Bidiagonal, :Tridiagonal, :SymTridiagonal)
# Those of numbers, and of an array of numbers. They hand on an array only where a function of Julia's writes into it: a
# function `f!` of the author can take a number first, as in `scale!(maximum(x), copy(y))`.
const _HANDS_ON_LARGEST = (:max, :min, :clamp)
const _HANDS_ON_ENTRY = (:first, :last, :only, :maximum, :minimum)

# The name of the function of Julia's own that a text calls as `f` or `M.f`, or nothing.
function _julias_name(f, caller)
    name = _called_name(f)
    within = f isa GlobalRef ? f.mod : f isa Symbol ? caller : Meta.isexpr(f, :., 2) ? _kr_module(first(f.args), caller) : nothing
    within isa Module && name isa Symbol && isdefined(within, name) || return nothing
    found = getglobal(within, name)
    found isa Function || (found isa Type && Base.unwrap_unionall(found) isa DataType) || return nothing
    home = nameof(Base.moduleroot(parentmodule(found)))
    home in (:Base, :Core, :LinearAlgebra, :Random, :Statistics) ? nameof(found) : nothing
end
# `x` with every such call spelled out. `julias`: a function of Julia's own writes into the value.
function _spelled_out(x, caller, julias=false)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    if x.head === :macrocall
        Meta.isexpr(last(x.args), :ref) && _called_name(first(x.args)) === Symbol("@view") || return x
        return Expr(:call, GlobalRef(Base, :view), Any[_spelled_out(a, caller, julias) for a in last(x.args).args]...)
    end
    called = x.head === :call ? _julias_name(first(x.args), caller) : nothing
    called === :|> && length(x.args) == 3 && return _spelled_out(Expr(:call, x.args[3], x.args[2]), caller, julias)
    x.head in (:call, :.) && _is_writing_name(first(x.args)) && (julias = !isnothing(_julias_name(first(x.args), caller)))
    parts = Any[_spelled_out(a, caller, julias) for a in x.args]
    whole = Expr(x.head, parts...)
    listed(a) = _is_typed_list(a, caller) ? Expr(:vect, a.args[2:end]...) : a
    # The names of a value that the build follows are not those of a text, so it is read in `Base` (`_given_places!`).
    entry(all, at, whole) = _entry_spelled_out(all, at, whole, caller === Base)
    x.head === :ref && return entry(listed(first(parts)), parts[2:end], whole)
    x.head === :. && last(parts) isa QuoteNode && return entry(first(parts), parts[2:end], whole)
    isnothing(called) && return whole
    given = Any[a for a in parts[2:end] if !Meta.isexpr(a, (:parameters, :kw))]
    n = length(given)
    any(a -> Meta.isexpr(a, :...), given) || n == 0 ? whole :
        called === :ifelse && n == 3 ? Expr(:if, given...) :
        called in _HANDS_ON_LAST && n == 2 ? last(given) :
        called in _HANDS_ON_ONLY && n == 1 ? only(given) :
        called === :repeat && length(x.args) == 2 ? only(given) :        # with nothing said of how often
        called in _HANDS_ON_ANY || (julias && called in _HANDS_ON_LARGEST) ? _one_of(given) :
        called in _HANDS_ON_ENTRY && n == 1 ?
            entry(listed(only(given)), [], julias ? Expr(:ref, only(given), 1) : whole) :
        called === :getindex && n > 1 ? entry(listed(first(given)), given[2:end], Expr(:ref, given...)) :
        called in (:getfield, :getproperty) && n == 2 && last(given) isa QuoteNode ?
            entry(first(given), given[2:2], Expr(:., given...)) :
        called === :get && n == 3 ?
            _one_of(Any[entry(first(given), given[2:2], julias ? Expr(:ref, first(given), 1) : nothing), last(given)]) :
        called in (:promote, :reim) ? Expr(:tuple, given...) :
        called === :minmax ? Expr(:tuple, _one_of(given), _one_of(given)) : whole
end
_one_of(parts) = foldr((a, b) -> Expr(:if, true, a, b), parts)
# Whether `x` is a list with the type of its entries, as `Any[x, w]`, which the parser reads as an entry of `Any`.
function _is_typed_list(x, caller)
    Meta.isexpr(x, :ref) || return false
    T = first(x.args)
    _function_named(Meta.isexpr(T, :curly) ? first(T.args) : T, caller) isa Type
end
# One entry of `(x, w)`, `[x, w]` or `(; a=x)`, which the text writes out: the one at a number or a name, and any of them
# at an index that the text does not say. `(x, w)[2:2]` is `(w,)`, and stays as it is where the text does not say which
# entries these are. `whole` stands for the entry of any other value. In a value that the build follows (`built`) an index
# that is no number can be a vector of them, as a field can.
function _entry_spelled_out(all, at, whole, built)
    # One entry of `(x, w)[1:n]` can be any of the list.
    some = Meta.isexpr(all, :ref, 2) && _names_several(all.args[2:2]) && length(at) < 2 && !_names_several(at)
    some && return (one = _entry_spelled_out(first(all.args), [], nothing, false); isnothing(one) ? whole : one)
    Meta.isexpr(all, (:tuple, :vect)) && !isempty(all.args) && length(at) < 2 || return whole
    entries = Meta.isexpr(first(all.args), :parameters) ? first(all.args).args : all.args
    # The other entries are not read, but a write in one of them is made.
    any(a -> Meta.isexpr(a, :...) || _has_write(a), entries) && return whole
    named(a) = Meta.isexpr(a, (:kw, :(=))) ? first(a.args) : a
    value(a) = Meta.isexpr(a, (:kw, :(=))) ? last(a.args) : a
    i = isempty(at) ? nothing : only(at)
    i isa Integer && return i in eachindex(entries) ? value(entries[i]) : whole
    i isa QuoteNode && return (k = findfirst(a -> named(a) === i.value, entries); isnothing(k) ? whole : value(entries[k]))
    if _names_several(at)
        places = _places_named(i, eachindex(entries))
        return isnothing(places) || entries !== all.args ? Expr(:ref, all, i) : Expr(all.head, entries[places]...)
    end
    built && !isnothing(i) ? whole : _one_of(Any[value(a) for a in entries])
end
# Whether the index `at` is written as one of several entries: `:`, `1:n` or `[2, 1]`.
_names_several(at) = length(at) == 1 && (i = only(at);
    i isa Colon || Meta.isexpr(i, :vect) || _called_name(Meta.isexpr(i, :call) ? first(i.args) : i) === :(:))
# The places among `all` that such an index names, or nothing if the text does not say them.
function _places_named(i, all)
    Meta.isexpr(i, (:vect, :call)) || return all
    numbers = i.head === :vect ? i.args : i.args[2:end]
    Base.all(n -> n isa Integer && !(n isa Bool), numbers) || return nothing
    places = i.head === :vect ? Int[numbers...] : length(numbers) == 2 ? range(numbers...) :
        length(numbers) == 3 && !iszero(numbers[2]) ? (numbers[1]:numbers[2]:numbers[3]) : return nothing
    issubset(places, all) ? places : nothing
end

# Refuse each statement of a text that writes into what the text names through such a call, whichever update or equation
# it stands in. ReactiveKernels refuses the others, as `sort!(x)`, and says which argument a call writes into. `known` are
# the names of quantities, also where the module has a function of the name. `updates` says of a name whether a call of it
# is one of an update: such a call is told values, and the build asks what the update writes (`_kernel_tells_no_part`).
function _check_writes(updates, caller, update, known, x, line=LineNumberNode(0, nothing))
    x isa LineNumberNode && return x
    x isa Expr || return line
    again(a) = (line = _check_writes(updates, caller, update, known, a, line))
    check(value, said) = _check_write(updates, caller, update, known, value, said, line)
    if x.head in (:block, :return, :local, :&&, :||)
        foreach(again, x.args)
    elseif x.head in (:if, :elseif, :while)
        check(first(x.args), first(x.args))
        foreach(again, x.args[2:end])
    elseif x.head === :for
        again(last(x.args))
    elseif x.head in (:(=), :.=) || haskey(_kr_updates, x.head)
        check(last(x.args), x)
    elseif x.head ∉ (:->, :function, :quote, :macrocall)
        check(x, x)
    end
    line
end
# The names among `names` into whose values the text `x` writes, by ReactiveKernels' own check of an equation.
_written_names(x, caller, names, counting=()) = ReactiveKernels._written_values(x, caller, names, counting)
function _check_write(updates, caller, update, known, x, said, line)
    plain = _without_updates(updates, x)
    spelled = _spelled_out(plain, caller)
    spelled == plain && return
    quantities = filter!(_syntax_names!(Set{Symbol}(), spelled)) do n
        n in known || !(n in _KERNEL_CONSTANTS || (isdefined(caller, n) && getglobal(caller, n) isa Union{Function,Type,Module}))
    end
    written(e) = _written_names(e, caller, quantities)
    # The names that `e` writes into only through such a call: what is still written where the value of each such call is
    # copied is ReactiveKernels' to refuse. Its check sees through some of these calls itself, and more of them from 0.2.363
    # on, so what it sees in the plain text does not tell the two apart.
    function behind(e)
        e = _without_updates(updates, e)
        setdiff(written(_spelled_out(e, caller)), written(_with_copies(e, _handing_on!(Any[], e, caller))))
    end
    names = behind(x)
    isempty(names) && return
    part, places = something(_part_to_copy(behind, x, caller), (nothing, names))
    _through_entries(x, part) &&
        _refuse_write(update, places, said, part, line; is="can be or hold", copied=:deepcopy)
    _refuse_write(update, places, said, part, line)
end
# Whether what `x` writes into is an entry of `part`: in `sort!(part[1])`, and where a function gets each entry, as in
# `map(sort!, part)`, `sort!.(part)` and `sum(sort!(v)[1] for v in part)`. A `copy` of `part` has the same entries. But
# `part[1] = 0.0` and `part[1:2] .= 0.0` write into `part` itself. `part[1] .= 0.0` writes into the array that is the entry,
# and `part.a .= 0.0` into that of the field. So does `part[i] .= 0.0` where `i` is a number, which the text does not say.
function _through_entries(x, part)
    x isa Expr && x.head ∉ (:quote, :inert) || return false
    _reads_entry(x, part) && return true
    if (x.head in (:(=), :.=) || haskey(_kr_updates, x.head)) && any(t -> _reads_entry(t, part), _targets(first(x.args)))
        target = first(x.args)
        several = Meta.isexpr(target, :ref) && any(i -> _names_several((i,)), target.args[2:end])
        return startswith(String(x.head), ".") && !several
    end
    given = _is_dotted_call(x) ? last(x.args).args :
        x.head === :call && _called_name(first(x.args)) in _CALLING ? x.args[2:end] :
        x.head in (:generator, :filter) ? Any[last(a.args) for a in x.args[2:end] if Meta.isexpr(a, :(=))] : Any[]
    any(a -> a === part, given) || any(a -> _through_entries(a, part), x.args)
end
# `x` with the arguments of each call of an update in the place of the call.
function _without_updates(updates, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    args = Any[_without_updates(updates, a) for a in x.args]
    x.head === :call && updates(first(x.args)) || return Expr(x.head, args...)
    given = Any[]
    for a in args[2:end]
        Meta.isexpr(a, :parameters) ? append!(given, a.args) : push!(given, a)
    end
    Expr(:tuple, Any[Meta.isexpr(a, :kw) ? last(a.args) : a for a in given]...)
end
# The part of `x` to copy so that one of the names in `names(x)` is not there any more, and what of the text that part can
# be; or nothing. The parts are copied one after the other, the innermost first: in `lmul!(maximum(x), float(x))` the copy
# of `maximum(x)` changes nothing, and that of `float(x)` does.
function _part_to_copy(names, x, caller)
    left = names(x)
    parts = isempty(left) ? Any[] : _handing_on!(Any[], x, caller)
    for i in eachindex(parts)
        now = names(_with_copies(x, parts[1:i]))
        if length(now) < length(left)
            shown = _ValueNames(_spelled_out(parts[i], caller, true), Set{Symbol}())
            places = unique!(Any[place for (n, place) in zip(shown.names, shown.places) if n in left])
            isempty(places) || return parts[i], places
            # The part has a name of the text's own for what is written, as `[f][1]` in `[f][1][1]` behind `f = (y,)[1:1]`. A
            # copy of that is a new list with the same arrays. So the largest part is to be copied whose copy does as much. What
            # `=` puts a value into is an entry of the array that is written, and no array itself.
            assigned = _assigned_parts!(Any[], x)
            part = findlast(parts) do p
                !any(a -> a === p, assigned) && issubset(names(_with_copies(x, Any[parts[1:i-1]..., p])), now)
            end
            return parts[something(part, i)], Any[setdiff(left, now)...]
        end
        left = now
    end
    nothing
end
# The left sides of `=`, `+=` and the like in `x`, without those of `.=` and `.+=`, which write into the array that they name.
function _assigned_parts!(found, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return found
    (x.head === :(=) || (haskey(_kr_updates, x.head) && !startswith(String(x.head), "."))) &&
        append!(found, _targets(first(x.args)))
    foreach(a -> _assigned_parts!(found, a), x.args)
    found
end
# The calls in `x` that can hand on what the text names, the innermost first.
function _handing_on!(parts, x, caller)
    x isa Expr && x.head ∉ (:quote, :inert) || return parts
    foreach(a -> _handing_on!(parts, a, caller), x.args)
    spelled = _spelled_out(x, caller, true)
    spelled == x || isempty(_ValueNames(spelled, Set{Symbol}()).names) || push!(parts, x)
    parts
end
# `x` with a copy of each of `parts` in its place, also of one that stands inside another.
function _with_copies(x, parts)
    x isa Expr || return x
    y = Expr(x.head, Any[_with_copies(a, parts) for a in x.args]...)
    any(p -> p === x, parts) ? Expr(:call, GlobalRef(Base, :copy), y) : y
end
# `is` says whether `part` is what the text names, can be or hold it, or can share memory with it, and `copied` which
# function copies it.
@noinline function _refuse_write(update, places, said, part, line; is="can be", copied=:copy)
    said, part = _kr_written(said), _kr_written(part)
    shown = join(("`$n`" for n in places), ", ", " or ")
    itself = isnothing(part) ? "" : ", where `$(_statement_said(part))` $is " *
        (length(places) == 1 ? shown : "one of them") * (endswith(is, "with") ? "" : " itself")
    throw(ArgumentError(string(isnothing(update) ? "an equation" : "`$update`", " writes into $shown in `",
        _statement_said(said), "`$itself. A value is computed once and shared, so what reads `$(first(places))` could find ",
        "it as it was before the write or after it. Write into a copy, `$copied($(_statement_said(something(part, first(places)))))`, ",
        "and assign `$(first(places))` its new value where it has to change.", _place_said(line))))
end

# `called` is an update that writes a field of `part`, a copy of what `places` name; or with `returned` one that writes `part`,
# the value of a call, where `places` has what the author can have meant. With `way` it writes a field of a part of that
# value, as of `wrapped(p).inner`, and `places` has what the part can be.
@noinline function _refuse_told(update, called, part, places, line; returned=false, way::Tuple=())
    said, one = _statement_said(part), length(places) == 1
    all_of_them(last) = join(("`$n`" for n in places), ", ", last)
    itself = isempty(way) ? "what it is told there" : "`$(_statement_said(_part_said(part, way)))`" *
        (isempty(places) ? "" : ", which can be $(all_of_them(" or "))")
    lost, instead = if returned
        "The value of `$said` has no name, so nothing reads the write after the call",
        (isempty(way) ? "Call `$called` with the name of what it is to write$(isempty(places) ? "" : ", as `$(first(places))`"); " *
            "or give the value" : "Give the value") *
            " a name first, as in `r = $said`, and call `$called` with `r`; or, if `$called` alone needs the new value, " *
            "give that a name of its own there"
    else
        place = first(places)
        "That is a named tuple of its own, so $(all_of_them(" and ")) would stay as $(one ? "it is" : "they are")",
        Meta.isexpr(place, :ref) ?
            "Give the entry a name, as in `row = $place`, call `$called` with that name, and then write `$place = row`" :
            "Call `$called` with the name of what it is to write, as `$place`" *
                (one ? "" : ", in an `if` with a call for each of them") * "; or with `copy($place)` where `$place` is to stay as it is"
    end
    throw(ArgumentError(string(isnothing(update) ? "an equation" : "`$update`", " calls `$called` with `$said`, and `$called` ",
        "writes $(returned && isempty(way) ? "" : "a field of ")", itself, ". ", lost, ". ", instead, ".", _place_said(line))))
end
# The part of `x` that `way` leads to: `x.inner[1]` for `(:inner, 1)`.
_part_said(x, way::Tuple) = foldl((a, at) -> at isa Symbol ? Expr(:., a, QuoteNode(at)) : Expr(:ref, a, at), way; init=x)

# ---- Expressions ---------------------------------------------------------

# `text` is the expression that a refusal shows for the value (`_made_text`): `x` where the author wrote it, the
# author's whole expression where `x` is a part of it, and `_NO_TEXT` where this pass wrote `x`.
function _save!(s, out, x, stem=:value; text=x)
    name = _fresh!(s, stem)
    text === _NO_TEXT || (s.texts[name] = text)
    _lower_choices!(s, out, name, x)
    name
end
# The text of the expression whose value the name `n` of `fresh` holds, as the author wrote it, or `nothing` where
# there is none to show: a refusal says a value that has no name in the text by its expression (`_said_name`).
# - The names that this pass put into the expression are written out again, each as its own expression.
# - There is no text where one of them has none, as the counter of a loop; where the expression holds a form of
#   this pass or a draw, which the author did not write so; and where it prints on several lines, as a value
#   with `if` does, which a sentence of a refusal cannot hold.
# - The number of rounds of a loop has none: this pass computes it from the range, as `length(v)` for `x in v` and
#   `max(n - 1, 0)` for `2:n`, and the author wrote neither.
# - The name for `a && f!(z)` holds the value of the whole, so its text is the whole and not the left side that it
#   is first given.
struct _NoText end
const _NO_TEXT = _NoText()
function _made_text(s::_SyntaxScope, n::Symbol)
    x = _written_out(s, get(s.texts, n, _NO_TEXT), Symbol[n])
    x === _NO_TEXT && return nothing
    text = string(x)
    occursin('\n', text) ? nothing : text
end
# `open` are the added names that are being written out, so that none is written out inside itself.
function _written_out(s::_SyntaxScope, @nospecialize(x), open::Vector{Symbol})
    if x isa Symbol
        Base.isidentifier(x) || Base.isoperator(x) || return _NO_TEXT
        x in s.fresh || return x
        haskey(s.texts, x) && x ∉ open || return _NO_TEXT
        return _written_out(s, s.texts[x], Symbol[open; x])
    end
    x isa Expr || return x isa Union{Number,AbstractString,AbstractChar,QuoteNode,Nothing} ? x : _NO_TEXT
    startswith(String(x.head), "kr_") && return _NO_TEXT
    args = Any[]
    for a in x.args
        a = _written_out(s, a, open)
        a === _NO_TEXT && return _NO_TEXT
        push!(args, a)
    end
    Expr(x.head, args...)
end

# ---- A choice that the build decides -------------------------------------

# A condition that the build of a method decides whatever its names hold
# (kernel_static.jl): `isnothing(x)`, `x isa T`, a size compared with an
# integer, and `!`, `&&`, `||` of these. A name alone can hold a value of the
# run, so `c ? a : b` on a name stays a value (`_kr_chosen`).
function _is_build_condition(c)
    c = _strip_block(c)
    c isa Expr || return false
    if c.head === :call
        f, args = c.args[1], c.args[2:end]
        f === :! && length(args) == 1 && return _is_build_condition(args[1])
        f === :isnothing && length(args) == 1 && return _is_dotted_name(args[1])
        f === :isa && length(args) == 2 && return _is_dotted_name(args[1])
        return f in _SIZE_COMPARISONS && length(args) == 2 && any(_is_size, args) &&
            all(a -> a isa Integer || _is_size(a), args)
    end
    c.head in (:&&, :||) && all(_is_build_condition, c.args)
end
const _SIZE_COMPARISONS = (:(==), :(!=), :≠, :<, :(<=), :≤, :>, :(>=), :≥)
_is_size(x) = (Meta.isexpr(x, :call, 3) && x.args[1] === :size && _is_dotted_name(x.args[2]) && x.args[3] isa Integer) ||
    (Meta.isexpr(x, :call, 2) && x.args[1] === :length && _is_dotted_name(x.args[2]))

# The first `c ? a : b` of `x` with such a `c` that is evaluated whenever `x`
# is: not one inside a function, a comprehension, or a branch of another choice.
function _build_choice(x)
    x isa Expr && x.head ∉ (:->, :comprehension, :typed_comprehension, :generator, :quote, :kr_map) || return nothing
    if x.head in (:if, :elseif)
        return length(x.args) == 3 && _is_build_condition(x.args[1]) ? x : nothing
    end
    for a in (x.head in (:&&, :||) ? x.args[1:1] : x.args)
        found = _build_choice(a)
        isnothing(found) || return found
    end
    nothing
end
_replace_node(x, node, value) = x === node ? value :
    x isa Expr ? Expr(x.head, (_replace_node(a, node, value) for a in x.args)...) : x

# `lhs = rhs`, where `rhs` holds no step. `x = c ? a : b` with a `c` that the
# build decides is `if c; x = a; else; x = b; end`: only the chosen branch is
# built, so the two can differ in shape, be `nothing` or a named tuple, and
# read a part that the other does not have. Inside a larger expression the
# choice takes a name first.
function _lower_choices!(s, out, lhs, rhs)
    choice = _build_choice(rhs)
    isnothing(choice) && return _assign!(s, out, lhs, rhs)
    if choice !== rhs
        name = _fresh!(s, :choice)
        s.texts[name] = choice
        _lower_choices!(s, out, name, choice)
        return _lower_choices!(s, out, lhs, _replace_node(rhs, choice, name))
    end
    arms = map(choice.args[2:3]) do arm
        _in_arm!((body, value) -> _lower_assignment!(s, body, Expr(:(=), lhs, value)), s, arm)
    end
    push!(out, Expr(:if, _strip_block(choice.args[1]), arms...))
end

# The field's array has the entries along its first axis, so the read is a step
# that takes a whole row, with a name for its index. In a larger expression
# `rows.moment[i]` would be one number of a matrix.
function _entry_field!(s, out, x)
    bank, i = x.args[1].args
    _kr_is_open_index(i) && _refuse("`$x`", "write the index of one entry, as in `$bank[i].$(x.args[2].value)`")
    i = _lift!(s, out, i)
    _is_entry_index(i) || (i = _save!(s, out, i, :index))
    Expr(:., Expr(:ref, bank, i), x.args[2])
end
# The indices that a step reads without a value of their own: `i` and `i + 1`.
_is_entry_index(i) = _is_dotted_name(i) ||
    (Meta.isexpr(i, :call, 3) && i.args[1] === :+ && i.args[3] === 1 && _is_dotted_name(i.args[2]))

# The places `at` of the arguments `args` in the order in which Julia computes
# them: from left to right, and those after a `;` last. Julia's syntax tree has
# the part after the `;` first.
_in_order(args, at=eachindex(args)) = Int[Int[i for i in at if !Meta.isexpr(args[i], :parameters)];
    Int[i for i in at if Meta.isexpr(args[i], :parameters)]]

# Can a step inside the later argument `x` overwrite what `a` reads? Before a
# positional argument with a step every value is held. A draw writes only its
# generator, so before a keyword that draws only what reads the generator is
# held, and a table of data is not copied.
function _overwrites(s, x, a)
    Meta.isexpr(x, (:kw, :parameters)) || return _writes_state(s, x)
    read = _syntax_names!(Set{Symbol}(), a)
    apart(call) = first(call.args) in values(_DRAW_METHODS) && _kr_root(call.args[2]) ∉ read
    writes(y) = y isa Expr && y.head !== :-> &&
        ((_is_method_call(s, y) && first(y.args) ∉ s.pure && !apart(y)) || any(writes, y.args))
    writes(x)
end
# Does Julia (1.10 to 1.13) read the argument `a` of `call` only when it makes the
# call, after every argument is computed? If the call has a keyword, it does so
# with a name that stands alone before the `;`, as `n` in `f(n; k=step!(z))`, in
# `f(n, k=step!(z))` and in `f(n, step!(z); k=1)`, and with a field one dot deep,
# if the call has no dot. A keyword `a=n` written with a comma is such a name
# where the call has no `;`. A `;` with nothing after it is as none. The arguments
# of `f.(...)` are a tuple.
function _is_read_by_call(call, a)
    call.head in (:call, :tuple) || return false
    split = any(b -> Meta.isexpr(b, :parameters) && !isempty(b.args), call.args)
    split || any(b -> Meta.isexpr(b, :kw), call.args) || return false
    Meta.isexpr(a, :kw, 2) && (split ? (return false) : (a = last(a.args)))
    Meta.isexpr(a, :..., 1) && (a = only(a.args))
    a isa Symbol || (call.head === :call && _is_dotted_name(a) && first(a.args) isa Symbol)
end
# The argument `x` with the values that it reads now, under a name of their own.
# This pass cannot tell a value that the build fixes from a quantity. The build
# is told the name, which stands for such a value itself (`_kernel_bind!`). Where
# `x` is left as it is, `passed` gets the names in it that the module defines
# (`_reads_quantity`).
function _hold!(s, out, x, passed)
    Meta.isexpr(x, :kw, 2) && return Expr(:kw, first(x.args), _hold!(s, out, last(x.args), passed))
    Meta.isexpr(x, :..., 1) && return Expr(:..., _hold!(s, out, only(x.args), passed))
    x in s.fresh && return x
    here = (; names=Symbol[], heads=Symbol[])
    _reads_quantity(s, x, here) || (foreach(union!, passed, here); return x)
    name = _save!(s, out, x)
    push!(s.early, name)
    name
end
# A number, a function, a `Symbol` and `nothing` are no quantity. An anonymous
# function that is an argument itself reads its names when it is called, which
# is after every argument. `passed` gets each name that is taken for the
# module's: it can be a quantity of another state of the build, which this text
# does not show. `passed.heads` gets it where it stands in the head of a call.
function _reads_quantity(s, x, passed)
    x isa Symbol || return x isa Expr && x.head !== :-> && _reads_inside(s, x, passed)
    _is_function_name(s, x) && (push!(passed.names, x); return false)
    x ∉ _KERNEL_CONSTANTS
end
# The same of a part `x` of an argument.
# - The argument runs a function that is written in it, as `sum(y -> y * n, 1:3)` does, so what the function reads is
#   read here. `own` are the names that such a function or a generator binds.
# - A larger head of a call, as in `steps[n](2.0)`, stays as it is written (`_src_operands`), so a name there that the
#   text does not give a value and the module does is the module's.
# - Elsewhere the name of a function counts, since it can be a quantity of another state of the build. The `f` of
#   `sum(f, x)` is the module's function.
function _reads_inside(s, x, passed, own=Set{Symbol}(), head=false)
    if x isa Symbol
        (x in own || x in _KERNEL_CONSTANTS) && return false
        reads = x in s.given || !isdefined(s.caller, x) || !head && !(getglobal(s.caller, x) isa Type)
        reads || push!(head ? passed.heads : passed.names, x)
        return reads
    end
    x isa Expr || return false
    x.head === :-> && return _reads_inside(s, last(x.args), passed, _syntax_names!(copy(own), first(x.args)), head)
    x.head === :kw && return _reads_inside(s, last(x.args), passed, own, head)
    if x.head === :generator
        # Its variables are its own in its term and its condition, and not in its ranges.
        term, condition, _, ranges = _generator_parts(x)
        bound = union(own, _generator_names(x))
        return any(a -> _reads_inside(s, a, passed, own, head), ranges) ||
            any(a -> _reads_inside(s, a, passed, bound, head), (term, condition))
    end
    parts = x.args
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args), :tuple))
        f, parts = first(x.args), x.args[2:end]
        _is_dotted_name(f) || _reads_inside(s, f, passed, own, true) && return true
        f in (:sum, :prod, :maximum, :minimum, :all, :any) && length(parts) >= 2 && _is_function_name(s, first(parts)) &&
            popfirst!(parts)
    end
    any(a -> _reads_inside(s, a, passed, own, head), parts)
end

# Move the steps of `x` in front of the statement that uses it, in Julia's
# order of evaluation.
function _lift!(s, out, x)
    _holds_step(s, x) || return x
    _binds_names(x) && _check_moved(s, x)
    if x.head in (:&&, :||)
        name = _save!(s, out, _lift!(s, out, x.args[1]), :holds; text=x)
        rest = Any[]
        _assign!(s, rest, name, _lift!(s, rest, x.args[2]))
        push!(out, Expr(:if, x.head === :&& ? name : Expr(:call, :!, name), _block(rest)))
        return name
    elseif x.head in (:if, :elseif)
        length(x.args) == 3 || _refuse("the value of an `if` without `else`", "give both branches a value")
        name = _fresh!(s, :value)
        s.texts[name] = x
        condition = _lift!(s, out, _strip_block(x.args[1]))
        arms = Any[]
        for arm in x.args[2:3]
            push!(arms, _in_arm!((body, value) -> _assign!(s, body, name, _lift!(s, body, value)), s, arm))
        end
        _branch!(s, out, condition, arms...)
        return name
    elseif _is_method_call(s, x)
        # A local takes its layout from a quantity of the same name, so a draw's
        # result is not named `value`, which states often call a field.
        name = _fresh!(s, first(x.args) in values(_DRAW_METHODS) ? :draw : :value)
        s.texts[name] = x
        push!(out, Expr(:kr_call, (name,), _method_call!(s, out, x)))
        return name
    elseif _broadcasts_method(s, x)
        _refuse("$(first(x.args)).(...)", "call the method in a loop, or broadcast an ordinary Julia function")
    elseif _is_entry_field(x)
        return _save!(s, out, _entry_field!(s, out, x), :entry)
    elseif x.head === :generator
        # A step has one place in the order of the method. The term of a
        # generator has one for every element of its range.
        _refuse("a method, a draw or the field of an entry inside a generator",
            "write a loop over its range and make each of them a statement there")
    end
    # `f(x; scale)` says the name of the argument by the name of its value, which can change here.
    x.head === :parameters && (x = _kr_name_keywords(x))
    args = copy(x.args)
    operands = _in_order(args, x.head in (:call, :.) ? (2:length(args)) : x.head === :kw ? (2:2) :
        x.head === :comparison ? (1:2:length(args)) : (1:length(args)))
    unheld = Any[]
    for (n, i) in enumerate(operands)
        args[i] = _lift!(s, out, args[i])
        # A later argument can overwrite a quantity that Julia has already read.
        _is_read_by_call(x, args[i]) && continue
        any(j -> _overwrites(s, x.args[j], args[i]), operands[n+1:end]) || continue
        passed = (; names=Symbol[], heads=Symbol[])
        args[i] = _hold!(s, out, args[i], passed)
        all(isempty, passed) || push!(unheld, (; passed..., statements=length(out)))
    end
    # The build knows whether one of these names is a quantity, and whether the steps that follow it write that
    # (`_kernel_unheld`).
    for u in Iterators.reverse(unheld)
        steps = _block(out[u.statements+1:end])
        push!(resize!(out, u.statements), Expr(:kr_unheld, steps, Tuple(u.names), Tuple(u.heads)))
    end
    Expr(x.head, args...)
end

# The fields of `(; a, z.b, c=x, r...)`, each with the name of its value.
_is_record(x) = Meta.isexpr(x, :tuple) && !isempty(x.args) &&
    (Meta.isexpr(first(x.args), :parameters) || all(a -> Meta.isexpr(a, :(=)), x.args))
# The field and the value of one entry of a named tuple as it is written, `a`, `z.a` or `a = x`. Another entry, as `r...`,
# names no field here: `(nothing, entry)`.
_entry_pair(e) = e isa Symbol ? (e, e) : Meta.isexpr(e, :., 2) && e.args[2] isa QuoteNode ? (e.args[2].value, e) :
    Meta.isexpr(e, (:kw, :(=)), 2) && first(e.args) isa Symbol ? (e.args[1], e.args[2]) : (nothing, e)
function _record_literal(s, out, x)
    entries = Meta.isexpr(first(x.args), :parameters) ? first(x.args).args : x.args
    length(x.args) == 1 || entries === x.args || _refuse("`$x`", "write a named tuple as `(; a, b=x)`")
    function named(v, stem)
        _is_copy(v) && return last(v.args)
        if _is_record(v)
            name = _fresh!(s, stem)
            s.texts[name] = v
            push!(out, Expr(:(=), name, _record_literal(s, out, v)))
            return name
        end
        v = _lift!(s, out, v)
        _is_dotted_name(v) ? v : _save!(s, out, v, stem)
    end
    Expr(:kr_record, map(entries) do e
        Meta.isexpr(e, :...) && return nothing => named(only(e.args), :record)
        k, v = e isa Symbol ? (e, e) : Meta.isexpr(e, :., 2) ? (e.args[2].value, e) : e.args
        k => named(v, k)
    end...)
end
_is_copy(x) = Meta.isexpr(x, :call, 2) && first(x.args) in (:copy, :deepcopy) && _is_dotted_name(last(x.args))

# A method takes names: evaluate every other argument first. An argument that the author gave by a name is a value
# that someone holds under that name. Every other argument is a value that the call itself made, and the build is
# told the name that this pass gives it (`s.made`, `_kernel_made!`): nobody else holds it, or the build refuses an
# update that writes it (`_kernel_tells_no_part`).
function _method_call!(s, out, x)
    function argument(a, stem)
        named = _is_dotted_name(a)
        a = _lift!(s, out, a)
        if _is_dotted_name(a)
            named || a isa Symbol && push!(s.made, a)
            return a
        end
        Meta.isexpr(a, :tuple) && !isempty(a.args) && all(_is_dotted_name, a.args) && return a
        if _is_record(a) || _is_copy(a)
            name = _fresh!(s, stem)
            s.texts[name] = a
            _lower_assignment!(s, out, Expr(:(=), name, a))
        else
            name = _save!(s, out, a, stem)
        end
        push!(s.made, name)
        name
    end
    positional, keywords = Any[], Any[]
    for a in x.args[_in_order(x.args, 2:length(x.args))]
        if Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw)
            for kw in (a.head === :kw ? (a,) : a.args)
                Meta.isexpr(kw, :...) && _refuse("splatted keywords in $(first(x.args))", "name each keyword")
                k, v = kw isa Symbol ? (kw, kw) : Meta.isexpr(kw, :., 2) ? (kw.args[2].value, kw) : kw.args
                push!(keywords, Expr(:kw, k, argument(v, k)))
            end
        else
            Meta.isexpr(a, :...) && _refuse("splatted arguments in $(first(x.args))", "name each argument")
            push!(positional, argument(a, :argument))
        end
    end
    isempty(keywords) ? Expr(:call, first(x.args), positional...) :
        Expr(:call, first(x.args), Expr(:parameters, keywords...), positional...)
end

# `map(f, (a, b))` over a literal tuple is the tuple of its calls.
function _expand_maps(x)
    x isa Expr || return x
    args = Any[_expand_maps(a) for a in x.args]
    if x.head === :call && length(args) == 3 && args[1] === :map && args[2] isa Symbol && Meta.isexpr(args[3], :tuple)
        return Expr(:tuple, (Expr(:call, args[2], a) for a in args[3].args)...)
    end
    Expr(x.head, args...)
end

# ---- Generators ------------------------------------------------------------

# `sum(v[k] * k for k in eachindex(v) if k > 1; init=0.5)`: a generator is
# Julia's, and ReactiveKernels takes it in an equation. The front end reads it
# as it reads an anonymous function. Its variables are names of its own in its
# term and its condition, not quantities, and `for k in range` assigns nothing.
# Julia reads every range before the variables have a value, so a range is
# read with the names around the generator.

# The names that `for variable in range` binds: `for (i, x) in ...` binds two.
function _generator_names!(names::Vector{Symbol}, variable)
    if variable isa Symbol
        push!(names, variable)
    elseif Meta.isexpr(variable, :tuple)
        for part in variable.args
            _generator_names!(names, part)
        end
    else
        throw(ArgumentError("write the variable of `for $variable in ...` in a generator as a name, or as names in a tuple"))
    end
    names
end

# The term of a generator, its condition or `nothing`, its variables, and what
# each of them runs over.
function _generator_parts(x::Expr)
    condition, clauses = nothing, x.args[2:end]
    if length(clauses) == 1
        held = clauses[1]
        if Meta.isexpr(held, :filter)
            condition, clauses = held.args[1], held.args[2:end]
        end
    end
    variables, ranges = Any[], Any[]
    for clause in clauses
        clause isa Expr && clause.head === :(=) && length(clause.args) == 2 ||
            throw(ArgumentError("write each range of a generator as `for name in range`, which `$clause` is not"))
        push!(variables, clause.args[1])
        push!(ranges, clause.args[2])
    end
    x.args[1], condition, variables, ranges
end
function _generator_names(x::Expr)
    names = Symbol[]
    for variable in _generator_parts(x)[3]
        _generator_names!(names, variable)
    end
    names
end

# The generator with `walk(part, names)` in the place of each part, where
# `names` are the names the generator binds for that part: none for a range. A
# `local` in the term is the term's own too.
function _walk_generator(walk, x::Expr)
    term, condition, variables, ranges = _generator_parts(x)
    names, none, clauses = _generator_names(x), Symbol[], Any[]
    for i in eachindex(variables)
        push!(clauses, Expr(:(=), variables[i], walk(ranges[i], none)))
    end
    term = walk(term, _declared_names!(copy(names), term))
    isnothing(condition) && return Expr(:generator, term, clauses...)
    Expr(:generator, term, Expr(:filter, walk(condition, names), clauses...))
end
# Whether the expression `x` binds names for its own parts: a `let`, a loop, a function that it defines, as `f(u) = 2u`, or
# a `try`. Such a name is gone with it, so it is none of the method's or of the state's, which may have one that is
# called the same. A generator and `u -> 2u` have their own walks.
_binds_names(x) = x isa Expr && (x.head in (:let, :for, :while, :try) || Meta.isexpr(x, :function, 2) || _kr_method(x))
# Such an expression with `walk(part, names)` in the place of each part, in the order in which the parts run. A value of
# the head has the names that the head has bound before it: a value of a `let`, a range, or the default of an argument.
# The body has all of them, and those that it declares. What stands on the left in the head stays as it is written.
function _walk_names(walk, x::Expr)
    block(names, body) = walk(body, _declared_names!(names, body))
    # The name behind `catch` is read in the block that it begins. A part that the text leaves out is `false`.
    x.head === :try && return Expr(:try, Any[i == 2 || a === false ? a :
        block(i == 3 && x.args[2] isa Symbol ? Symbol[x.args[2]] : Symbol[], a) for (i, a) in enumerate(x.args)]...)
    head, body = x.args
    names = Symbol[]
    function bound(a)
        Meta.isexpr(a, (:block, :parameters)) && return Expr(a.head, Any[bound(b) for b in a.args]...)
        made = _kr_method(a) ? walk(a, copy(names)) : Meta.isexpr(a, (:(=), :kw), 2) ?
            Expr(a.head, first(a.args), walk(last(a.args), copy(names))) : a
        _bound_names!(names, a)
        made
    end
    if x.head in (:let, :for)
        head = bound(head)
    elseif x.head === :while
        head = walk(head, copy(names))
    else
        call = _kr_signature_call(head)
        arguments = copy(call.args)
        # The defaults of the keywords come last. The parser puts them first.
        for i in sort(eachindex(arguments); by=i -> Meta.isexpr(arguments[i], :parameters))
            arguments[i] = bound(arguments[i])
        end
        _bound_types!(names, head)
        head = _replace_node(head, call, Expr(call.head, arguments...))
    end
    Expr(x.head, head, block(names, body))
end
# The names that the target or the argument `t` binds: `a`, `a::T`, `a, b`, `(; a, b)`, `a...`, and `a` with a value. Of
# a function that is defined it is the function's. `::T` binds none, and `outer a` is a name that is bound already.
function _bound_names!(names, t)
    t isa Symbol && push!(names, t)
    t isa Expr || return names
    if t.head in (:tuple, :parameters)
        foreach(a -> _bound_names!(names, a), t.args)
    elseif t.head in (:(=), :kw, :..., :call, :where, :<:) || Meta.isexpr(t, :(::), 2)
        _bound_names!(names, first(t.args))
    elseif t.head !== :(::) && t.head !== :outer
        throw(ArgumentError("an expression of a kernel cannot give a value to `$t` where a name begins; write a plain name " *
            "there, or plain names in a tuple"))
    end
    names
end
# The parameters of a method, as the `T` of `f(x::T) where T<:Real`.
function _bound_types!(names, header)
    Meta.isexpr(header, (:where, :(::))) || return names
    header.head === :where && foreach(t -> _bound_names!(names, t), header.args[2:end])
    _bound_types!(names, first(header.args))
end
# The names that the body `x` declares for the whole of it: by a `local`, also in a block and in an arm, which bind none
# themselves, and by the definition of a function.
function _declared_names!(names, x)
    x isa Expr && x.head ∉ (:->, :generator, :quote) || return names
    if x.head === :local
        foreach(a -> _bound_names!(names, a), x.args)
    elseif _binds_names(x)
        _kr_method(x) && _bound_names!(names, first(x.args))
    else
        foreach(a -> _declared_names!(names, a), x.args)
    end
    names
end
# The names of the body of `x`, an anonymous function: its arguments, and what the body declares.
_arrow_names(x::Expr) = _declared_names!(_kr_own_names(first(x.args)), last(x.args))
# These parts, each with its names, for whoever collects something of them.
function _named_parts(x::Expr)
    parts = Pair{Any,Vector{Symbol}}[]
    _walk_names((part, names) -> (push!(parts, part => names); part), x)
    parts
end
# Whether `x` reads one of `names`. What a function, a generator, a loop or a `let` in it binds is its own, and the name
# of a keyword or of a field, as in `f(x; n=y)` and `(; n=y)`, is none that it reads.
function _reads_any(x, names)
    x isa Symbol && return x in names
    x isa Expr && !isempty(names) || return false
    inside(part, bound) = _reads_any(part, setdiff(names, bound))
    x.head === :-> && return inside(last(x.args), _arrow_names(x))
    if x.head === :generator
        found = false
        _walk_generator((part, bound) -> (found |= inside(part, bound); part), x)
        return found
    end
    _binds_names(x) && return any(((part, bound),) -> inside(part, bound), _named_parts(x))
    x.head === :kw && return _reads_any(last(x.args), names)
    any(a -> _reads_any(x.head === :tuple && Meta.isexpr(a, :(=), 2) ? last(a.args) : a, names), x.args)
end
# The first part of `x` that `_lift!` would move in front of the line and that reads one of `own`, the names that a `let`,
# a loop or a function around it binds: a call, an entry's field, or a condition with one of them in it. In front of the
# line the state's quantity of that name would be read.
function _moved_read(s, x, own=())
    _holds_step(s, x) || return nothing
    (_is_method_call(s, x) || _is_entry_field(x) || x.head in (:if, :elseif, :&&, :||)) && _reads_any(x, own) && return x
    for (part, names) in (_binds_names(x) ? _named_parts(x) : Any[a => () for a in x.args])
        found = _moved_read(s, part, (own..., names...))
        isnothing(found) || return found
    end
    nothing
end
# Refuses it, for the outermost `let`, loop or function `x`: what that binds has to be written first. The words quote what
# the head of a `let` gives, which is to stand before the line. What a `local` of the `let` gives, or a function that it
# defines, cannot be quoted as such a line.
function _check_moved(s, x)
    found = _moved_read(s, x)
    isnothing(found) && return nothing
    said(y) = _statement_said(_as_written(s, y))
    what = "`$(said(found))`, with a method, a draw or the field of an entry, inside"
    x.head in (:for, :while) && _refuse("$what a loop of an expression", "write the loop as a statement before the line")
    x.head === :try && _refuse("$what a `try` of an expression", "write what it is given as a line before this one, under a " *
        "name that the state does not have")
    x.head === :let || _refuse("$what a function of an expression", "make the function a method of the state")
    head, body = x.args
    lines = filter(a -> !(a isa LineNumberNode), Meta.isexpr(head, :block) ? head.args : Any[head])
    values = filter(a -> Meta.isexpr(a, :(=), 2) && !_kr_method(a), lines)
    bound = last(last(_named_parts(x)))
    quoted = !isempty(lines) && length(values) == length(lines) &&
        issubset(bound, foldl(_target_names!, (first(a.args) for a in values); init=Symbol[]))
    before = quoted ? join(("`$(said(a))`" for a in values), ", ", " and ") : "what the `let` binds"
    under = quoted && length(bound) == 1 ? "a name" : "names"
    made = any(_kr_method, [lines; _statements(body)]) ? "a function as a method of the state, " : ""
    _refuse("$what `let $(isempty(lines) ? "" : join(map(said, lines), ", ") * " ")... end`",
        "write $before before the line, under $under that the state does not have, $(made)and the line without the `let`")
end

# ---- Comprehensions ------------------------------------------------------

# `terms = [cell(A[:, j], b) for j in axes(A, 2)]` is the kernel `cell` at every
# slice of the last axis of `A`. A result is read by name over all slices:
# `[t.value for t in terms]` where a cell gives one number, and
# `stack(t.slope for t in terms)` where it gives an array. The three become one
# `kr_map`, which assigns a name to every result that is read.

# `for j in axes(A, d)` or `for j in eachindex(v)`: the index, the array, the axis.
function _slice_range(x)
    Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol || return nothing
    j, range = x.args
    Meta.isexpr(range, :call, 3) && range.args[1] === :axes && range.args[3] isa Int &&
        return j, range.args[2], range.args[3]
    Meta.isexpr(range, :call, 2) && range.args[1] === :eachindex && return j, range.args[2], 1
    nothing
end
# Each part gets a name before it is asked about: `Meta.isexpr` tells Julia the
# type of a name, not of `x.args[2]`, and `all` over a value of unknown type is
# a call that another package's method takes out of the package image.
function _is_slice_map(x)
    Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol || return false
    made = x.args[2]
    Meta.isexpr(made, :comprehension, 1) || return false
    generator = only(made.args)
    Meta.isexpr(generator, :generator) || return false
    all(r -> !isnothing(_slice_range(r)), generator.args[2:end])
end
_mentions(x, name) = x === name || (x isa Expr && any(a -> _mentions(a, name), x.args))

# `[t.f for t in terms]` or `stack(t.f for t in terms)`: the comprehension that
# is read, the result, and whether every cell gives one number.
function _slice_read(x)
    number = Meta.isexpr(x, :comprehension, 1)
    number || (Meta.isexpr(x, :call, 2) && x.args[1] === :stack) || return nothing
    generator = last(x.args)
    Meta.isexpr(generator, :generator, 2) || return nothing
    cell, range = generator.args
    Meta.isexpr(range, :(=), 2) && range.args[1] isa Symbol && range.args[2] isa Symbol || return nothing
    Meta.isexpr(cell, :., 2) && cell.args[1] === range.args[1] && cell.args[2] isa QuoteNode || return nothing
    range.args[2], cell.args[2].value, number
end

function _slice_map(s, x, results)
    name, generator = x.args[1], only(x.args[2].args)
    supported = "`[cell(A[:, j], b) for j in axes(A, 2)]`"
    length(generator.args) == 2 || _refuse("a comprehension over more than one axis",
        "count the cells along one last axis, as in $supported")
    cell, (j, array, axis) = generator.args[1], _slice_range(generator.args[2])
    Meta.isexpr(cell, :call) && cell.args[1] isa Symbol && !Base.isoperator(cell.args[1]) &&
        !any(a -> Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw) || Meta.isexpr(a, :...), cell.args[2:end]) ||
        _refuse("the comprehension `$(_as_written(s, x.args[2]))`", "call one kernel in its cell, with its inputs by position, as in $supported")
    cell.args[1] in s.methods && _refuse("the method $(cell.args[1]) in the cell of a comprehension",
        "call a kernel there, as in $supported, and a method in a loop")
    arguments, ranks = Any[], Int[]
    for a in cell.args[2:end]
        sliced = Meta.isexpr(a, :ref) && length(a.args) >= 2 && a.args[end] === j && all(==(:(:)), a.args[2:end-1])
        whole = sliced ? a.args[1] : a
        _mentions(whole, j) && _refuse("`$(_as_written(s, a))` in the cell of a comprehension",
            "give the cell a whole value, or a slice that counts along the last axis, as in `A[:, $j]`")
        push!(arguments, whole)
        push!(ranks, sliced ? length(a.args) - 1 : 0)
    end
    any(i -> arguments[i] == array && ranks[i] == axis, eachindex(ranks)) ||
        _refuse("`for $j in $(_as_written(s, generator.args[2].args[2]))` without a slice of that axis in the cell",
            "slice the array it counts, as in $supported")
    isempty(results) && _refuse("the comprehension `$name` without a read of its results",
        "read each result by name, as in `[t.value for t in $name]` or `stack(t.slope for t in $name)`")
    targets = [r[2] for r in results]
    Expr(:(=), length(targets) == 1 ? only(targets) : Expr(:tuple, targets...),
        Expr(:kr_map, cell.args[1], Expr(:tuple, arguments...), Tuple(ranks),
            Tuple(r[1] for r in results), Tuple(r[3] for r in results)))
end

function _lower_comprehensions(s, body)
    names = Symbol[]
    find(x) = x isa Expr && (_is_slice_map(x) && push!(names, x.args[1]); foreach(find, x.args))
    find(body)
    isempty(names) && return body
    allunique(names) || _refuse("two comprehensions with one name", "give each a name of its own")
    # For every comprehension, the results that are read: the result, the name
    # it gets here, and whether every cell gives one number.
    reads = Dict(n => Tuple{Symbol,Symbol,Bool}[] for n in names)
    function read(x)
        x isa Expr || return x
        found = _slice_read(x)
        isnothing(found) || haskey(reads, found[1]) || (found = nothing)
        isnothing(found) && return Expr(x.head, (read(a) for a in x.args)...)
        name, result, number = found
        i = findfirst(r -> r[1] === result, reads[name])
        if isnothing(i)
            push!(reads[name], (result, _fresh!(s, Symbol(name, :_, result)), number))
            s.texts[reads[name][end][2]] = x
            return reads[name][end][2]
        end
        reads[name][i] = (result, reads[name][i][2], number || reads[name][i][3])
        reads[name][i][2]
    end
    define(x) = x isa Expr ? (_is_slice_map(x) ? _slice_map(s, x, reads[x.args[1]]) : Expr(x.head, (define(a) for a in x.args)...)) : x
    body = define(read(body))
    for n in names
        _mentions(body, n) && _refuse("`$n` as one value",
            "read each result of its cells by name, as in `[t.value for t in $n]` or `stack(t.slope for t in $n)`")
    end
    body
end

# ---- Statements ----------------------------------------------------------

# Where control can go after a statement: on to the next one, or out.
struct _Exits
    falls::Bool
    leaves::Bool       # break, continue or return
    returns::Bool
end
const _FALLS = _Exits(true, false, false)
_either(a::_Exits, b::_Exits) = _Exits(a.falls | b.falls, a.leaves | b.leaves, a.returns | b.returns)

# `if only_saves_work(c) ... end` is a statement of its own: no `else`, no way
# out of its statements, no reader of its value, and no other use of the name.
const _GUARD_FORM = "write `if only_saves_work(c) ... end` around statements that change no result " *
    "when `c` is false, and test that claim with `check_only_saves_work`"
# The name may be written with a module (`ReactiveKernels.only_saves_work`).
_guard_name(f) = f === :only_saves_work || (Meta.isexpr(f, :., 2) && f.args[2] === QuoteNode(:only_saves_work))
_is_guard_call(x) = Meta.isexpr(x, :call) && _guard_name(first(x.args))
function _check_guards(x, statement::Bool=true)
    x isa Expr || return nothing
    if x.head === :if && _is_guard_call(_strip_block(x.args[1]))
        statement || _refuse("the value of an `if only_saves_work(c) ... end`", _GUARD_FORM)
        condition = _strip_block(x.args[1])
        length(condition.args) == 2 && !Meta.isexpr(condition.args[2], (:parameters, :kw, :...)) ||
            _refuse("`only_saves_work` with other than one condition", _GUARD_FORM)
        length(x.args) == 2 || _refuse("`only_saves_work` with an `else`", _GUARD_FORM)
        _leaves(x.args[2]) && _refuse("`return`, `break` or `continue` under `only_saves_work`", _GUARD_FORM)
        _check_guards(condition.args[2], false)
        return _check_guards(x.args[2])
    end
    _is_guard_call(x) && _refuse("`only_saves_work` outside the condition of an `if`", _GUARD_FORM)
    # What stands in a block is a statement, except the last expression of a
    # block whose value is read. An arm of an `if`, the body of a `let` and
    # what a macro stands in front of are read exactly when the whole is. The
    # body of a loop is never read. Anything else reads what it holds.
    if x.head === :block
        value = findlast(a -> !(a isa LineNumberNode), x.args)
        foreach(i -> _check_guards(x.args[i], statement || i != value), eachindex(x.args))
    elseif x.head in (:if, :elseif, :let)
        _check_guards(x.args[1], false)
        foreach(a -> _check_guards(a, statement), x.args[2:end])
    elseif x.head in (:for, :while)
        _check_guards(x.args[1], false)
        foreach(a -> _check_guards(a, true), x.args[2:end])
    elseif x.head === :macrocall
        foreach(a -> _check_guards(a, false), x.args[1:end-1])
        _check_guards(last(x.args), statement)
    else
        foreach(a -> _check_guards(a, false), x.args)
    end
    nothing
end

function _leaves(x)
    x isa Expr || return false
    x.head in (:break, :continue, :return) && return true
    # A `break` or `continue` inside an inner loop stays there; a `return` does not.
    x.head in (:for, :while) && return _returns(last(x.args))
    x.head === :-> && return false
    any(_leaves, x.args)
end
function _returns(x)
    x isa Expr || return false
    x.head === :return || (x.head !== :-> && any(_returns, x.args))
end

function _lower_statements!(s, out, xs::Vector{Any}, loop)
    exits = _Exits(false, false, false)
    for (i, x) in enumerate(xs)
        rest = xs[i+1:end]
        x = _statement_form(s, x)
        if x isa Expr && x.head === :if && _leaves(x) && any(r -> !(r isa LineNumberNode), rest)
            # The rest belongs to the branches that reach it.
            before, s.said[] = s.said[], _said_alone(_condition_said(x.args[1]))
            condition = _lift!(s, out, _strip_block(x.args[1]))
            arms = Any[x.args[2], length(x.args) == 3 ? x.args[3] : _block(())]
            if any(_never_falls, arms)
                lowered = Tuple{Vector{Any},_Exits}[]
                for arm in arms
                    body = Any[]
                    reach = _never_falls(arm) ? _statements(arm) : vcat(_statements(arm), rest)
                    push!(lowered, (body, _lower_statements!(s, body, reach, loop)))
                end
                _branch!(s, out, condition, (_block(first(a)) for a in lowered)...)
                s.said[] = before
                return _either(exits, _either(last(lowered[1]), last(lowered[2])))
            end
            s.said[] = before
            x = Expr(:if, condition, arms...)
        end
        here = _lower_statement!(s, out, x, loop)
        here.leaves || continue
        exits = _either(exits, _Exits(false, true, here.returns))
        here.falls || return exits
        any(r -> !(r isa LineNumberNode), rest) || return _either(exits, here)
        left = isnothing(loop) ? _returned!(s) : loop.skip
        body = Any[]
        after = _lower_statements!(s, body, rest, loop)
        push!(out, Expr(:if, Expr(:call, :!, left), _block(body)))
        return _either(exits, after)
    end
    _either(exits, _FALLS)
end

_never_falls(x) = _never_falls(_statements(x))
function _never_falls(xs::Vector)
    any(xs) do x
        x isa Expr || return false
        x.head in (:break, :continue, :return) && return true
        x.head === :block && return _never_falls(x)
        x.head === :(||) || x.head === :(&&) && return false
        x.head in (:if, :elseif) && length(x.args) == 3 && _never_falls(x.args[2]) && _never_falls(x.args[3])
    end
end

function _returned!(s)
    isnothing(s.returned[]) && (s.returned[] = _fresh!(s, :returned))
    s.returned[]
end

# `a && statement` and `a || statement` are the short forms of `if`.
function _statement_form(s, x)
    x isa Expr || return x
    if x.head in (:&&, :||)
        condition = x.head === :&& ? x.args[1] : Expr(:call, :!, x.args[1])
        return Expr(:if, condition, _block((x.args[2],)))
    elseif x.head === :elseif
        return Expr(:if, x.args...)
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return macroexpand(s.caller, x)
    end
    x
end

function _lower_block(s, xs, loop)
    out = Any[]
    exits = _lower_statements!(s, out, _statements(xs), loop)
    _block(out), exits
end

function _lower_statement!(s, out, x, loop)
    (x isa Union{Nothing,Bool,Number} || x === :nothing) && return _FALLS
    x isa Expr && x.head !== :kr_given || (push!(out, x); return _FALLS)
    before, x = s.said[], _statement_form(s, x)
    s.said[] = x.head === :if ? _said_alone(_condition_said(x.args[1])) : get(s.ends, x, _said_alone(x))
    exits = _lower_authored!(s, out, x, loop)
    s.said[] = before
    exits
end
function _lower_authored!(s, out, x, loop)
    if x.head === :block
        return _lower_statements!(s, out, x.args, loop)
    elseif x.head === :if
        condition = _lift!(s, out, _strip_block(x.args[1]))
        lowered = [_lower_block(s, arm, loop) for arm in x.args[2:end]]
        _branch!(s, out, condition, first.(lowered)...)
        exits = foldl(_either, last.(lowered))
        return length(lowered) == 1 ? _either(exits, _FALLS) : exits
    elseif x.head in (:for, :while)
        return _lower_loop!(s, out, x, loop)
    elseif x.head in (:break, :continue)
        isnothing(loop) && _refuse("`$(x.head)` outside a loop", "use `return` to leave the method")
        x.head === :break && push!(out, Expr(:(=), loop.more, false))
        push!(out, Expr(:(=), loop.skip, true))
        return _Exits(false, true, false)
    elseif x.head === :return
        _lower_return!(s, out, x)
        _leave_by_return!(s, out, loop)
        return _Exits(false, true, true)
    elseif x.head === :call
        push!(out, _method_call!(s, out, x))
        return _FALLS
    elseif x.head === :(=) || (x.head === :.= && _holds_step(s, x))
        _lower_assignment!(s, out, x)
        return _FALLS
    elseif haskey(_kr_updates, x.head)
        lhs, rhs = x.args
        if _holds_step(s, rhs) || _is_entry_field(lhs)
            _lower_assignment!(s, out, Expr(:(=), lhs, Expr(:call, _kr_updates[x.head], lhs, rhs)))
        else
            push!(out, x)
        end
        return _FALLS
    elseif x.head === :local
        # Every local is private already; a declaration can carry a value.
        for a in x.args
            Meta.isexpr(a, :(=)) && _lower_assignment!(s, out, a)
        end
        return _FALLS
    elseif x.head in (:try, :let, :macrocall, :function, :->, :global, :do)
        what = x.head === :macrocall ? "$(first(x.args))" : "`$(x.head)`"
        _refuse(what, "write the update with assignments, `if`, `for`, `while` and method calls")
    end
    push!(out, _lift!(s, out, x))
    _FALLS
end

# An argument that names an update, as in `step!(f, z) = f(z)`, is known only
# when the method is built. So is the update of a state held under a name, as
# in `empty!(window)`: a name ending in `!` is an update wherever it stands as
# a statement, whatever Julia function shares the name.
_is_statement_call(s, x) = first(x.args) isa Symbol &&
    (first(x.args) in s.formals || !isdefined(s.caller, first(x.args)) ||
        (first(x.args) ∉ _COPIES && _names_update(first(x.args))))

# `a, = value`, or `(a,) = value`: in Julia `a` is the first entry of the value. One name beside one value is taken as
# a plain assignment here (`_kr_names_assignment`, `_src_math`), which would give `a` the value whole. An equation of
# a state with a call on the right takes each name's entry by its index, and gives the call's result the layout of
# the names on the left alone (`_kr_assign`), so one name beside a call with two results is not known to build. The
# form is refused where the definition is read, in an update and in an equation. `(a,) = (x,)` is the one entry of a
# tuple that the text writes, and `(; a) = r` is a field by its name: both mean what they mean in Julia.
_takes_first_entry(lhs, rhs) = Meta.isexpr(lhs, :tuple, 1) && !Meta.isexpr(only(lhs.args), :parameters) &&
    !(Meta.isexpr(rhs, :tuple, 1) && !Meta.isexpr(only(rhs.args), (:parameters, :(=), :kw)))
# The same form as a part of a larger left side, as `(b,)` in `a, (b,) = value`, at any depth: in Julia `b` is the
# first entry of that part's value. The build takes the names of a left side one after the other (`_source_names!`),
# and the lowering of a call of an update hands a part that is no plain name its result whole (`_lower_assignment!`),
# so `b` would take all of it. `(; b)` as a part is a field by its name and is none.
function _first_entry_part(lhs)
    Meta.isexpr(lhs, :tuple) || return nothing
    for part in lhs.args
        Meta.isexpr(part, :tuple) || continue
        Meta.isexpr(part, :tuple, 1) && !Meta.isexpr(only(part.args), :parameters) && return part
        found = _first_entry_part(part)
        isnothing(found) || return found
    end
    nothing
end
# What to write in its place depends on what stands on the right, which only the build knows. The words name, for
# each kind of right side, a form that the tests build, and none that stops for one of them: `a, _ = ...` stops for
# an array and for values under names whose target has no shape, `a = r[1]` has no shape for one number, one name
# does not take the several results of an update, and several names do not take a tuple under a name apart
# (`a, b = r`, see below).
function _refuse_first_entry(lhs)
    name = only(lhs.args)
    throw(ArgumentError("`$name, = ...` is not built. In Julia it gives `$name` the first entry of what stands on the " *
        "right. What to write depends on the right side. A call with several results: a name for each other one, as " *
        "in `$name, b = ...`, and in an update a `_` drops one, `$name, _ = ...`. A tuple or an array under a name: " *
        "read the entry, as in `$name = r[1]`. An array that the right side computes: keep it under a name first, as " *
        "in `r = ...` and `$name = r[1]`. Values under names: keep them under a name and read the first by its name, " *
        "as in `r = ...` and `$name = r.low`. One number: `$name = ...` without the comma"))
end
# `part` is `(b,)` in the left side `lhs`, as the text has it. The words name a form for a part that is an array and
# for one that is one number. A part that holds several values is not taken apart by the build: what a function of
# Julia returns together has a shape only where each of its parts is a number (`_joint_example`), and a tuple under a
# name that several names take apart, `b, c = r`, stops in the first reading of a free update (`_source_copy` with
# types alone) and is built by no test elsewhere. For such a part the words name the form with a name for each value.
# A part that stands inside another part, as `(c,)` in `a, (b, (c,)) = ...`, is inside a part with several values,
# and a name in its place would leave that one: the words name the same form alone.
function _refuse_first_entry(part, lhs)
    name = only(part.args)
    said = "`$part` on the left of `$(join(lhs.args, ", ")) = ...` is not built. In Julia it gives `$name` the first " *
        "entry of its part of the right side. "
    side_by_side = "let the right side return its values side by side, and give each a name on the left"
    any(p -> p === part, lhs.args) || throw(ArgumentError(said * "It stands inside another part of the left side, " *
        "and the build does not take a part with several values apart: $side_by_side"))
    throw(ArgumentError(said * "Where that part is an array, give it a name of its own, `r` in the place of `$part`, " *
        "and read the entry in a line of its own, `$name = r[1]`. Where it is one number, write `$name` in the place " *
        "of `$part`. Where it holds several values, the build does not take it apart: $side_by_side"))
end

# `(; b, c)` as a part of a larger left side, as in `a, (; b, c) = p, q`, at any depth. In Julia each of its names takes
# the field of that name of the part's value. The build takes fields by their names where `(; b, c)` is the whole left
# side of a line, so this form is refused where the definition is read, in an update and in an equation, and the words
# give the two lines in its place.
function _fields_part(lhs)
    Meta.isexpr(lhs, :tuple) && length(lhs.args) > 1 || return nothing
    for part in lhs.args
        Meta.isexpr(part, :tuple) || continue
        Meta.isexpr(part, :tuple, 1) && Meta.isexpr(only(part.args), :parameters) && return part
        found = _fields_part(part)
        isnothing(found) || return found
    end
    nothing
end
_with_name(x, part, name::Symbol) = x === part ? name :
    Meta.isexpr(x, :tuple) ? Expr(:tuple, Any[_with_name(a, part, name) for a in x.args]...) : x
# The equations that stand for `place = value`, a part of an equation between two tuples. Among a state's equations a named
# tuple as it is written goes to one name and not to names of fields (`_kr_assign_leaf`), so each name takes its field.
# Behind `r...` the text does not tell whose field a name gets, and the equation stays as it is.
function _part_equations(place, value)
    if Meta.isexpr(place, :tuple, 1) && Meta.isexpr(only(place.args), :parameters) && _is_record(value)
        entries = Meta.isexpr(first(value.args), :parameters) ? first(value.args).args : value.args
        fields = Dict{Any,Any}(_entry_pair(e) for e in entries)
        names = only(place.args).args
        !isempty(names) && !haskey(fields, nothing) && all(n -> n isa Symbol && haskey(fields, n), names) &&
            return ["`$n = $(_kr_written(fields[n]))`" for n in names]
    end
    ["`$place = $(_kr_written(value))`"]
end
# `values` is the right side of an equation. The equations of a state have no order, so a right side that is written as
# a tuple gives one equation for each part. The lines of an update have one, and there every value is read before a name
# takes one, so the part gets a name in the same line.
function _refuse_fields_part(part, lhs, values=nothing)
    left(x) = join(x.args, ", ")
    said = "`$part` on the left of `$(left(lhs)) = ...` is not built: the names of fields are the whole left side of a " *
        "line. "
    each = Meta.isexpr(values, :tuple, length(lhs.args)) && !_is_record(values) && any(p -> p === part, lhs.args)
    each && throw(ArgumentError(said * "Write an equation for each part, as " *
        join(reduce(vcat, map(_part_equations, lhs.args, values.args)), ", ", " and ")))
    # A name that the left side does not have: `part` may stand there for another part already.
    own, k = :part, 1
    while _mentions(lhs, own)
        own = Symbol(:part_, k += 1)
    end
    throw(ArgumentError(said * "Give that part a name of its own, as in `$(left(_with_name(lhs, part, own))) = ...`, " *
        "and take it apart in a line of its own, `$part = $own`"))
end

# The left side with a name of its own for each `_`, also in a tuple inside a tuple.
_name_dropped!(s, t) = t === :_ ? _fresh!(s, :dropped) :
    Meta.isexpr(t, :tuple) ? Expr(:tuple, Any[_name_dropped!(s, a) for a in t.args]...) : t

function _lower_assignment!(s, out, x)
    lhs, rhs = x.args[1], _expand_maps(x.args[2])
    if Meta.isexpr(rhs, :(=))       # a = b = value
        _lower_assignment!(s, out, rhs)
        rhs = first(rhs.args)
    end
    part = _first_entry_part(lhs)
    isnothing(part) || _refuse_first_entry(part, lhs)
    part = _fields_part(lhs)
    isnothing(part) || _refuse_fields_part(part, lhs)
    # `a, _ = f(x)` drops that result: each `_` is a name of its own that
    # nothing reads. A line that keeps no result computes nothing of the method.
    if lhs === :_ || (Meta.isexpr(lhs, :tuple) && !isempty(lhs.args) && all(t -> t === :_, _left_places(lhs)))
        _refuse("`$lhs = ...`, which keeps none of the results", "name the result that the line is for, as in `a, _ = f(x)`")
    elseif Meta.isexpr(lhs, :tuple)
        lhs = _name_dropped!(s, lhs)
    end
    _takes_first_entry(lhs, rhs) && _refuse_first_entry(lhs)
    if Meta.isexpr(lhs, :tuple) && length(lhs.args) == 1 && Meta.isexpr(only(lhs.args), :parameters)
        # (; a, b) = record
        names = only(lhs.args).args
        all(n -> n isa Symbol, names) || _refuse("`$lhs` on the left of an assignment", "name each field")
        record = _lift!(s, out, rhs)
        _is_dotted_name(record) || (record = _save!(s, out, record, :record))
        built = Expr(:(=), Expr(:tuple, names...), Expr(:tuple, (Expr(:., record, QuoteNode(n)) for n in names)...))
        # The words go by the names of the text on the left, and never by that of the value with these fields.
        _tell_written!(s, out, built; names=nothing)
        push!(out, built)
    elseif Meta.isexpr(rhs, :kr_map)
        # The mapped kernel takes names: evaluate every other argument first.
        arguments = Any[]
        for a in rhs.args[2].args
            a = _lift!(s, out, a)
            push!(arguments, _is_dotted_name(a) ? a : _save!(s, out, a, :argument))
        end
        push!(out, Expr(:(=), lhs, Expr(:kr_map, rhs.args[1], Expr(:tuple, arguments...), rhs.args[3:end]...)))
    elseif _is_record(rhs) && _is_dotted_name(lhs)
        record = _record_literal(s, out, rhs)
        # `return (; a, b)`: the text has no name on the left.
        lhs in s.results && _tell_written!(s, out, Expr(:(=), lhs, rhs))
        push!(out, Expr(:(=), lhs, record))
    elseif _is_record(rhs) && Meta.isexpr(lhs, :ref)
        # pending[level] = (; value, moment): an entry takes the record by a name
        name = _fresh!(s, :entry)
        push!(out, Expr(:(=), name, _record_literal(s, out, rhs)))
        _assign!(s, out, lhs, name)
    elseif _is_method_call(s, rhs)
        targets = Meta.isexpr(lhs, :tuple) ? Tuple(lhs.args) : (lhs,)
        call = _method_call!(s, out, rhs)
        if all(t -> _is_dotted_name(t), targets)
            push!(out, Expr(:kr_call, targets, call))
        else                         # an indexed target takes the value in a second step
            names = map(_ -> _fresh!(s, :value), targets)
            push!(out, Expr(:kr_call, names, call))
            wrote = _as_written(s, rhs)
            foreach((t, n) -> _assign!(s, out, t, n, Expr(:(=), n, wrote)), targets, names)
        end
    elseif _is_entry_field(rhs)
        push!(out, Expr(:(=), lhs, _entry_field!(s, out, rhs)))
    else
        _lower_choices!(s, out, lhs, _lift!(s, out, rhs))
    end
end

# ---- Return --------------------------------------------------------------

_return_values(x) = isempty(x.args) || only(x.args) === nothing ? Any[] :
    Meta.isexpr(only(x.args), :tuple) && !_is_record(only(x.args)) ? only(x.args).args : Any[only(x.args)]

function _lower_return!(s, out, x)
    values = _return_values(x)
    length(values) == length(s.results) || throw(ArgumentError(
        "every `return` of a kernel update must return the same number of values"))
    isempty(values) && return
    if length(values) == 1 && (_is_method_call(s, only(values)) || _is_record(only(values)) || _is_copy(only(values)))
        _lower_assignment!(s, out, Expr(:(=), only(s.results), only(values)))
        return
    end
    lifted = Any[_lift!(s, out, v) for v in values]
    # The results that do not already hold their value, and those values.
    targets, sources = Any[], Any[]
    for (i, v) in enumerate(lifted)
        r = s.results[i]
        r === v && continue
        push!(targets, r)
        push!(sources, v)
    end
    isempty(targets) && return
    length(targets) == 1 && return _lower_choices!(s, out, only(targets), only(sources))
    # A choice that the build decides takes a name before the values are assigned together.
    for (i, v) in enumerate(sources)
        isnothing(_build_choice(v)) || (sources[i] = _save!(s, out, v, :value))
    end
    _assign!(s, out, Expr(:tuple, targets...), Expr(:tuple, sources...))
end
function _leave_by_return!(s, out, loop)
    push!(out, Expr(:(=), _returned!(s), true))
    isnothing(loop) || push!(out, Expr(:(=), loop.more, false), Expr(:(=), loop.skip, true))
end

function _collect_returns!(found, x)
    x isa Expr || return found
    x.head === :return && push!(found, _return_values(x))
    x.head === :-> || foreach(a -> _collect_returns!(found, a), x.args)
    found
end

# Julia's value of a method body is its last expression. `within` is the `c ? a : b` that `xs` is an arm of, for the
# words of a refusal. An arm of an `if` over lines has its value on a line of its own.
function _implicit_return(s, xs, named_update, within=nothing)
    i = findlast(x -> !(x isa LineNumberNode), xs)
    isnothing(i) && return xs
    x = xs[i]
    if x isa Expr && x.head in (:if, :elseif) && length(x.args) == 3 && !named_update
        short = !any(a -> Meta.isexpr(a, :block), x.args[2:3])
        as_return(y) = _block(_implicit_return(s, _statements(y), named_update, short ? something(within, x) : nothing))
        return Any[xs[1:i-1]..., Expr(x.head, x.args[1], as_return(x.args[2]), as_return(x.args[3]))]
    end
    value = if _is_dotted_name(x)
        !named_update
    elseif x isa Expr
        x.head in (:tuple, :ref, :comparison, :vect, :.) || (x.head in (:&&, :||) && !_has_statement(s, x)) ||
            (x.head === :call && first(x.args) ∉ _COPIES &&
                (!named_update || (!_is_method(s, first(x.args)) && !_is_statement_call(s, x))))
    else
        x isa Union{Number,Bool}
    end
    value || return xs
    given = Expr(:return, x)
    s.ends[given] = isnothing(within) ? _said_alone(x) : Expr(:kr_arm, within, x)
    Any[xs[1:i-1]..., given]
end
_has_statement(s, x) = x isa Expr && (x.head in (:return, :break, :continue, :(=)) || haskey(_kr_updates, x.head) ||
    (x.head === :call && (_is_method(s, first(x.args)) || _is_statement_call(s, x) || first(x.args) in _COPIES)) ||
    (x.head in (:&&, :||) && any(a -> _has_statement(s, a), x.args)))

# ---- Loops ---------------------------------------------------------------

_plus(x, n::Int) = n == 0 ? x : x isa Integer ? x + n : n > 0 ? Expr(:call, :+, x, n) : Expr(:call, :-, x, -n)
_nonnegative(x) = x isa Integer ? max(x, 0) : Expr(:call, :max, x, 0)

"""The number of iterations of `range`, and the assignments that begin iteration `k`."""
function _iteration!(s, out, target, range, k)
    range = _strip_block(range)
    named(x, stem) = _is_dotted_name(x) || x isa Integer ? x : _save!(s, out, _lift!(s, out, x), stem)
    if Meta.isexpr(range, :call) && range.args[1] === :(:) && length(range.args) == 3
        first_value, last_value = range.args[2:3]
        if first_value isa Integer
            n = _plus(_lift!(s, out, last_value), 1 - first_value)
            # `1:n` counts to the name itself, which must not be negative.
            n = _is_dotted_name(n) ? n : _nonnegative(n)
            return n, Any[Expr(:(=), target, _plus(k, first_value - 1))]
        end
        low = named(first_value, :low)
        n = _nonnegative(_plus(Expr(:call, :-, _lift!(s, out, last_value), low), 1))
        return n, Any[Expr(:(=), target, _plus(Expr(:call, :+, low, k), -1))]
    elseif Meta.isexpr(range, :call) && range.args[1] === :(:) && length(range.args) == 4
        low, step = named(range.args[2], :low), named(range.args[3], :stride)
        high = _lift!(s, out, range.args[4])
        n = _nonnegative(Expr(:call, :fld, Expr(:call, :+, Expr(:call, :-, high, low), step), step))
        return n, Any[Expr(:(=), target, Expr(:call, :+, low, Expr(:call, :*, _plus(k, -1), step)))]
    elseif Meta.isexpr(range, :call, 2) && range.args[1] in (:eachcol, :eachrow, :eachindex, :enumerate)
        kind = range.args[1]
        if kind === :enumerate
            Meta.isexpr(target, :tuple, 2) || _refuse("`$target in $range`", "write `(i, x) in $range`")
            n, begins = _iteration!(s, out, target.args[2], range.args[2], k)
            return n, pushfirst!(begins, Expr(:(=), target.args[1], k))
        end
        x = named(range.args[2], :collection)
        kind === :eachindex && return Expr(:call, :length, x), Any[Expr(:(=), target, k)]
        n = Expr(:call, :size, x, kind === :eachcol ? 2 : 1)
        slice = kind === :eachcol ? Expr(:ref, x, :(:), k) : Expr(:ref, x, k, :(:))
        return n, Any[Expr(:(=), target, slice)]
    elseif Meta.isexpr(range, :call, 3) && range.args[1] === :axes
        return Expr(:call, :size, named(range.args[2], :collection), range.args[3]), Any[Expr(:(=), target, k)]
    elseif _is_dotted_name(range)
        return Expr(:call, :length, range), Any[Expr(:(=), target, Expr(:ref, range, k))]
    end
    _refuse("the loop `$target in $(_as_written(s, range))`",
        "loop over `a:b`, `a:step:b`, `eachindex(v)`, `axes(X, d)`, `eachcol(X)`, `eachrow(X)`, `enumerate(...)` or a vector")
end

# The author's name for the number of the round, where the loop has one: that of `1:n`, of `eachindex(v)` and of
# `axes(X, d)`, and the first of the two of `enumerate(...)`. The loop then counts with it, and nothing copies it.
function _round_name(target, range)
    range = _strip_block(range)
    Meta.isexpr(range, :call) || return nothing
    f = first(range.args)
    if f === :enumerate
        # The loop needs a name here, since the second one is read with it.
        name = Meta.isexpr(target, :tuple, 2) ? first(target.args) : nothing
        return name isa Symbol && name !== :_ ? name : nothing
    end
    counts = f in (:eachindex, :axes) || (f === :(:) && length(range.args) == 3 && range.args[2] === 1)
    counts && target isa Symbol ? target : nothing
end

function _lower_loop!(s, out, x, outer)
    head, body = x.args
    if x.head === :for && Meta.isexpr(head, :block)
        # `for i in a, j in b` is a nest. Its `continue` goes to the next round
        # of the last range, as the `continue` of that loop does. Its `break`
        # would leave every range.
        inner = foldr((h, b) -> Expr(:for, h, b), filter(h -> !(h isa LineNumberNode), head.args); init=body)
        (_breaks(body) || _returns(body)) &&
            _refuse("`break` or `return` in a loop over several ranges", "write the loops one inside the other")
        return _lower_loop!(s, out, inner, outer)
    end
    statements = _statements(body)
    returns = _returns(body)
    leaves = returns || any(_breaks, statements)
    # A loop that only skips ahead still counts to its end.
    function body_block(begins=Any[])
        any(_leaves, statements) || return first(_lower_block(s, _block(vcat(begins, statements)), nothing))
        skip = _SyntaxLoop(:_, _fresh!(s, :skip))
        out = Any[Expr(:(=), skip.skip, false)]
        _lower_statements!(s, out, vcat(begins, statements), skip)
        _block(out)
    end
    s.said[] = _said_alone(_strip_block(x.head === :for ? last(head.args) : head))
    if x.head === :for
        target, range = head.args
        # A loop that the text can leave counts by itself, in a name of its own: the author's may be assigned in a round.
        own = leaves ? nothing : _round_name(target, range)
        k = isnothing(own) ? _fresh!(s, :index) : own
        n, begins = _iteration!(s, out, target, range, k)
        # A part that the text calls `_` is not read, as in `for (_, x) in enumerate(v)`.
        filter!(b -> b.args[1] !== :_ && b.args[1] !== b.args[2], begins)
        if !leaves
            n = _is_dotted_name(n) ? n : _save!(s, out, n, :count; text=_NO_TEXT)
            push!(out, Expr(:for, Expr(:(=), target === :_ ? :_ : k, Expr(:call, :(:), 1, n)), body_block(begins)))
            return _FALLS
        end
        n = _save!(s, out, n, :count; text=_NO_TEXT)
        push!(out, Expr(:(=), k, 0))
        condition = Expr(:call, :<, k, n)
        begins = Any[Expr(:(=), k, Expr(:call, :+, k, 1)), begins...]
    else
        condition, begins = _strip_block(head), Any[]
        if !leaves
            if !_holds_step(s, condition)
                push!(out, Expr(:while, condition, body_block()))
            else
                test = Any[]
                flag = _fresh!(s, :more)
                _assign!(s, test, flag, _lift!(s, test, condition))
                push!(out, Expr(:kr_while, _block(test), flag, body_block()))
            end
            return _FALLS
        end
    end
    loop = _SyntaxLoop(_fresh!(s, :more), _fresh!(s, :skip))
    split = findlast(_leaves, statements)
    # A counted loop that can end only with the last statement of an iteration
    # knows at the start of each one whether another follows, unless it is left.
    # The body then stands in the loop itself, not under a condition: JAX copies
    # all that a condition reads once per chain, also data that chains share.
    if x.head === :for && all(s -> s isa LineNumberNode, statements[split+1:end])
        push!(out, Expr(:(=), loop.more, condition))
        round = Any[first(begins), Expr(:(=), loop.more, condition), Expr(:(=), loop.skip, false)]
        _lower_statements!(s, round, vcat(begins[2:end], statements), loop)
        push!(out, Expr(:while, loop.more, _block(round)))
        return _after_loop!(s, out, outer, returns)
    end
    # Otherwise everything up to the last statement that can leave the loop is
    # part of its test, which runs before every iteration and once more on the
    # way out. What remains then runs only when the loop continues.
    test = Any[]
    _assign!(s, test, loop.more, _lift!(s, test, condition))
    head_body = Any[Expr(:(=), loop.skip, false)]
    # `continue` keeps `more` and must still skip the rest of the body.
    exits = _lower_statements!(s, head_body, vcat(begins, statements[1:split]), loop)
    push!(test, Expr(:if, loop.more, _block(head_body)))
    tail = Any[]
    _lower_statements!(s, tail, statements[split+1:end], nothing)
    if _continues(statements[1:split])
        tail = Any[Expr(:if, Expr(:call, :!, loop.skip), _block(tail))]
    end
    push!(out, Expr(:kr_while, _block(test), loop.more, _block(tail)))
    _after_loop!(s, out, outer, returns)
end
# Hand a `return` on to the loop around this one.
function _after_loop!(s, out, outer, returns)
    returns || return _FALLS
    isnothing(outer) || push!(out, Expr(:if, _returned!(s),
        _block((Expr(:(=), outer.more, false), Expr(:(=), outer.skip, true)))))
    _Exits(true, true, true)
end
function _breaks(x)
    x isa Expr || return false
    x.head === :break || (x.head ∉ (:for, :while, :->) && any(_breaks, x.args))
end
function _continues(x)
    x isa Vector && return any(_continues, x)
    x isa Expr || return false
    x.head === :continue || (x.head ∉ (:for, :while, :->) && any(_continues, x.args))
end

# ---- Whole methods -------------------------------------------------------

# Drop the assignments of compiler flags that nothing reads.
function _read_names!(names, x)
    x isa Symbol && push!(names, x)
    x isa Expr || return names
    if x.head === :(=) && x.args[1] isa Symbol
        _read_names!(names, x.args[2])
    elseif x.head === :kr_call
        _read_names!(names, x.args[2])
    elseif x.head === :kr_record
        foreach(p -> _read_names!(names, last(p)), x.args)
    else
        foreach(a -> _read_names!(names, a), x.args)
    end
    names
end
function _drop_unread(x, flags)
    x isa Expr || return x
    x.head === :block || return Expr(x.head, (_drop_unread(a, flags) for a in x.args)...)
    kept = Any[_drop_unread(a, flags) for a in x.args
        if !(Meta.isexpr(a, :(=)) && a.args[1] in flags && a.args[2] isa Bool)]
    _block(kept)
end

# The methods of a state, and those among them whose call writes nothing of the state, streams included.
#
# A method without `!` is one unless it draws or calls something that may write, in its body or in a default.
# The names it assigns are its own, and the build checks at every call that it writes nothing else but the
# streams it draws from (`_check_changes_nothing`, kernel_methods.jl). A method with `!` is none, whatever
# its body.
#
# `layered` names the methods that a layer puts in place of a routine, each written
# `state.routine(...) = ...`. Such a method assigns the fields of the state it is written in, also where
# the routine it replaces has a name without `!`, so its body is asked: it writes nothing if it assigns
# nothing, draws nothing and calls nothing that writes. In its text `next(...)` calls the routine it
# replaces, which may write (kernel_extensions.jl). In every other method `next` is a name as any other.
function _pure_methods(defs, layered=())
    name(d) = first(first(d.args).args)
    names = Set{Symbol}(name(d) for d in defs)
    pure = Set{Symbol}(n for n in names if n in layered || !endswith(String(n), "!"))
    assigns(x) = x.head in (:(=), :.=) || haskey(_kr_updates, x.head)
    # A draw advances its generator.
    calls(x) = x.head === :call && first(x.args) isa Symbol && first(x.args) ∉ pure &&
        (first(x.args) in names || _names_update(first(x.args)) ||
            (first(x.args) in _DRAW_FUNCTIONS && length(x.args) >= 2))
    # `fields`: an assignment of a name is one of a field.
    writes(x, fields) = x isa Expr && x.head ∉ (:->, :generator) &&
        ((fields && assigns(x)) || calls(x) || any(a -> writes(a, fields), x.args))
    passes_on(d) = _kr_calls_next(last(d.args))
    while true
        impure = [name(d) for d in defs if name(d) in pure &&
            (any(x -> writes(x, name(d) in layered), d.args) || (name(d) in layered && passes_on(d)))]
        isempty(impure) && return names, pure
        setdiff!(pure, impure)
    end
end

# How many loops of `x` count with each name: `for i in 1:n` does, and `for v in eachcol(A)` gives `v` an array.
function _loop_names!(counts, x)
    x isa Expr && x.head ∉ (:->, :generator, :quote) || return counts
    if x.head === :for
        for header in (Meta.isexpr(first(x.args), :block) ? first(x.args).args : x.args[1:1])
            Meta.isexpr(header, :(=)) || continue
            i, range = header.args
            over = Meta.isexpr(range, :call) ? first(range.args) : nothing
            over === :enumerate && (i = Meta.isexpr(i, :tuple) ? first(i.args) : nothing)
            i isa Symbol && over in (:(:), :eachindex, :axes, :enumerate) && (counts[i] = get(counts, i, 0) + 1)
        end
    end
    foreach(a -> _loop_names!(counts, a), x.args)
    counts
end

"""
    _lower_method(caller, name, formals, body; methods, pure, fields)

Rewrite an update body. Returns the new body, the names it returns, the
private names it added, those of them that `_hold!` made, for each added name
the text of the expression whose value it holds, or `nothing` (`_made_text`),
those of the added names that hold what an argument of a call made itself
(`_method_call!`), and the text of each returned value in the names around the
body (`_returned_values`). `reserved` holds names the pass must not add again:
those of the same update's other parts, such as the defaults of its arguments.
`fields` are the names of the state that the update belongs to. With `changes`
a name that the body assigns can be a field of the state.
"""
function _lower_method(caller, name, formals, body; methods=Set{Symbol}(), pure=Set{Symbol}(), reserved=Symbol[], fields=(),
        changes=false)
    used = union!(_syntax_names!(Set{Symbol}(formals), body), reserved)
    given = _given_names!(union!(Set{Symbol}(formals), fields), body)
    s = _SyntaxScope(caller, Set{Symbol}(formals), methods, pure, given, used, Symbol[], Symbol[], Symbol[], Symbol[],
        Ref{Union{Nothing,Symbol}}(nothing), Dict{Any,Any}(), Ref{Union{Nothing,Expr}}(nothing), IdDict{Any,Expr}())
    _check_guards(body)
    # A name that a loop counts and nothing else assigns is one index, in every pass of the loop.
    assigned, loops = _assignments!(Dict{Symbol,Int}(), body), _loop_names!(Dict{Symbol,Int}(), body)
    counting = Set{Symbol}(n for (n, count) in loops if assigned[n] == count)
    known = union!(Set{Symbol}(formals), fields, keys(assigned))
    updates(f) = _is_method(s, f)
    _check_writes(updates, caller, name, known, body)
    body = _mark_draws(s, _ask_given(updates, caller, counting, body))
    named_update = endswith(String(name), "!")
    statements = _implicit_return(s, _statements(_lower_comprehensions(s, body)), named_update)
    found = _collect_returns!(Vector{Any}[], _block(statements))
    if !isempty(found)
        arity = length(first(found))
        all(r -> length(r) == arity, found) || throw(ArgumentError("every `return` of $name must return the same number of values"))
        for i in 1:arity
            values = unique(Any[r[i] for r in found])
            v = only(first(values, 1))
            keep = length(values) == 1 && v isa Symbol && v ∉ s.results
            push!(s.results, keep ? v : _fresh!(s, :result))
            # What every `return` gives in this place, where it is one expression, is what the result holds.
            keep || length(values) != 1 || (s.texts[last(s.results)] = v)
        end
    end
    out = Any[]
    exits = _lower_statements!(s, out, statements, nothing)
    if !isempty(s.results) && exits.falls && exits.leaves
        throw(ArgumentError("$name returns a value on some paths only; end it with `return ...`"))
    end
    isnothing(s.returned[]) || pushfirst!(out, Expr(:(=), s.returned[], false))
    flags = [n for n in s.fresh if n ∉ s.results]
    lowered = _own_arguments(_block(out), s.fresh, counting, known, caller, s.texts)
    while true
        unread = Set{Symbol}(setdiff(flags, _read_names!(Set{Symbol}(), lowered)))
        next = _drop_unread(lowered, unread)
        next == lowered && break
        lowered = next
    end
    own(n) = !changes || n in s.fresh || n in s.formals
    lowered, Tuple(s.results), Tuple(s.fresh), Tuple(s.early), Tuple(n => _made_text(s, n) for n in s.fresh), Tuple(s.made),
        isempty(s.results) ? Any[] : _returned_values(caller, formals, own, _as_drawn(_block(statements)), length(s.results))
end
