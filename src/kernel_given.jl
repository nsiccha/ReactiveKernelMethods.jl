# What the value of a call can hold.
#
# `y = sort!(mine(x))` writes into what `mine` returns. In Julia that can be `x` itself, or an array inside of it, and then
# the line changes `x`. Here it would change `x` behind the build, or a copy of `x` where the call has a name of its own.
# So the build refuses a call that stands under a function that writes it, if the value of the call can hold an array
# that the text names:
#
#   1. A method, an update and a kernel are read by their text. The call is built where the text shows a new value.
#   2. Any other function, of the module or of `bindings`, is asked for the type of its value. A number holds no array,
#      and neither does a tuple of numbers. Every other value can hold what the function was given.
#   3. A call that is given no array of the text is built: `sort!(mine(copy(x)))` writes into what the line makes.
#
# `raise!(keep(p), 2.0)`, where the update `raise!` writes what it is told, is the same question for the named tuple `p`. The
# value can be `p`, or a part of it, where it has the type of one: `draw!(random_stream(seed, t, 0))` is built.
#
# An assignment is another matter. `y = mine(x)` gives `y` a value of its own.
#
# There are two parts. The macro reads the texts, and says what a value is made of in the names around the text
# (`_value_in!`). The build knows what those names stand for, and at its end the type of each (`_followed`, `_given_places!`).

# ---- The text -------------------------------------------------------------

# A text while it is read. An expression is followed to its value: a name that the text assigns is put in as what it was
# assigned, so the value of `b` after `b = vec(x)` is `vec(x)`. Three forms stand for what no expression says:
#   Expr(:kr_of, parts...)    a value of which nothing is known but the parts that it can hold
#   Expr(:kr_new, T)          a value of the type `T` that holds nothing of the text
#   Expr(:kr_gives, v)        a function that the text writes out, which returns `v` where it is called. While the text is
#                             read, the function itself follows (`_WrittenFunction`)
# and one stands for a condition that the run answers, and not the build (`_by_build`):
#   Expr(:kr_run, c)

# A name that a line gives a part of its right side: in turn, as `u in v[1:2]` does, or by a tuple on the left, as
# `(a, b) = v[1:2]`.
struct _NameGiven
    name::Symbol
    in_turn::Bool
end
# One reading of a call, or of a read of an entry or a field; or of a function of the text, whose argument `name` has the
# value; or of a line that gives `name` the value. `called` is false where it was read in a function of the text for no call of
# that function.
struct _ReadValue
    node::Expr
    value::Any
    called::Bool
    name::Union{Nothing,Symbol,_NameGiven}
end
# A function of the text that a function of which nothing is known can call: with what, and what comes back. Each reading of
# the function around it makes it anew. All that are made are held as this one.
mutable struct _Escaped
    const text::Expr
    const names::Dict{Symbol,Any}    # what each name around it can be, for any of them
    const takes::Expr                # `Expr(:kr_of, ...)`, what each of its arguments can be
    const returns::Expr              # the same for what it returns
    const readings::Vector{_ReadValue}
    busy::Bool                       # it is being read
    whole::Bool                      # it has been read with all of `names` and `takes`
    used::Bool                       # what it returns has been asked for
end
# The calls of the functions that a text writes out, while it is read.
mutable struct _Calls
    const stack::Vector{Expr}                # the functions that are being read
    const escaped::Vector{_Escaped}          # one for each text
    const composed::IdDict{Expr,Expr}        # `(a...) -> f(g(a...))` for each `f ∘ g` (`_composed`)
    const named::IdDict{Expr,Any}            # `_named_function` of each definition: a function is known by its text
    const joined::Vector{Any}                # the names that are being joined to those of an entry of `escaped`
    open::Bool                               # `escaped` is being filled
    changed::Bool                            # something came in too late for what was read before
end
_Calls() = _Calls(Expr[], _Escaped[], IdDict{Expr,Expr}(), IdDict{Expr,Any}(), Any[], false, false)
struct _TextValues
    caller::Module
    owns::Any                    # whether a name that the text assigns is its own, and no field of a state
    names::Dict{Symbol,Any}      # what each name of its own has here
    returned::Vector{Any}        # the value of each `return`, in the conditions on the way there
    path::Vector{Any}            # the conditions around the statement that is read, each with whether it holds
    taken::Vector{Pair{Symbol,Any}}  # every value that a name was given
    read::Vector{_ReadValue}       # the readings, the innermost first
    decided::Union{Nothing,Vector{Any}}  # the choices that the build can decide, or nothing in the statements of a method
    calls::_Calls
end
_TextValues(caller, owns, decided, names=Dict{Symbol,Any}(), read=_ReadValue[], calls=_Calls()) =
    _TextValues(caller, owns, names, Any[], Any[], Pair{Symbol,Any}[], read, decided, calls)
_note!(t::_TextValues, x, value, name=nothing) = push!(t.read, _ReadValue(x, value, true, name))
# The same reading in `x`, which stands for a value in a statement, or for its condition.
_as_value(t::_TextValues, x, condition=false) = isnothing(t.decided) ?
    _TextValues(t.caller, t.owns, t.names, t.returned, t.path, t.taken, t.read, _choices(x, condition), t.calls) : t
# The function `arguments -> body` of a text. It is read at each call of it, with the arguments of the call, and with the
# names of the text `around` it as they are there.
struct _WrittenFunction
    text::Expr
    around::_TextValues
end
Base.:(==)(f::_WrittenFunction, g::_WrittenFunction) = f.text === g.text && f.around.names === g.around.names
Base.hash(f::_WrittenFunction, h::UInt) = hash(objectid(f.text), hash(objectid(f.around.names), h))

# The build decides the branch of a statement of a method, and `c ? a : b` with both arms in a right side, where it looks at
# three such places (`_kr_find_choice`). It keeps the sizes that it decided by. All else is run as it stands: an `if` without
# `else`, `&&` and `||` in a right side, and what a function, a generator or an equation of a kernel holds. So is a condition
# on a name that the text assigns, which has a value of the run.
function _by_build(t::_TextValues, x)
    isnothing(t.decided) || any(choice -> choice === x, t.decided) || return false
    !any(n -> get(t.names, n, n) !== n, _syntax_names!(Set{Symbol}(), first(x.args)))
end
# The choices of `x` that the build looks at, and each `a && b` of their conditions, of which it knows one part by itself.
# `condition` says that `x` is such a condition.
function _choices(x, condition=false)
    found, places = Any[], 0
    function joined!(c)
        c = _strip_block(c)
        Meta.isexpr(c, (:&&, :||)) && push!(found, c)
        (Meta.isexpr(c, (:&&, :||)) || (Meta.isexpr(c, :call, 2) && first(c.args) === :!)) && foreach(joined!, c.args)
    end
    function look!(x)
        x isa Expr && x.head ∉ (:->, :comprehension, :typed_comprehension, :generator, :quote, :kr_map) || return
        if places < 3 && ((x.head in (:if, :elseif) && length(x.args) == 3) || _is_choice_of_field(x))
            places += 1
            push!(found, x)
            x.head === :ref || joined!(first(x.args))
        end
        foreach(look!, x.args)
    end
    condition && joined!(x)
    look!(x)
    found
end
# The condition of `x`, with a mark where the run answers it.
function _condition_in!(t::_TextValues, x)
    c, built = first(x.args), _by_build(t, x)
    value = _value_in!(_as_value(t, c, built), c)
    built ? value : Expr(:kr_run, value)
end

# The value of `x`, after which `t` has what the names stand for behind it.
function _value_in!(t::_TextValues, x)
    value(a) = _value_in!(t, a)
    right(a) = _value_in!(_as_value(t, a), a)
    x isa Symbol && return get(t.names, x, x)
    x isa LineNumberNode && return nothing
    x isa Expr || return x
    head, args = x.head, x.args
    if head in (:quote, :inert, :$)
        return x
    elseif head === :block
        last_one, depth = nothing, length(t.path)
        for a in args
            a isa LineNumberNode || (last_one = value(a))
        end
        resize!(t.path, depth)
        return last_one
    elseif head === :return
        given = isempty(args) ? nothing : right(only(args))
        push!(t.returned, foldr(((c, holds), v) -> _where(c, holds, v), t.path; init=given))
        return nothing
    elseif head === :local
        foreach(a -> Meta.isexpr(a, :(=)) && value(a), args)
        return nothing
    elseif head === :(=) && !isnothing(_function_here(t, x))
        name, text = _function_here(t, x)
        _takes_value!(t, name, right(text))
        return nothing
    elseif head in (:(=), :.=) || haskey(_kr_updates, head)
        given, target = right(last(args)), first(args)
        # `mine(x)[1] = b` writes into what the call returns, and so does `mine(x) .= b`.
        for a in _targets(target)
            Meta.isexpr(a, (:ref, :.)) ? foreach(right, a.args) : Meta.isexpr(a, :call) && right(a)
        end
        # `r[1:1] .= [x]` writes into r. In `b = r[1:1]; b .= [x]` only the copy b changes.
        # A single index can select a list itself, as in `f[1] .= [x]` for `f = [r]`.
        if head === :.=
            dest = Meta.isexpr(target, :ref) && _names_several(target.args[2:end]) ? first(target.args) : target
            name = _kr_root(dest)
            if name isa Symbol && Meta.isexpr(get(t.names, name, nothing), (:vect, :kr_of, :ref, :tuple, :.))
                _list_after_write!(t, _replace_node(dest, name, t.names[name]), Any[_entry_of(given)])
            end
        end
        # A dotted assignment keeps the array under the same name.
        startswith(String(head), ".") && return nothing
        head === :(=) || (given = Expr(:call, _kr_updates[head], target isa Symbol ? value(target) : target, given))
        seen = length(t.taken)
        _takes_value!(t, target, given)
        Meta.isexpr(target, :tuple) && _note_names!(t, x, seen, false)
        return given
    elseif head in (:if, :elseif)
        c, before, depth = _condition_in!(t, x), copy(t.names), length(t.path)
        values, after, left = Any[], Any[], Any[]
        for (i, arm) in enumerate(args[2:end])
            copy!(t.names, before)
            _is_short(c, 12) && push!(t.path, (c, i == 1))
            push!(values, value(arm))
            resize!(t.path, depth)
            _never_falls(arm) ? push!(left, (c, i != 1)) : push!(after, copy(t.names))
        end
        length(values) == 1 && push!(after, before)
        _join_names!(t, c, after)
        # Behind `if c; return x; end` the text goes on where `c` does not hold.
        _is_short(c, 12) && append!(t.path, left)
        return length(values) == 2 ? Expr(:if, c, values...) : nothing
    elseif head in (:&&, :||)
        c, before, depth = _condition_in!(t, x), copy(t.names), length(t.path)
        _is_short(c, 12) && push!(t.path, (c, head === :&&))
        rest = value(last(args))
        resize!(t.path, depth)
        leaves = _never_falls(last(args))
        ran = leaves ? Any[] : Any[copy(t.names)]
        _join_names!(t, c, head === :&& ? Any[ran; before] : Any[before; ran])
        leaves && _is_short(c, 12) && push!(t.path, (c, head !== :&&))
        return head === :&& ? Expr(:if, c, rest, false) : Expr(:if, c, true, rest)
    elseif head in (:for, :while)
        _value_of_loop!(t, x)
        return nothing
    elseif head === :let
        foreach(value, Meta.isexpr(first(args), :block) ? first(args).args : args[1:1])
        return value(last(args))
    elseif isnothing(t.decided)
        return right(x)
    elseif head in (:vcat, :hcat) || (head === :ncat && first(args) == 2 && !any(a -> Meta.isexpr(a, :nrow), args))
        # `[[x]; [y]]` has the same entries as `vcat([x], [y])`. A row in the brackets joins its entries horizontally.
        rows = head === :ncat ? args[2:end] : Any[Meta.isexpr(a, :row) ? Expr(:hcat, a.args...) : a for a in args]
        return _value_of_call!(t, x, GlobalRef(Base, head === :vcat ? :vcat : :hcat), rows)
    elseif head === :do
        f, given... = first(args).args
        return _value_of_call!(t, x, f, Any[last(args); given])
    elseif head === :call
        name = _julias_name(first(args), t.caller)
        name === :∘ && _is_composed(args) && return value(get!(() -> _composed(args[2:end], gensym(:given)), t.calls.composed, x))
        called = name === :|> && length(args) == 3 ? args[[3, 2]] :
            name === :invokelatest && length(args) > 1 ? args[2:end] : args
        return _value_of_call!(t, x, first(called), called[2:end])
    elseif head === :->
        seen = length(t.read)
        found = _value_of_function(t, x, nothing)
        foreach(i -> t.read[i] = (r = t.read[i]; _ReadValue(r.node, r.value, false, r.name)), seen+1:length(t.read))
        return Expr(:kr_gives, found, _WrittenFunction(x, t))
    elseif head === :function
        name, text = something(_function_here(t, x), (nothing, x))
        text === x && return x
        found = value(text)
        isnothing(name) || _takes_value!(t, name, found)
        return found
    elseif head in (:generator, :flatten, :filter)
        return _value_of_generator(t, x)
    elseif head === :tuple
        # The names of `(a=x, b=w)` are no names of the text.
        all(a -> Meta.isexpr(a, :(=)), args) && !isempty(args) &&
            return Expr(:tuple, Expr(:parameters, (Expr(:kw, a.args[1], value(a.args[2])) for a in args)...))
    elseif head === :parameters
        return Expr(:parameters, (Meta.isexpr(a, (:kw, :...)) ? value(a) : Expr(:kw, _called_name(a), value(a)) for a in args)...)
    elseif head === :kw
        return Expr(:kw, first(args), value(last(args)))
    elseif head === :macrocall
        return Expr(:macrocall, args[1:end-1]..., value(last(args)))
    elseif head in (:comprehension, :typed_comprehension)
        found = Expr(head, Any[value(a) for a in args]...)
        _note!(t, x, found)
        return found
    end
    _is_typed_list(x, t.caller) && return Expr(:vect, Any[value(a) for a in args[2:end]]...)
    if head === :. && !Meta.isexpr(last(args), :tuple)
        found = Expr(:., value(first(args)), last(args))
    elseif head === :.
        found = _value_of_dotted!(t, first(args), last(args).args)
    else
        found = Expr(head, Any[value(a) for a in args]...)
    end
    head in (:ref, :.) && _note!(t, x, found)
    found
end
# `f ∘ g` as `(a...) -> f(g(a...))`.
_is_composed(args) = !any(a -> Meta.isexpr(a, (:..., :parameters, :kw)), args)
_composed(functions, a) =
    Expr(:->, Expr(:tuple, Expr(:..., a)), foldr((f, b) -> Expr(:call, f, b), functions; init=Expr(:..., a)))
_function_here(t::_TextValues, x) = get!(() -> _named_function(x), t.calls.named, x)
# The function that `x` writes out as `name(arguments) = body` or with `function`, as its name, or nothing, and
# `arguments -> body`. Nothing where `x` is no such definition.
function _named_function(x)
    Meta.isexpr(x, (:(=), :function), 2) || return nothing
    header = first(x.args)
    while Meta.isexpr(header, (:where, :(::)))
        header = first(header.args)
    end
    Meta.isexpr(header, :call) && first(header.args) isa Symbol &&
        return first(header.args), Expr(:->, Expr(:tuple, header.args[2:end]...), last(x.args))
    x.head === :function && Meta.isexpr(header, :tuple) ? (nothing, Expr(:->, header, last(x.args))) : nothing
end
_is_written(v) = Meta.isexpr(v, :kr_gives) || (Meta.isexpr(v, :if, 3) && _is_written(v.args[2]) && _is_written(v.args[3]))
_is_keyword(a) = Meta.isexpr(a, (:kw, :parameters))
# The value that the keyword `name` has among the arguments `given`, as the only entry of a list, or none.
_keyword(given, name) = Any[last(a.args) for g in given for a in (Meta.isexpr(g, :parameters) ? g.args : (g,))
    if Meta.isexpr(a, :kw) && first(a.args) === name]
# Each value among the arguments `given`, with an entry of `a` for `a...`.
_each_given(given) = Any[Meta.isexpr(b, :...) ? Expr(:ref, only(b.args), _SOME_INDEX) : Meta.isexpr(b, :kw) ? last(b.args) : b
    for a in given for b in (Meta.isexpr(a, :parameters) ? a.args : (a,))]
_any_of(values) = isempty(values) ? Expr(:kr_of) : _one_of(values)
# A value that can hold all that the arguments `given` can.
function _any_given(given, caller)
    held = Expr(:kr_of)
    foreach(a -> _hold_more!(held, a, caller), _each_given(given))
    held
end
# The parts of what the value `x` can hold that are not among `parts` yet. A name stands for all that is read of it, and a call
# for all that is made of its value: the build asks what the call is given (`_given_places!`).
function _held_beyond(parts, x, caller)
    known = IdDict{Any,Bool}()
    # A part that can be anything that is held in it, as `a...` gives, stands for its own parts.
    each_of(p) = Meta.isexpr(p, :kr_of) ? mapreduce(each_of, vcat, p.args; init=Any[]) : Any[p]
    parts = mapreduce(each_of, vcat, parts; init=Any[])
    all_held(a) = all(is_held, _held_parts(a, caller))
    # `q` with something else in the place of what can be anything that is held.
    is_like(p, q) = p == q || (Meta.isexpr(q, :kr_of) ? all_held(p) : p isa Expr && q isa Expr && p.head === q.head &&
        length(p.args) == length(q.args) && all(Any[is_like(p.args[i], q.args[i]) for i in eachindex(p.args)]))
    is_held(p) = get!(known, p) do
        any(q -> is_like(p, q), parts) || (!_is_dotted_name(p) && all(all_held, _read_in(p)))
    end
    each = Any[]
    foreach(p -> _put_apart!(each, p, caller), _held_parts(x, caller))
    unique!(filter!(!is_held, each))
end
# Puts the call or read `x` into `parts` without the values of the functions that it hands on, and the parts of these beside it.
# A function that is given what it returned would be a longer value each time it is read. A function that `map` calls has its
# value in the call.
function _put_apart!(parts, x, caller)
    function without(a)
        a isa Expr && a.head ∉ (:quote, :inert) || return a
        Meta.isexpr(a, :kr_gives, 2) || return Expr(a.head, Any[without(b) for b in a.args]...)
        foreach(p -> _put_apart!(parts, p, caller), _held_parts(first(a.args), caller))
        Expr(:kr_gives, nothing)
    end
    push!(parts, without(x))
end
# Puts these into `held`, an `Expr(:kr_of, ...)`, and says whether there is one.
# This comes to an end: the names of a call stand for a long one, and for one more where a few have the same names.
function _hold_parts!(held::Expr, x, caller)
    parts, before = held.args, length(held.args)
    for p in _held_beyond(parts, x, caller)
        names = _held_names(p, caller)
        many = !_is_short(p) || count(q -> !Meta.isexpr(q, :kr_gives) && issetequal(_held_names(q, caller), names), parts) > 2
        many ? append!(parts, setdiff(names, parts)) : push!(parts, p)
    end
    length(parts) > before
end
# The same, with each function that `x` can hold.
function _hold_more!(held::Expr, x, caller)
    parts, new = held.args, _hold_parts!(held, x, caller)
    for f in _functions_in(x)
        f.around.calls.open && (f = _escaped(f)[2])
        any(q -> Meta.isexpr(q, :kr_gives) && last(q.args) == f, parts) && continue
        new = true
        push!(parts, Expr(:kr_gives, nothing, f))
    end
    new
end
# What is known of `f` as a function that can be called by one of which nothing is known, and `f` with all the names of that.
function _escaped(f::_WrittenFunction)
    t, calls = f.around, f.around.calls
    own(v) = Meta.isexpr(v, :kr_of) ? copy(v) : v
    k = findfirst(e -> e.text === f.text, calls.escaped)
    if isnothing(k)
        push!(calls.escaped, _Escaped(f.text, Dict{Symbol,Any}(n => own(v) for (n, v) in t.names), Expr(:kr_of), Expr(:kr_of),
            _ReadValue[], false, false, false))
        k = length(calls.escaped)
    end
    e = calls.escaped[k]
    whole = _WrittenFunction(f.text, _TextValues(t.caller, n -> true, Any[], e.names, t.read, calls))
    (t.names === e.names || any(names -> names === t.names, calls.joined)) && return e, whole
    push!(calls.joined, t.names)
    new = false
    for (n, v) in collect(t.names)
        old = get!(() -> (new = true; own(v)), e.names, n)
        _is_same(old, v) && continue
        if !Meta.isexpr(old, :kr_of)
            e.names[n] = _any_given((old,), t.caller)
            new = true
        end
        new |= _hold_more!(e.names[n], v, t.caller)
    end
    pop!(calls.joined)
    new && (e.busy || e.whole) && (calls.changed = true)
    new && (e.whole = false)
    e, whole
end
_is_same(a, b) = a === b || (_as_followed(a) == _as_followed(b) && _functions_in(a) == _functions_in(b))
# The functions that the text writes out and that the value `x` holds, however deep.
_functions_in(x, found=_WrittenFunction[]) = (_find_functions!(found, x); found)
function _find_functions!(found, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return
    if Meta.isexpr(x, :kr_gives, 2)
        last(x.args) in found || push!(found, last(x.args))
    else
        for a in x.args
            _find_functions!(found, a)
        end
    end
    nothing
end
_holds_function(x) = x isa Expr && x.head ∉ (:quote, :inert) && (Meta.isexpr(x, :kr_gives, 2) || any(_holds_function, x.args))
_is_function_name(f) = !(f isa Expr) || _is_dotted_name(f) || f.head in (:curly, :$)

# What the called expression `f` stands for, and the values of the arguments `args`.
function _called_with!(t::_TextValues, f, args)
    own(n) = n isa Symbol && get(t.names, n, n) !== n
    f = own(f) || own(_kr_root(f)) || !_is_function_name(f) ? _value_in!(t, f) : f
    # A function of Julia's own calls a function that stands in its call as `_with_functions` says, and never otherwise.
    julias = _is_function_name(f) && !isnothing(_julias_name(f, t.caller))
    given = Any[julias && Meta.isexpr(a, :->) ? Expr(:kr_gives, nothing, _WrittenFunction(a, t)) : _value_in!(t, a) for a in args]
    # `f((a, b)...)` is `f(a, b)`.
    written(a) = Meta.isexpr(a, :...) && Meta.isexpr(only(a.args), :tuple) &&
        !any(b -> Meta.isexpr(b, (:parameters, :...)), only(a.args).args)
    f, Any[b for a in given for b in (written(a) ? only(a.args).args : (a,))]
end
# The value of `x`, the call of `f` with the arguments `args`.
function _value_of_call!(t::_TextValues, x, f, args)
    called, given = _called_with!(t, f, args)
    found = _returned_by(t, called, given)
    _is_writing_name(called) && _changed_list!(t, called, filter(!_is_keyword, given))
    _note!(t, x, found)
    found
end
# After `pop!(r)` or `reverse!(r)`, the last entry of `r` need no longer be the last one written in the list.
# A write can add an entry too. In `f = [r]; push!(r, x)`, both `r` and the list in `f` can now hold `x`.
function _changed_list!(t::_TextValues, called, given)
    isempty(given) && return
    list, name = first(given), _julias_name(called, t.caller)
    list isa Expr || return
    added = name in (:push!, :pushfirst!) ? _each_given(given[2:end]) :
        name in (:append!, :prepend!) ? map(_entry_of, given[2:end]) :
        name in (:copy!, :copyto!) && length(given) == 2 ? Any[_entry_of(last(given))] :
        name === :copyto! && 3 <= length(given) <= 5 ? Any[_entry_of(given[3])] :
        name === :splice! && length(given) == 3 ? Any[_entry_of(last(given))] :
        name === :insert! ? given[3:end] :
        name in (:setindex!, :fill!) ? first(given[2:end], 1) : Any[]
    _list_after_write!(t, list, added)
end
function _list_after_write!(t::_TextValues, list, added)
    made = IdDict{Any,Any}()
    # Follow the same objects as the names hold. A number chooses one list in `f[1]`, an unknown index any of them.
    function written(a, at)
        a isa Expr || return
        if Meta.isexpr(a, :ref, 2) && _names_several(a.args[2:2])
            # A slice is a new list. A list that it holds, as in `f[1:n][i]`, can be any entry of the original.
            isempty(at) || written(first(a.args), (_SOME_INDEX, Base.tail(at)...))
        elseif Meta.isexpr(a, (:ref, :.), 2) && !_is_dotted_call(a)
            written(first(a.args), (last(a.args), at...))
        elseif Meta.isexpr(a, (:if, :elseif))
            foreach(v -> written(v, at), a.args[2:end])
        elseif !isempty(at) && a.head === :kr_of
            foreach(v -> written(v, Base.tail(at)), a.args)
        elseif !isempty(at)
            selected = _entry_spelled_out(a, Any[first(at)], nothing, false)
            isnothing(selected) || written(selected, Base.tail(at))
        end
        isempty(at) && (Meta.isexpr(a, :vect) || !isempty(added)) || return
        # A reordered list still holds the same entries. A later `f[i]` can name any of them.
        entries = a.head in (:vect, :kr_of) ? a.args : (a,)
        made[a] = _shortened(Expr(:kr_of, entries..., added...), t.caller)
    end
    written(list, ())
    isempty(made) && return
    # Keep untouched lists by identity. If `f = [r, s]`, a change to `r` must leave the other entry the very same `s`.
    function after(a)
        a isa Expr && a.head ∉ (:quote, :inert) || return a
        get!(made, a) do
            parts = Any[after(p) for p in a.args]
            all(i -> parts[i] === a.args[i], eachindex(parts)) ? a : Expr(a.head, parts...)
        end
    end
    for (n, v) in t.names
        next = after(v)
        next === v || _takes_value!(t, n, next)
    end
end
# The value of `f.(args...)`, which calls `f` on an entry of each argument.
function _value_of_dotted!(t::_TextValues, f, args)
    f, given = _called_with!(t, f, args)
    _is_function_name(f) && !any(_holds_function, given) && return Expr(:., f, Expr(:tuple, given...))
    entry(a) = _is_keyword(a) || _is_written(a) ? a : Meta.isexpr(a, :...) ? Expr(:..., Expr(:vect, _entry_of(a))) : _entry_of(a)
    one = _returned_by(t, f, Any[entry(a) for a in given])
    # Where no argument has entries, as in `f.(Ref(x))`, that is the value itself.
    _is_function_name(f) || return Expr(:kr_of, one)
    Expr(:., f, Expr(:tuple, (_is_written(a) || _is_keyword(a) ? b : a for (a, b) in zip(given, one.args[2:end]))...))
end
# `(f, g)[1]` is `f`, also where another entry writes, and so is `identity(f)`.
function _function_itself(f, caller)
    f isa Expr || return f
    Meta.isexpr(f, :if, 3) && return Expr(:if, first(f.args), (_function_itself(a, caller) for a in f.args[2:3])...)
    if Meta.isexpr(f, :ref, 2) && Meta.isexpr(first(f.args), (:tuple, :vect)) && last(f.args) isa Integer
        entry = get(first(f.args).args, last(f.args), nothing)
        _is_written(entry) && !any(a -> Meta.isexpr(a, (:..., :parameters)), first(f.args).args) && return entry
    end
    itself = Meta.isexpr(f, :call, 2) && _julias_name(first(f.args), caller) === :identity ? last(f.args) :
        _spelled_out(f, caller, true)
    itself == f ? f : _function_itself(itself, caller)
end
# What `f` returns for the arguments `given`.
function _returned_by(t::_TextValues, f, given)
    Meta.isexpr(f, :kr_gives, 2) && return _value_of_written(last(f.args), given, true)
    Meta.isexpr(f, :if, 3) && return Expr(:if, first(f.args), (_returned_by(t, arm, given) for arm in f.args[2:3])...)
    _is_function_name(f) && return Expr(:call, f, _with_functions(t, _julias_name(f, t.caller), given)...)
    spelled = _function_itself(f, t.caller)
    spelled == f || return _returned_by(t, spelled, given)
    # Nothing is known of the function but what it can hold.
    held = _any_given(Any[f; given], t.caller)
    _any_given(Any[held; last.(_read_functions(t, held, held))], t.caller)
end
# What the function `f` of the text returns for the arguments `given`. Where it calls itself, nothing is known but what it can
# be given. With `known` this is a call that the text or a function of Julia's own makes, and what it gives is noted: `f` can
# write into that. A function of which nothing is known can call `f` with arrays of its own, as a solver does.
function _value_of_written(f::_WrittenFunction, given, known=false)
    t = f.around
    any(x -> x === f.text, t.calls.stack) &&
        return _until_settled(() -> _value_of_escaped(f, _any_given(given isa Vector ? given : (given,), t.caller)), t)
    push!(t.calls.stack, f.text)
    found = _value_of_function(t, f.text, given, known && !t.calls.open)
    pop!(t.calls.stack)
    found
end
# Each function that `x` holds, or that such a function returns, with what it returns itself. Any of them can be called with
# `takes`, and with what another one returned.
function _read_functions(t::_TextValues, x, takes)
    functions = _functions_in(x)
    isempty(functions) && return Pair{_WrittenFunction,Any}[]
    _until_settled(t) do
        given, found, new = _any_given((takes,), t.caller), Pair{_WrittenFunction,Any}[], true
        while new
            new = false
            empty!(found)
            for f in functions
                returned = _value_of_escaped(f, given)
                push!(found, f => returned)
                new |= _hold_more!(given, returned, t.caller)
                foreach(g -> any(h -> h.text === g.text, functions) || push!(functions, g), _functions_in(returned))
            end
        end
        found
    end
end
# `read()`, until no function is given anything new by another.
function _until_settled(read, t::_TextValues)
    calls = t.calls
    calls.open && return read()
    calls.open, calls.changed, found = true, true, nothing
    while calls.changed
        calls.changed = false
        for e in calls.escaped
            empty!(e.readings)
            e.whole = e.used = false
        end
        found = read()
    end
    foreach(e -> append!(t.read, e.readings), calls.escaped)
    empty!(calls.escaped)
    calls.open = false
    found
end
# What `f` returns where each of its arguments can be all of `takes`, and all that it was given before.
function _value_of_escaped(f::_WrittenFunction, takes)
    t, calls = f.around, f.around.calls
    e, whole = _escaped(f)
    if _hold_more!(e.takes, takes, t.caller)
        e.whole = false
        e.busy && (calls.changed = true)
    end
    if !e.busy && !e.whole
        push!(calls.stack, f.text)
        e.busy, e.whole, seen = true, true, length(t.read)
        returned = _value_of_function(whole.around, f.text, copy(e.takes))
        append!(e.readings, @view t.read[seen+1:end])
        resize!(t.read, seen)
        e.busy = false
        pop!(calls.stack)
        _hold_more!(e.returns, returned, t.caller) && e.used && (calls.changed = true)
    end
    e.used = true
    copy(e.returns)
end
# The arguments `given` of a call, with the value of each function among them that the text writes out. A function of Julia's
# own, which has the name `name`, calls it on the entries of the others, as in `sum(c -> f(c), eachcol(A))`. Any other, for
# which `name` is nothing, calls it on what it likes, and so is a function called that stands inside another value, as in
# `mine((; f=c -> f(c)), x)`.
function _with_functions(t::_TextValues, name, given)
    any(_holds_function, given) || return given
    alone(a) = !isnothing(name) && _is_written(a)
    function read_others(given)
        others = Expr(:kr_of, filter(!alone, _each_given(given))...)
        _holds_function(others) || return given
        found = Dict(_read_functions(t, others, _any_given(given, t.caller)))
        Any[_with_values(a, found) for a in given]
    end
    isnothing(name) && return read_others(given)
    places = findall(!_is_keyword, given)
    # `reduce(op, x)` and `mapreduce(f, op, x)` have functions in front, which can be names.
    front = name in _MAP_REDUCING ? 2 : name in _REDUCING ? 1 : 0
    given, in_front = copy(given), places[1:min(end, max(front, 1))]
    # In a choice in front, as `c ? (v -> 2v) : Returns(0)`, each arm is a function, also one that is not written out.
    is_called(i) = _is_written(given[i]) ||
        (name in _CALLING && i in in_front && Meta.isexpr(given[i], :if, 3) && _holds_function(given[i]))
    name in _CALLING && foreach(i -> given[i] = _function_itself(given[i], t.caller), in_front)
    values = Any[given[i] for (k, i) in enumerate(places) if k > front && !is_called(i)]
    entries, start = Any[_entry_of(v) for v in values], _keyword(given, :init)
    read(v, takes) = Meta.isexpr(v, :if) ? Expr(:if, first(v.args), read(v.args[2], takes), read(v.args[3], takes)) :
        !_is_written(v) ? Expr(:kr_gives, _returned_by(t, v, takes isa Vector ? takes : Any[takes])) :
        Expr(:kr_gives, _value_of_written(last(v.args), takes, true), (name in _CALLING ? () : (last(v.args),))...)
    returned(v) = Meta.isexpr(v, :if) ? Expr(:if, first(v.args), returned(v.args[2]), returned(v.args[3])) : first(v.args)
    # Such a function can be given again what it returned. `foldl` gives it first and an entry second, and begins with `init`.
    function again(v, each)
        so_far(once) = _any_of(Any[isempty(start) ? each : start; once])
        takes(once) = name in (:foldl, :mapfoldl) ? Any[so_far(once), _any_of(each)] :
            name in (:foldr, :mapfoldr) ? Any[_any_of(each), so_far(once)] : _any_of(Any[each; start; once])
        seen = length(t.read)
        once = returned(read(v, takes(Any[])))
        resize!(t.read, seen)
        read(v, takes(Any[once]))
    end
    for (k, i) in enumerate(places)
        v = given[i]
        is_called(i) || continue
        given[i] = k == 1 && name in (_ENTRYWISE..., _MAP_REDUCING...) ?
                read(v, any(a -> Meta.isexpr(a, :...), values) ? _any_of(entries) : entries) :
            k == 2 && name in _MAP_REDUCING ? (one = given[first(places)];
                again(v, Any[_is_written(one) ? returned(one) : _returned_by(t, one, entries)])) :
            again(v, entries)
    end
    keyword(a) = Meta.isexpr(a, :parameters) ? Expr(:parameters, Any[keyword(b) for b in a.args]...) :
        Meta.isexpr(a, :kw) && _is_written(last(a.args)) ? Expr(:kw, first(a.args), read(last(a.args), _any_of(entries))) : a
    seen = name in _CALLING && all(i -> _is_written(given[i]), in_front)
    given = Any[_is_keyword(a) ? keyword(a) : a for a in given]
    # What is done with a function among the entries stands in the text of the one in front.
    seen || return read_others(given)
    # `map` hands on what that returns, and no entry.
    name in _ENTRYWISE && name !== :filter || return given
    Any[i in in_front || _is_keyword(a) ? a : _as_followed(a) for (i, a) in enumerate(given)]
end
# The value `x` with what each of its functions returns, for those that `found` has.
_with_values(x, found) = !_holds_function(x) ? x :
    Meta.isexpr(x, :kr_gives, 2) ? Expr(:kr_gives, get(found, last(x.args), first(x.args)), last(x.args)) :
    Expr(x.head, Any[_with_values(a, found) for a in x.args]...)
const _ENTRYWISE = (:foreach, :map, :broadcast, :sum, :prod, :maximum, :minimum, :extrema, :any, :all, :count, :filter)
const _MAP_REDUCING = (:mapreduce, :mapfoldl, :mapfoldr)
const _REDUCING = (:reduce, :foldl, :foldr, _MAP_REDUCING...)
# One entry of what `range` runs over: a number for `1:n` and `eachindex(x)`. Nothing is known of which one it is.
_entry_of(range) = Meta.isexpr(range, :...) ? _entry_of(only(_each_given((range,)))) :
    Meta.isexpr(range, :call) && _called_name(first(range.args)) in (:(:), :eachindex, :axes) ? _SOME_INDEX :
    Expr(:ref, range, _SOME_INDEX)
const _SOME_INDEX = Expr(:kr_new, Int)
# These call the function in front, and hand on what it returns, but never the function.
const _CALLING = (_ENTRYWISE..., _REDUCING..., :ntuple, :findfirst, :findlast, :findall, :mapslices)
_keyword_parameters(header) = header isa Expr ?
    Any[p for ps in header.args if Meta.isexpr(ps, :parameters) for p in ps.args] : Any[]
# What the function `x`, `arguments -> body`, can return. `given` has the arguments of a call, or one value that each of them
# can be, or nothing where no call is known.
function _value_of_function(t::_TextValues, x, given, noted=false)
    header, body = x.args
    # The parser reads `(v; by=w) -> body` as a block.
    if Meta.isexpr(header, :block)
        one, keywords... = filter(a -> !(a isa LineNumberNode), header.args)
        header = Expr(:tuple, Expr(:parameters, keywords...), one)
    end
    inner = _TextValues(t.caller, n -> true, Any[], copy(t.names), t.read, t.calls)
    in_turn = given isa Vector && !any(a -> Meta.isexpr(a, :...), given)
    places = in_turn ? filter(!_is_keyword, given) : Any[]
    any_one = isnothing(given) || in_turn ? Expr(:kr_of) : given isa Vector ? Expr(:kr_of, _each_given(given)...) : given
    function takes!(p, value)
        Meta.isexpr(p, (:(=), :kw), 2) || return _takes_value!(inner, p, something(value, any_one))
        value = isnothing(value) ? _value_in!(inner, last(p.args)) : value      # its default
        takes!(first(p.args), in_turn ? value : _one_of(Any[any_one, value]))
    end
    k = 0
    for p in (Meta.isexpr(header, :tuple) ? header.args : Any[header])
        if Meta.isexpr(p, :...)
            _takes_value!(inner, only(p.args), in_turn ? Expr(:tuple, places[k+1:end]...) : Expr(:kr_of, any_one))
        elseif !Meta.isexpr(p, :parameters)
            takes!(p, get(places, k += 1, nothing))
        end
    end
    # The parser puts the keywords in front, and their defaults can name the other arguments.
    given_there = in_turn ? filter(_is_keyword, given) : Any[]
    for p in _keyword_parameters(header)
        name = Meta.isexpr(p, (:(=), :kw)) ? first(p.args) : p
        name = Meta.isexpr(name, :(::)) ? first(name.args) : name
        Meta.isexpr(p, :...) ? _takes_value!(inner, only(p.args), Expr(:kr_of, any_one, given_there...)) :
            takes!(p, get(_keyword(given_there, name), 1, nothing))
    end
    noted && foreach(((name, value),) -> _note!(t, x, value, name), inner.taken)
    last_one = _value_in!(inner, body)
    _one_of(Any[inner.returned; last_one])
end
function _value_of_generator(t::_TextValues, x)
    term, ranges... = x.args
    x.head === :flatten && return _value_in!(t, term)
    inner = _TextValues(t.caller, n -> true, Any[], copy(t.names), t.read, t.calls)
    for range in ranges, r in (Meta.isexpr(range, (:filter, :block)) ? Iterators.reverse(range.args) : (range,))
        Meta.isexpr(r, :(=)) && _takes_entries!(inner, r, _value_in!(inner, r.args[2]))
    end
    Expr(:generator, _value_in!(inner, term))
end
# The loop over `head`, as `u = parts`, whose right side has the value `range`.
function _takes_entries!(t::_TextValues, head, range)
    seen = length(t.taken)
    _takes_entry!(t, first(head.args), range)
    _note_names!(t, head, seen, true)
end
# Notes the line `x` for each name that it gives a value with an array of the state in it: `t.taken` has what the line gave after
# `seen`. No call and no bracket says in the text that `a` is such an array after `(a, b) = v[1:2]`. ReactiveKernels asks about
# some of these names itself, and takes others for new arrays.
function _note_names!(t::_TextValues, x, seen, in_turn)
    for (n, value) in Iterators.drop(t.taken, seen)
        isempty(_held_names(value, t.caller)) || _note!(t, x, value, _NameGiven(n, in_turn))
    end
end
# `target` takes the entries of `range` in turn.
function _takes_entry!(t::_TextValues, target, range)
    called = Meta.isexpr(range, :call) ? _called_name(first(range.args)) : nothing
    if Meta.isexpr(target, :tuple) && called in (:enumerate, :pairs) && length(range.args) == 2
        _takes_value!(t, target, Expr(:tuple, _SOME_INDEX, _entry_of(range.args[2])))
    elseif Meta.isexpr(target, :tuple) && called === :zip && !any(a -> Meta.isexpr(a, :...), range.args)
        _takes_value!(t, target, Expr(:tuple, map(_entry_of, range.args[2:end])...))
    else
        _takes_value!(t, target, _entry_of(range))
    end
end
# In `a, b..., u, v = value`, the last two names count from the end. Each possible tuple can have a different length.
# If the text does not say the length, any entry can stand in one of those places.
function _from_rest(value, rest, after, offset)
    if Meta.isexpr(value, (:if, :elseif), 3)
        return Expr(:if, first(value.args), (_from_rest(a, rest, after, offset) for a in value.args[2:3])...)
    elseif Meta.isexpr(value, (:tuple, :vect)) && !any(a -> Meta.isexpr(a, (:parameters, :...)), value.args)
        stop = length(value.args) - after
        if stop >= rest - 1
            return iszero(offset) ? Expr(value.head, value.args[rest:stop]...) : value.args[stop + offset]
        end
    end
    iszero(offset) ? Expr(:kr_of, value) : _entry_of(value)
end
# `target = value`.
function _takes_value!(t::_TextValues, target, value)
    if target isa Symbol
        t.owns(target) || return
        value = _shortened(value, t.caller)
        t.names[target] = value
        push!(t.taken, target => value)
    elseif Meta.isexpr(target, :(::), 2)
        _takes_value!(t, first(target.args), value)
    elseif Meta.isexpr(target, :tuple)
        if length(target.args) == 1 && Meta.isexpr(only(target.args), :parameters)
            foreach(n -> _takes_value!(t, n, Expr(:., value, QuoteNode(n))), only(target.args).args)
            return
        end
        whole = Meta.isexpr(value, :tuple) && length(value.args) == length(target.args) &&
            !any(a -> Meta.isexpr(a, (:parameters, :...)), value.args)
        rest = findfirst(a -> Meta.isexpr(a, :...), target.args)
        entries = isnothing(rest) ? value : _spelled_out(value, t.caller, false, _HANDS_ON_BY_TYPE)
        for (i, a) in enumerate(target.args)
            if !isnothing(rest) && i >= rest
                part = _from_rest(entries, rest, length(target.args) - rest, i - rest)
                _takes_value!(t, i == rest ? only(a.args) : a, part)
            else
                _takes_value!(t, a, whole ? value.args[i] : Expr(:ref, value, i))
            end
        end
    elseif Meta.isexpr(target, (:ref, :.))
        # A value inside one that has a name of the text's own. A part of an argument is the caller's, and stays what it is.
        name = _kr_root(target)
        if name isa Symbol && get(t.names, name, name) !== name
            list = t.names[name]
            if target.head === :ref && Meta.isexpr(list, (:vect, :kr_of, :ref, :tuple, :.))
                # `f[1][1] = x` changes the list at `f[1]`, just as `setindex!(f[1], x, 1)` does.
                _list_after_write!(t, _replace_node(first(target.args), name, list), Any[value])
            else
                _takes_value!(t, name, Expr(:kr_of, list, value))
            end
        end
    end
    nothing
end
# The names after the arms of a choice, by what they stand for behind each arm: the first is the one where `c` holds.
function _join_names!(t::_TextValues, c, arms)
    isempty(arms) && return
    copy!(t.names, first(arms))
    length(arms) == 1 && return
    for (n, b) in last(arms)
        a = get(t.names, n, b)
        t.names[n] = a == b ? a : _shortened(Expr(:if, c, a, b), t.caller)
    end
end
# After a loop a name can have what it had before, and what any of its rounds gave it.
function _value_of_loop!(t::_TextValues, x)
    before, returned, taken, seen = copy(t.names), length(t.returned), length(t.taken), length(t.read)
    carried = Set{Symbol}(n for n in keys(_assignments!(Dict{Symbol,Int}(), last(x.args))) if t.owns(n))
    held = Dict{Symbol,Expr}(n => Expr(:kr_of) for n in carried)
    foreach(n -> haskey(before, n) && _hold_parts!(held[n], before[n], t.caller), carried)
    functions = Dict{Symbol,Vector{_WrittenFunction}}(n => _functions_in(get(before, n, nothing)) for n in carried)
    holding(n) = Expr(:kr_of, held[n].args..., (Expr(:kr_gives, nothing, f) for f in functions[n])...)
    settled = false
    while !settled
        copy!(t.names, before)
        resize!(t.returned, returned)
        resize!(t.taken, taken)
        resize!(t.read, seen)       # the last round has all that a value can be
        foreach(n -> t.names[n] = holding(n), carried)
        if x.head === :for
            for r in (Meta.isexpr(first(x.args), :block) ? first(x.args).args : x.args[1:1])
                Meta.isexpr(r, :(=)) && _takes_entries!(t, r, _value_in!(_as_value(t, r.args[2]), r.args[2]))
            end
        else
            _value_in!(t, first(x.args))
        end
        inside = length(t.taken)
        _value_in!(t, last(x.args))
        settled = true
        for i in taken+1:length(t.taken)
            n, value = t.taken[i]
            if !(n in carried)
                # A call in the range or body can change a list without assigning its name. Its value still holds
                # what it held before the call. Keep the lists themselves so that a later write finds their other names.
                haskey(before, n) && before[n] isa Expr || continue
                i <= inside && x.head === :for && haskey(_assignments!(Dict{Symbol,Int}(), first(x.args)), n) && continue
                if !haskey(held, n)
                    held[n] = Expr(:kr_of)
                    _hold_parts!(held[n], before[n], t.caller)
                    functions[n] = _functions_in(before[n])
                    settled = false
                end
                before[n] = value
            end
            _hold_parts!(held[n], value, t.caller) && (settled = false)
            for f in _functions_in(value)
                k = findfirst(g -> g.text === f.text, functions[n])
                isnothing(k) ? (settled = false; push!(functions[n], f)) : (functions[n][k] = f)
            end
        end
    end
    copy!(t.names, before)
    foreach(n -> t.names[n] = holding(n), carried)
end
# A value in few words: a text that uses each name twice would double its value in every line.
function _shortened(value, caller)
    _is_short(value) && return value
    Meta.isexpr(value, :kr_gives, 2) && return Expr(:kr_gives, _shortened(first(value.args), caller), last(value.args))
    short = _any_given((value,), caller)
    _is_short(short) ? short : Expr(:kr_of, _held_names(value, caller)..., filter(a -> Meta.isexpr(a, :kr_gives), short.args)...)
end
_is_short(x, most=60) = _words(x, 0, most) <= most
_words(x, n, most) = n > most ? n : x isa Expr ? foldl((m, a) -> _words(a, m, most), x.args; init=n + 1) : n + 1
# The value `x` for the build, without the texts of its functions.
_as_followed(x) = !(x isa Expr) ? x : Meta.isexpr(x, :kr_gives) ? Expr(:kr_gives, _as_followed(first(x.args))) :
    x.head in (:quote, :inert) ? x : Expr(x.head, Any[_as_followed(a) for a in x.args]...)
# `value` where `c` holds, or with `holds` false where it does not, and no value elsewhere.
_where(c, holds, value) = (none = Expr(:kr_new, Union{}); Expr(:if, c, holds ? value : none, holds ? none : value))

# ---- What a value can hold ------------------------------------------------

# The parts of the expression `x` that its value can be, can be read from, or can hold: `a` and `b` for `c ? a : b`, and
# `x` for `vec(x)`. None for a value that Julia makes, as `2 .* x`. A call of a function that is not Julia's own is no such
# expression (`_is_asked`). The names of `x` are those of a text in `caller`. A value that the build follows is read in `Base`:
# there `_given_places!` answers for `float(x)` by the type.
function _parts_of(x::Expr, caller)
    out = _spelled_out(x, caller, true, caller === Base ? _HANDS_ON_BY_TYPE : ())
    isequal(out, x) ? _parts_there(x, caller) : Any[out]
end
function _parts_there(x, caller)
    head, args = x.head, x.args
    place = _viewed_place(x, caller)
    isnothing(place) || return Any[args[place]]
    head in (:if, :elseif) && return args[2:end]
    head in (:tuple, :vect, :parameters, :kr_of) && return args
    head === :kr_gives && return args[1:1]
    head in (:kw, :(=), :..., :block) && return args[end:end]
    head in (:generator, :comprehension, :flatten, :ref) && return args[1:1]
    head === :typed_comprehension && return args[2:2]
    head === :. && !Meta.isexpr(last(args), :tuple) && return args[1:1]
    head === :macrocall && _called_name(first(args)) ∉ (Symbol("@."), Symbol("@__dot__")) && return args[end:end]
    head === :call && _julias_name(first(args), caller) in _HOLDS_ALL && return args[2:end]
    # The result type is hidden from inference, but Julia returns the argument itself.
    head === :call && length(args) == 2 && _julias_name(first(args), caller) === :inferencebarrier && return args[2:end]
    Any[]
end
# `f(part, spelled)` for each of these parts. `spelled` says that `_spelled_out` changes nothing in it. Where it changes nothing
# in `x`, it changes nothing in the parts of `x`: to spell them out at each level would take the square of the time.
function _each_part(f, x::Expr, caller, spelled)
    out = spelled ? x : _spelled_out(x, caller, true)
    spelled || isequal(out, x) || return (f(out, false); 1)
    # What stands in a macro, or in a call of an update, is spelled out in another way.
    same = x.head !== :macrocall && !(x.head in (:call, :.) && _is_writing_name(first(x.args)))
    count(a -> (f(a, same); true), _parts_there(x, caller))
end
# Julia's functions whose value holds what they are given.
const _HOLDS_ALL = (:tuple, :Ref, :Some, :Pair, :zip, :enumerate, :pairs, :fill, :Fix1, :Fix2, :Returns, :splat)
# Whether the value of `x`, a call of a function of Julia's own, can hold an entry of a tuple or of an array of arrays that it
# is given, as `collect((v, w))`, or what a function returns that it calls, as `map(mine, (v, w))`. The build answers by the
# types (`_entry_parts`). Most of Julia's functions can: some fifty of those that Base exports gave back an entry when each was
# called with such arguments. So the ones are named whose value is new, or holds no array, whatever they are given. That
# also says it of a value whose type is not known, as after a loop. Each was held against Julia 1.10, 1.11 and 1.13.
const _NEW_OF_ENTRIES = Set{Symbol}([:deepcopy, :similar, :zero, :one, :zeros, :ones, :trues, :falses, :stack, :diff,
    :mean, :median, :var, :std, :cor, :cov, :quantile, :length, :size, :axes, :eachindex, :ndims, :firstindex, :lastindex,
    :eltype, :typeof, :sortperm, :findfirst, :findlast, :findall, :searchsortedfirst, :searchsortedlast, :searchsorted,
    :count, :any, :all, :+, :-, :*, :/, :\, :^, :÷, :%, :div, :rem, :mod, :mod1, :fld, :cld, :divrem, :fldmod, :muladd, :fma,
    :|, :&, :xor, :⊻, :~, :!, :<<, :>>, :>>>, :<, :>, :<=, :>=, :≤, :≥, :(==), :(!=), :≠, :(===), :(!==), :≈, :in, :∈,
    :∉, :isequal, :isapprox, :isless, :isnothing, :ismissing, :isnan, :isinf, :isfinite, :iszero, :isone, :isodd, :iseven,
    :isempty, :issorted, :signbit, :abs, :abs2, :sign, :sqrt, :cbrt, :exp, :exp2, :exp10, :expm1, :log, :log2, :log10, :log1p,
    :hypot, :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh, :sinpi, :cospi, :sincos, :floor,
    :ceil, :round, :trunc, :imag, :angle, :dot, :norm, :normalize, :opnorm, :det, :logdet, :logabsdet, :tr, :rank, :cond, :inv, :pinv,
    :kron, :cross, :diag, :diagm, :triu, :tril, :cholesky, :lu, :qr, :svd, :svdvals, :eigen, :eigvals])
# Of one argument, `+D` is `D` itself for a diagonal matrix, and `==(x)` is a function that holds `x`.
const _NEW_OF_TWO = (:+, :*, :<, :>, :<=, :>=, :≤, :≥, :(==), :(!=), :≠, :≈, :in, :∈, :∉, :isequal, :isapprox)
function _is_new(name, given)
    given = filter(!_is_keyword, given)
    name in _NEW_OF_ENTRIES && !(name in _NEW_OF_TWO && (length(given) == 1 || any(a -> Meta.isexpr(a, :...), given)))
end
function _can_hold_entries(x, caller)
    Meta.isexpr(x, (:comprehension, :typed_comprehension)) && return true
    dotted = _is_dotted_call(x)
    dotted || (Meta.isexpr(x, :call) && _makes_values(first(x.args), caller)) || return false
    f, given = first(x.args), _given_in(x)
    name = _called_name(f)
    name isa Symbol && (name = _kr_undotted(name))
    # These join the arrays that they are given.
    joins = name in (:vcat, :hcat, :cat) && any(a -> Meta.isexpr(a, :...), given)
    makes_new = _is_new(name, given) && (!dotted || _makes_values(f, caller))
    (joins || makes_new || name in _DRAW_FUNCTIONS) && return false
    # A quantity is no array of arrays, and of the others Julia has no `copy`.
    any(a -> a isa Union{Symbol,Expr} && !(name === :copy && _is_dotted_name(a)), given)
end
# Whether `x` calls such a function by a name that `bindings` can have for another one: the build looks there first.
_can_be_bound(x) = Meta.isexpr(x, :call) && first(x.args) isa Symbol && first(x.args) in _NEW_OF_ENTRIES &&
    Base.isidentifier(first(x.args)) && any(a -> a isa Union{Symbol,Expr}, _given_in(x))
# What the call `x` is given, also `f.(a, b)`.
_given_in(x) = x.head === :. ? last(x.args).args : x.head === :call ? x.args[2:end] : x.args
# Whether the build has to ask what the value of the call `x` can hold. Julia's own functions and those of ReactiveKernels
# are known: a value that they hand on is one of the parts above.
_is_asked(x, caller) = Meta.isexpr(x, :call) && !_makes_values(first(x.args), caller)
function _makes_values(f, caller)
    Meta.isexpr(f, :curly) && return _makes_values(first(f.args), caller)     # `Vector{Float64}(x)` is a copy
    name = _called_name(f)
    name isa Symbol && (name in _DRAW_FUNCTIONS || _kr_undotted(name) !== name || !isnothing(_julias_name(f, caller))) && return true
    found = _function_named(f, caller)
    found isa Function && nameof(Base.moduleroot(parentmodule(found))) in _KNOWN_HOMES
end
const _KNOWN_HOMES = (:Base, :Core, :LinearAlgebra, :Random, :Statistics, :ReactiveKernels)
# What the text of `caller` calls as `f` or `M.f`, or nothing.
function _function_named(f, caller)
    f isa Union{Function,Type} && return f
    name = _called_name(f)
    within = f isa GlobalRef ? f.mod : f isa Symbol ? caller : Meta.isexpr(f, :., 2) ? _kr_module(first(f.args), caller) : nothing
    within isa Module && name isa Symbol && isdefined(within, name) ? getglobal(within, name) : nothing
end
# What the value of `x` can hold: names, and reads and calls that the build has to ask about.
_held_parts(x, caller) = _held_parts!(Any[], x, caller)
function _held_parts!(parts, x, caller, spelled=false)
    if x isa Symbol || Meta.isexpr(x, :ref) || (Meta.isexpr(x, :., 2) && last(x.args) isa QuoteNode) ||
            _is_asked(x, caller)
        x in parts || push!(parts, x)
    elseif x isa Expr
        n = _each_part((a, same) -> _held_parts!(parts, a, caller, same), x, caller, spelled)
        n == 0 && _can_hold_entries(x, caller) && (x in parts || push!(parts, x))
    end
    parts
end
# What such a part reads, or is given.
_read_in(x) = x isa Expr && x.head in (:ref, :.) && !_is_dotted_call(x) ? x.args[1:1] : x isa Expr ? _given_in(x) : Any[]
# The names, and the fields of names, whose array the value of `x` can be or hold.
_held_names(x, caller) = _held_names!(Any[], x, caller)
function _held_names!(names, x, caller, spelled=false)
    if _is_dotted_name(x)
        x in names || push!(names, x)
    elseif x isa Expr && _is_asked(x, caller)
        foreach(a -> _held_names!(names, a, caller), x.args[2:end])
    elseif x isa Expr
        n = _each_part((a, same) -> _held_names!(names, a, caller, same), x, caller, spelled)
        n == 0 && _can_hold_entries(x, caller) && foreach(a -> _held_names!(names, a, caller), _given_in(x))
    end
    names
end

# ---- The questions of a text ----------------------------------------------

# ReactiveKernels sees a write into the argument of either conversion, before the types are known. Only a conversion
# asked about at this write can go through one of these functions. The question keeps the call that the author wrote.
@traceable _converted(T, x) = convert(T, x)
@traceable _converted_like(w, x) = oftype(w, x)

# A type written out as Vector{Float64}, Matrix{Int} or Array{Float32, 2}. Reading an arbitrary type expression here
# would run the author's code. Only names of Julia's own constants are read, and the block is checked by _kr_reads_julia.
function _conversion_type(x, caller)
    Meta.isexpr(x, :curly) && length(x.args) in (2, 3) || return nothing
    a, b = x.args
    a in (:Vector, :Matrix, :Array) && b isa Symbol || return nothing
    all(n -> isdefined(Base, n) && isconst(Base, n) && isdefined(caller, n) && isconst(caller, n) &&
        getglobal(Base, n) === getglobal(caller, n), (a, b)) || return nothing
    T = getglobal(Base, b)
    T isa DataType && T <: Number && isconcretetype(T) || return nothing
    if length(x.args) == 2
        return a === :Vector ? Vector{T} : a === :Matrix ? Matrix{T} : nothing
    end
    n = last(x.args)
    a === :Array && n isa Int && n in (1, 2) ? Array{T,n} : nothing
end

function _checked_conversion(part, caller)
    Meta.isexpr(part, :call, 3) || return nothing
    f, to, from = part.args
    name = _julias_name(f, caller)
    name in _HANDS_ON_LAST && !any(a -> _is_keyword(a) || Meta.isexpr(a, :...), (to, from)) || return nothing
    name === :oftype && return _src_call(:_converted_like, to, from)
    T = _conversion_type(to, caller)
    isnothing(T) ? nothing : _src_call(:_converted, QuoteNode(T), from)
end

# `x` with a question in front of each statement that writes into the value of a call which the build has to ask about:
#   Expr(:kr_given, value, part, said)   `said` writes into its part `part`, which has the value `value`
# where `part` is nothing if the author has not written it, as in `sum(sort!, (v, w))`.
# `updates` says of a name whether a call of it is one of an update (`_check_writes`), and `counting` are the names that
# count a loop.
function _ask_given(updates, caller, counting, x)
    x isa Expr || return x
    again(a) = _ask_given(updates, caller, counting, a)
    conversions = IdDict{Any,Any}()
    questions(value, said, choices=_choices) = _given_questions(updates, caller, counting, value, said, choices, conversions)
    head, args = x.head, x.args
    if head === :block
        statements = Any[]
        for a in args
            # The questions stand beside their statement: the last statement of a text is what it returns.
            asked = again(a)
            Meta.isexpr(asked, :block) && !Meta.isexpr(a, :block) ? append!(statements, asked.args) : push!(statements, asked)
        end
        return Expr(:block, statements...)
    elseif head in (:function, :->, :quote, :inert, :macrocall)
        return x
    end
    asked = if head in (:return, :local)
        Any[q for a in args for q in questions(Meta.isexpr(a, :(=)) ? last(a.args) : a, a)]
    elseif head in (:if, :elseif, :while, :for)
        c = _strip_block(first(args))
        questions(first(args), c, a -> _choices(_strip_block(a), head in (:if, :elseif)))
    elseif head in (:&&, :||)
        questions(x, x, a -> nothing)
    else
        questions(head in (:(=), :.=) || haskey(_kr_updates, head) ? last(args) : x, x)
    end
    statement = head in (:if, :elseif, :while, :for) ? Expr(head, first(args), Any[again(a) for a in args[2:end]]...) : x
    isempty(asked) && return statement
    isempty(conversions) || (statement = _kr_replaced!(conversions, statement))
    head === :elseif && (statement = Expr(:if, statement.args...))
    Expr(:block, asked..., statement)
end
# `x` with a text for each function that it does not write out but whose writes it shows: `(a...) -> f(g(a...))` for `f ∘ g`,
# and `(a...) -> sort!(a...)` for a name that stands as a value, as in `sum(sort!, (v, w))`, `(c ? sort! : copy)(v)` and
# `sort!.((v, w))`. `made` gets the names of these arguments, and for each text what the author has written.
function _functions_written_out(x, caller, made)
    text(functions) = (a = gensym(:given); made[a] = nothing; t = _composed(functions, a); made[t] = x; t)
    again(a) = _functions_written_out(a, caller, made)
    _is_function_name(x) && return _is_writing_name(x) ? text(Any[x]) : x
    x.head in (:quote, :inert) && return x
    name = x.head === :call ? _julias_name(first(x.args), caller) : nothing
    named(f) = _is_function_name(f) ? f : again(f)
    name === :∘ && _is_composed(x.args) && return text(Any[named(f) for f in x.args[2:end]])
    # The name of what is called stays, and so does what is defined or assigned.
    called = x.head !== :call ? () : name === :|> ? (1, 3) : name === :invokelatest ? (1, 2) : (1,)
    stays = x.head in (:->, :function, :(=), :.=, :kw) || haskey(_kr_updates, x.head)
    args = Any[stays && i == 1 ? a : i in called ? named(a) : again(a) for (i, a) in enumerate(x.args)]
    all(map(===, args, x.args)) ? x : Expr(x.head, args...)
end
_in_authors_words(x, made) = haskey(made, x) ? something(made[x], x) :
    x isa Expr ? Expr(x.head, Any[_in_authors_words(a, made) for a in x.args]...) : x
# `x` with `f(a)` for `f(a...)`: a write into an argument is one into what `a` holds. The names `each` stand for `name...`.
function _splats_as_arguments(x, name=nothing, each=())
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    args = Any[]
    for a in x.args
        Meta.isexpr(a, :...) && !isnothing(name) && only(a.args) === name ? append!(args, each) :
            push!(args, _splats_as_arguments(Meta.isexpr(a, :...) ? only(a.args) : a, name, each))
    end
    Expr(x.head, args...)
end
# The names that a function, a loop or an assignment in `x` binds. In `(last, v) -> copyto!(last, v)` the name `last` is no
# function of Julia's, which ReactiveKernels takes it for if it is not told.
function _names_bound_in!(names, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return names
    x.head in (:->, :function, :(=)) && _syntax_names!(names, first(x.args))
    foreach(a -> _names_bound_in!(names, a), x.args)
    names
end
# `choices(x)` has the choices of `x` that the build can decide, or nothing where `x` is a statement, as
# `flag && sort!(mine(x))`.
function _given_questions(updates, caller, counting, x, said, choices=_choices, conversions=nothing)
    x isa Expr && (_has_write(x) || any(_is_writing_name, _syntax_names!(Set{Symbol}(), x))) || return Any[]
    made = IdDict{Any,Any}()
    x = _functions_written_out(x, caller, made)
    text, own = _TextValues(caller, n -> true, choices(x)), keys(_assignments!(Dict{Symbol,Int}(), x))
    _value_in!(text, x)
    # A function that is called more than once has as many readings. The one for no call counts where there is no other.
    called = IdDict{Any,Nothing}(r.node => nothing for r in text.read if r.called)
    readings = filter(r -> r.called || !haskey(called, r.node), text.read)
    asked, unnamed, written, done = Any[], Any[], IdDict{Any,Any}(), Tuple{Any,Any,Any}[]
    bound = _names_bound_in!(Set{Symbol}(), x)
    # In `(r, a) = ...; for (u, b) in r; sort!(b); end`, the head is asked about each entry of `r` itself. Following
    # a write back through it as well would count a write into `b` against `u`. Only a bare name has no other reads or
    # writes of its own to keep in the question.
    separate = IdDict{Any,Any}()
    for r in readings
        r.name isa _NameGiven && last(r.node.args) isa Symbol || continue
        separate[r.node] = Expr(:(=), first(r.node.args), gensym(:given))
    end
    # Asks whether `value`, which `part` has in the text at `node`, can be an array of the text. `part` is written there.
    function ask!(node, part, value)
        value = _as_followed(value)
        any(((n, p, v),) -> n === node && p === part && v == value, done) && return
        push!(done, (node, part, value))
        if !isnothing(conversions) && node === part && Meta.isexpr(value, :call, 3)
            checked = _checked_conversion(part, caller)
            if !isnothing(checked)
                conversions[part] = checked
                if first(checked.args) === _src_ref(:_converted)
                    value = Expr(:call, first(value.args), checked.args[2], last(value.args))
                end
            end
        end
        reached = something(_where_reached(text, own, x, node, value))
        # The author has not written an argument that is `made`. A question that can show its part comes first.
        part = _in_authors_words(part, made)
        shown = !any(n -> haskey(made, n), _syntax_names!(Set{Symbol}(), part))
        push!(shown ? asked : unnamed,
            Expr(:kr_given, QuoteNode(_as_followed(reached)), QuoteNode(shown ? part : nothing), QuoteNode(said)))
    end
    for (k, r) in enumerate(readings)
        call, its = r.node, r.value
        if r.name isa Symbol
            isempty(_held_names(its, caller)) && continue
            # The text has the body of a function, and no `arguments -> body` where it writes `function`.
            body = last(call.args)
            # `(a...) -> copyto!(a...)` writes into the first that it is given, and `(a...) -> raise_by!(a...)` into the one
            # after a function. Where an entry only holds a function, a write counts as one into any of them.
            entries = Meta.isexpr(its, :tuple) ? its.args : Any[]
            apart = !any(a -> Meta.isexpr(a, (:..., :parameters)) || (_holds_function(a) && !_is_written(a)), entries)
            functions = apart ? Tuple(_is_written(a) for a in entries) : ()
            whole, places = get!(written, (call, r.name, functions)) do
                each = isempty(functions) ? Any[r.name] : Any[f ? :(() -> nothing) : gensym(:given) for f in functions]
                reads = _spelled_out(_without_updates(updates, _splats_as_arguments(body, r.name, each)), caller, false, :writes)
                into = _written_names(reads, caller, union(bound, (r.name,), Iterators.filter(n -> n isa Symbol, each)), counting)
                r.name in into, findall(in(into), each)
            end
            whole && !isempty(entries) && haskey(made, r.name) && (its = _any_of(entries))
            whole ? ask!(body, r.name, its) : isempty(places) || ask!(body, r.name, _any_of(entries[places]))
            continue
        end
        # For ReactiveKernels `parts[1:2]` is an array of its own, also where `parts` is a tuple of arrays, and a name for
        # such a range, or for a list that the text writes out, holds no array of the text.
        of_a_range(e) = Meta.isexpr(e, :ref) && Meta.isexpr(first(e.args), :ref) &&
            !all(i -> _is_one_index(i, counting), first(e.args).args[2:end])
        list_of(e) = Meta.isexpr(e, :ref) ? list_of(first(e.args)) : Meta.isexpr(e, (:tuple, :vect, :if, :kr_of))
        of_a_list = Meta.isexpr(call, :ref) && first(call.args) isa Symbol && Meta.isexpr(its, :ref) && list_of(its)
        of_several = of_a_range(call) ||
            (Meta.isexpr(call, :ref) && !_names_several(call.args[2:end]) && (of_a_range(its) || of_a_list))
        # The value of a function that the text writes out is what it returns, and no call.
        asked_of = of_several ? !isempty(_held_names(its, caller)) :
            Meta.isexpr(its, :call) ? call.head in (:call, :do) && _is_asked(its, caller) :
            (call.head in (:call, :do) || (_is_dotted_call(call) && !_is_dotted_call(its))) && !isempty(_held_names(its, caller))
        # A line that gives a name such an entry is asked about where the text writes into the name, as in
        # `for u in v[1:2]; sort!(u); end`.
        named = r.name isa _NameGiven
        named || asked_of || _can_hold_entries(its, caller) || _can_be_bound(its) || continue
        # What is written can be one entry of the value, as in `sort!(pair(x)[1])`.
        part, value = call, its
        if !named
            for next in Iterators.drop(readings, k)
                next.node === call && break
                _reads_entry(next.node, part) && ((part, value) = (next.node, next.value))
            end
        end
        get!(written, (part, r.name)) do
            entry = gensym(:entry)
            # `float(mine(x))` is asked about as a whole.
            # No other name of the line has a part in this question.
            line = named ? Expr(:(=), r.name.name, r.name.in_turn ? Expr(:tuple, entry) : entry) : entry
            reads = named ? _kr_replaced!(copy(separate), x, part, line) : _replace_node(x, part, line)
            reads = _without_updates(updates, _splats_as_arguments(reads))
            reads = _spelled_out(reads, caller, false, :writes)
            # The whole text does not show a write in a function that another one returns, as in `a -> (b -> sort!(f(b)))`,
            # and none in what is called, as in `pick(sort!(f(x)))(y)`.
            names = union(bound, (entry,))
            any(e -> entry in _written_names(e, caller, names, counting), _texts_around(reads, entry))
        end || continue
        # For a loop or a tuple on the left, the part to copy is the whole right side. Represent it by just the
        # entry that is written: in `(a, b) = (x, y[1:2]); sort!(b)`, the presence of `x` must not count against `b`.
        named ? ask!(part, last(part.args), Expr(:tuple, value)) : ask!(part, part, value)
    end
    append!(asked, unnamed)
end
# `x` and the texts in it that have the name `n`, the innermost first.
function _texts_around(x, n, found=Any[])
    x isa Expr && x.head ∉ (:quote, :inert) || return found
    foreach(a -> _texts_around(a, n, found), x.args)
    x.head in (:kw, :parameters, :..., :generator, :filter, :flatten) || n ∉ _syntax_names!(Set{Symbol}(), x) || push!(found, x)
    found
end
_is_dotted_call(x) = Meta.isexpr(x, :., 2) && Meta.isexpr(last(x.args), :tuple)
_reads_entry(x, part) = (Meta.isexpr(x, (:ref, :.)) && first(x.args) === part) || (Meta.isexpr(x, :call) && length(x.args) > 1 &&
    x.args[2] === part && _called_name(first(x.args)) in (:first, :last, :only, :getindex, :getfield, :getproperty))
# `value` where the choices of `x` lead to its `part`, and no value where they do not; or nothing if `x` has no such part.
# A choice inside a function or a generator is made in each of its calls, and says nothing here. `t` has read the text, and
# `own` are the names that it assigns: of these nothing is known here.
function _where_reached(t::_TextValues, own, x, part, value, within=false)
    x === part && return Some(value)
    x isa Expr || return nothing
    within = within || x.head in (:->, :generator)
    choice = !within && x.head in (:if, :elseif, :&&, :||)
    for (i, a) in enumerate(x.args)
        # The second part of the statement `a && b` is a statement.
        inner = choice && i > 1 && x.head in (:&&, :||) ? t : _as_value(t, a, choice && i == 1)
        found = _where_reached(inner, own, a, part, value, within)
        isnothing(found) && continue
        choice && i > 1 || return found
        holds = x.head === :|| ? false : x.head === :&& || i == 2
        c = isdisjoint(own, _syntax_names!(Set{Symbol}(), first(x.args))) ? _condition_in!(t, x) : true
        return Some(_where(c, holds, something(found)))
    end
    nothing
end

# The value of `x`, which an update is told, if the build has to ask about it: about a call that it can come from, and
# about a name that a tuple holds, as `p` of `(; inner=p)`; or nothing.
function _asked_value(x, caller)
    value = _value_in!(_TextValues(caller, n -> true, _choices(x)), x)
    function leads(a, held=false)
        a isa Expr || return held && a isa Symbol
        held && _is_dotted_name(a) && return true
        parts = _is_asked(a, caller) || a.head === :kr_of ? Any[] : _parts_of(a, caller)
        isempty(parts) ? !isempty(_held_names(a, caller)) : any(p -> leads(p, held || a.head === :tuple), parts)
    end
    leads(value) ? _as_followed(value) : nothing
end

# The values of an update, which the build puts in for its call.
struct _ReturnedValues
    caller::Module
    returns::Vector{Any}                  # one for each value that a `return` gives
    defaults::Vector{Pair{Symbol,Any}}    # the default of each argument that has one
    place::Any                            # gives the place of the text (`_kr_place_then`)
end
# `body` is the text of an update with its `return`s. `owns` says of a name that it assigns whether it is the
# update's own.
function _returned_values(caller, formals, owns, body, arity)
    t = _TextValues(caller, owns, nothing, Dict{Symbol,Any}(n => n for n in formals))
    _value_in!(t, body)
    isempty(t.returned) && return Any[]
    each = Any[arity == 1 ? Any[v] : Meta.isexpr(v, :tuple, arity) ? v.args : Any[Expr(:ref, v, i) for i in 1:arity]
        for v in t.returned]
    Any[_as_followed(foldr((a, b) -> a == b ? b : _shortened(Expr(:if, true, a, b), caller), Any[v[i] for v in each]))
        for i in 1:arity]
end

# ---- What the names stand for ---------------------------------------------

# A place of the text, as `said` there: a quantity, a record, a part of one, or `()` for one that is not known.
struct _HeldPlace
    said::Any
    of::Any
end
# A call of the function `f`, or of `nothing` for one that is not known, with all it is given. `hint` is the type of its value, if
# `hints` has an example of it.
struct _HeldCall
    f::Any
    hint::Any
    args::Vector{Any}
    keywords::Vector{Pair{Symbol,Any}}
end
# A text whose names the build looks up. `within` says the state whose text it is, or nothing where that is the one that
# asks, and `active` are the updates whose calls lead here.
struct _HeldText
    scope::Any
    caller::Module
    names::Dict{Symbol,Any}
    within::Any
    active::Vector{Any}
    closed::Bool        # an equation of a kernel, which has no names of the state
    held::Dict{Symbol,Any}   # what the block around the text has under the names of its functions (`_TextPlace`)
end

# The value `x` with each name put in as what it stands for now, and each call of an update or a kernel as its value.
Base.@nospecializeinfer function _followed(t::_HeldText, @nospecialize(x))
    x isa Symbol && return _followed_name(t, x)
    # The author's own `$name` is a quantity by its name.
    Meta.isexpr(x, :$, 1) && return _HeldPlace(x, only(x.args) isa Symbol ? only(x.args) : ())
    x isa Expr && x.head ∉ (:quote, :inert, :$) || return x
    head, args = x.head, x.args
    if head in (:if, :elseif) && length(args) == 3
        # `true` stands for a condition that the text does not have (`_one_of`).
        known = first(args) === true ? _not_built : _decided(t.scope, _followed(_in_condition(t), first(args)))
        known isa Bool && return _followed(t, args[known ? 2 : 3])
        return Expr(:if, true, _followed(t, args[2]), _followed(t, args[3]))
    elseif head === :. && last(args) isa QuoteNode
        return _followed_field(t, _followed(t, first(args)), last(args).value)
    elseif head === :.
        return Expr(:., _global(t.caller, first(args)), _followed(t, last(args)))
    elseif head === :call
        return _followed_call(t, first(args), args[2:end])
    elseif head === :kw
        return Expr(:kw, first(args), _followed(t, last(args)))
    elseif head === :macrocall
        return Expr(:macrocall, args[1:end-1]..., _followed(t, last(args)))
    end
    Expr(head, Any[_followed(t, a) for a in args]...)
end
# What a call computes for an argument, as the `n` of `pick(x, length(x))`, is a value of the run for the update, and no
# condition on `n` is decided by the example.
_in_condition(t::_HeldText) = _HeldText(t.scope, t.caller, Dict{Symbol,Any}(n => _of_the_run(v) for (n, v) in t.names), t.within,
    t.active, t.closed, t.held)
Base.@nospecializeinfer function _of_the_run(@nospecialize(x))
    x isa Expr || return x
    # The entries of a written-out named tuple, each by itself.
    x.head in (:tuple, :parameters) && return Expr(x.head, Any[_of_the_run(a) for a in x.args]...)
    x.head === :kw ? Expr(:kw, first(x.args), _of_the_run(last(x.args))) : Expr(:kr_run, x)
end
function _followed_name(t::_HeldText, n::Symbol)
    haskey(t.names, n) && return t.names[n]
    n in (:end, :begin) && return _SOME_INDEX
    n === Symbol(":") && return Colon()
    n in _KERNEL_CONSTANTS && return getfield(Base, n)
    s = t.scope
    of = t.closed ? n : haskey(s.arguments, n) ? s.arguments[n] : _kernel_named(s, n)
    !t.closed && of isa Symbol && of !== :self && _kernel_is_function(s, of) && return QuoteNode(getfield(s.bindings, of))
    is_outside = t.closed || (of === n && !_declared(s.source, n) && !haskey(s.source.types, n) && n ∉ s.source.build.assigned)
    # A name of the block goes before one of the module.
    held = is_outside ? get(t.held, n, _not_built) : _not_built
    held === _not_built || return held isa Union{Function,Type} ? QuoteNode(held) : _HeldPlace(n, ())
    if is_outside && isdefined(t.caller, n)
        value = getglobal(t.caller, n)
        # An array that the module names is one that the text names.
        return value isa Union{AbstractArray,Tuple,NamedTuple} ? _HeldPlace(n, _Built(value)) : GlobalRef(t.caller, n)
    end
    _HeldPlace(isnothing(t.within) ? n : Expr(:., t.within, QuoteNode(n)), of)
end
# The names of the fields of the named tuple `x`, or nothing where the build does not know them.
Base.@nospecializeinfer function _known_fields(t::_HeldText, @nospecialize(x))
    if Meta.isexpr(x, :tuple, 1) && Meta.isexpr(only(x.args), :parameters)
        found = Symbol[]
        for a in only(x.args).args
            names = Meta.isexpr(a, :kw) ? (first(a.args),) : Meta.isexpr(a, :...) ? _known_fields(t, only(a.args)) : nothing
            isnothing(names) && return nothing
            append!(found, names)
        end
        return found
    end
    x isa _HeldPlace || return nothing
    of = x.of
    of isa NamedTuple && return collect(Symbol, keys(of))
    of isa _Built && return of.value isa NamedTuple ? collect(Symbol, keys(of.value)) : nothing
    T = of isa Symbol && of !== :self || of isa _Part ? _whole_type(t.scope.source, of) : nothing
    isnothing(T) ? nothing : collect(Symbol, fieldnames(T))
end
Base.@nospecializeinfer function _followed_field(t::_HeldText, @nospecialize(x), field::Symbol)
    if Meta.isexpr(x, :tuple) && length(x.args) == 1 && Meta.isexpr(only(x.args), :parameters)
        # The last entry that gives the field counts, and that can be one of the fields of `r...`.
        for a in reverse(only(x.args).args)
            Meta.isexpr(a, :kw) && first(a.args) === field && return last(a.args)
            Meta.isexpr(a, :...) || continue
            names = _known_fields(t, only(a.args))
            isnothing(names) && break
            field in names && return _followed_field(t, only(a.args), field)
        end
    end
    x isa _HeldPlace || return Expr(:., x, QuoteNode(field))
    s, of = t.scope, x.of
    part = of === :self ? _kernel_named(s, field) : of isa _KernelWhole ? _kernel_named(of.scope, field) :
        of isa NamedTuple ? _held_fixed(s.source, _record_get(of, field, ())) :
        of isa Union{Symbol,_Part} ? _kernel_peek(s, of, field) :
        of isa _Built && of.value isa NamedTuple && isdefined(of.value, field) ? _Built(getfield(of.value, field)) : ()
    _HeldPlace(Expr(:., x.said, QuoteNode(field)), part)
end
_global(caller, f) = f isa Symbol ? GlobalRef(caller, f) : f isa Function ? GlobalRef(parentmodule(f), nameof(f)) :
    Meta.isexpr(f, :., 2) && _kr_module(first(f.args), caller) isa Module ? GlobalRef(_kr_module(first(f.args), caller), _called_name(f)) : f

function _followed_call(t::_HeldText, f, args)
    given, keywords = Any[], Pair{Symbol,Any}[]
    for a in args, b in (Meta.isexpr(a, :parameters) ? a.args : (a,))
        Meta.isexpr(b, :kw) ? push!(keywords, first(b.args) => _followed(t, last(b.args))) : push!(given, _followed(t, b))
    end
    all_given() = Expr(:kr_of, _each_given(given)..., last.(keywords)...)
    # Which argument of a function takes which entry of `a...` is not known.
    open = any(a -> Meta.isexpr(a, :...), given)
    returned(s, actual, @nospecialize(found), given=given, t=t) =
        open ? all_given() : _followed_value(t, s, actual, found, given, keywords)
    s, name = t.scope, f isa Symbol ? f : nothing
    named = findfirst(a -> !Meta.isexpr(a, (:parameters, :kw)), args)
    if !isnothing(name) && haskey(t.names, name)
        # An argument that is called: the function that the call of the update gave.
        found = t.names[name]
        found = found isa GlobalRef ? getglobal(found.mod, found.name) : found isa QuoteNode ? found.value : nothing
        return returned(s, nothing, found)
    elseif !isnothing(name) && !t.closed
        # The update of a state that this one holds, which is called on it.
        receiver = isempty(given) ? nothing : first(given)
        member = !(receiver isa _HeldPlace) ? nothing : args[named] isa Symbol && !haskey(t.names, args[named]) ?
            _kernel_member(s, args[named]) : _kernel_member(s, _kernel_receiver(receiver.of))
        if !isnothing(member) && isdefined(getfield(member.state, :methods), name)
            inner = _HeldText(member.scope, t.caller, t.names, receiver.said, t.active, false, t.held)
            return returned(member.scope, nothing, getfield(getfield(member.state, :methods), name), given[2:end], inner)
        end
        isdefined(s.methods, name) && !haskey(s.arguments, name) &&
            return returned(s, nothing, getfield(s.methods, name))
        actual = _kernel_called(s, name)
        isnothing(actual) || return returned(s, actual, getfield(s.bindings, actual))
        name === :next && return all_given()
        held = get(t.held, name, _not_built)
        held === _not_built || return returned(s, nothing, held === _unknown_layout ? nothing : held)
    end
    if _makes_values(f, t.caller)
        name in _DRAW_FUNCTIONS && !isempty(given) && first(given) isa _HeldPlace &&
            return Expr(:kr_new, open ? Any : _draw_type(given))
        name isa Symbol && _kr_undotted(name) !== name &&
            return Expr(:., GlobalRef(t.caller, _kr_undotted(name)), Expr(:tuple, given...))
        return Expr(:call, _global(t.caller, f), given..., (Expr(:kw, k, v) for (k, v) in keywords)...)
    end
    returned(s, nothing, _function_named(f, t.caller))
end
# One number, `rand(rng, Bool)`, `rand(rng, 1:n)`, or an array with `rand(rng, n)`.
function _draw_type(given)
    of = last(given)
    length(given) == 1 ? Float64 : of isa GlobalRef && isdefined(of.mod, of.name) && getglobal(of.mod, of.name) isa Type ? Bool :
        Meta.isexpr(of, :call) && _called_name(first(of.args)) === :(:) ? Int : Vector{Float64}
end

# The value of a call of `found` in the scope `s`: what a method or a kernel says of it, or the call itself. `actual` is
# the name that `bindings` has for it.
Base.@nospecializeinfer function _followed_value(t::_HeldText, s, actual, @nospecialize(found), given::Vector{Any},
        keywords::Vector{Pair{Symbol,Any}})
    isnothing(actual) || found isa _KernelRoutine || found isa _KernelLayer || (found = _sampler_binding(actual, found))
    found isa _KernelRoutine && return _followed_update(t, s, found, given, keywords)
    layouts = s.source.layouts
    hint = isnothing(actual) || isnothing(layouts) || !haskey(layouts.values, actual) ? nothing : typeof(layouts.values[actual])
    found isa ReactiveKernels.KernelSpec && (found = _sampler_binding(:kernel, found))
    if found isa PureKernel && getfield(found, :spec) isa ReactiveKernels.KernelSpec && isempty(keywords)
        return _followed_kernel(t, getfield(found, :spec), getfield(found, :have), getfield(found, :want), given)
    end
    # Its results are stacked, one for each entry, in an array of their own.
    found isa MappedKernel && return Expr(:kr_new, Any)
    found isa BlackBoxKernel && (found = getfield(getfield(found, :native), :callable))
    found isa Function && _makes_values(found, t.caller) || return _HeldCall(found, hint, given, keywords)
    # A function of Julia's under a name of `bindings`, or given to an update.
    Expr(:call, _global(t.caller, found), given..., (Expr(:kw, k, v) for (k, v) in keywords)...)
end
Base.@nospecializeinfer function _followed_update(t::_HeldText, s, @nospecialize(f::_KernelRoutine), given, keywords)
    values = f.values
    (isnothing(values) || isempty(values.returns) || length(given) > length(f.positional) || any(r -> r === f, t.active)) &&
        return Expr(:kr_of, given..., last.(keywords)...)
    names = Dict{Symbol,Any}(zip(f.positional, given))
    foreach(((k, v),) -> names[k] = v, keywords)
    # The names of the text around the call are none of the update's.
    held = isnothing(values.place) ? Dict{Symbol,Any}() : values.place().held
    inner = _HeldText(_kernel_subscope(s, Dict{Symbol,Any}(), nothing), values.caller, names, t.within, Any[t.active; f], false, held)
    for (n, x) in values.defaults
        haskey(names, n) || (names[n] = _followed(inner, x))
    end
    for n in (f.positional..., f.keywords...)
        get!(names, n, Expr(:kr_of))
    end
    returns = Any[_followed(inner, x) for x in values.returns]
    length(returns) == 1 ? only(returns) : Expr(:tuple, returns...)
end
# The results of a kernel by its equations, for what its inputs are given.
Base.@nospecializeinfer function _followed_kernel(t::_HeldText, @nospecialize(spec), @nospecialize(have), @nospecialize(want), given)
    length(have) == length(given) || return Expr(:kr_of, given...)
    names = want isa Symbol ? Symbol[want] : Symbol[want...]
    ports = getfield(spec, :ports)
    all(n -> haskey(ports, n), names) || return Expr(:kr_of, given...)
    plan = ReactiveKernels.plan(spec; have=Tuple(have), want=Tuple(names))
    id(v) = _field_id(spec, v)
    values = Dict{Any,Any}(id(ports[n]) => a for (n, a) in zip(have, given))
    for r in plan.recipes
        inputs = Any[get(values, id(v), Expr(:kr_of)) for v in r.inputs]
        value = Expr(:kr_of, inputs...)
        if r.source isa Union{Symbol,Expr,Number} && !_is_portcall(r)
            caller = _recipe_module(r)
            text = _as_followed(_value_in!(_TextValues(caller, n -> true, Any[]), r.source))
            read = Dict{Symbol,Any}(zip(_recipe_parameters(r), inputs))
            value = _followed(_HeldText(t.scope, caller, read, t.within, t.active, true, Dict{Symbol,Any}()), text)
        end
        for (i, v) in enumerate(r.outputs)
            get(plan.producer, id(v), nothing) === r && (values[id(v)] = length(r.outputs) == 1 ? value : Expr(:ref, value, i))
        end
    end
    results = Any[get(values, id(ports[n]), Expr(:kr_of, given...)) for n in names]
    want isa Symbol ? only(results) : want isa NamedTuple ?
        Expr(:tuple, Expr(:parameters, (Expr(:kw, k, v) for (k, v) in zip(keys(want), results))...)) : Expr(:tuple, results...)
end

# What the build knows of a condition with its names put in, or `_not_built` (`_kr_static`). The sizes that it compares are
# noted where the build decides a branch by them, and nothing is decided here. A condition that is asked when the method
# runs (`:kr_run`) has no such note, and other sizes and types can come than those of the example: of these only the
# values that the build fixes are known.
Base.@nospecializeinfer function _decided(s, @nospecialize(c))
    reading = s.source.build.reading
    noted = length(reading)
    known = _known_condition(s, c)
    resize!(reading, noted)
    known
end
Base.@nospecializeinfer function _known_condition(s, @nospecialize(c), runs::Bool=false)
    place(@nospecialize(of)) = !runs || of isa Union{_Built,NamedTuple} ? of : of isa Symbol ? _fixed_part(s, of) : ()
    c isa Union{Bool,Integer,Nothing} && return c
    c isa _HeldPlace && return _kernel_static(s, place(c.of))
    c isa Expr || return _not_built
    args = c.args
    c.head === :kr_run && return _known_condition(s, only(args), true)
    if c.head in (:if, :elseif) && length(args) == 3
        yes, no = _known_condition(s, args[2], runs), _known_condition(s, args[3], runs)
        return yes === no ? yes : _not_built
    end
    c.head === :call || return _not_built
    f, given = _called_name(first(args)), args[2:end]
    of(a) = a isa _HeldPlace ? place(a.of) : ()
    f === :! && length(given) == 1 && return _static_not(_known_condition(s, only(given), runs))
    f === :isnothing && length(given) == 1 && return isnothing(only(given)) ? true : _static_isnothing(s, of(only(given)))
    f === :isa && length(given) == 2 && last(given) isa GlobalRef &&
        return _static_isa(s, of(first(given)), getglobal(last(given).mod, last(given).name))
    f === :length && length(given) == 1 && return _static_size(s, of(only(given)), 0)
    f === :size && length(given) == 2 && last(given) isa Int && return _static_size(s, of(first(given)), last(given))
    f in _SIZE_COMPARISONS && length(given) == 2 &&
        return _static_compare(s, getfield(Base, f), _known_condition(s, first(given), runs), _known_condition(s, last(given), runs))
    _not_built
end
# The value that `constants` gives the quantity `n`, or `()`.
_fixed_part(s, n::Symbol) = (value = _constant_value(s, n); value === _not_built ? () : _Built(value))

# ---- The types ------------------------------------------------------------

# The type of a followed value, as far as Julia infers it from the types of what it is made of. No author's function runs.
Base.@nospecializeinfer function _type_held(ctx, @nospecialize(x))
    type(@nospecialize(a)) = _type_held(ctx, a)
    x isa _HeldPlace && return _place_type(ctx, x.of)
    x isa _HeldCall && return !isnothing(x.hint) ? x.hint : isnothing(x.f) ? Any : _inferred_call(ctx, x.f, x.args, x.keywords)
    x isa GlobalRef && return isdefined(x.mod, x.name) ? Core.Typeof(getglobal(x.mod, x.name)) : Any
    x isa QuoteNode && return Core.Typeof(x.value)
    x isa Symbol && return Any
    x isa Expr || return Core.Typeof(x)
    head, args = x.head, x.args
    if head === :kr_new
        return only(args)
    elseif head === :kr_gives
        return Function
    elseif head in (:if, :elseif) && length(args) == 3
        return Union{type(args[2]),type(args[3])}
    elseif head === :tuple && length(args) == 1 && Meta.isexpr(only(args), :parameters)
        entries = only(args).args
        all(a -> Meta.isexpr(a, :kw), entries) || return Any
        return NamedTuple{Tuple(Symbol[first(a.args) for a in entries]),Tuple{Any[type(last(a.args)) for a in entries]...}}
    elseif head === :tuple
        return any(a -> Meta.isexpr(a, (:parameters, :...)), args) ? Any : Tuple{Any[type(a) for a in args]...}
    elseif head === :ref
        base = type(first(args))
        base <: Union{Tuple,NamedTuple} && length(args) == 2 && last(args) isa Int && isconcretetype(base) &&
            return last(args) in 1:fieldcount(base) ? fieldtype(base, last(args)) : Any
        # One entry of `zip(x, w)`, which has no index.
        last(args) == _SOME_INDEX && base !== Any && !(base <: Union{AbstractArray,Tuple,NamedTuple}) &&
            Base.IteratorEltype(base) isa Base.HasEltype && return eltype(base)
        return _inferred(getindex, Any[base; Any[type(a) for a in args[2:end]]])
    elseif head === :. && last(args) isa QuoteNode
        base, field = type(first(args)), last(args).value
        return isconcretetype(base) && field isa Symbol && hasfield(base, field) ? fieldtype(base, field) : Any
    elseif head === :.
        return _inferred(broadcast, Any[type(first(args)); Any[type(a) for a in last(args).args]])
    elseif head === :vect
        return _inferred(Base.vect, Any[type(a) for a in args])
    elseif head === Symbol("'")
        return _inferred(adjoint, Any[type(only(args))])
    elseif head === :call && first(args) isa GlobalRef && isdefined(first(args).mod, first(args).name)
        f = getglobal(first(args).mod, first(args).name)
        f isa Union{Function,Type} || return Any
        named(a) = Meta.isexpr(a, :kw)
        return _inferred_call(ctx, f, filter(!named, args[2:end]), Pair{Symbol,Any}[Pair{Symbol,Any}(a.args...) for a in args if named(a)])
    end
    Any
end
Base.@nospecializeinfer function _inferred_call(ctx, @nospecialize(f), args, keywords)
    any(a -> Meta.isexpr(a, (:..., :parameters)), args) && return Any
    types = Any[_type_held(ctx, a) for a in args]
    isempty(keywords) && return _inferred(f, types)
    names = NamedTuple{Tuple(Symbol[k for (k, _) in keywords]),Tuple{Any[_type_held(ctx, v) for (_, v) in keywords]...}}
    _inferred(Core.kwcall, Any[names, Core.Typeof(f), types...])
end
# `Union{}` is the type of a call that Julia finds no method for. Then nothing is known.
Base.@nospecializeinfer function _inferred(@nospecialize(f), types)
    T = Base.promote_op(f, types...)
    T === Union{} ? Any : T
end
Base.@nospecializeinfer function _place_type(ctx, @nospecialize(of))
    isnothing(of) && return Nothing
    if of isa Symbol
        layouts = ctx.layouts
        !isnothing(layouts) && haskey(layouts.values, of) && return typeof(layouts.values[of])
        T = get(ctx.types, of, Any)
        return T isa Type ? T : Any
    elseif of isa _Part
        return of.type
    elseif of isa _Built
        return Core.Typeof(of.value)
    elseif of isa Union{Tuple,NamedTuple} && of !== ()
        types = Tuple{Any[_place_type(ctx, getfield(of, i)) for i in 1:nfields(of)]...}
        return of isa Tuple ? types : NamedTuple{fieldnames(typeof(of)),types}
    end
    Any
end
# Whether no value of the type `T` holds an array: a number, a tuple of numbers, a name, a function without data.
Base.@nospecializeinfer function _holds_no_array(@nospecialize(T))
    T === Union{} && return false
    T isa Union && return _holds_no_array(T.a) && _holds_no_array(T.b)
    T <: Union{Number,Symbol,AbstractString,Type,Module} && return true
    isconcretetype(T) || return false
    isbitstype(T) || (T <: Union{Tuple,NamedTuple} && all(i -> _holds_no_array(fieldtype(T, i)), 1:fieldcount(T)))
end

# Whether a value of the type `A` can be one of the type `T`, a tuple or a named tuple, or have it as a part. `around` are the
# types whose part `A` is.
Base.@nospecializeinfer function _can_have(@nospecialize(A), @nospecialize(T), around::Tuple=())
    (A === Union{} || A in around) && return false
    A isa Union && return _can_have(A.a, T, around) || _can_have(A.b, T, around)
    typeintersect(A, T) === Union{} || return true
    A <: AbstractArray && return _can_have(eltype(A), T, (around..., A))
    A <: Union{Number,Symbol,AbstractString,Function,Type,Module} && return false
    isconcretetype(A) || return true
    any(i -> _can_have(fieldtype(A, i), T, (around..., A)), 1:fieldcount(A))
end

# The places of the text (`_HeldPlace`) that the followed value `x` can be or hold, where `can(T)` says of a type whether a
# value of it can: be or hold an array, or a certain named tuple. A function that is not Julia's own hands on all that it was
# given and that its value can be. Without `own` its value is a new one.
Base.@nospecializeinfer function _given_places!(places::Vector{Any}, ctx, @nospecialize(x), @nospecialize(can), own::Bool=true)
    again(@nospecialize(a)) = _given_places!(places, ctx, a, can, own)
    if !own
        x isa _HeldCall && return places
        # `map(a -> 2 .* a, z)` calls a function of the text's own on each entry (`_applied`), and its text says what it gives.
        if Meta.isexpr(x, :kr_of) && !isempty(x.args) && Meta.isexpr(first(x.args), :->)
            body = _text_applied(x.args...)
            return isnothing(body) ? places : again(body)
        end
    end
    Meta.isexpr(x, :kr_gives) && return again(first(x.args))
    # `[w...]` holds the entries of `w`, and not `w`.
    Meta.isexpr(x, :..., 1) && return again(Expr(:ref, only(x.args), _SOME_INDEX))
    x isa Union{_HeldPlace,_HeldCall,Expr} && can(_type_held(ctx, x)) || return places
    _goes_by_type(x) && return _makes_by_type(ctx, x) ? places : again(last(x.args))
    # Julia compares no array with a number.
    Meta.isexpr(x, :call) && _called_name(first(x.args)) in _HANDS_ON_LARGEST &&
        any(a -> _type_held(ctx, a) <: Number, x.args[2:end]) && return places
    if x isa _HeldPlace
        any(p -> p.said == x.said, places) || push!(places, x)
    elseif x isa _HeldCall
        foreach(again, x.args)
        foreach(p -> again(last(p)), x.keywords)
    elseif !(x.head === :ref && _takes_entries(ctx, x))
        parts = _parts_of(x, Base)
        foreach(again, isempty(parts) ? _entry_parts(ctx, x, can) : parts)
    end
    places
end
# Whether `x`, a value that the build follows, is a call of `_HANDS_ON_BY_TYPE`, and whether that makes a new array of the array
# that it is given. `permutedims` does of a matrix, and that of a vector is the vector, as one row. `conj` does of complex
# numbers. The others give an `Array` back where it has the type already, and make a new one of another type and of a view.
# Of any other array, as of a `Diagonal`, the value can hold a part.
function _goes_by_type(@nospecialize(x))
    Meta.isexpr(x, :call) && (name = _julias_name(first(x.args), Base)) in _HANDS_ON_BY_TYPE &&
        length(x.args) == (name in _HANDS_ON_LAST ? 3 : 2) && !any(_is_keyword, x.args[2:end])
end
Base.@nospecializeinfer function _makes_by_type(ctx, x::Expr)
    name, A = _julias_name(first(x.args), Base), _type_held(ctx, last(x.args))
    A <: Union{Array,SubArray} && A !== Union{} || return false
    # The new array of `permutedims([x w])` with arrays for its entries has the same ones.
    _type_has_arrays(A) && return false
    name === :permutedims && return A <: AbstractMatrix
    name === :conj && A <: AbstractArray{<:Complex} && return true
    made = _type_held(ctx, x)
    made <: Array && typeintersect(A, made) === Union{}
end
# The text of the function `f`, as `a -> 2 .* a`, with what it is `given` in the place of its arguments, or `nothing` where these
# are more than names.
function _text_applied(f::Expr, given...)
    names = Meta.isexpr(first(f.args), :tuple) ? first(f.args).args : Any[first(f.args)]
    length(names) == length(given) && all(n -> n isa Union{Symbol,GlobalRef}, names) || return nothing
    within(@nospecialize(x)) = x isa Expr ? Expr(x.head, Any[within(a) for a in x.args]...) :
        (at = x isa Union{Symbol,GlobalRef} ? findfirst(==(x), names) : nothing; isnothing(at) ? x : given[at])
    within(last(f.args))
end
# What the value of `x`, a call of a function of Julia's own, can hold of what it is given (`_can_hold_entries`): the
# arguments with an entry that can be such a value, and the value of a function that is called on the entries. A sum, and a
# `reduce` by a function that makes a new value, is an entry itself only where there is one alone.
Base.@nospecializeinfer function _entry_parts(ctx, x::Expr, @nospecialize(can))
    dotted = _is_dotted_call(x)
    dotted || Meta.isexpr(x, :call) || return Any[]
    f, all_given = first(x.args), _given_in(x)
    given, start = filter(!_is_keyword, all_given), _keyword(all_given, :init)
    entries(values) = Any[Expr(:ref, a, _SOME_INDEX) for a in values]
    if any(a -> Meta.isexpr(a, :...), given)
        called(way) = dotted ? Expr(:., f, Expr(:tuple, way...)) : Expr(:call, f, way..., filter(_is_keyword, all_given)...)
        return Any[called(way) for way in _ways_given(ctx, given)]
    end
    dotted && return Any[_applied(f, entries(given))]
    name, n = _called_name(f), length(given)
    _is_new(name, given) && return Any[]
    # Julia has `+D` and `*(A)` as `D` and `A` themselves, but for `+x` of an `Array`.
    n == 1 && name in (:+, :*) && return name === :+ && _type_held(ctx, only(given)) <: Array ? Any[] : given
    # The way out that a refusal names, `copy(mine(x))`, is built whatever the type of `mine(x)`.
    known(a) = name !== :copy || _type_held(ctx, a) !== Any
    holding(values) = Any[a for a in values if Meta.isexpr(a, :kr_gives) || (_has_entry(ctx, a, can) && known(a))]
    if n > 1 && name in (:map, :broadcast, :maximum, :minimum, :extrema)
        return Any[_applied(first(given), entries(given[2:end])); start]
    elseif name in (:sum, :prod) || (n > 1 && name in _REDUCING)
        op, each = name in (:sum, :prod) ? (nothing, n > 1 ? _applied(first(given), entries(given[2:end])) : nothing) :
            name in _MAP_REDUCING ? (given[2], _applied(first(given), entries(given[3:end]))) : (first(given), nothing)
        one = isnothing(each) ? Expr(:ref, last(given), _SOME_INDEX) : each
        joined = isnothing(op) ? Any[] : Any[_applied(op, Any[one, one])]
        return Any[joined; start; _has_several(ctx, last(given)) ? Any[] : Any[one]]
    end
    Any[holding(name === :filter ? given[end:end] : given); start]
end
# The arguments `given` without the `...` of `f(a...)`: each entry of a tuple whose type is known, and otherwise once with one
# entry of it and once with two.
Base.@nospecializeinfer function _ways_given(ctx, given)
    ways = Any[Any[]]
    for a in given
        if Meta.isexpr(a, :...)
            v, T = only(a.args), _type_held(ctx, only(a.args))
            known = T <: Union{Tuple,NamedTuple} && isconcretetype(T)
            each = known ? Any[Any[Expr(:ref, v, i) for i in 1:fieldcount(T)]] :
                Any[Any[Expr(:ref, v, _SOME_INDEX) for _ in 1:n] for n in 1:2]
            ways = Any[Any[w; e] for w in ways for e in each]
        else
            foreach(w -> push!(w, a), ways)
        end
    end
    ways
end
# The value of the function `f`, which a call is given, for the arguments `given`.
Base.@nospecializeinfer function _applied(@nospecialize(f), given)
    Meta.isexpr(f, :kr_gives) && return first(f.args)
    found = f isa GlobalRef && isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : f isa QuoteNode ? f.value : f
    found isa Union{Function,Type} || return Expr(:kr_of, (found isa Expr ? (found,) : ())..., given...)
    _makes_values(found, Base) ? Expr(:call, GlobalRef(parentmodule(found), nameof(found)), given...) :
        _HeldCall(found, nothing, given, Pair{Symbol,Any}[])
end
# Whether an entry of the value of `a` can be such a value. A quantity whose type is not known is taken for one of numbers.
Base.@nospecializeinfer function _has_entry(ctx, @nospecialize(a), @nospecialize(can))
    a isa Union{_HeldPlace,_HeldCall,Expr} || return false
    T = _type_held(ctx, a)
    T === Any ? !(a isa _HeldPlace) : _type_has_entry(T, can)
end
Base.@nospecializeinfer function _type_has_entry(@nospecialize(T), @nospecialize(can))
    T isa Union && return _type_has_entry(T.a, can) || _type_has_entry(T.b, can)
    can(T) || return false
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && return any(can, fieldtypes(T))
    Base.IteratorEltype(T) isa Base.HasEltype ? can(eltype(T)) : true
end
Base.@nospecializeinfer function _has_several(ctx, @nospecialize(a))
    Meta.isexpr(a, :vect) && return length(a.args) > 1
    T = _type_held(ctx, a)
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && fieldcount(T) > 1
end
# Whether `x`, as `a[order]` or `a[1:2]`, is an array of its own. Several entries of a tuple of arrays, or of an array of
# arrays, are the same arrays. A name as an index is that of a field.
function _takes_entries(ctx, x)
    Meta.isexpr(first(x.args), (:tuple, :vect)) && return false
    of = _type_held(ctx, first(x.args))
    _type_has_arrays(of) && return false
    # In an array of numbers an index of no known type, as the `i` of `[w[i] for i in 1:2]`, finds a number or makes an array.
    of <: AbstractArray || any(x.args[2:end]) do i
        T = _type_held(ctx, i)
        T !== Any && !(T <: Union{Integer,Symbol})
    end
end
# Whether a value of the type `T` can have entries that hold an array. One of a type that is not known can.
Base.@nospecializeinfer function _type_has_arrays(@nospecialize(T))
    T isa Union && return _type_has_arrays(T.a) || _type_has_arrays(T.b)
    T <: Union{Tuple,NamedTuple} ? !_holds_no_array(T) : !_holds_no_array(eltype(T))
end

# ---- The answer ------------------------------------------------------------

# A question about types is answered where they are known: at the end of the build (`_resolve_layouts!`), or at once in a
# source whose names have their types from the start. `answer` refuses the statement or does nothing.
function _ask!(@nospecialize(answer), ctx)
    isnothing(ctx.layouts) ? answer() : push!(ctx.build.asked, answer)
    nothing
end
function _answer_asked!(ctx)
    asked = copy(ctx.build.asked)
    empty!(ctx.build.asked)
    for answer in asked
        answer()
    end
end
_followed_here(s, text::_TextPlace, value) =
    _followed(_HeldText(s, text.author, Dict{Symbol,Any}(), nothing, Any[], false, text.held), value)

# The statement `said` writes into its part `part`, which has the value `value` (`_ask_given`). It is refused where that can
# hold an array which the text names.
Base.@nospecializeinfer function _kernel_asks_given(s, text::_TextPlace, @nospecialize(value), @nospecialize(part), @nospecialize(said),
        line::LineNumberNode)
    ctx, f, x = s.source, _kernel_update(s), _followed_here(s, text, value)
    _ask!(ctx) do
        places, T = _given_places!(Any[], ctx, x, A -> !_holds_no_array(A)), _type_held(ctx, x)
        isempty(places) && return
        several = T <: Union{Tuple,NamedTuple} || (T <: AbstractArray && !_holds_no_array(eltype(T)))
        # One column of a matrix is not the matrix, and an array of a named tuple is not the named tuple.
        whole = all(p -> (other = _place_type(ctx, p.of); T === Any || other === Any || other <: T), places)
        # `copy` takes an array of numbers. A tuple or an array of arrays has the same arrays after it.
        relation = several ? "can hold" : whole ? "can be" : "can share memory with"
        if _goes_by_type(x) && (T === Any || _type_held(ctx, last(x.args)) === Any)
            relation = "has an unknown input or result type and " * relation
        end
        _refuse_write(isnothing(f) ? nothing : f.name, Any[p.said for p in places], said, part, line;
            is=relation, copied=several ? :deepcopy : :copy)
    end
end
# The update `called` writes `part`, which it is told as the value `given` of its own: a copy of one of `places`, or with
# `value`, the text of a call, what the call returned. If that is a named tuple, nothing reads the write after the call. So
# the statement is refused where the named tuple can be one of the text. A number or an array is told in a copy. With `way`,
# as `(:inner,)`, that is asked of `value.inner`, where the update writes a field of it.
Base.@nospecializeinfer function _kernel_tells_field(s, text::_TextPlace, @nospecialize(given), places, called::Symbol,
        @nospecialize(part), @nospecialize(value), line::LineNumberNode, way::Tuple=())
    ctx, f, returned = s.source, _kernel_update(s), !isnothing(value)
    x = returned ? _followed_here(s, text, _part_said(value, way)) : nothing
    # A named tuple that a method writes out is new.
    new(@nospecialize(a)) = Meta.isexpr(a, :tuple) || (Meta.isexpr(a, (:if, :elseif), 3) && new(a.args[2]) && new(a.args[3]))
    new(x) && return nothing
    _ask!(ctx) do
        T = foldl(_part_type, way; init=_place_type(ctx, given))
        T === Any && returned && (T = _type_held(ctx, x))
        T = typeintersect(T, Union{Tuple,NamedTuple})
        T === Union{} && return
        found = returned ? _given_places!(Any[], ctx, x, A -> _can_have(A, T)) : places
        isempty(found) && return
        # What the author can have meant.
        meant = returned ? Any[p.said for p in found if _place_type(ctx, p.of) === T] : places
        _refuse_told(isnothing(f) ? nothing : f.name, called, part, meant, line; returned, way)
    end
end
