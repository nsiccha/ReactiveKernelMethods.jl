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
struct _TextValues
    caller::Module
    owns::Any                    # whether a name that the text assigns is its own, and no field of a state
    names::Dict{Symbol,Any}      # what each name of its own has here
    returned::Vector{Any}        # the value of each `return`, in the conditions on the way there
    path::Vector{Any}            # the conditions around the statement that is read, each with whether it holds
    taken::Vector{Pair{Symbol,Any}}  # every value that a name was given
    visit::Any                   # is told each call and each read of an entry or a field, with its value
    decided::Union{Nothing,Vector{Any}}  # the choices that the build can decide, or nothing in the statements of a method
    reading::Vector{Any}         # the functions of the text whose call is being read
end
_TextValues(caller, owns, decided, names=Dict{Symbol,Any}(), visit=(x, value) -> nothing, reading=Any[]) =
    _TextValues(caller, owns, names, Any[], Any[], Pair{Symbol,Any}[], visit, decided, reading)
# The same reading in `x`, which stands for a value in a statement, or for its condition.
_as_value(t::_TextValues, x, condition=false) = isnothing(t.decided) ?
    _TextValues(t.caller, t.owns, t.names, t.returned, t.path, t.taken, t.visit, _choices(x, condition), t.reading) : t
# The function `arguments -> body` of a text. It is read at each call of it, with the arguments of the call, and with the
# names of the text `around` it as they are there.
struct _WrittenFunction
    text::Expr
    around::_TextValues
end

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
    elseif head === :(=) && !isnothing(_named_function(x))
        name, text = _named_function(x)
        _takes_value!(t, name, right(text))
        return nothing
    elseif head in (:(=), :.=) || haskey(_kr_updates, head)
        given, target = right(last(args)), first(args)
        # `mine(x)[1] = b` writes into what the call returns, and so does `mine(x) .= b`.
        for a in _targets(target)
            Meta.isexpr(a, (:ref, :.)) ? foreach(right, a.args) : Meta.isexpr(a, :call) && right(a)
        end
        # `a .= b` and `a .+= b` write numbers into the array that `a` is.
        (head === :.= || startswith(String(head), ".")) && return nothing
        head === :(=) || (given = Expr(:call, _kr_updates[head], target isa Symbol ? value(target) : target, given))
        _takes_value!(t, target, given)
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
    elseif head === :do
        f, given... = first(args).args
        return _value_of_call!(t, x, f, Any[last(args); given])
    elseif head === :call
        name = _julias_name(first(args), t.caller)
        called = name === :|> && length(args) == 3 ? args[[3, 2]] :
            name === :invokelatest && length(args) > 1 ? args[2:end] : args
        return _value_of_call!(t, x, first(called), called[2:end])
    elseif head === :->
        return Expr(:kr_gives, _value_of_function(t, x, nothing), _WrittenFunction(x, t))
    elseif head === :function
        name, text = something(_named_function(x), (nothing, x))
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
        t.visit(x, found)
        return found
    end
    if head === :. && !Meta.isexpr(last(args), :tuple)
        found = Expr(:., value(first(args)), last(args))
    elseif head === :.
        found = Expr(:., first(args), value(last(args)))       # `f.(a, b)`
    else
        found = Expr(head, Any[value(a) for a in args]...)
    end
    head in (:ref, :.) && t.visit(x, found)
    found
end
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
# Each of the arguments `given`, with an entry of `a` for `a...`.
_each_given(given) = Any[Meta.isexpr(a, :...) ? Expr(:ref, only(a.args), _SOME_INDEX) : a for a in given]
_any_of(values) = isempty(values) ? Expr(:kr_of) : _one_of(values)

# The value of `x`, the call of `f` with the arguments `args`.
function _value_of_call!(t::_TextValues, x, f, args)
    own(n) = n isa Symbol && get(t.names, n, n) !== n
    is_name(f) = !(f isa Expr) || _is_dotted_name(f) || f.head in (:curly, :$)
    called = own(f) || own(_kr_root(f)) || !is_name(f) ? _value_in!(t, f) : f
    # A function that stands in the call of another is read with what that one gives it, and not by itself.
    given = Any[is_name(called) && Meta.isexpr(a, :->) ? Expr(:kr_gives, nothing, _WrittenFunction(a, t)) : _value_in!(t, a)
        for a in args]
    # `f((a, b)...)` is `f(a, b)`.
    written(a) = Meta.isexpr(a, :...) && Meta.isexpr(only(a.args), :tuple) &&
        !any(b -> Meta.isexpr(b, (:parameters, :...)), only(a.args).args)
    given = Any[b for a in given for b in (written(a) ? only(a.args).args : (a,))]
    returned(f) = Meta.isexpr(f, :kr_gives, 2) ? _value_of_written(last(f.args), given) :
        Meta.isexpr(f, :if, 3) ? Expr(:if, first(f.args), returned(f.args[2]), returned(f.args[3])) :
        is_name(f) ? Expr(:call, f, _with_functions(t, f, given)...) :
        # Nothing is known of the function but what it can hold.
        Expr(:kr_of, f, _each_given(given)...)
    found = returned(called)
    t.visit(x, found)
    found
end
function _value_of_written(f::_WrittenFunction, given)
    reading = f.around.reading
    # Where a function calls itself, it is read once more, for arguments of which nothing is known.
    around = count(x -> x === f.text, reading)
    closed = around > 0 || length(reading) > 8
    push!(reading, f.text)
    found = around > 1 ? nothing : _value_of_function(f.around, f.text, closed ? nothing : given)
    pop!(reading)
    closed ? Expr(:kr_of, found, (given isa Vector ? _each_given(given) : Any[given])...) : found
end
# The arguments `given` of a call of `f`, with the value of each function among them that the text writes out. A function of
# Julia's own calls it on the entries of the others, as in `sum(c -> f(c), eachcol(A))`, and any other on what it likes.
function _with_functions(t::_TextValues, f, given)
    name, places = _julias_name(f, t.caller), findall(!_is_keyword, given)
    # `reduce(op, x)` and `mapreduce(f, op, x)` have functions in front, which can be names.
    front = name in _MAP_REDUCING ? 2 : name in _REDUCING ? 1 : 0
    values = Any[given[i] for (k, i) in enumerate(places) if k > front && !_is_written(given[i])]
    entries, start = Any[_entry_of(v) for v in values], _keyword(given, :init)
    others = Expr(:kr_of, _each_given(Any[given[i] for i in places if !_is_written(given[i])])...)
    read(v, takes) = Meta.isexpr(v, :if) ? Expr(:if, first(v.args), read(v.args[2], takes), read(v.args[3], takes)) :
        Expr(:kr_gives, _value_of_written(last(v.args), takes))
    returned(v) = Meta.isexpr(v, :if) ? Expr(:if, first(v.args), returned(v.args[2]), returned(v.args[3])) : first(v.args)
    # Such a function can be given again what it returned.
    again(v, takes) = read(v, _one_of(Any[takes, returned(read(v, takes))]))
    given = copy(given)
    for (k, i) in enumerate(places)
        v = given[i]
        _is_written(v) || continue
        given[i] = isnothing(name) ? read(v, others) :
            k == 1 && name in (_ENTRYWISE..., _MAP_REDUCING...) ?
                read(v, any(a -> Meta.isexpr(a, :...), values) ? _any_of(entries) : entries) :
            k == 2 && name in _MAP_REDUCING ? (one = given[first(places)];
                again(v, _any_of(Any[_is_written(one) ? returned(one) : Expr(:call, one, entries...); start]))) :
            again(v, _any_of(Any[entries; start]))
    end
    keyword(a) = Meta.isexpr(a, :parameters) ? Expr(:parameters, Any[keyword(b) for b in a.args]...) :
        Meta.isexpr(a, :kw) && _is_written(last(a.args)) ?
            Expr(:kw, first(a.args), read(last(a.args), isnothing(name) ? others : _any_of(entries))) : a
    Any[_is_keyword(a) ? keyword(a) : a for a in given]
end
const _ENTRYWISE = (:foreach, :map, :broadcast, :sum, :prod, :maximum, :minimum, :extrema, :any, :all, :count, :filter)
# One entry of what `range` runs over: a number for `1:n` and `eachindex(x)`. Nothing is known of which one it is.
_entry_of(range) = Meta.isexpr(range, :...) ? _entry_of(only(_each_given((range,)))) :
    Meta.isexpr(range, :call) && _called_name(first(range.args)) in (:(:), :eachindex, :axes) ? _SOME_INDEX :
    Expr(:ref, range, _SOME_INDEX)
const _SOME_INDEX = Expr(:kr_new, Int)
_keyword_parameters(header) = header isa Expr ?
    Any[p for ps in header.args if Meta.isexpr(ps, :parameters) for p in ps.args] : Any[]
# What the function `x`, `arguments -> body`, can return. `given` has the arguments of a call, or one value that each of them
# can be, or nothing where no call is known.
function _value_of_function(t::_TextValues, x, given)
    header, body = x.args
    # The parser reads `(v; by=w) -> body` as a block.
    if Meta.isexpr(header, :block)
        one, keywords... = filter(a -> !(a isa LineNumberNode), header.args)
        header = Expr(:tuple, Expr(:parameters, keywords...), one)
    end
    inner = _TextValues(t.caller, n -> true, Any[], copy(t.names), t.visit, t.reading)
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
    last_one = _value_in!(inner, body)
    _one_of(Any[inner.returned; last_one])
end
function _value_of_generator(t::_TextValues, x)
    term, ranges... = x.args
    x.head === :flatten && return _value_in!(t, term)
    inner = _TextValues(t.caller, n -> true, Any[], copy(t.names), t.visit, t.reading)
    for range in ranges, r in (Meta.isexpr(range, (:filter, :block)) ? Iterators.reverse(range.args) : (range,))
        Meta.isexpr(r, :(=)) && _takes_entry!(inner, r.args[1], _value_in!(inner, r.args[2]))
    end
    Expr(:generator, _value_in!(inner, term))
end
# `target` takes the entries of `range` in turn.
function _takes_entry!(t::_TextValues, target, range)
    called = Meta.isexpr(range, :call) ? _called_name(first(range.args)) : nothing
    if Meta.isexpr(target, :tuple) && called in (:enumerate, :pairs) && length(target.args) == 2 && length(range.args) == 2
        _takes_value!(t, target.args[1], _SOME_INDEX)
        _takes_value!(t, target.args[2], _entry_of(range.args[2]))
    elseif Meta.isexpr(target, :tuple) && called === :zip && length(target.args) == length(range.args) - 1
        foreach((a, r) -> _takes_value!(t, a, _entry_of(r)), target.args, range.args[2:end])
    else
        _takes_value!(t, target, _entry_of(range))
    end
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
        foreach(eachindex(target.args), target.args) do i, a
            Meta.isexpr(a, :...) ? _takes_value!(t, only(a.args), Expr(:kr_of, value)) :       # `a, rest... = value`
                _takes_value!(t, a, whole ? value.args[i] : Expr(:ref, value, i))
        end
    elseif Meta.isexpr(target, (:ref, :.))
        # A value inside one that has a name of the text's own. A part of an argument is the caller's, and stays what it is.
        name = _kr_root(target)
        name isa Symbol && get(t.names, name, name) !== name && _takes_value!(t, name, Expr(:kr_of, t.names[name], value))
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
    before, returned, taken = copy(t.names), length(t.returned), length(t.taken)
    carried = Set{Symbol}(n for n in keys(_assignments!(Dict{Symbol,Int}(), last(x.args))) if t.owns(n))
    held = Dict{Symbol,Vector{Any}}(n => haskey(before, n) ? _held_parts(before[n], t.caller) : Any[] for n in carried)
    settled, rounds = false, 0
    while !settled
        rounds += 1
        copy!(t.names, before)
        resize!(t.returned, returned)
        resize!(t.taken, taken)
        foreach(n -> t.names[n] = Expr(:kr_of, held[n]...), carried)
        if x.head === :for
            for r in (Meta.isexpr(first(x.args), :block) ? first(x.args).args : x.args[1:1])
                Meta.isexpr(r, :(=)) && _takes_entry!(t, r.args[1], _value_in!(_as_value(t, r.args[2]), r.args[2]))
            end
        else
            _value_in!(t, first(x.args))
        end
        _value_in!(t, last(x.args))
        settled = true
        for (n, value) in t.taken[taken+1:end]
            n in carried || continue
            # A part goes from name to name, one in each round. After that a new one is a read of a read, and from then on
            # a name of the text stands for all that is read of it.
            parts = rounds > length(carried) + 1 ? _held_names(value, t.caller) : _held_parts(value, t.caller)
            new = setdiff(parts, held[n])
            isempty(new) || (settled = false; append!(held[n], new))
        end
    end
    copy!(t.names, before)
    foreach(n -> t.names[n] = Expr(:kr_of, held[n]...), carried)
end
# A value in few words: a text that uses each name twice would double its value in every line.
function _shortened(value, caller)
    _is_short(value) && return value
    Meta.isexpr(value, :kr_gives, 2) && return Expr(:kr_gives, _shortened(first(value.args), caller), last(value.args))
    parts = _held_parts(value, caller)
    short = Expr(:kr_of, parts...)
    _is_short(short) ? short : Expr(:kr_of, _held_names(value, caller)...)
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
# expression (`_is_asked`). The names of `x` are those of a text in `caller`.
function _parts_of(x::Expr, caller)
    spelled = _spelled_out(x, caller, true)
    isequal(spelled, x) || return Any[spelled]
    head, args = x.head, x.args
    place = _viewed_place(x)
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
    Any[]
end
# Julia's functions whose value holds what they are given.
const _HOLDS_ALL = (:tuple, :Ref, :Some, :Pair, :zip, :enumerate, :pairs, :fill)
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
    dotted = Meta.isexpr(x, :., 2) && Meta.isexpr(last(x.args), :tuple)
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
# The same where the text writes such a tuple or array out in the call, which needs no type.
function _shows_entries(x, caller)
    _can_hold_entries(x, caller) || return false
    written(a) = a isa Expr && (a.head in (:tuple, :vect, :generator, :comprehension) || any(written, a.args))
    any(written, _given_in(x))
end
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
# What the value of `x` can hold, as far as the text tells: names, and reads and calls that the build has to ask about.
_held_parts(x, caller) = _held_parts!(Any[], x, caller)
function _held_parts!(parts, x, caller)
    if x isa Symbol || Meta.isexpr(x, :ref) || (Meta.isexpr(x, :., 2) && last(x.args) isa QuoteNode) ||
            _is_asked(x, caller) || _shows_entries(x, caller)
        # A read of what is made there holds nothing, and neither does `nothing`.
        isempty(_held_names(x, caller)) || x in parts || push!(parts, x)
    elseif x isa Expr
        foreach(a -> _held_parts!(parts, a, caller), _parts_of(x, caller))
    end
    parts
end
# The names, and the fields of names, whose array the value of `x` can be or hold. `asked(call)` has the parts of a call whose
# function is not Julia's own that its value can hold. Without an answer that is all it is given.
_held_names(x, caller, asked=call -> call.args[2:end]) = _held_names!(Any[], x, caller, asked)
function _held_names!(names, x, caller, asked)
    if _is_dotted_name(x)
        x in names || push!(names, x)
    elseif x isa Expr
        parts = _is_asked(x, caller) ? asked(x) : _parts_of(x, caller)
        isempty(parts) && _shows_entries(x, caller) && (parts = _given_in(x))
        foreach(a -> _held_names!(names, a, caller, asked), parts)
    end
    names
end

# ---- The questions of a text ----------------------------------------------

# `x` with a question in front of each statement that writes into the value of a call which the build has to ask about:
#   Expr(:kr_given, value, part, said)   `said` writes into its part `part`, which has the value `value`
# `updates` says of a name whether a call of it is one of an update (`_check_writes`), and `counting` are the names that
# count a loop.
function _ask_given(updates, caller, counting, x)
    x isa Expr || return x
    again(a) = _ask_given(updates, caller, counting, a)
    questions(value, said) = _given_questions(updates, caller, counting, value, said)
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
        _given_questions(updates, caller, counting, first(args), c, _choices(c, head in (:if, :elseif)))
    elseif head in (:&&, :||)
        _given_questions(updates, caller, counting, x, x, nothing)
    else
        questions(head in (:(=), :.=) || haskey(_kr_updates, head) ? last(args) : x, x)
    end
    statement = head in (:if, :elseif, :while, :for) ? Expr(head, first(args), Any[again(a) for a in args[2:end]]...) : x
    isempty(asked) && return statement
    head === :elseif && (statement = Expr(:if, statement.args...))
    Expr(:block, asked..., statement)
end
# `decided` has the choices of `x` that the build can decide, or nothing where `x` is a statement, as `flag && sort!(mine(x))`.
function _given_questions(updates, caller, counting, x, said, decided=_choices(x))
    x isa Expr && (_has_write(x) || any(_is_writing_name, _syntax_names!(Set{Symbol}(), x))) || return Any[]
    # Each call, and each read of an entry or a field, the innermost first.
    nodes = Pair{Any,Any}[]
    # What stands in a loop is read once for each round, and the last one has all that it can be.
    function visit(node, value)
        k = findfirst(p -> first(p) === node, nodes)
        isnothing(k) ? push!(nodes, node => value) : (nodes[k] = node => value)
    end
    text, own = _TextValues(caller, n -> true, decided, Dict{Symbol,Any}(), visit), keys(_assignments!(Dict{Symbol,Int}(), x))
    _value_in!(text, x)
    asked, parts = Any[], Any[]
    for (k, (call, its)) in enumerate(nodes)
        # The value of a function that the text writes out is what it returns, and no call.
        asked_of = Meta.isexpr(call, (:call, :do)) &&
            (Meta.isexpr(its, :call) ? _is_asked(its, caller) : !isempty(_held_names(its, caller)))
        asked_of || _can_hold_entries(its, caller) || _can_be_bound(its) || continue
        # What is written can be one entry of the value, as in `sort!(pair(x)[1])`.
        part, value = call, its
        for (node, read) in nodes[k+1:end]
            _reads_entry(node, part) && ((part, value) = (node, read))
        end
        any(p -> p === part, parts) && continue
        entry = gensym(:entry)
        reads = _spelled_out(_without_updates(updates, _replace_node(x, part, entry)), caller)
        entry in _written_names(reads, caller, (entry,), counting) || continue
        push!(parts, part)
        reached = something(_where_reached(text, own, x, part, value))
        push!(asked, Expr(:kr_given, QuoteNode(_as_followed(reached)), QuoteNode(part), QuoteNode(said)))
    end
    asked
end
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

# The value of `x`, which an update is told, if the build has to ask about a call that it can come from; or nothing.
function _asked_value(x, caller)
    value = _value_in!(_TextValues(caller, n -> true, _choices(x)), x)
    leads(a) = a isa Expr && (_is_asked(a, caller) || _shows_entries(a, caller) || a.head === :kr_of ?
        !isempty(_held_names(a, caller)) : any(leads, _parts_of(a, caller)))
    leads(value) ? _as_followed(value) : nothing
end

# The values of an update, which the build puts in for its call.
struct _ReturnedValues
    caller::Module
    returns::Vector{Any}                  # one for each value that a `return` gives
    defaults::Vector{Pair{Symbol,Any}}    # the default of each argument that has one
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
    t.active, t.closed)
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
    if isdefined(t.caller, n) && (t.closed ||
            (of === n && !_declared(s.source, n) && !haskey(s.source.types, n) && n ∉ s.source.build.assigned))
        value = getglobal(t.caller, n)
        # An array that the module names is one that the text names.
        return value isa Union{AbstractArray,Tuple,NamedTuple} ? _HeldPlace(n, _Built(value)) : GlobalRef(t.caller, n)
    end
    _HeldPlace(isnothing(t.within) ? n : Expr(:., t.within, QuoteNode(n)), of)
end
Base.@nospecializeinfer function _followed_field(t::_HeldText, @nospecialize(x), field::Symbol)
    if Meta.isexpr(x, :tuple) && length(x.args) == 1 && Meta.isexpr(only(x.args), :parameters)
        entries = only(x.args).args
        k = findlast(a -> Meta.isexpr(a, :kw) && first(a.args) === field, entries)
        isnothing(k) || return last(entries[k].args)
    end
    x isa _HeldPlace || return Expr(:., x, QuoteNode(field))
    s, of = t.scope, x.of
    part = of === :self ? _kernel_named(s, field) : of isa _KernelWhole ? _kernel_named(of.scope, field) :
        of isa NamedTuple ? _record_get(of, field, ()) : of isa Union{Symbol,_Part} ? _kernel_peek(s, of, field) :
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
            inner = _HeldText(member.scope, t.caller, t.names, receiver.said, t.active, false)
            return returned(member.scope, nothing, getfield(getfield(member.state, :methods), name), given[2:end], inner)
        end
        isdefined(s.methods, name) && !haskey(s.arguments, name) &&
            return returned(s, nothing, getfield(s.methods, name))
        actual = _kernel_called(s, name)
        isnothing(actual) || return returned(s, actual, getfield(s.bindings, actual))
        name === :next && return all_given()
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
    inner = _HeldText(_kernel_subscope(s, Dict{Symbol,Any}()), values.caller, names, t.within, Any[t.active; f], false)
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
            text = _value_in!(_TextValues(caller, n -> true, Any[]), r.source)
            read = Dict{Symbol,Any}(zip(_recipe_parameters(r), inputs))
            value = _followed(_HeldText(t.scope, caller, read, t.within, t.active, true), text)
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
    f in _STATIC_COMPARISONS && length(given) == 2 &&
        return _static_compare(s, getfield(Base, f), _known_condition(s, first(given), runs), _known_condition(s, last(given), runs))
    _not_built
end
# The value that `constants` gives the quantity `n`, or `()`.
_fixed_part(s, n::Symbol) = (value = _constant_value(s, n); value === _not_built ? () : _Built(value))

# ---- The types ------------------------------------------------------------

# The type of a followed value, as far as Julia infers it from the types of what it is made of. No author's function runs.
Base.@nospecializeinfer function _held_type(ctx, @nospecialize(x))
    type(@nospecialize(a)) = _held_type(ctx, a)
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
    types = Any[_held_type(ctx, a) for a in args]
    isempty(keywords) && return _inferred(f, types)
    names = NamedTuple{Tuple(Symbol[k for (k, _) in keywords]),Tuple{Any[_held_type(ctx, v) for (_, v) in keywords]...}}
    _inferred(Core.kwcall, Any[names; Core.Typeof(f); types])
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
# given and that its value can be.
Base.@nospecializeinfer function _given_places!(places::Vector{Any}, ctx, @nospecialize(x), @nospecialize(can))
    again(@nospecialize(a)) = _given_places!(places, ctx, a, can)
    Meta.isexpr(x, :kr_gives) && return again(first(x.args))
    x isa Union{_HeldPlace,_HeldCall,Expr} && can(_held_type(ctx, x)) || return places
    # Julia compares no array with a number.
    Meta.isexpr(x, :call) && _called_name(first(x.args)) in _HANDS_ON_LARGEST &&
        any(a -> _held_type(ctx, a) <: Number, x.args[2:end]) && return places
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
# What the value of `x`, a call of a function of Julia's own, can hold of what it is given (`_can_hold_entries`): the
# arguments with an entry that can be such a value, and the value of a function that is called on the entries. A sum, and a
# `reduce` by a function that makes a new value, is an entry itself only where there is one alone.
Base.@nospecializeinfer function _entry_parts(ctx, x::Expr, @nospecialize(can))
    dotted = Meta.isexpr(x, :., 2) && Meta.isexpr(last(x.args), :tuple)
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
    n == 1 && name in (:+, :*) && return name === :+ && _held_type(ctx, only(given)) <: Array ? Any[] : given
    # The way out that a refusal names, `copy(mine(x))`, is built whatever the type of `mine(x)`.
    known(a) = name !== :copy || _held_type(ctx, a) !== Any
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
            v, T = only(a.args), _held_type(ctx, only(a.args))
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
const _MAP_REDUCING = (:mapreduce, :mapfoldl, :mapfoldr)
const _REDUCING = (:reduce, :foldl, :foldr, _MAP_REDUCING...)
# The value of the function `f`, which a call is given, for the arguments `given`.
Base.@nospecializeinfer function _applied(@nospecialize(f), given)
    Meta.isexpr(f, :kr_gives) && return first(f.args)
    found = f isa GlobalRef && isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : f isa QuoteNode ? f.value : f
    found isa Union{Function,Type} || return Expr(:kr_of, given...)
    _makes_values(found, Base) ? Expr(:call, GlobalRef(parentmodule(found), nameof(found)), given...) :
        _HeldCall(found, nothing, given, Pair{Symbol,Any}[])
end
# Whether an entry of the value of `a` can be such a value. A quantity whose type is not known is taken for one of numbers.
Base.@nospecializeinfer function _has_entry(ctx, @nospecialize(a), @nospecialize(can))
    a isa Union{_HeldPlace,_HeldCall,Expr} || return false
    T = _held_type(ctx, a)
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
    T = _held_type(ctx, a)
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && fieldcount(T) > 1
end
# Whether `x`, as `a[order]` or `a[1:2]`, is an array of its own. That of an array of arrays holds its entries, but the build
# has no such array. A name as an index is that of a field.
function _takes_entries(ctx, x)
    Meta.isexpr(first(x.args), (:tuple, :vect)) && return false
    any(x.args[2:end]) do i
        T = _held_type(ctx, i)
        T !== Any && !(T <: Union{Integer,Symbol})
    end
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
_followed_here(s, caller, value) = _followed(_HeldText(s, caller, Dict{Symbol,Any}(), nothing, Any[], false), value)

# The statement `said` writes into its part `part`, which has the value `value` (`_ask_given`). It is refused where that can
# hold an array which the text names.
Base.@nospecializeinfer function _kernel_asks_given(s, caller::Module, @nospecialize(value), @nospecialize(part), @nospecialize(said),
        line::LineNumberNode)
    ctx, f, x = s.source, _kernel_update(s), _followed_here(s, caller, value)
    _ask!(ctx) do
        places, T = _given_places!(Any[], ctx, x, A -> !_holds_no_array(A)), _held_type(ctx, x)
        isempty(places) && return
        several = T <: Union{Tuple,NamedTuple}
        # One column of a matrix is not the matrix, and an array of a named tuple is not the named tuple.
        whole = all(p -> (other = _place_type(ctx, p.of); T === Any || other === Any || other <: T), places)
        # `copy` takes an array, and `deepcopy` a tuple of arrays too.
        _refuse_write(isnothing(f) ? nothing : f.name, Any[p.said for p in places], said, part, line;
            is=several ? "can hold" : whole ? "can be" : "can share memory with", copied=several ? :deepcopy : :copy)
    end
end
# The update `called` writes `part`, which it is told as the value `given` of its own: a copy of one of `places`, or with
# `value`, the text of a call, what the call returned. If that is a named tuple, nothing reads the write after the call. So
# the statement is refused where the named tuple can be one of the text. A number or an array is told in a copy.
Base.@nospecializeinfer function _kernel_tells_field(s, caller::Module, @nospecialize(given), places, called::Symbol,
        @nospecialize(part), @nospecialize(value), line::LineNumberNode)
    ctx, f, returned = s.source, _kernel_update(s), !isnothing(value)
    x = returned ? _followed_here(s, caller, value) : nothing
    # A named tuple that a method writes out is new.
    new(@nospecialize(a)) = Meta.isexpr(a, :tuple) || (Meta.isexpr(a, (:if, :elseif), 3) && new(a.args[2]) && new(a.args[3]))
    new(x) && return nothing
    _ask!(ctx) do
        T = _place_type(ctx, given)
        T === Any && returned && (T = _held_type(ctx, x))
        T = typeintersect(T, Union{Tuple,NamedTuple})
        T === Union{} && return
        found = returned ? _given_places!(Any[], ctx, x, A -> _can_have(A, T)) : places
        isempty(found) && return
        # What the author can have meant.
        meant = returned ? Any[p.said for p in found if _place_type(ctx, p.of) === T] : places
        _refuse_told(isnothing(f) ? nothing : f.name, called, part, meant, line; returned)
    end
end
