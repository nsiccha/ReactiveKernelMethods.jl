# Which stores of a finished driver ask for a lent input.
#
# The emitter writes every store of a value that a call did not put into its
# own slot as one that asks (`_julia_keep!`, and `_julia_results!` with the
# lent arrays), and before a call that the package does not answer for it puts
# every name that a store has reached into the name's own storage
# (`_julia_own!`). Most of those questions have one answer at every call: the
# value is a bank that the driver has just filled, an entry input that is not
# lent, or a copy of such a name. This pass reads the finished code and leaves
# a question only where the value may be one of the lent arrays.
# `test/claims_samplers.jl` counts the places that still ask in five drivers.
#
# A name may hold a lent array
#   * if it is a lent entry input;
#   * after a store that asks, and after it is assigned a name that may;
#   * after any other assignment that the pass does not know, if a name that
#     may hold one stands in what is assigned.
# It holds none after a store into a slot that does not ask (its result is the
# slot, or with declared data the data's own array), after `_julia_own!`, and
# after a call that fills its destination and returns it
# (`_julia_apart(slot) .= ...`, `_JULIA_FILLS`). A value may be a lent array if a name that may hold one
# stands in it: a kernel can return its argument. A branch gives the union of
# its arms, and a loop the union over any number of passes.
#
# Not asking is always right for a store. One that does not ask is the store
# of 0.1.94, from before an input was lent: it copies into its slot, or with
# declared data gives the data's own array where its value is one. And a slot
# is free to be written at its store whether the store asks or not: no place
# reads a bank but by the name that holds it, a name's storage is its own for
# the whole of the name's span (julia_banks.jl), and whether a store that asks
# keeps is not known before the call. So there the pass can only lose a
# saving. It loses one where a kernel returns a lent array that none of its
# arguments holds by name (a binding that has the array from elsewhere).
#
# The copy before a call is another matter: it may be dropped only for a name
# that holds no array that a store kept. A store keeps only if it asks, and
# the name of a store that asks may hold a lent array from there on. So every
# step errs towards "may hold one", a name is cleared only by a form that the
# pass knows, the list of the lent arrays counts as one of them wherever it
# stands, and code with a form that the pass does not read is left as the
# emitter wrote it (`_julia_lent_binds`).
#
# What the pass follows is the name and not the array. A caller may give one
# array for a lent input and for a second input, and the second is then
#   * an input that the method writes. A name that has the array by way of
#     the second is the result of a store that does not ask, so it holds its
#     slot. The second itself, until a write reaches it, is handed to a kernel
#     as the caller gave it, as in every version.
#   * declared data. A quantity that holds the second holds the caller's
#     array, as the rule of data has it, and is no name that may hold a lent
#     array. So a kernel that the package does not answer for is handed that
#     array with no copy before the call. That is what every version up to
#     0.1.94 did: a binding receives data as they are.

# Calls that fill their first argument and return it.
const _JULIA_FILLS = (:_julia_gather_last!, :_julia_scatter_last!, :(LinearAlgebra.mul!))
# Forms that bind a name or leave their place. The pass reads the ones it
# knows where a statement stands, and reads no code that has one elsewhere.
const _JULIA_LENT_BINDS = (:local, :global, :const, :while, :for, :let, :function, :->, :do, :return, :break,
    :continue, :try, :macrocall, :generator, :comprehension, :typed_comprehension, :quote, :toplevel, :module, :struct)

mutable struct _JuliaLent
    # The names that may hold a lent array where the pass stands.
    may::Set{Symbol}
    # The name of the list of the lent arrays.
    const list::Symbol
    # A store, or a copy before a call, and whether it has to ask.
    const asks::IdDict{Expr,Bool}
    # Off while a loop's body is read to find what its start may hold.
    record::Bool
    # The code has a form that the pass does not read.
    unread::Bool
end

# A store's slot where its quantity has no storage: no array is in what it
# holds. The emitter writes the value `nothing` there (`_julia_writes!`, put
# into the store's code as it is), and code that is written out or read back
# from a text has the name.
_julia_no_slot(@nospecialize(slot)) = slot === nothing || slot === :nothing

# `:keep` and `:results` ask, `:own` is the copy before a call, `:store` is a
# store that asks nothing.
function _julia_lent_site(@nospecialize(x))
    Meta.isexpr(x, :call) && !isempty(x.args) || return nothing
    f, n = x.args[1], length(x.args) - 1
    f === :_julia_keep! && n == 4 && return :keep
    f === :_julia_results! && n == 4 && return :results
    f === :_julia_own! && n == 3 && return :own
    (f === :_julia_store! || f === :_julia_results!) && n in (2, 3) && return :store
    nothing
end

# Whether a name that may hold a lent array stands in `x`.
_julia_lent_in(@nospecialize(x), s::_JuliaLent) =
    x isa Symbol ? x === s.list || x in s.may : x isa Expr && any(a -> _julia_lent_in(a, s), x.args)

function _julia_lent_binds(@nospecialize(x), field::Bool=false)
    x isa Expr || return false
    h = x.head
    # `(a = 1, b = 2)` names the fields of a record.
    h === :(=) && field && return _julia_lent_binds(last(x.args))
    (h in _JULIA_LENT_BINDS || (h !== :.= && endswith(String(h), '='))) && return true
    fields = h === :tuple || h === :parameters
    any(a -> _julia_lent_binds(a, fields), x.args)
end
_julia_lent_plain!(s::_JuliaLent, @nospecialize(x)) = (_julia_lent_binds(x) && (s.unread = true); nothing)

# One place has one answer. Code that stands at two places of the driver and
# has two answers is not read.
function _julia_lent_note!(s::_JuliaLent, x::Expr, asks::Bool)
    s.record && get!(s.asks, x, asks) != asks && (s.unread = true)
    asks
end
function _julia_lent_set!(s::_JuliaLent, name::Symbol, lends::Bool)
    name === s.list && (s.unread = true)
    lends ? push!(s.may, name) : delete!(s.may, name)
    nothing
end

# The names of a `let` are new ones (`_julia_math_local!`) and end with it.
function _julia_lent_let!(s::_JuliaLent, @nospecialize(bindings))
    bound = Symbol[]
    for b in (Meta.isexpr(bindings, :block) ? bindings.args : Any[bindings])
        b isa LineNumberNode && continue
        if Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol && !_julia_lent_in(b.args[1], s)
            _julia_lent_set!(s, b.args[1], _julia_lent_value!(s, b.args[2]))
            push!(bound, b.args[1])
        else
            s.unread = true
        end
    end
    bound
end

# Whether the value of `x` may be a lent array or hold one, with the answer
# noted for each store and each copy before a call that `x` is.
function _julia_lent_value!(s::_JuliaLent, @nospecialize(x))
    x isa Expr || return _julia_lent_in(x, s)
    site = _julia_lent_site(x)
    if site !== nothing
        _julia_lent_plain!(s, x)
        lends = _julia_lent_in(x.args[3], s)
        if site === :keep
            # Without a slot nothing is kept, and the value is given as it is.
            _julia_no_slot(x.args[2]) || return _julia_lent_note!(s, x, lends)
            _julia_lent_note!(s, x, false)
        elseif site === :results
            slots = x.args[2]
            _julia_lent_note!(s, x, lends && !(Meta.isexpr(slots, :tuple) && all(_julia_no_slot, slots.args)))
        elseif site === :own
            # The name holds its own storage from here on.
            _julia_lent_note!(s, x, lends)
            return false
        elseif x.args[1] === :_julia_store! && !_julia_no_slot(x.args[2])
            # The slot, or with declared data the data's own array.
            return false
        end
        return lends
    elseif x.head === :let && length(x.args) == 2
        # `let a = ...; value end` of written-out arithmetic (`_julia_math_wrap_lets`).
        bound = _julia_lent_let!(s, x.args[1])
        body = x.args[2]
        if Meta.isexpr(body, :block)
            statements = filter(a -> !(a isa LineNumberNode), body.args)
            length(statements) == 1 ? (body = only(statements)) : (s.unread = true)
        end
        lends = _julia_lent_value!(s, body)
        foreach(n -> delete!(s.may, n), bound)
        return lends
    end
    _julia_lent_plain!(s, x)
    # A fill gives its destination.
    x.head === :.= && return _julia_lent_in(x.args[1], s)
    x.head === :call && length(x.args) >= 2 && x.args[1] in _JULIA_FILLS && return _julia_lent_in(x.args[2], s)
    _julia_lent_in(x, s)
end

function _julia_lent_assign!(s::_JuliaLent, @nospecialize(lhs), @nospecialize(rhs))
    if lhs isa Symbol
        _julia_lent_set!(s, lhs, _julia_lent_value!(s, rhs))
    elseif Meta.isexpr(lhs, :tuple) && all(n -> n isa Symbol, lhs.args)
        names = lhs.args
        if Meta.isexpr(rhs, :tuple) && length(rhs.args) == length(names)
            # Every right side is read before a name is assigned.
            lends = Bool[_julia_lent_value!(s, r) for r in rhs.args]
            foreach((n, l) -> _julia_lent_set!(s, n, l), names, lends)
        elseif _julia_lent_site(rhs) in (:results, :store) && rhs.args[1] === :_julia_results! &&
                Meta.isexpr(rhs.args[2], :tuple) && length(rhs.args[2].args) == length(names)
            # A result with a slot is in its slot unless the store asks. One
            # without a slot is as the call gave it.
            lends = _julia_lent_value!(s, rhs)
            asks = lends && _julia_lent_site(rhs) === :results
            foreach((n, slot) -> _julia_lent_set!(s, n, _julia_no_slot(slot) ? lends : asks), names, rhs.args[2].args)
        else
            lends = _julia_lent_value!(s, rhs) | _julia_lent_in(rhs, s)
            foreach(n -> _julia_lent_set!(s, n, lends), names)
        end
    else
        # `a[i] = v` and `a.f = v` bind no name. Another target is not read.
        target = lhs
        while Meta.isexpr(target, :ref) || Meta.isexpr(target, :.)
            target = first(target.args)
        end
        target isa Symbol || (s.unread = true)
        _julia_lent_plain!(s, lhs)
        _julia_lent_value!(s, rhs) && target isa Symbol && _julia_lent_set!(s, target, true)
    end
    nothing
end

# `exits` takes what may hold a lent array at each `break` of the loop that is read.
function _julia_lent_read!(s::_JuliaLent, @nospecialize(x), exits::Vector{Set{Symbol}})
    x isa Expr || return nothing
    h = x.head
    if h === :block
        foreach(a -> _julia_lent_read!(s, a, exits), x.args)
    elseif h === :(=) && length(x.args) == 2
        _julia_lent_assign!(s, x.args[1], x.args[2])
    elseif h === :let && length(x.args) == 2
        bound = _julia_lent_let!(s, x.args[1])
        _julia_lent_read!(s, x.args[2], exits)
        foreach(n -> delete!(s.may, n), bound)
    elseif (h === :if || h === :elseif) && length(x.args) in (2, 3)
        _julia_lent_plain!(s, x.args[1])
        before = copy(s.may)
        _julia_lent_read!(s, x.args[2], exits)
        yes, s.may = s.may, before
        length(x.args) == 3 && _julia_lent_read!(s, x.args[3], exits)
        union!(s.may, yes)
    elseif h === :while && length(x.args) == 2
        _julia_lent_plain!(s, x.args[1])
        _julia_lent_loop!(s, x.args[2])
    elseif h === :for && length(x.args) == 2
        # `for i in a:b`: the loop's own name is a number. A loop over anything
        # else could give its name an array, and is not read.
        head = x.args[1]
        Meta.isexpr(head, :(=), 2) && head.args[1] isa Symbol && !_julia_lent_in(head.args[1], s) &&
            Meta.isexpr(head.args[2], :call) && head.args[2].args[1] === :(:) &&
            !_julia_lent_binds(head.args[2]) || (s.unread = true)
        _julia_lent_loop!(s, x.args[2])
    elseif h === :break
        push!(exits, copy(s.may))
    elseif (h === :|| || h === :&&) && length(x.args) == 2 && x.args[2] == Expr(:break)
        _julia_lent_plain!(s, x.args[1])
        push!(exits, copy(s.may))
    else
        # An expression for its effect binds no name.
        _julia_lent_plain!(s, x)
    end
    nothing
end

# A loop's body is read until what its start may hold no longer grows, and its
# places are decided in one more reading from there. The loop is left at a
# `break`, without a pass, or after one.
function _julia_lent_loop!(s::_JuliaLent, @nospecialize(body))
    start = copy(s.may)
    record, s.record = s.record, false
    while true
        s.may = copy(start)
        _julia_lent_read!(s, body, Set{Symbol}[])
        issubset(s.may, start) && break
        union!(start, s.may)
    end
    s.record = record
    exits = Set{Symbol}[]
    s.may = copy(start)
    _julia_lent_read!(s, body, exits)
    union!(s.may, start)
    foreach(e -> union!(s.may, e), exits)
    nothing
end

# Gives each place that need not ask the form that does not, and drops the
# copy before a call of a name that holds no lent array. A place without an
# answer stays as it is.
function _julia_lent_rewrite!(@nospecialize(x), asks::IdDict{Expr,Bool})
    x isa Expr || return nothing
    for i in eachindex(x.args)
        a = x.args[i]
        if Meta.isexpr(a, :(=), 2) && _julia_lent_site(a.args[2]) === :own && a.args[1] === a.args[2].args[3] &&
                !get(asks, a.args[2], true)
            x.args[i] = nothing
        else
            _julia_lent_rewrite!(a, asks)
        end
    end
    site = _julia_lent_site(x)
    (site === :keep || site === :results) && !get(asks, x, true) || return nothing
    data = x.args[5]
    x.args = Any[site === :keep ? :_julia_store! : :_julia_results!, x.args[2], x.args[3]]
    Meta.isexpr(data, :tuple, 0) || push!(x.args, data)
    nothing
end

# Rewrites the code `body` of a driver in place so that a store asks for a
# lent input only where its value may be one, and returns whether a place
# still asks: whether the list of the lent arrays, named `list`, still stands
# in the code. `lent` are the names of the entry inputs whose arrays the
# driver lends. A store that no longer asks is the store of 0.1.94.
function _julia_lent_only!(@nospecialize(body), lent::Set{Symbol}, list::Symbol)
    s = _JuliaLent(copy(lent), list, IdDict{Expr,Bool}(), true, false)
    _julia_lent_read!(s, body, Set{Symbol}[])
    s.unread || _julia_lent_rewrite!(body, s.asks)
    empty!(s.may)
    _julia_lent_in(body, s)
end
