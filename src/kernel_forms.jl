# The forms of an update's text that say something which another form says too.

# ---- Julia's own macros ---------------------------------------------------

# `x`, a text of `caller`, with those of Julia's macros written out that only say an expression in another way:
#
#   `@inbounds e`        `e`: the checks of the bounds stay
#   `@view w[1:2]`       `view(w, 1:2)`
#   `@. 2w + x`          `2 .* w .+ x`
#   `@fastmath a + b`    the call that Julia makes of it, and so for `@evalpoly`
#
# A line `@. w = 2w + x` stays as it is (`line`): the lowering reads it itself (`_statement_form`). So does every other macro.
# Only the macro knows what it makes of its text, and in an expression it is refused (`_kr_expr`).
function _macros_written_out(x, caller, line=true)
    x isa Expr && x.head ∉ (:quote, :inert, :$) || return x
    inside(a) = _macros_written_out(a, caller, false)
    again(a) = _macros_written_out(a, caller, line)
    head, args = x.head, x.args
    if head === :macrocall
        name = length(args) == 3 ? _julias_macro(first(args), caller) : nothing
        name === Symbol("@inbounds") && return again(last(args))
        name === Symbol("@__dot__") && !(line && _is_assigning(last(args))) &&
            return inside(_dots_written_out(macroexpand(caller, x; recursive=false)))
        name === Symbol("@view") && Meta.isexpr(last(args), :ref) && return _view_written_out(inside(last(args)))
        _julias_macro(first(args), caller) in (Symbol("@fastmath"), Symbol("@evalpoly")) &&
            return again(macroexpand(caller, x; recursive=false))
        return x
    end
    written = if head === :block
        Any[again(a) for a in args]
    elseif head in (:if, :elseif, :while, :for, :let)
        Any[inside(first(args)); Any[again(a) for a in args[2:end]]]
    elseif _kr_method(x)
        Any[inside(first(args)), _macros_written_out(last(args), caller, true)]
    else
        Any[inside(a) for a in args]
    end
    all(map(===, written, args)) ? x : Expr(head, written...)
end
# `2 .* w` for the `(*).(2, w)` that Julia makes of `@. 2w`.
function _dots_written_out(x)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    args = Any[_dots_written_out(a) for a in x.args]
    Meta.isexpr(x, :., 2) && Meta.isexpr(last(args), :tuple) && first(args) isa Symbol && Base.isoperator(first(args)) ?
        Expr(:call, Symbol(:., first(args)), last(args).args...) : Expr(x.head, args...)
end
# The name of the macro `m` of `caller`, where it is Julia's own, or nothing.
function _julias_macro(m, caller)
    name = _kr_macro_name(m)
    within = m isa GlobalRef ? m.mod : m isa Symbol ? caller : _kr_module(first(m.args), caller)
    within isa Module && name isa Symbol && isdefined(within, name) && isdefined(Base, name) &&
        getglobal(within, name) === getglobal(Base, name) ? name : nothing
end
# `view(w, 1:2)` for `w[1:2]`. Of an array without a name an `end` is that of the argument of a function: `@view sort(w)[2:end]`
# is `(v -> view(v, 2:lastindex(v)))(sort(w))`.
function _view_written_out(x::Expr)
    array = first(x.args)
    if !_is_dotted_name(array) && any(_has_end, x.args[2:end])
        name = gensym(:viewed)
        return Expr(:call, Expr(:->, name, _view_written_out(Expr(:ref, name, x.args[2:end]...))), array)
    end
    Expr(:call, GlobalRef(Base, :view), _ends_written_out(x).args...)
end
# `w[2:end]` as `w[2:lastindex(w)]`, and `M[end, 1]` as `M[lastindex(M, 1), 1]`, for an array with a name.
function _ends_written_out(x::Expr)
    array, at = first(x.args), x.args[2:end]
    any(_has_end, at) || return x
    any(a -> Meta.isexpr(a, :...), at) && _refuse("`end` beside a splatted index", "say which index each entry is")
    place(f, d) = Expr(:call, GlobalRef(Base, f), array, (length(at) == 1 ? () : (d,))...)
    Expr(:ref, array, (_put_ends(a, place(:firstindex, d), place(:lastindex, d)) for (d, a) in enumerate(at))...)
end
# An `end` in the index of another array is that array's.
_has_end(x) = x in (:end, :begin) || (x isa Expr && x.head ∉ (:quote, :inert) &&
    any(_has_end, x.head === :ref ? x.args[1:1] : x.args))
_put_ends(x, first_one, last_one) = x === :end ? last_one : x === :begin ? first_one :
    !(x isa Expr) || x.head in (:quote, :inert) ? x :
    Expr(x.head, Any[x.head === :ref && i > 1 ? a : _put_ends(a, first_one, last_one) for (i, a) in enumerate(x.args)]...)
