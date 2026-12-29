# The forms of an update's text that say something which another form says too.

# `x`, a text of `caller`, with these forms written out:
#
#   `@inbounds e`        `e`: the checks of the bounds stay
#   `@view w[1:2]`       `view(w, 1:2)`
#   `@. 2w + x`          `2 .* w .+ x`
#   `@fastmath a + b`    the call that Julia makes of it, and so for `@evalpoly`
#   `w[end]`             `w[lastindex(w)]`, and so for `begin`
#   `$half(x)`           a call of what the module has under the name `half`, as `@eval` makes it
#   `r.$FIELD`           `r.low`, where the module has `:low` under the name `FIELD`
#
# A line `@. w = 2w + x` stays as it is (`line`): the lowering reads it itself (`_statement_form`). So does every other macro.
# Only the macro knows what it makes of its text, and in an expression it is refused (`_kr_expr`).
function _forms_written_out(x, caller, line=true)
    x isa Expr && x.head ∉ (:quote, :inert, :$) || return x
    inside(a) = _forms_written_out(a, caller, false)
    again(a) = _forms_written_out(a, caller, line)
    head, args = x.head, x.args
    if head === :macrocall
        name = length(args) == 3 ? _julias_macro(first(args), caller) : nothing
        name === Symbol("@inbounds") && return again(last(args))
        name === Symbol("@__dot__") && !(line && _is_assigning(last(args))) &&
            return inside(_dots_written_out(macroexpand(caller, x; recursive=false)))
        if name === Symbol("@view") && Meta.isexpr(last(args), :ref)
            parts = Any[inside(a) for a in last(args).args]
            return _with_its_ends((array, at...) -> Expr(:call, GlobalRef(Base, :view), array, at...), parts)
        end
        _julias_macro(first(args), caller) in (Symbol("@fastmath"), Symbol("@evalpoly")) &&
            return again(macroexpand(caller, x; recursive=false))
        return x
    end
    if (head === :call || _is_dotted_call(x)) && Meta.isexpr(first(args), :$, 1)
        x = Expr(head, _spliced(first(args), caller, _is_called; said=x), args[2:end]...)
        args = x.args
    elseif head === :. && length(args) == 2 && last(args) isa QuoteNode && Meta.isexpr(last(args).value, :$, 1)
        name = last(args).value
        _spliced(name, caller, v -> v isa Symbol; said=x)
        return Expr(:., inside(first(args)), QuoteNode(getglobal(caller, only(name.args))))
    end
    written = if head === :block
        Any[again(a) for a in args]
    elseif head in (:if, :elseif, :while, :for, :let)
        Any[inside(first(args)); Any[again(a) for a in args[2:end]]]
    elseif _kr_method(x)
        Any[inside(first(args)), _forms_written_out(last(args), caller, true)]
    else
        _is_assigning(x) && _check_end_of_name(first(args))
        Any[inside(a) for a in args]
    end
    head === :ref && any(_reads_end, args[2:end]) && return _with_its_ends((array, at...) -> Expr(:ref, array, at...), written)
    all(map(===, written, args)) ? x : Expr(head, written...)
end
# `2 .* w` for the `(*).(2, w)` that Julia makes of `@. 2w`.
function _dots_written_out(x)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    args = Any[_dots_written_out(a) for a in x.args]
    Meta.isexpr(x, :., 2) && Meta.isexpr(last(args), :tuple) && first(args) isa Symbol && Base.isoperator(first(args)) ?
        Expr(:call, Symbol(:., first(args)), last(args).args...) : Expr(x.head, args...)
end
# What stands for `$name` in the text `said`: `name` in the module, which has a value there that `fits`. An update is called by its name.
function _spliced(x, caller, fits; said)
    name = only(x.args)
    name isa Symbol && isdefined(caller, name) && fits(getglobal(caller, name)) ||
        _refuse("`$(_said_spliced(said))`", "`$(_one_line(name))` " * (name isa Symbol && isdefined(caller, name) ? "has another kind of value in " :
            "is no name of ") * "the module `$(nameof(caller))`. Write the text that it stands for, or define the kernel with `@eval`, which " *
            "puts the value in its place")
    _is_writing_name(name) ? name : GlobalRef(caller, name)
end
_is_called(v) = v isa Union{Function,Type}
# Julia prints `r.$FIELD` as `r.:($FIELD)`, and `$half(x)` as `($half)(x)`.
_said_spliced(x) = replace(_one_line(x), r":?\((\$\w+)\)" => s"\1")
# The name of the macro `m` of `caller`, where it is Julia's own, or nothing.
function _julias_macro(m, caller)
    name = _kr_macro_name(m)
    within = m isa GlobalRef ? m.mod : m isa Symbol ? caller : _kr_module(first(m.args), caller)
    within isa Module && name isa Symbol && isdefined(within, name) && isdefined(Base, name) &&
        getglobal(within, name) === getglobal(Base, name) ? name : nothing
end
# `make(array, at...)` with each `end` of `at` written out. An array without a name is the argument of a function there:
# `sort(w)[end]` is `(v -> v[lastindex(v)])(sort(w))`.
function _with_its_ends(make, parts)
    array, at = first(parts), parts[2:end]
    any(_reads_end, at) || return make(array, at...)
    any(a -> Meta.isexpr(a, :...), at) && _refuse("`end` beside a splatted index", "say which index each entry is")
    if !_is_dotted_name(array)
        name = gensym(:array)
        return Expr(:call, Expr(:->, name, _with_its_ends(make, Any[name; at])), array)
    end
    place(f, d) = Expr(:call, GlobalRef(Base, f), array, (length(at) == 1 ? () : (d,))...)
    make(array, (_put_ends(a, place(:firstindex, d), place(:lastindex, d)) for (d, a) in enumerate(at))...)
end
# An `end` in the index of another array is that array's.
_put_ends(x, first_one, last_one) = x === :end ? last_one : x === :begin ? first_one :
    !(x isa Expr) || x.head in (:quote, :inert) ? x :
    Expr(x.head, Any[x.head === :ref && i > 1 ? a : _put_ends(a, first_one, last_one) for (i, a) in enumerate(x.args)]...)
# `(c ? w : v)[end] = 1.0` would need the array twice.
function _check_end_of_name(target)
    foreach(Meta.isexpr(target, :tuple) ? target.args : Any[target]) do t
        Meta.isexpr(t, :ref) && any(_reads_end, t.args[2:end]) && !_is_dotted_name(first(t.args)) &&
            _refuse("`$(_text_said(t))` on the left side", "say the index of the entry in another way, as with `length`")
    end
end
