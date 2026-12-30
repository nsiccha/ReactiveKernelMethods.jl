# A form pairs a position with the kind of syntax that stands there. For example, a range in a loop
# header and a range on the right of an assignment are separate entries. The table covers the successful
# comparisons in test/against_julia, the package and its consumers. The rules for names
# and the checks for writes, ownership and layouts still decide whether the particular values work.
const _KERNEL_FORMS = let
    kinds(words, groups...) = union(Set(Symbol.(split(words))), groups...)
    basic = kinds("call field name number operator ref")
    values = kinds("choice computed_call let qualified_call", basic)
    expression = kinds("block do macrocall splice step", values)
    broadcasts = kinds("broadcast comprehension dotted_operator draw qualified_step vect")
    operands = kinds("call choice computed_call field hcat let macrocall name operator qualified_call ref " *
            "step vcat", broadcasts)
    Dict(
        :adjoint => kinds("adjoint", operands),
        :and => kinds("and assignment block boolean break call choice comparison continue draw field fill " *
            "name operator or qualified_call ref return step update"),
        :annotated => kinds("call name"),
        :assignment => kinds("adjoint and assignment block boolean comparison do if ncat number or quoted range " *
            "record splice try tuple", operands),
        :binding => kinds("adjoint and block boolean do number record splice try tuple", operands),
        :bindings => kinds("assignment block definition name"),
        :body => kinds("block"),
        :branch => kinds("adjoint and assignment block boolean comparison do elseif lambda number or range " *
            "record splice try tuple", operands),
        :broadcast => kinds("adjoint block comparison do kw number parameters splice try tuple", operands),
        :call => kinds("adjoint and annotation block boolean colon comparison curly do first_index generator " *
            "kw lambda last_index literal number or parameters quoted range record self splat " *
            "splice string string_literal try tuple", operands),
        :callee => kinds("call choice colon computed_call curly field function lambda name operator ref splice"),
        :comparison_operator => kinds("name"),
        :comprehension => kinds("generator"),
        :computed_call => kinds("adjoint block do function lambda number range splice try tuple", operands),
        :condition => kinds("and block boolean call choice comparison draw field let name operator or qualified_call " *
            "ref splice step"),
        :curly => kinds("call field name number"),
        :destination => kinds("annotation call choice discard field name record ref splat tuple"),
        :do => kinds("call lambda qualified_call"),
        :dotted_operator => kinds("adjoint and block boolean comparison do number or range splice try tuple", operands),
        :dotted_update => kinds("try", expression, broadcasts),
        :draw => kinds("call field name number range"),
        :equation => kinds("assignment if splice"),
        :equation_value => kinds("adjoint boolean broadcast do dotted_operator macrocall range record splice step " *
            "tuple", values),
        :field_name => kinds("quoted"),
        :field_value => kinds("adjoint and boolean broadcast comparison comprehension dotted_operator draw lambda " *
            "or quoted record tuple vcat vect", expression),
        :fill => kinds("try", expression, broadcasts),
        :function => kinds("block tuple"),
        :hcat => kinds("name vect"),
        :index => kinds("choice colon dotted_operator first_index last_index quoted range vect", basic),
        :indexed_value => kinds("adjoint tuple", operands),
        :iteration => kinds("assignment block filter"),
        :iterator => kinds("adjoint block broadcast call choice comprehension computed_call dotted_operator " *
            "field hcat let macrocall name operator qualified_call qualified_step range ref step " *
            "tuple vcat vect"),
        :keyword_name => kinds("name"),
        :keyword_value => kinds("and boolean broadcast comparison dotted_operator draw or quoted range record try " *
            "tuple", expression),
        :line => kinds("adjoint and assignment block boolean break comparison continue definition do " *
            "dotted_update fill for function if local number or range record return splice try " *
            "tuple update while", operands),
        :local => kinds("assignment name"),
        :loop => kinds("block"),
        :macrocall => kinds("assignment block for update", basic),
        :method => kinds("definition"),
        :ncat => kinds("number vect"),
        :object => kinds("call choice field name qualified_call record ref self"),
        :operand => kinds("block do macrocall splice try", values),
        :operator => kinds("adjoint and assignment block boolean comparison do first_index function lambda last_index " *
            "number or quoted splat splice try", operands),
        :or => kinds("and assignment boolean break call choice comparison continue field if name operator " *
            "or qualified_call ref return step update"),
        :parameter => kinds("annotation kw name parameters"),
        :parameters => kinds("field kw name operator splat"),
        :parameters_of_function => kinds("annotation assignment discard name tuple"),
        :qualified_call => kinds("adjoint block curly do kw number parameters splice try", operands),
        :qualified_step => kinds("call field name"),
        :range => kinds("choice first_index last_index step", basic),
        :record => kinds("parameters"),
        :record_field => kinds("field kw name splat"),
        :return => kinds("adjoint and assignment block boolean comparison do literal number or range record " *
            "splice try tuple", operands),
        :row => kinds("vect"),
        :signature => kinds("annotation call computed_call qualified_call qualified_step step where"),
        :splat => kinds("adjoint record tuple", operands),
        :step => kinds("adjoint annotation kw parameters range record self splat tuple vcat", expression, broadcasts),
        :string => kinds("name string_literal"),
        :term => kinds("and boolean comparison or try", expression),
        :try => kinds("block boolean name"),
        :tuple => kinds("adjoint and block boolean comparison do number or range record splice try tuple", operands),
        :type => kinds("curly name"),
        :update => kinds("and boolean comparison or try", expression, broadcasts),
        :vcat => kinds("call field name ref row vect"),
        :vect => kinds("draw splat try tuple vect", expression),
        :where => kinds("call name"),
    )
end

function _form_kind(@nospecialize(x))
    x isa Symbol && return x === :begin ? :first_index : x === :end ? :last_index : x === :(:) ? :colon :
        x === :_ ? :discard : x === :__self__ ? :self : :name
    x isa Bool && return :boolean
    x isa Number && return :number
    x isa AbstractString && return :string_literal
    x isa QuoteNode && return :quoted
    x isa GlobalRef && return :name
    x isa Expr || return :literal
    h, a = x.head, x.args
    if h === :call && !isempty(a)
        f = first(a)
        if Meta.isexpr(f, :., 2) && last(f.args) isa QuoteNode
            field = last(f.args).value
            return field isa Symbol && endswith(String(field), "!") ? :qualified_step : :qualified_call
        end
        f isa GlobalRef && (f = f.name)
        f isa Symbol || return :computed_call
        f === :(:) && return :range
        f in (:rand, :randn, :randexp) && return :draw
        Base.isoperator(f) && return startswith(String(f), ".") ? :dotted_operator : :operator
        return endswith(String(f), "!") ? :step : :call
    elseif h === :if
        return length(a) == 3 ? :choice : :if
    elseif h === :.
        return _is_dotted_call(x) ? :broadcast : :field
    elseif h === :tuple
        return !isempty(a) && Meta.isexpr(first(a), :parameters) ? :record : :tuple
    elseif !isempty(a) && _kr_method(x)
        return :definition
    elseif _is_assigning(x)
        return h === :(=) ? :assignment : h === :.= ? :fill : startswith(String(h), ".") ? :dotted_update : :update
    end
    h === Symbol("'") && return :adjoint
    h === :... && return :splat
    h === :$ && return :splice
    h === :&& && return :and
    h === :|| && return :or
    h === :-> && return :lambda
    h === :(::) && return :annotation
    h
end

const _FORM_CALLS = (:call, :step, :qualified_call, :qualified_step, :computed_call, :draw, :range, :operator, :dotted_operator, :broadcast)
const _FORM_STORES = (:assignment, :fill, :dotted_update, :update)
# The right hand side of `a = b` has a different role in a loop header, a let binding and a state equation.
function _form_position(kind, place, i)
    if kind === :block
        return place in (:equation, :bindings, :iteration) ? place : :line
    end
    kind === :definition && return i == 1 ? :signature : :body
    if kind in _FORM_STORES
        i == 1 && return :destination
        place === :iteration && return :iterator
        place === :bindings && return :binding
        place === :equation && return :equation_value
        return kind
    end
    kind === :ref && return i == 1 ? :indexed_value : :index
    kind === :field && return i == 1 ? :object : :field_name
    kind in (:if, :choice, :elseif, :while) && return i == 1 ? :condition : :branch
    kind === :for && return i == 1 ? :iteration : :loop
    kind === :let && return i == 1 ? :bindings : :body
    kind === :lambda && return i == 1 ? :parameters_of_function : :body
    kind === :generator && return i == 1 ? :term : :iteration
    kind === :filter && return i == 1 ? :condition : :iteration
    kind === :comparison && return isodd(i) ? :operand : :comparison_operator
    kind === :parameters && place === :record && return :record_field
    if kind === :kw
        i == 1 && return :keyword_name
        return place === :record_field ? :field_value : :keyword_value
    end
    kind === :annotation && return i == 1 ? :annotated : :type
    kind === :tuple && place in (:destination, :parameters_of_function) && return place
    kind === :splat && place === :destination && return :destination
    if kind in _FORM_CALLS
        i == 1 && return :callee
        return place === :signature ? :parameter : kind
    end
    kind
end

# The visitor also serves the inventory of texts. Do not look inside quoted code or an unexpanded splice.
function _walk_forms(visit, place, @nospecialize(x), line=nothing)
    x isa LineNumberNode && return
    kind = _form_kind(x)
    visit(place, kind, x, line)
    x isa Expr && x.head ∉ (:quote, :inert, :$) || return
    for (i, a) in pairs(x.args)
        if a isa LineNumberNode
            line = a
        elseif kind === :broadcast && i == 2
            # Julia wraps the arguments of `f.(x, y)` in a tuple. The author passed two arguments.
            for y in a.args
                _walk_forms(visit, :broadcast, y, line)
            end
        else
            _walk_forms(visit, _form_position(kind, place, i), a, line)
        end
    end
end

# The macro hands us the author's statements, before scope renaming and macro expansion. Check them before
# returning the definition. This lets a specific refusal (for instance about evaluation order) take precedence.
function _check_kernel_forms(parts, at)
    for (place, part) in parts
        if part isa LineNumberNode
            at = part
        else
            _walk_forms(place, part, at) do position, kind, text, line
                known = get(_KERNEL_FORMS, position, nothing)
                (isnothing(known) || kind ∉ known) && _unknown_kernel_form(position, kind, text, line)
            end
        end
    end
end

function _unknown_kernel_form(place, kind, x, line)
    where_ = get(_FORM_PLACES, place, "inside a `$(place)` expression")
    what = x isa Expr ? _statement_said(x) : repr(x)
    at = line isa LineNumberNode && line.line > 0 ? " on line $(line.line)" : ""
    reason = "a kernel update cannot use `$what` $where_$at. This form is not on the list of supported forms. "
    if kind in _KERNEL_FORMS[:assignment] && place ∉ (:destination, :equation, :signature, :parameter, :parameters, :callee)
        throw(ArgumentError(reason * "If it is a value, give it a name at the point where Julia evaluates it. " *
            "Keep the same conditions and the order of reads and writes."))
    end
    throw(ArgumentError(reason * "Write this part with simpler expressions, keeping the same conditions and order of evaluation."))
end

const _FORM_PLACES = Dict(
    :assignment => "on the right of `=`", :update => "on the right of an updating assignment",
    :fill => "on the right of `.=`", :dotted_update => "on the right of a dotted update",
    :destination => "as the destination of an assignment", :equation => "as a state equation",
    :equation_value => "on the right of a state equation", :condition => "as a condition",
    :branch => "in an arm of a choice", :index => "as an index", :indexed_value => "as the value being indexed",
    :operator => "as an operand", :dotted_operator => "as an operand of a dotted operator",
    :operand => "in a comparison", :and => "beside `&&`", :or => "beside `||`",
    :binding => "as the value of a `let` binding", :bindings => "as a `let` binding",
    :term => "as the value of a generator", :macrocall => "in a macro call",
    :callee => "as the function to call", :call => "as a function argument", :step => "as an argument of an update",
    :qualified_call => "as an argument of a qualified call", :qualified_step => "as an argument of a qualified update",
    :computed_call => "as an argument of a computed function", :broadcast => "as an argument of a dotted call",
    :object => "before a field name", :field_name => "as a field name", :range => "in a range",
    :signature => "as a method signature", :parameter => "as a parameter", :parameters => "after `;` in a call",
    :line => "as a statement", :return => "after `return`", :iterator => "as a loop range",
    :field_value => "as a named tuple field", :keyword_value => "as a keyword argument",
)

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
