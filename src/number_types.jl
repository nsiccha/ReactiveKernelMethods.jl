# A number that a method makes has the type of its prototype, in every way of running the method. Another type is refused:
# where the method is built, if the type is known by then, and else at the call that made the number. Without the rule the
# ways differ in more than the type: an `Int` in the place of a `Float64` overflows, divides as integers do or refuses a
# negative power, and each target converts it at another place or not at all.
#
# - What a text written with `@kernel` gives a name in two types is refused by its layouts (`_record_layout!`).
# - A constant and a copy are held here (`_check_number_types`), for a method that is built by hand too.
# - The result of a function can have a type that Julia does not know before the call. Where Julia knows that it can be
#   another number type, the build refuses the function (`_check_returned_types`). Elsewhere the call is asked
#   (`_held_result`): by the interpreter always, by compiled Julia where inference does not give the type.
# - C++ and the procedure declare each name in its prototype's type.
#
# A number that the caller gives at the entry is held in the same way, by compiled Julia in `_julia_check` and by the
# interpreters in `_check_entry_number`. The elements of an array are held where the array is stored.

# What a prototype holds a value to: the type of a number, the same for each field of a tuple or a named tuple, and
# `nothing` for all that holds no number, as an array.
_number_types(@nospecialize(x)) = x isa Number && isbitstype(typeof(x)) ? typeof(x) : nothing
function _number_types(@nospecialize(x::Union{Tuple,NamedTuple}))
    fields = Any[_number_types(getfield(x, i)) for i in 1:nfields(x)]
    all(isnothing, fields) ? nothing : fields
end

# The prototypes of a method by name, as the checks ask for them: an example, or `nothing` without one. It has one type
# for every method, so Julia compiles the checks once and not again for the examples of each method.
struct _Prototypes
    examples::Any
end
(p::_Prototypes)(name) = get(p.examples, name, nothing)

# The first number in `value` that has another type than `held` says, as the way to it and the two types, or nothing.
# Whatever is no number is another refusal's matter, as a result with too few fields is.
function _other_number(@nospecialize(held), @nospecialize(value), way=())
    isnothing(held) && return nothing
    if held isa Type
        return value isa Number && !(value isa held) ? (; way, held, found=typeof(value)) : nothing
    end
    value isa Union{Tuple,NamedTuple} && nfields(value) == length(held) || return nothing
    for i in eachindex(held)
        other = _other_number(held[i], getfield(value, i), (way..., value isa NamedTuple ? fieldname(typeof(value), i) : i))
        isnothing(other) || return other
    end
    nothing
end
# Whether `T` is the type of a tuple or a named tuple with as many fields as `held` has.
_fields_known(held, @nospecialize(T)) = T isa DataType && T <: Union{Tuple,NamedTuple} && !Base.isvatuple(T) &&
    (T <: Tuple || isconcretetype(T)) && fieldcount(T) == length(held)
# The same for a type that Julia infers. A `Union` holds another number if one of its members does: Julia knows then that
# the function can return it. An abstract type says nothing before the call.
function _other_number_type(@nospecialize(held), @nospecialize(T), way=())
    (isnothing(held) || T === Union{}) && return nothing
    if T isa Union
        return something(_other_number_type(held, T.a, way), Some(_other_number_type(held, T.b, way)))
    elseif held isa Type
        return isconcretetype(T) && T <: Number && T !== held ? (; way, held, found=T) : nothing
    end
    _fields_known(held, T) || return nothing
    for i in eachindex(held)
        other = _other_number_type(held[i], fieldtype(T, i), (way..., T <: NamedTuple ? fieldname(T, i) : i))
        isnothing(other) || return other
    end
    nothing
end
# Whether Julia knows before the call that every number of a result of type `T` has the type that `held` says.
function _numbers_known(@nospecialize(held), @nospecialize(T))
    isnothing(held) && return true
    held isa Type && return T === held
    _fields_known(held, T) || return false
    all(i -> _numbers_known(held[i], fieldtype(T, i)), eachindex(held))
end

# What the results of a call are held to: for one result what its name's prototype says, for several one entry for each
# name, and `nothing` where no result holds a number. `prototype(name)` gives an example, or `nothing` without one.
function _result_types(prototype, outputs)
    length(outputs) == 1 && return _number_types(prototype(only(outputs)))
    held = Any[_number_types(prototype(name)) for name in outputs]
    all(isnothing, held) ? nothing : held
end
# The author's name of a value, and `result` for one that the text does not name.
function _value_said(name)
    said = string(_local_name(name))
    startswith(said, '#') ? "result" : said
end
# The number as the author reads it: `c`, `c.slope` or `c[2]`.
function _number_place(outputs, way, said=_value_said)
    place = said(length(outputs) == 1 ? only(outputs) : outputs[first(way)])
    for step in (length(outputs) == 1 ? way : Base.tail(way))
        place *= step isa Symbol ? ".$step" : "[$step]"
    end
    place
end
_a_number(T) = (T <: Integer && T <: Signed ? "an " : "a ") * "`$T`"
_number_rule(place, held) = ", and the prototype of `$place` is $(_a_number(held)). A number that a method makes has the " *
    "type of its prototype, in every way of running the method. "
# What to write instead of `call`.
function _number_remedy(call, held)
    converted = "`$held($call)`"
    held <: AbstractFloat || return "Convert the result, $converted, or give the prototype the type that is meant."
    zero_text = held === Float64 ? "`0.0`" : "`$(zero(held))`"
    "Write $zero_text or `zero(x)` where the text says `0`, or convert the result, $converted."
end
# What made the number, for the words, and how the text calls it: a function of `bindings` by its name, and a kernel of
# one equation by the author's line.
function _maker_said(@nospecialize(kernel), outputs, place)
    kernel isa BlackBoxKernel && return "`$(kernel.name)`", "$(kernel.name)(...)"
    text = _kernel_line(kernel)
    if !isnothing(text)
        line, names = string(text), join(map(_value_said, collect(outputs)), ", ")
        length(line) <= 100 && !occursin('\n', line) && return "The right side of `$names = $line`", line
    end
    "The kernel that computes `$place`", "value"
end
# The right side of the author's line, with the ports of the kernel for its names, where `kernel` is one equation, and
# `nothing` for any other.
function _kernel_line(@nospecialize(kernel))
    kernel isa PureKernel && getfield(kernel, :spec) isa ReactiveKernels.KernelSpec || return nothing
    recipes = getfield(getfield(kernel, :spec), :graph).recipes
    length(recipes) == 1 && only(recipes).source isa Expr ? Base.remove_linenums!(deepcopy(only(recipes).source)) : nothing
end
function _refuse_result(@nospecialize(kernel), outputs, other, verb)
    place = _number_place(outputs, other.way)
    maker, call = _maker_said(kernel, outputs, place)
    throw(ArgumentError("$maker $verb " * _a_number(other.found) * " for `$place`" * _number_rule(place, other.held) *
        _number_remedy(call, other.held)))
end

# The result of a call, held to its types. An interpreter asks at every call, compiled Julia where the types are not known.
function _held_result(@nospecialize(kernel), outputs, @nospecialize(held), @nospecialize(result))
    other = _other_number(held, result)
    isnothing(other) ? result : _refuse_result(kernel, outputs, other, "returned")
end

# What each quantity of a graph is held to, by its place, for an interpreter; and a call that is held to it.
_graph_numbers(graph, prototype) = Any[_number_types(prototype(q.name)) for q in graph.quantities]
function _number_call(numbers, graph, @nospecialize(kernel), outputs, args)
    result = invoke_kernel(kernel, args...)
    isnothing(numbers) && return result
    held = length(outputs) == 1 ? numbers[graph.index[only(outputs)]] : Any[numbers[graph.index[n]] for n in outputs]
    _held_result(kernel, outputs, held, result)
end

# A number at the entry of an interpreted run, refused in the words of compiled Julia (`_julia_check`).
function _check_entry_number(name, @nospecialize(prototype), @nospecialize(value))
    other = _other_number(_number_types(prototype), value)
    isnothing(other) || throw(ArgumentError("`$(_number_place((name,), other.way))`: expected a scalar of type " *
        "$(other.held), got a value of type $(other.found)"))
end

# The constants and the copies of a program. Each is in the text, so its type is known where the method is built.
# `listed` gives the author's name of a quantity for a method that is written as a text, as `a.mu` for the field `mu` of
# `a`, or `nothing` where the text has none. A method that is built by hand has no text, and its own names are said.
function _check_number_types(program::ResolvedMethod, prototype::_Prototypes, listed=nothing)
    said(name) = something(isnothing(listed) ? nothing : listed(name), _value_said(name))
    # A field that the text gives a constant is a copy of a quantity of the build's own, which holds the constant.
    constants = Dict{Symbol,Any}()
    _each_instruction(program.body) do x
        if x isa ResolvedConst
            constants[x.destination] = x.value
            held = _number_types(prototype(x.destination))
            held isa Type && typeof(x.value) !== held && _refuse_constant(said(x.destination), x.value, held)
        elseif x isa ResolvedPublish
            for (to, from) in zip(x.destinations, x.sources)
                other = _other_number(_number_types(prototype(to)), prototype(from))
                isnothing(other) || _refuse_copy(to, from, other, constants, said, !isnothing(listed))
            end
            foreach(to -> delete!(constants, to), x.destinations)
        elseif x isa _ResolvedCalling
            foreach(to -> delete!(constants, to), _resolved_call(program.graph, x).outputs)
        end
    end
end
function _refuse_constant(place, @nospecialize(value), held)
    throw(ArgumentError("The method sets `$place` to the constant `$value`, $(_a_number(typeof(value)))" *
        _number_rule(place, held) * (held <: Union{Bool,Int,Float64} && isinteger(value) && !(held === Bool) ?
        "Write `$(held(value))`." : "Give the constant and the prototype one type.")))
end
function _refuse_copy(to, from, other, constants, said, text::Bool)
    place = _number_place((to,), other.way, said)
    isempty(other.way) && haskey(constants, from) && typeof(constants[from]) === other.found &&
        _refuse_constant(place, constants[from], other.held)
    source = _number_place((from,), other.way, said)
    throw(ArgumentError("The method copies `$source` to `$place`. The prototype of `$source` is " * _a_number(other.found) *
        _number_rule(place, other.held) * "Give both prototypes one type" *
        (text ? ", or convert the number on a line of its own, `$place = $(other.held)($source)`." : ".")))
end
# What the words for two layouts of one name add where these are two number types. `held` and `value` are the examples.
function _two_numbers_said(@nospecialize(held), @nospecialize(value))
    A, B = _number_types(held), _number_types(value)
    A isa Type && B isa Type && A !== B || return ""
    F = promote_type(A, B)
    isconcretetype(F) || return ""
    ". A number keeps one type in a method. Give the examples one type, or convert the value, as in `$F(x)`" *
        (F === Float64 && (A <: Integer || B <: Integer) ? ". For a number in the text write `0.0` in place of `0`" : "")
end

# What Julia knows of a function's results before any call: a function that can return another number type is refused
# where the method is built. The model of `gradient` is left to its call: its text is the longest that a method calls,
# and compiled Julia hands it other arguments than the interpreter does. A kernel of ReactiveKernels is asked only where
# the type of its result is the author's word, the names in `hinted`: any other the build has from the kernel itself.
function _check_returned_types(program::ResolvedMethod, prototype::_Prototypes, gradient, hinted)
    seen = Set{Any}()
    _each_instruction(program.body) do x
        x isa _ResolvedCalling || return
        call = _resolved_call(program.graph, x)
        kernel = call.kernel
        kernel isa BlackBoxKernel ? kernel.name !== gradient :
            kernel isa PureKernel && any(n -> _local_name(n) in hinted, call.outputs) || return
        (kernel, call.inputs, call.outputs) in seen && return
        push!(seen, (kernel, call.inputs, call.outputs))
        held = _result_types(prototype, call.outputs)
        isnothing(held) && return
        T = _returned_type(kernel, Any[prototype(n) for n in call.inputs])
        other = _other_number_type(held, T)
        isnothing(other) || _refuse_result(kernel, call.outputs, other, "can return")
    end
end
Base.@nospecializeinfer function _returned_type(@nospecialize(kernel), args::Vector{Any})
    f = kernel isa BlackBoxKernel ? getfield(getfield(kernel, :native), :callable) : getfield(kernel, :prepared)
    Core.Compiler.return_type(f, Tuple{Any[typeof(a) for a in args]...})
end

# A function of a compiled workspace that can return another number type, with the check around it. The driver calls it
# like the function itself, so its text is the same with the check and without. `numbers` is an example of the result
# that keeps the numbers alone. The comparison goes by dispatch, so it costs nothing where Julia knows a type after all.
struct _NumbersChecked{F,P} <: Function
    call::F
    numbers::P
    kernel::Any
    outputs::Vector{Symbol}
end
@inline function (h::_NumbersChecked)(args::Vararg{Any,N}) where N
    result = h.call(args...)
    _numbers_alike(h.numbers, result) || _held_result(h.kernel, h.outputs, _number_types(h.numbers), result)
    result
end
_numbers_alone(@nospecialize(x)) = x isa Union{Tuple,NamedTuple} ? map(_numbers_alone, x) : isnothing(_number_types(x)) ? nothing : x
@inline _numbers_alike(::T, ::T) where T<:Number = true
@inline _numbers_alike(::Number, ::Number) = false
@inline _numbers_alike(numbers, value) = true
@inline _numbers_alike(numbers::Tuple{}, value::Tuple{}) = true
@inline _numbers_alike(numbers::Tuple, value::Union{Tuple,NamedTuple}) = nfields(numbers) != nfields(value) ||
    _numbers_alike(first(numbers), first(value)) && _numbers_alike(Base.tail(numbers), Base.tail(Tuple(value)))
@inline _numbers_alike(numbers::NamedTuple, value::Union{Tuple,NamedTuple}) = _numbers_alike(Tuple(numbers), Tuple(value))

# `f` as the workspace holds it. Only a call that makes numbers is asked, and only where inference leaves a type open.
Base.@nospecializeinfer function _julia_held(p, @nospecialize(kernel), @nospecialize(f), outputs::Vector{Symbol},
        inputs::Vector{Symbol}, slots)
    held = _result_types(name -> p.prototypes[name], outputs)
    isnothing(held) && return f
    examples = Any[p.prototypes[n] for n in outputs]
    types = Any[typeof(p.prototypes[n]) for n in inputs]
    # An `into!` function gets the place of its results first: nothing for a number, a bank for an array.
    if !isnothing(slots)
        banks = Any[typeof(_julia_buffer(x)) for x in examples]
        pushfirst!(types, length(banks) == 1 ? only(banks) : Tuple{banks...})
    end
    _numbers_known(held, Core.Compiler.return_type(f, Tuple{types...})) && return f
    numbers = _numbers_alone(length(examples) == 1 ? only(examples) : Tuple(examples))
    _NumbersChecked(f, numbers, kernel, outputs)
end

# What a function of Python is held to, as the module writes it: a number is its place and its dtype, a tuple or a
# record is a list of its fields under their names or places, and all else is `None`.
function _jax_numbers(e, @nospecialize(x), place)
    if x isa Union{Tuple,NamedTuple}
        isnothing(_number_types(x)) && return "None"
        return _jax_fields(Any[k => _jax_numbers(e, getfield(x, k), x isa NamedTuple ? "$place.$k" : "$place[$(k - 1)]")
            for k in (x isa NamedTuple ? keys(x) : eachindex(x))])
    end
    isnothing(_number_types(x)) ? "None" : "(" * _jax_name(place) * ", " * _jax_dtype_name(e, typeof(x)) * ")"
end
_jax_fields(fields) = "[" * join(("(" * (k isa Symbol ? _jax_name(k) : string(k - 1)) * ", " * v * ")" for (k, v) in fields), ", ") * "]"
# The result of a call of a function of `bindings`, checked while JAX traces it. The module says what it expects, as
# nothing knows what a function of Python returns before it runs. Without a prototype there is nothing to say.
function _jax_held_result(e, x, rhs)
    x.kernel isa BlackBoxKernel || return rhs
    outputs = _julia_names(x.outputs)
    prototype = name -> get(e.prototypes, name, nothing)
    isnothing(_result_types(prototype, outputs)) && return rhs
    held = length(outputs) == 1 ? _jax_numbers(e, prototype(only(outputs)), _value_said(only(outputs))) :
        _jax_fields(Any[i => _jax_numbers(e, prototype(n), _value_said(n)) for (i, n) in enumerate(outputs)])
    "_returned($rhs, $(_jax_name(x.kernel.name)), $held)"
end
const _JAX_RETURNED = """
def _returned(value, function, held):
    # A number that a function returns has the type of its prototype. A plain Python number, and a weakly typed
    # value of the same kind, count as that type. A random key and an array are no numbers.
    if isinstance(held, list):
        if isinstance(value, (tuple, list, dict)) and len(value) == len(held):
            for i, (key, child) in enumerate(held):
                _returned(value[key] if isinstance(value, dict) else value[i], function, child)
    elif held is not None and value is not None and jnp.ndim(value) == 0:
        place, expected = held
        expected, found = jax.dtypes.canonicalize_dtype(expected), jnp.result_type(value)
        if jnp.issubdtype(found, jax.dtypes.prng_key):
            return value
        kinds = [{'u': 'i'}.get(getattr(d, 'kind', None), getattr(d, 'kind', None)) for d in (expected, found)]
        weak = isinstance(value, (bool, int, float)) or getattr(value, 'weak_type', False)
        if found != expected and not (weak and kinds[0] == kinds[1]):
            raise TypeError(f'`{function}` returned a number of type {found} for `{place}`, and the prototype of '
                            f'`{place}` is of type {expected}. A number that a method makes has the type of its '
                            f'prototype. Convert the result: jnp.asarray(value, dtype=jnp.{expected})')
    return value
"""
