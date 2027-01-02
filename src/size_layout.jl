# ---- Arrays that are made from sizes ------------------------------------------
#
# `zeros(n)`, `ones(d, n)`, `fill(v, n)` and `zeros(size(x))` have a layout in the second pass, where the build knows each size as one of an
# array: a number of the text, `length(x)`, `size(x, k)`, or a sum, difference or product of these. The layout of a size
# is `0` and says nothing of its value, here as elsewhere, so the axis is taken from the array `x`, with its origin. At
# other examples it is that of the other `x`.
#
# A name stands for a size where each line that gives it a value gives the same one. Such a name is not looked up by its
# example: the rule of the equation takes the arrays that the size is read of for its operands too (`_SizedLayout`), so
# the build asks it again where one of them has another size. A name that is an input, that a loop counts up, or that two
# arms give different sizes is a number of the run, and there is no layout.
const _MADE_FROM_SIZES = (:zeros, :ones, :fill)
const _SIZES = Symbol("#sizes")

# The rule of an equation with the sizes that its names stand for: port => text. The text reads each array under the name
# of its quantity, `reads`, which are the operands after those of the equation itself.
struct _SizedLayout <: _EquationLayout
    own::_MathLayout
    sizes::Dict{Symbol,Any}
    reads::Vector{Symbol}
end
function (r::_SizedLayout)(args; again::Bool=false, arms=nothing)
    own = length(args) - length(r.reads)
    env = _math_values(r.own, args[1:own], again, arms)
    arrays = Dict{Symbol,Any}(zip(r.reads, args[own+1:end]))
    foreach(((port, size),) -> _know_size!(env, port, _size_axis(size, arrays, r.own.author)), r.sizes)
    results = Any[_layout_of_text(x, env, r.own.author) for x in r.own.expressions]
    length(results) == 1 ? only(results) : Tuple(results)
end
# The rule as the text has it, for what asks about the equation itself.
_own_rule(rule::_LayoutRule) = rule.infer isa _SizedLayout ?
    _LayoutRule(rule.inputs[1:end-length(rule.infer.reads)], rule.outputs, rule.infer.own) : rule
_equation_text(r::_SizedLayout, inputs, outputs) = _equation_text(r.own, inputs[1:end-length(r.reads)], outputs)

# The axis of the size that the text `x` gives, or `nothing`. Its count can be below zero on the way, as in `n - 5 + 6`.
function _size_axis(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    x isa Integer && !(x isa Bool) && return _NamedExtent(Int(x), Int(x))
    if x isa Symbol
        sizes = _sizes_of(env)
        return isnothing(sizes) ? nothing : get(sizes::Dict{Symbol,_NamedExtent}, x, nothing)
    end
    Meta.isexpr(x, :call) || return nothing
    fn, operands = _size_function(first(x.args), author), x.args[2:end]
    if fn in (Base.length, Base.lastindex) && length(operands) == 1
        a = _layout_expr(only(operands), env, author)
        a isa AbstractArray && return _extent(_flat_extent(a))
        return a isa Union{Tuple,NamedTuple} ? _NamedExtent(nfields(a), nfields(a)) : nothing
    elseif fn in (Base.size, Base.lastindex) && length(operands) == 2
        a, k = _layout_expr(first(operands), env, author), last(operands)
        a isa AbstractArray && k isa Int && k >= 1 || return nothing
        return k > ndims(a) ? _NamedExtent(1, 1) : _extent(axes(a)[k])
    elseif fn in (+, -, *) && length(operands) >= 2
        found = _size_axis(first(operands), env, author)
        for x in operands[2:end]
            other = _size_axis(x, env, author)
            (isnothing(found) || isnothing(other)) && return nothing
            found = _computed_extent(nameof(fn), found, other)
        end
        return found
    end
    nothing
end
function _computed_extent(op::Symbol, a::_NamedExtent, b::_NamedExtent)
    n = op === :+ ? a.count + b.count : op === :- ? a.count - b.count : a.count * b.count
    _NamedExtent(n, a.origin isa Int && b.origin isa Int ? n : _axis_calculation(op, a.origin, b.origin))
end
# What the name `f` of a call in a size stands for. A size that a name stands for holds the function itself (`_size_of`).
_size_function(@nospecialize(f), author::Module) = f isa Union{Symbol,Function} ? _layout_callee(author, f) :
    f isa GlobalRef ? _layout_callee(f.mod, f.name) : nothing

# `zeros(sizes...)`, `ones(sizes...)` and `fill(value, sizes...)` of Base.
function _layout_made(f::Symbol, operands, env::Dict{Symbol,Any}, author::Module)
    any(a -> Meta.isexpr(a, (:parameters, :kw)), operands) && return _unknown_layout
    value, sizes = 0.0, operands
    if f === :fill
        isempty(operands) && return _unknown_layout
        value, sizes = _layout_expr(first(operands), env, author), operands[2:end]
        value isa Number && isbitstype(typeof(value)) || return _unknown_layout
    end
    isempty(sizes) && return _unknown_layout
    ax = _axes_from_sizes(sizes, env, author)
    isnothing(ax) ? _unknown_layout : _array_example(typeof(value), ax, ())
end
# The axes that the sizes give an array, or `nothing`.
function _axes_from_sizes(sizes, env::Dict{Symbol,Any}, author::Module)
    # `zeros((d, n))`, and `zeros(size(x))`, which takes the axes of `x` over.
    if length(sizes) == 1 && Meta.isexpr(only(sizes), :tuple)
        sizes = only(sizes).args
    elseif length(sizes) == 1 && Meta.isexpr(only(sizes), :call, 2) && _size_function(first(only(sizes).args), author) === Base.size
        a = _layout_expr(last(only(sizes).args), env, author)
        return a isa AbstractArray ? axes(a) : nothing
    end
    ax = Any[]
    for x in sizes
        found = _size_axis(x, env, author)
        isnothing(found) || found.count < 0 ? (return nothing) : push!(ax, _plain_axis(found))
    end
    Tuple(ax)
end
# Whether `x` is written `a:b`.
_from_to(@nospecialize(x)) = Meta.isexpr(x, :call, 3) && first(x.args) in (:(:), GlobalRef(Base, :(:)), Base.Colon())
# Whether a shape in `x` follows from a size, so that the names which stand for one are to be looked up.
_makes_from_sizes(@nospecialize(x)) = x isa Expr && x.head ∉ (:quote, :inert) &&
    (x.head === :call && (f = first(x.args); (f isa GlobalRef ? f.name : f) in (_MADE_FROM_SIZES..., :reshape, :repeat, :I)) ||
     x.head === :ref && any(_from_to, x.args[2:end]) ||
     x.head === :comprehension && Meta.isexpr(only(x.args), :generator) &&
        any(a -> Meta.isexpr(a, :(=), 2) && _from_to(last(a.args)), only(x.args).args[2:end]) ||
     any(_makes_from_sizes, x.args))

# The rule with the sizes that the names in it stand for, as far as the lines written so far say it.
function _with_sizes(s, rule::_LayoutRule)
    math = rule.infer
    math isa _MathLayout && any(_makes_from_sizes, math.expressions) || return rule
    sizes, reads = Dict{Symbol,Any}(), Symbol[]
    for (port, n) in zip(math.ports, rule.inputs)
        size = _size_of(s, n)
        isnothing(size) || (sizes[port] = size; _size_reads!(reads, size))
    end
    isempty(sizes) ? rule : _LayoutRule((rule.inputs..., reads...), rule.outputs, _SizedLayout(math, sizes, reads))
end
_size_reads!(reads, @nospecialize(x)) = x isa Symbol ? x in reads || push!(reads, x) :
    x isa Expr ? foreach(a -> _size_reads!(reads, a), x.args) : nothing

# The size that the quantity `n` stands for, as a text that reads the quantities of arrays: a number, a call of `length` or
# `size`, or a calculation with them. `nothing` where a line gives the name anything else, or two lines do not agree.
# Every line that gives a quantity a value has a rule, or hands it an example (`_hand_example!`).
function _size_of(s, n::Symbol, open::Tuple=())
    layouts = s.layouts
    (n in s.entries || n in open || n in s.build.rounds) && return nothing
    found = nothing
    agrees(@nospecialize(size)) = !isnothing(size) && (isnothing(found) || found == size) && (found = size; true)
    for (name, example) in layouts.handed
        name === n || continue
        agrees(example isa Returns{Int} ? example.value : nothing) || return nothing
    end
    for rules in (layouts.asked, layouts.rules), rule in rules
        n in rule.outputs && !_goes_back(rule.infer) || continue
        agrees(_size_in_rule(s, rule, findfirst(==(n), rule.outputs)::Int, (open..., n))) || return nothing
    end
    found
end
# Whether each line that gives the quantity `n` a value makes an array from sizes, as `zeros(0)` and `fill(v, length(x))` do,
# or copies one that is made so.
function _all_from_sizes(s, n::Symbol, open::Tuple=())
    layouts = s.layouts
    (isnothing(layouts) || n in s.entries || n in open || any(h -> first(h) === n, layouts.handed)) && return false
    lines = Any[rule for rules in (layouts.asked, layouts.rules) for rule in rules if n in rule.outputs && !_goes_back(rule.infer)]
    !isempty(lines) && all(lines) do rule
        _gives_same(rule.infer) && return _all_from_sizes(s, only(rule.inputs), (open..., n))
        rule = _own_rule(rule)
        math = rule.infer
        math isa _MathLayout && length(math.expressions) == length(rule.outputs) || return false
        x = math.expressions[findfirst(==(n), rule.outputs)::Int]
        Meta.isexpr(x, :call) && _size_function(first(x.args), math.author) in (zeros, ones, fill)
    end
end
function _size_in_rule(s, rule::_LayoutRule, place::Int, open::Tuple)
    _gives_same(rule.infer) && return _size_of(s, only(rule.inputs), open)
    rule = _own_rule(rule)
    math = rule.infer
    math isa _MathLayout || return nothing
    names = Dict{Symbol,Symbol}(zip(math.ports, rule.inputs))
    length(math.expressions) == length(rule.outputs) && return _size_in_text(s, math.expressions[place], names, math, open)
    # `d, n = size(M)`.
    x = only(math.expressions)
    Meta.isexpr(x, :call, 2) && _size_function(first(x.args), math.author) === Base.size || return nothing
    array = _size_array(last(x.args), names)
    isnothing(array) ? nothing : Expr(:call, Base.size, array, place)
end
function _size_in_text(s, @nospecialize(x), names::Dict{Symbol,Symbol}, math::_MathLayout, open::Tuple)
    x isa Integer && !(x isa Bool) && return Int(x)
    x isa Symbol && return haskey(names, x) ? _size_of(s, names[x], open) : nothing
    Meta.isexpr(x, :call) || return nothing
    fn, operands = _size_function(first(x.args), math.author), x.args[2:end]
    if fn in (Base.length, Base.lastindex) && length(operands) == 1 ||
            fn in (Base.size, Base.lastindex) && length(operands) == 2 && last(operands) isa Int
        array = _size_array(first(operands), names)
        return isnothing(array) ? nothing : Expr(:call, fn, array, operands[2:end]...)
    elseif fn in (+, -, *) && length(operands) >= 2
        sizes = Any[_size_in_text(s, a, names, math, open) for a in operands]
        return any(isnothing, sizes) ? nothing : Expr(:call, fn, sizes...)
    end
    nothing
end
# The array `x`, a name, or a field or a numbered part of one, as a text that reads quantities.
function _size_array(@nospecialize(x), names::Dict{Symbol,Symbol})
    x isa Symbol && return get(names, x, nothing)
    Meta.isexpr(x, :., 2) && last(x.args) isa QuoteNode || Meta.isexpr(x, :ref, 2) && last(x.args) isa Int || return nothing
    of = _size_array(first(x.args), names)
    isnothing(of) ? nothing : Expr(x.head, of, last(x.args))
end

# ---- Parts between two sizes ----

# The names of an equation that stand for a size, each with its axis.
_sizes_of(env::Dict{Symbol,Any}) = get(env, _SIZES, nothing)
# From here on `name` stands for the size that the text `x` gives, or for no size. `env` is the caller's own.
function _know_size!(env::Dict{Symbol,Any}, name::Symbol, axis)
    held = _sizes_of(env)
    isnothing(held) && isnothing(axis) && return
    sizes = isnothing(held) ? Dict{Symbol,_NamedExtent}() : copy(held::Dict{Symbol,_NamedExtent})
    isnothing(axis) ? delete!(sizes, name) : (sizes[name] = axis)
    env[_SIZES] = sizes
    nothing
end

# The axis of `a:b` as the index of the axis `of` of an array, or `nothing` where it is no range between two sizes. `end` is
# the length of that axis, and so is `lastindex(x)`.
function _range_axis(@nospecialize(x), of, env::Dict{Symbol,Any}, author::Module)
    Meta.isexpr(x, :call, 3) && _size_function(first(x.args), author) === Base.Colon() || return nothing
    inner = copy(env)
    _know_size!(inner, :end, _extent(of))
    _know_size!(inner, :begin, _NamedExtent(1, 1))
    _axis_between(x, inner, author)
end
# The axis of `a:b`, where `a` and `b` are sizes.
function _axis_between(x::Expr, env::Dict{Symbol,Any}, author::Module)
    from, to = _size_axis(x.args[2], env, author), _size_axis(x.args[3], env, author)
    (isnothing(from) || isnothing(to)) && return nothing
    found = from.origin === 1 ? to : _computed_extent(:+, _computed_extent(:-, to, from), _NamedExtent(1, 1))
    # `a:b` with `b` below `a` has no entry, however far below it is. At other sizes that can be so where it is not here.
    found.origin isa Int ? _NamedExtent(max(0, found.count), max(0, found.count)) :
        _subtracts(found.origin) ? _NamedExtent(max(0, found.count), _axis_calculation(:max, 0, found.origin)) : found
end
_subtracts(@nospecialize(x)) = x isa _AxisCalculation && (x.op === :- || _subtracts(x.left) || _subtracts(x.right))
_plain_axis(x::_NamedExtent) = x.origin isa Int ? Base.OneTo(x.count) : x

# What the condition `x` of a choice says where it compares sizes, as `size(V, 2) == 0` and `length(x) > 1 && d != 0` do.
# `nothing` for any other condition, whose answer the run has.
function _size_answer(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    haskey(env, _SECOND_PASS) || return nothing
    x = _strip_block(x)
    if Meta.isexpr(x, (:&&, :||), 2)
        # One `false` decides `&&` and one `true` decides `||`, whatever the other part says.
        a, b, one = _size_answer(x.args[1], env, author), _size_answer(x.args[2], env, author), x.head === :||
        return a === one || b === one ? one : isnothing(a) || isnothing(b) ? nothing : !one
    end
    Meta.isexpr(x, :call) || return nothing
    fn, operands = _size_function(first(x.args), author), x.args[2:end]
    if fn === (!) && length(operands) == 1
        found = _size_answer(only(operands), env, author)
        return isnothing(found) ? nothing : !found
    end
    fn in (==, !=, <, <=, >, >=, ===, !==) && length(operands) == 2 || return nothing
    a, b = _size_axis(first(operands), env, author), _size_axis(last(operands), env, author)
    isnothing(a) || isnothing(b) ? nothing : fn(a.count, b.count)::Bool
end

# `reshape(x, sizes...)`.
function _reshaped_layout(operands, env::Dict{Symbol,Any}, author::Module)
    length(operands) >= 2 || return _unknown_layout
    x = _layout_expr(first(operands), env, author)
    x isa AbstractArray || return _unknown_layout
    T, whole = eltype(typeof(x)), _flat_extent(x)
    sizes = operands[2:end]
    # One `:` beside literal ones.
    free = findall(==(Symbol(":")), sizes)
    if length(free) == 1
        all(i -> i == only(free) || sizes[i] === 1, eachindex(sizes)) || return _unknown_layout
        return _array_example(T, Tuple(Any[i == only(free) ? whole : Base.OneTo(1) for i in eachindex(sizes)]), ())
    end
    ax = _axes_from_sizes(sizes, env, author)
    isnothing(ax) && return _unknown_layout
    prod(length, ax) == length(whole) || throw(DimensionMismatch("`reshape` of $(length(whole)) entries to $(join(map(length, ax), "×"))"))
    _array_example(T, ax, ())
end
# `repeat(x, sizes...)`, with a size for each axis of `x` or more. The keywords `inner` and `outer` have no layout.
function _repeated_layout(operands, env::Dict{Symbol,Any}, author::Module)
    length(operands) >= 2 && !any(a -> Meta.isexpr(a, (:parameters, :kw)), operands) || return _unknown_layout
    x = _layout_expr(first(operands), env, author)
    x isa AbstractVecOrMat && length(operands) - 1 >= ndims(x) || return _unknown_layout
    ax = Any[]
    for (k, size) in enumerate(operands[2:end])
        times = _size_axis(size, env, author)
        isnothing(times) || times.count < 0 ? (return _unknown_layout) :
            push!(ax, _plain_axis(k > ndims(x) ? times : _computed_extent(:*, _extent(axes(x, k)), times)))
    end
    _array_example(_layout_eltype(x), Tuple(ax), ())
end
