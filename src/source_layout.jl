# These rules propagate exemplars. They inspect array axes, tuple fields and
# Julia's inferred scalar result types, without evaluating an authored recipe.
# A rule takes its operand exemplars as one `Vector{Any}`, and these functions
# read exemplars as `@nospecialize`: one compiled copy serves every layout.
#
# For a new rule: an exemplar has no type that Julia knows where the rule is
# compiled, so the rule asks `isa` first and calls nothing on the exemplar that
# another package defines for its own types. The element type is asked of the
# type (`_layout_eltype`, `eltype(typeof(x))`) and never of the value. A call
# of `eltype`, `eachindex`, `axes` or `similar` on the exemplar is dropped from
# the package image when such a package loads, and `test/image_invalidation.jl`
# fails on it by the name of the rule.
struct _LayoutRule
    inputs::Tuple
    outputs::Tuple
    infer::Function
end
_layout_tuple(args) = Tuple(args)
# The rule of an equation, or of the equations of a kernel: it reads the text of
# their right sides. It takes the keyword `again`, for the second pass below.
abstract type _EquationLayout <: Function end

struct _SourceLayouts
    values::Dict{Symbol,Any}
    rules::Vector{_LayoutRule}
    # The example of an input whose name a value of a routine has too, as `result` or `value`, which the lowering gives:
    # the input and its example, under the quantity of that value (`_kernel_expanded`). The two have nothing to do with
    # each other, so the example is asked only where no equation gives the value a layout: that of an opaque result, say.
    spares::Dict{Symbol,Pair{Symbol,Any}}
    # The layouts that the build was told by such an example while the bodies were built (`_layout_found`), each with
    # the input that the example is of. At the end the quantity must have that layout.
    told::Dict{Symbol,Pair{Symbol,Any}}
end
_SourceLayouts(values, rules) = _SourceLayouts(values, rules, Dict{Symbol,Pair{Symbol,Any}}(), Dict{Symbol,Pair{Symbol,Any}}())

struct _SourcePorts
    types::Dict{Symbol,Any}
    ports::Tuple
    names::Tuple
end
_port_types(types) = types
_port_types(p::_SourcePorts) = NamedTuple{p.ports}(map(n -> p.types[n], p.names))

# The ports of a kernel that runs at every slice of a last axis: a flagged port
# takes one slice of its quantity.
struct _SlicePorts
    whole::_SourcePorts
    mapped::Tuple{Vararg{Bool}}
end
_slice_type(@nospecialize(T)) = T
_slice_type(::Type{<:AbstractVector{T}}) where {T} = T
_slice_type(::Type{<:AbstractArray{T,N}}) where {T,N} = Array{T,N-1}
_slice_ports(p::_SourcePorts, mapped) = _SlicePorts(p, mapped)
_slice_ports(types::NamedTuple, mapped) =
    NamedTuple{keys(types)}(map((T, m) -> m ? _slice_type(T) : T, Tuple(types), mapped))
_port_types(p::_SlicePorts) = _slice_ports(_port_types(p.whole), p.mapped)

struct _UnknownLayout end
const _unknown_layout = _UnknownLayout()
function _layout_known(@nospecialize(x))
    x isa Union{Tuple,NamedTuple} || return x !== _unknown_layout
    for i in 1:nfields(x)
        _layout_known(getfield(x,i)) || return false
    end
    true
end

# The element type is asked of the type. Packages define `eltype` for values of
# their own types, and a call of `eltype` on a value of unknown type is dropped
# from the package image when such a package loads (`test/image_invalidation.jl`).
function _same_layout(@nospecialize(a), @nospecialize(b))
    if a isa AbstractArray && b isa AbstractArray
        return eltype(typeof(a)) === eltype(typeof(b)) && axes(a) == axes(b)
    elseif a isa LinearAlgebra.Cholesky && b isa LinearAlgebra.Cholesky
        return typeof(a) === typeof(b) && axes(a.factors) == axes(b.factors) && a.uplo == b.uplo
    elseif (a isa Tuple && b isa Tuple) || (a isa NamedTuple && b isa NamedTuple)
        nfields(a) == nfields(b) || return false
        a isa NamedTuple && fieldnames(typeof(a)) != fieldnames(typeof(b)) && return false
        for i in 1:nfields(a)
            _same_layout(getfield(a,i), getfield(b,i)) || return false
        end
        return true
    end
    typeof(a) === typeof(b)
end

function _record_layout!(s, name::Symbol, @nospecialize(value))
    layouts = s.layouts.values
    if haskey(layouts, name)
        _same_layout(layouts[name], value) || throw(ArgumentError(
            "inconsistent sampler layout for $name: $(typeof(layouts[name])) and $(typeof(value)) must agree in type and array axes"))
        return false
    end
    layouts[name] = value
    s.types[name] = typeof(value)
    true
end

# The type of the quantity `x` as far as it is known while the bodies are built. For a quantity with a spare example it is
# that of the layout which the equations written so far give, and where none gives one, that of the example.
function _type_so_far(s, x::Symbol)
    haskey(s.types, x) && return s.types[x]
    isnothing(s.layouts) || !haskey(s.layouts.spares, x) && return Any
    found = _layout_found(s, x)
    isnothing(found) ? Any : typeof(something(found))
end
# `to` is a copy of `from`: it has its type where that is known, and else its spare example.
function _same_type!(s, to::Symbol, from::Symbol)
    if haskey(s.types, from)
        s.types[to] = s.types[from]
    elseif !isnothing(s.layouts) && haskey(s.layouts.spares, from)
        s.layouts.spares[to] = s.layouts.spares[from]
    end
    nothing
end
# The next of the names `among` that takes its spare example, where no rule can go on. It has no layout in `found`, and
# none of the `waiting` rules can still say what its value is (`_can_still_come`). Both the build, which decides by such
# an example while the bodies are built (`_layout_found`), and the end (`_resolve_layouts!`) choose here.
function _next_spare(s, among, found::Dict{Symbol,Any}, waiting)
    spares = s.layouts.spares
    isempty(spares) && return nothing
    left = Symbol[n for n in keys(spares) if n in among && !haskey(found, n)]
    isempty(left) && return nothing
    sort!(left; by=n -> (get(s.index, n, typemax(Int)), n))
    rules = collect(_LayoutRule, waiting)
    for n in left
        names = _names_of_value(s, n, found)
        _can_still_come(names, rules, found) && continue
        _check_one_example(s, n, (m for m in left if m in names))
        return n
    end
    nothing
end
# Whether one of the waiting `rules` can still give the value with these `names` a layout: what it waits for comes with a
# later equation, or from such a rule. A rule that waits for the value itself never can, as that of the second line in
# `noise = f(x); noise = 2 .* noise`, also where other values stand between the two.
function _can_still_come(names::Set{Symbol}, rules::Vector{_LayoutRule}, found::Dict{Symbol,Any})
    given, reached = Set{Symbol}(n for rule in rules for n in rule.outputs), Set{Symbol}()
    comes(n) = haskey(found, n) || (n ∉ names && (n ∉ given || n in reached))
    while true
        before = length(reached)
        for rule in rules
            all(comes, rule.inputs) || continue
            isdisjoint(rule.outputs, names) || return true
            union!(reached, rule.outputs)
        end
        length(reached) == before && return false
    end
end
# The names that the value of `name` has by the copies of the text (`_source_copy`), as far as they have no layout yet.
function _names_of_value(s, name::Symbol, found::Dict{Symbol,Any})
    names, pending = Set{Symbol}((name,)), [name]
    while !isempty(pending)
        at = pop!(pending)
        for rule in s.layouts.rules
            rule.infer === only || continue
            ends = (only(rule.inputs), only(rule.outputs))
            at in ends || continue
            for n in ends
                n in names || haskey(found, n) || (push!(names, n); push!(pending, n))
            end
        end
    end
    names
end
const _NAME_THE_VALUE = "Give the value a name that no input has, as in `drawn = f(x)`, also where a method returns it, " *
    "and give its example by that name, `hints=(; drawn=...)`"
# `others` are names of the value of `name`, each with the example of an input. Where these differ, none says what the
# value is.
function _check_one_example(s, name::Symbol, others)
    input, example = s.layouts.spares[name]
    for n in others
        other, differs = s.layouts.spares[n]
        _same_layout(example, differs) || throw(ArgumentError("the build finds no layout for a value of the text, as that " *
            "of a call which it cannot look into, and the names of the value are those of the inputs `$input` and `$other`, " *
            "whose examples differ: `$(summary(example))` and `$(summary(differs))`. $_NAME_THE_VALUE"))
    end
end
# `value` is the layout that the equations give the quantity `name`. What the build was told of it before, by an example,
# decided how a line is read, so it has to be the same.
function _check_told(s, name::Symbol, @nospecialize(value))
    haskey(s.layouts.told, name) || return
    input, example = s.layouts.told[name]
    _same_layout(example, value) || throw(ArgumentError("a line of the text was read by the example of the input `$input`, " *
        "`$(summary(example))`, since a value that it reads has that name and no layout of its own there, and another line " *
        "says that the value is `$(summary(value))`. $_NAME_THE_VALUE"))
end

Base.@nospecializeinfer function _layout_rule!(@nospecialize(infer), s, @nospecialize(outputs::Tuple), @nospecialize(inputs::Tuple))
    isnothing(s.layouts) || push!(s.layouts.rules, _LayoutRule(inputs, outputs, infer))
    nothing
end

# There are two passes. The first asks each rule once, when the layouts of its
# operands are known. A few forms of an equation have a layout in the second
# pass only (`_layout_call_more`), and only a source that the first pass leaves
# with a name without a layout gets there. So a method that is built without
# those forms keeps its layouts, its refusals and its build time. `welford`, for
# one, has a sum of outer products whose shape the first pass has from the field
# that it updates, and nothing compares it with the equation's own.
#
# How often an equation was asked again, over all builds of the session. The
# tests hold that a method which the first pass can build asks none.
const _LAYOUTS_ASKED_AGAIN = Threads.Atomic{Int}(0)

function _ask_again(rule::_LayoutRule, values::Dict{Symbol,Any})
    Threads.atomic_add!(_LAYOUTS_ASKED_AGAIN, 1)
    rule.infer(Any[values[n] for n in rule.inputs]; again=true)
end

# A composed fragment can mention a quantity before the caller supplies its
# equation. Wake a rule once all its operand layouts are known, in either order.
function _resolve_layouts!(s)
    layouts = s.layouts
    isnothing(layouts) && return
    waiting = Dict{Symbol,Vector{Int}}()
    missing = zeros(Int, length(layouts.rules))
    ready = Int[]
    for (i, rule) in enumerate(layouts.rules)
        for n in rule.inputs
            haskey(layouts.values,n) && continue
            push!(get!(Vector{Int}, waiting, n), i)
            missing[i] += 1
        end
        iszero(missing[i]) && push!(ready, i)
    end
    foreach(n -> haskey(layouts.values,n) && _check_told(s,n,layouts.values[n]), keys(layouts.told))
    _follow_layouts!(s, waiting, missing, ready)
    absent = [q.name for q in s.quantities if !haskey(layouts.values,q.name)]
    if !isempty(absent)
        _more_layouts!(s, waiting, missing, ready)
        filter!(n -> !haskey(layouts.values, n), absent)
    end
    isempty(absent) || _refuse_absent(s, layouts.rules, missing, absent)
    empty!(layouts.rules)
    empty!(layouts.spares)
    empty!(layouts.told)
    nothing
end

# An equation as its text has it, for a refusal; nothing for a rule that has no text of its own.
# `inputs` and `outputs` are the quantities that it reads and gives.
_equation_text(@nospecialize(infer), inputs, outputs) = nothing
# A result with a name of the build's own is shown without it. `_` is no name of a quantity: a refusal gives it for a
# result that the text drops (`_text_name`).
_equation_text(outputs, right::String) = all(n -> n === :_ || _plain_name(n), outputs) ? "$(join(outputs, ", ")) = $right" : right

# The one refusal of a name without a layout, for every function that builds a
# method. It shows an equation that the build has every operand of and no answer
# for. The first way out works in every update; `hints` is not taken by each
# of those functions, and a builder of a sampler that takes observers has none.
# - The names are shown as the text has them, and a value without a name in the text by its words (`_said_bare`).
# - The ways out are written for one of the names, with what the author can type (`_ways_out`).
function _refuse_absent(s, rules, missing::Vector{Int}, absent::Vector{Symbol})
    name, shown = first(absent), "any of these names"
    length(absent) == 1 && (shown = "this name")
    for (i, rule) in enumerate(rules)
        iszero(missing[i]) || continue
        at = findfirst(in(absent), rule.outputs)
        text = isnothing(at) ? nothing : _equation_text(rule.infer, rule.inputs, map(n -> _text_name(s, n), rule.outputs))
        text isa String || continue
        name, shown = rule.outputs[at], "the result of `$text`"
        break
    end
    # Two calls of one update keep an argument each, and the words for both are the same: they are said once.
    listed = join(unique!(map(n -> _said_bare(s, n), absent)), ", ")
    throw(ArgumentError("cannot infer sampler layout for $listed: the build knows no shape for $shown. $(_ways_out(s, name))"))
end
# The ways out of that refusal for the quantity `name`. Each is written with a name that the author can type at the
# place that the words say.
# - A quantity that no call of an update named is the state's or the built method's: an earlier line of an update
#   starts it, and an example in `hints` under its name is its own.
# - A name that the author wrote in an update which the method calls is a name of that update's text, so the words
#   say in whose text the earlier line goes. An example in `hints` under the name reaches the value
#   (`_kernel_expand`), unless an input of the build has that name: the example under it is then the input's.
# - Any other value of a called update has no name in the text: a kept argument, a value of an expression. No key
#   of `hints` that the author could know reaches it, so the words give the first way alone, for a name that the
#   author gives the value.
function _ways_out(s, name::Symbol)
    update = _said_update(s, name)
    hinted(given) = "Where the function that builds the method takes `hints`, an example of the value does it too: " *
        "`hints=(; $given=value)`"
    if isnothing(update)
        given = _plain_name(name) ? name : :name
        return "In an update, an earlier line can start the name from a value whose shape is known, as " *
            "`$given = zero(x)` does. " * hinted(given)
    end
    said = get(s.build.said, name, nothing)
    if said isa Symbol && said !== :_
        earlier = "In the text of `$update`, an earlier line can start the name from a value whose shape is known, as " *
            "`$said = zero(x)` does"
        return said in s.entries ? earlier : earlier * ". " * hinted(said)
    end
    "In the text of `$update`, the value can have a name, which an earlier line starts from a value whose shape is " *
        "known, as `name = zero(x)` does"
end

# Record the layouts that `rule` gives, and wake the rules that waited for them.
function _take_layouts!(s, rule::_LayoutRule, @nospecialize(result), waiting, missing, ready)
    result === _unknown_layout && return
    values = length(rule.outputs) == 1 ? (result,) : result
    values isa Tuple && length(values) == length(rule.outputs) ||
        throw(DimensionMismatch("sampler layout result for $(rule.outputs)"))
    for (n,value) in zip(rule.outputs,values)
        _layout_known(value) && _give_layout!(s, n, value, waiting, missing, ready)
    end
end
# A layout that is new wakes the rules that waited for it. Where the build was told the layout of `n` before, by an
# example, it is that one (`_check_told`).
function _give_layout!(s, n::Symbol, @nospecialize(value), waiting, missing, ready)
    _check_told(s,n,value)
    _record_layout!(s,n,value) || return
    for i in get(waiting,n,())
        missing[i] -= 1
        iszero(missing[i]) && push!(ready,i)
    end
end

# The first pass, from the rules that are `ready`.
function _follow_layouts!(s, waiting, missing, ready)
    layouts = s.layouts
    while !isempty(ready)
        rule = layouts.rules[pop!(ready)]
        _take_layouts!(s, rule, rule.infer(Any[layouts.values[n] for n in rule.inputs]), waiting, missing, ready)
    end
end

# The second pass: an equation whose operands have a layout and whose result has
# none is asked again. What one of them gives is followed by the rules of the
# first pass before the next one is asked. Where none is left to ask, a value
# that has the name of an input takes that input's example (`_next_spare`), and
# the rules go on from there. So an equation of the value comes before the
# example of an input that has nothing to do with it.
function _more_layouts!(s, waiting, missing, ready)
    rules, values = s.layouts.rules, s.layouts.values
    asked = falses(length(rules))
    by_name = Tuple{_LayoutRule,Tuple{Vararg{Symbol}}}[]
    while true
        k = findfirst(eachindex(rules)) do i
            !asked[i] && iszero(missing[i]) && rules[i].infer isa _EquationLayout &&
                any(n -> !haskey(values, n), rules[i].outputs)
        end
        if isnothing(k)
            n = _next_spare(s, keys(s.index), values, (rule for (i,rule) in enumerate(rules) if missing[i] > 0))
            isnothing(n) && break
            _give_layout!(s, n, last(s.layouts.spares[n]), waiting, missing, ready)
            _follow_layouts!(s, waiting, missing, ready)
            continue
        end
        asked[k] = true
        result = _ask_again(rules[k], values)
        if result isa NamedTuple && length(rules[k].outputs) > 1
            push!(by_name, (rules[k], fieldnames(typeof(result))))
            continue
        end
        _take_layouts!(s, rules[k], result, waiting, missing, ready)
        _follow_layouts!(s, waiting, missing, ready)
    end
    # `a, b = f(x)` takes a plain tuple apart, and values under names have no shape there. Where each name on the
    # left has its shape from another line, nothing is asked of such a result, and the text is built as up to 0.1.95.
    for (rule, names) in by_name
        lacking = Symbol[n for n in rule.outputs if !haskey(values, n)]
        isempty(lacking) || _refuse_by_place(s, rule, names, lacking)
    end
end

# `lacking` are the names on the left that have no shape, shown as the text has them (`_text_name`): a name of an
# update has a name of the build's, with a `!` in the update's name and without one, and a `_` on the left has the
# name `dropped` from the lowering, with a number where the update has several (`_lower_assignment!`). A name
# `dropped` that the author wrote is shown as it is. A value on the left that has no name in the text is said in
# words, and the line is then shown without its left side.
# The words name two forms. `r = f(x)` with `r.low` is built wherever the line stands. `(; low, high) = f(x)`
# assigns the names `low` and `high`:
# - where a name on the left is the state's, the line stands in a method with `!`, and the form writes the state's
#   field of such a name, which the words say;
# - where the names on the left are those of an update that the method calls and that owns its names, the form
#   assigns names of that update and writes no field of the state, so the words do not say that it does. In a
#   method without `!` it is refused where the state is defined if the state carries one of the names
#   (`_kr_check_carried`). So the words leave the form out where a state of the build has one of them
#   (`_states_have`).
function _refuse_by_place(s, rule::_LayoutRule, names, lacking::Vector{Symbol})
    text = something(_equation_text(rule.infer, rule.inputs, map(n -> _text_name(s, n), rule.outputs)), "a, b = ...")
    listed = join(names, ", ")
    by_name = ". `(; $listed) = f(x)` takes them by name too"
    more = any(n -> isnothing(_said_update(s, n)), rule.outputs) ?
        by_name * ", and where the state has a field of one of these names, it writes that field" :
        _states_have(s, names) ? "" : by_name
    throw(ArgumentError("cannot infer sampler layout for $(join(map(n -> _said_bare(s, n), lacking), ", ")): the right side of " *
        "`$text` has its values under the names $listed, and names on the left with a comma between them take values " *
        "by their place. Keep the values under one name and read each by its name, as in `r = f(x)` and " *
        "`r.$(first(names))`$more"))
end
# Whether a state of the build has one of `names`, as an input or as a name that its texts assign: a state that
# the method is built from, or one that such a state holds, whose methods are built with it. That is every name
# which such a state carries, and with them the names that only its methods with `!` give.
function _states_have(s, names)
    has(state) = state isa _KernelState &&
        any(n -> n in getfield(state, :inputs) || n in getfield(state, :fields), names)
    states = s.build.states
    for i in 1:nfields(states)
        has(getfield(states, i)) && return true
    end
    any(held -> has(last(held).state), s.build.held_states)
end

# The layout of `name` as far as the equations written so far give it, or
# `nothing`. A read `x[i]` asks, before all layouts are resolved, whether `i`
# is one index or a vector of them (`_source_read`). An answer by a spare
# example is kept in `told`; nothing else is recorded. An index that the first
# pass has no layout for is asked again, as above: read as one index, a vector
# of them would give a number.
function _layout_so_far(s, name::Symbol)
    found = _layout_found(s, name; again=true)
    isnothing(found) ? nothing : something(found)
end
# The same in `Some`, since the example of a part that is not there is `nothing`,
# and by the rules of the first pass alone unless `again` says otherwise. A value
# that no rule gives a layout takes its spare example after that (`_next_spare`).
function _layout_found(s, name::Symbol; again::Bool=false)
    layouts = s.layouts
    isnothing(layouts) && return nothing
    haskey(layouts.values, name) && return Some(layouts.values[name])
    # The rules that `name` can follow from, then the layouts they give.
    rules, pending, seen = _LayoutRule[], [name], Set{Symbol}()
    while !isempty(pending)
        n = pop!(pending)
        (haskey(layouts.values, n) || n in seen) && continue
        push!(seen, n)
        for rule in layouts.rules
            n in rule.outputs && !(rule in rules) || continue
            push!(rules, rule)
            append!(pending, rule.inputs)
        end
    end
    found, unanswered, input = copy(layouts.values), _LayoutRule[], nothing
    while !haskey(found, name)
        k = findfirst(rule -> all(n -> haskey(found, n), rule.inputs), rules)
        if !isnothing(k)
            rule = popat!(rules, k)
            result = rule.infer(Any[found[n] for n in rule.inputs])
            _layout_known(result) || !(rule.infer isa _EquationLayout) || push!(unanswered, rule)
        elseif again && !isempty(unanswered)
            rule = popfirst!(unanswered)
            # Another equation may have given its results by now, as in `_more_layouts!`.
            all(n -> haskey(found, n), rule.outputs) && continue
            result = _ask_again(rule, found)
        else
            # No rule can go on, and no equation is left that `again` asks once more: the example of an input whose
            # name the value has, as at the end (`_more_layouts!`).
            n = _next_spare(s, seen, found, rules)
            isnothing(n) && return nothing
            input, found[n] = layouts.spares[n]
            continue
        end
        result === _unknown_layout && continue
        values = length(rule.outputs) == 1 ? (result,) : result
        values isa Tuple && length(values) == length(rule.outputs) || continue
        for (n, value) in zip(rule.outputs, values)
            _layout_known(value) && get!(found, n, value)
        end
    end
    isnothing(input) || get!(layouts.told, name, input => found[name])
    Some(found[name])
end

"""Return the fixed-shape exemplars of an input-based method source in graph order."""
function method_prototypes(s)
    isnothing(s.layouts) && throw(ArgumentError("method_prototypes requires MethodSource(; inputs, hints)"))
    _resolve_layouts!(s)
    (; (q.name => s.layouts.values[q.name] for q in s.quantities)...)
end

# The layout of every value of an input-based source that is not an entry
# input, with the element type and size of an array in place of the array. A
# method built at a small example keeps them on its graph, for a caller that
# sizes the same values for other entry values.
function method_layouts(s)
    isnothing(s.layouts) && return nothing
    _resolve_layouts!(s)
    shared = Base.IdSet{Any}()
    Dict{Symbol,Any}(q.name => _compact_exemplar(s.layouts.values[q.name], shared)
        for q in s.quantities if q.name ∉ s.entries)
end

# The type of every entry input of an input-based source at its example. The
# source has it from the example itself (`_record_layout!`), for the inputs
# that the builder's caller added too (`_add_inputs!`), so it is there for an
# entry that no kernel takes, as a flag that a text reads as a bare condition.
function method_entry_types(s)
    isnothing(s.layouts) && return nothing
    Dict{Symbol,Any}(n => s.types[n] for n in s.entries if haskey(s.types, n))
end

function _array_example(T, ax, args)
    for a in args
        a isa AbstractArray && eltype(typeof(a)) === T && axes(a) == ax && return a
    end
    similar(Array{T}, ax)
end

_layout_eltype(@nospecialize(x)) = x isa AbstractArray ? eltype(typeof(x)) : typeof(x)

function _product_example(@nospecialize(a), @nospecialize(b))
    a isa AbstractMatrix && b isa Union{AbstractMatrix,AbstractVector} || return _unknown_layout
    axes(a,2) == axes(b,1) || throw(DimensionMismatch("sampler matrix product contracted axes"))
    ax = b isa AbstractVector ? (axes(a,1),) : (axes(a,1), axes(b,2))
    T = Base.promote_op(*, typeof(a), typeof(b))
    T <: AbstractArray && isconcretetype(eltype(T)) || return _unknown_layout
    _array_example(eltype(T),ax,(a,b))
end

function _layout_pure_scalar(@nospecialize(f), ts)
    all(t -> t <: Number, ts) || return nothing
    T, _ = _pure_scalar(f, ts)
    !isnothing(T) && isbitstype(T) && T <: Number ? T : nothing
end

# What the name `op` of a call stands for in a text of the module `author`. A
# name that the module gives a value itself is never Base's, also where it is
# no constant, as the name of a kernel is not. Then there is no answer here,
# and a kernel is asked for its own layout (`_layout_call_more`).
function _layout_callee(author, op)
    if isdefined(author, op)
        isconst(author, op) ? getglobal(author, op) : nothing
    elseif op in (:dot, :cholesky, :logdet, :Symmetric, :transpose, :adjoint, :diag, :norm) && isdefined(LinearAlgebra, op)
        getglobal(LinearAlgebra, op)
    elseif isdefined(Base, op)
        getglobal(Base, op)
    end
end

function _layout_call(author, op, args::Vector{Any}, broadcasted)
    fn = _layout_callee(author, op)
    fn isa Function || fn isa Type || return _unknown_layout
    if !broadcasted && length(args) == 2 && all(a -> a isa Integer, args)
        # ReactiveKernels' counter-based draws: one value for a key and a counter.
        fn in (ReactiveKernels.random_uniform, ReactiveKernels.random_normal) && return 0.0
        fn === ReactiveKernels.random_bool && return false
        fn === ReactiveKernels.random_fold && return zero(Int64)
    end
    !broadcasted && fn === ReactiveKernels.random_index && length(args) == 3 && all(a -> a isa Integer, args) &&
        return zero(Int64)
    if !broadcasted && fn === LinearAlgebra.cholesky && length(args) == 1
        a = only(args)
        mat = a isa LinearAlgebra.Symmetric ? parent(a) : a
        mat isa Matrix{<:Union{Float32,Float64}} || return _unknown_layout
        size(mat,1) == size(mat,2) || throw(DimensionMismatch("Cholesky requires a square matrix"))
        # Only the representation and axes are needed. In particular, never
        # factor an input or inspect its numerical values to build a sampler.
        return LinearAlgebra.Cholesky(similar(mat), 'U', 0)
    elseif !broadcasted && fn === LinearAlgebra.Symmetric && length(args) in (1, 2) && first(args) isa Matrix
        m = first(args)
        size(m,1) == size(m,2) || throw(DimensionMismatch("Symmetric requires a square matrix"))
        return LinearAlgebra.Symmetric(m)
    elseif !broadcasted && (fn === LinearAlgebra.transpose || fn === LinearAlgebra.adjoint) &&
            length(args) == 1 && only(args) isa AbstractVecOrMat
        a = only(args)
        ax = a isa AbstractVector ? (Base.OneTo(1), axes(a, 1)) : (axes(a, 2), axes(a, 1))
        return _array_example(eltype(a), ax, ())
    elseif !broadcasted && (fn === Base.zero || fn === Base.copy || fn === Base.similar) &&
            length(args) == 1 && only(args) isa AbstractArray
        return only(args)
    elseif !broadcasted && fn === Base.oftype && length(args) == 2 &&
            first(args) isa AbstractArray && last(args) isa AbstractArray
        axes(first(args)) == axes(last(args)) || return _unknown_layout
        return first(args)
    elseif !broadcasted && fn === Base.size && length(args) in (1, 2) &&
            first(args) isa AbstractArray && (length(args) == 1 || last(args) isa Integer)
        # An array's size is an Int, or a tuple of them; like `length` below,
        # its layout is only its type. JAX emission keeps the value static.
        return length(args) == 1 ? map(zero, size(first(args))) : zero(Int)
    elseif !broadcasted && fn === Base.vec && length(args) == 1 && only(args) isa AbstractArray
        a = only(args)
        return _array_example(eltype(a), (Base.OneTo(length(a)),), (a,))
    elseif !broadcasted && fn === LinearAlgebra.diag && length(args) == 1 && only(args) isa AbstractMatrix
        a = only(args)
        return _array_example(eltype(a), (Base.OneTo(min(size(a, 1), size(a, 2))),), ())
    elseif !broadcasted && fn === LinearAlgebra.logdet && length(args) == 1 && only(args) isa LinearAlgebra.Cholesky
        return zero(eltype(only(args)))
    elseif !broadcasted && fn === (\) && length(args) == 2 && first(args) isa LinearAlgebra.Cholesky
        factor, rhs = args
        rhs isa Union{Vector,Matrix} && eltype(rhs) === eltype(factor) || return _unknown_layout
        size(factor,1) == size(rhs,1) || throw(DimensionMismatch("Cholesky solve right-hand side"))
        return rhs
    elseif !broadcasted && fn === LinearAlgebra.dot && length(args) == 2 && all(x -> x isa AbstractArray, args)
        length(args[1]) == length(args[2]) || throw(DimensionMismatch("sampler dot product lengths"))
        T = Base.promote_op(LinearAlgebra.dot, typeof.(args)...)
        return isconcretetype(T) && T <: Number ? zero(T) : _unknown_layout
    elseif !broadcasted && fn in (Base.sum,Base.prod,Base.maximum,Base.minimum,Base.all,Base.any,Base.length,LinearAlgebra.norm) && length(args) == 1
        a = only(args)
        a isa AbstractArray || return _unknown_layout
        T = Base.promote_op(fn, typeof(a))
        return isconcretetype(T) && T <: Number ? zero(T) : _unknown_layout
    end
    fn isa Function || return _unknown_layout
    if !broadcasted && fn === Base.ifelse && length(args) == 3
        args[1] isa Bool || return _unknown_layout
        _same_layout(args[2],args[3]) || throw(ArgumentError("sampler ifelse branches must have matching layouts"))
        return args[2]
    end
    arrays = filter(a -> a isa AbstractArray, args)
    ts = Any[_layout_eltype(a) for a in args]
    T = _layout_pure_scalar(fn, ts)
    isnothing(T) && return _unknown_layout
    isempty(arrays) && return zero(T)
    if broadcasted
        # Every other operand is a number, which has no axes to combine.
        return _array_example(T, Base.Broadcast.combine_axes(arrays...), args)
    elseif fn === (*) && length(arrays) == 2 && length(args) == 2
        return _product_example(args...)
    elseif fn in ((+),(-)) && length(arrays) == length(args)
        ax = axes(first(arrays))
        all(a -> axes(a) == ax, arrays) || throw(DimensionMismatch("sampler array addition or subtraction axes"))
        return _array_example(T, ax, args)
    elseif length(args) == 2 && length(arrays) == 1 && (fn === (*) || (fn === (/) && first(args) isa AbstractArray))
        return _array_example(T, axes(only(arrays)), args)
    end
    _unknown_layout
end

# The forms that have a layout in the second pass only (`_resolve_layouts!`).
# It is asked where `_layout_call` has no answer.
function _layout_call_more(author, op, args::Vector{Any}, broadcasted)
    fn = _layout_callee(author, op)
    broadcasted && return _unknown_layout
    # `_layout_callee` has no answer for a kernel, whose name is no constant of its module.
    kernel = isdefined(author, op) ? getglobal(author, op) : nothing
    kernel isa ReactiveKernels.KernelSpec && return _kernel_example(kernel, args)
    fn === (*) && length(args) == 2 && return _outer_example(args[1], args[2])
    fn isa Function ? _joint_example(fn, args) : _unknown_layout
end

# A kernel of the module with one result, as `y = k(x)`. ReactiveKernels puts
# the kernel's equations in the place of such a call, so the result has the
# layout that these equations give it. They are asked with the rules of both
# passes. A kernel with several results is no equation of the text that calls it
# (`_kernel_calls_named`), and has its layouts there.
Base.@nospecializeinfer function _kernel_example(@nospecialize(spec::ReactiveKernels.KernelSpec), args::Vector{Any})
    have, want = getfield(spec, :have_names), getfield(spec, :want_names)
    length(want) == 1 && length(have) == length(args) || return _unknown_layout
    plan = ReactiveKernels.plan(spec; have, want)
    length(plan.have) == length(args) || return _unknown_layout
    _CutLayout(getfield(spec, :graph), getfield(spec, :ports), plan, copy(want), true)(args; again=true)
end

# A vector times a matrix of one row, as `x * transpose(y)`. An example of
# `transpose(y)` is a plain matrix. Julia multiplies the two entry by entry for
# the transpose and by its matrix product for the matrix, and the element types
# differ for two arrays of flags, which therefore have no layout here.
function _outer_example(@nospecialize(a), @nospecialize(b))
    a isa Vector && b isa Matrix || return _unknown_layout
    size(b, 1) == 1 || throw(DimensionMismatch(
        "a vector of $(length(a)) entries times a matrix of $(size(b, 1)) rows; the matrix needs one row, as `transpose(y)` has"))
    T = _layout_pure_scalar(*, Any[eltype(typeof(a)), eltype(typeof(b))])
    product = Base.promote_op(*, typeof(a), typeof(b))
    !isnothing(T) && product === Matrix{T} || return _unknown_layout
    _array_example(T, (axes(a, 1), axes(b, 2)), ())
end

# Several numbers that a function of Julia returns together, as `divrem(k, 2)`,
# or under names, as `(; mu, m) = restart(step_size)`. It may take numbers
# together too, as `update((; mu, m), rate)`. As for one number, inference
# reads the function's code and never runs it, and only a pure function has a
# layout.
function _joint_example(@nospecialize(fn), args::Vector{Any})
    all(a -> a isa Number || _is_numbers(a), args) || return _unknown_layout
    T, _ = _pure_scalar(fn, Any[typeof(a) for a in args])
    !isnothing(T) && T <: Union{Tuple,NamedTuple} && isbitstype(T) || return _unknown_layout
    parts = Any[fieldtypes(T)...]
    !isempty(parts) && all(t -> t <: Number, parts) || return _unknown_layout
    zeros = Tuple(Any[zero(t) for t in parts])
    T <: NamedTuple ? NamedTuple{fieldnames(T)}(zeros) : zeros
end
_is_numbers(@nospecialize(x)) = x isa Union{Tuple,NamedTuple} && nfields(x) > 0 && all(i -> getfield(x, i) isa Number, 1:nfields(x))

# A call with keywords on numbers, or entry by entry over arrays when dotted.
# As for `_layout_call`, inference reads the function's code and never runs it.
function _layout_keyword_call(author, op, args::Vector{Any}, @nospecialize(keywords::NamedTuple), broadcasted)
    isdefined(author, op) && isconst(author, op) || return _unknown_layout
    fn = getglobal(author, op)
    fn isa Function && all(v -> v isa Number, values(keywords)) || return _unknown_layout
    arrays = filter(a -> a isa AbstractArray, args)
    ts = Any[_layout_eltype(a) for a in args]
    all(t -> t <: Number, ts) && (broadcasted || isempty(arrays)) || return _unknown_layout
    T, _ = _pure_scalar(Core.kwcall, Any[typeof(keywords), typeof(fn), ts...])
    !isnothing(T) && isbitstype(T) && T <: Number || return _unknown_layout
    isempty(arrays) ? zero(T) : _array_example(T, Base.Broadcast.combine_axes(arrays...), args)
end

# What an anonymous function returns for one entry of each array.
function _layout_entry(@nospecialize(f::Expr), arrays::Vector{Any}, env, author)
    names = _kr_own_names(first(f.args))
    length(names) == length(arrays) && all(a -> a isa AbstractArray, arrays) || return _unknown_layout
    inner = copy(env)
    for (n, a) in zip(names, arrays)
        eltype(a) <: Number && isbitstype(eltype(a)) || return _unknown_layout
        inner[n] = zero(eltype(a))
    end
    value = _layout_expr(last(f.args), inner, author)
    value isa Number ? value : _unknown_layout
end

# The three functions below ask nothing of a value whose type Julia does not
# know where they are compiled. Each part of an expression gets a name and is
# asked `isa` before it is used, the index of an `Array` is an `Int`, the
# numbers of `a:b` have the promoted type of its ends, and the element type is
# asked of the type, as everywhere in this file. Another package's method for
# `eltype`, `eachindex` or `axes` then drops none of them from the image.

# Whether `f` is Base's function of that name in the module of the text, and no
# value of the equation has the name.
_layout_names_base(f::Symbol, env::Dict{Symbol,Any}, author::Module) =
    !haskey(env, f) && isdefined(author, f) && isdefined(Base, f) && getglobal(author, f) === getglobal(Base, f)

# One element of what a generator runs over: an index of `eachindex(x)` or of
# `axes(x, d)` for an `Array`, a number of `a:b`, or an entry of an array of
# numbers.
function _layout_range_entry(@nospecialize(range), env::Dict{Symbol,Any}, author::Module)
    if range isa Expr && range.head === :call && !isempty(range.args)
        f = range.args[1]
        if f isa Symbol && _layout_names_base(f, env, author)
            operands = range.args[2:end]
            values = Any[_layout_expr(a, env, author) for a in operands]
            if f === :eachindex && length(values) == 1 && values[1] isa Array
                return 0
            elseif f === :axes && length(values) == 2 && values[1] isa Array && operands[2] isa Integer
                return 0
            elseif f === :(:) && length(values) in (2, 3) && all(v -> v isa Real, values)
                T = promote_type(Any[typeof(v) for v in values]...)
                return isconcretetype(T) && isbitstype(T) ? zero(T) : _unknown_layout
            end
        end
    end
    over = _layout_expr(range, env, author)
    over isa AbstractArray || return _unknown_layout
    T = _layout_eltype(over)
    T <: Number && isbitstype(T) ? zero(T) : _unknown_layout
end

# What a sum starts from. `zero(eltype(x))` and `one(eltype(x))` are numbers of
# the type of the entries of `x`; the value of a call does not tell that, since
# `eltype(x)` is no number.
function _layout_start(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    value = _layout_expr(x, env, author)
    value === _unknown_layout && x isa Expr && x.head === :call && length(x.args) == 2 || return value
    f, inner = x.args[1], x.args[2]
    f isa Symbol && (f === :zero || f === :one) && _layout_names_base(f, env, author) || return value
    inner isa Expr && inner.head === :call && length(inner.args) == 2 && inner.args[1] === :eltype &&
        _layout_names_base(:eltype, env, author) || return value
    of = _layout_expr(inner.args[2], env, author)
    of === _unknown_layout && return value
    T = _layout_eltype(of)
    T <: Number && isbitstype(T) ? zero(T) : value
end

# `sum(term for k in range; init=v)`: a number of the type that Julia's sum has
# for the term at one element of every range, started from `v` where it is given.
function _layout_generator_sum(operands::Vector{Any}, env::Dict{Symbol,Any}, author::Module)
    generator, start = nothing, nothing
    for a in operands, part in (Meta.isexpr(a, :parameters) ? a.args : Any[a])
        if Meta.isexpr(part, :generator) && generator === nothing
            generator = part
        elseif Meta.isexpr(part, :kw, 2) && part.args[1] === :init && start === nothing
            start = Some{Any}(_layout_start(part.args[2], env, author))
        else
            return _unknown_layout
        end
    end
    generator isa Expr || return _unknown_layout
    term, _, variables, ranges = _generator_parts(generator)
    inner = copy(env)
    for i in eachindex(variables)
        variable, entry = variables[i], _layout_range_entry(ranges[i], env, author)
        variable isa Symbol && entry isa Number || return _unknown_layout
        inner[variable] = entry
    end
    value = _layout_expr(term, inner, author)
    value isa Number && isbitstype(typeof(value)) || return _unknown_layout
    from = start === nothing ? value : something(start)
    from isa Number || return _unknown_layout
    T = Base.promote_op(Base.add_sum, typeof(from), typeof(value))
    isconcretetype(T) && isbitstype(T) && T <: Number || return _unknown_layout
    # Over an empty range the sum is `init` itself.
    start === nothing || typeof(from) === T || throw(ArgumentError(
        "the sum over a generator starts from an `init` of type $(typeof(from)) and has the type $T where its range is not empty; " *
        "give `init` that type, as in `init=zero($T)`"))
    zero(T)
end

# In the second pass the names of an equation hold this one too, which no text
# can spell. It reaches every part of the equation with them.
const _SECOND_PASS = Symbol("#second pass")

function _layout_expr(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    x isa Number && return x
    x isa QuoteNode && return x.value
    x isa GlobalRef && return getglobal(x.mod, x.name)
    if x isa Symbol
        haskey(env,x) && return env[x]
        x in (:Inf,:NaN,:π,:nothing,:missing) && return getfield(Base,x)
    end
    x isa Expr || return _unknown_layout
    if x.head === :ref
        a = _layout_expr(first(x.args),env,author)
        idx = x.args[2:end]
        if a isa Union{Tuple,NamedTuple} && length(idx) == 1 && only(idx) isa Int
            return getfield(a, only(idx)::Int)
        elseif a isa AbstractArray && (length(idx) == 1 || length(idx) == ndims(a))
            T = eltype(typeof(a))
            isbitstype(T) && T <: Number || return _unknown_layout
            # One index drops its axis, a vector of indices brings its own,
            # and a colon keeps the array's.
            kept = Any[]
            for (d, i) in enumerate(idx)
                at = i === Symbol(":") ? Colon() : _layout_expr(i,env,author)
                if at isa Colon
                    push!(kept, length(idx) == 1 ? Base.OneTo(length(a)) : axes(a, d))
                elseif at isa AbstractVector{<:Integer} && !(at isa AbstractVector{Bool})
                    push!(kept, axes(at, 1))
                elseif !(at isa Integer)
                    return _unknown_layout
                end
            end
            return isempty(kept) ? zero(T) : _array_example(T, Tuple(kept), ())
        end
        return _unknown_layout
    elseif x.head === :. && last(x.args) isa QuoteNode
        a = _layout_expr(first(x.args),env,author)
        key = last(x.args).value
        return a isa NamedTuple && key in fieldnames(typeof(a)) ? getfield(a, key) : _unknown_layout
    elseif x.head === :tuple && !isempty(x.args) && Meta.isexpr(first(x.args), :parameters)
        length(x.args) == 1 && all(kw -> Meta.isexpr(kw, :kw), first(x.args).args) || return _unknown_layout
        fields = first(x.args).args
        return NamedTuple{Tuple(Symbol[first(kw.args) for kw in fields])}(
            Tuple(Any[_layout_expr(last(kw.args),env,author) for kw in fields]))
    elseif x.head === :tuple
        return Tuple(Any[_layout_expr(y,env,author) for y in x.args])
    elseif x.head === :block
        body = filter(y -> !(y isa LineNumberNode), x.args)
        return length(body) == 1 ? _layout_expr(only(body),env,author) : _unknown_layout
    end
    dotted = x.head === :. && Meta.isexpr(last(x.args),:tuple)
    (x.head === :call || dotted) || return _unknown_layout
    f = first(x.args)
    f isa Symbol && haskey(env, f) && return _unknown_layout
    scope = author
    if f isa GlobalRef
        scope, f = f.mod, f.name
    elseif Meta.isexpr(f, :., 2) && last(f.args) isa QuoteNode
        owner = first(f.args)
        scope = if owner isa GlobalRef
            getglobal(owner.mod, owner.name)
        elseif owner isa Symbol && isdefined(author, owner)
            getglobal(author, owner)
        else
            return _unknown_layout
        end
        scope isa Module || return _unknown_layout
        f = last(f.args).value
    end
    f isa Symbol || return _unknown_layout
    operands = dotted ? last(x.args).args : x.args[2:end]
    if !dotted && f in (:map,:sum,:prod,:maximum,:minimum) && length(operands) >= 2 && Meta.isexpr(first(operands),:->) &&
            isdefined(scope, f) && getglobal(scope, f) === getglobal(Base, f)
        arrays = Any[_layout_expr(a,env,author) for a in operands[2:end]]
        value = _layout_entry(first(operands), arrays, env, author)
        value isa Number || return _unknown_layout
        ax = axes(first(arrays))
        f === :map && return all(a -> axes(a) == ax, arrays) ? _array_example(typeof(value), ax, arrays) : _unknown_layout
        T = Base.promote_op(getglobal(Base,f), Array{typeof(value),length(ax)})
        return isconcretetype(T) && T <: Number ? zero(T) : _unknown_layout
    end
    if !dotted && f === :sum && any(a -> Meta.isexpr(a, :generator), operands) &&
            isdefined(scope, f) && getglobal(scope, f) === getglobal(Base, f)
        return _layout_generator_sum(Any[operands...], env, author)
    end
    if !dotted && f in (:sum,:prod,:maximum,:minimum,:all,:any) && length(operands) == 2
        mapper, collection = operands
        mapper_scope, mapper_name = mapper isa GlobalRef ? (mapper.mod, mapper.name) : (author, mapper)
        if mapper_name isa Symbol && !haskey(env, mapper_name) && isdefined(mapper_scope, mapper_name) &&
                isdefined(scope, f) && getglobal(scope, f) === getglobal(Base, f)
            fn = getglobal(mapper_scope, mapper_name)
            array = _layout_expr(collection,env,author)
            if fn isa Function && array isa AbstractArray
                T = Base.promote_op(getglobal(Base,f),typeof(fn),typeof(array))
                return isconcretetype(T) && isbitstype(T) && T <: Number ? zero(T) : _unknown_layout
            end
        end
    end
    if !dotted && f in (:random_normals, :random_uniforms) && length(operands) == 3 &&
            isdefined(scope, f) && getglobal(scope, f) === getglobal(ReactiveKernels, f)
        # A vector of draws has the length of the quantity it is drawn for.
        n = last(operands)
        Meta.isexpr(n, :call, 2) && first(n.args) === :length || return _unknown_layout
        like = _layout_expr(last(n.args),env,author)
        return like isa AbstractArray ? _array_example(Float64, (Base.OneTo(length(like)),), (like,)) : _unknown_layout
    end
    named = Any[]
    for a in operands
        Meta.isexpr(a,:parameters) ? append!(named,a.args) : Meta.isexpr(a,:kw) && push!(named,a)
    end
    args = Any[_layout_expr(a,env,author) for a in operands if !Meta.isexpr(a,(:parameters,:kw))]
    all(_layout_known,args) || return _unknown_layout
    if !isempty(named)
        all(a -> Meta.isexpr(a,:kw),named) || return _unknown_layout
        given = Any[_layout_expr(last(a.args),env,author) for a in named]
        return _layout_keyword_call(scope,f,args,NamedTuple{Tuple(Symbol[first(a.args) for a in named])}(Tuple(given)),dotted)
    end
    if startswith(String(f),".")
        f = Symbol(chop(String(f);head=1,tail=0))
        dotted = true
    end
    found = _layout_call(scope,f,args,dotted)
    found === _unknown_layout && haskey(env, _SECOND_PASS) ? _layout_call_more(scope,f,args,dotted) : found
end


_slice_example(k::_ReplaceSlice, a, i, rhs) = a
function _slice_example(k::_ReadSlice{D}, a::AbstractArray{T,N}, i) where {D,T,N}
    D <= N || throw(DimensionMismatch("indexed dimension exceeds the array rank"))
    N == 1 && return T <: Number && isbitstype(T) ? zero(T) : _unknown_layout
    ax = Tuple(axes(a,d) for d in 1:N if d != D)
    _array_example(T,ax,())
end
