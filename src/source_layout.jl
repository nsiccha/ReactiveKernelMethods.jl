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
# their right sides. It takes the keywords `again`, for the second pass below, and
# `arms`, for the choices in the text (`_check_arms`).
abstract type _EquationLayout <: Function end

# What the text has of `r = f(x)`, for an `f` that names its results. The words of a refusal need it, and nothing else
# asks (`_refuse_absent`). `of` is what the build calls `r`, and `fields` are the names of the results. `key` is the name
# of `f` in `bindings`, under which `hints` takes an example of each. An `equation` is one of a state or a kernel, and
# any other such line stands in an update.
struct _NamedResults
    of::Symbol
    fields::Vector{Symbol}
    key::Symbol
    equation::Bool
end

# The rule of a call of the function `name` of `bindings`. `own` is the function's
# own rule. Where the results have their examples from elsewhere, as from `hints`,
# it is the kernel instead, and neither pass takes a shape from it. Both are asked
# where a transposed vector is looked for (`_called_shapes`). A second producer of
# a field has no name. `results` is there for a function that names its results.
struct _CallLayout <: _EquationLayout
    name::Union{Symbol,Nothing}
    own::Any
    results::Union{Nothing,_NamedResults}
end
_CallLayout(name, own) = _CallLayout(name, own, nothing)
(c::_CallLayout)(args; again::Bool=false, arms=nothing) = c.own isa _EquationLayout ? c.own(args; again, arms) :
    c.own isa _CallableLayout ? c.own(args) : _unknown_layout

# The copy that the routine `method` has of `given`, what the call gave for its argument `name`, where it assigns that name
# as well: a method without `!`, or a free update. `how` is `:own` for the first, and for a free update `:told` where the
# call gave the value and `:default` where the default of the argument names it. A value that the build knows to be a named
# tuple is refused at the call. A line that gives the name another value ends that: `since` is the number of branches and
# loops of the run around such a line (`_own_given!`), and `typemax(Int)` while there was none.
struct _OwnedCopy
    method::Symbol
    name::Symbol
    given::Symbol
    how::Symbol
    since::Int
end
_OwnedCopy(own::_OwnedCopy, since::Int) = _OwnedCopy(own.method, own.name, own.given, own.how, since)
struct _SourceLayouts
    values::Dict{Symbol,Any}
    # Proven shapes of inputs and opaque results, supplied by a method builder.
    named::Dict{Symbol,Any}
    rules::Vector{_LayoutRule}
    # The example of an input whose name a value of a routine has too, as `result` or `value`, which the lowering gives:
    # the input and its example as given, under the quantity of that value (`_kernel_expanded`). The two have nothing to do with
    # each other, so the example is asked only where no equation gives the value a layout: that of an opaque result, say.
    spares::Dict{Symbol,Pair{Symbol,Any}}
    # The layouts that the build was told by such an example while the bodies were built (`_layout_found`), each with
    # the input that the example is of. At the end the quantity must have that layout.
    told::Dict{Symbol,Pair{Symbol,Any}}
    rows::Dict{Symbol,Any}      # the names that are given a transposed vector, with Julia's own row (`_Row`)
    asked::Vector{_LayoutRule}  # the rules that have been asked, for other examples (`_layouts_at`)
    handed::Vector{Any}         # the names that took an example without a rule, each `name => function` (`_hand_example!`)
    # What an update had a copy of where it writes the whole of an argument, and the build did not know whether the value is
    # a named tuple: the quantity, the update, the argument, and how the update writes it (`_check_copied_onto`).
    copied::Vector{Tuple{Symbol,Symbol,Symbol,Symbol}}
    # The other way round: an argument stood for a quantity of which the build did not know what it holds, and that is right
    # for a named tuple alone. The quantity => the refusal, if it holds another value with fields (`_check_handed_whole`,
    # `_check_given_beside`).
    parted::Vector{Pair{Symbol,String}}
    # Each such copy that an update has of a value of which the build knew nothing where the update was called => the
    # caller's quantity. A line of the update can find the fields after that (`_check_unsure`).
    unsure::Dict{Symbol,Symbol}
    # The copy under a name that a method without `!` or a free update assigns, and has to itself, also of a value that the
    # build knows. A write into the copy is refused, and so is a draw from it (`_check_owned_write`).
    owned::Dict{Symbol,_OwnedCopy}
end
_SourceLayouts() = _SourceLayouts(Dict{Symbol,Any}(), Dict{Symbol,Any}(), _LayoutRule[], Dict{Symbol,Pair{Symbol,Any}}(),
    Dict{Symbol,Pair{Symbol,Any}}(), Dict{Symbol,Any}(), _LayoutRule[], Any[], Tuple{Symbol,Symbol,Symbol,Symbol}[],
    Pair{Symbol,String}[], Dict{Symbol,Symbol}(), Dict{Symbol,_OwnedCopy}())

struct _SourcePorts
    types::Dict{Symbol,Any}
    ports::Tuple
    names::Tuple
end
_port_types(@nospecialize(types)) = types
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
# The example and the type of what the build knows nothing of (`_side_known`).
const _NOTHING_KNOWN = (_unknown_layout, Any)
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

# A name keeps a transposed vector as a matrix of one row, whether an equation or an example in `hints` gives
# it, and `rows` has Julia's own row. The matrix of an input has the entries too, since a run starts from them.
function _record_layout!(s, name::Symbol, @nospecialize(value))
    layouts = s.layouts.values
    if _has_row(value)
        s.layouts.rows[name] = value
        value = _kept_example(value, name in s.entries)
    end
    if haskey(layouts, name)
        _same_layout(layouts[name], value) || throw(ArgumentError(_layouts_apart_said(s, name, layouts[name], value)))
        return false
    end
    layouts[name] = value
    s.types[name] = typeof(value)
    true
end
# Two layouts of `name` that do not agree. The results of a function together have a name of the build's own and are a
# tuple of the results that the text names (`_layout_tuple`). There the words are about the first result that differs,
# by the name that the text has for it, and by its name in the function where the text has none (`_listed`). The one
# result of a function that names one is no tuple, and has the same words.
@noinline function _layouts_apart_said(s, name::Symbol, @nospecialize(held), @nospecialize(value))
    rules, slot, result = s.layouts.rules, name, 1
    # A choice whose arms do not go together has the layout of one of them here, as `ifelse(c, transpose(w), A) * w` that of
    # a number. Then the choice is what the author has to change.
    _check_arms(s, filter(rule -> _may_choose(rule.infer), rules))
    at = findfirst(rule -> rule.infer === _layout_tuple && rule.outputs == (name,), rules)
    parts = isnothing(at) ? () : rules[at].inputs
    # In a state's equation `a, b = f(x)`, the build gives the results together a temporary name.
    # A Julia function can give that name a named tuple while the two projections give it a plain tuple.
    if !isempty(parts) && ((held isa NamedTuple && value isa Tuple) || (value isa NamedTuple && held isa Tuple))
        called = findfirst(rule -> rule.outputs == (name,) && _own_rule(rule).infer isa _MathLayout, rules)
        if !isnothing(called)
            rule = _own_rule(rules[called])
            text = _equation_text(rule.infer, rule.inputs, map(n -> _text_name(s, n), parts))
            names = fieldnames(typeof(held isa NamedTuple ? held : value))
            isnothing(text) || return _by_place_said(text, names)
        end
    end
    if held isa Tuple && value isa Tuple && length(parts) == nfields(held) == nfields(value)
        i = findfirst(i -> !_same_layout(getfield(held,i), getfield(value,i)), 1:length(parts))
        isnothing(i) || ((held, value, slot, result) = (getfield(held,i), getfield(value,i), parts[i], i))
    end
    said = _listed(s, slot)
    if isnothing(said)
        called = findfirst(rule -> rule.outputs == (name,) && !isnothing(_named_results(rule)), rules)
        fields = isnothing(called) ? Symbol[] : _named_results(rules[called]).fields
        said = !isempty(fields) && (slot !== name || length(fields) == 1) ?
            "the result `$(fields[result])` of `$(rules[called].infer.name)`" : _listed_or_value(s, slot)
    end
    "inconsistent sampler layout for $said: $(typeof(held)) and $(typeof(value)) must agree in type and array axes" *
        _two_numbers_said(held, value)
end
# The example of `name` as it was given, for another name that takes it over: with Julia's own row in it.
_given_example(layouts::_SourceLayouts, name::Symbol) = haskey(layouts.rows, name) ? layouts.rows[name] : layouts.values[name]
# `name` takes an example that no rule gives it: a number of the text, or what a hint says of a function's
# result. `example` makes it from the examples of the source, so it is made again at others (`_layouts_at`).
function _hand_example!(s, name::Symbol, @nospecialize(example))
    push!(s.layouts.handed, name => example)
    _record_layout!(s, name, example(s.layouts))
end

# The example of the input `from`, for a value that no equation gives a layout (`_more_layouts!`). It says whose example
# that is, so the value is found where the input gets another size (`_moved_layouts`).
struct _InputExample
    from::Symbol
end
(e::_InputExample)(layouts::_SourceLayouts) = _given_example(layouts, e.from)

# The type of the quantity `x` as far as it is known while the bodies are built. For a quantity with a spare example it is
# that of the layout which the equations written so far give, and where none gives one, that of the example. With
# `spare=false` the example is not asked: the fields of the value are not those of an input that shares its name.
function _type_so_far(s, x::Symbol; spare::Bool=true)
    haskey(s.types, x) && return s.types[x]
    isnothing(s.layouts) || !haskey(s.layouts.spares, x) && return Any
    found = _layout_found(s, x; spare)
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
# The number of a round, `x`, takes no example of an input that shares its name. `for v in y` counts in `index`, a name
# that the lowering gives, and an input `index` says nothing of it. Until the body is built, nothing else says what the
# number is either (`_source_index`). If something did, the build would decide a condition on the size of what the round
# reads, and the method would take no other size. That it has a value is known (`_BuildFacts.rounds`): a copy of it into a
# named tuple is no copy of a name without one (`_read_rounds!`).
function _enter_round!(s, @nospecialize(x))
    x isa Symbol || return
    isnothing(s.layouts) || delete!(s.layouts.spares, x)
    push!(s.build.rounds, x)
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
# Whether the spare example of `name` is one that the author gave with `hints`, for a name that a routine has to itself
# while the state assigns it too. That one says what the routine's value is. An example of an input does not, nor does the
# one that the state's value of the name has from a function that gave it (`_hand_example!`).
function _spare_hinted(s, name::Symbol)
    haskey(s.layouts.spares, name) || return false
    from = first(s.layouts.spares[name])
    from ∉ s.entries && all(taken -> first(taken) !== from, s.layouts.handed)
end
# The names that the value of `name` has by the copies of the text (`_source_copy`), as far as they have no layout yet.
function _names_of_value(s, name::Symbol, found::Dict{Symbol,Any})
    names, pending = Set{Symbol}((name,)), [name]
    while !isempty(pending)
        at = pop!(pending)
        for rule in s.layouts.rules
            _gives_same(rule.infer) || continue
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
    _same_layout(example, value) || throw(ArgumentError("a line of the text was read by the example of " *
        "$(_lender_said(s, input)), `$(summary(example))`, since a value that it reads has that name and no layout of its own " *
        "there, and another line says that the value is `$(summary(value))`. $_NAME_THE_VALUE"))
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

function _ask_again(rule::_LayoutRule, args::Vector{Any})
    Threads.atomic_add!(_LAYOUTS_ASKED_AGAIN, 1)
    _for_a_name(rule.infer(args; again=true))
end
_operands(rule::_LayoutRule, values::Dict{Symbol,Any}) = Any[values[n] for n in rule.inputs]

# A composed fragment can mention a quantity before the caller supplies its
# equation. Wake a rule once all its operand layouts are known, in either order.
# `needed` has the names that the method needs a shape for, where the build knows them (`_names_needed`).
function _resolve_layouts!(s, needed::Union{Nothing,Set{Symbol}}=nothing)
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
        unread(n) = n ∉ needed && !isnothing(_quantity(s, n).kernel)
        isnothing(needed) || !all(unread, absent) || _leave_out!(s, missing, absent)
    end
    foreach(told -> _check_copied_onto(layouts, told...), layouts.copied)
    for (slot, said) in layouts.parted
        _other_fields(typeof(get(layouts.values, slot, nothing))) && throw(ArgumentError(said))
    end
    # A statement that is refused by the type of a value says more than that its result has no layout.
    _answer_asked!(s)
    isempty(absent) || _ask_before_the_stop(layouts, missing)
    _refuse_missed(s)
    isempty(absent) || _refuse_absent(s, layouts.rules, missing, absent)
    # A rule without a result asks something of its operands and gives no layout (`_IdentityRule`). Every quantity has a
    # layout by now, so each such rule was asked, unless an operand of it is no quantity any more. It is asked without
    # the layout of that one, so that none stays silent.
    for (i, rule) in enumerate(layouts.rules)
        isempty(rule.outputs) && !iszero(missing[i]) || continue
        rule.infer(Any[get(layouts.values, n, _unknown_layout) for n in rule.inputs])
    end
    # A name that only stands for another value has no quantity by now (`_merge_copies!`), so no line reads it, and
    # nothing asked for its shape.
    filter!(rule -> !(rule.infer isa _BesideLayout) || haskey(layouts.values, only(rule.outputs)), layouts.rules)
    open = _find_rows!(s)
    choosing = filter(rule -> _may_choose(rule.infer), layouts.rules)
    _check_arms(s, choosing)
    if !isempty(layouts.rows)
        _check_rows(s)
        # A line can have given a name a transposed vector that an arm reads.
        _check_arms(s, filter(rule -> _reads_row(layouts, rule), choosing))
    end
    if !isempty(open)
        # Only the check has these names, and those that they give their value, as ones that hold a transposed vector.
        known = copy(layouts.rows)
        merge!(layouts.rows, open)
        _check_rows(s, known)
        merge!(empty!(layouts.rows), known)
    end
    append!(layouts.asked, layouts.rules)
    empty!(layouts.rules)
    empty!(layouts.spares)
    empty!(layouts.told)
    empty!(layouts.copied)
    empty!(layouts.parted)
    empty!(layouts.unsure)
    empty!(layouts.owned)
    nothing
end

# The method has no use for the equations that give `absent`. They go, with those that read them, and so do their rules, of
# which `missing` counts the operands without a layout. A method that needs one name without a shape keeps all, and its
# refusal lists them.
function _leave_out!(s, missing::Vector{Int}, absent::Vector{Symbol})
    gone, before = Set(absent), -1
    while length(gone) != before
        before = length(gone)
        foreach(q -> any(in(gone), q.dependencies) && push!(gone, q.name), s.quantities)
    end
    rules = s.layouts.rules
    stay = Bool[!any(in(gone), r.inputs) && (isempty(r.outputs) || !all(in(gone), r.outputs)) for r in rules]
    keepat!(rules, stay)
    keepat!(missing, stay)
    filter!(q -> q.name ∉ gone, s.quantities)
    empty!(s.index)
    foreach(((i, q),) -> s.index[q.name] = i, enumerate(s.quantities))
    filter!(p -> first(p) ∉ gone && last(p) ∉ gone, s.seconds)
    empty!(absent)
end

# An equation as its text has it, for a refusal; nothing for a rule that has no text of its own.
# `inputs` and `outputs` are the quantities that it reads and gives.
_equation_text(@nospecialize(infer), inputs, outputs) = nothing
_equation_text(c::_CallLayout, inputs, outputs) = isnothing(c.name) ? nothing :
    c.own isa _ResultsLayout ? _equation_text(c.own, inputs, outputs) :
    _equation_text(outputs, "$(c.name)($(all(_plain_name, inputs) ? join(inputs, ", ") : "..."))")
# A result with a name of the build's own is shown without it. `_` is no name of a quantity: a refusal gives it for a
# result that the text drops (`_text_name`).
_equation_text(outputs, right::String) = all(n -> n === :_ || _plain_name(n), outputs) ? "$(join(outputs, ", ")) = $right" : right

# The one refusal of a name without a layout, for every function that builds a
# method. It shows an equation that the build has every operand of and no answer
# for. The first way out works in every update; `hints` is not taken by each
# of those functions, and a builder of a sampler that takes observers has none.
# - The names are shown as the text has them, and a value without a name in the text by its words (`_listed`). A name of
#   the build's own that has no words is left out, and where only such names lack a shape, the words say that the value
#   has no name.
# - The ways out are written for one of the names, with what the author can type (`_ways_out`). Where the equation is
#   the call of a function that names its results, they are written for all of its results.
# - The name of a type is no name to start from a value, and has words of its own (`_type_read`).
function _refuse_absent(s, rules, missing::Vector{Int}, absent::Vector{Symbol})
    typed = _type_read(s, rules, absent)
    isnothing(typed) || throw(ArgumentError("`$(first(typed))` is the name of a type, and $(last(typed)) reads it as a value. " *
        "An equation reads every name in it as a value of the run, beside those of the functions that it calls, and nothing " *
        "gives a value to the name of a type. Write the number itself, as `0.0` for `zero(Float64)` and `fill(0, n)` for `zeros(Int, n)`, make it from a value " *
        "that has the type, as `zero(x)` does for a number `x`, or call a function of your own that names the type, as " *
        "`whole(x) = round(Int, x)` does"))
    # Two calls of one update keep an argument each, and the words for both are the same: they are said once.
    name, listed = first(absent), String[]
    for n in absent
        said = _listed(s, n)
        isnothing(said) && continue
        isempty(listed) && (name = n)
        said in listed || push!(listed, said)
    end
    shown = isempty(listed) ? "it" : length(listed) == 1 ? "this name" : "any of these names"
    results, reason, elsewhere = nothing, "", false
    for (i, rule) in enumerate(rules)
        iszero(missing[i]) || continue
        at = findfirst(in(absent), rule.outputs)
        isnothing(at) && continue
        results = _named_results(rule)
        outputs = isnothing(results) ? rule.outputs : (results.of,)
        text = _equation_text(rule.infer, rule.inputs, map(n -> _text_name(s, n), outputs))
        text isa String || continue
        name, shown = rule.outputs[at], "the result of `$text`"
        reason, elsewhere = _kernel_call_said(s, rule)
        isempty(reason) && ((reason, elsewhere) = _choice_said(s, rule))
        isempty(reason) && ((reason, elsewhere) = _reassigned_said(rule, isnothing(_listed(s, name))))
        isempty(reason) && ((reason, elsewhere) = _range_said(rule))
        break
    end
    what = isempty(listed) ? "a value that has no name in the text" : join(listed, ", ")
    within = _own_elsewhere(s, absent)
    throw(ArgumentError("cannot infer sampler layout for $what: the build knows no shape for $shown. " *
        (isnothing(within) ? reason : within) *
        (elsewhere || !isnothing(within) ? "" : isnothing(results) ? _ways_out(s, name) : _ways_out(s, results))))
end
# The words for one of the `absent` names that no line gives the state a value for, where an update has a name of its own
# with the same letters. An author who reads it means that one, as in `bump!() = (x += k)` with `for k in 1:3; bump!(); end`.
function _own_elsewhere(s, absent::Vector{Symbol})
    for name in absent
        isnothing(_said_update(s, name)) && _plain_name(name) || continue
        for slot in sort!(Symbol[n for (n, said) in s.build.said if said === name && n !== name])
            update = _said_update(s, slot)
            isnothing(update) || return "In `$update` the name `$name` belongs to a scope of its own, as the variable of a " *
                "loop and a `local` do. What stands outside of it, and what is called in it, does not read that value, as in " *
                "Julia. Hand it to a call as an argument, as in `f($name)`, or give it to a name of the state in there, as in " *
                "`last = $name`"
        end
    end
    nothing
end
_named_results(rule::_LayoutRule) = rule.infer isa _CallLayout ? rule.infer.results : nothing
# The quantity `n` as that refusal lists it, or nothing for a name of the build's own that has no words, as `#joint7` for
# the results of one call together. The text has no such name, and the number in it can be another one in the next session.
# A field that is read of a named tuple is a quantity with a name of the build's own too, `r_low`. It is said as the text
# reads it, `r.low`, and of a value that has words as a field of that. A result of `r = f(x)` in an update is said with
# the dot too. Where the results together have words and no name, as in `(; low, high) = f(x)`, the words stand for all.
function _listed(s, n::Symbol)
    said = get(s.build.said, n, nothing)
    said isa String && return said
    for ((whole, field), slot) in s.projections
        slot === n || continue
        of = _listed(s, whole)
        isnothing(of) && return nothing
        return occursin(' ', of) ? "the field `$field` of $of" : "$of.$field"
    end
    if haskey(s.build.results, n)
        whole, field = s.build.results[n]
        of = _listed(s, whole)
        return isnothing(of) || occursin(' ', of) ? of : "$of.$field"
    end
    name = String(_text_name(s, n))
    occursin('#', name) ? nothing : name
end
_listed_or_value(s, n::Symbol) = something(_listed(s, n), "a value that has no name in the text")
# The first of the `absent` names that is a type in the module of an equation which reads it, and that equation as its
# text has it; or nothing. The front end makes a quantity of every name in an equation beside those of the functions that
# it calls (`_src_operands`), so `zero(Float64)` waits for a value of `Float64`. A name that another line gives, or that
# another text of the state assigns, is a value of the text, whatever its module has under the name.
function _type_read(s, rules, absent::Vector{Symbol})
    for rule in rules
        rule = _own_rule(rule)
        math = rule.infer
        math isa _MathLayout || continue
        for n in rule.inputs
            n in absent && !any(other -> n in other.outputs, rules) || continue
            name = _text_name(s, n)
            name in s.build.assigned && continue
            isdefined(math.author, name) && getglobal(math.author, name) isa Type || continue
            text = _equation_text(math, rule.inputs, map(out -> _text_name(s, out), rule.outputs))
            return name, isnothing(text) ? "an equation" : "`$text`"
        end
    end
    nothing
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
# The same for the results of `r = f(x)`. An example in `hints` under the name of the function gives each of them, wherever
# the call stands. In an update an earlier line can start `r` as a named tuple with these fields. No line starts the value
# of an equation.
function _ways_out(s, results::_NamedResults)
    record(value) = "(; $(join(("$n=$value" for n in results.fields), ", ")))"
    hinted(too) = "Where the function that builds the method takes `hints`, an example of each result does it$too: " *
        "`hints=(; $(results.key)=$(record("value")))`"
    results.equation && return hinted("")
    update, name = _said_update(s, results.of), _text_name(s, results.of)
    within = isnothing(update) ? "In an update" : "In the text of `$update`"
    start = _plain_name(name) ? "an earlier line can start the name from values whose shapes are known, as `$name" :
        "the results can have a name, which an earlier line starts from values whose shapes are known, as `name"
    "$within, $start = $(record("zero(x)"))` does. " * hinted(" too")
end

# Record the layouts that `rule` gives, and wake the rules that waited for them.
function _take_layouts!(s, rule::_LayoutRule, @nospecialize(result), waiting, missing, ready)
    result === _unknown_layout && return
    values = length(rule.outputs) == 1 ? (result,) : result
    values isa Tuple && length(values) == length(rule.outputs) ||
        throw(DimensionMismatch("sampler layout result for " * join((_listed_or_value(s, n) for n in rule.outputs), ", ")))
    for (n,value) in zip(rule.outputs,values)
        _layout_known(value) || continue
        haskey(s.layouts.values,n) && !_same_layout(s.layouts.values[n],_kept_example(value)) && _name_row(s,n)
        _give_layout!(s, n, value, waiting, missing, ready)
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

# Two examples of `n` do not agree. Of `e = zero(c)` and `e = r * y` with a transposed vector `r`, the second one is
# at fault, whichever is read first, and its refusal says what to write.
function _name_row(s, n::Symbol)
    layouts = s.layouts::_SourceLayouts
    for rule in layouts.rules
        n in rule.outputs && _reads_row(layouts, rule) && all(i -> haskey(layouts.values, i), rule.inputs) && _row_shapes(s, rule)
    end
end

# The first pass, from the rules that are `ready`.
function _follow_layouts!(s, waiting, missing, ready)
    layouts = s.layouts
    while !isempty(ready)
        rule = layouts.rules[pop!(ready)]
        _take_layouts!(s, rule, rule.infer(_operands(rule, layouts.values)), waiting, missing, ready)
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
    for i in eachindex(rules)
        any(n -> !haskey(values, n), rules[i].outputs) || continue
        sized = _with_sizes(s, rules[i])
        # The arrays that a size is read of are operands from here on.
        for (j, n) in enumerate(sized.inputs)
            j > length(rules[i].inputs) && !haskey(values, n) || continue
            push!(get!(Vector{Int}, waiting, n), i)
            missing[i] += 1
        end
        rules[i] = sized
    end
    asked = falses(length(rules))
    by_name = Tuple{_LayoutRule,Tuple{Vararg{Symbol}}}[]
    can_ask(i) = !asked[i] && iszero(missing[i]) && rules[i].infer isa _EquationLayout &&
        any(n -> !haskey(values, n), rules[i].outputs)
    while true
        k = findfirst(i -> can_ask(i) && !_last_fill(rules[i]), eachindex(rules))
        if isnothing(k)
            n = _next_spare(s, keys(s.index), values, (rule for (i,rule) in enumerate(rules) if missing[i] > 0))
            if isnothing(n)
                k = findfirst(can_ask, eachindex(rules))
                isnothing(k) && break
            else
                # Where the example is a transposed vector, so is the value, and the lines that read it are asked with Julia's row.
                # An equation that gives the input itself one, as `result = transpose(x)`, says nothing of the value.
                input, example = s.layouts.spares[n]
                # No rule gives the value a layout at another example either: there it takes the input's other one, which is asked
                # before any rule (`_layouts_at`).
                push!(s.layouts.handed, n => _InputExample(input))
                _give_layout!(s, n, example, waiting, missing, ready)
                _follow_layouts!(s, waiting, missing, ready)
                continue
            end
        end
        asked[k] = true
        result = _ask_again(rules[k], _operands(rules[k], values))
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

# In a state's equations and in an update the same two forms read a function's result without changing the function.
function _by_place_said(text, names; take_fields=true, writes_state=false)
    isempty(names) && return "the right side of `$text` gives an empty named tuple with no values to take"
    listed = join(names, ", ")
    more = take_fields ? ". `(; $listed) = f(x)` takes them by name too" : ""
    writes_state && (more *= ", and where the state has a field of one of these names, it writes that field")
    "the right side of `$text` has its values under the names $listed, and names on the left with a comma between them " *
        "take values by their place. Keep the values under one name and read each by its name, as in `r = f(x)` and " *
        "`r.$(first(names))`$more"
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
    writes_state = any(n -> isnothing(_said_update(s, n)), rule.outputs)
    said = _by_place_said(text, names; take_fields=writes_state || !_states_have(s, names), writes_state)
    throw(ArgumentError("cannot infer sampler layout for $(join(map(n -> _said_bare(s, n), lacking), ", ")): $said"))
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

# An equation that has a shape in the second pass alone is not asked for it where
# its result has an example already, from an earlier line or from `hints`. If that
# example is a matrix of one row, the equation may give the name a transposed
# vector all the same, as `r = x'` does after `r = zero(M)`. No other
# example goes with one: compiled Julia stops at a result of another shape.
# Where the equation has no shape, as `r = transpose(f(x))` with a function `f` of the
# author's, the type that Julia infers for it says whether it gives a transposed vector.
# Returned are the names that can be given one or a matrix, as the type leaves it open.
# A function of `bindings` is none of these: its first call tells (`_MatrixResult`).
function _find_rows!(s)
    layouts = s.layouts::_SourceLayouts
    values, rows = layouts.values, layouts.rows
    open = Dict{Symbol,Any}()
    for rule in layouts.rules
        rule.infer isa _EquationLayout && all(n -> haskey(values, n), rule.inputs) &&
            any(n -> _has_flat(values[n]) && !haskey(rows, n), rule.outputs) || continue
        for (n, value) in zip(rule.outputs, _shapes_asked(rule, _operands(rule, values)))
            if !_layout_known(value) && _has_flat(values[n])
                T = _result_type(s, rule, n)
                value = _with_typed(value, _typed_example(T))
                value === _unknown_layout && values[n] isa Matrix && rule.infer isa _MathLayout && !_only_fills(rule.infer) &&
                    typeintersect(T, _Row) !== Union{} && (open[n] = _row_example(false, eltype(values[n]), size(values[n], 2)))
            end
            _has_row(value) && get!(rows, n, _row_sized(value, values[n]))
        end
    end
    filter!(p -> !haskey(rows, first(p)), open)
end
# The layout `x`, with that of the type for a part of which nothing is known.
Base.@nospecializeinfer function _with_typed(@nospecialize(x), @nospecialize(typed))
    x === _unknown_layout && return typed
    x isa Union{Tuple,NamedTuple} && typed isa Union{Tuple,NamedTuple} && nfields(x) == nfields(typed) || return x
    fields = Tuple(Any[_with_typed(getfield(x, i), getfield(typed, i)) for i in 1:nfields(x)])
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(fields) : fields
end
# Whether the equation is `w .= y`, after which `w` is the array that it was.
_only_fills(m) = length(m.expressions) == 1 && !isnothing(first(_filled(only(m.expressions))))
# The type that Julia infers for what `rule` gives the name `n`, with Julia's own row for a name that holds one.
function _result_type(s, rule::_LayoutRule, n::Symbol)
    types, infer = Any[_layout_type(_given_example(s.layouts, m)) for m in rule.inputs], rule.infer
    T = _type_given(s, rule, n, types)
    T === Any && infer isa _MathLayout && length(infer.expressions) == length(rule.outputs) || return T
    x = infer.expressions[findfirst(==(n), rule.outputs)]
    _text_type(x, Dict{Symbol,Any}(zip(infer.ports, types)), infer.author)
end
# The type of the expression `x` from those of its names, through the kernels that it calls. Only the check of transposed
# vectors asks here: the lines that hand an array on are read by `_type_held`, for which a kernel's result can be anything.
_text_type(@nospecialize(x), types::Dict{Symbol,Any}, author::Module) =
    _type_held(nothing, _with_kernel_types(_typed_text(x, types, author)))
function _with_kernel_types(@nospecialize(x))
    x isa Expr && x.head ∉ (:kr_new, :quote, :inert) || return x
    x = Expr(x.head, Any[_with_kernel_types(a) for a in x.args]...)
    f = x.head === :call ? first(x.args) : nothing
    f isa GlobalRef && isdefined(f.mod, f.name) || return x
    spec = getglobal(f.mod, f.name)
    spec isa ReactiveKernels.KernelSpec && !any(a -> Meta.isexpr(a, (:kw, :parameters, :...)), x.args) || return x
    Expr(:kr_new, _kernel_type(spec, Any[_type_held(nothing, a) for a in x.args[2:end]]))
end
# The type of what the kernel `spec` gives for arguments of these types, through its equations in their order.
function _kernel_type(@nospecialize(spec::ReactiveKernels.KernelSpec), types::Vector{Any})
    (; graph, ports, have, want) = _kernel_parts(spec)
    length(types) == length(have) || return Any
    plan = ReactiveKernels.plan(spec; have=Tuple(have), want=Tuple(want))
    id(v) = ReactiveKernels.canon_id(graph, v.id)
    found = Dict{ReactiveKernels.ValueId,Any}(id(v) => T for (v, T) in zip(plan.have, types))
    for r in plan.recipes
        T = _inferred(r.op, Any[get(found, id(v), Any) for v in r.inputs])
        parts = length(r.outputs) == 1 ? (T,) : T <: Tuple && isconcretetype(T) ? fieldtypes(T) : ()
        for (v, part) in zip(r.outputs, parts)
            get(plan.producer, id(v), nothing) === r && (found[id(v)] = part)
        end
    end
    results = Any[get(found, id(ports[n]), Any) for n in want]
    length(results) == 1 ? only(results) : Tuple{results...}
end

# A choice whose arms are two of a vector, a matrix and a transposed vector is refused, whatever reads
# it, and also where its result has an example, from `hints` or from an earlier line:
# Julia gives `A * w` and `transpose(w) * w` other shapes, and a method has one. So
# the text of every equation that can hold a choice is read once more, by the rules of
# both passes and with Julia's own row for a name that holds one. `arms` gets the
# choices whose arms do not go together (`_find_apart!`). An arm without a layout is
# asked for the type that Julia infers for it, and says nothing where Julia infers
# none. What the text refuses beside that is no matter here, since the values have
# their examples. A name that such an equation gives a transposed vector by each arm
# holds one, as in `_find_rows!`.
function _check_arms(s, rules)
    layouts = s.layouts::_SourceLayouts
    values, rows = layouts.values, layouts.rows
    for rule in rules
        arms = Any[]
        given = Any[get(rows, n, get(values, n, _unknown_layout)) for n in rule.inputs]
        result = _asked_for_arms(rule.infer, given, arms)
        isempty(arms) || throw(ArgumentError(_arms_said(first(arms)...)))
        results = length(rule.outputs) == 1 ? (result,) : result isa Tuple ? result : ()
        for n in rule.outputs
            get(values, n, nothing) isa AbstractArray && !_layout_known(result) && _check_one_kind(s, rule, n)
        end
        for (n, value) in zip(rule.outputs, results)
            _has_row(value) && _has_flat(get(values, n, nothing)) && get!(rows, n, _row_sized(value, values[n]))
        end
    end
end
# A choice can stand where its arms are not asked, as below a name that a `let` gives a value without a layout. The type
# that Julia infers for the whole then has a vector and an array of another kind. A matrix and a transposed vector together
# are left to `_check_rows`, which asks what reads the name.
function _check_one_kind(s, rule::_LayoutRule, n::Symbol)
    T = _result_type(s, rule, n)
    kinds = sort!(unique!(filter!(!iszero, Any[_kind_of_type(A) for A in Base.uniontypes(T)])))
    length(kinds) > 1 && first(kinds) == 1 || return nothing
    m = rule.infer
    text = m isa _MathLayout && length(m.expressions) == 1 ?
        "`$(_said_text(_said_replaced(only(m.expressions), Dict{Symbol,Any}(m.spelling))))`" : "the line that gives $(_said_name(s, n)) its value"
    throw(ArgumentError("$text can give " *
        "$(_ARRAY_KINDS[1]) or $(_ARRAY_KINDS[kinds[2]]). A method has one shape for a value. Give both one shape, as " *
        "`vec(transpose(v))` is a vector, or put what reads the value into the arms of the choice"))
end
# `one` and `other` are what the arms of the choice `x` are.
function _arms_said(x, (one, other))
    begins = "One arm of `$(_said_text(x))` is $one and the other $other. "
    one == "a matrix" && return begins * "Julia calculates in different ways with the two, as `A * v` is a vector and " *
        "`transpose(v) * v` is a number, and a method has one shape for both. Put what reads the choice into its arms, where that " *
        "gives them one shape: `c ? sum(A) : sum(v)` for `sum(c ? A : transpose(v))`, and `c ? sum(A * v) : dot(v, v)` for the " *
        "one number of a product"
    begins * "A method has one shape for a value. Give both arms one shape, as `c ? w : vec(transpose(v))`, or put what reads the " *
        "choice into its arms, as `c ? sum(w) : sum(A)` for `sum(c ? w : A)`"
end
function _asked_for_arms(@nospecialize(infer), args::Vector{Any}, arms)
    # A call whose results have examples has the kernel in the place of its rule (`_CallLayout`).
    own = infer isa _CallLayout && !(infer.own isa _EquationLayout) ? _own_layout(infer.own) : infer
    own isa _EquationLayout ? _unless_refused(() -> own(args; again=true, arms)) : _unknown_layout
end
# What `ask` gives, or `other` where it is refused.
Base.@nospecializeinfer function _unless_refused(@nospecialize(ask), @nospecialize(other)=_unknown_layout)
    try
        ask()
    catch err
        err isa Union{ArgumentError,DimensionMismatch} || rethrow()
        other
    end
end
# Whether the text of the rule `infer`, or that of a kernel which it calls, holds a choice.
_may_choose(@nospecialize(infer)) = infer isa _MathLayout ? any(x -> _has_choice(x, infer.held, infer.author), infer.expressions) :
    infer isa _ResultsLayout ? _may_choose(infer.call) : infer isa _SizedLayout ? _may_choose(infer.own) :
    infer isa _RecipeLayout ? _has_choice(infer.recipe) :
    infer isa _CutLayout ? any(_has_choice, infer.plan.recipes) :
    infer isa _PartsLayout ? _may_choose(infer.own) :
    infer isa _MappedLayout ? _may_choose(infer.cell) :
    infer isa _CallLayout ? infer.own isa PureKernel ? _has_choice(getfield(infer.own, :spec)) : _may_choose(infer.own) : false
_has_choice(recipe::ReactiveKernels.Recipe) = _has_choice(recipe.source, Dict{Symbol,Any}(), _recipe_module(recipe))
Base.@nospecializeinfer _has_choice(@nospecialize(spec::ReactiveKernels.KernelSpec)) = any(_has_choice, getfield(spec, :graph).recipes)
_has_choice(@nospecialize(x), held::Dict{Symbol,Any}, author::Module) =
    x isa Expr && (_is_choosing(x, held, author) || any(a -> _has_choice(a, held, author), x.args))
# Whether `x` itself is a choice, or the call of a kernel that holds one.
function _is_choosing(x::Expr, held::Dict{Symbol,Any}, author::Module)
    x.head in (:if, :elseif) && return length(x.args) == 3
    x.head === :call || return false
    f = _callee(first(x.args), held, author)
    _chooses(f) || f isa ReactiveKernels.KernelSpec && _has_choice(f)
end
# The function or the kernel that a call names by `f`, or `nothing`.
function _callee(@nospecialize(f), held::Dict{Symbol,Any}, author::Module)
    scope = author
    if f isa GlobalRef
        scope, f = f.mod, f.name
    elseif Meta.isexpr(f, :., 2) && last(f.args) isa QuoteNode
        scope, f = _kr_module(first(f.args), author), last(f.args).value
    elseif f isa Symbol && haskey(held, f)
        f = held[f]
    end
    f isa Symbol ? (scope isa Module && isdefined(scope, f) ? getglobal(scope, f) : nothing) : f
end
_chooses(@nospecialize(f)) = f === Base.ifelse || f === Core.ifelse
# What the arms `a` and `b` of a choice are where they are arrays of two kinds, also inside a tuple or a named tuple, and
# `nothing` where they go together.
Base.@nospecializeinfer function _arms_apart(@nospecialize(a), @nospecialize(b))::Union{Nothing,Tuple{String,String}}
    if a isa AbstractVecOrMat && b isa AbstractVecOrMat
        i, j = minmax(_array_kind(a), _array_kind(b))
        return i == j ? nothing : (_ARRAY_KINDS[i], _ARRAY_KINDS[j])
    end
    a isa Tuple && b isa Tuple || a isa NamedTuple && b isa NamedTuple || return nothing
    nfields(a) == nfields(b) || return nothing
    for i in 1:nfields(a)
        found = _arms_apart(getfield(a, i), getfield(b, i))
        isnothing(found) || return found
    end
    nothing
end
const _ARRAY_KINDS = ("a vector", "a matrix", "a transposed vector")
Base.@nospecializeinfer _array_kind(@nospecialize(x)) = x isa _Row ? 3 : x isa AbstractVector ? 1 : 2
# The same of two types, where an arm has no layout.
Base.@nospecializeinfer function _types_apart(@nospecialize(A), @nospecialize(B))::Union{Nothing,Tuple{String,String}}
    i, j = minmax(_kind_of_type(A), _kind_of_type(B))
    iszero(i) || return i == j ? nothing : (_ARRAY_KINDS[i], _ARRAY_KINDS[j])
    A isa DataType && B isa DataType && (A <: Tuple && B <: Tuple || A <: NamedTuple && B <: NamedTuple) &&
        isconcretetype(A) && isconcretetype(B) && fieldcount(A) == fieldcount(B) || return nothing
    for k in 1:fieldcount(A)
        found = _types_apart(fieldtype(A, k), fieldtype(B, k))
        isnothing(found) || return found
    end
    nothing
end
# The kind of every array of the type `T`, and 0 where `T` is no array or can be of two kinds, as `AbstractMatrix` can.
Base.@nospecializeinfer _kind_of_type(@nospecialize(T)) = T === Union{} ? 0 : T <: _Row ? 3 : T <: AbstractVector ? 1 :
    T <: AbstractMatrix && typeintersect(T, _Row) === Union{} ? 2 : 0
# The type of an example, with `Any` for a part of which nothing is known.
Base.@nospecializeinfer function _layout_type(@nospecialize(x))
    x === _unknown_layout && return Any
    _layout_known(x) && return typeof(x)
    types = Tuple{Any[_layout_type(getfield(x, i)) for i in 1:nfields(x)]...}
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x)),types} : types
end

# A name keeps a transposed vector as a matrix of one row: that is what compiled
# Julia stores, while the interpreter holds Julia's own row. The two agree where
# Julia gives an equation the same shape for both. It does for `r .* c` and for
# `r * A`. It does not for `r * y`, a number for the row and a vector of one
# entry for the matrix, nor for `transpose(r)`. Such an equation is refused, also
# where one of its comparisons reads such a part (`_compared_apart`), and
# so is one that has a shape for one of the two alone, or for neither: its result
# has an example from elsewhere, and nothing says that the targets agree on it.
# With `sure`, the names of `rows` that it does not have can hold either of the two (`_find_rows!`).
function _check_rows(s, sure::Union{Nothing,Dict{Symbol,Any}}=nothing)
    layouts = s.layouts::_SourceLayouts
    rules, values, rows = layouts.rules, layouts.values, layouts.rows
    asked = falses(length(rules))
    while true
        k = findfirst(i -> !asked[i] && _reads_row(layouts, rules[i]) && all(n -> haskey(values, n), rules[i].inputs), eachindex(rules))
        isnothing(k) && return
        asked[k] = true
        for (n, value) in zip(rules[k].outputs, _row_shapes(s, rules[k], sure))
            _has_row(value) && !haskey(rows, n) || continue
            rows[n] = _row_sized(value, values[n])
            # What reads this name too is asked with both.
            foreach(i -> n in rules[i].inputs && (asked[i] = false), eachindex(rules))
        end
    end
end
_reads_row(layouts::_SourceLayouts, rule::_LayoutRule) =
    !_goes_back(rule.infer) && any(n -> haskey(layouts.rows, n), rule.inputs)
# The results of a rule that reads a transposed vector, with Julia's own row for it.
function _row_shapes(s, rule::_LayoutRule, sure=nothing)
    values, rows = s.layouts.values, s.layouts.rows
    flat = _shapes_asked(rule, Any[_kept_example(values[n]) for n in rule.inputs])
    row = try
        _shapes_asked(rule, Any[get(rows, n, values[n]) for n in rule.inputs])
    catch err
        err isa Union{ArgumentError,DimensionMismatch} || rethrow()
        map(_ -> _unknown_layout, rule.outputs)
    end
    for (value, other) in zip(row::Tuple, flat::Tuple)
        # Where one of the two has no shape, nothing says that Julia gives them another.
        known = _layout_known(value) && _layout_known(other)
        known && _same_layout(_kept_example(value), _kept_example(other)) || _refuse_row(s, rule, rows, known, sure)
    end
    found = _compared_apart(rule, Any[get(rows, n, values[n]) for n in rule.inputs], Any[_kept_example(values[n]) for n in rule.inputs])
    isnothing(found) || _refuse_row(s, rule, rows, true, sure, found)
    row
end
# An equation can have one shape for both and yet another value: `r * w == 5.0` is `true` or `false`, and compares a number for
# the row and a vector of one entry for the matrix. So the comparisons in the text of the rule are asked for the shapes of
# their operands with both. Returned are the first whose answer can depend on that and the operand that has two shapes.
# A comparison inside a function, also one that the text hands to `any`, is not seen, nor one of the variable of a generator.
struct _Comparisons
    found::Vector{Any}    # `(x, f, operands, layouts)`, in the order of the text
end
const _COMPARING = (===, !==, ==, !=, isequal, isapprox, <, <=, >, >=, isless, cmp, in, ∉)
# These compare the entries of what they are given with each other.
const _COMPARING_ENTRIES = (allequal, allunique, issubset, issetequal, isdisjoint)
_asks_shape(@nospecialize(f)) = f === ndims || f === length || any(g -> f === g, _COMPARING) || any(g -> f === g, _COMPARING_ENTRIES)
function _compared_apart(rule::_LayoutRule, row::Vector{Any}, flat::Vector{Any})
    asked = map((row, flat)) do args
        comparisons = _Comparisons(Any[])
        _asked_for_arms(rule.infer, args, comparisons)
        comparisons.found
    end
    # One text can stand for several: a chain is one text for all its pairs, and two blocks or two calls of one kernel can
    # hold the same. Both lists have them in one order. Where a call is not asked with one of the two, as an argument has no
    # shape there, that list is shorter, and each is held against all with its operands.
    for x in unique(Any[first(c) for c in first(asked)])
        these, those = map(found -> filter(c -> first(c) == x, found), asked)
        pairs = length(these) == length(those) ? collect(zip(these, those)) : [(a, b) for a in these for b in those if a[3] == b[3]]
        for ((_, f, operands, one), (_, _, _, other)) in pairs
            i = findfirst(i -> _shapes_differ(one[i], other[i]), eachindex(one))
            isnothing(i) || !_answers_apart(f, one, other, i) || return x, operands[i]
        end
    end
    nothing
end
# Whether two layouts of one operand have another shape in a part that both know.
function _shapes_differ(@nospecialize(a), @nospecialize(b))
    a isa Union{Tuple,NamedTuple} && b isa Union{Tuple,NamedTuple} && nfields(a) == nfields(b) &&
        return any(i -> _shapes_differ(getfield(a, i), getfield(b, i)), 1:nfields(a))
    _layout_known(a) && _layout_known(b) && !_same_layout(_kept_example(a), _kept_example(b))
end
# Whether `f` can give the operands `one` and `other` two answers, of which the entry `i` has two shapes. An array has one
# length in both. Two arrays or numbers that change together compare as before, as in `r * w == r * v`.
function _answers_apart(@nospecialize(f), one::Vector{Any}, other::Vector{Any}, i::Int)
    f === length && return one[i] isa Tuple
    any(g -> f === g, _COMPARING_ENTRIES) && return any(((a, b),) -> _entries_differ(_entries(a), _entries(b)), zip(one, other))
    f === (===) || f === (!==) || length(one) > 2 && return true
    (f === in || f === (∉)) || return length(one) == 1 || _pairs_apart(one, other)
    # The value is compared with each entry, and a number has the entry that a vector of it has. In `any(in(r * w), v)` the
    # value comes later.
    these, those = _entries(last(one)), _entries(last(other))
    length(one) == 1 && return _entries_differ(these, those)
    length(these) != length(those) || any(((a, b),) -> _pairs_apart((one[1], a), (other[1], b)), zip(these, those))
end
_pairs_apart(one, other) = !all(a -> a isa Union{Number,AbstractArray}, (one..., other...)) ||
    (ndims(one[1]) == ndims(one[2])) != (ndims(other[1]) == ndims(other[2]))
_entries_differ(these, those) = length(these) != length(those) ||
    any(((a, b),) -> _shapes_differ(a, b) || !(_layout_known(a) && _layout_known(b)), zip(these, those))
# One layout for each kind of entry that `in` finds in `x`.
_entries(@nospecialize(x)) = x isa Union{Tuple,NamedTuple} ? Any[x...] :
    x isa Union{Number,AbstractArray} && eltype(x) <: Number ? Any[zero(eltype(x))] : Any[_unknown_layout]
# Puts the comparisons that `x` itself makes on the list of `env`, each with the layouts of its operands.
function _note_comparisons!(x::Expr, env::Dict{Symbol,Any}, author::Module)
    calls = x.head === :call ? Any[x.args] :
        x.head === :comparison ? Any[Any[x.args[i], x.args[i-1], x.args[i+1]] for i in 2:2:length(x.args)-1] : ()
    for args in calls
        f = _callee(first(args), get(Dict{Symbol,Any}, env, _OF_THE_BLOCK), author)
        _asks_shape(f) || continue
        operands = Any[a for a in args[2:end] if !Meta.isexpr(a, (:parameters, :kw))]
        layouts = Any[_unless_refused(() -> _layout_expr(a, env, author)) for a in operands]
        said = haskey(env, _ARM_NAMES) ? Dict{Symbol,Any}(env[_ARM_NAMES]) : Dict{Symbol,Any}()
        push!(env[_ARMS_APART].found, (_said_replaced(x, said), f, Any[_said_replaced(a, said) for a in operands], layouts))
    end
end
# The transposed vectors of `x` with the length that the example has. A part beside one, of which the type of a
# function's result says no size, is the example's.
function _row_sized(@nospecialize(x), @nospecialize(example))
    x === _unknown_layout && return example
    x isa _Row && return _row_like(x, _layout_eltype(x), example isa Matrix ? size(example, 2) : length(x))
    x isa Union{Tuple,NamedTuple} && example isa Union{Tuple,NamedTuple} && nfields(x) == nfields(example) || return x
    fields = Tuple(Any[_row_sized(getfield(x, i), getfield(example, i)) for i in 1:nfields(x)])
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(fields) : fields
end
# What a called function says of its results. A function of Julia has the type of its
# result alone, so a transposed vector has no length here (`_row_sized`).
function _called_shapes(c::_CallLayout, args::Vector{Any})
    own = c.own isa _EquationLayout || c.own isa _CallableLayout ? c.own : _own_layout(c.own)
    own isa _CallableLayout && return _typed_example(Base.promote_op(own.callable, Any[typeof(a) for a in args]...))
    own isa _EquationLayout || return _unknown_layout
    # The results may have their examples because this refuses them.
    try
        own(args; again=true)
    catch err
        err isa Union{ArgumentError,DimensionMismatch} || rethrow()
        _unknown_layout
    end
end
_row_of_type(::Type{<:LinearAlgebra.Transpose{T}}) where {T} = _row_example(false, T, 0)
_row_of_type(::Type{<:LinearAlgebra.Adjoint{T}}) where {T} = _row_example(true, T, 0)
function _typed_example(@nospecialize(T))
    isconcretetype(T) || return _unknown_layout
    T <: _Row && return _row_of_type(T)
    if T <: Union{Tuple,NamedTuple}
        parts = Tuple(Any[_typed_example(P) for P in fieldtypes(T)])
        return T <: NamedTuple ? NamedTuple{fieldnames(T)}(parts) : parts
    end
    T <: Number && isbitstype(T) ? zero(T) : _unknown_layout
end
# One example for each result of the rule, by the rules of both passes.
function _shapes_asked(rule::_LayoutRule, args::Vector{Any})
    called = rule.infer isa _CallLayout
    result = called ? _called_shapes(rule.infer, args) : rule.infer(args)
    called || _layout_known(result) || !(rule.infer isa _EquationLayout) || (result = _ask_again(rule, args))
    length(rule.outputs) == 1 ? (result,) : result isa Tuple ? result : map(_ -> _unknown_layout, rule.outputs)
end
# With `known`, Julia gives the two another shape. Without it the build does not know both shapes.
# `compared` are a comparison in the text of the rule and its operand that has two shapes (`_compared_apart`).
# With `sure` the equation agrees for the names in it (`_check_rows`), so another one is what the words are about.
function _refuse_row(s, rule::_LayoutRule, rows, known::Bool, sure, compared=nothing)
    either = isnothing(sure) ? nothing : findfirst(n -> haskey(rows, n) && !haskey(sure, n), rule.inputs)
    open = !isnothing(either)
    name = rule.inputs[open ? either : findfirst(n -> haskey(rows, n), rule.inputs)]
    text = _equation_text(rule.infer, rule.inputs, map(n -> _text_name(s, n), rule.outputs))
    said = text isa String ? "`$text`" : "an equation that reads it"
    why = known ? "Julia gives $said another shape for the transposed vector than for that matrix, so the targets of this " *
        "method would disagree" : "the build knows no shape for $said, so it cannot tell whether the targets of this method agree there"
    if !isnothing(compared)
        x, operand = map(_said_text, compared)
        why = "Julia gives `$operand` another shape for the transposed vector than for that matrix, so `$x` can have another " *
            "answer on another target of this method"
    end
    called = rule.infer isa _CallLayout ? rule.infer.name : nothing
    instead = called isa Symbol ? "Give `$called` the vector itself, and transpose it in that function" :
        "Write the product of two vectors as `dot(x, y)`, or write `transpose(x)` in the equation that uses it, as in `transpose(x) * y`"
    # A value that the build made for itself has neither a name in the text nor words.
    given = get(s.build.said, name, nothing) isa String || _plain_name(_text_name(s, name)) ? _said_name(s, name) :
        "a value of this method"
    open && throw(ArgumentError("$given can be given a transposed vector or a matrix of one row, and the types do not " *
        "tell which. A name keeps either as a matrix, and $why. For a vector, give the name `vec(...)` of it, and " *
        "write `transpose(x)` in the equation that uses it. For a matrix, fill an array of its size, as in `r = zero(A)` and " *
        "then `r .= f(x)`"))
    throw(ArgumentError("$given is given a transposed vector. A name keeps " *
        "one as a matrix of one row, and $why. $instead"))
end
# The rule from the result of a copy back to what is copied. What is copied is
# no transposed vector for that.
_layout_back(args) = _kept_example(only(args))
# Those of `q = copy(p)` and of `q = deepcopy(p)`, lines that the build has as `q = p`. A write to a field asks for the
# difference (`_has_itself`).
_copied(args) = only(args)
_copied_deep(args) = only(args)
Base.@nospecializeinfer _gives_same(@nospecialize(infer)) = infer === only || infer === _copied || infer === _copied_deep

# The rule from a plain value to the name that takes it beside a named tuple, as `lead` in `lead, r = u, s`
# (`_kernel_store!`). It answers in the second pass alone, so it gives a shape only to a name that no other line gives
# one. The first pass would hold the two sides against each other, as `_source_copy` does for a line without a named
# tuple, and refuse `low, r = n, s` where `low` is a `Float64` and `n` an `Int`, which is built without this rule.
struct _BesideLayout <: _EquationLayout end
(::_BesideLayout)(args; again::Bool=false, arms=nothing) = again ? only(args) : _unknown_layout
# The rule from the array `w` to the name `u` of `w .= u` (`_kr_filled`), in the second pass alone too. Julia fills `w` with an
# array of its shape or with one number, and the type that it infers for `u` says which of them `u` is. The same rule from an
# array `u` gives `w` its shape, where `w` is what a function of `bindings` returned and nothing else knows its size.
struct _FilledLayout <: _EquationLayout
    source::Any
    name::Symbol
    asking::Base.RefValue{Bool}      # `_made_type` asks the lines that give `u` a value, and this one is among them
    rhs::Union{Nothing,_EquationLayout}
end
_FilledLayout(s, name, rhs=nothing) = _FilledLayout(s, name, Ref(false), rhs)
# In `w .= 2 .* A` the right side can be smaller than `w`. Its shape is a last resort once even the example of
# the whole value has given the field no shape. It cannot decide how a line is read while the method is built.
_last_fill(rule::_LayoutRule) = rule.infer isa _FilledLayout && !isnothing(rule.infer.rhs)
function (r::_FilledLayout)(args; again::Bool=false, arms=nothing)
    again && !r.asking[] || return _unknown_layout
    w = isnothing(r.rhs) ? only(args) : r.rhs(args; again, arms)
    w isa AbstractArray || return _unknown_layout
    r.asking[] = true
    T = try _made_type(r.source, r.name) finally r.asking[] = false end
    T <: Number && return _typed_example(T)
    # Where Julia infers nothing, `u` is taken for an array, as in `w = u`. One that can be a number too has no shape.
    T === Any && return w
    N, E = ndims(w), eltype(T)
    T <: AbstractArray{<:Any,N} && isconcretetype(E) ? _array_example(E, axes(w), (w,)) : _unknown_layout
end
# Whether a rule gives a shape to what a line reads, and so is none of the lines that give that name a value.
Base.@nospecializeinfer _goes_back(@nospecialize(infer)) = infer === _layout_back || infer isa _FilledLayout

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
# Before one is taken the equations are asked again, as at the end
# (`_more_layouts!`): what a line is read by has to be true there (`_check_told`).
# With `spare=false` the example of an input is not taken, and only what the
# equations and `hints` say is an answer (`_spare_hinted`).
function _layout_found(s, name::Symbol; again::Bool=false, spare::Bool=true, rounds::Bool=false)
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
            n in rule.outputs && !_last_fill(rule) && !(rule in rules) || continue
            push!(rules, rule)
            append!(pending, _with_sizes(s, rule).inputs)
        end
    end
    map!(rule -> _with_sizes(s, rule), rules, rules)
    among = Symbol[n for n in seen if haskey(layouts.spares, n) && (spare || _spare_hinted(s, n))]
    found, unanswered, input = copy(layouts.values), _LayoutRule[], nothing
    # A slice update asks only for the type of the index, which may come
    # from a table indexed by a round number. The round has type Int even
    # before its loop has a body. Keep that example local to this query
    # so it cannot decide a later branch by the size of the table.
    if rounds
        for n in seen
            n in s.build.rounds && get!(found, n, 1)
        end
    end
    while !haskey(found, name)
        k = findfirst(rule -> all(n -> haskey(found, n), rule.inputs), rules)
        if !isnothing(k)
            rule = popat!(rules, k)
            result = rule.infer(_operands(rule, found))
            _layout_known(result) || !(rule.infer isa _EquationLayout) || push!(unanswered, rule)
        elseif !isempty(unanswered) && (again || any(n -> !haskey(found, n), among))
            rule = popfirst!(unanswered)
            # Another equation may have given its results by now, as in `_more_layouts!`.
            all(n -> haskey(found, n), rule.outputs) && continue
            result = _ask_again(rule, _operands(rule, found))
        else
            # No rule can go on, and no equation is left that `again` asks once more: the example of an input whose
            # name the value has, as at the end (`_more_layouts!`).
            n = _next_spare(s, among, found, rules)
            isnothing(n) && return nothing
            input, example = layouts.spares[n]
            found[n] = _kept_example(example)
            continue
        end
        result === _unknown_layout && continue
        values = length(rule.outputs) == 1 ? (result,) : result
        values isa Tuple && length(values) == length(rule.outputs) || continue
        for (n, value) in zip(rule.outputs, values)
            _layout_known(value) && get!(found, n, _kept_example(value))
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

# The layouts of the built source `s` at other examples. `other` has the same
# inputs and hints with other sizes, and nothing was built from it. What the
# build of `s` handed on is handed on again, and its rules are asked again. That
# is all there is to a second build: no rule holds a size of an example, and the
# build writes none into the method. It compares sizes to decide a branch, and
# the branches of `s` stand (`_BuiltSize`, kernel_static.jl).
function _layouts_at(s, other)
    layouts = other.layouts
    for (name, example) in s.layouts.handed
        _record_layout!(other, name, example(layouts))
    end
    foreach(q -> _source_slot(other, q.name), s.quantities)
    copy!(layouts.rules, s.layouts.asked)
    method_layouts(other)
end

# What changes in the built source `s` where the inputs `moved`, `name => example`, have other sizes: for each name
# that gets another layout then, the ones of `moved` that it has it from; and the names of the equations that do not
# fit the new sizes. Such an equation keeps the layout of its result.
function _moved_layouts(s, moved::Dict{Symbol,Any})
    values, there = s.layouts.values, merge(s.layouts.values, moved)
    from = Dict{Symbol,Set{Symbol}}(n => Set((n,)) for n in keys(moved))
    # A value that took the example of one of these inputs takes its other one, as in `_layouts_at`.
    for (name, example) in s.layouts.handed
        example isa _InputExample && haskey(moved, example.from) || continue
        there[name], from[name] = _kept_example(moved[example.from]), Set((example.from,))
    end
    open() = [rule for rule in s.layouts.asked
        if any(n -> haskey(from, n), rule.inputs) && !all(n -> haskey(from, n), rule.outputs)]
    more = true
    while more
        more = false
        for rule in open()
            result = _shapes_or_nothing(rule, there)
            isnothing(result) && continue
            for (n, value) in zip(rule.outputs, result)
                _layout_known(value) && !haskey(from, n) || continue
                other = _kept_example(value)
                _same_layout(other, values[n]) && continue
                there[n], more = other, true
                from[n] = reduce(union, [from[i] for i in rule.inputs if haskey(from, i)])
            end
        end
    end
    from, Set{Symbol}(n for rule in open() if isnothing(_shapes_or_nothing(rule, there)) for n in rule.outputs if !haskey(from, n))
end
# The shapes that a rule gives, or nothing where its operands do not fit each other.
function _shapes_or_nothing(rule::_LayoutRule, values::Dict{Symbol,Any})
    try
        _shapes_asked(rule, _operands(rule, values))
    catch err
        err isa Union{ArgumentError,DimensionMismatch} || rethrow()
        nothing
    end
end
# The first equation of `rules` that does not fit the examples `values`, as its text has it; nothing where none shows it.
# `ctx` is the source that the rules were made with, which knows the names of the text.
function _unfit_equation(ctx, rules::Vector{_LayoutRule}, values::Dict{Symbol,Any})
    for rule in rules
        # The two sides of such a line can differ where the method is built, and it has no text of its own.
        rule.infer isa _BesideLayout && continue
        all(n -> haskey(values, n), rule.inputs) || continue
        result = _shapes_or_nothing(rule, values)
        fits = !isnothing(result) && all(zip(rule.outputs, result)) do (n, value)
            !_layout_known(value) || !haskey(values, n) || _same_layout(_kept_example(value), values[n])
        end
        fits || return _equation_text(rule.infer, rule.inputs, map(n -> _text_name(ctx, n), rule.outputs))
    end
    nothing
end

# The type of every entry input of an input-based source at its example. The
# source has it from the example itself (`_record_layout!`), for the inputs
# that the builder's caller added too (`_add_inputs!`), so it is there for an
# entry that no kernel takes, as a flag that a text reads as a bare condition.
function method_entry_types(s)
    isnothing(s.layouts) && return nothing
    Dict{Symbol,Any}(n => s.types[n] for n in s.entries if haskey(s.types, n))
end

# The example of `transpose(x)` and of `adjoint(x)` for a vector of numbers is
# Julia's own row, for as long as the equation that has it is read. The vector
# can be a view or a range, as an input or a function of `bindings` can give
# one. A row is no
# matrix of one row to Julia: `transpose(x) * y` is a number, and
# `A[1:1, :] * y` a vector of one entry. A name of the method keeps the example
# of a row as the plain matrix (`_kept_example`), and `_check_rows` refuses an
# equation for which that makes a difference.
const _Row = Union{LinearAlgebra.Transpose{T,<:AbstractVector{T}},LinearAlgebra.Adjoint{T,<:AbstractVector{T}}} where {T}
_row_example(flipped::Bool, T, n::Int) =
    flipped ? LinearAlgebra.Adjoint(Vector{T}(undef, n)) : LinearAlgebra.Transpose(Vector{T}(undef, n))
_row_like(@nospecialize(row), T, n::Int) = _row_example(row isa LinearAlgebra.Adjoint, T, n)
function _row_extent(flipped, T, axis)
    if axis isa _NamedExtent
        vector = _shape_array(T, (axis,))
        return flipped ? LinearAlgebra.Adjoint(vector) : LinearAlgebra.Transpose(vector)
    end
    _row_example(flipped, T, length(axis))
end

function _has_row(@nospecialize(x))
    x isa Union{Tuple,NamedTuple} || return x isa _Row
    for i in 1:nfields(x)
        _has_row(getfield(x, i)) && return true
    end
    false
end
# Whether `x` is or holds a matrix of one row, which is what a name keeps for a transposed vector.
function _has_flat(@nospecialize(x))
    x isa Union{Tuple,NamedTuple} || return x isa Matrix && size(x, 1) == 1
    for i in 1:nfields(x)
        _has_flat(getfield(x, i)) && return true
    end
    false
end
function _kept_example(@nospecialize(x), entries::Bool=false)
    _has_row(x) || return x
    x isa _Row && return entries ? _row_matrix(x) : _array_example(_layout_eltype(x), axes(x), ())
    fields = Tuple(Any[_kept_example(getfield(x, i), entries) for i in 1:nfields(x)])
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(fields) : fields
end

_row_matrix(x::_Row{T}) where {T} = Matrix{T}(x)

# A function of `bindings` whose result has a matrix of one row for its example in
# `hints`. The build sees that such a function returns a transposed vector where
# Julia knows the type of the result (`_called_shapes`). Where Julia does not, the
# first call tells, in the interpreter and in compiled Julia. `flat` has a flag for
# each result.
struct _MatrixResult{F,N}
    name::Symbol
    callable::F
    flat::NTuple{N,Bool}
end
function (m::_MatrixResult{F,N})(args...) where {F,N}
    result = m.callable(args...)
    any(map((flat, x) -> flat && _gives_row(x), m.flat, N == 1 ? (result,) : Tuple(result))) || return result
    isconcretetype(Base.promote_op(m.callable, map(typeof, args)...)) && return result
    throw(ArgumentError("`$(m.name)` returned a transposed vector, and the example of its result in `hints` is a matrix of one " *
        "row. Julia does not know the type of this result before the call, so the build took the example, and the targets of this " *
        "method would disagree. Return a matrix, as `reshape(x, 1, :)` is, or give a transposed vector as the example"))
end
_gives_row(x) = x isa _Row || x isa Union{Tuple,NamedTuple} && any(map(_gives_row, Tuple(x)))
Base.@nospecializeinfer function _checked_result(name::Symbol, @nospecialize(kernel), @nospecialize(examples::Tuple))
    flat = Bool[_has_flat(x) && !_has_row(x) for x in Any[examples...]]
    kernel isa BlackBoxKernel && any(flat) || return kernel
    native = getfield(kernel, :native)
    # The package's own functions return matrices.
    _reads_only(getfield(native, :callable)) && return kernel
    checked = _MatrixResult(name, getfield(native, :callable), Tuple(flat))
    BlackBoxKernel(getfield(kernel, :name), NativeBinding(checked, getfield(native, :into!), getfield(native, :reuse_first)),
        getfield(kernel, :jax))
end

function _array_example(T, ax, args)
    any(r -> r isa _NamedExtent, ax) && return _shape_array(T, ax)
    for a in args
        a isa AbstractArray && !(a isa _Row) && eltype(typeof(a)) === T && axes(a) == ax && return a
    end
    similar(Array{T}, ax)
end

_layout_eltype(@nospecialize(x)) = x isa AbstractArray ? eltype(typeof(x)) : typeof(x)

# The result of `+` and `-` over arrays, and of `*` and `/` with a number. A row
# stays one there, and so do rows of one kind.
function _linear_example(@nospecialize(fn), T, ax, args::Vector{Any})
    any(a -> a isa Union{_Special,LinearAlgebra.Symmetric}, args) && return _inferred_example(fn, args, ax)
    at = findfirst(a -> a isa _Row, args)
    if !isnothing(at)
        R = Base.promote_op(fn, Any[_storage_type(a) for a in args]...)
        R !== Union{} && R <: _Row && return _row_extent(args[at] isa LinearAlgebra.Adjoint, T, ax[2])
    end
    _array_example(T, ax, args)
end

function _product_example(@nospecialize(a), @nospecialize(b))
    a isa AbstractMatrix && b isa Union{AbstractMatrix,AbstractVector} || return _unknown_layout
    of_a, of_b = _array_axes(a), _array_axes(b)
    of_a[2] == of_b[1] || throw(DimensionMismatch("the product of arrays of the sizes $(map(length, of_a)) and $(map(length, of_b))"))
    ax = b isa AbstractVector ? (of_a[1],) : (of_a[1], of_b[2])
    T = Base.promote_op(*, _storage_type(a), _storage_type(b))
    T === Union{} && return _unknown_layout
    a isa _Row && b isa AbstractVector && return isconcretetype(T) && T <: Number ? zero(T) : _unknown_layout
    T <: AbstractArray && isconcretetype(eltype(T)) || return _unknown_layout
    T <: _Row && return _row_extent(a isa LinearAlgebra.Adjoint, eltype(T), of_b[2])
    any(x -> x isa Union{_Special,LinearAlgebra.Symmetric}, (a, b)) && return _inferred_example(*, Any[a, b], ax)
    _array_example(eltype(T),ax,(a,b))
end

function _layout_pure_scalar(@nospecialize(f), ts)
    all(t -> t <: Number, ts) || return nothing
    T, _ = _pure_scalar(f, ts)
    !isnothing(T) && isbitstype(T) && T <: Number ? T : nothing
end

# What the name `op` of a call stands for in a text of the module `author`. A
# name that the module gives a value itself is never Base's, also where it is
# no constant, as the name of a kernel is not. Then there is no answer here.
# A kernel is asked for its own layout before that (`_layout_expr`). `op` can also be the function itself, which the block
# around the text gives the name (`_layout_of_block`).
function _layout_callee(author, @nospecialize(op))
    if !(op isa Symbol)
        op
    elseif isdefined(author, op)
        isconst(author, op) ? getglobal(author, op) : nothing
    elseif op in (:dot, :cholesky, :logdet, :Symmetric, :transpose, :adjoint, :diag, :norm) && isdefined(LinearAlgebra, op)
        getglobal(LinearAlgebra, op)
    elseif isdefined(Base, op)
        getglobal(Base, op)
    end
end

# The functions that give one number for an array.
const _NUMBERS_OF_AN_ARRAY = (Base.sum, Base.prod, Base.maximum, Base.minimum, Base.all, Base.any, Base.length, Base.firstindex,
    Base.lastindex, LinearAlgebra.norm)

# The operands, with the matrix behind each `Symmetric`. This is a loop because `map` over a `Vector{Any}` is compiled
# again when another package gives `similar` a method (test/image_invalidation.jl).
function _plain_matrices(args::Vector{Any})
    plain = Any[]
    for a in args
        push!(plain, a isa LinearAlgebra.Symmetric ? parent(a) : a)
    end
    plain
end

function _layout_call(author, @nospecialize(op), args::Vector{Any}, broadcasted)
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
        mat isa Union{Matrix,_ShapeArray{<:Any,2}} && _layout_eltype(mat) <: Union{Float32,Float64} || return _unknown_layout
        size(mat,1) == size(mat,2) || throw(DimensionMismatch("Cholesky requires a square matrix"))
        # Only the representation and axes are needed. In particular, never
        # factor an input or inspect its numerical values to build a sampler.
        return LinearAlgebra.Cholesky(mat isa _ShapeArray ? mat : similar(mat), 'U', 0)
    elseif !broadcasted && fn === LinearAlgebra.Symmetric && length(args) in (1, 2) && first(args) isa Union{Matrix,_ShapeArray{<:Any,2}}
        m = first(args)
        size(m,1) == size(m,2) || throw(DimensionMismatch("Symmetric requires a square matrix"))
        return LinearAlgebra.Symmetric(m)
    elseif !broadcasted && (fn === LinearAlgebra.transpose || fn === LinearAlgebra.adjoint) &&
            length(args) == 1 && only(args) isa AbstractVecOrMat && !(only(args) isa _Special)
        a = only(args)
        a isa AbstractVector && _layout_eltype(a) <: Number &&
            return _row_extent(fn === LinearAlgebra.adjoint, _layout_eltype(a), axes(a,1))
        # The transpose of a row is a vector again.
        ax = a isa _Row ? (axes(a, 2),) : a isa AbstractVector ? (Base.OneTo(1), axes(a, 1)) : reverse(_array_axes(a))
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
    elseif !broadcasted && fn in (Base.firstindex, Base.lastindex) && length(args) == 2 &&
            first(args) isa AbstractArray && last(args) isa Integer
        return zero(Int)
    elseif !broadcasted && fn === Base.vec && length(args) == 1 && only(args) isa AbstractArray
        a = only(args)
        return _array_example(eltype(a), (_flat_extent(a),), (a,))
    elseif !broadcasted && fn === LinearAlgebra.diag && length(args) == 1 && only(args) isa AbstractMatrix
        a = only(args)
        return _array_example(eltype(a), (_shorter(_array_axes(a)...),), ())
    elseif !broadcasted && fn === LinearAlgebra.logdet && length(args) == 1 && only(args) isa LinearAlgebra.Cholesky
        return zero(eltype(only(args)))
    elseif !broadcasted && fn === (\) && length(args) == 2 && first(args) isa LinearAlgebra.Cholesky
        factor, rhs = args
        rhs isa Union{Vector,Matrix,_ShapeArray{<:Any,1},_ShapeArray{<:Any,2}} && eltype(rhs) === eltype(factor) || return _unknown_layout
        size(factor,1) == size(rhs,1) || throw(DimensionMismatch("Cholesky solve right-hand side"))
        return rhs
    elseif !broadcasted && fn === LinearAlgebra.dot && length(args) == 2 && all(x -> x isa AbstractArray, args)
        length(args[1]) == length(args[2]) || throw(DimensionMismatch("sampler dot product lengths"))
        T = Base.promote_op(LinearAlgebra.dot, typeof.(args)...)
        return isconcretetype(T) && T <: Number ? zero(T) : _unknown_layout
    elseif !broadcasted && fn in _NUMBERS_OF_AN_ARRAY && length(args) == 1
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
        # `2 .* low` is a triangle or a matrix, as the function of its entries gives zero for zero or not.
        any(a -> a isa _Special, arrays) && return _unknown_layout
        # Every other operand is a number, which has no axes to combine.
        return _array_example(T, _broadcast_axes(_plain_matrices(arrays)), _plain_matrices(args))
    elseif fn === (*) && length(arrays) == 2 && length(args) == 2
        return _product_example(args...)
    elseif fn in ((+),(-)) && length(arrays) == length(args)
        ax = _array_axes(first(arrays))
        all(a -> _array_axes(a) == ax, arrays) || throw(DimensionMismatch("sampler array addition or subtraction axes"))
        return _linear_example(fn, T, ax, args)
    elseif length(args) == 2 && length(arrays) == 1 && (fn === (*) || (fn === (/) && first(args) isa AbstractArray))
        return _linear_example(fn, T, _array_axes(only(arrays)), args)
    end
    _unknown_layout
end

# The forms that have a layout in the second pass only (`_resolve_layouts!`).
# It is asked where `_layout_call` has no answer.
function _layout_call_more(author, @nospecialize(op), args::Vector{Any}, broadcasted)
    fn = _layout_callee(author, op)
    broadcasted && return _unknown_layout
    algebra = _algebra_layout(fn, args)
    isnothing(algebra) || return algebra
    # The value of such a rule is that of its own equation (ReactiveKernels).
    fn isa ReactiveKernels.ScalarDerivativeRule && all(a -> a isa Number, args) &&
        return _number_or_unknown(Base.promote_op(fn, Any[typeof(a) for a in args]...))
    fn === (*) && length(args) == 2 && return _outer_example(args[1], args[2])
    # Three factors and more, two at a time from the left. Julia can take another order, with the same shape.
    fn === (*) && length(args) > 2 && return foldl(args) do product, factor
        _layout_known(product) || return product
        found = _layout_call(author, op, Any[product, factor], false)
        found === _unknown_layout ? _outer_example(product, factor) : found
    end
    if !isempty(args) && args[1] isa Number
        # A number is read as an array of one entry: `sum(transpose(x) * y)`.
        fn in _NUMBERS_OF_AN_ARRAY && length(args) == 1 && return _number_or_unknown(Base.promote_op(fn, typeof(args[1])))
        fn in (Base.size, Base.firstindex, Base.lastindex) && length(args) == 2 && args[2] isa Integer && return 0
    end
    fn isa Function || return _unknown_layout
    if (fn === Base.first || fn === Base.last) && length(args) == 1
        x = only(args)
        x isa Tuple && !isempty(x) && return fn === Base.first ? x[1] : x[end]
        x isa AbstractArray && _layout_eltype(x) <: Number && return _number_or_unknown(_layout_eltype(x))
    end
    joint = _joint_example(fn, args)
    joint === _unknown_layout ? _traced_example(fn, args) : joint
end
_number_or_unknown(@nospecialize(T)) = isconcretetype(T) && T <: Number ? zero(T) : _unknown_layout

# A kernel of the module, as in `y = k(x)`, for the examples of its inputs in their
# order (`_kernel_inputs`). ReactiveKernels puts the kernel's equations in the
# place of such a call, so the result has the layout that these equations give it.
# They are asked with the rules of both passes. Several results are a named tuple,
# in which one can lack a layout. An update gives each of them a quantity of its
# own (`_kernel_calls_named`, `_ResultsLayout`).
Base.@nospecializeinfer function _kernel_example(@nospecialize(spec::ReactiveKernels.KernelSpec), args::Vector{Any}, arms=nothing)
    (; graph, ports, have, want) = _kernel_parts(spec)
    length(have) == length(args) && !isempty(want) && allunique(want) || return _unknown_layout
    plan = ReactiveKernels.plan(spec; have, want)
    length(plan.have) == length(args) || return _unknown_layout
    results = _CutLayout(graph, ports, plan, copy(want), length(want) == 1)(args; again=true, arms)
    length(want) == 1 ? results : NamedTuple{Tuple(want)}(results)
end
# The equations of the kernel `spec`, its ports, and the names of its inputs and of its results.
Base.@nospecializeinfer _kernel_parts(@nospecialize(spec::ReactiveKernels.KernelSpec)) = (; graph=getfield(spec, :graph),
    ports=getfield(spec, :ports), have=getfield(spec, :have_names), want=getfield(spec, :want_names))

# The examples of the inputs of the kernel `spec` in the call `f(operands...)`, in
# their order, and the first input that the call leaves out and that has no example,
# or 0. ReactiveKernels says which argument goes to which input, as it does for the
# equation, and refuses a call that the kernel cannot take: a splat has a length here.
# There are no examples where it cannot say so before the run.
Base.@nospecializeinfer function _kernel_inputs(@nospecialize(spec::ReactiveKernels.KernelSpec), @nospecialize(f),
        operands::Vector{Any}, env, author)
    call = Expr(:call, f, operands...)
    bound, placed = ReactiveKernels._kernel_bind_call(call, spec, call, true)
    placed || return nothing, 0
    inputs, lacking = Any[], 0
    for a in bound.args[2:end]
        left_out = a isa ReactiveKernels._KernelOmittedArgument
        push!(inputs, left_out ? _default_example(getfield(a, :provider), copy(inputs)) : _layout_expr(a, env, author))
        left_out && lacking == 0 && !_layout_known(last(inputs)) && (lacking = length(inputs))
    end
    inputs, lacking
end
# The default of an argument, which ReactiveKernels keeps as a function of the
# arguments before it. Inference reads its code, as that of any other function, and
# nothing runs it. A number has a layout then, and so have several numbers together
# and a value that is the only one of its type, as `nothing` and `π`. The type of an
# array does not say its size, so an array has a layout only where the kernel's line
# writes its numbers out (`_written_example`). A draw or the time has none, since
# another reading would not give it again.
Base.@nospecializeinfer function _default_example(@nospecialize(provider), before::Vector{Any})
    types = Any[_layout_known(a) ? typeof(a) : Any for a in before]
    T = Base.promote_op(provider, types...)
    isconcretetype(T) || return _unknown_layout
    T <: Vector && return _written_example(provider, types, eltype(T))
    isbitstype(T) && Core.Compiler.is_effect_free(Base.infer_effects(provider, Tuple{types...})) || return _unknown_layout
    _default_of(T)
end
# The array of a default like `[0.5, 2.0]`. Julia keeps that text as one call of
# `Base.vect` with the numbers and the return of its result, so the numbers can be
# counted. A name or a call among them, as in `[0.5, rate]`, is no number of the text,
# and an array that is made in any other way has no layout.
Base.@nospecializeinfer function _written_example(@nospecialize(provider), types::Vector{Any}, @nospecialize(T))
    T <: Number && isbitstype(T) || return _unknown_layout
    # `code_lowered` collects its result without a type, and a package with a `similar` of its own would drop the compiled
    # code of all that calls it.
    found = methods(provider, Tuple{types...})
    code = length(found) == 1 ? Base.uncompressed_ir(only(found)).code : Any[]
    length(code) == 2 && last(code) === Core.ReturnNode(Core.SSAValue(1)) || return _unknown_layout
    call = first(code)
    Meta.isexpr(call, :call) && first(call.args) == GlobalRef(Base, :vect) && all(a -> a isa Number, call.args[2:end]) ||
        return _unknown_layout
    _array_example(T, (Base.OneTo(length(call.args) - 1),), ())
end
_default_of(@nospecialize(T)) = Base.issingletontype(T) ? T.instance :
    T <: Tuple ? Tuple(Any[_default_of(P) for P in fieldtypes(T)]) :
    T <: NamedTuple ? NamedTuple{fieldnames(T)}(Tuple(Any[_default_of(P) for P in fieldtypes(T)])) : _typed_example(T)

# The arguments of a call with each splat written out, as `both[1]` and `both[2]` for
# `both...`, or as `s = more.s` for a keyword of `more...`. `nothing` where the build
# does not know how many values there are, as for an array, or what a keyword is
# called, as for `name => v` behind the `;`.
_has_splat(operands) = any(a -> Meta.isexpr(a, :..., 1) || Meta.isexpr(a, :parameters) &&
    any(k -> !Meta.isexpr(k, :kw), a.args), operands)
function _without_splats(operands, env, author)
    # Julia reads a keyword among the arguments before those behind the `;`.
    written, keywords, behind = Any[], Any[], nothing
    for a in operands
        if Meta.isexpr(a, :parameters)
            behind = a.args
        elseif Meta.isexpr(a, :kw)
            push!(keywords, a)
        elseif !Meta.isexpr(a, :..., 1)
            push!(written, a)
        elseif Meta.isexpr(only(a.args), :tuple) && !_is_record(only(a.args))
            values = _without_splats(only(a.args).args, env, author)
            isnothing(values) && return nothing
            append!(written, values)
        else
            whole = _layout_expr(only(a.args), env, author)
            whole isa Union{Tuple,NamedTuple} || return nothing
            for k in keys(whole)
                push!(written, k isa Symbol ? Expr(:., only(a.args), QuoteNode(k)) : Expr(:ref, only(a.args), k))
            end
        end
    end
    isnothing(behind) && return append!(written, keywords)
    keywords = _keywords_written(append!(keywords, behind), env, author)
    isnothing(keywords) ? nothing : pushfirst!(written, Expr(:parameters, keywords...))
end
# The keywords of a call, with those of a splat by their names (`_give_keyword!`).
function _keywords_written(keywords::Vector{Any}, env, author)
    given = Any[]
    for a in keywords
        if Meta.isexpr(a, :kw, 2)
            _give_keyword!(given, first(a.args), a, false)
        elseif Meta.isexpr(a, :..., 1)
            whole = _layout_expr(only(a.args), env, author)
            whole isa NamedTuple || return nothing
            foreach(k -> _give_keyword!(given, k, Expr(:kw, k, Expr(:., only(a.args), QuoteNode(k))), true), keys(whole))
        else
            return nothing
        end
    end
    Any[a for (_, a, _) in given]
end

# The first call of a kernel in `x` that leaves out an argument whose default has no
# layout, for a refusal (`_refuse_absent`): the call, the argument, and the call that
# hands it over.
function _default_wanted(@nospecialize(x), env, author::Module)
    x isa Expr && x.head ∉ (:quote, :inert, :->, :generator) || return nothing
    for a in x.args
        found = _default_wanted(a, env, author)
        isnothing(found) || return found
    end
    f = x.head === :call ? first(x.args) : nothing
    kernel = _kernel_there(f, env, author)
    operands = isnothing(kernel) ? nothing : _without_splats(x.args[2:end], env, author)
    isnothing(operands) && return nothing
    _, at = _kernel_inputs(kernel, f, operands, env, author)
    iszero(at) && return nothing
    have = getfield(kernel, :have_names)
    keywords = Any[k for a in operands for k in (Meta.isexpr(a, :parameters) ? a.args : Meta.isexpr(a, :kw) ? (a,) : ())]
    placed = Any[a for a in operands if !Meta.isexpr(a, (:parameters, :kw))]
    if have[at] in getfield(ReactiveKernels._kernel_call_formals(kernel), :keywords)
        push!(keywords, Expr(:kw, have[at], :value))
    else
        append!(placed, have[length(placed)+1:at-1])
        push!(placed, :value)
    end
    x, have[at], Expr(:call, f, (isempty(keywords) ? () : (Expr(:parameters, keywords...),))..., placed...)
end
# Whether the kernel that an equation calls by `name` gives several results without their names. ReactiveKernels names
# them where it finds the kernel as it reads the text. The call of one that is defined below the text is made when the
# method runs, and its results are a plain tuple then.
_without_names(@nospecialize(kernel::ReactiveKernels.KernelSpec), @nospecialize(name), env) =
    length(getfield(kernel, :want_names)) > 1 && haskey(env, _CALLED_LATER) && name in env[_CALLED_LATER]
_calls_kernel(@nospecialize(x), env, author::Module) = x isa Expr && (any(a -> _calls_kernel(a, env, author), x.args) ||
    x.head === :call && !isnothing(_kernel_there(first(x.args), env, author)))
# The kernel that an equation calls by `f`: the one that the block around the text has under that name, and else the module's.
function _kernel_there(@nospecialize(f), env, author::Module)
    f isa Symbol && haskey(env, f) && return nothing
    held = _layout_of_block(env, f)
    held === _not_built ? _kr_kernel_called(f, author) : held isa ReactiveKernels.KernelSpec ? held : nothing
end
function _called_later(@nospecialize(x), env, author::Module)
    x isa Expr && x.head ∉ (:quote, :inert) || return nothing
    f = x.head === :call ? first(x.args) : nothing
    kernel = _kernel_there(f, env, author)
    !isnothing(kernel) && _without_names(kernel, f, env) && return f
    for a in x.args
        found = _called_later(a, env, author)
        isnothing(found) || return found
    end
    nothing
end
# The same pair as `_kernel_call_said` has, for an equation that gives a range, as `r = 1:n`.
function _range_said(rule::_LayoutRule)
    math = _own_rule(rule).infer
    math isa _MathLayout && length(math.expressions) == 1 && _from_to(only(math.expressions)) || return "", false
    "A name holds a number, an array, a tuple or a named tuple, and no range. Write the range where it is used, as in " *
        "`x[a:b]` or `for i in a:b`", true
end
# What the call of a kernel in the equation of `rule` lacks for a layout, as a sentence of the refusal, and whether it
# names the only way out. Empty where the equation calls no kernel, and where no call lacks one of the two things that
# are told apart here.
function _kernel_call_said(s, rule::_LayoutRule)
    rule = _own_rule(rule)
    own = rule.infer isa _CallLayout ? rule.infer.own : rule.infer
    math = own isa _ResultsLayout ? own.call : own
    math isa _MathLayout || return "", false
    # Whether a kernel is called is a question about names alone.
    names = _math_values(math, math.ports, true)
    any(x -> _calls_kernel(x, names, math.author), math.expressions) || return "", false
    env = _math_values(math, _operands(rule, s.layouts.values), true)
    for x in math.expressions
        later = _called_later(x, env, math.author)
        isnothing(later) || return "The kernel `$later` has several results and " *
            (_layout_of_block(env, later) === _not_built ? "is defined below the text, so ReactiveKernels did not find their " *
                "names where it read this call. Define `$later` above the text" :
                "is one of the block around the text, so ReactiveKernels did not find their names where it read this call. " *
                "Define `$later` in the module, above the text"), true
        found = _default_wanted(x, env, math.author)
        isnothing(found) && continue
        call, name, whole = found
        return "The call `$call` leaves out `$name`. The build computes no default and knows no shape for this one. Hand " *
            "the argument over, as in `$whole`. ", false
    end
    "", false
end

# That the equation of `rule` reads a local variable which the code around its kernel assigns again, as a sentence of the
# refusal, and whether that has the way out. The value of now says nothing about the shape at a run. An argument of a
# bound call is `unnamed`: `hints` can name no example for it before it has an equation of its own.
function _reassigned_said(rule::_LayoutRule, unnamed::Bool)
    infer = _own_rule(rule).infer
    src = infer isa _RecipeLayout ? ReactiveKernels.recipe_source(infer.recipe) : nothing
    (isnothing(src) || isempty(src.reassigned)) && return "", false
    name = first(src.reassigned)
    said = "It reads `$name`, which gets more than one value around the kernel, so the build cannot take a shape from the " *
        "value that it has now. "
    unnamed || return said, false
    said * "Give the argument an equation of its own before the call, as in `a = $(_text_said(src.body))`, and an example of it " *
        "in `hints`, as in `hints=(; a=0.0)` for a number. Where the method is to keep the value of now, give that a name before " *
        "the kernel, as in `$(name)_now = $name`", true
end

# Why the choice in the equation of `rule` has no layout, as a sentence of the refusal, where each arm has one, and whether
# that sentence has the way out.
function _choice_said(s, rule::_LayoutRule)
    rule = _own_rule(rule)
    math = rule.infer
    math isa _MathLayout && length(math.expressions) == 1 || return "", false
    x = _strip_block(only(math.expressions))
    Meta.isexpr(x, (:if, :elseif), 3) || return "", false
    env = _math_values(math, _operands(rule, s.layouts.values), true)
    a, b = _layout_expr(x.args[2], env, math.author), _layout_expr(x.args[3], env, math.author)
    if isnothing(a) != isnothing(b)
        taken = get(s.build.handed_as, first(rule.outputs), nothing)
        what = isnothing(taken) ? "The value" : "`$(first(taken))`, the argument of `$(last(taken))`,"
        advice = isnothing(taken) ? "write what follows for each arm under an `if` of its own" :
            "write a call of `$(last(taken))` for each arm, under an `if`"
        return "$what would be `nothing` or not as the run decides, and whether a value is `nothing` is fixed when the method is " *
            "built. Instead, $advice. ", true
    end
    _layout_known(a) && _layout_known(b) || return "", false
    _same_layout(a, b) && return "One arm of this choice is or holds a matrix of one row, and the other a transposed vector " *
        "in its place. Julia can calculate in different ways with the two, so the build gives such a choice no shape. ", false
    "The arms of this choice, $(typeof(a)) and $(typeof(b)), must agree in type and array axes. ", false
end

# A vector times a matrix of one row, as `x * transpose(y)`. A name that is given
# `transpose(y)` has a plain matrix for its example. Julia multiplies the two
# entry by entry for the transpose and by its matrix product for the matrix, and
# the element types differ for two arrays of flags. Beside such a name these have
# no layout here. Beside the transpose itself they have that of `x .* transpose(y)`,
# which is Julia's `BitMatrix` too.
function _outer_example(@nospecialize(a), @nospecialize(b))
    _storage_type(a) <: Vector && _storage_type(b) <: Union{Matrix,_Row} || return _unknown_layout
    size(b, 1) == 1 || throw(DimensionMismatch(
        "a vector of $(length(a)) entries times a matrix of $(size(b, 1)) rows; the matrix needs one row, as `transpose(y)` has"))
    T = _layout_pure_scalar(*, Any[eltype(typeof(a)), eltype(typeof(b))])
    product = Base.promote_op(*, _storage_type(a), _storage_type(b))
    !isnothing(T) && (product === Matrix{T} || T === Bool && product === BitMatrix) || return _unknown_layout
    _array_example(T, (axes(a, 1), axes(b, 2)), ())
end

# Several numbers that a function of Julia returns together, as `divrem(k, 2)`,
# or under names, as `(; mu, m) = restart(step_size)`. It may take numbers
# together too, as `update((; mu, m), rate)`. As for one number, inference
# reads the function's code and never runs it, and only a pure function has a
# layout. One number that it makes of such numbers has a layout too, as
# `mean_of((; mu, m))`. For numbers alone `_layout_call` has said what there is.
function _joint_example(@nospecialize(fn), args::Vector{Any})
    all(a -> a isa Number || _is_numbers(a), args) || return _unknown_layout
    T, _ = _pure_scalar(fn, Any[typeof(a) for a in args])
    !isnothing(T) && T <: Number && !any(_is_numbers, args) ? _unknown_layout : _numbers_example(T)
end
# The example of a result of the type `T`: one number, or several in a tuple or a
# named tuple that holds nothing else.
function _numbers_example(@nospecialize(T))
    T isa DataType && isbitstype(T) || return _unknown_layout
    T <: Number && return zero(T)
    T <: Union{Tuple,NamedTuple} || return _unknown_layout
    parts = Any[fieldtypes(T)...]
    !isempty(parts) && all(t -> t <: Number, parts) || return _unknown_layout
    zeros = Tuple(Any[zero(t) for t in parts])
    T <: NamedTuple ? NamedTuple{fieldnames(T)}(zeros) : zeros
end
# An array can be an argument of a recorded method, as in `all_near(before, after, tolerance)`.
# Registration supplies source for translation. It proves neither purity nor the safety
# of a write. Ask Julia for the result type without running the function. A transposed
# vector kept as a matrix of one row could select another method, so has no layout here.
function _traced_example(@nospecialize(fn), args::Vector{Any})
    any(a -> a isa _Row, args) && return _unknown_layout
    types = Any[typeof(a) for a in args]
    # Even a method with keyword defaults dispatches on the positional arguments
    # here. The source tables alone can select a broader method, or retain the
    # source of a method since replaced under the same signature.
    selected = Base._which(Tuple{typeof(fn), types...}; raise=false)
    isnothing(selected) && return _unknown_layout
    for sources in (ReactiveKernels._traceable_source, ReactiveKernels._traceable_keyword_source)
        # Two recorded signatures can be ambiguous even when a third,
        # unrecorded one resolves the call. Check before querying the table.
        signature = Tuple{typeof(sources), Type{typeof(fn)}, (Type{T} for T in types)...}
        record = Base._which(signature; raise=false)
        isnothing(record) && return _unknown_layout
        source = sources(typeof(fn), types...)
        isnothing(source) && continue
        selected.method.sig == source[4] || continue
        selected.method.primary_world <= record.method.primary_world || continue
        # A wrapper that supplies omitted positional arguments dispatches
        # again. Its signature says nothing about the method called then.
        length(source) >= 9 && !isempty(source[9]) && return _unknown_layout
        return _numbers_example(Base.promote_op(fn, types...))
    end
    _unknown_layout
end
_is_numbers(@nospecialize(x)) = x isa Union{Tuple,NamedTuple} && nfields(x) > 0 && all(i -> getfield(x, i) isa Number, 1:nfields(x))

# A call with keywords on numbers, or entry by entry over arrays when dotted.
# As for `_layout_call`, inference reads the function's code and never runs it.
function _layout_keyword_call(author, @nospecialize(op), args::Vector{Any}, @nospecialize(keywords::NamedTuple), broadcasted)
    !(op isa Symbol) || isdefined(author, op) && isconst(author, op) || return _unknown_layout
    fn = op isa Symbol ? getglobal(author, op) : op
    fn isa Function && all(v -> v isa Number, values(keywords)) || return _unknown_layout
    arrays = filter(a -> a isa AbstractArray, args)
    ts = Any[_layout_eltype(a) for a in args]
    all(t -> t <: Number, ts) && (broadcasted || isempty(arrays)) || return _unknown_layout
    T, _ = _pure_scalar(Core.kwcall, Any[typeof(keywords), typeof(fn), ts...])
    !isnothing(T) && isbitstype(T) && T <: Number || return _unknown_layout
    isempty(arrays) ? zero(T) : _array_example(T, _broadcast_axes(arrays), args)
end

# What an anonymous function returns for one entry of each array.
function _layout_entry(@nospecialize(f::Expr), arrays::Vector{Any}, env, author)
    names = _kr_own_names(first(f.args))
    length(names) == length(arrays) && all(a -> a isa AbstractArray, arrays) || return _unknown_layout
    inner = copy(env)
    for (n, a) in zip(names, arrays)
        eltype(a) <: Number && isbitstype(eltype(a)) || return _unknown_layout
        inner[n] = zero(eltype(a))
        _know_size!(inner, n, nothing)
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
    !haskey(env, f) && _layout_of_block(env, f) === _not_built &&
    isdefined(author, f) && isdefined(Base, f) && getglobal(author, f) === getglobal(Base, f)

# One element of what a generator runs over: an index of `eachindex(x)` or of
# `axes(x, d)` for an `Array`, a number of `a:b`, or an entry of an array of
# numbers.
function _layout_range_entry(@nospecialize(range), env::Dict{Symbol,Any}, author::Module)
    if range isa Expr && range.head === :call && !isempty(range.args)
        f = range.args[1]
        if f isa Symbol && _layout_names_base(f, env, author)
            operands = range.args[2:end]
            values = Any[_layout_expr(a, env, author) for a in operands]
            if f === :eachindex && length(values) == 1 && values[1] isa Union{Array,_Row}
                return 0
            elseif f === :axes && length(values) == 2 && values[1] isa Union{Array,_Row} && operands[2] isa Integer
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

# The axis that a comprehension gets from one of its ranges, and `nothing` where the build cannot know it: `1:n` has the
# length that the run gives `n`, unless `n` is a size, as in `1:length(v)` (`_size_axis`).
function _layout_range_axis(@nospecialize(range), env::Dict{Symbol,Any}, author::Module)
    if Meta.isexpr(range, :call) && range.args[1] isa Symbol && _layout_names_base(range.args[1], env, author)
        f, operands = range.args[1], range.args[2:end]
        if f === :(:)
            axis = length(operands) == 2 ? _axis_between(range, env, author) : nothing
            return isnothing(axis) ? nothing : _plain_axis(axis)
        elseif f === :eachindex && length(operands) == 1
            over = _layout_expr(only(operands), env, author)
            return over isa Array ? _flat_extent(over) : nothing
        elseif f === :axes && length(operands) == 2 && operands[2] isa Integer
            over = _layout_expr(first(operands), env, author)
            return over isa Array && operands[2] >= 1 ? axes(over, operands[2]) : nothing
        end
    end
    over = _layout_expr(range, env, author)
    over isa Vector ? axes(over, 1) : nothing
end
# `[cell for i in eachindex(v), j in axes(A, 2)]`: an array with an axis for each range, of numbers of the type that the
# cell has at one element of every range. Only the second pass asks, as for a choice.
function _layout_comprehension(x::Expr, env::Dict{Symbol,Any}, author::Module)
    generator = only(x.args)
    Meta.isexpr(generator, :generator) || return _unknown_layout
    cell, condition, variables, ranges = _generator_parts(generator)
    isnothing(condition) || return _unknown_layout
    inner, extents = copy(env), Any[]
    for i in eachindex(variables)
        variable, entry = variables[i], _layout_range_entry(ranges[i], env, author)
        extent = _layout_range_axis(ranges[i], env, author)
        variable isa Symbol && entry isa Number && !isnothing(extent) || return _unknown_layout
        inner[variable] = entry
        push!(extents, extent)
    end
    value = _layout_expr(cell, inner, author)
    value isa Number && isbitstype(typeof(value)) ? _array_example(typeof(value), Tuple(extents), ()) : _unknown_layout
end

# What `sum(y -> ..., range)` runs over. `1:n` and `eachindex(x)` have no shape: an array of one entry of their type
# stands for them.
function _layout_run_over(@nospecialize(range), env::Dict{Symbol,Any}, author::Module)
    Meta.isexpr(range, :call) && first(range.args) in (:(:), :eachindex, :axes) || return _layout_expr(range, env, author)
    entry = _layout_range_entry(range, env, author)
    entry isa Number ? [entry] : _unknown_layout
end

# What a sum starts from. `zero(eltype(x))` and `one(eltype(x))` are numbers of
# the type of the entries of `x`; the value of a call does not tell that, since
# `eltype(x)` is no number.
function _layout_start(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    value = _layout_expr(x, env, author)
    value === _unknown_layout ? _layout_typed_number(x, env, author) : value
end
function _layout_typed_number(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    Meta.isexpr(x, :call, 2) || return _unknown_layout
    f, inner = x.args[1], x.args[2]
    f isa Symbol && (f === :zero || f === :one) && _layout_names_base(f, env, author) || return _unknown_layout
    Meta.isexpr(inner, :call, 2) && inner.args[1] === :eltype && _layout_names_base(:eltype, env, author) || return _unknown_layout
    of = _layout_expr(inner.args[2], env, author)
    of === _unknown_layout && return _unknown_layout
    T = _layout_eltype(of)
    T <: Number && isbitstype(T) ? zero(T) : _unknown_layout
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
        _know_size!(inner, variable, nothing)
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
        "give `init` that type, as $(_typed_starts(T)) for a number `x` of that type"))
    zero(T)
end
# `sum(abs2, v; init=x)` and `maximum(v, init=x)`: a number of the type that the reduction has without its start, joined
# with a start of the type of `x`. Over no values the result is `init` itself. So a start of another type has no layout.
const _JOINS = (; sum=Base.add_sum, prod=Base.mul_prod, maximum=max, minimum=min)
function _layout_started(scope::Module, f::Symbol, operands, env::Dict{Symbol,Any}, author::Module)
    placed = Any[a for a in operands if !Meta.isexpr(a, (:parameters, :kw))]
    named = Any[k for a in operands for k in (Meta.isexpr(a, :parameters) ? a.args : Meta.isexpr(a, :kw) ? (a,) : ())]
    length(named) == 1 || return _unknown_layout
    start = named[1]
    start isa Expr && start.head === :kw && length(start.args) == 2 && start.args[1] === :init || return _unknown_layout
    from = _layout_start(start.args[2], env, author)
    value = _layout_expr(Expr(:call, GlobalRef(scope, f), placed...), env, author)
    from isa Number && value isa Number || return _unknown_layout
    T = Base.promote_op(getfield(_JOINS, f), typeof(from), typeof(value))
    typeof(from) === T && isbitstype(T) ? zero(T) : _unknown_layout
end
# The forms of an `init` of the type `T` that are built, for the words above. `zero(Float64)` is none: an equation reads
# `Float64` as a value of the run (`_type_read`).
function _typed_starts(@nospecialize(T))
    written = T === Float64 ? "0.0" : T === Float32 ? "0.0f0" : T === Int64 ? "0" : nothing
    isnothing(written) ? "`init=zero(x)` does" : "`init=$written` does, and `init=zero(x)`"
end

# In the second pass the names of an equation hold this one too, which no text
# can spell. It reaches every part of the equation with them.
const _SECOND_PASS = Symbol("#second pass")
# The functions of `_MathLayout`'s `later` go the same way.
const _CALLED_LATER = Symbol("#called later")
# So does this one, where the block around the text binds a name that the equation calls: what stands under it is a
# dictionary of these names. Such a name goes before one of the module, as in Julia.
const _OF_THE_BLOCK = Symbol("#of the block")
# A recipe from a pure ReactiveKernels `@kernel` leaves module constants as bare
# symbols in its source AST, whereas an update `@kernel` rewrites them ahead of
# layout inference. `_field_layout` sets this key so `_layout_expr` resolves them
# in the recipe's module when no local or parameter binds the name.
const _MODULE_VALUES = Symbol("#module values")
# And so does this one, for `_check_arms` alone: what stands under it is a list, which gets the choices whose arms do not go
# together, each once and with what its arms are (`_arms_apart`).
const _ARMS_APART = Symbol("#arms apart")
const _ARM_NAMES = Symbol("#arm names")
_asks_arms(env::Dict{Symbol,Any}) = haskey(env, _ARMS_APART)
_arms_of(env::Dict{Symbol,Any}) = get(env, _ARMS_APART, nothing)
function _tell_apart!(env::Dict{Symbol,Any}, x::Expr, @nospecialize(a), @nospecialize(b), author::Module)
    _arms_of(env) isa Vector || return nothing
    kinds = _arms_apart(a, b)
    if isnothing(kinds) && !(_layout_known(a) && _layout_known(b))
        # The last two parts of `c ? a : b` and of `ifelse(c, a, b)` are the arms.
        kinds = _types_apart(_arm_type(a, x.args[end-1], env, author), _arm_type(b, x.args[end], env, author))
    end
    isnothing(kinds) && return nothing
    # An `elseif` is said as the choice that it is.
    x.head === :elseif && (x = Expr(:if, Any[_strip_block(part) for part in x.args]...))
    haskey(env, _ARM_NAMES) && (x = _said_replaced(x, Dict{Symbol,Any}(env[_ARM_NAMES])))
    arms = env[_ARMS_APART]::Vector{Any}
    any(y -> first(y) == x, arms) || push!(arms, x => kinds)
    nothing
end
# The type of the arm `x` with the layout `a`: that of its example, or the one that Julia infers from the examples of the
# names in it. A name that has none, and one that the block around the text or a `let` binds, can be anything.
function _arm_type(@nospecialize(a), @nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    _layout_known(a) && return typeof(a)
    types = Dict{Symbol,Any}(n => Any for n in keys(get(Dict{Symbol,Any}, env, _OF_THE_BLOCK)::Dict{Symbol,Any}))
    foreach(((n, value),) -> types[n] = _layout_type(value), env)
    _text_type(x, types, author)
end
# The layout of `x`, the right side of an equation. `_check_arms` has every choice in it asked first, each in its own
# place: a shape needs only some parts of a text, and stops at one that has none or that is refused.
function _layout_of_text(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    _asks_arms(env) || return _layout_expr(x, env, author)
    _find_apart!(x, env, author)
    _unless_refused(() -> _layout_expr(x, env, author))
end
# Asks every choice in `x`, and every call of a kernel that holds one, for its layout, which tells the choices whose arms
# do not go together (`_tell_apart!`). A name that a `let` or a block binds has the layout of its value from there on. Any
# other name that a part of `x` binds has none there: those of a function, a generator and a loop, and those of
# `let (a, b) = pair`.
function _find_apart!(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    x isa Expr && x.head ∉ (:quote, :inert) || return nothing
    if x.head in (:let, :block)
        _unless_refused(() -> _layout_of_lines(x, env, author; look=true))
        return nothing
    end
    for (part, names) in _unless_refused(() -> _parts_with_names(x, Symbol[]), ())
        inner = isempty(names) ? env : copy(env)
        foreach(n -> (inner[n] = _unknown_layout; _know_size!(inner, n, nothing)), names)
        _find_apart!(part, inner, author)
    end
    held = get(Dict{Symbol,Any}, env, _OF_THE_BLOCK)::Dict{Symbol,Any}
    if _arms_of(env) isa _Comparisons
        _note_comparisons!(x, env, author)
        # A called kernel has its own.
        x.head === :call && _callee(first(x.args), held, author) isa ReactiveKernels.KernelSpec || return nothing
    elseif !_is_choosing(x, held, author)
        return nothing
    end
    _unless_refused(() -> _layout_expr(x, env, author))
    nothing
end
# The layout of a `let`, a block, a `do` block, a choice, `a && b` and `a || b`, and `nothing` for any other expression. Only
# the second pass asks, so no name that has a shape from elsewhere is given another one by these.
# - The arms of a choice must have one layout, which is then that of the choice, whichever arm runs or is built. For the
#   question whether the value is one number, two numbers of any type are enough.
#   A matrix of one row does not go with a transposed vector, although both have the same layout (`_same_layout`): Julia can
#   give what reads the choice another shape for the two, as `A * w` and `transpose(v) * w`, and `_check_rows` knows a name
#   as the one or the other, and not as either. It asks again where a name that an arm reads holds a transposed vector.
#   Where the condition asks sizes alone, as `size(V, 2) == 0`, its answer is known, and the choice has the layout of the arm
#   that is taken (`_size_answer`). The other arm can be of another size, or have no value at this one.
# - What a `let` or a block binds has the layout of its value there. A function that it defines has none, also where the
#   module has one of that name, and neither has a name that a loop or an arm gives a value.
function _layout_of_form(x::Expr, env::Dict{Symbol,Any}, author::Module)
    if x.head === :do && Meta.isexpr(first(x.args), :call)
        return _layout_expr(_do_as_call(x), env, author)
    elseif x.head in (:if, :elseif) && length(x.args) == 3
        taken = _asks_arms(env) ? nothing : _size_answer(first(x.args), env, author)
        isnothing(taken) || return _layout_expr(x.args[taken ? 2 : 3], env, author)
        a, b = _layout_expr(x.args[2], env, author), _layout_expr(x.args[3], env, author)
        _tell_apart!(env, x, a, b, author)
        _layout_known(a) && _layout_known(b) && _same_layout(a, b) || return _unknown_layout
        return isnothing(_arms_apart(a, b)) ? a : _unknown_layout
    elseif x.head in (:&&, :||)
        return all(a -> _layout_expr(a, env, author) isa Bool, x.args) ? false : _unknown_layout
    elseif x.head in (:let, :block)
        return _layout_of_lines(x, env, author)
    end
    nothing
end
# The layout of the `let` or the block `x`: its lines one after the other, those in the head of a `let` first. The last one
# has the value. What the body of a `let` declares is its own from the body on: the `z` of `let v = z; local z = 1.0; v end`
# is the one from around it. A line that gives something else than a name its value, as `(a, b) = pair`, ends that, and
# there is no layout. With `look` the lines are read for their choices (`_find_apart!`), and it does not end there: the
# names of such a line have no layout from it on.
function _layout_of_lines(x::Expr, env::Dict{Symbol,Any}, author::Module; look::Bool=false)
    names, value = copy(env), _unknown_layout
    hide!(declared) = foreach(n -> (names[n] = _unknown_layout; _know_size!(names, n, nothing)), declared)
    x.head === :block && hide!(_declared_names!(Symbol[], x))
    lines = Tuple{Bool,Any}[(x.head === :let && i == 1, line) for (i, part) in enumerate(x.args)
        for line in (Meta.isexpr(part, :block) ? part.args : Any[part])]
    in_head = x.head === :let
    for (of_head, line) in lines
        in_head && !of_head && hide!(_let_locals(x))
        in_head = of_head
        line isa LineNumberNode && continue
        Meta.isexpr(line, :local, 1) && Meta.isexpr(only(line.args), :(=), 2) && (line = only(line.args))
        name, given, others = _given_in_line(line)
        isnothing(others) || look || return _unknown_layout
        # What a part of the line gives a name is not followed, as in `flag && (e = x)` or in a loop. A block and a `let`
        # are read in their order, and what they give a name counts after them.
        forget() = hide!(_assigned_outside!(Symbol[], given))
        in_order = Meta.isexpr(given, (:block, :let))
        in_order || forget()
        look && _find_apart!(given, names, author)
        value = !look ? _layout_expr(given, names, author) : isnothing(name) ? _unknown_layout :
            _unless_refused(() -> _layout_expr(given, names, author))
        size = isnothing(name) ? nothing : _unless_refused(() -> _size_axis(given, names, author), nothing)
        in_order && forget()
        isnothing(name) || (names[name] = value; _know_size!(names, name, size))
        isnothing(others) || hide!(others)
    end
    value
end
# The name to which the line `x` of a `let` or of a block gives a value, or `nothing`; what it gives; and the names of a line
# that gives one to something else than a name, or `nothing`. A function that a line defines is read whole, since its
# arguments are its own.
function _given_in_line(@nospecialize(x))
    Meta.isexpr(x, :(=), 2) || return nothing, x, nothing
    left, right = x.args
    left isa Symbol && return left, right, nothing
    _is_function(x) ? (nothing, x, _kr_names_given!(Symbol[], _kr_method_name(x))) :
        (nothing, right, _kr_names_given!(Symbol[], left))
end
function _layout_of_block(env::Dict{Symbol,Any}, @nospecialize(f))
    f isa Symbol && haskey(env, _OF_THE_BLOCK) || return _not_built
    get(env[_OF_THE_BLOCK]::Dict{Symbol,Any}, _kr_undotted(f), _not_built)
end

function _layout_expr(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    x isa Number && return x
    x isa QuoteNode && return x.value
    x isa GlobalRef && return getglobal(x.mod, x.name)
    if x isa Symbol
        haskey(env,x) && return env[x]
        x in (:Inf,:NaN,:π,:nothing,:missing) && return getfield(Base,x)
        haskey(env, _MODULE_VALUES) && isdefined(author, x) && isconst(author, x) && return getglobal(author, x)
    end
    x isa Expr || return _unknown_layout
    form = haskey(env, _SECOND_PASS) ? _layout_of_form(x, env, author) : nothing
    isnothing(form) || return form
    if x.head === :ref
        a = _layout_expr(first(x.args),env,author)
        idx = x.args[2:end]
        if a isa Union{Tuple,NamedTuple} && length(idx) == 1
            at = only(idx)
            if at isa Symbol
                held = _layout_of_block(env, at)
                at = held !== _not_built ? held :
                    (haskey(env, _MODULE_VALUES) && !haskey(env, at) && isdefined(author, at) && isconst(author, at) ?
                        getglobal(author, at) : _not_built)
            end
            if at isa Int
                # Julia stops at `(u, v)[3]`, and only where it gets there.
                return 1 <= at <= nfields(a) ? getfield(a, at) : _unknown_layout
            end
        elseif a isa AbstractArray && (length(idx) == 1 || length(idx) == ndims(a))
            T = eltype(typeof(a))
            isbitstype(T) && T <: Number || return _unknown_layout
            # One index drops its axis, a vector of indices brings its own,
            # and a colon keeps the array's.
            kept = Any[]
            # `end` and `begin` are whole numbers there.
            again = haskey(env, _SECOND_PASS)
            inner = again ? merge(env, Dict{Symbol,Any}(:end => 0, :begin => 0)) : env
            for (d, i) in enumerate(idx)
                part = again ? _range_axis(i, length(idx) == 1 ? _flat_extent(a) : axes(a, d), env, author) : nothing
                isnothing(part) || (push!(kept, _plain_axis(part)); continue)
                at = i === Symbol(":") ? Colon() : _layout_expr(i,inner,author)
                if at isa Colon
                    push!(kept, length(idx) == 1 ? _flat_extent(a) : axes(a, d))
                elseif at isa AbstractVector{<:Integer} && !(at isa AbstractVector{Bool})
                    push!(kept, axes(at, 1))
                elseif !(at isa Integer)
                    return _unknown_layout
                end
            end
            # `r[:, rows]` of a row is a row.
            a isa _Row && length(idx) == 2 && length(kept) == 2 && first(idx) === Symbol(":") &&
                return _row_extent(a isa LinearAlgebra.Adjoint, T, kept[2])
            return isempty(kept) ? zero(T) : _array_example(T, Tuple(kept), ())
        elseif a isa Number && !isempty(idx) && haskey(env, _SECOND_PASS)
            # A number is read as an array of one entry, as in `_layout_call_more`.
            return all(i -> _layout_expr(i, env, author) isa Integer, idx) ? zero(typeof(a)) : _unknown_layout
        end
        return _unknown_layout
    elseif x.head === :. && last(x.args) isa QuoteNode
        a = _layout_expr(first(x.args),env,author)
        key = last(x.args).value
        part = haskey(env, _SECOND_PASS) && key isa Symbol ? _part_of_factor(a, key) : nothing
        isnothing(part) || return part
        # A field of a factor too: a copy of the factor that an update holds has no name that `hints` could give.
        return a isa Union{NamedTuple,_DenseCholesky} && key in fieldnames(typeof(a)) ? getfield(a, key) : _unknown_layout
    elseif x.head === :tuple && !isempty(x.args) && Meta.isexpr(first(x.args), :parameters)
        length(x.args) == 1 && all(kw -> kw isa Symbol || (Meta.isexpr(kw, :kw, 2) && first(kw.args) isa Symbol), first(x.args).args) || return _unknown_layout
        fields = first(x.args).args
        return NamedTuple{Tuple(Symbol[kw isa Symbol ? kw : first(kw.args) for kw in fields])}(
            Tuple(Any[_layout_expr(kw isa Symbol ? kw : last(kw.args),env,author) for kw in fields]))
    elseif x.head === :tuple && !isempty(x.args) && all(a -> Meta.isexpr(a, :(=), 2) && first(a.args) isa Symbol, x.args)
        return NamedTuple{Tuple(Symbol[first(a.args) for a in x.args])}(
            Tuple(Any[_layout_expr(last(a.args),env,author) for a in x.args]))
    elseif x.head === :tuple
        return Tuple(Any[_layout_expr(y,env,author) for y in x.args])
    elseif x.head === :block
        body = filter(y -> !(y isa LineNumberNode), x.args)
        return length(body) == 1 ? _layout_expr(only(body),env,author) : _unknown_layout
    elseif x.head === :comparison
        return _chain_layout(x, env, author)
    elseif x.head === Symbol("'") && length(x.args) == 1 && haskey(env, _SECOND_PASS)
        # `x'` is Base's `adjoint(x)`, whatever the module calls by that name.
        turned = _layout_expr(only(x.args),env,author)
        return _layout_known(turned) ? _layout_call(LinearAlgebra,:adjoint,Any[turned],false) : _unknown_layout
    end
    if haskey(env, _SECOND_PASS)
        Meta.isexpr(x, :comprehension, 1) && return _layout_comprehension(x, env, author)
        number = _layout_typed_number(x, env, author)
        number === _unknown_layout || return number
    end
    dotted = x.head === :. && Meta.isexpr(last(x.args),:tuple)
    (x.head === :call || dotted) || return _unknown_layout
    f = first(x.args)
    f isa Symbol && haskey(env, f) && return _unknown_layout
    f isa QuoteNode && _is_equation(f.value) && !dotted && haskey(env, _SECOND_PASS) &&
        return _inner_equation(f.value, Any[_layout_expr(a, env, author) for a in x.args[2:end]], env)
    # The default of an argument that a kernel's own text leaves out of a call (`_default_example`).
    f isa QuoteNode && f.value isa Function && !dotted && haskey(env, _SECOND_PASS) &&
        return _default_example(f.value, Any[_layout_expr(a, env, author) for a in x.args[2:end]])
    scope = author
    if f isa GlobalRef
        scope, f = f.mod, f.name
    elseif Meta.isexpr(f, :., 2) && last(f.args) isa QuoteNode
        owner = first(f.args)
        scope = if owner isa GlobalRef
            getglobal(owner.mod, owner.name)
        elseif owner isa Symbol && isdefined(author, owner)
            getglobal(author, owner)
        elseif haskey(env, _SECOND_PASS)
            # `Outer.Inner.f(x)`.
            _kr_module(owner, author)
        else
            return _unknown_layout
        end
        scope isa Module || return _unknown_layout
        f = last(f.args).value
    end
    f isa Symbol || return _unknown_layout
    operands = dotted ? last(x.args).args : x.args[2:end]
    held = first(x.args) isa Symbol ? _layout_of_block(env, f) : _not_built
    held === _unknown_layout && return _unknown_layout
    if _has_splat(operands)
        operands = haskey(env, _SECOND_PASS) ? _without_splats(operands, env, author) : nothing
        isnothing(operands) && return _unknown_layout
    end
    if !dotted && haskey(env, _SECOND_PASS) && (held !== _not_built || isdefined(scope, f))
        # `_layout_callee` has no answer for a kernel, whose name is no constant of its module.
        kernel = held !== _not_built ? held : getglobal(scope, f)
        if kernel isa ReactiveKernels.KernelSpec
            _without_names(kernel, first(x.args), env) && return _unknown_layout
            inputs, _ = _kernel_inputs(kernel, f, operands, env, author)
            return isnothing(inputs) ? _unknown_layout : _kernel_example(kernel, inputs, _arms_of(env))
        end
    end
    held isa PureKernel && !dotted && return _layout_bound_kernel(held, Any[_layout_expr(a, env, author) for a in operands], env)
    held === _not_built || return _layout_plain_call(author, held, operands, env, author, dotted || _kr_undotted(f) !== f, f)
    if !dotted && f in _MADE_FROM_SIZES && haskey(env, _SECOND_PASS) && _layout_callee(scope, f) === getglobal(Base, f)
        return _layout_made(f, operands, env, author)
    elseif !dotted && f === :reshape && haskey(env, _SECOND_PASS) && _layout_callee(scope, f) === Base.reshape
        return _reshaped_layout(operands, env, author)
    elseif !dotted && f === :repeat && haskey(env, _SECOND_PASS) && _layout_callee(scope, f) === Base.repeat
        return _repeated_layout(operands, env, author)
    elseif !dotted && length(operands) == 1 && haskey(env, _SECOND_PASS) && _layout_callee(scope, f) === LinearAlgebra.I
        axis = _size_axis(only(operands), env, author)
        return isnothing(axis) ? _unknown_layout : LinearAlgebra.Diagonal(_array_example(Bool, (_plain_axis(axis),), ()))
    end
    if !dotted && haskey(env, _SECOND_PASS) && haskey(_JOINS, f) && isdefined(scope, f) && getglobal(scope, f) === getglobal(Base, f)
        started = _layout_started(scope, f, operands, env, author)
        started === _unknown_layout || return started
    end
    if !dotted && f in (:map,:sum,:prod,:maximum,:minimum) && length(operands) >= 2 && Meta.isexpr(first(operands),:->) &&
            isdefined(scope, f) && getglobal(scope, f) === getglobal(Base, f)
        arrays = Any[f === :map ? _layout_expr(a,env,author) : _layout_run_over(a,env,author) for a in operands[2:end]]
        value = _layout_entry(first(operands), arrays, env, author)
        value isa Number || return _unknown_layout
        ax = axes(first(arrays))
        row = first(arrays)
        # A row stays one there, and so do several rows of one kind.
        turned = row isa LinearAlgebra.Adjoint
        f === :map && row isa _Row && all(a -> a isa _Row && (a isa LinearAlgebra.Adjoint) === turned && axes(a) == ax, arrays) &&
            return _row_extent(turned, typeof(value), axes(row,2))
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
        held = _layout_of_block(env, mapper)
        if mapper_name isa Symbol && !haskey(env, mapper_name) && isdefined(mapper_scope, mapper_name) &&
                isdefined(scope, f) && getglobal(scope, f) === getglobal(Base, f)
            fn = held === _not_built ? getglobal(mapper_scope, mapper_name) : held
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
        return like isa AbstractArray ? _array_example(Float64, (_flat_extent(like),), (like,)) : _unknown_layout
    end
    if startswith(String(f),".")
        f = Symbol(chop(String(f);head=1,tail=0))
        dotted = true
    end
    _layout_plain_call(scope, f, operands, env, author, dotted)
end
# The layout of `f(args...)` for a kernel `f` of `bindings`, which the cell of a comprehension calls (`_kernel_cells`): that
# which the kernel's equations give, or else the type that Julia's inference has for the call, which has a layout where it
# is a number or a record of numbers. Results with names are a named tuple, as they are where the cell reads them.
function _layout_bound_kernel(f::PureKernel, args::Vector{Any}, env::Dict{Symbol,Any})
    all(_layout_known, args) && length(args) == length(getfield(f, :have)) || return _unknown_layout
    own = _own_layout(_names_results(f) ? _by_position(f) : f)
    results = isnothing(own) ? _unknown_layout : own(args; again=true, arms=_arms_of(env))
    if _names_results(f) && results !== _unknown_layout
        fields = fieldnames(typeof(getfield(f, :want)))
        results = NamedTuple{fields}(length(fields) == 1 ? (results,) : results)
    end
    _layout_known(results) ? results :
        _typed_example(Base.promote_op(getfield(f, :prepared), Any[typeof(a) for a in args]...))
end
# The layout of `a < b < c`. It is `a < b && b < c` to Julia, so each pair must be true or false. `a .< b .< c` is
# `(a .< b) .& (b .< c)`. One with operators of both kinds has none.
function _chain_layout(x::Expr, env::Dict{Symbol,Any}, author::Module)
    operators = x.args[2:2:end]
    pairs = Any[_layout_expr(Expr(:call, x.args[i], x.args[i-1], x.args[i+1]), env, author) for i in 2:2:length(x.args)-1]
    all(_layout_known, pairs) || return _unknown_layout
    any(_is_dotted_operator, operators) || return all(pair -> pair isa Bool, pairs) ? false : _unknown_layout
    all(_is_dotted_operator, operators) || return _unknown_layout
    foldl((a, b) -> _layout_known(a) ? _layout_call(Base, :&, Any[a, b], true) : a, pairs)
end
# The call of a function by a name of the module `scope`, or of the function `f` itself, as any other than those above. The
# text calls it `said`.
function _layout_plain_call(scope::Module, @nospecialize(f), operands, env::Dict{Symbol,Any}, author::Module, dotted::Bool,
        @nospecialize(said)=f)
    named = Any[]
    for a in operands
        Meta.isexpr(a,:parameters) ? append!(named,a.args) : Meta.isexpr(a,:kw) && push!(named,a)
    end
    args = Any[_layout_expr(a,env,author) for a in operands if !Meta.isexpr(a,(:parameters,:kw))]
    if _asks_arms(env) && !dotted
        called = _layout_callee(scope, f)
        _chooses(called) && length(args) == 3 && _tell_apart!(env, Expr(:call, said, operands...), args[2], args[3], author)
        # `identity(w)` gives no name a shape, since what it hands on is `w` itself. Here nothing gets a name.
        called === Base.identity && length(args) == 1 && isempty(named) && return only(args)
    end
    all(_layout_known,args) || return _unknown_layout
    if !isempty(named)
        all(a -> Meta.isexpr(a,:kw),named) || return _unknown_layout
        # `sum(A; dims=2)`, with the axis written out.
        if !dotted && haskey(env, _SECOND_PASS) && length(args) == length(named) == 1 && first(only(named).args) === :dims
            reduced = _reduced_layout(_layout_callee(scope, f), only(args), last(only(named).args))
            isnothing(reduced) || return reduced
        end
        given = Any[_layout_expr(last(a.args),env,author) for a in named]
        return _layout_keyword_call(scope,f,args,NamedTuple{Tuple(Symbol[first(a.args) for a in named])}(Tuple(given)),dotted)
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
