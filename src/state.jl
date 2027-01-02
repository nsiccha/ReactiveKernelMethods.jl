"""
    Quantity(name)
    Quantity(name, dependencies, kernel)

A source quantity or a lazily computed quantity. Dependency order is the
positional argument order of its pure kernel or black-box interface.
"""
struct Quantity
    name::Symbol
    dependencies::Tuple{Vararg{Symbol}}
    kernel::Union{Nothing,_MethodKernel}
    # One constructor for every kernel and every count of dependencies: a kernel's type holds its argument
    # names, and a tuple's type its length (the rule at the head of bindings.jl).
    Base.@nospecializeinfer Quantity(name::Symbol, @nospecialize(dependencies::Tuple), @nospecialize(kernel)) =
        new(name, dependencies, kernel)
end
Quantity(name::Symbol) = Quantity(name, (), nothing)
Base.@nospecializeinfer Quantity(name::Symbol, @nospecialize(deps), @nospecialize(kernel)) = Quantity(name, Tuple(deps), kernel)

# ---- What holds at entry -------------------------------------------------------
#
# A branch that the build decided by a size, by `isnothing` or by `isa` of an
# example is right for every value that decides it the same way. The method
# keeps each such test as it held at the example, and every way of running the
# method tests it on what it is given (`_check_entry`, `_entry_check`,
# `_entry_python`). A builder can add the range of a number that its method is
# right for (`_EntryRange`), and that is tested in the same places.

# A value of an entry: the entry `name`, or the field `fields` of the named
# tuple or tuple it holds. `places` are the positions of those fields, for a
# target that takes a record by position.
struct _EntryPath
    name::Symbol
    fields::Tuple{Vararg{Union{Symbol,Int}}}
    places::Tuple{Vararg{Int}}
end
# `size(array, axis)`, or `length(array)` for axis 0, and its value at the example.
struct _EntrySize
    array::_EntryPath
    axis::Int
    example::Int
end
# `op(left, right)` held at the example, and the build decided a branch by it.
struct _EntryComparison
    op::Symbol
    left::Union{Int,_EntrySize}
    right::Union{Int,_EntrySize}
end
# The array has the size it had at the example. A size of `of`, a value that
# the method computes from it, decided a branch: only the rule that gives that
# size could say which other sizes decide the same way.
struct _EntryShape
    array::_EntryPath
    size::Tuple{Vararg{Int}}
    of::Symbol
end
# `value isa type` was `holds` at the example, and the build decided a branch
# by it; `isnothing(value)` is `value isa Nothing`. `example` is the type of
# the example, for a target that cannot ask for a type of Julia.
struct _EntryType
    value::_EntryPath
    type::Type
    holds::Bool
    example::Type
end
# The value has the type it had at the example. The type of `of`, a value that
# the method computes from it, decided a branch.
struct _EntryKind
    value::_EntryPath
    type::Type
    of::Symbol
end
# The value is an integer in `range`. The build decided nothing by it: the
# builder of the method says so, as that of NUTS does of the depth limit.
struct _EntryRange
    value::_EntryPath
    range::UnitRange{Int}
end
# The value is the one that `constants` fixed when the method was built, as `bucket.fast` of the input `bucket` by
# `constants=(; bucket=(; fast=true))`. The method has no branch for another one. A call that leaves the field out gives none.
struct _EntryFixed
    value::_EntryPath
    fixed::Union{Bool,Integer,Symbol,Nothing}
end
# The array has an entry for each count up to `value`. A text declares it with that input as its length
# (`_KeptLength`), and it was made before the call, as the workspace of a state, with the number of that time. `base` is
# 0 where the length is the number itself, and the base of the power otherwise, as in `2^max_depth`.
struct _EntryRoom
    value::_EntryPath
    base::Int
    array::Symbol
end
const _EntryCondition = Union{_EntryComparison,_EntryShape,_EntryType,_EntryKind,_EntryRange,_EntryFixed,_EntryRoom}

# The conditions that a run with these inputs tests. One of room compares two inputs, and neither becomes an input for its
# sake: a program that takes only one of them tests nothing.
_conditions_at_entry(graph, inputs) = any(c -> c isa _EntryRoom, graph.conditions) ?
    filter(c -> !(c isa _EntryRoom) || c.value.name in inputs && c.array in inputs, graph.conditions) : graph.conditions

_entry_text(a::_EntryPath) = string(a.name, (f isa Symbol ? ".$f" : "[$f]" for f in a.fields)...)
_entry_text(x::Int) = string(x)
_entry_text(s::_EntrySize) = s.axis == 0 ? "length($(_entry_text(s.array)))" : "size($(_entry_text(s.array)), $(s.axis))"
_entry_text(c::_EntryComparison) = string(_entry_text(c.left), " ", c.op, " ", _entry_text(c.right))
_entry_text(c::_EntryShape) = string("size(", _entry_text(c.array), ") == ", c.size)
function _entry_text(c::_EntryType)
    x = _entry_text(c.value)
    c.type === Nothing && return string(c.holds ? "" : "!", "isnothing(", x, ")")
    c.holds ? "$x isa $(c.type)" : "!($x isa $(c.type))"
end
_entry_text(c::_EntryKind) = string("typeof(", _entry_text(c.value), ") == ", c.type)
_entry_text(c::_EntryRange) = string(_entry_text(c.value), " in ", c.range)
_entry_text(c::_EntryFixed) = string(_entry_text(c.value), " == ", repr(c.fixed))
_entry_text(c::_EntryRoom) = string("size(", c.array, ", 1) >= ", c.base == 0 ? "" : "$(c.base)^", _entry_text(c.value))

const _ENTRY_ADVICE = "build the method with an example of the sizes it runs at"
const _ENTRY_TYPE_ADVICE = "build the method with an example of what it runs on (`nothing` or a value, and its type)"
function _entry_message(c::_EntryComparison)
    examples = join(("$(_entry_text(s)) was $(s.example)" for s in (c.left, c.right) if s isa _EntrySize), " and ")
    "this method was built for $(_entry_text(c)), which decided a branch when it was built ($examples at its example); " *
        _ENTRY_ADVICE
end
_entry_message(c::_EntryShape) = "this method was built for $(_entry_text(c)): a size of $(c.of), which the method " *
    "computes, decided a branch when it was built; " * _ENTRY_ADVICE
_entry_message(c::_EntryType) = "this method was built for $(_entry_text(c)), which decided a branch when it was built; " *
    _ENTRY_TYPE_ADVICE
_entry_message(c::_EntryKind) = "this method was built for $(_entry_text(c)): the type of $(c.of), which the method " *
    "computes, decided a branch when it was built; " * _ENTRY_TYPE_ADVICE
_entry_message(c::_EntryRange) = "$(_entry_text(c.value)) must be in $(c.range)"
# `given` says what the call gives, where the target can.
_entry_message(c::_EntryFixed, given::String="another value") = "`constants` fixed $(_entry_text(c.value)) to " *
    "$(repr(c.fixed)) when this method was built, and the call gives $given. Build a method for that value, or leave the " *
    "field out of `constants`"
# `found` has the two numbers, where the target can say them.
function _entry_message(c::_EntryRoom, found::String="`$(_entry_text(c.value))` needs more entries in `$(c.array)` than the array has")
    n = _entry_text(c.value)
    "$found. The array was made for a smaller `$n`. Make a new state, or build again, with the larger one. In a state " *
        "that you keep, write the larger arrays first and `$n` after them"
end
_room_found(c::_EntryRoom, n, rows) = "`$(_entry_text(c.value))` is $n in this call, which needs " *
    "$(c.base == 0 ? "" : "$(c.base)^")$n entries in `$(c.array)`, and the array has $rows"
# A size that does not fit is a `DimensionMismatch`, a value of another kind or out of its range an `ArgumentError`.
_entry_error(::Union{_EntryComparison,_EntryShape,_EntryRoom}) = DimensionMismatch
_entry_error(::Union{_EntryType,_EntryKind,_EntryRange,_EntryFixed}) = ArgumentError
# Why a program takes the entry `name` as an input though it may read it nowhere.
function _entry_reason(conditions, name::Symbol)
    asks(T) = any(c -> c isa T && c.value.name === name, conditions)
    asks(_EntryRange) ? "the method asks at entry whether $name is in its range" :
        asks(_EntryFixed) ? "`constants` fixed a part of $name, and the method asks at entry whether that part has this value" :
        "a size or the type of $name decided a branch when the method was built"
end

# On values: `get(name)` gives the value of an entry. A record that does not
# hold the field gives `_EntryMissing()`, with which no condition holds.
struct _EntryMissing end
function _entry_value(a::_EntryPath, get)
    value = get(a.name)
    for f in a.fields
        (f isa Symbol ? value isa NamedTuple && haskey(value, f) : value isa Tuple && f <= length(value)) ||
            return _EntryMissing()
        value = getfield(value, f)
    end
    value
end
_entry_number(x::Int, get) = x
function _entry_number(s::_EntrySize, get)
    x = _entry_value(s.array, get)
    x isa AbstractArray && s.axis <= ndims(x) || return nothing
    s.axis == 0 ? length(x) : size(x, s.axis)
end
function _entry_holds(c::_EntryComparison, get)
    left, right = _entry_number(c.left, get), _entry_number(c.right, get)
    !isnothing(left) && !isnothing(right) && getfield(Base, c.op)(left, right)::Bool
end
_entry_holds(c::_EntryShape, get) = (x = _entry_value(c.array, get); x isa AbstractArray && size(x) == c.size)
_entry_holds(c::_EntryType, get) = (x = _entry_value(c.value, get); !(x isa _EntryMissing) && (x isa c.type) == c.holds)
_entry_holds(c::_EntryKind, get) = typeof(_entry_value(c.value, get)) === c.type
_entry_holds(c::_EntryRange, get) = (x = _entry_value(c.value, get); x isa Integer && x in c.range)
function _entry_holds(c::_EntryFixed, get)
    x = _entry_value(c.value, get)
    x isa _EntryMissing || isequal(x, c.fixed)
end
# The largest number whose entries an array with `rows` of them has room for.
_most_for(rows::Int, base::Int) = base == 0 ? rows : ndigits(rows; base) - 1
# What is no integer or no array is refused where it is used.
function _entry_holds(c::_EntryRoom, get)
    n, array = _entry_value(c.value, get), get(c.array)
    !(n isa Integer && array isa AbstractArray) || n <= _most_for(size(array, 1), c.base)
end
function _check_entry(conditions, get)
    for c in conditions
        _entry_holds(c, get) && continue
        c isa _EntryFixed && _refuse_fixed(c, _entry_value(c.value, get))
        c isa _EntryRoom && _refuse_room(c, _entry_value(c.value, get), size(get(c.array), 1))
        throw(_entry_error(c)(_entry_message(c)))
    end
    nothing
end
@noinline Base.@nospecializeinfer _refuse_fixed(c::_EntryFixed, @nospecialize(given)) =
    throw(_entry_error(c)(_entry_message(c, repr(given))))
@noinline _refuse_room(c::_EntryRoom, n::Integer, rows::Int) = throw(_entry_error(c)(_entry_message(c, _room_found(c, n, rows))))

# As Julia code, for a call whose records were checked against their
# prototypes: `access(name)` is the code that gives the value of an entry.
_entry_expr(a::_EntryPath, access) = foldl((x, f) -> :(getfield($x, $(QuoteNode(f)))), a.fields; init=access(a.name))
_entry_expr(x::Int, access) = x
_entry_expr(s::_EntrySize, access) = s.axis == 0 ? :(length($(_entry_expr(s.array, access)))) :
    :(size($(_entry_expr(s.array, access)), $(s.axis)))
_entry_expr(c::_EntryComparison, access) = Expr(:call, c.op, _entry_expr(c.left, access), _entry_expr(c.right, access))
_entry_expr(c::_EntryShape, access) = :(size($(_entry_expr(c.array, access))) == $(c.size))
_entry_expr(c::_EntryType, access) = :(($(_entry_expr(c.value, access)) isa $(c.type)) == $(c.holds))
_entry_expr(c::_EntryKind, access) = :(typeof($(_entry_expr(c.value, access))) === $(c.type))
_entry_expr(c::_EntryRange, access) = :($(_entry_expr(c.value, access)) in $(first(c.range)):$(last(c.range)))
_entry_expr(c::_EntryFixed, access) = :(isequal($(_entry_expr(c.value, access)), $(QuoteNode(c.fixed))))
_entry_check(c::_EntryCondition, access) =
    :($(_entry_expr(c, access)) || throw($(_entry_error(c))($(_entry_message(c)))))
_entry_check(c::_EntryFixed, access) = :($(_entry_expr(c, access)) || $_refuse_fixed($c, $(_entry_expr(c.value, access))))
_entry_expr(c::_EntryRoom, access) = :($(_entry_expr(c.value, access)) <= $_most_for(size($(access(c.array)), 1), $(c.base)))
_entry_check(c::_EntryRoom, access) =
    :($(_entry_expr(c, access)) || $_refuse_room($c, $(_entry_expr(c.value, access)), size($(access(c.array)), 1)))

# A field of a NUTS method that keeps the size which it had at the examples of
# its builder: `axis` of the added array `input` had `number` entries there. The
# field has the size of that axis (`follows`), or the text combines the two
# where they agree (`_held_sizes`, nuts_state.jl). `held` says that the build
# kept the sizes of the caller's examples for every array that `axes` does not
# name (`_second_layouts`), so that an example with another number of entries
# is kept as well. `said` has the words for a value that is no field of a state,
# and nothing for a field (`_own_value_said`).
struct _HeldSize
    field::Symbol
    said::Union{Nothing,String}
    input::Symbol
    axis::Int
    number::Int
    follows::Bool
    held::Bool
end

# The length of an array that a text declares by a name, as the build of the method found it
# (`_check_bank_lengths`, kernel_bank.jl). `array = written` has as many entries as the quantity `counted` counts,
# and the build followed that number through the instructions it was given to `found`: an integer of the text, or an
# entry or a field of one that no instruction writes. `way` has every quantity that the build went through, in the
# order it met them, each with the writes of it that the build saw, as `_number_writes!` notes them. An instruction
# that is attached to the graph later may write one of these quantities in one of these ways and in no other
# (`_check_kept_lengths`). `slots` are the quantities that hold the entries, one for each field, and `base` is that of
# a power of the number (`_EntryRoom`).
struct _KeptLength
    array::Symbol
    written::Expr
    counted::Symbol
    found::Tuple
    way::Vector{Pair{Symbol,Vector{Any}}}
    slots::Vector{Symbol}
    base::Int
end

# A physical layout is a scalar type, a tuple (possibly named) of layouts,
# a factor with its triangle, or an array with one expression per axis.
# An integer is literal. An entry path is an integer input, an entry size
# reads an array, and a calculation combines sizes. An axis without a proof
# is `nothing` and cannot justify reusing another value's layout.
struct _AxesLayout{T,N}
    axes::NTuple{N,Any}
end
struct _CholeskyLayout{F}
    factors::F
    uplo::Char
    info::LinearAlgebra.BlasInt
end
struct _AxisCalculation
    op::Symbol
    left::Any
    right::Any
end
_axis_calculation(op, x, y) = isnothing(x) || isnothing(y) ? nothing : _AxisCalculation(op, x, y)

struct MethodGraph
    quantities::Vector{Quantity}
    index::Dict{Symbol, Int}
    dependents::Vector{Vector{Int}}
    order::Vector{Int}
    implicit::Dict{Symbol,Any}
    seconds::Dict{Symbol,Symbol}      # a field => what its second producer computes
    # The layout of each value that is not an entry, at the example a source
    # with example inputs was built at (`method_layouts`).
    layouts::Union{Nothing,Dict{Symbol,Any}}
    # Includes the entries. No example value is needed to read a declaration.
    declared::Dict{Symbol,Any}
    # What the sizes of the entries have to satisfy, for the branches that the
    # build decided by a size.
    conditions::Vector{_EntryCondition}
    # The type of each entry at the example that a source with example inputs
    # was built at (`method_entry_types`): what a value given for the entry
    # later is taken as, whether or not a kernel takes the entry.
    entry_types::Union{Nothing,Dict{Symbol,Any}}
    # What each axis of an array entry follows, where the caller of a NUTS
    # builder said it (`axes=`, nuts_state.jl).
    entry_axes::Dict{Symbol,Tuple}
    entry_held::Vector{_HeldSize}
    # The lengths of the arrays that the text declares by a name, as the build found them. A graph that is made
    # from the parts of this one takes them along: without them an instruction that is attached to it could give
    # a length another value, and nothing would say so.
    lengths::Vector{_KeptLength}
    # A source that the text of a method without `!` names => the refusal, in the author's words, of a read that a path
    # comes to without an assignment (`_unassigned_said`). Only `resolve_method` asks it.
    unassigned::Dict{Symbol,String}
end

# A graph assembled with the old positional constructor has no declarations.
MethodGraph(qs, index, dependents, order, implicit, seconds, layouts, conditions, entry_types,
        entry_axes, entry_held, lengths, unassigned) =
    MethodGraph(qs, index, dependents, order, implicit, seconds, layouts, Dict{Symbol,Any}(),
        conditions, entry_types, entry_axes, entry_held, lengths, unassigned)

function MethodGraph(quantities::AbstractVector{Quantity}; implicit=Dict{Symbol,Any}(), seconds=Dict{Symbol,Symbol}(),
        layouts=nothing, declared=Dict{Symbol,Any}(), conditions=_EntryCondition[], entry_types=nothing, entry_axes=Dict{Symbol,Tuple}(),
        entry_held=_HeldSize[], lengths=_KeptLength[], unassigned=Dict{Symbol,String}())
    qs = copy(quantities)
    index = Dict(q.name => i for (i, q) in enumerate(qs))
    length(index) == length(qs) || throw(ArgumentError("quantity names must be unique"))
    dependents = [Int[] for _ in qs]
    indegree = zeros(Int, length(qs))
    for (i, q) in enumerate(qs)
        q.kernel === nothing && !isempty(q.dependencies) &&
            throw(ArgumentError("source $(q.name) cannot have dependencies"))
        for dep in q.dependencies
            haskey(index, dep) || throw(ArgumentError("$(q.name) depends on unknown quantity $dep"))
            push!(dependents[index[dep]], i)
            indegree[i] += 1
        end
    end
    order = findall(iszero, indegree)
    cursor = 1
    while cursor <= length(order)
        for child in dependents[order[cursor]]
            indegree[child] -= 1
            iszero(indegree[child]) && push!(order, child)
        end
        cursor += 1
    end
    length(order) == length(qs) || throw(ArgumentError("method dependencies contain a cycle"))
    MethodGraph(qs, index, dependents, order, implicit, seconds, layouts, declared, conditions, entry_types, entry_axes,
        entry_held, lengths, unassigned)
end

dependencies(graph::MethodGraph, name::Symbol) = graph.quantities[graph.index[name]].dependencies

function _dependent_indices(graph, roots)
    seen = BitSet()
    pending = Int[]
    for i in roots
        append!(pending, graph.dependents[i])
    end
    while !isempty(pending)
        i = pop!(pending)
        i in seen && continue
        push!(seen, i)
        append!(pending, graph.dependents[i])
    end
    seen
end

function invalidated_by(graph::MethodGraph, name::Symbol)
    seen = _dependent_indices(graph, (graph.index[name],))
    [graph.quantities[i].name for i in graph.order if i in seen]
end

# Used by runtime assignments and by the resolver's compile-time validity facts.
function _publish_validity!(valid, graph, indices)
    for child in _dependent_indices(graph, indices)
        valid[child] = false
    end
    for i in indices
        valid[i] = true
    end
end

mutable struct MethodState
    graph::MethodGraph
    values::Vector{Any}
    valid::BitVector
    # For each quantity what the results that it gets are held to (`_number_types`, number_types.jl), where the method
    # has prototypes: `run!` of a transition gives it. A state made by hand has none.
    numbers::Union{Nothing,Vector{Any}}
end
MethodState(graph::MethodGraph, values::Vector{Any}, valid::BitVector) = MethodState(graph, values, valid, nothing)

function MethodState(graph::MethodGraph; inputs...)
    state = MethodState(graph, Any[nothing for _ in graph.quantities], falses(length(graph.quantities)))
    for (name, value) in inputs
        haskey(graph.index, name) || throw(ArgumentError("unknown input $name"))
        assign!(state, name, value)
    end
    for q in graph.quantities
        q.kernel === nothing && !isvalid(state, q.name) &&
            throw(ArgumentError("missing source quantity $(q.name)"))
    end
    state
end

isvalid(state::MethodState, name::Symbol) = state.valid[state.graph.index[name]]

# What a state keeps of a kernel's result. A state holds its values by reference and nothing writes into one
# (`assign!`). A kernel of ReactiveKernels returns arrays of its own. A black box is a function of somebody
# else: one that fills and returns the same array at every call, as a kernel made by `prepare_nonallocating`
# does, would change what the state already holds, the gradient that a step saved for a rejection for one.
# So the state keeps its own copy of each array a black box returns (`_mapped_own`, mapped.jl), as the Julia
# driver copies every result into storage of its own. `given` are the arguments of the call: an array that
# the black box was given and hands back is one the state holds already, and is kept as it is.
_kept(@nospecialize(kernel), @nospecialize(value), @nospecialize(given)) = value
_kept(::BlackBoxKernel, @nospecialize(value), @nospecialize(given)) = _mapped_own(value, given)
# The kernel of a filled call is a kernel of ReactiveKernels around a function of `bindings`, and hands back
# what that function returns.
_kept(kernel::PureKernel, @nospecialize(value), @nospecialize(given)) =
    getfield(kernel, :callee).filled ? _mapped_own(value, given) : value

# What a state held when a call began, and the state as it was then. With the rule above the two vectors are
# the whole state: a call that throws puts them back (`_or_as_it_was`), so the state is never left between
# two steps. A Julia generator among the values has still drawn what the failed call drew from it.
_saved(state::MethodState) = (copy(state.values), copy(state.valid))
function _restore!(state::MethodState, saved)
    copyto!(state.values, first(saved))
    copyto!(state.valid, last(saved))
    state
end

# `f()` on a state or on a quorum (`_saved` and `_restore!` of each). If `f` throws, by an error or by an
# interrupt, what is held is put back as it was before `f`, and then the error goes on.
function _or_as_it_was(f, held)
    saved = _saved(held)
    try
        f()
    catch
        _restore!(held, saved)
        rethrow()
    end
end

function read!(state::MethodState, name::Symbol)
    i = state.graph.index[name]
    if !state.valid[i]
        q = state.graph.quantities[i]
        q.kernel === nothing && throw(ArgumentError("uninitialized source $name"))
        args = map(dep -> read!(state, dep), q.dependencies)
        value = _kept(q.kernel, _number_call(state.numbers, state.graph, q.kernel, (name,), args), args)
        state.values[i] = value
        state.valid[i] = true
    end
    state.values[i]
end

"""
    assign!(state, name, value)

Publish a replacement value and invalidate exactly its transitive dependents.
Previously returned arrays remain valid snapshots: the method layer never
writes into them. Treat supplied and returned values as read-only.
A derived quantity can be assigned; changing its dependencies invalidates
that assignment and restores lazy computation from its declared recipe.
"""
function assign!(state::MethodState, name::Symbol, value)
    i = state.graph.index[name]
    _publish_validity!(state.valid, state.graph, (i,))
    state.values[i] = value
    value
end

function assign!(state::MethodState, names::Tuple, values::Tuple)
    length(names) == length(values) || throw(DimensionMismatch("transition outputs"))
    length(unique(names)) == length(names) || throw(ArgumentError("duplicate transition output"))
    indices = [state.graph.index[name] for name in names]
    _publish_validity!(state.valid, state.graph, indices)
    for (i, value) in zip(indices, values)
        state.values[i] = value
    end
    values
end
