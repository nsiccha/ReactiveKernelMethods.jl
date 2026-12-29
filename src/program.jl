abstract type MethodInstruction end

struct Materialize <: MethodInstruction
    quantity::Symbol
end

struct Assign <: MethodInstruction
    destination::Symbol
    source::Symbol
end

struct Transition <: MethodInstruction
    outputs::Tuple{Vararg{Symbol}}
    kernel::_MethodKernel
    inputs::Tuple{Vararg{Symbol}}
    # One constructor for every kernel and every count of names (the rule at the head of bindings.jl).
    Base.@nospecializeinfer Transition(@nospecialize(outputs::Tuple), @nospecialize(kernel), @nospecialize(inputs::Tuple)) =
        new(outputs, kernel, inputs)
end
Base.@nospecializeinfer Transition(output::Symbol, @nospecialize(kernel), @nospecialize(inputs::Tuple)) =
    Transition((output,), kernel, inputs)

struct Sequence <: MethodInstruction
    instructions::Vector{MethodInstruction}
    Sequence(instructions) = new(_field(Vector{MethodInstruction}, instructions))
end
Sequence(instructions::MethodInstruction...) = Sequence(MethodInstruction[instructions...])

"""Repeat a body a runtime number of times, read from a named quantity."""
struct Repeat <: MethodInstruction
    count::Symbol
    body::MethodInstruction
    index::Union{Nothing, Symbol}
end
Repeat(count::Symbol, body::MethodInstruction; index=nothing) = Repeat(count, body, index)

"""
Run a body while its named Boolean condition is true, reading it before each iteration.
An optional `test` runs before each of these reads, so it runs once more than the body.
"""
struct While <: MethodInstruction
    condition::Symbol
    body::MethodInstruction
    test::Union{Nothing,MethodInstruction}
end
While(condition::Symbol, body::MethodInstruction) = While(condition, body, nothing)

struct Publish <: MethodInstruction
    destinations::Tuple{Vararg{Symbol}}
    sources::Tuple{Vararg{Symbol}}
end

"""
Copy the fields of a record. A derived field that is current is copied; one
that is not is left to be computed from the copied sources when it is read.
A destination without an equation always takes a value. In a scheduled
program a field without an equation is read whatever its destination is:
`resolve_method` refuses a copy of one that a path to the copy has not
assigned and that has no entry value.
"""
struct CopyFields <: MethodInstruction
    destinations::Tuple{Vararg{Symbol}}
    sources::Tuple{Vararg{Symbol}}
end

"""
Take a field from its second producer, unless it or the joint result that its
own equation reads is current. `second` is the quantity that producer computes.
"""
struct Supply <: MethodInstruction
    quantity::Symbol
    joint::Symbol
    second::Symbol
end

struct SetValue <: MethodInstruction
    destination::Symbol
    value::Union{Bool, Int, Float64}
end

struct Choose <: MethodInstruction
    condition::Symbol
    yes::MethodInstruction
    no::MethodInstruction
end

struct MethodSpec
    graph::MethodGraph
    body::MethodInstruction
    function MethodSpec(graph, body)
        _validate(graph, body)
        # Over the graph of a built method, `body` writes a length only as the build saw it written.
        graph isa MethodGraph && _check_kept_lengths(graph, body, :spec)
        new(graph, body)
    end
end

function _require_quantity(graph, name)
    haskey(graph.index, name) || throw(ArgumentError("method names unknown quantity $name"))
end
_validate(g, x::Materialize) = _require_quantity(g, x.quantity)
_validate(g, x::Assign) = (_require_quantity(g, x.destination); _require_quantity(g, x.source))
function _validate(g, x::Transition)
    isempty(x.outputs) && throw(ArgumentError("transition requires an output"))
    foreach(n -> _require_quantity(g, n), (x.outputs..., x.inputs...))
    length(unique(x.outputs)) == length(x.outputs) || throw(ArgumentError("duplicate transition output"))
end
_validate(g, x::Sequence) = foreach(i -> _validate(g, i), x.instructions)
function _validate(g, x::Repeat)
    _require_quantity(g, x.count)
    x.index === nothing || _require_quantity(g, x.index)
    _validate(g, x.body)
end
function _validate(g, x::While)
    _require_quantity(g, x.condition)
    isnothing(x.test) || _validate(g, x.test)
    _validate(g, x.body)
end
function _validate(g, x::Union{Publish,CopyFields})
    isempty(x.destinations) && throw(ArgumentError("publish requires an output"))
    length(x.destinations) == length(x.sources) || throw(DimensionMismatch("publish outputs"))
    length(unique(x.destinations)) == length(x.destinations) || throw(ArgumentError("duplicate publish output"))
    foreach(n -> _require_quantity(g, n), (x.destinations..., x.sources...))
end
_validate(g, x::Supply) = foreach(n -> _require_quantity(g, n), (x.quantity, x.joint, x.second))
_validate(g, x::SetValue) = _require_quantity(g, x.destination)
_validate(g, x::Choose) = (_require_quantity(g, x.condition); _validate(g, x.yes); _validate(g, x.no))

# Several names on the left of a call take its one result apart by place. As in Julia that holds for a named tuple too, as
# in `left, right = f(x)` where `f` returns `(; low, high)`. The results of a kernel that has several, and those of a
# binding, have names of their own: a named tuple of these could have another order, so it is refused.
_takes_apart(@nospecialize(kernel)) = kernel isa PureKernel && _procedure_results(kernel) == 1
_results_by_place(results) = results
_results_by_place(results::NamedTuple) = Tuple(results)
_results_by_place(@nospecialize(kernel), results) = results isa NamedTuple && _takes_apart(kernel) ? Tuple(results) : results

_run!(s, x::Materialize) = (read!(s, x.quantity); s)
_run!(s, x::Assign) = (assign!(s, x.destination, read!(s, x.source)); s)
function _run!(s, x::Transition)
    args = map(n -> read!(s, n), x.inputs)
    result = _kept(x.kernel, _number_call(s.numbers, s.graph, x.kernel, x.outputs, args), args)
    values = length(x.outputs) == 1 ? (result,) : _results_by_place(x.kernel, result)
    assign!(s, x.outputs, values)
    s
end
function _run!(s, x::Sequence)
    foreach(i -> _run!(s, i), x.instructions)
    s
end
# The index of a loop is an `Int`, whatever integer its count is, in every form
# of a method: here and in compiled Julia, where `1:count` gives it, in the
# procedure (`_procedure_count!`) and in JAX (`_jax_count!`).
function _repeat_count(count)
    count isa Integer && count >= 0 || throw(ArgumentError("repeat count must be a nonnegative integer"))
    Int(count)
end
function _run!(s, x::Repeat)
    count = _repeat_count(read!(s, x.count))
    for i in 1:count
        x.index === nothing || assign!(s, x.index, i)
        _run!(s, x.body)
    end
    s
end
function _run!(s, x::While)
    while true
        isnothing(x.test) || _run!(s, x.test)
        read!(s, x.condition) || return s
        _run!(s, x.body)
    end
end
function _run!(s, x::CopyFields)
    index = s.graph.index
    for (d, n) in zip(x.destinations, x.sources)
        isnothing(s.graph.quantities[index[d]].kernel) && read!(s, n)
    end
    current = [s.valid[index[n]] for n in x.sources]
    values = Any[s.values[index[n]] for n in x.sources]
    destinations = [index[d] for d in x.destinations]
    _publish_validity!(s.valid, s.graph, destinations)
    s.valid[destinations] = current
    s.values[destinations] = values
    s
end
_run!(s, x::Publish) = (assign!(s, x.destinations, map(n -> read!(s, n), x.sources)); s)
function _run!(s, x::Supply)
    isvalid(s, x.quantity) || isvalid(s, x.joint) || assign!(s, x.quantity, read!(s, x.second))
    s
end
_run!(s, x::SetValue) = (assign!(s, x.destination, x.value); s)
_run!(s, x::Choose) = _run!(s, read!(s, x.condition) ? x.yes : x.no)

"""
    run!(state::MethodState, method::MethodSpec)

Run the method once on the state, and return the state. A call that throws, by an error of a kernel or
by an interrupt, leaves the state as it was before the call: every value and what is current. The call can
be made again. A Julia generator among the values has still drawn what the failed call drew from it, so
only a method that draws from a key or a stream repeats the same step.
"""
function run!(state::MethodState, method::MethodSpec)
    state.graph === method.graph || throw(ArgumentError("state belongs to a different method graph"))
    conditions = method.graph.conditions
    isempty(conditions) || _check_entry(conditions, name -> state.values[state.graph.index[name]])
    _or_as_it_was(() -> _run!(state, method.body), state)
end
