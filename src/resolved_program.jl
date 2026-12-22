"""An instruction whose reads have already been resolved to available values."""
abstract type ResolvedInstruction end

struct ResolvedSequence <: ResolvedInstruction
    instructions::Vector{ResolvedInstruction}
end
ResolvedSequence(xs::ResolvedInstruction...) = ResolvedSequence(ResolvedInstruction[xs...])

"""Evaluate this quantity's declared recipe from already materialized dependencies."""
struct ResolvedCompute <: ResolvedInstruction
    quantity::Symbol
end

"""Capture all inputs, call the binding once, then publish all outputs simultaneously."""
struct ResolvedCall <: ResolvedInstruction
    outputs::Tuple{Vararg{Symbol}}
    kernel::_MethodKernel
    inputs::Tuple{Vararg{Symbol}}
end

"""A parallel copy. Sources refer to values before any destination is assigned."""
struct ResolvedPublish <: ResolvedInstruction
    destinations::Tuple{Vararg{Symbol}}
    sources::Tuple{Vararg{Symbol}}
end

struct ResolvedConst <: ResolvedInstruction
    destination::Symbol
    value::Union{Bool,Int,Float64}
end

"""
Reserve an unavailable value's layout for tuple-carry emitters; never evaluate its recipe.
`like` names an available quantity of the same layout. Without one, the emitter
takes the layout of the example value.
"""
struct ResolvedPlaceholder <: ResolvedInstruction
    destination::Symbol
    like::Union{Nothing,Symbol}
end
ResolvedPlaceholder(destination) = ResolvedPlaceholder(destination, nothing)

struct ResolvedIf <: ResolvedInstruction
    condition::Symbol
    yes::ResolvedSequence
    no::ResolvedSequence
    merged::Tuple{Vararg{Symbol}}
end

"""The count is read once. An optional index takes Julia's values 1 through count."""
struct ResolvedRepeat <: ResolvedInstruction
    count::Symbol
    index::Union{Nothing,Symbol}
    body::ResolvedSequence
    carried::Tuple{Vararg{Symbol}}
end

"""Counted loop with a distinct first iteration and separate zero and positive exits.

Capture `count` before either arm. A positive count executes `first` at
index 1, `body` at indices 2 through count, then `finish`. A zero count
executes only `empty`. The steady-state loop threads `carried`. Both
exits produce the quantities listed in `merged`.
"""
struct ResolvedPeelRepeat <: ResolvedInstruction
    count::Symbol
    index::Union{Nothing,Symbol}
    first::ResolvedSequence
    body::ResolvedSequence
    carried::Tuple{Vararg{Symbol}}
    empty::ResolvedSequence
    finish::ResolvedSequence
    merged::Tuple{Vararg{Symbol}}
end

"""Execute test first and after every body. Its writes are visible on both exits."""
struct ResolvedWhile <: ResolvedInstruction
    test::ResolvedSequence
    condition::Symbol
    body::ResolvedSequence
    carried::Tuple{Vararg{Symbol}}
end

"""A method specialized to an entry validity set and an ordered tuple of requested reads."""
struct ResolvedMethod
    graph::MethodGraph
    inputs::Tuple{Vararg{Symbol}}
    outputs::Tuple{Vararg{Symbol}}
    body::ResolvedSequence
    cache_flags::Tuple{Vararg{Symbol}}
end
ResolvedMethod(graph, inputs, outputs, body) = ResolvedMethod(graph, inputs, outputs, body, ())

# Compiler-owned Boolean slots never become authored graph quantities or public
# inputs. Only the resolved storage/emission views include them.
function _resolved_storage_graph(program::ResolvedMethod)
    isempty(program.cache_flags) && return program.graph
    MethodGraph([program.graph.quantities; Quantity.(collect(program.cache_flags))];
        implicit=program.graph.implicit)
end

"""
    resolved_kernel_sites(program)

List each scheduled black-box call and its enclosing control-flow regions, in
program order. Each region is a pair of the region kind and its guard or count.
Under JAX batching, calls in a mapped conditional can execute on both arms.
These are static sites. A loop can execute one site many times.
"""
function resolved_kernel_sites(program::ResolvedMethod)
    sites = NamedTuple{(:kernel, :regions),Tuple{Symbol,Tuple}}[]
    function visit(sequence, path)
        for node in sequence.instructions
            if node isa Union{ResolvedCompute,ResolvedCall}
                k = node isa ResolvedCall ? node.kernel :
                    program.graph.quantities[program.graph.index[node.quantity]].kernel
                k isa BlackBoxKernel && push!(sites, (; kernel=k.name, regions=path))
            elseif node isa ResolvedIf
                visit(node.yes, (path..., :if_true => node.condition))
                visit(node.no, (path..., :if_false => node.condition))
            elseif node isa ResolvedWhile
                visit(node.test, (path..., :while_test => node.condition))
                visit(node.body, (path..., :while_body => node.condition))
            elseif node isa ResolvedRepeat
                visit(node.body, (path..., :repeat => node.count))
            elseif node isa ResolvedPeelRepeat
                for field in (:first, :body, :finish, :empty)
                    visit(getproperty(node, field), (path..., field => node.count))
                end
            elseif node isa ResolvedSequence
                visit(node, path)
            end
        end
    end
    visit(program.body, ())
    sites
end

"""
    run_resolved(program, args...) -> Tuple

Execute a resolved method with the exact entry values in `program.inputs`
order. Return the requested values in `program.outputs` order. All recipe
calls are explicit in the instruction stream. This reference interpreter
keeps the ordinary kernel and publication semantics of [`run!`](@ref).
"""
function run_resolved(program::ResolvedMethod, args...)
    graph = _resolved_storage_graph(program)
    values = Vector{Any}(undef, length(graph.quantities))
    _store_resolved!(values, graph, program.inputs, args)
    _execute_resolved!(values, graph, program.body)
    _resolved_values(values, graph, program.outputs)
end

_execute_resolved!(values, graph, ::ResolvedPlaceholder) = nothing

_resolved_values(values, graph, names) = map(name -> values[graph.index[name]], names)

function _store_resolved!(values, graph, names, result::Tuple)
    length(names) == length(result) || throw(DimensionMismatch("resolved value count"))
    for (name, value) in zip(names, result)
        values[graph.index[name]] = value
    end
end

function _execute_resolved!(values, graph, node::ResolvedSequence)
    for instruction in node.instructions
        _execute_resolved!(values, graph, instruction)
    end
end

function _execute_resolved!(values, graph, node::ResolvedCompute)
    index = graph.index[node.quantity]
    quantity = graph.quantities[index]
    args = _resolved_values(values, graph, quantity.dependencies)
    values[index] = invoke_kernel(quantity.kernel, args...)
end

function _execute_resolved!(values, graph, node::ResolvedCall)
    args = _resolved_values(values, graph, node.inputs)
    result = invoke_kernel(node.kernel, args...)
    _store_resolved!(values, graph, node.outputs, length(node.outputs) == 1 ? (result,) : result)
end

function _execute_resolved!(values, graph, node::ResolvedPublish)
    snapshot = _resolved_values(values, graph, node.sources)
    _store_resolved!(values, graph, node.destinations, snapshot)
end

function _execute_resolved!(values, graph, node::ResolvedConst)
    values[graph.index[node.destination]] = node.value
end

function _execute_resolved!(values, graph, node::ResolvedIf)
    arm = values[graph.index[node.condition]] ? node.yes : node.no
    _execute_resolved!(values, graph, arm)
end

function _repeat_region!(values, graph, body, index, range)
    for i in range
        index === nothing || (values[graph.index[index]] = i)
        _execute_resolved!(values, graph, body)
    end
end

function _execute_resolved!(values, graph, node::ResolvedRepeat)
    count = _repeat_count(values[graph.index[node.count]])
    _repeat_region!(values, graph, node.body, node.index, 1:count)
end

function _execute_resolved!(values, graph, node::ResolvedPeelRepeat)
    count = _repeat_count(values[graph.index[node.count]])
    if iszero(count)
        _execute_resolved!(values, graph, node.empty)
    else
        first_index = first(1:count)
        node.index === nothing || (values[graph.index[node.index]] = first_index)
        _execute_resolved!(values, graph, node.first)
        _repeat_region!(values, graph, node.body, node.index, 2:count)
        _execute_resolved!(values, graph, node.finish)
    end
end

function _execute_resolved!(values, graph, node::ResolvedWhile)
    while true
        _execute_resolved!(values, graph, node.test)
        values[graph.index[node.condition]] || break
        _execute_resolved!(values, graph, node.body)
    end
end
