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

# The place among the program's inputs of an entry whose size or type decided a branch.
function _entry_index(program::ResolvedMethod, name::Symbol)
    i = findfirst(==(name), program.inputs)
    isnothing(i) && throw(ArgumentError(
        "a size or the type of $name decided a branch when the method was built, and $name is no input of this program"))
    i
end

# Compiler-owned Boolean slots never become authored graph quantities or public
# inputs. Only the resolved storage/emission views include them.
function _resolved_storage_graph(program::ResolvedMethod)
    isempty(program.cache_flags) && return program.graph
    MethodGraph([program.graph.quantities; Quantity.(collect(program.cache_flags))];
        implicit=program.graph.implicit)
end

# The call an instruction makes. A `ResolvedCompute` calls its quantity's
# declared recipe on that quantity's dependencies.
const _ResolvedCalling = Union{ResolvedCompute,ResolvedCall}
_resolved_call(graph, x::ResolvedCall) = x
function _resolved_call(graph, x::ResolvedCompute)
    q = graph.quantities[graph.index[x.quantity]]
    ResolvedCall((q.name,), q.kernel, q.dependencies)
end

# The regions of a control-flow instruction in program order, and the quantity
# that chooses between them or counts them.
_regions(::ResolvedInstruction) = ()
_regions(x::ResolvedIf) = (:if_true => x.yes, :if_false => x.no)
_regions(x::ResolvedWhile) = (:while_test => x.test, :while_body => x.body)
_regions(x::ResolvedRepeat) = (:repeat => x.body,)
_regions(x::ResolvedPeelRepeat) = (:first => x.first, :body => x.body, :finish => x.finish, :empty => x.empty)
_region_guard(x::Union{ResolvedIf,ResolvedWhile}) = x.condition
_region_guard(x::Union{ResolvedRepeat,ResolvedPeelRepeat}) = x.count

# Visit every instruction under `x` in program order, each before its regions.
# This is for facts that hold whatever runs. An analysis that follows values
# through branches and loops has its own rule for each kind of instruction.
_each_instruction(f, x::ResolvedSequence) = foreach(i -> _each_instruction(f, i), x.instructions)
function _each_instruction(f, x::ResolvedInstruction)
    f(x)
    # The regions are a tuple whose length depends on the instruction. Saying so keeps
    # this function compiled when another package gives `foreach` a method for its own type.
    foreach(((_, body),) -> _each_instruction(f, body), _regions(x)::Tuple)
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
            if node isa _ResolvedCalling
                k = _resolved_call(program.graph, node).kernel
                k isa BlackBoxKernel && push!(sites, (; kernel=k.name, regions=path))
            elseif node isa ResolvedSequence
                visit(node, path)
            else
                foreach(((kind, body),) -> visit(body, (path..., kind => _region_guard(node))), _regions(node))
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
keeps the ordinary kernel and publication semantics of [`run!`](@ref), and
like it refuses entries for which a branch that the build decided would go
the other way.
"""
function run_resolved(program::ResolvedMethod, args...)
    conditions = program.graph.conditions
    if !isempty(conditions)
        length(program.inputs) == length(args) || throw(DimensionMismatch("resolved value count"))
        _check_entry(conditions, name -> args[_entry_index(program, name)])
    end
    graph = _resolved_storage_graph(program)
    values = Vector{Any}(undef, length(graph.quantities))
    isempty(program.cache_flags) || (values = _FlaggedValues(values))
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

function _execute_resolved!(values, graph, node::_ResolvedCalling)
    call = _resolved_call(graph, node)
    result = invoke_kernel(call.kernel, _resolved_values(values, graph, call.inputs)...)
    _store_resolved!(values, graph, call.outputs, length(call.outputs) == 1 ? (result,) : result)
end

function _execute_resolved!(values, graph, node::ResolvedPublish)
    snapshot = _resolved_values(values, graph, node.sources)
    _store_resolved!(values, graph, node.destinations, snapshot)
end

# A program with cache flags copies a field whether or not it is current, and
# the flag that travels with the copy says which. A field that was never
# computed has no value here; its copy gets `_NeverComputed`, which no kernel
# accepts. A program without flags copies only what is current, and stops at a
# copy of a quantity without a value like at any other read of one.
struct _NeverComputed end
struct _FlaggedValues
    values::Vector{Any}
end
Base.getindex(v::_FlaggedValues, i) = v.values[i]
Base.setindex!(v::_FlaggedValues, value, i) = (v.values[i] = value)
function _execute_resolved!(values::_FlaggedValues, graph, node::ResolvedPublish)
    snapshot = map(node.sources) do name
        i = graph.index[name]
        isassigned(values.values, i) ? values.values[i] : _NeverComputed()
    end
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
