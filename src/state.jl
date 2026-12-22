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
end
Quantity(name::Symbol) = Quantity(name, (), nothing)
Quantity(name::Symbol, deps, kernel) = Quantity(name, Tuple(deps), kernel)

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
end

function MethodGraph(quantities::AbstractVector{Quantity}; implicit=Dict{Symbol,Any}(), seconds=Dict{Symbol,Symbol}(),
        layouts=nothing)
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
    MethodGraph(qs, index, dependents, order, implicit, seconds, layouts)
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
end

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

function read!(state::MethodState, name::Symbol)
    i = state.graph.index[name]
    if !state.valid[i]
        q = state.graph.quantities[i]
        q.kernel === nothing && throw(ArgumentError("uninitialized source $name"))
        args = map(dep -> read!(state, dep), q.dependencies)
        value = invoke_kernel(q.kernel, args...)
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
