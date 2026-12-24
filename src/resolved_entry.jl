"""
    resolve_method(method, state::MethodState; outputs)

Specialize the method to the values currently valid in `state`, in graph
declaration order. This includes explicitly assigned derived quantities.
Inspecting validity leaves every recipe unevaluated.
"""
function resolve_method(method::MethodSpec, state::MethodState; outputs, cache_mode=:static)
    state.graph === method.graph || throw(ArgumentError("state belongs to a different method graph"))
    inputs = Tuple(q.name for (q, valid) in zip(state.graph.quantities, state.valid) if valid)
    resolve_method(method; valid=inputs, outputs, cache_mode)
end

"""
    resolved_inputs(program, state) -> Tuple

Borrow the entry values in the program's positional order. A different
entry validity set requires a new resolution because cached values can be
explicit overrides of their recipes.
"""
function resolved_inputs(program::ResolvedMethod, state::MethodState)
    state.graph === program.graph || throw(ArgumentError("state belongs to a different method graph"))
    if count(state.valid) != length(program.inputs) || !all(name -> isvalid(state, name), program.inputs)
        throw(ArgumentError("state validity differs from the resolved method's entry signature"))
    end
    _resolved_values(state.values, state.graph, program.inputs)
end

"""
    resolved_inputs(template::NamedTuple, updates::NamedTuple)

Build a positional input tuple from a typed entry template, replacing the
listed values. Use `NamedTuple{program.inputs}(prototypes)` as the template.
The name order and field selection are fixed at compilation. Arrays are
borrowed, so a prepared native step can reuse the entry template across draws.
"""
@generated function resolved_inputs(template::NamedTuple{names}, updates::NamedTuple{changed}) where {names,changed}
    unknown = filter(name -> !(name in names), changed)
    if !isempty(unknown)
        # The message is made here, from the names alone, and the function throws a text that is a constant.
        message = "no input of this method: " * join(map(name -> "`$name`", unknown), ", ") * ". Its inputs are " *
            join(map(name -> "`$name`", names), ", ") *
            "; what is not among them is fixed where the method is built, or is no name of it"
        return :(throw(ArgumentError($message)))
    end
    fields = map(names) do name
        source = name in changed ? :updates : :template
        :(getfield($source, $(QuoteNode(name))))
    end
    Expr(:tuple, fields...)
end
