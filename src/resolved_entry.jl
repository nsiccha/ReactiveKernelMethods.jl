"""
    resolve_method(method, state::MethodState; outputs)

Specialize the method to the values currently valid in `state`, in graph
declaration order. This includes explicitly assigned derived quantities.
Inspecting validity leaves every recipe unevaluated.
"""
function resolve_method(method::MethodSpec, state::MethodState; outputs)
    state.graph === method.graph || throw(ArgumentError("state belongs to a different method graph"))
    inputs = Tuple(q.name for (q, valid) in zip(state.graph.quantities, state.valid) if valid)
    resolve_method(method; valid=inputs, outputs)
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
