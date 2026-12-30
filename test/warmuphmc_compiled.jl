# One step of the chain as compiled Julia, from what the chain carries to what it carries. A target that the method has
# inside needs no `gradient!`.
function compiled(method, body, names, first_values, gradient!)
    sources = Tuple(q.name for q in method.method.graph.quantities if q.kernel === nothing)
    program = resolve_method(RKM.MethodSpec(method.method.graph, body); valid=names, outputs=names,
        locals=Tuple(n for n in sources if n ∉ names))
    prototypes = merge(method.prototypes, NamedTuple{names}(first_values))
    workspace = isnothing(gradient!) ? prepare_julia(program, prototypes) :
        prepare_julia(program, prototypes; gradient=:value_and_gradient)
    values -> deepcopy(Tuple(transition!(workspace, map(destination, values), gradient!; inputs=values)))
end
