using ReactiveKernelMethods, LinearAlgebra

joint(q, _) = (-dot(q, q) / 2, -q)
target = BlackBoxKernel(:eval; native=NativeBinding(joint),
    jax=JAXBinding("rkm_nuts", "value_gradient"))
method = reactive_nuts_method(; value_and_gradient=target, rule=:blackjax)
q = zeros(8)
prototypes = reactive_nuts_prototypes(method; position=q, logdensity=0.0,
    gradient=-q, inverse_mass=ones(8), step_size=0.25, max_depth=10,
    key=UInt64(731), control=())
inputs, outputs = nuts_inputs(method), nuts_outputs(method)
program = resolve_method(method; valid=inputs, outputs)
native = prepare_julia(program, prototypes; gradient=:eval)
destinations = map(outputs) do name
    x = prototypes[name]
    x isa AbstractArray ? similar(x) : nothing
end
calls = Ref(0)
function oracle!(gradient, q, control)
    calls[] += 1
    gradient .= .-q
    -dot(q,q)/2
end
args = Tuple(NamedTuple{inputs}(prototypes))
# The target is handed over as it is. Julia compiles the transition once for a
# workspace's types, whichever function it is handed; the image of an installed
# package holds it for this call.
result = NamedTuple{outputs}(transition!(native, destinations, oracle!; inputs=args))
@show result.position result.logdensity result.n_states result.depth result.turning result.diverged result.acceptance_rate calls[]
