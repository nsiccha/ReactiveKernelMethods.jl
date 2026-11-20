# Use the same package image, workspace preparation and transition entry as
# the downstream precompile regression. The panel changes the vector length.
function prepare_heldout_sampler(q, control, step_size, logdensity, gradient)
    binding = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding(C.unbound_target),
        jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
    method = RKM.reactive_nuts_method(; value_and_gradient=binding, rule=:dynamichmc)
    sampler = C.prepare_sampler(method; key=UInt64(97), position=q, control,
        inverse_mass=ones(length(q)), step_size, max_depth=4, logdensity, gradient)
    @assert typeof(sampler.workspace) === C.trained_workspace[]
    template = NamedTuple{RKM.nuts_inputs(method)}(sampler.inputs)
    (; sampler, template, names=Val(sampler.outputs))
end

function separate_outputs(sampler)
    destinations = map(x -> x isa AbstractArray ? similar(x) : nothing, sampler.destinations)
    merge(sampler, (; destinations))
end

named_result(::Val{names}, result) where names = NamedTuple{names}(result)
function keyed_step(data, callback::F, key) where F
    inputs = RKM.resolved_inputs(data.template, (; key))
    sampler = merge(data.sampler, (; inputs))
    named_result(data.names, C.step(sampler, callback))
end
