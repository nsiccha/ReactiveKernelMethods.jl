# A three-coordinate triangular example. The model frame is (z, location,
# log_scale); only z is adapted. BRM geometry will use its public cell metadata.
using ReactiveKernelMethods
using ReactiveKernels: @kernel

@kernel example_to_model(position, control) = begin
    z = (position[1] - control[1] * position[2]) * exp(-control[1] * position[3])
    model_position = [z, position[2], position[3]]
end
@kernel example_from_model(model_position, control) = begin
    v = control[1] * model_position[2] + model_position[1] * exp(control[1] * model_position[3])
    position = [v, model_position[2], model_position[3]]
end
@kernel example_log_jacobian(position, control) = begin
    log_jacobian = -control[1] * position[3]
end
@kernel example_geometry(model_position) = begin
    location = [model_position[2]]
    log_scale = [model_position[3]]
    return location, log_scale
end

function example_method(bindings; float_type::Type{T}=Float64, streaming=false) where {T}
    vector = Vector{T}
    to_model = PureKernel(example_to_model; have=(:position, :control), want=:model_position,
        types=(position=vector, control=vector))
    from_model = PureKernel(example_from_model; have=(:model_position, :control), want=:position,
        types=(model_position=vector, control=vector))
    log_jacobian = PureKernel(example_log_jacobian; have=(:position, :control), want=:log_jacobian,
        types=(position=vector, control=vector))
    geometry = PureKernel(example_geometry; have=(:model_position,), want=(:location, :log_scale),
        types=(model_position=vector,))
    adaptive_centering_method(; to_model, from_model, log_jacobian, geometry,
        sampler_init=bindings.init, sampler_step=bindings.step, sampler_tuning=bindings.tuning,
        float_type, streaming)
end
