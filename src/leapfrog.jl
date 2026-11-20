# Fixed-metric phase point shared by HMC and NUTS. The target and the
# metric's action on momentum can be specialized independently by the caller.
@kernel _euclidean_phasepoint(position, momentum, inverse_mass, control, target, kinetic_velocity, drift) = begin
    eval = target(position, control)
    logdensity = eval[1]
    gradient = eval[2]
    velocity = kinetic_velocity(inverse_mass, momentum)
    drift_velocity = drift(inverse_mass, momentum)
end

# A kick, drift and kick at the new position. The phase point supplies the
# gradient of the log density and the momentum derivative of the kinetic energy.
@kernel _leapfrog!(phase; step_size) = begin
    phase.momentum = phase.momentum .+ (step_size / 2) .* phase.gradient
    phase.position = phase.position .+ step_size .* phase.drift_velocity
    phase.momentum = phase.momentum .+ (step_size / 2) .* phase.gradient
end

# Sampling a new position carries its available target evaluation with it.
_phasepoint_fields() = (; position=:position, momentum=:momentum, logdensity=:logdensity, gradient=:gradient)
_phasepoint_fields(prefix::Symbol) = map(name -> Symbol(prefix, :_, name), _phasepoint_fields())
