((ws, out, oracle, args)->begin
        local joint10, energy_error
        local velocity_buffer = ws.banks.velocity_buffer
        local z0_position_buffer = ws.banks.z0_position_buffer
        local z0_gradient_buffer = ws.banks.z0_gradient_buffer
        local gradient_buffer = out[3]
        local momentum_buffer = ws.banks.momentum_buffer
        local position_buffer = out[1]
        local joint10_buffer = ws.banks.joint10_buffer
        position = args[1]
        momentum = args[2]
        uniform = args[3]
        step_size = args[4]
        n_steps = args[5]
        inverse_mass = args[6]
        control = args[7]
        logdensity = args[8]
        gradient = _julia_argument!(gradient_buffer, args[9])
        velocity = (_julia_apart(velocity_buffer) .= inverse_mass .* momentum)
        energy = dot(momentum, velocity) / 2 - logdensity
        (z0_position, z0_logdensity, z0_gradient) = (_julia_store!(z0_position_buffer, position), logdensity, _julia_store!(z0_gradient_buffer, gradient))
        finite_gradient = _julia_store!(nothing, ws.kernels.compute_finite_gradient(gradient))
        energy0 = _julia_store!(nothing, _from_usable_point(energy, logdensity, finite_gradient))
        let count = _repeat_count(n_steps)
            if iszero(count)
                energy_error = energy - energy0
            else
                for iteration = 1:count
                    momentum = (_julia_apart(momentum_buffer) .= momentum .+ (step_size / 2) .* gradient)
                    velocity = (_julia_apart(velocity_buffer) .= inverse_mass .* momentum)
                    position = (_julia_apart(position_buffer) .= position .+ step_size .* velocity)
                    joint10 = _julia_store!(joint10_buffer, ws.kernels.value_and_gradient(position, control))
                    gradient = _julia_store!(gradient_buffer, joint10[2])
                    momentum = (_julia_apart(momentum_buffer) .= momentum .+ (step_size / 2) .* gradient)
                end
                velocity = (_julia_apart(velocity_buffer) .= inverse_mass .* momentum)
                logdensity = joint10[1]
                energy = dot(momentum, velocity) / 2 - logdensity
                energy_error = energy - energy0
            end
        end
        log_acceptance = let traced_argument = -energy_error
                ifelse(isnan(traced_argument) | (logdensity == oftype(logdensity, Inf)), oftype(traced_argument, -Inf), min(zero(traced_argument), traced_argument))
            end
        accepted = log(uniform) < log_acceptance
        if accepted
        else
            (position, logdensity, gradient) = (_julia_store!(position_buffer, z0_position), z0_logdensity, _julia_store!(gradient_buffer, z0_gradient))
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, accepted, log_acceptance, energy_error))
    end)
