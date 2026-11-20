((ws, out, oracle, args)->begin
        ws.validate(ws, out, args)
        local eval, energy_error
        local initial_position_buffer = ws.banks.initial_position_buffer
        local initial_momentum_buffer = ws.banks.initial_momentum_buffer
        local initial_gradient_buffer = ws.banks.initial_gradient_buffer
        local inverse_mass_buffer = ws.banks.inverse_mass_buffer
        local momentum_buffer = ws.banks.momentum_buffer
        local drift_velocity_buffer = ws.banks.drift_velocity_buffer
        local gradient_buffer = ws.banks.gradient_buffer
        local position_buffer = ws.banks.position_buffer
        local eval_buffer = ws.banks.eval_buffer
        position = _julia_argument!(position_buffer, args[1])
        momentum = _julia_argument!(momentum_buffer, args[2])
        uniform = args[3]
        step_size = args[4]
        n_steps = args[5]
        inverse_mass = _julia_argument!(inverse_mass_buffer, args[6])
        control = args[7]
        logdensity = args[8]
        gradient = _julia_argument!(gradient_buffer, args[9])
        (initial_position, initial_momentum, initial_logdensity, initial_gradient) = (_julia_store!(initial_position_buffer, position), _julia_store!(initial_momentum_buffer, momentum), logdensity, _julia_store!(initial_gradient_buffer, gradient))
        drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
        energy = dot(momentum, drift_velocity) / 2 - logdensity
        initial_energy = energy
        let count = _repeat_count(n_steps)
            if iszero(count)
                energy_error = energy - initial_energy
            else
                momentum = (momentum_buffer .= momentum .+ (step_size / 2) .* gradient)
                drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
                position = (position_buffer .= position .+ step_size .* drift_velocity)
                eval = _julia_store!(eval_buffer, ws.kernels.value_and_gradient(position, control))
                gradient = _julia_store!(gradient_buffer, ws.kernels.compute_gradient(eval))
                momentum = (momentum_buffer .= momentum .+ (step_size / 2) .* gradient)
                for iteration = 2:count
                    momentum = (momentum_buffer .= momentum .+ (step_size / 2) .* gradient)
                    drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
                    position = (position_buffer .= position .+ step_size .* drift_velocity)
                    eval = _julia_store!(eval_buffer, ws.kernels.value_and_gradient(position, control))
                    gradient = _julia_store!(gradient_buffer, ws.kernels.compute_gradient(eval))
                    momentum = (momentum_buffer .= momentum .+ (step_size / 2) .* gradient)
                end
                drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
                logdensity = _julia_store!(nothing, ws.kernels.compute_logdensity(eval))
                energy = dot(momentum, drift_velocity) / 2 - logdensity
                energy_error = energy - initial_energy
            end
        end
        log_acceptance = ifelse(isfinite(energy_error), min(zero(energy_error), -energy_error), oftype(energy_error, -Inf))
        accepted = log(uniform) < log_acceptance
        if accepted
        else
            (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, initial_position), _julia_store!(momentum_buffer, initial_momentum), initial_logdensity, _julia_store!(gradient_buffer, initial_gradient))
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, accepted, log_acceptance, energy_error))
    end)
