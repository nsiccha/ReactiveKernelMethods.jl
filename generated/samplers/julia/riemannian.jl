((ws, out, oracle, args)->begin
        ws.validate(ws, out, args)
        local trial_metric
        local metric_data_buffer = ws.banks.metric_data_buffer
        local metric_buffer = ws.banks.metric_buffer
        local metric_terms_buffer = ws.banks.metric_terms_buffer
        local factor_buffer = ws.banks.factor_buffer
        local noise_buffer = ws.banks.noise_buffer
        local momentum_buffer = ws.banks.momentum_buffer
        local start_position_buffer = ws.banks.start_position_buffer
        local start_momentum_buffer = ws.banks.start_momentum_buffer
        local start_gradient_buffer = ws.banks.start_gradient_buffer
        local precision_buffer = ws.banks.precision_buffer
        local velocity_buffer = ws.banks.velocity_buffer
        local half_momentum_buffer = ws.banks.half_momentum_buffer
        local half_velocity_buffer = ws.banks.half_velocity_buffer
        local metric_jacobian_buffer = ws.banks.metric_jacobian_buffer
        local gradient_buffer = ws.banks.gradient_buffer
        local position_derivative_buffer = ws.banks.position_derivative_buffer
        local next_momentum_buffer = ws.banks.next_momentum_buffer
        local trial_position_buffer = ws.banks.trial_position_buffer
        local trial_terms_buffer = ws.banks.trial_terms_buffer
        local trial_data_buffer = ws.banks.trial_data_buffer
        local trial_precision_buffer = ws.banks.trial_precision_buffer
        local trial_velocity_buffer = ws.banks.trial_velocity_buffer
        local position_buffer = ws.banks.position_buffer
        local next_position_buffer = ws.banks.next_position_buffer
        local trial_metric_buffer = ws.banks.trial_metric_buffer
        local target_buffer = ws.banks.target_buffer
        local proposal_position_buffer = ws.banks.proposal_position_buffer
        local proposal_momentum_buffer = ws.banks.proposal_momentum_buffer
        local proposal_gradient_buffer = ws.banks.proposal_gradient_buffer
        position = _julia_argument!(position_buffer, args[1])
        control = args[2]
        noise = _julia_argument!(noise_buffer, args[3])
        uniform = args[4]
        step_size = args[5]
        n_steps = args[6]
        max_iterations = args[7]
        tolerance = args[8]
        reverse_tolerance = args[9]
        logdensity = args[10]
        gradient = _julia_argument!(gradient_buffer, args[11])
        metric_data = _julia_store!(metric_data_buffer, ws.kernels.metric_and_jacobian(position, control))
        metric = _julia_store!(metric_buffer, ws.kernels.compute_metric(metric_data))
        metric_terms = _julia_store!(metric_terms_buffer, ws.kernels.compute_metric_terms(metric))
        factor = _julia_store!(factor_buffer, ws.kernels.compute_factor(metric_terms))
        momentum = _julia_store!(momentum_buffer, ws.kernels.compute_momentum(factor, noise))
        (start_position, start_momentum, start_logdensity, start_gradient) = (_julia_store!(start_position_buffer, position), _julia_store!(start_momentum_buffer, momentum), logdensity, _julia_store!(start_gradient_buffer, gradient))
        log_volume = _julia_store!(nothing, ws.kernels.compute_log_volume(metric_terms))
        precision = _julia_store!(precision_buffer, ws.kernels.compute_precision(metric_terms))
        velocity = _julia_store!(velocity_buffer, ws.kernels.compute_velocity(precision, momentum))
        energy = -logdensity + log_volume + dot(momentum, velocity) / 2
        start_energy = energy
        converged = isfinite(start_energy)
        step = 0
        condition1 = (step < n_steps) & converged
        if condition1
            half_momentum = _julia_store!(half_momentum_buffer, momentum)
            iteration = 0
            half_step = step_size / 2
            half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
            metric_jacobian = _julia_store!(metric_jacobian_buffer, ws.kernels.compute_metric_jacobian(metric_data))
            position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
            next_momentum = (next_momentum_buffer .= momentum .- half_step .* position_derivative)
            momentum_residual = _julia_store!(nothing, ws.kernels.compute_momentum_residual(next_momentum, half_momentum))
            condition2 = (iteration < max_iterations) & (momentum_residual > tolerance)
            if condition2
                half_momentum = _julia_store!(half_momentum_buffer, next_momentum)
                iteration = iteration + 1
                while true
                    half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                    position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                    next_momentum = (next_momentum_buffer .= momentum .- half_step .* position_derivative)
                    momentum_residual = _julia_store!(nothing, ws.kernels.compute_momentum_residual(next_momentum, half_momentum))
                    condition2 = (iteration < max_iterations) & (momentum_residual > tolerance)
                    condition2 || break
                    half_momentum = _julia_store!(half_momentum_buffer, next_momentum)
                    iteration = iteration + 1
                end
            end
            converged = momentum_residual <= tolerance
            if converged
                (trial_position, trial_terms, trial_data) = (_julia_store!(trial_position_buffer, position), _julia_store!(trial_terms_buffer, metric_terms), _julia_store!(trial_data_buffer, metric_data))
                iteration = 0
                trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                condition3 = (iteration < max_iterations) & (position_residual > tolerance)
                if condition3
                    trial_position = _julia_store!(trial_position_buffer, next_position)
                    iteration = iteration + 1
                    while true
                        trial_data = _julia_store!(trial_data_buffer, ws.kernels.metric_and_jacobian_2(trial_position, control))
                        trial_metric = _julia_store!(trial_metric_buffer, ws.kernels.compute_trial_metric(trial_data))
                        trial_terms = _julia_store!(trial_terms_buffer, ws.kernels.compute_trial_terms(trial_metric))
                        trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                        trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                        next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                        position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                        condition3 = (iteration < max_iterations) & (position_residual > tolerance)
                        condition3 || break
                        trial_position = _julia_store!(trial_position_buffer, next_position)
                        iteration = iteration + 1
                    end
                end
                converged = position_residual <= tolerance
                if converged
                    (position, metric_data, metric_terms) = (_julia_store!(position_buffer, trial_position), _julia_store!(metric_data_buffer, trial_data), _julia_store!(metric_terms_buffer, trial_terms))
                    target = _julia_store!(target_buffer, ws.kernels.value_and_gradient(position, control))
                    gradient = _julia_store!(gradient_buffer, ws.kernels.compute_gradient(target))
                    precision = _julia_store!(precision_buffer, ws.kernels.compute_precision(metric_terms))
                    half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                    metric_jacobian = _julia_store!(metric_jacobian_buffer, ws.kernels.compute_metric_jacobian(metric_data))
                    position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                    momentum = (momentum_buffer .= half_momentum .- half_step .* position_derivative)
                    logdensity = _julia_store!(nothing, ws.kernels.compute_logdensity(target))
                    converged = _julia_store!(nothing, ws.kernels.compute_converged(logdensity, momentum))
                end
            end
            step = step + 1
            while true
                condition1 = (step < n_steps) & converged
                condition1 || break
                half_momentum = _julia_store!(half_momentum_buffer, momentum)
                iteration = 0
                while true
                    half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                    position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                    next_momentum = (next_momentum_buffer .= momentum .- half_step .* position_derivative)
                    momentum_residual = _julia_store!(nothing, ws.kernels.compute_momentum_residual(next_momentum, half_momentum))
                    condition2 = (iteration < max_iterations) & (momentum_residual > tolerance)
                    condition2 || break
                    half_momentum = _julia_store!(half_momentum_buffer, next_momentum)
                    iteration = iteration + 1
                end
                converged = momentum_residual <= tolerance
                if converged
                    (trial_position, trial_terms, trial_data) = (_julia_store!(trial_position_buffer, position), _julia_store!(trial_terms_buffer, metric_terms), _julia_store!(trial_data_buffer, metric_data))
                    iteration = 0
                    trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                    trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                    next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                    position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                    condition3 = (iteration < max_iterations) & (position_residual > tolerance)
                    if condition3
                        trial_position = _julia_store!(trial_position_buffer, next_position)
                        iteration = iteration + 1
                        while true
                            trial_data = _julia_store!(trial_data_buffer, ws.kernels.metric_and_jacobian_2(trial_position, control))
                            trial_metric = _julia_store!(trial_metric_buffer, ws.kernels.compute_trial_metric(trial_data))
                            trial_terms = _julia_store!(trial_terms_buffer, ws.kernels.compute_trial_terms(trial_metric))
                            trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                            trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                            next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                            position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                            condition3 = (iteration < max_iterations) & (position_residual > tolerance)
                            condition3 || break
                            trial_position = _julia_store!(trial_position_buffer, next_position)
                            iteration = iteration + 1
                        end
                    end
                    converged = position_residual <= tolerance
                    if converged
                        (position, metric_data, metric_terms) = (_julia_store!(position_buffer, trial_position), _julia_store!(metric_data_buffer, trial_data), _julia_store!(metric_terms_buffer, trial_terms))
                        target = _julia_store!(target_buffer, ws.kernels.value_and_gradient(position, control))
                        gradient = _julia_store!(gradient_buffer, ws.kernels.compute_gradient(target))
                        precision = _julia_store!(precision_buffer, ws.kernels.compute_precision(metric_terms))
                        half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                        metric_jacobian = _julia_store!(metric_jacobian_buffer, ws.kernels.compute_metric_jacobian(metric_data))
                        position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                        momentum = (momentum_buffer .= half_momentum .- half_step .* position_derivative)
                        logdensity = _julia_store!(nothing, ws.kernels.compute_logdensity(target))
                        converged = _julia_store!(nothing, ws.kernels.compute_converged(logdensity, momentum))
                    end
                end
                step = step + 1
            end
            forward_converged = converged
            reverse_converged = false
            reversible = false
            reverse_error = oftype(step_size, Inf)
            log_acceptance = oftype(step_size, -Inf)
            accepted = false
            if forward_converged
                (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient) = (_julia_store!(proposal_position_buffer, position), _julia_store!(proposal_momentum_buffer, momentum), logdensity, _julia_store!(proposal_gradient_buffer, gradient))
                log_volume = _julia_store!(nothing, ws.kernels.compute_log_volume(metric_terms))
                velocity = _julia_store!(velocity_buffer, ws.kernels.compute_velocity(precision, momentum))
                energy = -logdensity + log_volume + dot(momentum, velocity) / 2
                energy_change = start_energy - energy
                momentum = (momentum_buffer .= (.-)(momentum))
                step = 0
                while true
                    condition4 = (step < n_steps) & converged
                    condition4 || break
                    half_momentum = _julia_store!(half_momentum_buffer, momentum)
                    iteration = 0
                    while true
                        half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                        position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                        next_momentum = (next_momentum_buffer .= momentum .- half_step .* position_derivative)
                        momentum_residual = _julia_store!(nothing, ws.kernels.compute_momentum_residual(next_momentum, half_momentum))
                        condition5 = (iteration < max_iterations) & (momentum_residual > tolerance)
                        condition5 || break
                        half_momentum = _julia_store!(half_momentum_buffer, next_momentum)
                        iteration = iteration + 1
                    end
                    converged = momentum_residual <= tolerance
                    if converged
                        (trial_position, trial_terms, trial_data) = (_julia_store!(trial_position_buffer, position), _julia_store!(trial_terms_buffer, metric_terms), _julia_store!(trial_data_buffer, metric_data))
                        iteration = 0
                        trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                        trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                        next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                        position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                        condition6 = (iteration < max_iterations) & (position_residual > tolerance)
                        if condition6
                            trial_position = _julia_store!(trial_position_buffer, next_position)
                            iteration = iteration + 1
                            while true
                                trial_data = _julia_store!(trial_data_buffer, ws.kernels.metric_and_jacobian_2(trial_position, control))
                                trial_metric = _julia_store!(trial_metric_buffer, ws.kernels.compute_trial_metric(trial_data))
                                trial_terms = _julia_store!(trial_terms_buffer, ws.kernels.compute_trial_terms(trial_metric))
                                trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                                trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                                next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                                position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                                condition6 = (iteration < max_iterations) & (position_residual > tolerance)
                                condition6 || break
                                trial_position = _julia_store!(trial_position_buffer, next_position)
                                iteration = iteration + 1
                            end
                        end
                        converged = position_residual <= tolerance
                        if converged
                            (position, metric_data, metric_terms) = (_julia_store!(position_buffer, trial_position), _julia_store!(metric_data_buffer, trial_data), _julia_store!(metric_terms_buffer, trial_terms))
                            target = _julia_store!(target_buffer, ws.kernels.value_and_gradient(position, control))
                            gradient = _julia_store!(gradient_buffer, ws.kernels.compute_gradient(target))
                            precision = _julia_store!(precision_buffer, ws.kernels.compute_precision(metric_terms))
                            half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                            metric_jacobian = _julia_store!(metric_jacobian_buffer, ws.kernels.compute_metric_jacobian(metric_data))
                            position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                            momentum = (momentum_buffer .= half_momentum .- half_step .* position_derivative)
                            logdensity = _julia_store!(nothing, ws.kernels.compute_logdensity(target))
                            converged = _julia_store!(nothing, ws.kernels.compute_converged_2(logdensity, momentum))
                        end
                    end
                    step = step + 1
                end
                reverse_converged = converged
                if reverse_converged
                    reverse_error = _julia_store!(nothing, ws.kernels.compute_reverse_error(position, start_position, momentum, start_momentum))
                    reversible = reverse_error <= reverse_tolerance
                    if reversible
                        log_acceptance = ifelse(isfinite(energy_change), min(zero(energy_change), energy_change), oftype(energy_change, -Inf))
                        accepted = log(uniform) < log_acceptance
                    end
                end
                if accepted
                    (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, proposal_position), _julia_store!(momentum_buffer, proposal_momentum), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient))
                end
            end
        else
            forward_converged = converged
            reverse_converged = false
            reversible = false
            reverse_error = oftype(step_size, Inf)
            log_acceptance = oftype(step_size, -Inf)
            accepted = false
            if forward_converged
                (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient) = (_julia_store!(proposal_position_buffer, position), _julia_store!(proposal_momentum_buffer, momentum), logdensity, _julia_store!(proposal_gradient_buffer, gradient))
                energy_change = start_energy - energy
                momentum = (momentum_buffer .= (.-)(momentum))
                step = 0
                condition4 = (step < n_steps) & converged
                if condition4
                    half_momentum = _julia_store!(half_momentum_buffer, momentum)
                    iteration = 0
                    half_step = step_size / 2
                    half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                    metric_jacobian = _julia_store!(metric_jacobian_buffer, ws.kernels.compute_metric_jacobian(metric_data))
                    position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                    next_momentum = (next_momentum_buffer .= momentum .- half_step .* position_derivative)
                    momentum_residual = _julia_store!(nothing, ws.kernels.compute_momentum_residual(next_momentum, half_momentum))
                    condition5 = (iteration < max_iterations) & (momentum_residual > tolerance)
                    if condition5
                        half_momentum = _julia_store!(half_momentum_buffer, next_momentum)
                        iteration = iteration + 1
                        while true
                            half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                            position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                            next_momentum = (next_momentum_buffer .= momentum .- half_step .* position_derivative)
                            momentum_residual = _julia_store!(nothing, ws.kernels.compute_momentum_residual(next_momentum, half_momentum))
                            condition5 = (iteration < max_iterations) & (momentum_residual > tolerance)
                            condition5 || break
                            half_momentum = _julia_store!(half_momentum_buffer, next_momentum)
                            iteration = iteration + 1
                        end
                    end
                    converged = momentum_residual <= tolerance
                    if converged
                        (trial_position, trial_terms, trial_data) = (_julia_store!(trial_position_buffer, position), _julia_store!(trial_terms_buffer, metric_terms), _julia_store!(trial_data_buffer, metric_data))
                        iteration = 0
                        trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                        trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                        next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                        position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                        condition6 = (iteration < max_iterations) & (position_residual > tolerance)
                        if condition6
                            trial_position = _julia_store!(trial_position_buffer, next_position)
                            iteration = iteration + 1
                            while true
                                trial_data = _julia_store!(trial_data_buffer, ws.kernels.metric_and_jacobian_2(trial_position, control))
                                trial_metric = _julia_store!(trial_metric_buffer, ws.kernels.compute_trial_metric(trial_data))
                                trial_terms = _julia_store!(trial_terms_buffer, ws.kernels.compute_trial_terms(trial_metric))
                                trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                                trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                                next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                                position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                                condition6 = (iteration < max_iterations) & (position_residual > tolerance)
                                condition6 || break
                                trial_position = _julia_store!(trial_position_buffer, next_position)
                                iteration = iteration + 1
                            end
                        end
                        converged = position_residual <= tolerance
                        if converged
                            (position, metric_data, metric_terms) = (_julia_store!(position_buffer, trial_position), _julia_store!(metric_data_buffer, trial_data), _julia_store!(metric_terms_buffer, trial_terms))
                            target = _julia_store!(target_buffer, ws.kernels.value_and_gradient(position, control))
                            gradient = _julia_store!(gradient_buffer, ws.kernels.compute_gradient(target))
                            precision = _julia_store!(precision_buffer, ws.kernels.compute_precision(metric_terms))
                            half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                            metric_jacobian = _julia_store!(metric_jacobian_buffer, ws.kernels.compute_metric_jacobian(metric_data))
                            position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                            momentum = (momentum_buffer .= half_momentum .- half_step .* position_derivative)
                            logdensity = _julia_store!(nothing, ws.kernels.compute_logdensity(target))
                            converged = _julia_store!(nothing, ws.kernels.compute_converged_2(logdensity, momentum))
                        end
                    end
                    step = step + 1
                    while true
                        condition4 = (step < n_steps) & converged
                        condition4 || break
                        half_momentum = _julia_store!(half_momentum_buffer, momentum)
                        iteration = 0
                        while true
                            half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                            position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                            next_momentum = (next_momentum_buffer .= momentum .- half_step .* position_derivative)
                            momentum_residual = _julia_store!(nothing, ws.kernels.compute_momentum_residual(next_momentum, half_momentum))
                            condition5 = (iteration < max_iterations) & (momentum_residual > tolerance)
                            condition5 || break
                            half_momentum = _julia_store!(half_momentum_buffer, next_momentum)
                            iteration = iteration + 1
                        end
                        converged = momentum_residual <= tolerance
                        if converged
                            (trial_position, trial_terms, trial_data) = (_julia_store!(trial_position_buffer, position), _julia_store!(trial_terms_buffer, metric_terms), _julia_store!(trial_data_buffer, metric_data))
                            iteration = 0
                            trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                            trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                            next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                            position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                            condition6 = (iteration < max_iterations) & (position_residual > tolerance)
                            if condition6
                                trial_position = _julia_store!(trial_position_buffer, next_position)
                                iteration = iteration + 1
                                while true
                                    trial_data = _julia_store!(trial_data_buffer, ws.kernels.metric_and_jacobian_2(trial_position, control))
                                    trial_metric = _julia_store!(trial_metric_buffer, ws.kernels.compute_trial_metric(trial_data))
                                    trial_terms = _julia_store!(trial_terms_buffer, ws.kernels.compute_trial_terms(trial_metric))
                                    trial_precision = _julia_store!(trial_precision_buffer, ws.kernels.compute_trial_precision(trial_terms))
                                    trial_velocity = _julia_store!(trial_velocity_buffer, ws.kernels.compute_trial_velocity(trial_precision, half_momentum))
                                    next_position = (next_position_buffer .= position .+ half_step .* (half_velocity .+ trial_velocity))
                                    position_residual = _julia_store!(nothing, ws.kernels.compute_position_residual(next_position, trial_position))
                                    condition6 = (iteration < max_iterations) & (position_residual > tolerance)
                                    condition6 || break
                                    trial_position = _julia_store!(trial_position_buffer, next_position)
                                    iteration = iteration + 1
                                end
                            end
                            converged = position_residual <= tolerance
                            if converged
                                (position, metric_data, metric_terms) = (_julia_store!(position_buffer, trial_position), _julia_store!(metric_data_buffer, trial_data), _julia_store!(metric_terms_buffer, trial_terms))
                                target = _julia_store!(target_buffer, ws.kernels.value_and_gradient(position, control))
                                gradient = _julia_store!(gradient_buffer, ws.kernels.compute_gradient(target))
                                precision = _julia_store!(precision_buffer, ws.kernels.compute_precision(metric_terms))
                                half_velocity = _julia_store!(half_velocity_buffer, ws.kernels.compute_half_velocity(precision, half_momentum))
                                metric_jacobian = _julia_store!(metric_jacobian_buffer, ws.kernels.compute_metric_jacobian(metric_data))
                                position_derivative = _julia_store!(position_derivative_buffer, ws.kernels.compute_position_derivative(gradient, precision, half_velocity, metric_jacobian))
                                momentum = (momentum_buffer .= half_momentum .- half_step .* position_derivative)
                                logdensity = _julia_store!(nothing, ws.kernels.compute_logdensity(target))
                                converged = _julia_store!(nothing, ws.kernels.compute_converged_2(logdensity, momentum))
                            end
                        end
                        step = step + 1
                    end
                end
                reverse_converged = converged
                if reverse_converged
                    reverse_error = _julia_store!(nothing, ws.kernels.compute_reverse_error(position, start_position, momentum, start_momentum))
                    reversible = reverse_error <= reverse_tolerance
                    if reversible
                        log_acceptance = ifelse(isfinite(energy_change), min(zero(energy_change), energy_change), oftype(energy_change, -Inf))
                        accepted = log(uniform) < log_acceptance
                    end
                end
                if accepted
                    (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, proposal_position), _julia_store!(momentum_buffer, proposal_momentum), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient))
                end
            end
        end
        if accepted
        else
            (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, start_position), _julia_store!(momentum_buffer, start_momentum), start_logdensity, _julia_store!(gradient_buffer, start_gradient))
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, momentum, accepted, log_acceptance, forward_converged, reverse_converged, reverse_error, reversible))
    end)
