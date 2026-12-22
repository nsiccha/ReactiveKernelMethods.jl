((ws, out, oracle, args)->begin
        local more_3, returned_4, half_step_2, q0_2, p0_2, converged_2, count_4, index_4, more_4, p_2, residual_2, condition3, result_3, v0_2, count_2_3, index_2_3, more_2_3, q_2, condition4, value_3
        local joint13_buffer = ws.banks.joint13_buffer
        local metric_buffer = ws.banks.metric_buffer
        local joint16_buffer = ws.banks.joint16_buffer
        local factor_buffer = ws.banks.factor_buffer
        local noise_buffer = ws.banks.noise_buffer
        local momentum_buffer = out[4]
        local precision_buffer = ws.banks.precision_buffer
        local velocity_buffer = ws.banks.velocity_buffer
        local z0_position_buffer = ws.banks.z0_position_buffer
        local z0_momentum_buffer = ws.banks.z0_momentum_buffer
        local z0_gradient_buffer = ws.banks.z0_gradient_buffer
        local q0_buffer = ws.banks.q0_buffer
        local p0_buffer = ws.banks.p0_buffer
        local metric_jacobian_buffer = ws.banks.metric_jacobian_buffer
        local gradient_buffer = out[3]
        local dH_dq_buffer = ws.banks.dH_dq_buffer
        local p_buffer = ws.banks.p_buffer
        local v0_buffer = ws.banks.v0_buffer
        local q_buffer = ws.banks.q_buffer
        local position_buffer = out[1]
        local joint12_buffer = ws.banks.joint12_buffer
        local proposal_position_buffer = ws.banks.proposal_position_buffer
        local proposal_momentum_buffer = ws.banks.proposal_momentum_buffer
        local proposal_gradient_buffer = ws.banks.proposal_gradient_buffer
        local proposal_precision_buffer = ws.banks.proposal_precision_buffer
        local proposal__joint16_buffer = ws.banks.proposal__joint16_buffer
        local q0_2_buffer = ws.banks.q0_2_buffer
        local p0_2_buffer = ws.banks.p0_2_buffer
        local p_2_buffer = ws.banks.p_2_buffer
        local v0_2_buffer = ws.banks.v0_2_buffer
        local q_2_buffer = ws.banks.q_2_buffer
        local proposal_velocity_buffer = ws.banks.proposal_velocity_buffer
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
        joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
        metric = _julia_store!(metric_buffer, joint13[1])
        joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
        factor = _julia_store!(factor_buffer, joint16[1])
        momentum = LinearAlgebra.mul!(momentum_buffer, factor, noise)
        precision = _julia_store!(precision_buffer, joint16[2])
        log_volume = joint16[3]
        velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
        energy = -logdensity + log_volume + dot(momentum, velocity) / 2
        (z0_position, z0_momentum, z0_logdensity, z0_gradient, z0_energy) = (_julia_store!(z0_position_buffer, position), _julia_store!(z0_momentum_buffer, momentum), logdensity, _julia_store!(z0_gradient_buffer, gradient), energy)
        accepted = false
        reversible = false
        reverse_converged = false
        log_acceptance = oftype(step_size, -Inf)
        reverse_error = oftype(step_size, Inf)
        holds = isfinite(z0_energy)
        if holds
            returned = false
            count = n_steps
            index = 0
            more = index < count
            if more
                index = index + 1
                returned_2 = false
                half_step = step_size / 2
                (q0, p0) = (_julia_store!(q0_buffer, position), _julia_store!(p0_buffer, momentum))
                converged = false
                count_2 = max(max_iterations + 1, 0)
                index_2 = 0
                more_2 = index_2 < count_2
                if more_2
                    index_2 = index_2 + 1
                    metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                    dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                    p = (p_buffer .= p0 .- half_step .* dH_dq)
                    residual = _julia_store!(nothing, ws.kernels.compute_residual(p, momentum))
                    condition1 = isnan(residual)
                    if condition1
                        result = false
                        returned_2 = true
                        more_2 = false
                    else
                        converged = residual <= tolerance
                        if converged
                            more_2 = false
                        end
                    end
                end
                if more_2
                    momentum = _julia_store!(momentum_buffer, p)
                    while true
                        more_2 = index_2 < count_2
                        if more_2
                            index_2 = index_2 + 1
                            velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                            metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                            dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                            p = (p_buffer .= p0 .- half_step .* dH_dq)
                            residual = _julia_store!(nothing, ws.kernels.compute_residual(p, momentum))
                            condition1 = isnan(residual)
                            if condition1
                                result = false
                                returned_2 = true
                                more_2 = false
                            else
                                converged = residual <= tolerance
                                if converged
                                    more_2 = false
                                end
                            end
                        end
                        more_2 || break
                        momentum = _julia_store!(momentum_buffer, p)
                    end
                end
                if returned_2
                else
                    if converged
                        v0 = _julia_store!(v0_buffer, velocity)
                        converged = false
                        count_2_2 = max(max_iterations + 1, 0)
                        index_2_2 = 0
                        more_2_2 = index_2_2 < count_2_2
                        if more_2_2
                            index_2_2 = index_2_2 + 1
                            q = (q_buffer .= q0 .+ half_step .* (v0 .+ velocity))
                            residual = _julia_store!(nothing, ws.kernels.compute_residual_2(q, position))
                            condition2 = isnan(residual)
                            if condition2
                                result = false
                                returned_2 = true
                                more_2_2 = false
                            else
                                converged = residual <= tolerance
                                if converged
                                    more_2_2 = false
                                end
                            end
                        end
                        if more_2_2
                            position = _julia_store!(position_buffer, q)
                            while true
                                more_2_2 = index_2_2 < count_2_2
                                if more_2_2
                                    index_2_2 = index_2_2 + 1
                                    joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
                                    metric = _julia_store!(metric_buffer, joint13[1])
                                    joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
                                    precision = _julia_store!(precision_buffer, joint16[2])
                                    velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                    q = (q_buffer .= q0 .+ half_step .* (v0 .+ velocity))
                                    residual = _julia_store!(nothing, ws.kernels.compute_residual_2(q, position))
                                    condition2 = isnan(residual)
                                    if condition2
                                        result = false
                                        returned_2 = true
                                        more_2_2 = false
                                    else
                                        converged = residual <= tolerance
                                        if converged
                                            more_2_2 = false
                                        end
                                    end
                                end
                                more_2_2 || break
                                position = _julia_store!(position_buffer, q)
                            end
                            if returned_2
                            else
                                if converged
                                    joint12 = _julia_store!(joint12_buffer, ws.kernels.value_and_gradient(position, control))
                                    gradient = _julia_store!(gradient_buffer, joint12[2])
                                    metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                    dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                    momentum = (momentum_buffer .= momentum .- half_step .* dH_dq)
                                    logdensity = joint12[1]
                                    result = _julia_store!(nothing, ws.kernels.compute_result(logdensity, momentum))
                                else
                                    result = false
                                end
                            end
                        else
                            if returned_2
                            else
                                if converged
                                    metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                    dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                    momentum = (momentum_buffer .= momentum .- half_step .* dH_dq)
                                    result = _julia_store!(nothing, ws.kernels.compute_result(logdensity, momentum))
                                else
                                    result = false
                                end
                            end
                        end
                    else
                        result = false
                    end
                end
                value = result
                if value
                else
                    result_2 = false
                    returned = true
                    more = false
                end
            end
            if more
                while true
                    more = index < count
                    if more
                        index = index + 1
                        returned_2 = false
                        half_step = step_size / 2
                        (q0, p0) = (_julia_store!(q0_buffer, position), _julia_store!(p0_buffer, momentum))
                        converged = false
                        count_2 = max(max_iterations + 1, 0)
                        index_2 = 0
                        while true
                            more_2 = index_2 < count_2
                            if more_2
                                index_2 = index_2 + 1
                                velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                p = (p_buffer .= p0 .- half_step .* dH_dq)
                                residual = _julia_store!(nothing, ws.kernels.compute_residual(p, momentum))
                                condition1 = isnan(residual)
                                if condition1
                                    result = false
                                    returned_2 = true
                                    more_2 = false
                                else
                                    converged = residual <= tolerance
                                    if converged
                                        more_2 = false
                                    end
                                end
                            end
                            more_2 || break
                            momentum = _julia_store!(momentum_buffer, p)
                        end
                        if returned_2
                        else
                            if converged
                                v0 = _julia_store!(v0_buffer, velocity)
                                converged = false
                                count_2_2 = max(max_iterations + 1, 0)
                                index_2_2 = 0
                                more_2_2 = index_2_2 < count_2_2
                                if more_2_2
                                    index_2_2 = index_2_2 + 1
                                    q = (q_buffer .= q0 .+ half_step .* (v0 .+ velocity))
                                    residual = _julia_store!(nothing, ws.kernels.compute_residual_2(q, position))
                                    condition2 = isnan(residual)
                                    if condition2
                                        result = false
                                        returned_2 = true
                                        more_2_2 = false
                                    else
                                        converged = residual <= tolerance
                                        if converged
                                            more_2_2 = false
                                        end
                                    end
                                end
                                if more_2_2
                                    position = _julia_store!(position_buffer, q)
                                    while true
                                        more_2_2 = index_2_2 < count_2_2
                                        if more_2_2
                                            index_2_2 = index_2_2 + 1
                                            joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
                                            metric = _julia_store!(metric_buffer, joint13[1])
                                            joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
                                            precision = _julia_store!(precision_buffer, joint16[2])
                                            velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                            q = (q_buffer .= q0 .+ half_step .* (v0 .+ velocity))
                                            residual = _julia_store!(nothing, ws.kernels.compute_residual_2(q, position))
                                            condition2 = isnan(residual)
                                            if condition2
                                                result = false
                                                returned_2 = true
                                                more_2_2 = false
                                            else
                                                converged = residual <= tolerance
                                                if converged
                                                    more_2_2 = false
                                                end
                                            end
                                        end
                                        more_2_2 || break
                                        position = _julia_store!(position_buffer, q)
                                    end
                                    if returned_2
                                    else
                                        if converged
                                            joint12 = _julia_store!(joint12_buffer, ws.kernels.value_and_gradient(position, control))
                                            gradient = _julia_store!(gradient_buffer, joint12[2])
                                            metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                            dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                            momentum = (momentum_buffer .= momentum .- half_step .* dH_dq)
                                            logdensity = joint12[1]
                                            result = _julia_store!(nothing, ws.kernels.compute_result(logdensity, momentum))
                                        else
                                            result = false
                                        end
                                    end
                                else
                                    if returned_2
                                    else
                                        if converged
                                            metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                            dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                            momentum = (momentum_buffer .= momentum .- half_step .* dH_dq)
                                            result = _julia_store!(nothing, ws.kernels.compute_result(logdensity, momentum))
                                        else
                                            result = false
                                        end
                                    end
                                end
                            else
                                result = false
                            end
                        end
                        value = result
                        if value
                        else
                            result_2 = false
                            returned = true
                            more = false
                        end
                    end
                    more || break
                end
                if returned
                    value_2 = result_2
                else
                    result_2 = true
                    value_2 = result_2
                end
                holds = value_2
                forward_converged = holds
                if forward_converged
                    (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient, proposal_precision, proposal__joint16) = (_julia_store!(proposal_position_buffer, position), _julia_store!(proposal_momentum_buffer, momentum), logdensity, _julia_store!(proposal_gradient_buffer, gradient), _julia_store!(proposal_precision_buffer, precision), _julia_store!(proposal__joint16_buffer, joint16))
                    momentum = (momentum_buffer .= (.-)(momentum))
                    returned_3 = false
                    count_3 = n_steps
                    index_3 = 0
                    while true
                        more_3 = index_3 < count_3
                        if more_3
                            index_3 = index_3 + 1
                            returned_4 = false
                            half_step_2 = step_size / 2
                            (q0_2, p0_2) = (_julia_store!(q0_2_buffer, position), _julia_store!(p0_2_buffer, momentum))
                            converged_2 = false
                            count_4 = max(max_iterations + 1, 0)
                            index_4 = 0
                            while true
                                more_4 = index_4 < count_4
                                if more_4
                                    index_4 = index_4 + 1
                                    velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                    metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                    dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                    p_2 = (p_2_buffer .= p0_2 .- half_step_2 .* dH_dq)
                                    residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_2(p_2, momentum))
                                    condition3 = isnan(residual_2)
                                    if condition3
                                        result_3 = false
                                        returned_4 = true
                                        more_4 = false
                                    else
                                        converged_2 = residual_2 <= tolerance
                                        if converged_2
                                            more_4 = false
                                        end
                                    end
                                end
                                more_4 || break
                                momentum = _julia_store!(momentum_buffer, p_2)
                            end
                            if returned_4
                            else
                                if converged_2
                                    v0_2 = _julia_store!(v0_2_buffer, velocity)
                                    converged_2 = false
                                    count_2_3 = max(max_iterations + 1, 0)
                                    index_2_3 = 0
                                    more_2_3 = index_2_3 < count_2_3
                                    if more_2_3
                                        index_2_3 = index_2_3 + 1
                                        q_2 = (q_2_buffer .= q0_2 .+ half_step_2 .* (v0_2 .+ velocity))
                                        residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_3(q_2, position))
                                        condition4 = isnan(residual_2)
                                        if condition4
                                            result_3 = false
                                            returned_4 = true
                                            more_2_3 = false
                                        else
                                            converged_2 = residual_2 <= tolerance
                                            if converged_2
                                                more_2_3 = false
                                            end
                                        end
                                    end
                                    if more_2_3
                                        position = _julia_store!(position_buffer, q_2)
                                        while true
                                            more_2_3 = index_2_3 < count_2_3
                                            if more_2_3
                                                index_2_3 = index_2_3 + 1
                                                joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
                                                metric = _julia_store!(metric_buffer, joint13[1])
                                                joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
                                                precision = _julia_store!(precision_buffer, joint16[2])
                                                velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                                q_2 = (q_2_buffer .= q0_2 .+ half_step_2 .* (v0_2 .+ velocity))
                                                residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_3(q_2, position))
                                                condition4 = isnan(residual_2)
                                                if condition4
                                                    result_3 = false
                                                    returned_4 = true
                                                    more_2_3 = false
                                                else
                                                    converged_2 = residual_2 <= tolerance
                                                    if converged_2
                                                        more_2_3 = false
                                                    end
                                                end
                                            end
                                            more_2_3 || break
                                            position = _julia_store!(position_buffer, q_2)
                                        end
                                        if returned_4
                                        else
                                            if converged_2
                                                joint12 = _julia_store!(joint12_buffer, ws.kernels.value_and_gradient(position, control))
                                                gradient = _julia_store!(gradient_buffer, joint12[2])
                                                metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                                dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                                momentum = (momentum_buffer .= momentum .- half_step_2 .* dH_dq)
                                                logdensity = joint12[1]
                                                result_3 = _julia_store!(nothing, ws.kernels.compute_result_3(logdensity, momentum))
                                            else
                                                result_3 = false
                                            end
                                        end
                                    else
                                        if returned_4
                                        else
                                            if converged_2
                                                metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                                dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                                momentum = (momentum_buffer .= momentum .- half_step_2 .* dH_dq)
                                                result_3 = _julia_store!(nothing, ws.kernels.compute_result_3(logdensity, momentum))
                                            else
                                                result_3 = false
                                            end
                                        end
                                    end
                                else
                                    result_3 = false
                                end
                            end
                            value_3 = result_3
                            if value_3
                            else
                                result_4 = false
                                returned_3 = true
                                more_3 = false
                            end
                        end
                        more_3 || break
                    end
                    if returned_3
                    else
                        result_4 = true
                    end
                    reverse_converged = result_4
                    if reverse_converged
                        reverse_error = _julia_store!(nothing, ws.kernels.compute_reverse_error(position, z0_position, momentum, z0_momentum))
                        reversible = reverse_error <= reverse_tolerance
                    end
                    if reversible
                        proposal_log_volume = proposal__joint16[3]
                        proposal_velocity = LinearAlgebra.mul!(proposal_velocity_buffer, proposal_precision, proposal_momentum)
                        proposal_energy = -proposal_logdensity + proposal_log_volume + dot(proposal_momentum, proposal_velocity) / 2
                        energy_change = z0_energy - proposal_energy
                        log_acceptance = ifelse(isfinite(energy_change), min(zero(energy_change), energy_change), oftype(energy_change, -Inf))
                        accepted = log(uniform) < log_acceptance
                    end
                    if accepted
                        (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, proposal_position), _julia_store!(momentum_buffer, proposal_momentum), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient))
                    else
                        (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, z0_position), _julia_store!(momentum_buffer, z0_momentum), z0_logdensity, _julia_store!(gradient_buffer, z0_gradient))
                    end
                else
                    (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, z0_position), _julia_store!(momentum_buffer, z0_momentum), z0_logdensity, _julia_store!(gradient_buffer, z0_gradient))
                end
            else
                if returned
                    value_2 = result_2
                else
                    result_2 = true
                    value_2 = result_2
                end
                holds = value_2
                forward_converged = holds
                if forward_converged
                    (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, position), _julia_store!(proposal_momentum_buffer, momentum), logdensity, _julia_store!(proposal_gradient_buffer, gradient), energy)
                    momentum = (momentum_buffer .= (.-)(momentum))
                    returned_3 = false
                    count_3 = n_steps
                    index_3 = 0
                    while true
                        more_3 = index_3 < count_3
                        if more_3
                            index_3 = index_3 + 1
                            returned_4 = false
                            half_step_2 = step_size / 2
                            (q0_2, p0_2) = (_julia_store!(q0_2_buffer, position), _julia_store!(p0_2_buffer, momentum))
                            converged_2 = false
                            count_4 = max(max_iterations + 1, 0)
                            index_4 = 0
                            while true
                                more_4 = index_4 < count_4
                                if more_4
                                    index_4 = index_4 + 1
                                    velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                    metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                    dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                    p_2 = (p_2_buffer .= p0_2 .- half_step_2 .* dH_dq)
                                    residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_2(p_2, momentum))
                                    condition3 = isnan(residual_2)
                                    if condition3
                                        result_3 = false
                                        returned_4 = true
                                        more_4 = false
                                    else
                                        converged_2 = residual_2 <= tolerance
                                        if converged_2
                                            more_4 = false
                                        end
                                    end
                                end
                                more_4 || break
                                momentum = _julia_store!(momentum_buffer, p_2)
                            end
                            if returned_4
                            else
                                if converged_2
                                    v0_2 = _julia_store!(v0_2_buffer, velocity)
                                    converged_2 = false
                                    count_2_3 = max(max_iterations + 1, 0)
                                    index_2_3 = 0
                                    more_2_3 = index_2_3 < count_2_3
                                    if more_2_3
                                        index_2_3 = index_2_3 + 1
                                        q_2 = (q_2_buffer .= q0_2 .+ half_step_2 .* (v0_2 .+ velocity))
                                        residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_3(q_2, position))
                                        condition4 = isnan(residual_2)
                                        if condition4
                                            result_3 = false
                                            returned_4 = true
                                            more_2_3 = false
                                        else
                                            converged_2 = residual_2 <= tolerance
                                            if converged_2
                                                more_2_3 = false
                                            end
                                        end
                                    end
                                    if more_2_3
                                        position = _julia_store!(position_buffer, q_2)
                                        while true
                                            more_2_3 = index_2_3 < count_2_3
                                            if more_2_3
                                                index_2_3 = index_2_3 + 1
                                                joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
                                                metric = _julia_store!(metric_buffer, joint13[1])
                                                joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
                                                precision = _julia_store!(precision_buffer, joint16[2])
                                                velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                                q_2 = (q_2_buffer .= q0_2 .+ half_step_2 .* (v0_2 .+ velocity))
                                                residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_3(q_2, position))
                                                condition4 = isnan(residual_2)
                                                if condition4
                                                    result_3 = false
                                                    returned_4 = true
                                                    more_2_3 = false
                                                else
                                                    converged_2 = residual_2 <= tolerance
                                                    if converged_2
                                                        more_2_3 = false
                                                    end
                                                end
                                            end
                                            more_2_3 || break
                                            position = _julia_store!(position_buffer, q_2)
                                        end
                                        if returned_4
                                        else
                                            if converged_2
                                                joint12 = _julia_store!(joint12_buffer, ws.kernels.value_and_gradient(position, control))
                                                gradient = _julia_store!(gradient_buffer, joint12[2])
                                                metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                                dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                                momentum = (momentum_buffer .= momentum .- half_step_2 .* dH_dq)
                                                logdensity = joint12[1]
                                                result_3 = _julia_store!(nothing, ws.kernels.compute_result_3(logdensity, momentum))
                                            else
                                                result_3 = false
                                            end
                                        end
                                    else
                                        if returned_4
                                        else
                                            if converged_2
                                                metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                                dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                                momentum = (momentum_buffer .= momentum .- half_step_2 .* dH_dq)
                                                result_3 = _julia_store!(nothing, ws.kernels.compute_result_3(logdensity, momentum))
                                            else
                                                result_3 = false
                                            end
                                        end
                                    end
                                else
                                    result_3 = false
                                end
                            end
                            value_3 = result_3
                            if value_3
                            else
                                result_4 = false
                                returned_3 = true
                                more_3 = false
                            end
                        end
                        more_3 || break
                    end
                    if returned_3
                    else
                        result_4 = true
                    end
                    reverse_converged = result_4
                    if reverse_converged
                        reverse_error = _julia_store!(nothing, ws.kernels.compute_reverse_error(position, z0_position, momentum, z0_momentum))
                        reversible = reverse_error <= reverse_tolerance
                    end
                    if reversible
                        energy_change = z0_energy - proposal_energy
                        log_acceptance = ifelse(isfinite(energy_change), min(zero(energy_change), energy_change), oftype(energy_change, -Inf))
                        accepted = log(uniform) < log_acceptance
                    end
                    if accepted
                        (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, proposal_position), _julia_store!(momentum_buffer, proposal_momentum), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient))
                    else
                        (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, z0_position), _julia_store!(momentum_buffer, z0_momentum), z0_logdensity, _julia_store!(gradient_buffer, z0_gradient))
                    end
                else
                    (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, z0_position), _julia_store!(momentum_buffer, z0_momentum), z0_logdensity, _julia_store!(gradient_buffer, z0_gradient))
                end
            end
        else
            forward_converged = holds
            (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, z0_position), _julia_store!(momentum_buffer, z0_momentum), z0_logdensity, _julia_store!(gradient_buffer, z0_gradient))
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, momentum, accepted, log_acceptance, forward_converged, reverse_converged, reverse_error, reversible))
    end)
