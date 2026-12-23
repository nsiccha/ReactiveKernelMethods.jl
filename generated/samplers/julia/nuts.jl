((ws, out, oracle, args)->begin
        local joint8, expanding, tree_first, tree_sum, half_size, forward, subtree_key, choice_key, signed_step, leaf, count, index, more, drift_velocity, energy_error, log_accept, condition1, probability, take, height, condition2, waiting_first, waiting_sum, rho, inner, v_a, turns_70_result, condition3, condition4, log_switch, turns_76_result, far_turn, turns_78_result
        local momentum0_buffer = ws.banks.momentum0_buffer
        local momentum_buffer = ws.banks.momentum_buffer
        local velocity_buffer = ws.banks.velocity_buffer
        local left_position_buffer = ws.banks.left_position_buffer
        local left_momentum_buffer = ws.banks.left_momentum_buffer
        local left_gradient_buffer = ws.banks.left_gradient_buffer
        local right_position_buffer = ws.banks.right_position_buffer
        local right_momentum_buffer = ws.banks.right_momentum_buffer
        local right_gradient_buffer = ws.banks.right_gradient_buffer
        local proposal_position_buffer = ws.banks.proposal_position_buffer
        local proposal_gradient_buffer = ws.banks.proposal_gradient_buffer
        local candidate_position_buffer = ws.banks.candidate_position_buffer
        local candidate_gradient_buffer = ws.banks.candidate_gradient_buffer
        local total_buffer = ws.banks.total_buffer
        local half_sum_buffer = ws.banks.half_sum_buffer
        local position_buffer = ws.banks.position_buffer
        local gradient_buffer = ws.banks.gradient_buffer
        local drift_velocity_buffer = ws.banks.drift_velocity_buffer
        local joint8_buffer = ws.banks.joint8_buffer
        local tree_first_buffer = ws.banks.tree_first_buffer
        local tree_sum_buffer = ws.banks.tree_sum_buffer
        local waiting_first_buffer = ws.banks.waiting_first_buffer
        local waiting_sum_buffer = ws.banks.waiting_sum_buffer
        local rho_buffer = ws.banks.rho_buffer
        local inner_buffer = ws.banks.inner_buffer
        local v_a_buffer = ws.banks.v_a_buffer
        local pending_first_buffer = ws.banks.pending_first_buffer
        local pending_sum_buffer = ws.banks.pending_sum_buffer
        key = args[1]
        position = args[2]
        inverse_mass = args[3]
        control = args[4]
        step_size = args[5]
        max_depth = args[6]
        divergence_threshold = args[7]
        pending_first = args[37]
        pending_sum = args[38]
        half_weight = args[54]
        half_accept = args[55]
        logdensity = args[71]
        gradient = args[72]
        (momentum0, tree_key) = _julia_results!((momentum0_buffer, nothing), ws.kernels.momentum_and_tree((momentum0_buffer, nothing), key, position, inverse_mass))
        momentum = _julia_store!(momentum_buffer, momentum0)
        momentum0 = _julia_store!(momentum0_buffer, momentum)
        velocity = (velocity_buffer .= inverse_mass .* momentum)
        energy = dot(momentum, velocity) / 2 - logdensity
        energy0 = energy
        (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_store!(left_momentum_buffer, momentum), logdensity, _julia_store!(left_gradient_buffer, gradient))
        (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, left_position), _julia_store!(right_momentum_buffer, left_momentum), left_logdensity, _julia_store!(right_gradient_buffer, left_gradient))
        (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, position), logdensity, _julia_store!(proposal_gradient_buffer, gradient), energy)
        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, proposal_position), proposal_logdensity, _julia_store!(candidate_gradient_buffer, proposal_gradient), proposal_energy)
        total = _julia_store!(total_buffer, momentum0)
        half_sum = _julia_store!(half_sum_buffer, momentum0)
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        n_states = 0
        num_doublings = 0
        diverged = false
        turning = false
        while true
            expanding = ((num_doublings < max_depth) & !diverged) & !turning
            expanding || break
            half_size = 2 ^ num_doublings
            (forward, subtree_key, choice_key) = _julia_results!((nothing, nothing, nothing), ws.kernels.doubling(tree_key, num_doublings))
            signed_step = ifelse(forward, step_size, -step_size)
            if forward
                (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, right_position), _julia_store!(momentum_buffer, right_momentum), right_logdensity, _julia_store!(gradient_buffer, right_gradient))
            else
                (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, left_position), _julia_store!(momentum_buffer, left_momentum), left_logdensity, _julia_store!(gradient_buffer, left_gradient))
            end
            count = max((half_size - 1) + 1, 0)
            index = 0
            more = index < count
            if more
                index = index + 1
                more = index < count
                leaf = index - 1
                momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
                position = (position_buffer .= position .+ signed_step .* drift_velocity)
                joint8 = _julia_store!(joint8_buffer, (_oracle_value!(oracle, ws.oracle_frames[1], joint8_buffer[2], position, control)::Float64, joint8_buffer[2]))
                gradient = _julia_store!(gradient_buffer, joint8[2])
                momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                n_states = n_states + 1
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                logdensity = joint8[1]
                energy = dot(momentum, velocity) / 2 - logdensity
                energy_error = energy0 - energy
                energy_error = ifelse(isnan(energy_error), oftype(energy_error, -Inf), energy_error)
                log_accept = min(energy_error, zero(energy_error))
                diverged = energy_error < -divergence_threshold
                condition1 = leaf == 0
                if condition1
                    (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
                    half_weight = energy_error
                    half_accept = log_accept
                    half_sum = _julia_store!(half_sum_buffer, momentum)
                else
                    probability = inv(one(half_weight) + exp(half_weight - energy_error))
                    take = _julia_store!(nothing, ws.kernels.choose_leaf(subtree_key, leaf, probability))
                    if take
                        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
                    end
                    half_weight = _julia_store!(nothing, LogExpFunctions.logaddexp(half_weight, energy_error))
                    half_accept = _julia_store!(nothing, LogExpFunctions.logaddexp(half_accept, log_accept))
                    half_sum = (half_sum_buffer .= half_sum .+ momentum)
                end
                (tree_first, tree_sum) = (_julia_store!(tree_first_buffer, momentum), _julia_store!(tree_sum_buffer, half_sum))
                height = 0
                while true
                    condition2 = isodd(leaf >> height) & !turning
                    condition2 || break
                    waiting_first = _julia_store!(waiting_first_buffer, ws.kernels.compute_waiting_first(pending_first, height))
                    waiting_sum = _julia_store!(waiting_sum_buffer, ws.kernels.compute_waiting_sum(pending_sum, height))
                    rho = (rho_buffer .= (half_sum .- waiting_sum) .+ waiting_first)
                    inner = (inner_buffer .= rho .- (waiting_first .+ momentum) ./ 2)
                    v_a = (v_a_buffer .= inverse_mass .* waiting_first)
                    turns_70_result = (dot(v_a, inner) <= 0) | (dot(velocity, inner) <= 0)
                    turning = turns_70_result
                    (tree_first, tree_sum) = (_julia_store!(tree_first_buffer, waiting_first), _julia_store!(tree_sum_buffer, waiting_sum))
                    height = height + 1
                end
                pending_first = _julia_store!(pending_first_buffer, begin
                            ws.kernels.compute_pending_first(pending_first_buffer, pending_first, height, tree_first)
                            pending_first_buffer
                        end)
                pending_sum = _julia_store!(pending_sum_buffer, begin
                            ws.kernels.compute_pending_sum(pending_sum_buffer, pending_sum, height, tree_sum)
                            pending_sum_buffer
                        end)
                condition3 = diverged | turning
                if condition3
                    more = false
                end
                while true
                    more || break
                    index = index + 1
                    more = index < count
                    leaf = index - 1
                    momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                    drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
                    position = (position_buffer .= position .+ signed_step .* drift_velocity)
                    joint8 = _julia_store!(joint8_buffer, (_oracle_value!(oracle, ws.oracle_frames[1], joint8_buffer[2], position, control)::Float64, joint8_buffer[2]))
                    gradient = _julia_store!(gradient_buffer, joint8[2])
                    momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                    n_states = n_states + 1
                    velocity = (velocity_buffer .= inverse_mass .* momentum)
                    logdensity = joint8[1]
                    energy = dot(momentum, velocity) / 2 - logdensity
                    energy_error = energy0 - energy
                    energy_error = ifelse(isnan(energy_error), oftype(energy_error, -Inf), energy_error)
                    log_accept = min(energy_error, zero(energy_error))
                    diverged = energy_error < -divergence_threshold
                    condition1 = leaf == 0
                    if condition1
                        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
                        half_weight = energy_error
                        half_accept = log_accept
                        half_sum = _julia_store!(half_sum_buffer, momentum)
                    else
                        probability = inv(one(half_weight) + exp(half_weight - energy_error))
                        take = _julia_store!(nothing, ws.kernels.choose_leaf(subtree_key, leaf, probability))
                        if take
                            (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
                        end
                        half_weight = _julia_store!(nothing, LogExpFunctions.logaddexp(half_weight, energy_error))
                        half_accept = _julia_store!(nothing, LogExpFunctions.logaddexp(half_accept, log_accept))
                        half_sum = (half_sum_buffer .= half_sum .+ momentum)
                    end
                    (tree_first, tree_sum) = (_julia_store!(tree_first_buffer, momentum), _julia_store!(tree_sum_buffer, half_sum))
                    height = 0
                    while true
                        condition2 = isodd(leaf >> height) & !turning
                        condition2 || break
                        waiting_first = _julia_store!(waiting_first_buffer, ws.kernels.compute_waiting_first(pending_first, height))
                        waiting_sum = _julia_store!(waiting_sum_buffer, ws.kernels.compute_waiting_sum(pending_sum, height))
                        rho = (rho_buffer .= (half_sum .- waiting_sum) .+ waiting_first)
                        inner = (inner_buffer .= rho .- (waiting_first .+ momentum) ./ 2)
                        v_a = (v_a_buffer .= inverse_mass .* waiting_first)
                        turns_70_result = (dot(v_a, inner) <= 0) | (dot(velocity, inner) <= 0)
                        turning = turns_70_result
                        (tree_first, tree_sum) = (_julia_store!(tree_first_buffer, waiting_first), _julia_store!(tree_sum_buffer, waiting_sum))
                        height = height + 1
                    end
                    pending_first = _julia_store!(pending_first_buffer, begin
                                ws.kernels.compute_pending_first(pending_first_buffer, pending_first, height, tree_first)
                                pending_first_buffer
                            end)
                    pending_sum = _julia_store!(pending_sum_buffer, begin
                                ws.kernels.compute_pending_sum(pending_sum_buffer, pending_sum, height, tree_sum)
                                pending_sum_buffer
                            end)
                    condition3 = diverged | turning
                    if condition3
                        more = false
                    end
                end
                sum_log_accept = _julia_store!(nothing, LogExpFunctions.logaddexp(sum_log_accept, half_accept))
                condition4 = !diverged & !turning
                if condition4
                    log_switch = min(half_weight - weight, zero(weight))
                    probability = exp(log_switch)
                    take = _julia_store!(nothing, ws.kernels.choose_doubling(choice_key, probability))
                    if take
                        (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, candidate_position), candidate_logdensity, _julia_store!(proposal_gradient_buffer, candidate_gradient), candidate_energy)
                    end
                    weight = _julia_store!(nothing, LogExpFunctions.logaddexp(weight, half_weight))
                end
                total = (total_buffer .= total .+ half_sum)
                if forward
                    inner = (inner_buffer .= total .- (left_momentum .+ momentum) ./ 2)
                    v_a = (v_a_buffer .= inverse_mass .* left_momentum)
                    turns_76_result = (dot(v_a, inner) <= 0) | (dot(velocity, inner) <= 0)
                    far_turn = turns_76_result
                    (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, position), _julia_store!(right_momentum_buffer, momentum), logdensity, _julia_store!(right_gradient_buffer, gradient))
                else
                    inner = (inner_buffer .= total .- (right_momentum .+ momentum) ./ 2)
                    v_a = (v_a_buffer .= inverse_mass .* right_momentum)
                    turns_78_result = (dot(v_a, inner) <= 0) | (dot(velocity, inner) <= 0)
                    far_turn = turns_78_result
                    (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_store!(left_momentum_buffer, momentum), logdensity, _julia_store!(left_gradient_buffer, gradient))
                end
            else
                sum_log_accept = _julia_store!(nothing, LogExpFunctions.logaddexp(sum_log_accept, half_accept))
                condition4 = !diverged & !turning
                if condition4
                    log_switch = min(half_weight - weight, zero(weight))
                    probability = exp(log_switch)
                    take = _julia_store!(nothing, ws.kernels.choose_doubling(choice_key, probability))
                    if take
                        (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, candidate_position), candidate_logdensity, _julia_store!(proposal_gradient_buffer, candidate_gradient), candidate_energy)
                    end
                    weight = _julia_store!(nothing, LogExpFunctions.logaddexp(weight, half_weight))
                end
                total = (total_buffer .= total .+ half_sum)
                if forward
                    inner = (inner_buffer .= total .- (left_momentum .+ momentum) ./ 2)
                    v_a = (v_a_buffer .= inverse_mass .* left_momentum)
                    velocity = (velocity_buffer .= inverse_mass .* momentum)
                    turns_76_result = (dot(v_a, inner) <= 0) | (dot(velocity, inner) <= 0)
                    far_turn = turns_76_result
                    (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, position), _julia_store!(right_momentum_buffer, momentum), logdensity, _julia_store!(right_gradient_buffer, gradient))
                else
                    inner = (inner_buffer .= total .- (right_momentum .+ momentum) ./ 2)
                    v_a = (v_a_buffer .= inverse_mass .* right_momentum)
                    velocity = (velocity_buffer .= inverse_mass .* momentum)
                    turns_78_result = (dot(v_a, inner) <= 0) | (dot(velocity, inner) <= 0)
                    far_turn = turns_78_result
                    (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_store!(left_momentum_buffer, momentum), logdensity, _julia_store!(left_gradient_buffer, gradient))
                end
            end
            turning = turning | far_turn
            num_doublings = num_doublings + 1
        end
        (position, logdensity, gradient, energy) = (_julia_store!(position_buffer, proposal_position), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient), proposal_energy)
        depth = num_doublings
        acceptance_rate = exp(sum_log_accept) / n_states
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, energy, momentum0, n_states, depth, num_doublings, diverged, turning, acceptance_rate, left_position, left_momentum, left_logdensity, left_gradient, right_position, right_momentum, right_logdensity, right_gradient))
    end)
