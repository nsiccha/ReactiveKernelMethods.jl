((ws, out, oracle, args)->begin
        ws.validate(ws, out, args)
        local eval, drift_velocity, energy_error, leaf_log_accept, leaf_diverged, signed_step, expanding, integrating, first_leaf, merge_pending
        local momentum0_buffer = ws.banks.momentum0_buffer
        local momentum_buffer = ws.banks.momentum_buffer
        local inverse_mass_buffer = ws.banks.inverse_mass_buffer
        local velocity_buffer = ws.banks.velocity_buffer
        local left_position_buffer = ws.banks.left_position_buffer
        local left_momentum_buffer = ws.banks.left_momentum_buffer
        local left_gradient_buffer = ws.banks.left_gradient_buffer
        local right_position_buffer = ws.banks.right_position_buffer
        local right_momentum_buffer = ws.banks.right_momentum_buffer
        local right_gradient_buffer = ws.banks.right_gradient_buffer
        local proposal_position_buffer = ws.banks.proposal_position_buffer
        local proposal_momentum_buffer = ws.banks.proposal_momentum_buffer
        local proposal_gradient_buffer = ws.banks.proposal_gradient_buffer
        local momentum_sum_buffer = ws.banks.momentum_sum_buffer
        local position_buffer = ws.banks.position_buffer
        local gradient_buffer = ws.banks.gradient_buffer
        local old_near_buffer = ws.banks.old_near_buffer
        local old_far_buffer = ws.banks.old_far_buffer
        local drift_velocity_buffer = ws.banks.drift_velocity_buffer
        local eval_buffer = ws.banks.eval_buffer
        local sub_position_buffer = ws.banks.sub_position_buffer
        local sub_momentum_buffer = ws.banks.sub_momentum_buffer
        local sub_gradient_buffer = ws.banks.sub_gradient_buffer
        local first_momentum_buffer = ws.banks.first_momentum_buffer
        local sub_sum_buffer = ws.banks.sub_sum_buffer
        local span_first_buffer = ws.banks.span_first_buffer
        local span_sum_buffer = ws.banks.span_sum_buffer
        local saved_first_buffer = ws.banks.saved_first_buffer
        local saved_sum_buffer = ws.banks.saved_sum_buffer
        local merged_sum_buffer = ws.banks.merged_sum_buffer
        local v_a_buffer = ws.banks.v_a_buffer
        local v_d_buffer = ws.banks.v_d_buffer
        local rho_buffer = ws.banks.rho_buffer
        local checkpoint_first_buffer = ws.banks.checkpoint_first_buffer
        local checkpoint_sum_buffer = ws.banks.checkpoint_sum_buffer
        control = args[1]
        inverse_mass = _julia_argument!(inverse_mass_buffer, args[2])
        key = args[3]
        tree_key = args[4]
        subtree_key = args[5]
        choice_key = args[6]
        position = _julia_argument!(position_buffer, args[7])
        momentum0 = args[8]
        momentum = _julia_argument!(momentum_buffer, args[9])
        momentum_sum = _julia_argument!(momentum_sum_buffer, args[10])
        first_momentum = args[11]
        span_first = args[12]
        span_sum = args[13]
        saved_first = _julia_argument!(saved_first_buffer, args[14])
        saved_sum = _julia_argument!(saved_sum_buffer, args[15])
        merged_sum = _julia_argument!(merged_sum_buffer, args[16])
        rho = _julia_argument!(rho_buffer, args[17])
        v_a = _julia_argument!(v_a_buffer, args[18])
        v_d = _julia_argument!(v_d_buffer, args[19])
        old_far = _julia_argument!(old_far_buffer, args[20])
        old_near = args[21]
        step_size = args[22]
        divergence_threshold = args[23]
        energy0 = args[24]
        weight = args[25]
        sum_log_accept = args[26]
        sub_weight = args[27]
        sub_accept = args[28]
        probability = args[29]
        log_switch = args[30]
        acceptance_rate = args[31]
        max_depth = args[32]
        depth = args[33]
        num_doublings = args[34]
        valid_depth = args[35]
        n_states = args[36]
        subtree_size = args[37]
        leaf_index = args[38]
        level = args[39]
        bits = args[40]
        forward = args[41]
        diverged = args[42]
        turning = args[43]
        span_turn = args[44]
        take = args[45]
        valid_subtree = args[46]
        checkpoint_first = args[47]
        checkpoint_sum = args[48]
        left_position = args[49]
        left_momentum = args[50]
        left_logdensity = args[51]
        left_gradient = args[52]
        right_position = args[53]
        right_momentum = args[54]
        right_logdensity = args[55]
        right_gradient = args[56]
        proposal_position = args[57]
        proposal_momentum = args[58]
        proposal_logdensity = args[59]
        proposal_gradient = args[60]
        proposal_energy = args[61]
        sub_position = args[62]
        sub_momentum = args[63]
        sub_logdensity = args[64]
        sub_gradient = args[65]
        sub_energy = args[66]
        sub_sum = _julia_argument!(sub_sum_buffer, args[67])
        logdensity = args[68]
        gradient = _julia_argument!(gradient_buffer, args[69])
        (momentum0, tree_key) = _julia_results!((momentum0_buffer, nothing), ws.kernels.momentum_and_tree((momentum0_buffer, nothing), key, position, inverse_mass))
        momentum = _julia_store!(momentum_buffer, momentum0)
        velocity = (velocity_buffer .= inverse_mass .* momentum)
        kinetic = dot(velocity, momentum) / 2
        energy = kinetic - logdensity
        energy0 = energy
        (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_store!(left_momentum_buffer, momentum), logdensity, _julia_store!(left_gradient_buffer, gradient))
        (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, position), _julia_store!(right_momentum_buffer, momentum), logdensity, _julia_store!(right_gradient_buffer, gradient))
        (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, position), _julia_store!(proposal_momentum_buffer, momentum), logdensity, _julia_store!(proposal_gradient_buffer, gradient), energy)
        momentum_sum = _julia_store!(momentum_sum_buffer, momentum0)
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        n_states = 0
        num_doublings = 0
        valid_depth = 0
        subtree_size = 1
        diverged = false
        turning = false
        while true
            expanding = ((num_doublings < max_depth) & !diverged) & !turning
            expanding || break
            (forward, subtree_key, choice_key) = _julia_results!((nothing, nothing, nothing), ws.kernels.doubling(tree_key, num_doublings))
            if forward
                (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, right_position), _julia_store!(momentum_buffer, right_momentum), right_logdensity, _julia_store!(gradient_buffer, right_gradient))
                (old_near, old_far) = (_julia_store!(old_near_buffer, right_momentum), _julia_store!(old_far_buffer, left_momentum))
            else
                (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, left_position), _julia_store!(momentum_buffer, left_momentum), left_logdensity, _julia_store!(gradient_buffer, left_gradient))
                (old_near, old_far) = (_julia_store!(old_near_buffer, left_momentum), _julia_store!(old_far_buffer, right_momentum))
            end
            signed_step = ifelse(forward, step_size, -step_size)
            leaf_index = 0
            while true
                integrating = ((leaf_index < subtree_size) & !diverged) & !turning
                integrating || break
                momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
                position = (position_buffer .= position .+ signed_step .* drift_velocity)
                eval = _julia_store!(eval_buffer, (_oracle_value!(oracle, ws.oracle_frames[1], eval_buffer[2], position, control)::Float64, eval_buffer[2]))
                gradient = _julia_store!(gradient_buffer, ws.kernels.compute_gradient(eval))
                momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                n_states = n_states + 1
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                kinetic = dot(velocity, momentum) / 2
                logdensity = _julia_store!(nothing, ws.kernels.compute_logdensity(eval))
                energy = kinetic - logdensity
                energy_error = _julia_store!(nothing, ws.kernels.compute_energy_error(energy0, energy))
                leaf_diverged = energy_error < -divergence_threshold
                diverged = leaf_diverged
                first_leaf = leaf_index == 0
                if first_leaf
                    (sub_position, sub_momentum, sub_logdensity, sub_gradient, sub_energy) = (_julia_store!(sub_position_buffer, position), _julia_store!(sub_momentum_buffer, momentum), logdensity, _julia_store!(sub_gradient_buffer, gradient), energy)
                    first_momentum = _julia_store!(first_momentum_buffer, momentum)
                    sub_weight = energy_error
                    leaf_log_accept = min(energy_error, zero(energy_error))
                    sub_accept = leaf_log_accept
                    sub_sum = _julia_store!(sub_sum_buffer, momentum)
                else
                    probability = _julia_store!(nothing, ws.kernels.compute_probability(sub_weight, energy_error))
                    take = _julia_store!(nothing, ws.kernels.choose_leaf(subtree_key, leaf_index, probability))
                    if take
                        (sub_position, sub_momentum, sub_logdensity, sub_gradient, sub_energy) = (_julia_store!(sub_position_buffer, position), _julia_store!(sub_momentum_buffer, momentum), logdensity, _julia_store!(sub_gradient_buffer, gradient), energy)
                    end
                    sub_weight = _julia_store!(nothing, ws.kernels.compute_sub_weight(sub_weight, energy_error))
                    leaf_log_accept = min(energy_error, zero(energy_error))
                    sub_accept = _julia_store!(nothing, ws.kernels.compute_sub_accept(sub_accept, leaf_log_accept))
                    sub_sum = (sub_sum_buffer .= sub_sum .+ momentum)
                end
                span_first = _julia_store!(span_first_buffer, momentum)
                span_sum = _julia_store!(span_sum_buffer, sub_sum)
                bits = leaf_index
                level = 0
                while true
                    merge_pending = isodd(bits) & !turning
                    merge_pending || break
                    saved_first = _julia_store!(saved_first_buffer, ws.kernels.compute_saved_first(checkpoint_first, level))
                    saved_sum = _julia_store!(saved_sum_buffer, ws.kernels.compute_saved_sum(checkpoint_sum, level))
                    merged_sum = (merged_sum_buffer .= (sub_sum .- saved_sum) .+ saved_first)
                    v_a = (v_a_buffer .= inverse_mass .* saved_first)
                    v_d = (v_d_buffer .= inverse_mass .* momentum)
                    rho = (rho_buffer .= merged_sum .- (saved_first .+ momentum) ./ 2)
                    span_turn = (dot(v_a, rho) <= 0) | (dot(v_d, rho) <= 0)
                    (span_first, turning) = (_julia_store!(span_first_buffer, saved_first), span_turn)
                    span_sum = _julia_store!(span_sum_buffer, saved_sum)
                    bits = div(bits, 2)
                    level = level + 1
                end
                checkpoint_first = _julia_store!(checkpoint_first_buffer, begin
                            ws.kernels.compute_checkpoint_first(checkpoint_first_buffer, checkpoint_first, level, span_first)
                            checkpoint_first_buffer
                        end)
                checkpoint_sum = _julia_store!(checkpoint_sum_buffer, begin
                            ws.kernels.compute_checkpoint_sum(checkpoint_sum_buffer, checkpoint_sum, level, span_sum)
                            checkpoint_sum_buffer
                        end)
                leaf_index = leaf_index + 1
            end
            sum_log_accept = _julia_store!(nothing, ws.kernels.compute_sum_log_accept(sum_log_accept, sub_accept))
            valid_subtree = !diverged & !turning
            if valid_subtree
                log_switch = min(sub_weight - weight, zero(weight))
                probability = exp(log_switch)
                take = _julia_store!(nothing, ws.kernels.choose_doubling(choice_key, probability))
                if take
                    (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, sub_position), _julia_store!(proposal_momentum_buffer, sub_momentum), sub_logdensity, _julia_store!(proposal_gradient_buffer, sub_gradient), sub_energy)
                end
                weight = _julia_store!(nothing, ws.kernels.compute_weight(weight, sub_weight))
                valid_depth = valid_depth + 1
            end
            merged_sum = (merged_sum_buffer .= momentum_sum .+ sub_sum)
            v_a = (v_a_buffer .= inverse_mass .* old_far)
            v_d = (v_d_buffer .= inverse_mass .* momentum)
            rho = (rho_buffer .= merged_sum .- (old_far .+ momentum) ./ 2)
            span_turn = (dot(v_a, rho) <= 0) | (dot(v_d, rho) <= 0)
            momentum_sum = _julia_store!(momentum_sum_buffer, merged_sum)
            turning = turning | span_turn
            if forward
                (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, position), _julia_store!(right_momentum_buffer, momentum), logdensity, _julia_store!(right_gradient_buffer, gradient))
            else
                (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_store!(left_momentum_buffer, momentum), logdensity, _julia_store!(left_gradient_buffer, gradient))
            end
            num_doublings = num_doublings + 1
            subtree_size = subtree_size * 2
        end
        (position, momentum, logdensity, gradient, energy) = (_julia_store!(position_buffer, proposal_position), _julia_store!(momentum_buffer, proposal_momentum), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient), proposal_energy)
        depth = num_doublings
        acceptance_rate = exp(sum_log_accept) / n_states
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, energy, momentum0, n_states, depth, num_doublings, diverged, turning, acceptance_rate, left_position, left_momentum, left_logdensity, left_gradient, right_position, right_momentum, right_logdensity, right_gradient))
    end)
