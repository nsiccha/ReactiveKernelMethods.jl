const _NUTS_PHASE = (:position, :momentum, :logdensity, :gradient)
const _NUTS_DRAW = (_NUTS_PHASE..., :energy)
_nuts_bundle(prefix, names) = map(n -> Symbol(prefix, :_, n), names)

function _nuts_leapfrog(ctx)
    @steps ctx begin
        momentum = momentum .+ (signed_step / 2) .* gradient
        position = position .+ signed_step .* drift_velocity
        momentum = momentum .+ (signed_step / 2) .* gradient
    end
end

# Join adjacent spans [a,b] and [c,d]. DynamicHMC also checks [a,c] and
# [b,d]. BlackJAX removes half of each endpoint momentum before testing.
function _nuts_join(ctx, k, blackjax, (a, b, left_sum), (c, d, right_sum), height; prefix=false)
    @steps ctx begin
        if $prefix
            merged_sum = ($right_sum .- $left_sum) .+ $a
        else
            merged_sum = $left_sum .+ $right_sum
        end
        v_a = k.velocity(inverse_mass, $a)
        v_d = k.velocity(inverse_mass, $d)
        if $blackjax
            rho = merged_sum .- ($a .+ $d) ./ 2
            span_turn = k.turn(v_a, v_d, rho)
        else
            span_turn = k.turn(v_a, v_d, merged_sum)
            # For two singleton spans, a == b and c == d. Each cross-span
            # criterion is then exactly the full-span criterion above.
            if $height > 0
                rho = $left_sum .+ $c
                v_c = k.velocity(inverse_mass, $c)
                cross_turn = k.turn(v_a, v_c, rho)
                span_turn = span_turn | cross_turn
                rho = $b .+ $right_sum
                v_b = k.velocity(inverse_mass, $b)
                cross_turn = k.turn(v_b, v_d, rho)
                span_turn = span_turn | cross_turn
            else
                rho, v_c, v_b, cross_turn = merged_sum, v_d, v_a, span_turn
            end
        end
    end
end

# Each set bit of the number of preceding leaves represents a left sibling.
# Carry the newly completed span up the tree until it has no pending sibling.
function _nuts_checkpoints(ctx, k, blackjax)
    child_sum = blackjax ? :sub_sum : :span_sum
    @steps ctx begin
        span_first = momentum
        if $blackjax
            span_sum = sub_sum
        else
            span_sum = momentum
        end
        bits = leaf_index
        level = 0
        while merge_pending
            saved_first = checkpoint_first[level + 1, :]
            saved_sum = checkpoint_sum[level + 1, :]
            if $(!blackjax)
                saved_last = checkpoint_last[level + 1, :]
            end
            $(_nuts_join(ctx, k, blackjax, (:saved_first, :saved_last, :saved_sum),
                (:span_first, :momentum, child_sum), :level; prefix=blackjax))
            span_first, turning = saved_first, span_turn
            if $blackjax
                span_sum = saved_sum
            else
                span_sum = merged_sum
            end
            bits = div(bits, 2)
            level += 1
        end
        checkpoint_first[level + 1, :] = span_first
        checkpoint_sum[level + 1, :] = span_sum
        if $(!blackjax)
            checkpoint_last[level + 1, :] = momentum
        end
    end
end

function _nuts_observe(ctx)
    @steps ctx begin
        leaf_positions[n_states + 1, :] = position
        leaf_gradients[n_states + 1, :] = gradient
        energy_errors[n_states + 1] = energy_error
    end
end

function _nuts_subtree(ctx, k, r, blackjax, record)
    @steps ctx begin
        leaf_index = 0
        # Every leaf in this doubling uses the same signed integrator step.
        signed_step
        while integrating
            $(_nuts_leapfrog(ctx))
            n_states += 1
            diverged = leaf_diverged
            if $record
                leaf_weights[n_states + 1] = zero_weight
                $(_nuts_observe(ctx))
            end
            if first_leaf
                subtree_proposal = draw
                first_momentum = momentum
                sub_weight = energy_error
                sub_accept = leaf_log_accept
                if $blackjax
                    sub_sum = momentum
                end
            else
                probability = inv(one(sub_weight) + exp(sub_weight - energy_error))
                take = r.choose_leaf(subtree_key, leaf_index, probability)
                if take
                    subtree_proposal = draw
                end
                sub_weight = k.logaddexp(sub_weight, energy_error)
                sub_accept = k.logaddexp(sub_accept, leaf_log_accept)
                if $blackjax
                    sub_sum = sub_sum .+ momentum
                end
            end
            if $blackjax
                $(_nuts_checkpoints(ctx, k, blackjax))
            else
                if !diverged
                    $(_nuts_checkpoints(ctx, k, blackjax))
                end
            end
            leaf_index += 1
        end
    end
end

function _nuts_reweight(ctx)
    @steps ctx begin
        stay_probability = -expm1(log_switch)
        for old_row in 1:subtree_size
            row_weight = leaf_weights[old_row]
            row_weight = row_weight * stay_probability
            leaf_weights[old_row] = row_weight
            new_row = old_row + subtree_size
            row_weight = energy_errors[new_row]
            row_weight = ifelse(probability > 0, probability * exp(row_weight - sub_weight), zero(probability))
            leaf_weights[new_row] = row_weight
        end
    end
end

function _nuts_extend(ctx, k, blackjax)
    child_sum = blackjax ? :sub_sum : :span_sum
    @steps ctx begin
        $(_nuts_join(ctx, k, blackjax, (:old_far, :old_near, :momentum_sum),
            (:first_momentum, :momentum, child_sum), :num_doublings))
        momentum_sum = merged_sum
        turning = turning | span_turn
        if forward
            right = phase
        else
            left = phase
        end
    end
end

function _nuts_double(ctx, k, r, blackjax, record)
    @steps ctx begin
        forward, subtree_key, choice_key = r.doubling(tree_key, num_doublings)
        if forward
            phase, old_near, old_far = right, right_momentum, left_momentum
        else
            phase, old_near, old_far = left, left_momentum, right_momentum
        end
        $(_nuts_subtree(ctx, k, r, blackjax, record))
        sum_log_accept = k.logaddexp(sum_log_accept, sub_accept)
        valid_subtree = !diverged & !turning
        if valid_subtree
            log_switch = min(sub_weight - weight, zero(weight))
            probability = exp(log_switch)
            take = r.choose_doubling(choice_key, probability)
            if take
                proposal = subtree_proposal
            end
            if $record
                $(_nuts_reweight(ctx))
            end
            weight = k.logaddexp(weight, sub_weight)
            valid_depth += 1
            if $(!blackjax)
                $(_nuts_extend(ctx, k, blackjax))
            end
        end
        if $blackjax
            $(_nuts_extend(ctx, k, blackjax))
        end
        num_doublings += 1
        subtree_size *= 2
    end
end

"""
    reactive_nuts_method(; value_and_gradient, rule=:dynamichmc, metric=:diagonal,
                         float_type=Float64, randomness=nuts_randomness(), record_leaves=false)

Construct one fixed-metric NUTS transition. The target binding takes
`(position, control)` and returns `(logdensity, gradient)`. With cached
initial log density and gradient, it runs once per visited leaf.
Use `:blackjax` or `:dynamichmc` and `:diagonal` or `:dense`.
With recording enabled the leaf tape starts at the initial point, followed
by leapfrog evaluation order. Its valid prefix has `n_states + 1` rows.
"""
function reactive_nuts_method(; value_and_gradient, rule=:dynamichmc, metric=:diagonal,
        float_type::Type{T}=Float64, randomness=nuts_randomness(), record_leaves=false) where {T<:AbstractFloat}
    rule in (:blackjax, :dynamichmc) || throw(ArgumentError("unknown stopping rule $rule"))
    metric in (:diagonal, :dense) || throw(ArgumentError("unknown metric $metric"))
    blackjax = rule === :blackjax
    ctx = _nuts_source(T, rule, metric, record_leaves)
    k = _nuts_kernels(T, metric, rule)

    body = @steps ctx begin
        @derived begin
            eval = $value_and_gradient(position, control)
            logdensity = eval[1]
            gradient = eval[2]
            velocity = k.velocity(inverse_mass, momentum)
            drift_velocity = k.drift_velocity(inverse_mass, momentum)
            kinetic = dot(velocity, momentum) / 2
            energy = kinetic - logdensity
            energy_error = k.energy_error(energy0, energy)
            leaf_log_accept = min(energy_error, zero(energy_error))
            leaf_diverged = energy_error < -divergence_threshold
            signed_step = ifelse(forward, step_size, -step_size)
            expanding = (num_doublings < max_depth) & !diverged & !turning
            integrating = (leaf_index < subtree_size) & !diverged & !turning
            first_leaf = leaf_index == 0
            merge_pending = isodd(bits) & !turning
        end

        momentum0, tree_key = randomness.momentum_and_tree(key, position, inverse_mass)
        momentum = momentum0
        energy0 = energy
        left = phase
        right = phase
        proposal = draw
        momentum_sum = momentum0
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        if $record_leaves
            # A reused tape can contain a longer trajectory from a previous step.
            zero_weight = zero(step_size)
            for old_row in 1:n_states
                leaf_weights[old_row + 1] = zero_weight
            end
        end
        n_states = 0
        num_doublings = 0
        valid_depth = 0
        subtree_size = 1
        diverged = false
        turning = false
        if $record_leaves
            unit_weight = one(step_size)
            leaf_weights[n_states + 1] = unit_weight
            energy_error = weight
            $(_nuts_observe(ctx))
        end
        while expanding
            $(_nuts_double(ctx, k, randomness, blackjax, record_leaves))
        end
        draw = proposal
        if $blackjax
            depth = num_doublings
        else
            depth = valid_depth
        end
        acceptance_rate = exp(sum_log_accept) / n_states
    end
    MethodSpec(method_graph(ctx), body)
end
