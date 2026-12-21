# Reactive formulations of the DynamicHMC and BlackJAX rules. These kernels
# change their representation and execution; see THIRD_PARTY_NOTICES.md.
# A doubling grows a subtree from one endpoint and merges its weighted proposal
# into the trajectory. All endpoint updates use the same phase-point integrator.
@kernel _nuts_tree(point, left, right, proposal, subtree, trajectory, saved, span,
                   trees, leaves, key, control, inverse_mass, step_size, max_depth,
                   divergence_threshold) = begin
    kinetic = dot(velocity, point.momentum) / 2
    energy = kinetic - logdensity
    energy_error = hamiltonian_difference(energy0, energy)
    leaf_log_accept = min(energy_error, zero(energy_error))
    leaf_diverged = energy_error < -divergence_threshold
    signed_step = ifelse(forward, step_size, -step_size)
    expanding = (num_doublings < max_depth) & !diverged & !turning
    integrating = (leaf_index < subtree_size) & !diverged & !turning
    first_leaf = leaf_index == 0
    merge_pending = isodd(bits) & !turning

    # At a join of [a,b] and [c,d], BlackJAX removes half of the endpoint
    # momenta. DynamicHMC additionally checks [a,c] and [b,d].
    check_turn!(before, after, height) = begin
        v_a = kinetic_velocity(inverse_mass, before.first)
        v_d = kinetic_velocity(inverse_mass, after.last)
        if blackjax
            rho = merged_sum .- (before.first .+ after.last) ./ 2
            span_turn = uturn(v_a, v_d, rho)
        else
            span_turn = uturn(v_a, v_d, merged_sum)
            if height > 0
                rho = before.total .+ after.first
                v_c = kinetic_velocity(inverse_mass, after.first)
                cross_turn = uturn(v_a, v_c, rho)
                span_turn = span_turn | cross_turn
                rho = before.last .+ after.total
                v_b = kinetic_velocity(inverse_mass, before.last)
                cross_turn = uturn(v_b, v_d, rho)
                span_turn = span_turn | cross_turn
            end
        end
    end

    # Each set bit in the number of preceding leaves denotes a completed
    # left sibling. Carry this leaf upward until it has no pending sibling.
    finish_leaf!() = begin
        span.first = point.momentum
        if blackjax
            span_sum = subtree.total
        else
            span_sum = point.momentum
        end
        bits = leaf_index
        level = 0
        while merge_pending
            saved.first = trees[level + 1].first
            saved.total = trees[level + 1].total
            if blackjax
                merged_sum = (subtree.total .- saved.total) .+ saved.first
            else
                saved.last = trees[level + 1].last
                merged_sum = saved.total .+ span_sum
            end
            check_turn!(saved, span, level)
            span.first, turning = saved.first, span_turn
            if blackjax
                span_sum = saved.total
            else
                span_sum = merged_sum
            end
            bits = div(bits, 2)
            level += 1
        end
        trees[level + 1].first = span.first
        trees[level + 1].total = span_sum
        if !blackjax
            trees[level + 1].last = point.momentum
        end
    end

    observe!() = begin
        leaves[n_states + 1].position = point.position
        leaves[n_states + 1].gradient = point.gradient
        leaves[n_states + 1].energy_error = energy_error
    end

    # One leapfrog step of the current subtree and its proposal and turn bookkeeping.
    leaf!() = begin
        _leapfrog!(point; step_size=signed_step)
        n_states += 1
        diverged = leaf_diverged
        if record
            leaves[n_states + 1].weight = zero_weight
            observe!()
        end
        if observe
            observe_leaf!()
        end
        if first_leaf
            copy!!(subtree.proposal, point)
            subtree.first = point.momentum
            subtree.log_weight = energy_error
            subtree.log_accept = leaf_log_accept
            if blackjax
                subtree.total = point.momentum
            end
        else
            probability = inv(one(subtree.log_weight) + exp(subtree.log_weight - energy_error))
            take = choose_leaf(subtree_key, leaf_index, probability)
            if take
                copy!!(subtree.proposal, point)
            end
            subtree.log_weight = logaddexp(subtree.log_weight, energy_error)
            subtree.log_accept = logaddexp(subtree.log_accept, leaf_log_accept)
            if blackjax
                subtree.total = subtree.total .+ point.momentum
            end
        end
        if blackjax
            finish_leaf!()
        else
            if !diverged
                finish_leaf!()
            end
        end
        leaf_index += 1
    end

    grow_subtree!() = begin
        while integrating
            leaf!()
        end
    end

    reweight_leaves!() = begin
        stay_probability = -expm1(log_switch)
        for old_row in 1:subtree_size
            row_weight = leaves[old_row].weight
            row_weight = row_weight * stay_probability
            leaves[old_row].weight = row_weight
            new_row = old_row + subtree_size
            row_weight = leaves[new_row].energy_error
            row_weight = ifelse(probability > 0, probability * exp(row_weight - subtree.log_weight),
                                zero(probability))
            leaves[new_row].weight = row_weight
        end
    end

    extend_trajectory!() = begin
        merged_sum = trajectory.total .+ subtree.total
        check_turn!(trajectory, subtree, num_doublings)
        trajectory.total = merged_sum
        turning = turning | span_turn
        if forward
            copy!!(right, point)
        else
            copy!!(left, point)
        end
    end

    begin_doubling!() = begin
        forward, subtree_key, choice_key = doubling(tree_key, num_doublings)
        if forward
            copy!!(point, right)
            trajectory.last, trajectory.first = right.momentum, left.momentum
        else
            copy!!(point, left)
            trajectory.last, trajectory.first = left.momentum, right.momentum
        end
        # Every leaf of this subtree steps by the same signed step size.
        signed_step
        leaf_index = 0
    end

    finish_doubling!() = begin
        sum_log_accept = logaddexp(sum_log_accept, subtree.log_accept)
        valid_subtree = !diverged & !turning
        if valid_subtree
            log_switch = min(subtree.log_weight - weight, zero(weight))
            probability = exp(log_switch)
            take = choose_doubling(choice_key, probability)
            if take
                copy!!(proposal, subtree.proposal)
            end
            if record
                reweight_leaves!()
            end
            weight = logaddexp(weight, subtree.log_weight)
            valid_depth += 1
            if !blackjax
                extend_trajectory!()
            end
        end
        if blackjax
            extend_trajectory!()
        end
        num_doublings += 1
        subtree_size *= 2
    end

    double!() = begin
        begin_doubling!()
        grow_subtree!()
        finish_doubling!()
    end

    begin_transition!() = begin
        momentum0, tree_key = momentum_and_tree(key, point.position, inverse_mass)
        seed_tree!()
    end

    seed_tree!() = begin
        point.momentum = momentum0
        energy0 = point.energy
        copy!!(left, point)
        copy!!(right, point)
        copy!!(proposal, point)
        trajectory.total = momentum0
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        if record
            zero_weight = zero(step_size)
            for old_row in 1:n_states
                leaves[old_row + 1].weight = zero_weight
            end
        end
        n_states = 0
        num_doublings = 0
        valid_depth = 0
        subtree_size = 1
        diverged = false
        turning = false
        if record
            unit_weight = one(step_size)
            leaves[n_states + 1].weight = unit_weight
            energy_error = weight
            observe!()
        end
        if observe
            observe_initial!()
        end
    end

    end_transition!() = begin
        copy!!(point, proposal)
        if blackjax
            depth = num_doublings
        else
            depth = valid_depth
        end
        acceptance_rate = exp(sum_log_accept) / n_states
    end

    step!() = begin
        begin_transition!()
        while expanding
            double!()
        end
        end_transition!()
    end

    # The same transition one leapfrog step at a time, for lanes that each
    # follow their own tree: after `begin_transition!()` and `begin_doubling!()`,
    # each call takes one step; `in_transition` turns false when the tree ends.
    nuts_advance!() = begin
        leaf!()
        if !integrating
            finish_doubling!()
            if expanding
                begin_doubling!()
            else
                end_transition!()
                in_transition = false
            end
        end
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
    k = _nuts_kernels(T, metric, rule)
    source = _nuts_source(T, rule, metric, record_leaves)
    bindings = (; target=value_and_gradient, kinetic_velocity=k.velocity,
        drift=k.drift_velocity, hamiltonian_difference=k.energy_error,
        uturn=k.turn, k.logaddexp, randomness...)
    kernel_method(source, (_euclidean_phasepoint, _nuts_tree), :step!; bindings,
        constants=(; blackjax=rule === :blackjax, record=record_leaves, observe=false),
        groups=_nuts_fields(rule))
end
