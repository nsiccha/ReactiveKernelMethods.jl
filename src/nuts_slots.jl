# The tree text that NUTS shipped with before it was written as a loop over
# leaves (src/nuts.jl), with the hand-written lists of its workspace. The
# segment, the single-leaf entry, the step-size searches and the warm-up
# methods still build on it. It goes when they have moved.
# The phase point of NUTS and warm-up, which name its slots one by one.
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

const _NUTS_PHASE = keys(_phasepoint_fields())
const _NUTS_DRAW = (_NUTS_PHASE..., :energy)
_nuts_bundle(prefix, names) = map(n -> Symbol(prefix, :_, n), names)

# The public replay ABI stores phase points in parallel arrays and checkpoint
# vectors as matrix rows. The algorithm addresses their mathematical fields.
function _nuts_fields(rule)
    sample(prefix) = NamedTuple{_NUTS_DRAW}(_nuts_bundle(prefix, _NUTS_DRAW))
    point = (; _phasepoint_fields()..., energy=:energy, drift_velocity=:drift_velocity)
    subtotal = rule === :blackjax ? :sub_sum : :span_sum
    (; point, left=_phasepoint_fields(:left), right=_phasepoint_fields(:right), proposal=sample(:proposal),
       subtree=(; first=:first_momentum, last=:momentum, total=subtotal,
           proposal=sample(:sub), log_weight=:sub_weight, log_accept=:sub_accept),
       trajectory=(; first=:old_far, last=:old_near, total=:momentum_sum),
       span=(; first=:span_first, last=:momentum, total=subtotal),
       saved=(; first=:saved_first, last=:saved_last, total=:saved_sum),
       trees=(; first=:checkpoint_first, last=:checkpoint_last, total=:checkpoint_sum),
       leaves=(; position=:leaf_positions, gradient=:leaf_gradients, weight=:leaf_weights,
                energy_error=:energy_errors))
end

const _NUTS_VECTOR_SLOTS = (:position, :momentum0, :momentum, :momentum_sum,
    :first_momentum, :span_first, :span_sum, :saved_first, :saved_sum,
    :merged_sum, :rho, :v_a, :v_d, :old_far, :old_near)
const _NUTS_SCALAR_SLOTS = (:step_size, :divergence_threshold, :energy0, :weight,
    :sum_log_accept, :sub_weight, :sub_accept, :probability, :log_switch, :acceptance_rate)
const _NUTS_COUNT_SLOTS = (:max_depth, :depth, :num_doublings, :valid_depth,
    :n_states, :subtree_size, :leaf_index, :level, :bits)
const _NUTS_FLAG_SLOTS = (:forward, :diverged, :turning, :span_turn, :take, :valid_subtree)
const _NUTS_KEYS = (:key, :tree_key, :subtree_key, :choice_key)

# The tree, phase point and searches name the metric `inverse_mass`. The
# low-rank metric's value is the derived `(inverse_mass, metric_directions,
# metric_variances)`, so they read that instead; the entry keeps the diagonal
# `inverse_mass` as the diagonal metric takes it.
_nuts_groups(rule, metric) = metric === :lowrank ?
    (; _nuts_fields(rule)..., inverse_mass=_LOWRANK_METRIC) : _nuts_fields(rule)

function _nuts_sources(rule, record, metric=:diagonal)
    names = Symbol[:control, _nuts_metric_entry(metric)..., _NUTS_KEYS..., _NUTS_VECTOR_SLOTS...,
        _NUTS_SCALAR_SLOTS..., _NUTS_COUNT_SLOTS..., _NUTS_FLAG_SLOTS...,
        :checkpoint_first, :checkpoint_sum]
    for (prefix, fields) in ((:left, _NUTS_PHASE), (:right, _NUTS_PHASE),
            (:proposal, _NUTS_DRAW), (:sub, _NUTS_DRAW))
        append!(names, _nuts_bundle(prefix, fields))
    end
    if rule === :blackjax
        push!(names, :sub_sum)
    else
        append!(names, (:checkpoint_last, :saved_last, :v_c, :v_b, :cross_turn))
    end
    record && append!(names, (_NUTS_TAPES..., :unit_weight, :zero_weight, :stay_probability, :row_weight, :old_row, :new_row))
    Quantity.(names)
end

function _nuts_source(::Type{T}, rule, metric, record) where {T}
    V, M = Vector{T}, Matrix{T}
    types = _nuts_workspace_defaults(record; scalar=T, count=Int, flag=Bool,
        vector=V, checkpoint=M, tape_matrix=M, tape_vector=V)
    merge!(types, pairs((; control=Any, key=Any, tree_key=Any, subtree_key=Any, choice_key=Any,
        inverse_mass=metric === :dense ? M : V,
        logdensity=T, gradient=V, eval=Tuple{T,V})))
    source = MethodSource(types; quantities=_nuts_sources(rule, record, metric))
    if metric === :lowrank
        K = _nuts_metric_type(T, metric)
        merge!(source.types, pairs((; metric_directions=M, metric_variances=V, _LOWRANK_METRIC => K)))
        entry = _nuts_metric_entry(metric)
        _source_recipe(source, true, _LOWRANK_METRIC, PureKernel(_nuts_lowrank_metric; have=entry, want=:metric), entry)
    end
    source
end

_nuts_workspace_defaults(graph::MethodGraph; kwargs...) =
    _nuts_workspace_defaults(haskey(graph.index, :leaf_weights); kwargs...)

function _nuts_workspace_defaults(record::Bool; scalar, count, flag, vector, checkpoint, tape_matrix, tape_vector)
    values = Dict{Symbol,Any}()
    function put(names, prototype)
        for name in names
            values[name] = prototype
        end
    end
    put((_NUTS_VECTOR_SLOTS..., :sub_sum, :saved_last, :v_c, :v_b, :velocity, :drift_velocity), vector)
    put((_NUTS_SCALAR_SLOTS..., :kinetic, :energy, :energy_error, :leaf_log_accept,
        :signed_step, :unit_weight), scalar)
    put(_NUTS_COUNT_SLOTS, count)
    put((_NUTS_FLAG_SLOTS..., :cross_turn, :leaf_diverged, :expanding,
        :integrating, :first_leaf, :merge_pending), flag)
    put((:checkpoint_first, :checkpoint_sum, :checkpoint_last), checkpoint)
    for prefix in (:left, :right, :proposal, :sub)
        put(_nuts_bundle(prefix, (:position, :momentum, :gradient)), vector)
        put(_nuts_bundle(prefix, (:logdensity, :energy)), scalar)
    end
    if record
        put((:old_row,:new_row), count)
        put((:zero_weight,:stay_probability,:row_weight), scalar)
        put((:leaf_positions, :leaf_gradients), tape_matrix)
        put((:energy_errors, :leaf_weights), tape_vector)
    end
    values
end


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
