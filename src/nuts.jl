# Names for the active state, its saved endpoints and its progressive proposal.
const _NUTS_PHASE = (:position, :momentum, :logdensity, :gradient)
const _NUTS_DRAW = (_NUTS_PHASE..., :energy)
_nuts_bundle(prefix, names) = map(n -> Symbol(prefix, :_, n), names)
_nuts_call(dst, kernel, args...) = Transition(dst, kernel, args)
_nuts_inc(kernel, name) = _nuts_call(name, kernel.inc, name)

function _nuts_leapfrog(k)
    Sequence(_nuts_call(:momentum, k.kick, :momentum, :signed_step, :gradient),
        _nuts_call(:position, k.drift, :position, :signed_step, :drift_velocity),
        _nuts_call(:momentum, k.kick, :momentum, :signed_step, :gradient))
end

# Join two adjacent spans in order of visitation. Reversing a span exchanges
# the two cross checks and preserves the full-span predicate.
function _nuts_join(k, rule, a, b, sum_ab, c, d, sum_cd; prefix=false)
    call = _nuts_call
    combine = prefix ? call(:merged_sum, k.from_prefix, sum_cd, sum_ab, a) :
        call(:merged_sum, k.sum, sum_ab, sum_cd)
    full = Sequence(combine, call(:v_a, k.velocity, :inverse_mass, a),
        call(:v_d, k.velocity, :inverse_mass, d))
    if rule === :blackjax
        return Sequence(full, call(:rho, k.center, :merged_sum, a, d),
            call(:span_turn, k.turn, :v_a, :v_d, :rho))
    end
    Sequence(full, call(:span_turn, k.turn, :v_a, :v_d, :merged_sum),
        call(:rho, k.sum, sum_ab, c), call(:v_c, k.velocity, :inverse_mass, c),
        call(:cross_turn, k.turn, :v_a, :v_c, :rho),
        call(:span_turn, k.either, :span_turn, :cross_turn),
        call(:rho, k.sum, b, sum_cd), call(:v_b, k.velocity, :inverse_mass, b),
        call(:cross_turn, k.turn, :v_b, :v_d, :rho),
        call(:span_turn, k.either, :span_turn, :cross_turn))
end

# Each set bit in the number of visited leaves represents one pending binary
# subtree. Completing its right sibling consumes that checkpoint and carries
# the merged span up one level. Rows that are read were written in this doubling.
function _nuts_checkpoints(k, rule)
    bj = rule === :blackjax
    readrow(dst, store) = _nuts_call(dst, k.row, store, :level)
    writerow(store, src) = _nuts_call(store, k.put_row, store, :level, src)
    merge_one = Sequence(readrow(:saved_first, :checkpoint_first),
        readrow(:saved_sum, :checkpoint_sum),
        bj ? Sequence() : readrow(:saved_last, :checkpoint_last),
        _nuts_join(k, rule, :saved_first, :saved_last, :saved_sum,
            :span_first, :momentum, bj ? :sub_sum : :span_sum; prefix=bj),
        Publish((:span_first, :span_sum, :turning),
            (:saved_first, bj ? :saved_sum : :merged_sum, :span_turn)),
        _nuts_call(:bits, k.bisect, :bits), _nuts_inc(k, :level))
    Sequence(Publish((:span_first, :span_sum, :bits),
            (:momentum, bj ? :sub_sum : :momentum, :leaf_index)),
        SetValue(:level, 0), While(:merge_pending, merge_one),
        writerow(:checkpoint_first, :span_first), writerow(:checkpoint_sum, :span_sum),
        bj ? Sequence() : writerow(:checkpoint_last, :momentum))
end

function _nuts_observe(k)
    Sequence(_nuts_call(:leaf_positions, k.put_row, :leaf_positions, :n_states, :position),
        _nuts_call(:leaf_gradients, k.put_row, :leaf_gradients, :n_states, :gradient),
        _nuts_call(:energy_errors, k.put_entry, :energy_errors, :n_states, :energy_error))
end

function _nuts_subtree(k, rule, randomness, record)
    call = _nuts_call
    bj = rule === :blackjax
    subproposal = _nuts_bundle(:sub, _NUTS_DRAW)
    take_leaf = Publish(subproposal, _NUTS_DRAW)
    first_leaf = Sequence(take_leaf, Assign(:first_momentum, :momentum),
        Assign(:sub_weight, :energy_error), Assign(:sub_accept, :leaf_log_accept),
        bj ? Assign(:sub_sum, :momentum) : Sequence())
    later_leaf = Sequence(call(:probability, k.leaf_prob, :energy_error, :sub_weight),
        call(:take, randomness.choose_leaf, :subtree_key, :leaf_index, :probability),
        Choose(:take, take_leaf, Sequence()),
        call(:sub_weight, k.logadd, :sub_weight, :energy_error),
        call(:sub_accept, k.logadd, :sub_accept, :leaf_log_accept),
        bj ? call(:sub_sum, k.sum, :sub_sum, :momentum) : Sequence())
    checkpoints = _nuts_checkpoints(k, rule)
    body = Sequence(_nuts_leapfrog(k), _nuts_inc(k, :n_states),
        Assign(:diverged, :leaf_diverged),
        record ? Sequence(call(:leaf_weights, k.put_entry, :leaf_weights, :n_states, :zero_weight),
            _nuts_observe(k)) : Sequence(),
        Choose(:first_leaf, first_leaf, later_leaf),
        bj ? checkpoints : Choose(:diverged, Sequence(), checkpoints),
        _nuts_inc(k, :leaf_index))
    Sequence(SetValue(:leaf_index, 0), Materialize(:signed_step), While(:integrating, body))
end

function _nuts_reweight(k)
    call = _nuts_call
    body = Sequence(call(:row_weight, k.get_one, :leaf_weights, :old_row),
        call(:row_weight, k.old_weight, :row_weight, :stay_probability),
        call(:leaf_weights, k.put_one, :leaf_weights, :old_row, :row_weight),
        call(:new_row, k.offset, :old_row, :subtree_size),
        call(:row_weight, k.get_one, :energy_errors, :new_row),
        call(:row_weight, k.new_weight, :row_weight, :sub_weight, :probability),
        call(:leaf_weights, k.put_one, :leaf_weights, :new_row, :row_weight))
    Sequence(call(:stay_probability, k.stay, :log_switch),
        Repeat(:subtree_size, body; index=:old_row))
end

function _nuts_doubling_body(k, rule, r, record)
    call = _nuts_call
    bj = rule === :blackjax
    left, right = _nuts_bundle(:left, _NUTS_PHASE), _nuts_bundle(:right, _NUTS_PHASE)
    function restore(endpoint, far)
        Publish((_NUTS_PHASE..., :old_near, :old_far), (endpoint..., endpoint[2], far[2]))
    end
    accepted = Sequence(
        call((:log_switch, :probability), k.switch_prob, :sub_weight, :weight),
        call(:take, r.choose_doubling, :choice_key, :probability),
        Choose(:take, Publish(_nuts_bundle(:proposal, _NUTS_DRAW),
            _nuts_bundle(:sub, _NUTS_DRAW)), Sequence()),
        record ? _nuts_reweight(k) : Sequence(),
        call(:weight, k.logadd, :weight, :sub_weight), _nuts_inc(k, :valid_depth))
    merge = Sequence(_nuts_join(k, rule, :old_far, :old_near, :momentum_sum,
            :first_momentum, :momentum, bj ? :sub_sum : :span_sum),
        Assign(:momentum_sum, :merged_sum),
        call(:turning, k.either, :turning, :span_turn),
        Choose(:forward, Publish(right, _NUTS_PHASE), Publish(left, _NUTS_PHASE)))
    Sequence(call((:forward, :subtree_key, :choice_key), r.doubling, :tree_key, :num_doublings),
        Choose(:forward, restore(right, left), restore(left, right)),
        _nuts_subtree(k, rule, r, record),
        call(:sum_log_accept, k.logadd, :sum_log_accept, :sub_accept),
        call(:valid_subtree, k.valid, :diverged, :turning),
        Choose(:valid_subtree, Sequence(accepted, bj ? Sequence() : merge), Sequence()),
        bj ? merge : Sequence(), _nuts_inc(k, :num_doublings),
        call(:subtree_size, k.twice, :subtree_size))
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
    left, right = _nuts_bundle(:left, _NUTS_PHASE), _nuts_bundle(:right, _NUTS_PHASE)
    qs = _nuts_sources(rule, record_leaves)
    append!(qs, [
        Quantity(:eval, (:position, :control), value_and_gradient),
        Quantity(:logdensity, (:eval,), k.value), Quantity(:gradient, (:eval,), k.gradient),
        Quantity(:velocity, (:inverse_mass, :momentum), k.velocity),
        Quantity(:drift_velocity, (:inverse_mass, :momentum), k.drift_velocity),
        Quantity(:kinetic, (:momentum, :velocity), k.kinetic),
        Quantity(:energy, (:kinetic, :logdensity), k.energy),
        Quantity(:energy_error, (:energy0, :energy), k.error),
        Quantity(:leaf_log_accept, (:energy_error,), k.accept),
        Quantity(:leaf_diverged, (:energy_error, :divergence_threshold), k.divergence),
        Quantity(:signed_step, (:forward, :step_size), k.dt),
        Quantity(:expanding, (:num_doublings, :max_depth, :diverged, :turning), k.active),
        Quantity(:integrating, (:leaf_index, :subtree_size, :diverged, :turning), k.active),
        Quantity(:first_leaf, (:leaf_index,), k.first),
        Quantity(:merge_pending, (:bits, :turning), k.merge)])
    call = _nuts_call
    # The tape can be reused by the interpreter or supplied as the next entry.
    # Its initialized tail is zero. Clear the previous live prefix before the
    # counter is reset, including when this transition will make no steps.
    clear_weights = Sequence(call(:zero_weight, k.zero, :step_size),
        Repeat(:n_states, call(:leaf_weights, k.put_entry, :leaf_weights, :old_row, :zero_weight);
            index=:old_row))
    observe_initial = Sequence(call(:leaf_weights, k.put_entry, :leaf_weights, :n_states, :unit_weight),
        Assign(:energy_error, :weight), _nuts_observe(k))
    init = Sequence(call((:momentum0, :tree_key), randomness.momentum_and_tree,
            :key, :position, :inverse_mass), Assign(:momentum, :momentum0),
        Assign(:energy0, :energy), Publish(left, _NUTS_PHASE), Publish(right, _NUTS_PHASE),
        Publish(_nuts_bundle(:proposal, _NUTS_DRAW), _NUTS_DRAW),
        Assign(:momentum_sum, :momentum0),
        call(:weight, k.zero, :step_size), call(:sum_log_accept, k.neginf, :step_size),
        record_leaves ? clear_weights : Sequence(),
        SetValue(:n_states, 0), SetValue(:num_doublings, 0), SetValue(:valid_depth, 0),
        SetValue(:subtree_size, 1), SetValue(:diverged, false), SetValue(:turning, false),
        record_leaves ? Sequence(call(:unit_weight, k.one, :step_size), observe_initial) : Sequence())
    body = Sequence(init, While(:expanding, _nuts_doubling_body(k, rule, randomness, record_leaves)),
        Publish(_NUTS_DRAW, _nuts_bundle(:proposal, _NUTS_DRAW)),
        Assign(:depth, rule === :blackjax ? :num_doublings : :valid_depth),
        call(:acceptance_rate, k.rate, :sum_log_accept, :n_states))
    MethodSpec(MethodGraph(qs), body)
end
