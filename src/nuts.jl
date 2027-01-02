# The No-U-Turn sampler of Hoffman & Gelman with Betancourt's multinomial
# proposal, written without recursion, as NumPyro and BlackJAX run it: one
# leapfrog step at a time.
#
# A trajectory doubles until it turns back on itself. Doubling number k adds a
# new half of 2^k states at one end. The half is a binary tree over its states
# in the order of integration: a subtree of 2^j states is two neighbouring
# subtrees of 2^(j-1), joined. `extend!` adds one state and joins every pair of
# subtrees that the state completes, so one subtree waits per height:
# `pending[j + 1]` is the one of 2^j states.
#
# `nuts` stops as DynamicHMC does and `blackjax_nuts` as BlackJAX does, and each
# gives that implementation's draws from the same random numbers. These kernels
# change the representation and the execution of both; see THIRD_PARTY_NOTICES.md.
# With `zero_turns`, `nuts` stops as Stan does: its three tests of a join also
# count a dot product of exactly zero.

# What the two rules below have in common: the loop over doublings, the choice
# of the draw and the tape. A rule adds what it keeps of a trajectory and when
# that turns: `seed_tree!`, `extend!`, `finish_doubling!` and `end_transition!`.
# A builder gives all four at entry. A state that holds the tree may leave the threshold out (`nuts_tree`).
@kernel nuts_trajectory(z, step_size, max_depth, divergence_threshold = oftype(step_size, 1000)) = begin
    expanding = (num_doublings < max_depth) & !diverged & !turning

    step!() = begin
        begin_transition!()
        while expanding
            begin_doubling!()
            for leaf in 0:(half_size - 1)
                extend!(leaf)
                (diverged | turning) && break
            end
            finish_doubling!()
        end
        end_transition!()
    end

    # The body of that loop, one leapfrog step per call, for lanes that each
    # follow their own tree: after `begin_transition!()` and `begin_doubling!()`,
    # each call adds one state, and `in_transition` turns false when the
    # trajectory ends.
    nuts_advance!() = begin
        extend!(leaf)
        leaf += 1
        if (leaf == half_size) | diverged | turning
            finish_doubling!()
            if expanding
                begin_doubling!()
            else
                end_transition!()
                in_transition = false
            end
        end
    end

    begin_transition!() = begin
        refresh!()
        seed_tree!()
    end

    # A trajectory of one state: both ends, the draw and the new half's draw are z.
    #
    # A caller can start a chain, or move it, to where the log density is NaN or Inf. Measured from the energy
    # there, no other state would ever have weight, and the chain would stay for good. It counts as a state of
    # density zero, as one at -Inf does: the first state with a density takes the draw.
    seed_ends!() = begin
        momentum0 = z.momentum
        without_density = isnan(z.energy) | (z.logdensity == oftype(z.logdensity, Inf))
        energy0 = ifelse(without_density, oftype(z.energy, Inf), z.energy)
        left = (; z.position, z.momentum, z.logdensity, z.gradient)
        right = copy(left)
        proposal = (; z.position, z.momentum, z.logdensity, z.gradient, z.energy)
        candidate = copy(proposal)
    end

    # The weight of that one state, the acceptance of no proposal yet, and a tape
    # without the shares of the transition before: `n_states` is still that
    # transition's count here, and the rule sets it to zero next.
    seed_weights!() = begin
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        # The two sums of a half. The first state of every half sets both (`propose_first!`), so nothing reads
        # these two values. They are assigned here so that a transition does not take the two at entry:
        # the schedule cannot show that the loop over a half's states writes them before they are read.
        half_weight = zero(step_size)
        half_accept = zero(step_size)
        if record
            zero_weight = zero(step_size)
            for old_row in 1:n_states
                leaf_weights[old_row + 1] = zero_weight
            end
        end
    end

    # That state's row of the tape, and its observation. `n_states` is zero.
    record_seed!() = begin
        if record
            leaf_weights[n_states + 1] = one(step_size)
            energy_error = weight
            record_state!()
        end
        if observe
            observe_initial!(; z=point)
        end
    end

    # The new half starts at one end of the trajectory and doubles its length.
    begin_doubling!() = begin
        half_size = 1 << num_doublings          # 2^num_doublings, which would check the sign of its exponent
        forward, subtree_key, choice_key = doubling(tree_key, num_doublings)
        signed_step = ifelse(forward, step_size, -step_size)
        if forward
            copy!(z, right)
        else
            copy!(z, left)
        end
        leaf = 0
    end

    # What the state z counts for: its energy error, its share of the
    # acceptance rate, whether it diverged, and its row of the tape.
    #
    # A state that the target cannot evaluate has no weight. DynamicHMC reads
    # every log density that is not finite as -Inf, also one of +Inf. BlackJAX
    # reads only NaN so, and gives a state at +Inf all the weight: a chain that
    # takes it never moves again. Here both rules do as DynamicHMC does.
    weigh_state!() = begin
        energy_error = energy0 - z.energy
        unusable = isnan(energy_error) | (z.logdensity == oftype(z.logdensity, Inf))
        energy_error = ifelse(unusable, oftype(energy_error, -Inf), energy_error)
        log_accept = min(energy_error, zero(energy_error))
        diverged = energy_error < -divergence_threshold
        if record
            leaf_weights[n_states + 1] = zero_weight
            record_state!()
        end
        if observe
            observe_leaf!(; z=point, energy_error, index=n_states)
        end
    end

    # The half proposes each of its states with probability proportional to
    # exp(-energy). It holds one of them, at first its first state.
    propose_first!() = begin
        copy!(candidate, z)
        half_weight = energy_error
        half_accept = log_accept
    end

    # A later state z takes the place of the one that the half holds, with z's
    # share of the weight so far. The choice is made at every state, not once
    # per joined pair: that keeps the draws that earlier versions gave for a
    # key. `leaf` counts the states of the half from zero.
    propose_next!(leaf) = begin
        probability = inv(one(half_weight) + exp(half_weight - energy_error))
        take = choose_leaf(subtree_key, leaf, probability)
        if take
            copy!(candidate, z)
        end
        half_weight = logaddexp(half_weight, energy_error)
        half_accept = logaddexp(half_accept, log_accept)
    end

    # The new half takes the draw with probability min(1, w_new / w_old).
    accept_half!() = begin
        log_switch = min(half_weight - weight, zero(weight))
        probability = exp(log_switch)
        take = choose_doubling(choice_key, probability)
        if take
            copy!(proposal, candidate)
        end
        if record
            reweight_tape!()
        end
        weight = logaddexp(weight, half_weight)
    end

    # With `record`, a tape holds every state in the order of integration, its
    # energy error and its probability of being the draw.
    record_state!() = begin
        leaf_positions[n_states + 1] = z.position
        leaf_gradients[n_states + 1] = z.gradient
        energy_errors[n_states + 1] = energy_error
    end
    # The new half takes the draw with `probability`. The states before it keep
    # their shares of the rest, and its own states share `probability` in
    # proportion to exp(-energy).
    #
    # From a start without a density the first state with one has the weight
    # Inf. It is the draw and stays it: against a later half, which has the
    # weight Inf too, `log_switch` is NaN, and no draw is below that.
    reweight_tape!() = begin
        stay_probability = ifelse(isnan(log_switch), one(log_switch), -expm1(log_switch))
        for old_row in 1:half_size
            leaf_weights[old_row] = leaf_weights[old_row] * stay_probability
            new_row = old_row + half_size
            share = ifelse(energy_errors[new_row] == half_weight, one(half_weight), exp(energy_errors[new_row] - half_weight))
            leaf_weights[new_row] = ifelse(probability > 0, probability * share, zero(probability))
        end
    end
end

# `nuts` reads of the phase point z only its position, momentum, velocity,
# gradient, energy, log density and the constant metric `z.inverse_mass`, with
# which the momentum at an end of a run gives the velocity there. The draw of a new
# momentum also depends on the metric: it is `refresh!`, which stands beside
# the phase point (`euclidean_refresh`).
@kernel nuts(z, step_size, max_depth, divergence_threshold) = begin
    # A run of consecutive states: the momenta at its two ends and their sum
    # over the run. A join also needs the velocities at the two ends, and the
    # run that grows carries them.
    #
    # A run that waits has one of two forms, fixed when the method is built
    # (`keep_velocities`). Under a dense metric, where a velocity is a product
    # with a full matrix, the run keeps its velocities: then no join computes
    # one, and a chain carries two more vectors for every height of the tree.
    # Under a diagonal or a low-rank metric the run keeps its momenta only,
    # and `moving` computes the two velocities for a join; a low-rank segment
    # can be built in the first form. These four functions are all that knows
    # the form.
    #
    # The run of the one state z, as it waits.
    span() = keep_velocities ?
        (; first=z.momentum, last=z.momentum, rho=z.momentum, v_first=z.velocity, v_last=z.velocity) :
        (; first=z.momentum, last=z.momentum, rho=z.momentum)
    # A run with its velocities as it waits, and a waiting run with its velocities.
    kept(a) = keep_velocities ? a : (; a.first, a.last, a.rho)
    moving(a) = keep_velocities ? a :
        (; a.first, a.last, a.rho, v_first=velocity_of(a.first), v_last=velocity_of(a.last))
    # A run as it waits, seen from its other end.
    reversed(a) = keep_velocities ?
        (; first=a.last, last=a.first, a.rho, v_first=a.v_last, v_last=a.v_first) :
        (; first=a.last, last=a.first, a.rho)
    velocity_of(p) = kinetic_velocity(z.inverse_mass, p)

    # Does a run whose momenta sum to rho move against the velocity u or v at
    # either end? As DynamicHMC stops, a dot product of exactly zero is no
    # turn. As Stan stops (`rule=:stan`), it is one.
    turns(u, v, rho) = begin
        if zero_turns
            return (dot(u, rho) <= 0) | (dot(v, rho) <= 0)
        else
            return (dot(u, rho) < 0) | (dot(v, rho) < 0)
        end
    end

    # Two neighbouring runs of 2^height states each as one, and whether it
    # turns: as a whole, or either run together with the nearest state of the
    # other. For two single states those three tests are one and the same, on
    # the same numbers, so the two further ones only repeat the first.
    join(a, b, height) = begin
        rho = a.rho .+ b.rho
        turned = turns(a.v_first, b.v_last, rho)
        if only_saves_work(height > 0)
            turned = turned | turns(a.v_first, b.v_first, a.rho .+ b.first) | turns(a.v_last, b.v_last, a.last .+ b.rho)
        end
        joined = (; a.first, b.last, rho, a.v_first, b.v_last)
        return joined, turned
    end

    # The next state of the new half, joined with the subtrees it completes.
    # `leaf` counts the states of the half from zero.
    extend!(leaf) = begin
        leapfrog!(z; step_size=signed_step)
        n_states += 1
        weigh_state!()
        if leaf == 0
            propose_first!()
        else
            propose_next!(leaf)
        end
        join_pending!(leaf)
    end

    # The new state as a subtree of its own, joined with every waiting subtree
    # that it completes: one join for each trailing one bit of `leaf`. All joins
    # of a state are here, so that a program for many chains can do them in one
    # pass over the waiting subtrees without a change elsewhere. The sum of the
    # momenta goes from height to height, in this order of addition.
    #
    # A diverged state joins nothing, and the trajectory ends with it. It is
    # stored all the same, where nothing reads it: a store under `if !diverged`
    # makes `jax.vmap` choose between two copies of all the waiting subtrees.
    join_pending!(leaf) = begin
        tree = (; first=z.momentum, last=z.momentum, rho=z.momentum, v_first=z.velocity, v_last=z.velocity)
        height = 0
        while isodd(leaf >> height) & !turning & !diverged
            waiting = pending[height + 1]
            tree, turning = join(moving(waiting), tree, height)
            height += 1
        end
        pending[height + 1] = kept(tree)
    end

    # A trajectory of the one state z.
    seed_tree!() = begin
        seed_ends!()
        path = span()
        pending = Vector{typeof(path)}(undef, max_depth)    # the subtree that waits at each height
        seed_weights!()
        n_states = 0
        num_doublings = 0
        num_joined = 0
        diverged = false
        turning = false
        record_seed!()
    end

    finish_doubling!() = begin
        sum_log_accept = logaddexp(sum_log_accept, half_accept)
        if !diverged & !turning
            accept_half!()
            num_joined += 1
            half = pending[num_doublings + 1]
            if forward
                joined, turning = join(moving(path), moving(half), num_doublings)
                path = kept(joined)
                copy!(right, z)
            else
                # Seen from its left end, the trajectory runs the other way.
                joined, turning = join(moving(reversed(path)), moving(half), num_doublings)
                path = reversed(joined)
                copy!(left, z)
            end
        end
        num_doublings += 1
    end

    end_transition!() = begin
        copy!(z, proposal)
        depth = num_joined
        # A mean of probabilities. Summed as logarithms it can round to more
        # than 1, and DynamicHMC limits it here.
        acceptance_rate = min(exp(sum_log_accept) / n_states, one(step_size))
    end
end

# The same sampler with the stopping rule and the arithmetic of BlackJAX, but for
# a log density of +Inf, which has no weight here (`weigh_state!`). It
# differs from `nuts` in four ways. A waiting subtree is kept as its first
# momentum and the sum of the half up to that state, so the momenta of a joined
# run are summed as a difference of two running sums. A run turns when it moves
# against the velocity at an end or across it (`<=`), tested on the sum without
# half of each end momentum, and only for the run as a whole. A state that
# diverged still joins, and a half that stopped early still extends the
# trajectory. The position moves along the gradient of the kinetic energy
# (`drift`), which is the velocity.
#
# This text keeps BlackJAX's arithmetic for the same-key comparison, so it is
# written for a Euclidean phase point: it reads the metric `z.inverse_mass`.
# With a diagonal metric the values are BlackJAX's bit for bit. With a dense
# metric they agree to rounding, and bit for bit where the products are summed
# in the same order: BlackJAX sums two halved products for the drift where
# this text has one.
@kernel blackjax_nuts(z, step_size, max_depth, divergence_threshold) = begin
    # Does the run from the state with momentum p to z, whose momenta sum to rho, turn?
    turns(p, rho) = begin
        inner = rho .- (p .+ z.momentum) ./ 2
        v_a = kinetic_velocity(z.inverse_mass, p)
        return (dot(v_a, inner) <= 0) | (dot(z.velocity, inner) <= 0)
    end

    extend!(leaf) = begin
        if factor_step
            leapfrog!(z; step_size=signed_step)
        else
            z.momentum = z.momentum .+ (signed_step / 2) .* z.gradient
            drift_velocity = drift(z.inverse_mass, z.momentum)
            z.position = z.position .+ signed_step .* drift_velocity
            z.momentum = z.momentum .+ (signed_step / 2) .* z.gradient
        end
        n_states += 1
        weigh_state!()
        if leaf == 0
            propose_first!()
            half_sum = z.momentum
        else
            propose_next!(leaf)
            half_sum = half_sum .+ z.momentum
        end
        join_pending!(leaf)
    end

    # All joins of the new state: one for each trailing one bit of `leaf`. A
    # waiting subtree is the first momentum of its run and the sum of the half
    # up to that state, so the momenta of a joined run sum to a difference.
    join_pending!(leaf) = begin
        tree = (; first=z.momentum, sum=half_sum)
        height = 0
        while isodd(leaf >> height) & !turning
            waiting = pending[height + 1]
            rho = (half_sum .- waiting.sum) .+ waiting.first
            turning = turns(waiting.first, rho)
            tree = waiting                          # the joined run starts where the waiting one did
            height += 1
        end
        pending[height + 1] = tree
    end

    seed_tree!() = begin
        seed_ends!()
        total = momentum0                       # the sum of the trajectory's momenta
        half_sum = momentum0
        tree = (; first=z.momentum, sum=half_sum)
        pending = Vector{typeof(tree)}(undef, max_depth)
        seed_weights!()
        n_states = 0
        num_doublings = 0
        diverged = false
        turning = false
        record_seed!()
    end

    finish_doubling!() = begin
        sum_log_accept = logaddexp(sum_log_accept, half_accept)
        if !diverged & !turning
            accept_half!()
        end
        total = total .+ half_sum
        if forward
            far_turn = turns(left.momentum, total)
            copy!(right, z)
        else
            far_turn = turns(right.momentum, total)
            copy!(left, z)
        end
        turning = turning | far_turn
        num_doublings += 1
    end

    end_transition!() = begin
        copy!(z, proposal)
        depth = num_doublings
        # BlackJAX returns this quotient as it is, also where it rounds to more
        # than 1.
        acceptance_rate = exp(sum_log_accept) / n_states
    end
end

# A new momentum for a Euclidean phase point, drawn for its metric from the
# transition's key, and the key that the rest of the transition draws from.
@kernel euclidean_refresh(z, key) = begin
    refresh!() = begin
        momentum0, tree_key = momentum_and_tree(key, z.position, z.inverse_mass)
        z.momentum = momentum0
    end
end

# One transition of a chain whose draws come from a stream. The state carries
# the number of the transition, counted from 1, and moves it on, so that who
# runs the chain folds no key and counts nothing.
@kernel _nuts_chain_step(chain_key, transition) = begin
    chain_step!() = begin
        next_transition = number_after(transition, 1)
        key = transition_key(chain_key, transition)
        step!()
        transition = next_transition
    end
end

const _NUTS_RULES = (:dynamichmc, :stan, :blackjax)
# A rule type is given as a value of it, `StanRule()`. The type alone is a slip that the words name.
_nuts_rule(rule) = rule in _NUTS_RULES ? rule : throw(ArgumentError("unknown stopping rule $rule" *
    (rule isa Type && rule <: NUTSRule ? ": a rule type is given as a value of it, `$rule()`" : "")))
_nuts_states(rule) = (nuts_trajectory, rule === :blackjax ? blackjax_nuts : nuts, euclidean_refresh)
# What the text of a rule takes as fixed when a method is built from it.
# `keep_velocities` is the form of a run that waits (`nuts`): what the metric
# keeps on every target (`_nuts_keeps_velocities`), unless a builder whose
# tree no caller holds was asked for the other form (`nuts_segment_method`).
# `zero_turns` is Stan's test of a turn. The pieces of a method say which rule they are of, and a builder
# takes the test from them (`_zero_turns`).
_nuts_constants(rule, metric; record, observe, keep_velocities=_nuts_keeps_velocities(metric),
        zero_turns=rule === :stan) =
    rule === :blackjax ? (; record, observe, zero_turns, keep_velocities, factor_step=metric === :lowrank) :
        (; record, observe, zero_turns, keep_velocities)
# Where added code may listen: at the first state of a transition, and at every
# state a leapfrog step adds, after it is weighed. Both pass the phase point as
# `z`; a leaf also its `energy_error` and its `index`, the number of the state.
# A listener takes those it names. `z` is the group `point` of the builder
# (`_POINT`): the position, the momentum and what the phase point computes from
# them, `logdensity`, `gradient`, `velocity` and `energy`. The phase point's
# other inputs are the method's, the metric and the control; a point does not
# pass them, and a chain that keeps its metric does not offer it.
# `energy_error` is the energy of the transition's first state less the energy
# of this one, and `-Inf` where that difference is NaN or the log density is
# `+Inf`. A first state whose log density is NaN or `+Inf` counts with the
# energy `+Inf`. The
# transition's `acceptance_rate` is the mean of `exp(min(energy_error, 0))` over
# these states: NUTS accepts no single state.
const _NUTS_POINTS = (:observe_initial!, :observe_leaf!)
# Where a chain that runs this transition lets added code listen besides: once in a chain, in its first round and
# before its first transition. There a listener starts what it keeps over the whole run. The point passes the
# `position` that the chain starts from, which gives a field its shape, and no phase point: no momentum is drawn yet,
# so a momentum and an energy would belong to no trajectory. The first `observe_initial!` follows from the same
# position and passes its log density and its gradient.
# Each chain calls it behind a condition on its own state, which a chain that goes on from stored values has passed.
# So it is not called there again, and not at a restart of the warm-up either. The loop of a method that takes
# examples is its caller's, and so is the start of a run: such a method has no such point.
const _NUTS_CHAIN_POINTS = (:observe_chain_start!,)
# What a layer may replace: the test of a turn. `nuts` has `turns(u, v, rho)`
# and `blackjax_nuts` has `turns(p, rho)`, so a layer names the state it is for.
# The second assigns `inner` and `v_a`. No other statement names either, and none
# may before a call of `turns`, or of a method that calls it: a layer may leave
# the assignments out (the head of kernel_extensions.jl, "Which routine the
# author may open").
const _NUTS_OPEN = _OPEN_ROUTINES
# What the header of an extension may name besides the inputs: the number of
# doublings done, 0 while the first tree is built. A tree of `num_doublings`
# doublings has `2^num_doublings` states.
const _NUTS_OFFERED = (:num_doublings,)
# What a chain that runs this transition offers besides. On the single
# transition these two are inputs, which a header names anyway; a chain keeps
# them in its state, and offers them so that an observer written for the
# transition runs on the chain. At both points the value is the one that the
# transition under way uses: the warm-up assigns `step_size` in its first search,
# before any transition, and after a transition's last leaf; the fixed-metric
# chain after a transition's last leaf, and between rounds when it freezes the
# metric, where it ends every transition that is under way. Neither assigns
# `max_depth`. `inverse_mass` is not offered: its form differs by metric.
const _NUTS_CHAIN_OFFERED = (:step_size, :max_depth)

# Which texts make up a NUTS method (kernel_extensions.jl). Beside the Symbols,
# a rule can be a value of a type that describes it, and an ordinary Julia
# function gives the texts of its method for a metric. Another package adds a
# rule with its own type and one method, `nuts_pieces(::ItsRule, metric::Val)`,
# and can choose by the metric too, as in `nuts_pieces(::ItsRule, ::Val{:dense})`.
# Every builder of a NUTS method takes its texts from here.
"""
    NUTSRule

The supertype of a value that describes the stopping rule of a NUTS method. A builder of a NUTS method
takes such a value as `rule`, beside the Symbols: `DynamicHMCRule()`, `StanRule()` and `BlackJAXRule()`
give the methods of `:dynamichmc`, `:stan` and `:blackjax`.

Another package describes a method of its own with a subtype and one method of [`nuts_pieces`](@ref),
which returns the texts the method is built from:

    struct CountedRule <: NUTSRule end
    ReactiveKernelMethods.nuts_pieces(::CountedRule, metric::Val) =
        merge(nuts_pieces(DynamicHMCRule(), metric), leaf_count)

`reactive_nuts_method(; value_and_gradient, rule=CountedRule())` is then the method that
`observers=(leaf_count,)` gives. The texts of a subtype are DynamicHMC's, with what it merges into them:
a subtype of another package takes DynamicHMC's kernels, so its pieces are built on `DynamicHMCRule()` or
on `StanRule()`, and pieces built on `BlackJAXRule()` are refused under it.
"""
abstract type NUTSRule end
"""`DynamicHMCRule()`: the stopping rule of `rule=:dynamichmc`, as a [`NUTSRule`](@ref)."""
struct DynamicHMCRule <: NUTSRule end
"""`StanRule()`: the stopping rule of `rule=:stan`, as a [`NUTSRule`](@ref)."""
struct StanRule <: NUTSRule end
"""
`BlackJAXRule()`: the stopping rule of `rule=:blackjax`, as a [`NUTSRule`](@ref). The draws are BlackJAX's, but for a
target that returns a log density of `+Inf` ([`reactive_nuts_method`](@ref)).
"""
struct BlackJAXRule <: NUTSRule end

"""
    nuts_pieces(rule, metric)

The texts that a NUTS method is built from, for a stopping rule and a metric. `rule` is a Symbol or a
[`NUTSRule`](@ref); `metric` is the builder's Symbol, or a `Val` of it where a method chooses by the metric,
as in `nuts_pieces(::MyRule, ::Val{:dense})`.

`merge(pieces, observer)` returns the pieces with one more observer behind those they have, and leaves
`pieces` as it was.

The pieces say which rule they are of, and a method takes its test of a turn from them. So
`nuts_pieces(:stan, metric)` and `nuts_pieces(StanRule(), metric)` give Stan's method wherever they are
built from: under a builder that is given them, under the warm-up, which has no `rule`, and under a rule
type of another package whose method builds on them.

A builder takes pieces as `pieces=`, in place of those of its `rule`. With pieces of DynamicHMC's rule or
of Stan's, `rule` is left out. Pieces of BlackJAX's rule are given together with `rule=:blackjax`: the
kernels of a method are those of the builder's `rule`, and DynamicHMC's, which it has where `rule` is left
out, serve Stan's texts too. A `rule` of the package beside pieces that are of another rule is refused.
"""
nuts_pieces(rule, metric::Symbol) = nuts_pieces(rule, Val(metric))
nuts_pieces(rule::Symbol, ::Val) = _KernelPieces(_nuts_states(_nuts_rule(rule));
    points=_NUTS_POINTS, open=_NUTS_OPEN, offered=_NUTS_OFFERED, rule)
nuts_pieces(::DynamicHMCRule, metric::Val) = nuts_pieces(:dynamichmc, metric)
nuts_pieces(::BlackJAXRule, metric::Val) = nuts_pieces(:blackjax, metric)
# Stan stops as DynamicHMC does and also at a dot product of exactly zero: the
# texts of `:stan` with the test of a turn replaced. (`rule=:stan` reaches the
# same test through the constant `zero_turns`, which these pieces say too and
# which the replaced test does not read.)
nuts_pieces(::StanRule, metric::Val) = merge(nuts_pieces(:stan, metric), stan_turns; replace=(:turns,))
@kernel stan_turns() = begin
    nuts.turns(u, v, rho) = (dot(u, rho) <= 0) | (dot(v, rho) <= 0)
end

# The built-in rule on whose arithmetic the texts of a rule are written: it
# gives the kernels they call and what they take as fixed.
nuts_family(rule) = _nuts_rule(rule)
nuts_family(::NUTSRule) = :dynamichmc
nuts_family(::BlackJAXRule) = :blackjax
# Is the rule a type of another package? Such a rule is of DynamicHMC's family,
# whatever its method of `nuts_pieces` builds on. The refusal below tells its
# author the two rules to build on, and does not name `nuts_family`, which is
# not public.
_rule_of_another_package(rule) = rule isa NUTSRule && !(rule isa Union{DynamicHMCRule,StanRule,BlackJAXRule})
# The rule of the package that a `rule` names: a Symbol names itself, the package's three types name
# theirs, and a rule type of another package names none.
_nuts_rule_name(rule) = _nuts_rule(rule)
_nuts_rule_name(::DynamicHMCRule) = :dynamichmc
_nuts_rule_name(::StanRule) = :stan
_nuts_rule_name(::BlackJAXRule) = :blackjax
_nuts_rule_name(::NUTSRule) = nothing
# The rule that a builder with the keywords `rule` and `pieces` builds by. `rule` is `nothing` where the
# caller left it out, which is DynamicHMC's rule. Pieces say which rule they are of, and the method takes
# its test of a turn from them (`_zero_turns`). So a rule of the package beside pieces of another rule
# says two things, and is refused. A rule type of another package names no rule of the package: its
# method takes what its pieces say. Pieces of the other family of kernels are refused with the text they
# hold (`_nuts_method_pieces`).
function _nuts_asked(@nospecialize(rule), @nospecialize(pieces))
    isnothing(rule) && return :dynamichmc
    named = _nuts_rule_name(rule)
    said = pieces isa _KernelPieces ? pieces.rule : nothing
    (isnothing(named) || isnothing(said) || named === said || (named === :blackjax) != (said === :blackjax)) &&
        return rule
    throw(ArgumentError("the pieces are of the rule `$(repr(said))`, and the builder was given " *
        "`rule=$(repr(rule))`. Pieces say which rule they are of, and a method takes its test of a turn from " *
        "them: leave `rule` out, or build the pieces with `nuts_pieces` on the rule that is meant"))
end
# Does the method count a dot product of exactly zero as a turn? The text of `nuts` holds that fixed
# (`zero_turns`), and the pieces say it with the rule they are of, which is Stan's or not. Pieces that say
# no rule leave it to the builder's.
_zero_turns(pieces::_KernelPieces, rule) = something(pieces.rule, rule) === :stan

# The first of `states` that stands in `other` and not in `mine`, or `nothing`.
# A state is a large immutable value of a type of its own. Where Julia knows the
# types of both sides, it compiles `===` field by field: a `filter` with a
# closure took a sixth of a first build's code generation for that. Here the
# types are not known, `===` is one call, and the loop is compiled once for all
# states (`test/builder_new_target.jl`).
Base.@nospecializeinfer function _state_of_another(@nospecialize(states::Tuple), @nospecialize(mine::Tuple),
        @nospecialize(other::Tuple))
    for i in 1:nfields(states)
        state = getfield(states, i)
        _stands_in(state, other) && !_stands_in(state, mine) && return state
    end
    nothing
end
Base.@nospecializeinfer function _stands_in(@nospecialize(state), @nospecialize(states::Tuple))
    for i in 1:nfields(states)
        getfield(states, i) === state && return true
    end
    false
end

# The texts that a builder makes its method from: those of the rule and the
# metric, or the `pieces` it was given; the builder's own states behind them;
# and then the extensions given by keyword. `layers` are states that replace a
# routine of `_NUTS_OPEN`, and `observers` are states that listen at `_NUTS_POINTS`
# and at the points that the builder's own states name (`points`).
function _nuts_method_pieces(rule, metric, more::Tuple=(); pieces=nothing, layers=(), observers=(), offered=(),
        points=(), added=(), ruled::Bool=true)
    # Where the extensions came from that the pieces bring: for the refusal of one that is given again.
    held = isnothing(pieces) ? "the pieces of `rule=$(repr(rule))` hold it" : "the pieces given as `pieces=` hold it"
    pieces = isnothing(pieces) ? nuts_pieces(rule, metric) : pieces
    # The kernels follow the rule's family, and the texts follow the pieces:
    # the two have to be of one family. `ruled` says that the builder has a
    # keyword `rule`, which a chain has not.
    family = nuts_family(rule)
    mine, other = _nuts_states(family), _nuts_states(family === :blackjax ? :dynamichmc : :blackjax)
    foreign = _state_of_another(pieces.states, mine, other)
    isnothing(foreign) || throw(ArgumentError(
        "the pieces hold the text `$(foreign.name)`, which is the text of another rule than this method's, " *
        "`$(repr(rule))`. A method takes its kernels from its rule and its texts from the " *
        "pieces, so the two are of one rule" * (_rule_of_another_package(rule) ?
            ". A rule type of another package takes DynamicHMC's kernels in this version: build its pieces with " *
            "`nuts_pieces` on `DynamicHMCRule()` or `StanRule()`" :
            ": build the pieces with `nuts_pieces` on that rule" * (ruled && !isnothing(pieces.rule) ?
                ", or give the builder `rule=$(repr(pieces.rule))`, which is the rule of these pieces" : ""))))
    # The builder's own states come with their points and with what their author offers for reading.
    isempty(more) || (pieces = _pieces(pieces; states=(pieces.states..., more...), points=(pieces.points..., points...),
        offered=(pieces.offered..., (n for n in offered if n ∉ pieces.offered)...)))
    # The inputs that the builder's caller added for the extensions (`_check_added`).
    _with_extensions(_pieces(pieces; added); layers, observers, held)
end

"""
    reactive_nuts_method(; logdensity, ad_backend, ...)
    reactive_nuts_method(; value_and_gradient, rule=nothing, metric=:diagonal,
                         float_type=Float64, randomness=nuts_randomness(), record_leaves=false,
                         pieces=nothing, observers=(), inputs=(;), axes=(;))

Construct one fixed-metric NUTS transition. With a cached initial log
density and gradient, the transition evaluates the target once per leaf.

Give one target. A `value_and_gradient` binding takes `(position, control)`
and returns `(logdensity, gradient)`. Or give a `logdensity` kernel with one
scalar result and the `ad_backend` that differentiates it in the position,
such as `AutoEnzyme()` after `using DifferentiationInterface, Enzyme`.
The kernel takes the position alone or the position and the state's
`control`, in that order. Pass the model's data as `control` to
[`reactive_nuts_state`](@ref) or [`reactive_nuts_prototypes`](@ref).
For [`jax_nuts_source`](@ref) declare the data type in the kernel.
The `logdensity` of a state or prototype is the cached number at its
position. It accompanies the cached gradient.

`rule` is `:dynamichmc`, which it is where it is left out, `:stan` or
`:blackjax`, and `metric` is `:diagonal` or `:dense`. `:stan` makes the three
turn tests of `:dynamichmc` and also counts a dot product of exactly zero as a
turn, as Stan does. `:blackjax` gives BlackJAX's draws, but for a target that
returns a log density of `+Inf`. BlackJAX draws such a state and then never
moves again.

Under every rule a state whose log density is NaN or `+Inf` counts as one at
`-Inf`: it is never drawn, and the trajectory ends there as a divergence. A
chain that starts at one leaves it with the first state whose log density is
finite, if the gradient at the start is finite.

`pieces` are the texts of the method, as [`nuts_pieces`](@ref) gives them, in
place of those of `rule`. They say which rule they are of. With pieces of
`:dynamichmc` or `:stan`, leave `rule` out: beside Stan's pieces,
`rule=:dynamichmc` written out is refused. Give pieces of `:blackjax` together
with `rule=:blackjax`.
The output `acceptance_rate` is the mean acceptance probability of the visited
leaves. Under `:dynamichmc` and `:stan` it is at most 1, as in DynamicHMC. Under
`:blackjax` it is BlackJAX's quotient, which can exceed 1 by a few units in the
last place.
With recording enabled the leaf tape starts at the initial point, followed
by leapfrog evaluation order. Its valid prefix has `n_states + 1` rows.

`observers` are states that listen at the points `observe_initial!` and `observe_leaf!` of the transition
(manual: "Adding code to a sampler"). They run in the order given, write only their own fields, and leave
the draws as they are. `inputs` gives an example of every input that an observer names in its header and
the method does not have, by name, as in `inputs=(; limit=0.5)`. A floating-point example takes
`float_type`. A value given later, as `reactive_nuts_state(method; ..., inputs=(; limit=0.25))`, takes the
example's type: a real number for a floating-point input, an integer for an integer, a flag for a flag,
an array of as many dimensions for an array. Any other value is refused, and a whole floating-point
number such as `2.0` is no integer. `rule` is also a [`NUTSRule`](@ref).

`axes` says what the axes of an array in `inputs` follow, by name and with one word for each axis, as in
`inputs=(; eye=ones(1, 1)), axes=(; eye=(:dimension, :dimension))`. The words are `:dimension` for the length of
the position, `:max_depth` for the depth limit and `:own` for a size of the array's own. On an axis with one of the
first two words the number of entries of the example does not count, and a value given later that has another number
there is refused. An array that `axes` does not name has sizes of its own, and two axes with one number of entries in
the examples count as one size. An axis with `:own` has the size of the value that a state is given, whatever its
example has there. Where a text combines such an axis with another, as `observed .- table * z.position` does for
`table` given as `(:own, :dimension)`, the two have to agree in the examples and in every state, and the method is
built by the numbers of the examples on every axis with `:own` (manual: "Adding code to a sampler").

With `randomness=nuts_randomness(:stream)` the method draws its own random numbers. It then takes the chain's
key, one integer, and the number of the transition, `chain_key` and `transition`, in place of `key`, and
returns `transition` one higher. See [`nuts_randomness`](@ref).
"""
function reactive_nuts_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        rule=nothing, metric=:diagonal,
        float_type::Type{T}=Float64, randomness=nuts_randomness(), record_leaves=false,
        pieces=nothing, layers=(), observers=(), inputs=(;), axes=(;)) where {T<:AbstractFloat}
    target = _method_target("reactive_nuts_method", value_and_gradient, logdensity, ad_backend, T, nothing)
    # `rule` left out is DynamicHMC's (`_nuts_asked`).
    _nuts_method(T, target, _nuts_asked(rule, pieces), metric, randomness, record_leaves, pieces,
        layers, observers, inputs, axes)
end
# `value_and_gradient` holds the type of the user's function, and so do the
# bindings made of it. Here they stand before a `;` and are taken as
# `@nospecialize` (`_standard_transition`, `test/builder_new_target.jl`). Of the
# code that builds a NUTS method, Julia compiles for a new target the two
# methods of `reactive_nuts_method` above, which hand the keywords on, the
# `rule` as it was asked for (`_nuts_asked`, which takes nothing of a target).
Base.@nospecializeinfer function _nuts_method(::Type{T}, @nospecialize(value_and_gradient), rule, metric,
        @nospecialize(randomness), record_leaves, @nospecialize(pieces), @nospecialize(layers),
        @nospecialize(observers), @nospecialize(inputs), @nospecialize(axes)) where {T<:AbstractFloat}
    family = nuts_family(rule)
    metric in (:diagonal, :dense) || throw(ArgumentError("unknown metric $metric"))
    # `rule` may be a `NUTSRule`; `observers` extend the method, and so do
    # `layers`, which are not public (kernel_extensions.jl); `inputs` gives an
    # example of every input they add, as in `inputs=(; limit=0.5)`. A
    # floating-point example takes `float_type`, on every target (`_examples`);
    # an integer stays an integer. `pieces` takes the texts with what `merge`
    # added to them. No example has a name that the method has (`_add_inputs!`,
    # `_check_added`). `axes` says what the axes of an added array follow.
    added = _examples(T, inputs)
    declared = _declared_axes(added, axes)
    extended = _nuts_extended(rule, pieces, layers, observers, added)
    # With a stream the transition runs under a driver of its own, which makes
    # its key. The texts of every other method stay as they are.
    stream = _draws_from_stream(randomness)
    driver, entry, chain = stream ? ((_nuts_chain_step,), :chain_step!, _NUTS_CHAIN) : ((), :step!, (;))
    pieces = _nuts_method_pieces(rule, metric, driver; pieces, layers, observers, added=keys(added))
    source(example, added) = _nuts_source(T, metric, record_leaves; example, chain, added)
    _nuts_from(_NUTSBuild(metric, source, pieces, entry,
            _nuts_bindings(T, family, metric, value_and_gradient, _nuts_draws(randomness, T, metric)),
        _nuts_constants(family, metric; record=record_leaves, observe=_listens(pieces),
            zero_turns=_zero_turns(pieces, family)),
        (; point=_POINT), ()), added, extended, declared)
end
