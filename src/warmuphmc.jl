# The adaptive warm-up of WarmupHMC 0.3.14 (`adaptive_warmup_mcmc`) as one
# reactive state composed with the reactive NUTS tree. The default metric is
# WarmupHMC's `:diagonal` candidate. Centring
# controls stay as given or adapt. Of the rules that WarmupHMC changed or added
# after 0.3.14 it has the ones that the documentation of `warmuphmc_method`
# lists, and no others.
# design/warmuphmc-jax.md maps every step to its WarmupHMC and DynamicHMC
# source, and so the four later rules that were written from WarmupHMC 0.3.54.

# Phase codes of one chain; the quorum's admission reads codes 4 and 5.
const WARMUPHMC_PHASES = ("warming", "initializing", "sampling", "completed", "exhausted")

# Per-coordinate spread of the halo from its shifted running sums: corrected
# standard deviations of positions and gradients (NaN below two rows), by the
# rule of `shifted_sums` (`_sums_sd`, `src/adaptation.jl`). Taken over whole
# vectors: a loop over coordinates would emit a JAX loop of `d` iterations, and
# under `vmap` the window-end branch runs at every evaluation.
@traceable function _halo_spreads(n, sum_q, sum_qq, sum_g, sum_gg)
    return _sums_sd.(n, sum_q, sum_qq), _sums_sd.(n, sum_g, sum_gg)
end

# WarmupHMC's restart test (`_halo_restart_scales!`, `_linear_restart_condition`):
# in the frame of the active diagonal metric each coordinate's scale is
# sqrt(sd(q) / sd(g)), the shared rule `_spread_scale` (`src/adaptation.jl`);
# the condition is the largest over the smallest scale,
# and Inf when any scale is not finite and positive.
#
# A halo that holds fewer than two leaves has no spread, so its condition is Inf
# and the window restarts. This differs from WarmupHMC, which does not restart
# there. It reads the spreads from OnlineStats' `Variance`, which reports 1
# below two observations, so its scales are 1 and its condition is 1
# (`_halo_restart_scales!`, lines 1409 to 1423 at WarmupHMC 0.3.54, the same at
# 0.3.14). WarmupHMC's own rule sends every other window without a finite
# positive scale to a restart (`_linear_restart_condition`, line 1439).
@traceable function _halo_condition_value(n, sum_q, sum_qq, sum_g, sum_gg, inverse_mass)
    T = eltype(sum_q)
    spreads = _halo_spreads(n, sum_q, sum_qq, sum_g, sum_gg)
    scale = _spread_scale.(spreads[1], spreads[2]) ./ sqrt.(inverse_mass)
    ok = isfinite.(scale) .& (scale .> 0)
    hi = maximum(ifelse.(ok, scale, zero(T)))
    lo = minimum(ifelse.(ok, scale, convert(T, Inf)))
    ifelse(all(ok), hi / lo, convert(T, Inf))
end
@kernel _halo_condition(n, sum_q, sum_qq, sum_g, sum_gg, inverse_mass) = begin
    condition = _halo_condition_value(n, sum_q, sum_qq, sum_g, sum_gg, inverse_mass)
end

# WarmupHMC's diagonal refit (`update_loss!(::Diagonal, …)` on the halo): each
# coordinate's scale by `_diagonal_scale` (`src/adaptation.jl`), from the halo's
# running sums and the sign counts of its gradients. A coordinate without a
# usable estimate keeps its inverse mass.
@traceable function _halo_refit_value(n, sum_q, sum_qq, sum_g, sum_gg, shift_g, above_g, below_g, inverse_mass)
    T = eltype(sum_q)
    spreads = _halo_spreads(n, sum_q, sum_qq, sum_g, sum_gg)
    mean_g = _sums_mean.(n, shift_g, sum_g)
    fit = _diagonal_scale(spreads[1], spreads[2], mean_g, above_g, below_g, sqrt.(inverse_mass),
        sqrt(convert(T, 2)))
    ifelse.(fit.usable, fit.scale .* fit.scale, inverse_mass)
end
@kernel _halo_refit(n, sum_q, sum_qq, sum_g, sum_gg, shift_g, above_g, below_g, inverse_mass) = begin
    refit = _halo_refit_value(n, sum_q, sum_qq, sum_g, sum_gg, shift_g, above_g, below_g, inverse_mass)
end

# Whether a centring selection changed any control, whether a moved state is
# usable (finite position and gradient), and whether a point's model coordinates
# came back from the new frame (`_roundtrip_holds`, `src/adaptation.jl`).
@kernel _controls_changed(selected, control) = begin
    changed = any(selected .!= control)
end
@kernel _all_finite(position, gradient) = begin
    finite = all(isfinite.(position)) & all(isfinite.(gradient))
end
@kernel _roundtrip(before, after, tolerance) = begin
    holds = _roundtrip_holds(before, after, tolerance)
end

# The rise of the log density over the `limit` draws a chain returns
# (`_log_density_rise`, `src/adaptation.jl`), from its sum over the first
# `limit ÷ 2` of them and its sum over the others.
@kernel _whmc_rise(first_sum, second_sum, limit, position) = begin
    half = div(limit, 2)
    first_mean = first_sum / oftype(first_sum, half)
    second_mean = second_sum / oftype(second_sum, limit - half)
    rise = _log_density_rise(first_mean, second_mean, length(position))
end

# How many transitions ended at each tree depth (index depth + 1).
@traceable function _count_at_value(counts, depth)
    result = copy(counts)
    result[depth + 1] = counts[depth + 1] + 1
    result
end
@kernel _count_at(counts, depth) = begin
    counted = _count_at_value(counts, depth)
end

# Whether the quorum left the chain out while it ran (`_admit`'s early stop,
# status `stuck_stepsize`). Natively such a chain evaluates nothing more. In a
# batched JAX round that keeps its lane, the lane still computes and the result
# is dropped.
@kernel _whmc_left_out(verdict) = begin
    stopped = verdict[1] == 4
end

# WarmupHMC's halo recorder (`record!` with `LimitedRecorder2`): one good leaf
# drawn uniformly from each block of `thin` leaf visits. `pick` says whether the
# leaf being visited is its block's draw. The running sums of the recorded
# positions and gradients follow every change, and so do the counts of the
# recorded gradients above and below zero. All of them restart whenever the
# recorder is emptied.
@kernel leaf_recorder(size, slot, inner, triggered, written, shift_q, sum_q, sum_qq, shift_g, sum_g, sum_gg,
        above_g, below_g; point, rows, thin, capacity, pick, online) = begin
    q = shifted_sums(shift_q, sum_q, sum_qq; count=size)
    g = shifted_sums(shift_g, sum_g, sum_gg; count=size)
    signs = sign_counts(above_g, below_g)

    visit!(good) = begin
        write = good & !triggered
        if online
            keep_block!(write)
        else
            keep_row!(write)
        end
        count!()
    end
    # A visit that keeps nothing, as the first point of a trajectory. It counts
    # in its block.
    pass!() = begin
        count!()
    end
    # Online, the recorder keeps no rows: the block's current pick joins the
    # running sums when its block closes.
    keep_block!(write) = begin
        if write
            block_q = point.position
            block_g = point.gradient
            written = true
            triggered = pick
        end
    end
    # With rows, the pick takes the row at `slot` in a ring of `capacity` rows,
    # in place of the row an earlier block left there.
    keep_row!(write) = begin
        replaces = write & (slot <= size)
        old_position = rows[slot].position
        old_gradient = rows[slot].gradient
        if write & (size == 0)
            start!(q, point.position)
            start!(g, point.gradient)
        end
        replace!(q, point.position, write, old_position, replaces)
        replace!(g, point.gradient, write, old_gradient, replaces)
        replace!(signs, point.gradient, write, old_gradient, replaces)
        if write
            rows[slot].position = point.position
            rows[slot].gradient = point.gradient
            written = true
            size = max(size, slot)
            triggered = pick
        end
    end
    # One more visit in the block. A block that closes with a pick takes the
    # pick into the running sums (online) or moves on to the next row.
    count!() = begin
        inner += 1
        if inner == thin
            if written
                if online
                    if size == 0
                        start!(q, block_q)
                        start!(g, block_g)
                    end
                    add!(q, block_q)
                    add!(g, block_g)
                    add!(signs, block_g)
                    size += 1
                else
                    slot = 1 + mod(slot, capacity)
                end
            end
            inner = 0
            triggered = false
            written = false
        end
    end

    # Forget the recorded leaves.
    empty!() = begin
        size = 0
        empty!(q)
        empty!(g)
        empty!(signs)
    end
    # Forget them and begin with a new block at the first row.
    restart!() = begin
        slot = 1
        inner = 0
        triggered = false
        written = false
        empty!()
    end
end

@kernel _whmc_chain(point, ring, left, key, chain_key, control, diagonal_mass, step_size) = begin
    stopped = left_out(verdict)
    # A chain evaluates while it warms up or samples. One that is to search
    # (`phase == 2`) does so at the start of a round, before the round's
    # evaluations, and evaluates nothing before it has.
    active = ((phase == 1) | (phase == 3)) & !stopped
    # Some transition adapts the step size where `stepsize_adaptation_limit > 1`:
    # the transitions that adapt are those with a number below the limit, so
    # with a limit of 0 or 1 none does (WarmupHMC's `_adapts_stepsize`). Such a
    # chain samples with what its step-size search gives it and searches again
    # after each restart (`search_stepsize!`, `restart_epoch!`). Each of these
    # searches draws its momentum under a key of its own, so it takes a number
    # between those of the transitions: after `restarts` of them the next step,
    # a transition or a search, is step `transitions + restarts`. Every place
    # that asks writes the comparison out. An equation of its own would be
    # computed again in every pass of the round's loop, and a name for it in
    # an update would be one more quantity of the chain. The same holds for
    # `step_number`, which the search and the start of a transition share.
    retains = (epoch_transitions + 1) > stepsize_adaptation_limit
    starting = !in_transition & !(retains & ((restarts != trace_epoch) | (trace_count >= segment_length)))
    mass = stream_mass(block_means, block_squares, block_range, density_means, density_squares,
        density_max, draw_index, n_draws, mass_min_blocks, mass_block_ratio, mass_growth_cap)
    summary = summarize(phase, step_size, sampling_divergences, draw_index, mass, window_step,
        previous_window_step)
    # Each fit averages its proposal. The dense chain in fixed.jl averages
    # the step used by the transition. Both count completed updates.
    da = dual_averaging(; target=target_acceptance)
    # The halo: the leaves the metric is fitted to.
    halo = leaf_recorder(; point, rows=ring, thin, capacity=recording_target, pick=pick_halo_leaf,
        online=online_halo)
    # The keyed draw is a derived quantity. Only its decision needs to survive
    # a leaf visit, and the comparison uses the chain's floating-point type.
    halo_draw = halo_uniform(key, n_states)
    pick_halo_leaf = oftype(step_size, halo_draw) <= one(step_size) / (thin - halo.inner)
    # The halo's sums in a new centring frame, while its rows are moved there.
    moved_q = shifted_sums(moved_shift_q, moved_sum_q, moved_sum_qq; count=halo.size)
    moved_g = shifted_sums(moved_shift_g, moved_sum_g, moved_sum_gg; count=halo.size)
    moved_signs = sign_counts(moved_above_g, moved_below_g)

    # The first point of a trajectory is no leaf to keep.
    observe_initial!() = begin
        pass!(halo)
    end
    observe_leaf!() = begin
        leaf_good = energy_error > good_leaf_threshold
        visit!(halo, leaf_good)
        if score_pairs
            score_leaf!(leaf_good)
        end
    end
    # WarmupHMC's online centring evidence (`record_nonlinear!` with
    # `:all_good_leaves`, unit weights): every good leaf of the trajectory,
    # not its start, adds each cell's candidate observations to the moments;
    # the trajectory counts as one group.
    score_leaf!(good) = begin
        if good
            leaf_model, leaf_jacobian = to_model(point.position, control)
            leaf_location, leaf_log_scale = model_geometry(leaf_model)
            leaf_group = ifelse(centering_recorded, zero(step_size), one(step_size))
            centering_acc = score_observation(centering_acc, point.position, point.gradient, control,
                leaf_location, leaf_log_scale, centering_indices, centering_candidates, leaf_group)
            centering_recorded = true
        end
    end

    # DynamicHMC's search for a step size (`_cross_threshold!`), with one
    # momentum draw.
    search_stepsize!() = begin
        # The search runs at the start of a round, for a chain that is to
        # search (`phase == 2`): a new chain in its first round, and a chain
        # whose step size no transition adapts in the round after each restart
        # (`restart_epoch!`), at its current point and under the metric of the
        # restart. For a new chain this is its first evaluation of the model. A
        # round takes the point's log density and gradient at its entry as
        # values carried from the round before, and a new chain holds
        # placeholders there. Assigning the position to itself has the target
        # evaluated before they are read. The search of a caller that brings an
        # evaluated point has no such line (`_step_size_search`).
        point.position = point.position
        step_number = ifelse(stepsize_adaptation_limit > 1, 0, transitions + restarts)
        key = transition_key(chain_key, step_number)
        if factor_metric !== :diagonal
            refresh!()
        else
            momentum0, tree_key = momentum_and_tree(key, point.position, diagonal_mass)
            point.momentum = momentum0
        end
        # A mapped branch can try the initial step for every chain. Only chains
        # that enter the search in round! may keep the loop running. A stopped
        # chain can still be in phase 2 after a restart.
        search_step, doubling_search, crossed, search_iterations = _cross_threshold!(point, left;
            step_size=initial_step_size, log_threshold=log_acceptance_threshold,
            max_iterations=ifelse((phase == 2) & !stopped, max_search_iterations, 0))
        # Where the search doubled, its result is the first step size that
        # failed the test: a start for an adaptation, which the first updates
        # bring down, and too large to keep. A chain whose step size no
        # transition adapts takes half of it, the last step size that passed
        # (WarmupHMC's `_unadapted_stepsize`). Where the search halved, its
        # result is the first that passed.
        search_step = ifelse((stepsize_adaptation_limit > 1) | !doubling_search, search_step, search_step / 2)
        step_size = search_step
        initial_step = search_step
        restart!(da, search_step)
        # The search after a restart gives the step size at the window end
        # before it, which is what WarmupHMC publishes there: its restart
        # searches before the boundary is reported. So the step sizes of the
        # chain's last two window ends move up here and not at that window's
        # end (`finish_window!`). A new chain has no window end yet.
        previous_window_step = ifelse(restarts > 0, window_step, previous_window_step)
        window_step = ifelse(restarts > 0, step_size, window_step)
        phase = ifelse(crossed, 1, 5)
    end

    record_draw!() = begin
        if mapped
            model_position, model_jacobian = to_model(point.position, control)
        else
            model_position = point.position
            model_jacobian = zero(point.logdensity)
        end
        draw_slot = min(trace_count + 1, segment_length)
        # The rising gate reads the log density in the sampling frame, summed
        # over each half of the draws the chain returns.
        if draw_index < div(n_draws, 2)
            rise_first += point.logdensity
        else
            if draw_index < n_draws
                rise_second += point.logdensity
            end
        end
        (log_densities, trace_divergent, trace_count, draw_index, sampling_divergences) =
            record_counts(log_densities, trace_divergent, trace_count, draw_index, n_draws,
                sampling_divergences, point.logdensity, model_jacobian, diverged)
        # A draw that the round's trace took is its next column.
        if trace_count == draw_slot
            draws[:, draw_slot] = model_position
        end
        phase = 3
    end

    # A restart (`_finish_outer_iteration!`): drop the epoch's draws, restart
    # dual averaging from its averaged step size, refit the diagonal metric
    # from the halo and empty the halo. The dropped draws leave the chain's
    # blocks at the end of the round (`join_blocks!`).
    #
    # A window ends after at least one transition. Its first transition
    # fits exactly when the limit exceeds one. Otherwise keep the actual
    # step until the next round searches under the newly installed metric.
    restart_epoch!() = begin
        restarts += 1
        draw_index = 0
        sampling_divergences = 0
        rise_first = zero(rise_first)
        rise_second = zero(rise_second)
        phase = ifelse(stepsize_adaptation_limit > 1, 1, 2)
        final_step = ifelse(stepsize_adaptation_limit > 1, da.average, step_size)
        restart!(da, final_step)
        # As at the initial search, keep the exact value given to restart!.
        step_size = final_step
        epoch_transitions = 0
        if adapt_centering
            select_centering!()
        else
            finish_restart!()
        end
    end
    # Install the refit after any centring update moved the halo. Without
    # frame selection the refitted diagonal replaces Pathfinder's factor.
    finish_restart!() = begin
        if factor_metric === :reflections || factor_metric === :combined
            install_frame!()
        else
            diagonal_mass = halo_refit(halo.size, halo.sum_q, halo.sum_qq, halo.sum_g, halo.sum_gg,
                halo.shift_g, halo.above_g, halo.below_g, diagonal_mass)
            if factor_metric === :pathfinder
                pf_active = false
            end
        end
        restart!(halo)
    end
    # WarmupHMC's centring selection at a restart (`find_reparametrization!`
    # with the online recorder): each cell's first minimal finite loss once
    # its candidates hold more than two groups, else its control, and the
    # recorder restarts. A changed control moves the halo and the current point
    # into the new frame, which `transport!` does between rounds; until then
    # the chain does not evaluate.
    select_centering!() = begin
        if score_pairs
            pending_control = select_window(centering_acc, control, centering_candidates)
            centering_acc = zero(centering_acc)
        else
            pending_control = control
        end
        transport_pending = controls_changed(pending_control, control)
        if adapt_chains
            transport_pending = transport_pending | (halo.size > 2)
        end
        if !transport_pending
            finish_restart!()
        end
    end
    # `_validated_transport!`: the halo's rows and the current point go through
    # the model frame into the selected one. A moved row's gradient is its
    # stored gradient taken through the derivative of the two frame maps
    # (`_centering_transport`, `src/centering.jl`), as in WarmupHMC; the target
    # is evaluated once, for the current point: an accepted update carries its
    # log density and gradient on, and a rejected one leaves the point's own.
    # The moved rows only feed the
    # metric refit, as WarmupHMC empties the halo after it, so their running
    # sums are formed here and nothing is overwritten until the update is
    # accepted. A nonfinite
    # moved row, point, density or gradient keeps the previous controls, and so
    # does a row or point whose model coordinates do not come back from the new
    # frame (`_pool_roundtrip_rejection`, `_checked_centering_point`).
    transport!() = begin
        if adapt_chains
            if halo.size > 2
                select_chains!()
            end
        end
        if controls_changed(pending_control, control)
            move_rows!()
        end
        finish_restart!()
        transport_pending = false
    end

    # Score the chain cells on the retained halo. A window's new shares
    # are known only here, after the last observation. Both passes keep
    # O(states) scratch, independent of the number of retained rows.
    select_chains!() = begin
        chain_regression, chain_scores, trial_terms, chain_groups = empty_chain(control, point.position)
        for row in 1:halo.size
            row_position = ring[row].position
            row_model, row_jacobian = to_model(row_position, control)
            leaf_location, leaf_log_scale = model_geometry(row_model)
            chain_regression = regress_chain(chain_regression, row_model, leaf_location,
                leaf_log_scale, control, false)
        end
        pending_control = fit_chain(pending_control, chain_regression)
        for row in 1:halo.size
            row_position = ring[row].position
            row_gradient = ring[row].gradient
            row_model, row_jacobian = to_model(row_position, control)
            leaf_location, leaf_log_scale = model_geometry(row_model)
            chain_scores = score_chain(chain_scores, row_model, row_gradient, leaf_location,
                leaf_log_scale, control, pending_control, centering_candidates)
        end
        pending_control = fit_scales(pending_control, chain_scores, centering_candidates)
        chain_regression = zero(chain_regression)
        trial_count = min(halo.size, 500)
        for sample in 1:trial_count
            row_index = 1 + div((sample - 1) * (halo.size - 1) + div(trial_count - 1, 2), trial_count - 1)
            row_position = ring[row_index].position
            row_model, row_jacobian = to_model(row_position, control)
            leaf_location, leaf_log_scale = model_geometry(row_model)
            chain_regression = regress_chain(chain_regression, row_model, leaf_location,
                leaf_log_scale, pending_control, true)
        end
        refit_control = fit_chain(pending_control, chain_regression)
        # Compare whole trajectories, including the parent gradients
        # through all coordinate changes. As in transport, a row's gradient
        # in a trial frame is its stored gradient taken through the maps.
        trial_options = 4
        for group in 1:chain_groups
            for trial in 1:trial_options
                trial_control = chain_trial(pending_control, refit_control, group, trial)
                trial_moments = empty_trial(point.position)
                for sample in 1:trial_count
                    row_index = 1 + div((sample - 1) * (halo.size - 1) + div(trial_count - 1, 2), trial_count - 1)
                    row_position = ring[row_index].position
                    row_gradient = ring[row_index].gradient
                    row_model, row_jacobian = to_model(row_position, control)
                    moved_position = from_model(row_model, trial_control)
                    moved_gradient = transport_gradient(moved_position, row_gradient, control, trial_control)
                    trial_moments = trial_observe(trial_moments, moved_position, moved_gradient)
                end
                trial_terms = add_terms(trial_terms, trial_moments, trial)
            end
            choice = best_trial(trial_terms)
            pending_control = chain_trial(pending_control, refit_control, group, choice)
        end
    end

    move_rows!() = begin
        moved_finite = true
        moved_returns = true
        empty!(moved_q)
        empty!(moved_g)
        empty!(moved_signs)
        if factor_metric === :reflections || factor_metric === :combined
            begin_move!()
        end
        for row in 1:halo.size
            row_position = ring[row].position
            row_gradient = ring[row].gradient
            row_model, row_jacobian = to_model(row_position, control)
            moved_position = from_model(row_model, pending_control)
            moved_model, moved_jacobian = to_model(moved_position, pending_control)
            row_returns = roundtrip_holds(row_model, moved_model, roundtrip_tolerance)
            moved_returns = moved_returns & row_returns
            moved_gradient = transport_gradient(moved_position, row_gradient, control, pending_control)
            if factor_metric === :reflections || factor_metric === :combined
                store_moved!(row)
            end
            moved_finite = moved_finite & all_finite(moved_position, moved_gradient)
            if row == 1
                start!(moved_q, moved_position)
                start!(moved_g, moved_gradient)
            end
            add!(moved_q, moved_position)
            add!(moved_g, moved_gradient)
            add!(moved_signs, moved_gradient)
        end
        current_model, current_jacobian = to_model(point.position, control)
        moved_point = from_model(current_model, pending_control)
        recovered_model, recovered_jacobian = to_model(moved_point, pending_control)
        point_returns = roundtrip_holds(current_model, recovered_model, roundtrip_tolerance)
        if holds_data
            point_value, point_gradient = target(moved_point, pending_control, data)
        else
            point_value, point_gradient = target(moved_point, pending_control)
        end
        point_finite = all_finite(moved_point, point_gradient) & isfinite(point_value)
        if moved_finite & point_finite & moved_returns & point_returns
            control = pending_control
            point.position = moved_point
            # The target was asked just now at this point and these controls,
            # so the chain takes its answer into the next round.
            point.logdensity, point.gradient = point_value, point_gradient
            halo.shift_q = moved_shift_q
            halo.shift_g = moved_shift_g
            halo.sum_q = moved_sum_q
            halo.sum_qq = moved_sum_qq
            halo.sum_g = moved_sum_g
            halo.sum_gg = moved_sum_gg
            halo.above_g = moved_above_g
            halo.below_g = moved_below_g
            if factor_metric === :reflections || factor_metric === :combined
                propose!(moved_positions, moved_gradients)
            end
            centering_updates += 1
        else
            centering_rejections += 1
        end
    end
    finish_window!() = begin
        if window_evaluations >= window_budget
            if factor_metric === :reflections || factor_metric === :combined
                test_shape!()
            else
                variance_cond = halo_condition(halo.size, halo.sum_q, halo.sum_qq, halo.sum_g,
                    halo.sum_gg, diagonal_mass)
            end
            restart = variance_cond >= variance_cond_target
            if score_pairs
                # WarmupHMC's centring part of the restart test
                # (`_centering_restart`): the scales fit, but the window's
                # evidence would move a pair's centring by more than
                # `centering_restart_gap`. The window that returns the draws
                # is not tested.
                centering_gap = centering_loss_gap(centering_acc, control, centering_candidates,
                    candidate_tolerance)
                poor_centering = !restart & (draw_index < n_draws) & (centering_gap > centering_restart_gap)
                if poor_centering
                    centering_restarts += 1
                    restart = true
                end
            end
        end
        if (draw_index >= n_draws) | (window_evaluations >= window_budget)
            finished = false
            if draw_index >= n_draws
                # WarmupHMC's divergence gate (`_divergence_gate!`).
                gate = (sampling_divergences > max_divergent_fraction * draw_index) &
                    (gate_restarts < max_gate_restarts)
                # WarmupHMC's rising log-density gate (`_rising_gate!`), read when the
                # divergence gate does not restart: a chain whose draws still climb
                # has not reached the bulk of the posterior, and warm-up restarts
                # where it is, at most `max_rising_restarts` times. After that the
                # draws are returned and `still_rising` says so.
                log_density_rise = density_rise(rise_first, rise_second, n_draws, point.position)
                rising = (n_draws >= 4) & (log_density_rise > max_log_density_rise)
                rising_gate = !gate & rising & (rising_restarts < max_rising_restarts)
                if gate
                    gate_restarts += 1
                end
                if rising_gate
                    rising_restarts += 1
                end
                if gate | rising_gate
                    restart = true
                else
                    still_rising = rising
                    finished = true
                    phase = 4
                end
            end
            if !finished
                window_budget = 2 * window_budget
                thin = max(1, div(window_budget, recording_target))
                if restart
                    restart_epoch!()
                end
                # Online, the halo's sums cover one window.
                if online_halo
                    empty!(halo)
                end
                window_index += 1
                window_evaluations = 0
                if window_index >= max_windows
                    phase = 5
                end
            end
            # The step size at the chain's last two window ends, after any restart:
            # what WarmupHMC publishes at a window boundary (`_report_boundary!`
            # with `window=true`), and what the quorum's early stop compares.
            # A chain that is to search (`phase == 2`) has the step size of this
            # end only when its search has run, at the start of its next round,
            # and the two move up there (`search_stepsize!`). Until then they are
            # those of the two window ends before. Moved up here, both would be
            # the step size before the restart once the chain has restarted
            # twice, and the judgment between the two rounds would leave the
            # chain out on one step size.
            previous_window_step = ifelse(phase == 2, previous_window_step, window_step)
            window_step = ifelse(phase == 2, window_step, step_size)
        end
    end

    # The round's draws join the chain's blocks once, here, and not where each
    # is recorded: under `vmap` that branch's outputs are selected whole at
    # every evaluation. A round holds draws of one epoch. A restart during the
    # round dropped that epoch, and the blocks are emptied instead.
    join_blocks!() = begin
        same_epoch = restarts == trace_epoch
        if (trace_count > 0) | (!same_epoch & (trace_start > 0))
            (block_means, block_squares, block_range, density_means, density_squares, density_max) =
                stream_blocks(block_means, block_squares, block_range, density_means, density_squares,
                    density_max, draws, log_densities, trace_count, trace_start, n_draws, same_epoch)
        end
    end

    # The warm-up's work at the end of one NUTS transition (`run_outer_iteration!`):
    # its evaluation count, step-size adaptation or retained draw, and the
    # window's restart test and end.
    transition_end!() = begin
        evaluations += n_states
        window_evaluations += n_states
        if diverged
            warmup_divergences += 1
        end
        if epoch_transitions > stepsize_adaptation_limit
            sampling_depths = count_depth(sampling_depths, depth)
        else
            warmup_depths = count_depth(warmup_depths, depth)
        end
        if epoch_transitions < stepsize_adaptation_limit
            fit!(da, acceptance_rate)
            step_size = da.step
        elseif epoch_transitions == stepsize_adaptation_limit
            # With a limit of 1 there was no fit. Keep the search step even
            # though ifelse can evaluate the rule's average.
            step_size = ifelse(stepsize_adaptation_limit > 1, da.average, step_size)
        else
            record_draw!()
        end
        if factor_metric === :reflections || factor_metric === :combined
            defer_window!()
        else
            finish_window!()
        end
    end

    transition_start!() = begin
        transitions += 1
        epoch_transitions += 1
        if adapt_centering
            centering_recorded = false
        end
        step_number = transitions + ifelse(stepsize_adaptation_limit > 1, 0, restarts)
        key = transition_key(chain_key, step_number)
        begin_transition!()
        begin_doubling!()
        in_transition = true
    end

    # One gradient evaluation of this chain. A chain whose tree ended starts its
    # next transition, unless that transition would retain a draw the round's
    # trace cannot hold: one of another epoch, or one past its capacity.
    evaluation!() = begin
        if starting
            transition_start!()
        end
        if in_transition
            nuts_advance!()
            if !in_transition
                transition_end!()
            end
        end
    end

    round!() = begin
        trace_count = 0
        trace_epoch = restarts
        trace_start = draw_index
        trace_transition_start = transitions
        # A chain searches for a step size in its first round, and one whose step size no transition adapts
        # searches again in the round after each restart (`restart_epoch!`). The chain starts once, at the first
        # of these searches: a restart has counted itself before it leaves the chain to search. The search leaves
        # the point where the chain starts.
        if (phase == 2) & !stopped
            search_stepsize!()
            if restarts == 0
                observe_chain_start!(; position=point.position)
            end
        end
        for _ in 1:segment_evaluations
            if factor_metric === :reflections || factor_metric === :combined
                if active & !window_pending
                    evaluation!()
                end
            else
                if adapt_centering
                    if active & !transport_pending
                        evaluation!()
                    end
                else
                    if active
                        evaluation!()
                    end
                end
            end
        end
        if factor_metric === :reflections || factor_metric === :combined
            if !window_pending
                join_blocks!()
            end
        else
            join_blocks!()
        end
    end
end

# Only a chain that fits reflections includes this piece. The extension
# builder reserves the fields of both branches before it specializes an
# update, so even guarded writes would take names away from observers
# of the original chain.
@kernel _whmc_reflection_window() = begin
    defer_window!() = begin
        window_pending = (draw_index >= n_draws) | (window_evaluations >= window_budget)
    end
    begin_move!() = begin
        # Row writes preserve the other rows. Start with defined local
        # buffers even for an empty or partially filled window.
        moved_positions = zero(halo_positions)
        moved_gradients = zero(halo_gradients)
    end
    store_moved!(index) = begin
        moved_positions[index, :] = moved_position
        moved_gradients[index, :] = moved_gradient
    end
    install_frame!() = begin
        diagonal_mass = next_diagonal
        reflections = next_reflections
        reflection_count = next_count
        reflection_variance = next_variance
        reflection_active = next_frame == 3
        if factor_metric === :combined
            pf_available = pf_active | pf_available
            pf_active = next_frame == 2
            pf_variance = next_pf
        end
    end

    # Window fitting runs in the chain's own step between rounds. Under vmap
    # a fit inside the evaluation loop would run for every leaf of the batch.
    propose!(positions, gradients) = begin
        if factor_metric === :combined
            (next_diagonal, next_variance, next_reflections, next_count, marginal, next_frame,
                improvement, next_pf) = frame_proposal(positions, gradients, halo.size, diagonal_mass,
                    reflection_active, reflections, reflection_count, reflection_variance,
                    pf_active, pf_available, pf_variance, pf_unit, pf_scale, pf_along, pf_across, pf_gain)
        else
            (next_diagonal, next_variance, next_reflections, next_count, marginal, next_frame,
                improvement) = frame_proposal(positions, gradients, halo.size, diagonal_mass,
                    reflection_active, reflections, reflection_count, reflection_variance)
        end
    end
    # Test the original proposal once, before a centring change can refit
    # the moved observations. The active diagonal still belongs to the old
    # window, even if the winning frame is another set of reflections.
    test_shape!() = begin
        variance_cond = marginal
        if (marginal < variance_cond_target) & (improvement > 1)
            if factor_metric === :combined
                shape_evidence = shape_change(improvement, reflection_active, reflections,
                    reflection_count, reflection_variance, diagonal_mass, next_frame,
                    next_reflections, next_count, next_variance, next_diagonal, pf_active,
                    pf_variance, next_pf, pf_unit, pf_scale, pf_along, pf_across, pf_gain)
            else
                shape_evidence = shape_change(improvement, reflection_active, reflections,
                    reflection_count, reflection_variance, diagonal_mass, next_frame,
                    next_reflections, next_count, next_variance, next_diagonal)
            end
            variance_cond = max(marginal, shape_evidence)
        end
    end
    close_window!() = begin
        propose!(halo_positions, halo_gradients)
        finish_window!()
        if adapt_centering
            if transport_pending
                transport!()
            end
        end
        window_pending = false
        join_blocks!()
    end
end

# Per-transition keys and the halo's reservoir uniforms. Native keys are UInt64
# seeds mixed by SplitMix64; JAX keys are raw PRNG keys folded with the counter.
_whmc_transition_key(chain_key::UInt64, t) = _nuts_mix(chain_key + 0xd1b54a32d192ed03 * UInt64(t))
_whmc_halo_uniform(key::UInt64, leaf) = _nuts_uniform(_nuts_mix(key + 0x5851f42d4c957f2d) + UInt64(leaf))

# Replay: the chain key is a tape of every transition's variates (row t + 1 for
# transition t, row 1 for the step-size search), and a transition key is its row
# in NUTS's injected format plus the halo uniforms of its leaves. Where no
# transition adapts the step size, `t` is the number that the transition or
# the search takes (`_whmc_chain`), which counts the restarts too.
_whmc_replay_key(tapes, t) = (tapes[1][t + 1, :], tapes[2][t + 1, :], tapes[3][t + 1, :],
    tapes[4][t + 1, :], tapes[5][t + 1, :])
_whmc_replay_uniform(key, leaf) = key[5][leaf + 1]
_whmc_replay_momentum(key, position, inverse_mass) = (key[1] ./ sqrt.(inverse_mass), key)

# With a stream the transition's key is NUTS's (nuts_random.jl), and the halo's
# uniform of a state is purpose 4 under that key, at the state's counter.
@kernel _stream_halo_uniform(key, leaf) = begin
    uniform = random_uniform(random_fold(key, 4), leaf)
end
const _WHMC_STREAM_DRAWS = (; _NUTS_STREAM_DRAWS...,
    halo_uniform=_StreamDraw(_stream_halo_uniform, :uniform, T -> (; key=Int64, leaf=Int)))

"""
    warmuphmc_randomness(mode=:native)

The warm-up's random bindings: NUTS's four, the per-transition keys and the
halo's reservoir uniforms. `:native` derives everything from a chain key (a
UInt64 seed natively, a JAX PRNG key in JAX). `:replay` reads pre-drawn variates
from a chain key that is a tape tuple (see [`warmuphmc_replay_tapes`](@ref)),
the same on both targets.

With `:stream` every draw is a kernel of the package, an equation over
ReactiveKernels' counter-based draws, so the target is the only function of the
host that a round calls. The chain key is the `Int64` key of a stream
([`random_stream`](@ref)) on every target: build the prototype with an `Int64`
key, `warmuphmc_prototype(T, d; key=0)`, and give each chain its own,
`warmuphmc_state(method, prototype; key=17, ...)`. Each draw is named by its
transition, its purpose and its position under the chain's key, so compiled
Julia, the interpreter and JAX compute it from one definition. For `Float64`
the directions and the uniform numbers have the same bits on every target,
and the normal numbers agree to the last places. For `Float32` a chain in
Julia takes the 64-bit normal numbers rounded. Its choices of a leaf and of a
doubling compare the 64-bit uniform number, and the halo's choice of a leaf
compares that number rounded to the nearest `Float32`. A 32-bit JAX module
draws the uniform numbers cut to `Float32`, which decides a leaf and a
doubling as Julia does and can decide the halo's leaf differently, at most once
in 2^25 leaves. The draws are not those of `:native`.

`fixed_dense_method` takes two keys for a chain, `key` for its warm-up and
`sampling_key` for its draws. Transition `t` of either part draws under
`random_fold(root, t)` of its root, with `t` counted from 1, so the same
integer for both would give the draws the random numbers of the warm-up. Take
`sampling_key = random_fold(key, 0)`, which no transition of the warm-up
uses: `fixed_dense_state(method, prototype; key=17, sampling_key=ReactiveKernels.random_fold(17, 0), ...)`.
Python's `rkm_warmuphmc.warmuphmc_state` takes the same two keys, with
`sampling_key=rkm_warmuphmc.stream_fold(17, 0)`, and refuses a dense chain from
one key in every mode.
"""
function warmuphmc_randomness(mode=:native)
    mode === :stream && return _WHMC_STREAM_DRAWS
    if mode === :native
        nuts = nuts_randomness(:native)
        key, uniform = (_whmc_transition_key, "transition_key"), (_whmc_halo_uniform, "halo_uniform")
    elseif mode === :replay
        injected = nuts_randomness(:injected)
        nuts = (; momentum_and_tree=BlackBoxKernel(:momentum_and_tree; native=NativeBinding(_whmc_replay_momentum),
                jax=JAXBinding("rkm_warmuphmc", "replay_momentum")),
            doubling=BlackBoxKernel(:doubling; native=injected.doubling.native,
                jax=JAXBinding("rkm_warmuphmc", "replay_doubling")),
            injected.choose_leaf, injected.choose_doubling)
        key, uniform = (_whmc_replay_key, "replay_transition_key"), (_whmc_replay_uniform, "replay_halo_uniform")
    else
        throw(ArgumentError("unknown warm-up randomness mode $mode"))
    end
    (; nuts..., transition_key=BlackBoxKernel(:transition_key; native=NativeBinding(key[1]),
            jax=JAXBinding("rkm_warmuphmc", key[2])),
       halo_uniform=BlackBoxKernel(:halo_uniform; native=NativeBinding(uniform[1]),
            jax=JAXBinding("rkm_warmuphmc", uniform[2])))
end

function _whmc_depth(depth)
    limit = 8sizeof(Int) - 2
    depth isa Integer && !(depth isa Bool) && 1 <= depth <= limit ||
        throw(ArgumentError("max_tree_depth must be an integer in 1:$limit"))
    Int(depth)
end

function _whmc_inputs(T, dimension, n_cells, position, inverse_mass, control)
    for (name, value, n) in ((:position, position, dimension),
            (:inverse_mass, inverse_mass, dimension), (:control, control, n_cells))
        value isa AbstractVector && length(value) == n ||
            throw(DimensionMismatch("$name must be a vector of length $n"))
    end
    mass = collect(T, inverse_mass)
    all(x -> isfinite(x) && x > 0, mass) ||
        throw(ArgumentError("inverse_mass must be positive and finite in $T"))
    (; position=collect(T, position), inverse_mass=mass, control=collect(T, control))
end

"""
    warmuphmc_replay_tapes(rng, T, dimension, transitions; max_tree_depth=10)

Variates for `transitions` transitions and the step-size search: standard
normal momenta (divided by the current metric's `sqrt.(inverse_mass)` when
drawn), direction bits, NUTS's leaf and doubling uniforms and the
halo's uniforms. Use with `warmuphmc_randomness(:replay)`. The same positive
integer depth as in `warmuphmc_prototype` is required.

A chain with a `stepsize_adaptation_limit` of 0 or 1 searches again after each
restart, and each of these searches takes a row between those of the
transitions ([`warmuphmc_prototype`](@ref)). Give `transitions` as the number
of transitions plus the number of restarts there.
"""
function warmuphmc_replay_tapes(rng, ::Type{T}, dimension, transitions; max_tree_depth=10) where {T}
    D = _whmc_depth(max_tree_depth)
    n = transitions + 1
    (randn(rng, T, n, dimension), rand(rng, Bool, n, D), rand(rng, T, n, (1 << D) - 1),
     rand(rng, T, n, D), rand(rng, T, n, 1 << D))
end

# Settings with WarmupHMC's defaults (`adaptive_warmup_mcmc` and DynamicHMC's
# `InitialStepsizeSearch` and `DualAveraging`).
const WARMUPHMC_DEFAULTS = (; n_draws=1000, n_evaluations=1000, recording_target=1000,
    stepsize_adaptation_limit=50, target_acceptance_rate=0.8, max_tree_depth=10,
    variance_cond_target=2.0, max_divergent_fraction=0.5, max_log_density_rise=50.0,
    centering_restart_gap=0.1, max_windows=16, segment_evaluations=256, segment_length=128)

# The declaration belongs to the prototype alone. Its name is already
# bound to the proposal kernel on a chain that fits reflections. At cap
# zero an observer may use that name and even supply an entire set of
# inputs with the names, types and sizes of a reflection frame.
struct _WhmcFrameProposal
    cap::Int
end

"""
    warmuphmc_prototype(T, dimension; n_cells=0, kwargs...)

Fixed-shape exemplars of one chain's state, with WarmupHMC's defaults for every
setting not given. One quorum round is `segment_evaluations` gradient
evaluations of every chain; `segment_length` draws bound a round's streamed
trace (a chain waits for the next round rather than overfill it).

`max_tree_depth` must be an integer in `1:(8sizeof(Int) - 2)`. Position and
diagonal inverse mass each need one entry per coordinate, and `control` needs
one entry per centring cell. All three are vectors. The inverse mass must be
positive and finite after conversion to `T`.

`metric=:diagonal` starts with the diagonal alone. A prototype with `metric=:pathfinder`
also holds the winning Gaussian's factor, with six pairs. Give [`warmuphmc_state`](@ref)
the complete result of [`pathfinder_start_method`](@ref) built with that metric.
While the factor C is active, an observer reads `momentum` in the factor's
coordinates (w = Cᵀp). With m the diagonal in those coordinates, the energy
uses wᵀ diag(m) w / 2. The observer's `velocity` is C (m .* w) in the position
coordinates, and `gradient` is the gradient there.

With the default `max_reflections=0`, the factor is the metric until the chain's first restart, and the diagonal that the
restart refits is the metric after it. A chain that never restarts keeps the factor
for its draws. `pf_active` in the state says which of the two the chain uses. The test
at a window's end compares the window with the diagonal, also while the factor is the
metric, so a restart can replace a factor that was the better metric. Dual averaging
goes on from the step size that it found under the factor, so the first transitions
after that restart may be poor.

Take the factor for a target with a few long directions, not everywhere. Three Gaussians
in 50 coordinates, 20 chains of 1,000 draws each, against the diagonal:

- Every pair correlated by 0.95: the worst direction had over 1,000 effective draws in
  19 chains, and 1 to 13 with the diagonal.
- Neighbours correlated by 0.95: no gain was shown. Nearly every chain restarted after its
  first window and went on with the diagonal.
- Independent coordinates with scales from 0.1 to 10: every chain restarted, and an
  effective draw cost about 3 percent more gradients.

Set `max_reflections=16` to add WarmupHMC's `:adaptive` frame at window ends.
Any integer from 1 through 16 bounds the number of Householder reflections.
Use `metric=:pathfinder, max_reflections=16` for all three candidates. A start
that fell back to the diagonal has no Pathfinder factor to offer.
The prototype records the positive cap in a `frame_proposal` declaration.
It is a setting for building the method and takes no space in a chain's state.

Each chain tests the marginal scales in its active frame. On restart it fits
scales in each candidate's own coordinates. It takes the whole frame with the
smallest mean product of position and gradient standard deviations. A change
of centring moves the observations before this refit. `reflection_active`
says whether the chain uses the fitted frame. `reflection_count` counts the
fitted columns even when a different frame won.

When the marginal scales fit, a better frame can still trigger a restart.
Both its score improvement and the estimated condition number of the change
of scale must reach `variance_cond_target`. An adaptive fit that improves the
mean by a factor above 1.1 may also use its improvement in the worst score.
For old scale A and proposed scale B the estimate multiplies the largest
singular values of A⁻¹B and B⁻¹A. Each comes from a library eigensolver on
the corresponding normal operator, with relative residual at most
`sqrt(eps(T))`. Failure of either check supplies no shape evidence. The
fixed start can miss a leading direction. WarmupHMC uses the same start
with a different iteration and stopping rule, so decisions can differ.

With reflections, the spread is computed from differences to the first
observation. Near the resolution of a coordinate, WarmupHMC's running mean
can round back to the first observation and change the restart decision.
For example, let `a = 2.0^40` and `u = eps(a)`. For positions `[a, a+u, a+u]`
and gradients `[0, -u/3, -u/3]`, the sample spread of the stored positions is
`u/√3`. With unit mass and a second axis of unit scale, the condition here
is `√3`. WarmupHMC gets spread `u` and condition `√(3√3)`. At a threshold
of 2 this chain continues and WarmupHMC restarts.

For dimension d and window capacity n, the ring holds `2 × n × d` numbers per chain.
An adaptive centring already has this ring. The reflection vectors and their
variances add d × (max_reflections + 1) numbers. The scratch for fitting
includes the rotated window, centered observations and a thin library SVD.
Its space is O(d n) at fixed reflection cap, separate from the carried state.
The library computes all thin singular vectors where WarmupHMC 0.3.64 can
use a truncated decomposition. We test up to ten directions and skip singular
values indistinguishable from zero at the working precision. Tied singular
values can give different directions on different devices.

For an adaptive level frame, `n_cells=length(k.indices)` counts all cells and
`n_states=length(k.level.effect)` counts the trailing walk states. Pass
`indices=k.indices, control=k.initial_control`. The prototype appends one phi
per state, initially 1-c, unless supplied explicitly after the c vector.

`halo=:online` keeps no halo rows: running sums of the leaves picked in the
current window, which restart at every window end, so a chain's state stays
O(dimension). `halo=:ring` keeps WarmupHMC's halo: the last `recording_target`
picked leaves, two `recording_target × dimension` matrices per chain. Both pick
the same leaves; the statistics differ from WarmupHMC's only when a window picks
more or fewer than `recording_target`. The default is `:online`. A positive
`max_reflections` or `centering=:adapt` selects and requires `:ring`.

`stepsize_adaptation_limit` (50) is the number of the transition, counted from
each restart, at whose end the chain fixes its step size. The transitions
before it adapt, so a limit of `L` gives `max(L - 1, 0)` updates in an epoch
that reaches the limit. The first update has weight one. With a limit of 2
the chain keeps that first proposal. With the default limit it averages
49 proposals on the log scale (see [`dual_averaging_update`](@ref)).

A limit of 0 or 1 adapts no step size, and the chain samples with one that
passed the test of its search, which is WarmupHMC's rule from 0.3.61. Where the
search halved, that is its result. Where it doubled, its result is the first
step size to fail, and the chain takes half of it.

Such a chain searches again after each restart, at the point where it is and
under the metric of the restart, because the step size of a window belongs to
that window's metric. What this means for a caller:

- The search runs at the start of the chain's next round. Until then the chain
  evaluates nothing and its `phase` is 2 (`"initializing"`), which up to 0.1.96
  only a new chain had. A chain that is left out before its search does not
  search and keeps that phase.
- Each search tries the initial step once, then makes up to `max_search_iterations`
  further trials. Only those further trials count toward `search_iterations`.
  If the search never crosses the threshold, the chain ends as `"exhausted"`.
- `initial_step` is the step size that the latest search gave.
- The step sizes of the chain's last two window ends, which the judgment of
  collapsed step sizes compares, move up when that search has run: to its step
  size and the one of the window end before, as WarmupHMC publishes them.
  Between the round of the restart and the round of the search the chain shows
  the two of before.
- The trials of a search are no evaluations of the chain's count, after a
  restart as for a new chain.
- Each search draws one momentum under a number of its own. At these limits a
  transition or a search takes the number `transitions + restarts`, where a
  chain that adapts gives transition `t` the number `t`. The tapes of
  `warmuphmc_randomness(:replay)` then need a row for every search as well
  ([`warmuphmc_replay_tapes`](@ref)).

Up to 0.1.96 a chain sampled at these limits with a step size of 1, with 1
from its second transition on and with 0 from its first restart on, and with 0
a chain that never restarted kept the step size of its search, the first to
fail where the search doubled. WarmupHMC did the same up to 0.3.60, and
changed both limits in 0.3.61 (its commit `52db9d9`).

`max_log_density_rise` (50) sets the rising log-density gate. The gate is read
when a chain has its `n_draws` draws, if these are four or more and the
divergence gate does not restart the chain. The chain then restarts its
warm-up where it is when the log density of the draws rises by more than this
from the mean of their first half to the mean of their second, in units of
`sqrt(dimension / 2)`. It does so at most twice. After that it returns its
draws, and its state says `still_rising`. `Inf` switches the gate off.

`centering_restart_gap` (0.1) sets the centring part of the restart test under
`centering=:adapt`. A window whose scales fit restarts anyway when the control
of a pair cell scores worse than the cell's best candidate by more than this.
The score is the correlation of position and gradient that the selection reads.
A cell is tested only while its control is one of the eleven candidates
`0:0.1:1` and that candidate has a finite score: a cell that starts at
`control=[0.55]` is not tested until a restart has selected a candidate for
it. The window that returns the draws is not tested. `Inf` switches the test
off.

`step_size_rule` is the step-size rule of [`warmuphmc_method`](@ref), where the chain holds another one
than dual averaging. The prototype carries the rule's inputs, other than `target` and what the chain
offers it, as `da_<name>`. `step_size_start` gives their start by the rule's own names, as in
`step_size_start=(; log_step=0.0, told=0)`. With the standard rule it changes a start value and no
name.

`data` is a named tuple of the model's data, for a target that reads them
([`warmuphmc_method`](@ref)). It is the last field of the prototype and an example: a chain's state is
made from a prototype with the data of its fit, as in `merge(prototype, (; data=other))`, whose arrays
may have other lengths. Names, types and numbers of axes are those of the example, and
[`warmuphmc_state`](@ref) refuses other ones by the name of the entry. Without `data` the prototype has
no such field.
"""
function warmuphmc_prototype(::Type{T}, dimension::Integer; n_cells::Integer=0, key=UInt64(0),
        metric::Symbol=:diagonal, max_reflections::Integer=0,
        chain_key=key,
        position=zeros(T, dimension), inverse_mass=ones(T, dimension), control=zeros(T, n_cells),
        n_draws=WARMUPHMC_DEFAULTS.n_draws, n_evaluations=WARMUPHMC_DEFAULTS.n_evaluations,
        recording_target=WARMUPHMC_DEFAULTS.recording_target,
        stepsize_adaptation_limit=WARMUPHMC_DEFAULTS.stepsize_adaptation_limit,
        target_acceptance_rate=WARMUPHMC_DEFAULTS.target_acceptance_rate,
        max_tree_depth=WARMUPHMC_DEFAULTS.max_tree_depth,
        variance_cond_target=WARMUPHMC_DEFAULTS.variance_cond_target,
        max_divergent_fraction=WARMUPHMC_DEFAULTS.max_divergent_fraction,
        max_log_density_rise=WARMUPHMC_DEFAULTS.max_log_density_rise,
        centering_restart_gap=WARMUPHMC_DEFAULTS.centering_restart_gap,
        max_windows=WARMUPHMC_DEFAULTS.max_windows,
        segment_evaluations=WARMUPHMC_DEFAULTS.segment_evaluations,
        segment_length=WARMUPHMC_DEFAULTS.segment_length, centering::Symbol=:fixed,
        halo::Symbol=(centering === :adapt || max_reflections > 0 ? :ring : :online),
        indices=Int[], n_states::Integer=0, record_leaves::Bool=false,
        step_size_rule=dual_averaging, step_size_start=nothing,
        data::Union{Nothing,NamedTuple}=nothing) where {T<:AbstractFloat}
    D = _whmc_depth(max_tree_depth)
    # What the chain carries for its step-size rule, under the rule's own names
    # (`da_mu`). Another rule comes with its own start.
    # A start given for the standard rule changes its values and none of its names.
    da_start = something(step_size_start, (;))
    step_size_rule === dual_averaging && (da_start = merge(
        (; NamedTuple{(:gamma, :kappa, :t0)}(dual_averaging_settings(T))..., _dual_averaging_fields(T)...), da_start))
    da = _held_slots(:da, _check_held(step_size_rule, _STEP_SIZE_RULE, "step-size rule"), da_start,
        _held_given(_STEP_SIZE_RULE))
    d = Int(dimension)
    d > 0 || throw(ArgumentError("the warm-up needs a nonempty position"))
    factor = _pf_enabled(metric) ? (; _pf_initial(T, d, 6)..., pf_variance=ones(T, d)) : (;)
    0 <= max_reflections <= 16 || throw(ArgumentError("max_reflections must lie in 0:16"))
    if max_reflections > 0
        halo === :ring || throw(ArgumentError("reflection fitting needs the window's positions and gradients, halo=:ring"))
        proposal = _WhmcFrameProposal(Int(max_reflections))
        factor = (; factor..., frame_proposal=proposal, reflections=zeros(T, d, proposal.cap), reflection_count=0,
            reflection_active=false, reflection_variance=ones(T, d), window_pending=false,
            (metric === :pathfinder ? (; pf_available=false) : (;))...)
    end
    0 <= n_states <= n_cells || throw(ArgumentError("invalid number of chain states"))
    n_states == 0 || centering === :adapt || throw(ArgumentError("independent shares need adaptive centering"))
    if n_states > 0 && length(control) == n_cells
        control = vcat(control, 1 .- control[end-n_states+1:end])
    end
    inputs = _whmc_inputs(T, d, n_cells + n_states, position, inverse_mass, control)
    segment_length >= 1 && segment_evaluations >= 1 || throw(ArgumentError("rounds need evaluations and trace room"))
    n_draws >= 0 && n_evaluations >= 1 && recording_target >= 1 && max_windows >= 1 ||
        throw(ArgumentError("invalid warm-up counts"))
    0 < target_acceptance_rate < 1 || throw(ArgumentError("target_acceptance_rate must lie in (0, 1)"))
    0 <= max_divergent_fraction <= 1 || throw(ArgumentError("max_divergent_fraction must lie in [0, 1]"))
    max_log_density_rise > 0 || throw(ArgumentError(
        "max_log_density_rise must be positive, in units of sqrt(dimension / 2); Inf switches the rising log-density gate off"))
    centering_restart_gap > 0 || throw(ArgumentError(
        "centering_restart_gap must be positive, a difference of two candidate losses; Inf switches the centring restart test off"))
    variance_cond_target >= 1 || throw(ArgumentError("variance_cond_target must be at least 1"))
    halo in (:ring, :online) || throw(ArgumentError("halo must be :ring or :online"))
    centering in (:fixed, :adapt) || throw(ArgumentError("centering must be :fixed or :adapt"))
    if centering === :adapt
        n_cells > 0 || throw(ArgumentError("centring adaptation needs centring cells"))
        length(indices) == n_cells || throw(DimensionMismatch("one coordinate index per centring cell"))
        halo === :ring || throw(ArgumentError(
            "the online halo keeps no rows to move into a new centring frame; adapt centring with halo=:ring"))
    end
    S, R = Int(segment_length), Int(recording_target)
    vec() = zeros(T, d)
    # The online halo stores no rows; its one-row ring is never read.
    rows = halo === :ring ? R : 1
    online = halo === :online ? (; halo_block_q=vec(), halo_block_g=vec()) : (;)
    # WarmupHMC's candidate grid, 0.0:0.1:1.0, per cell; moments as `_score_leaf`'s.
    adapt = centering === :adapt ? (; centering_acc=zeros(T, (n_cells - n_states) * 11, 8),
        centering_candidates=T.(collect(0.0:0.1:1.0)), centering_indices=Int.(collect(indices)[1:n_cells-n_states]),
        centering_recorded=false, transport_pending=false, pending_control=copy(inputs.control),
        centering_updates=0, centering_rejections=0, roundtrip_tolerance=sqrt(eps(T)),
        centering_restart_gap=T(centering_restart_gap), candidate_tolerance=T(1e-12),
        centering_gap=zero(T), centering_restarts=0) : (;)
    # The names in `da.settings` and `da.fields` are known only when this runs, and a `merge` of two
    # such records has a type the compiler does not know. So the record ends after the second of them,
    # with its type stated, and the rest begins with it: no `merge` here has a first value of unknown
    # type. Such a call is one that a method of another package for a type of its own could take, and
    # loading that package would drop this function's compiled code from the image. The names and
    # their order are those of the one record.
    head = (; control=inputs.control, inverse_mass=inputs.inverse_mass, key, chain_key, step_size=one(T),
       max_depth=D, divergence_threshold=T(1000), position=inputs.position,
       phase=2, segment_evaluations=Int(segment_evaluations), segment_length=S, in_transition=false,
       warmup_depths=zeros(Int, D + 1), sampling_depths=zeros(Int, D + 1), n_draws=Int(n_draws), stepsize_adaptation_limit=Int(stepsize_adaptation_limit),
       recording_target=R, variance_cond_target=T(variance_cond_target),
       max_divergent_fraction=T(max_divergent_fraction), max_gate_restarts=2, max_windows=Int(max_windows),
       max_log_density_rise=T(max_log_density_rise), max_rising_restarts=2, rising_restarts=0,
       still_rising=false, rise_first=zero(T), rise_second=zero(T), log_density_rise=zero(T),
       target_acceptance=T(target_acceptance_rate), da.settings...,
       initial_step_size=T(0.1), log_acceptance_threshold=T(log(0.8)), max_search_iterations=400, search_iterations=0,
       good_leaf_threshold=T(log(1e-2)),
       da.fields...)::NamedTuple
    (; head..., factor...,
       epoch_transitions=0, window_evaluations=0, window_budget=Int(n_evaluations),
       thin=max(1, div(Int(n_evaluations), R)), window_index=0, transitions=0, evaluations=0,
       restart=false, restarts=0, gate_restarts=0, warmup_divergences=0, sampling_divergences=0,
       draw_index=0, variance_cond=T(Inf),
       halo_positions=zeros(T, rows, d), halo_gradients=zeros(T, rows, d), online..., adapt...,
       halo_size=0, halo_slot=1,
       halo_inner=0, halo_triggered=false, halo_written=false, halo_shift_q=vec(), halo_shift_g=vec(),
       halo_sum_q=vec(), halo_sum_qq=vec(), halo_sum_g=vec(), halo_sum_gg=vec(),
       halo_above_g=zeros(Int, d), halo_below_g=zeros(Int, d),
       draws=zeros(T, d, S),
       log_densities=zeros(T, S), _stream_initial(T, d, S)..., _score_initial(T, d)...,
       window_step=T(NaN), previous_window_step=T(NaN),
       initial_step=zero(T), verdict=T[0, NaN, NaN, NaN],
       (record_leaves ? (; leaf_positions=zeros(T, 1 << D, d), leaf_gradients=zeros(T, 1 << D, d),
           energy_errors=zeros(T, 1 << D), leaf_weights=zeros(T, 1 << D)) : (;))...,
       # Last, because the precision of a method is that of the first number of its prototype, and the data
       # may have another one.
       (isnothing(data) ? (;) : (; data))...)
end

"""
    warmuphmc_halo(prototype)

The halo a [`warmuphmc_prototype`](@ref) was built for: `:ring` or `:online`.
"""
warmuphmc_halo(prototype::NamedTuple) = haskey(prototype, :halo_block_q) ? :online : :ring

"""
    warmuphmc_centering(prototype)

Whether a [`warmuphmc_prototype`](@ref) keeps its centring controls (`:fixed`)
or adapts them from WarmupHMC's online leaf evidence (`:adapt`).
"""
warmuphmc_centering(prototype::NamedTuple) = haskey(prototype, :centering_acc) ? :adapt : :fixed

function _whmc_reflection_cap(p)
    proposal = get(p, :frame_proposal, nothing)
    proposal isa _WhmcFrameProposal || return 0
    T, d = eltype(p.position), length(p.position)
    cap = proposal.cap
    1 <= cap <= 16 && warmuphmc_halo(p) === :ring &&
        get(p, :reflections, nothing) isa AbstractMatrix{T} && size(p.reflections) == (d, cap) &&
        get(p, :reflection_variance, nothing) isa AbstractVector{T} && length(p.reflection_variance) == d &&
        get(p, :reflection_count, nothing) isa Int && 0 <= p.reflection_count <= cap &&
        get(p, :reflection_active, nothing) isa Bool && get(p, :window_pending, nothing) isa Bool &&
        (_pf_metric_of(p) === :diagonal || get(p, :pf_available, nothing) isa Bool) ||
        throw(ArgumentError("the prototype lacks the reflection frame for $d coordinates and max_reflections=$cap"))
    cap
end

# A prototype's settings as an exported bundle records them in `export.json`,
# where `WarmupHMCBundle` reads them (`python/rkm_bundle.py`). The two
# thresholds of the later rules can be `Inf`, which JSON has no number for:
# they are written as the state's floats are (`_whmc_json_float`).
# `centering_restart_gap` belongs to a prototype that adapts its centring.
_warmuphmc_settings(prototype::NamedTuple) = (; (n => getproperty(prototype, n) for n in (:n_draws,
        :segment_evaluations, :segment_length, :recording_target, :stepsize_adaptation_limit, :target_acceptance,
        :max_depth, :variance_cond_target, :max_divergent_fraction, :max_windows, :window_budget))...,
    halo=String(warmuphmc_halo(prototype)), centering=String(warmuphmc_centering(prototype)),
    max_log_density_rise=_whmc_json_float(prototype.max_log_density_rise),
    (_pf_metric_of(prototype) === :pathfinder ? (; metric="pathfinder") : (;))...,
    (_whmc_reflection_cap(prototype) > 0 ? (; max_reflections=prototype.frame_proposal.cap) : (;))...,
    (haskey(prototype, :centering_restart_gap) ?
        (; centering_restart_gap=_whmc_json_float(prototype.centering_restart_gap)) : (;))...)

# Layouts of the keys NUTS derives from a transition key.
_whmc_key_hints(key::Union{UInt64,Int64}) = (; tree_key=key, subtree_key=key, choice_key=key)
_whmc_key_hints(key::Tuple) = (; tree_key=key, subtree_key=(key[3], 0), choice_key=zero(eltype(key[4])))

# Every transition takes a row of each replay tape. The tree keeps the
# whole key, and a subtree keeps the third field with a scalar offset.
function _whmc_key_axes!(ctx, key)
    key isa Tuple || return
    _declare_axes!(ctx, :tree_key) do path, i, n
        _EntrySize(_EntryPath(:key, path.fields, path.places), i, n)
    end
    _declare_axes!(ctx, :subtree_key) do path, i, n
        _EntrySize(_EntryPath(:key, (3,), (3,)), i, n)
    end
end

function _whmc_axes!(ctx, prototype, hints, groups)
    _whmc_key_axes!(ctx, prototype.key)
    # Phase vectors, halo changes and the model frame all have one value per
    # coordinate. The mass report and chain summary have fixed field counts.
    other = (:mass, :summary, :refit_control, :trial_control, :leaf_location, :leaf_log_scale)
    _coordinate_axes!(ctx, filter(n -> hints[n] isa AbstractVector && n ∉ other, keys(hints)))
    _declare_axes!((_,i,n) -> 3, ctx, :mass)
    _declare_axes!((_,i,n) -> 9, ctx, :summary)
    haskey(hints, :leaf_location) || return
    cells = _EntrySize(_root_path(:control), 1, length(prototype.control))
    for field in (:leaf_location, :leaf_log_scale)
        _declare_axes!((_,i,n) -> iszero(groups) ? cells : _axis_calculation(:-, cells, groups), ctx, field)
    end
    haskey(hints, :trial_terms) || return
    _coordinate_axes!(ctx, (:refit_control, :trial_control), :control)
    # The number of groups belongs to the centring map of this method.
    d = _EntrySize(_root_path(:position), 1, length(prototype.position))
    for (field, axes) in pairs((; chain_regression=(groups, 8), chain_scores=(11groups, 8),
                                 trial_terms=(d, 4), trial_moments=(d, 5)))
        _declare_axes!((_,i,n) -> axes[i], ctx, field)
    end
end

# The random bindings of a warm-up, each draw of a stream typed for the chain.
# A stream's key is an `Int64`, and no other mode reads one.
function _whmc_randomness(randomness::NamedTuple, prototype::NamedTuple)
    if _draws_from_stream(randomness)
        prototype.key isa Int64 || throw(ArgumentError(
            "the draws of `warmuphmc_randomness(:stream)` read an `Int64` key, and the prototype's key is a " *
            "$(typeof(prototype.key)): build the prototype with `key=0`"))
    elseif prototype.key isa Int64
        throw(ArgumentError("the prototype's key is an `Int64`, the key of a stream: pass " *
            "`randomness=warmuphmc_randomness(:stream)`, or build the prototype without `key`"))
    end
    _typed_randomness(randomness, eltype(prototype.position))
end
# A chain's root key as its prototype holds it: a stream's key is the `Int64`
# with the bits of the integer given, as `random_stream` reads it, and nothing
# but an integer is one.
_whmc_root_key(::Int64, key::Integer) = key % Int64
_whmc_root_key(::Int64, key) = throw(ArgumentError(
    "a chain that draws from a stream (`warmuphmc_randomness(:stream)`) takes an integer for a key, and the one " *
    "given is a $(typeof(key)): pass an integer, as in `key=17`"))
_whmc_root_key(_, key) = key

# What an answer of the frame says of a call's target, from whether the caller
# gave `value_and_gradient` and whether they gave `logdensity`. The frame is
# checked before the target, so a call can have neither or both.
# - `keyword` is the target in the call that an answer shows: the keyword that
#   the caller gave, `logdensity` where they gave both, and
#   `value_and_gradient` where they gave neither.
# - `density` says that the call shown has a log density, which needs its
#   backend with every prototype.
# - `owed` is a sentence for a call that the method refuses for its target
#   next. It says what that refusal says, and it names the call that was
#   refused: an answer may show a call with a target just before the sentence,
#   and "this call" would read as the call shown.
function _frame_target(gradient_given::Bool, density_given::Bool)
    owed = gradient_given != density_given ? "" :
        ". Give `warmuphmc_method` its target as `value_and_gradient` or as `logdensity`, " *
        (density_given ? "and not as both" : "and the call that was refused has neither")
    (; keyword=density_given ? "logdensity" : "value_and_gradient", density=density_given, owed)
end
# The target and the prototype in the call for a prototype that does not adapt.
# A log density brings its backend there, and `_density_backend` is what an
# answer says of it after `lead`.
_frame_free(target) = target.density ? "logdensity, ad_backend, prototype" : "value_and_gradient, prototype"
_density_backend(target, lead) = target.density ?
    "$lead `ad_backend` the backend that differentiates the log density, $_BACKEND_LOADED" : ""
# The call for a prototype without centring cells, which takes neither a frame
# nor a map.
_cell_free_call(target) = "`warmuphmc_method(; $(_frame_free(target)))`" * _density_backend(target, ", with") *
    target.owed

# The call that builds a method for a prototype, in the answer for a keyword
# that the frame replaced. Each kind of prototype has its own: one that adapts
# its centring takes the frame and a backend and no `to_model`, one with fixed
# controls takes the frame's map alone, and one without centring cells takes
# neither. The call has the target that the caller gave (`_frame_target`), and
# with a log density its backend.
function _warmuphmc_frame_call(prototype, to_model, target)
    returned = "with `k` what `centering_kernels` or `brm_centering_kernels` returns"
    if warmuphmc_centering(prototype) === :adapt
        replaced = isnothing(to_model) ? "" : ", in place of `to_model` too"
        differentiated = target.density ? "the log density and the frame's maps" : "the frame's maps"
        return "Give the centring frame as one argument$replaced: " *
            "`warmuphmc_method(; $(target.keyword), prototype, centering=k, ad_backend)`, $returned, and " *
            "`ad_backend` the backend that differentiates $differentiated, $_BACKEND_LOADED" * target.owed
    end
    isempty(prototype.control) && return "The prototype has no centring cells, so the method takes no frame: " *
        _cell_free_call(target)
    "The prototype's centring is fixed, so the method takes the frame's map alone: " *
        "`warmuphmc_method(; $(_frame_free(target)), to_model=k.map)`, $returned" *
        _density_backend(target, ", and") * target.owed
end

# The centring frame of an adaptive warm-up, checked: what `centering_kernels`
# or `brm_centering_kernels` returns, or a named tuple of the same kernels. A
# fixed prototype has its map only. `retired` are keywords the method does not
# take; the four the frame replaced are answered with the new spelling. A
# caller who writes what an answer shows gets a method, and not the next
# refusal: the answer is chosen by the prototype's kind, a prototype that
# adapts its centring is told of `ad_backend` and of what the backend needs
# loaded, and a caller who passed `to_model` is told that the frame takes its
# place. `target` is what the answers say of the call's target
# (`_frame_target`): a caller who gave `logdensity` is not shown
# `value_and_gradient`, which they do not have.
function _warmuphmc_frame(prototype, to_model, centering, retired, target)
    for name in keys(retired)
        name in (:from_model, :geometry, :level, :score) && throw(ArgumentError(
            "warmuphmc_method no longer takes `$name`. " * _warmuphmc_frame_call(prototype, to_model, target)))
        throw(ArgumentError("warmuphmc_method has no keyword `$name`"))
    end
    if warmuphmc_centering(prototype) !== :adapt
        # A prototype without centring cells takes no map either: the method refuses `to_model` for it.
        isnothing(centering) || throw(ArgumentError(isempty(prototype.control) ?
            "the prototype has no centring cells, so the method takes neither `centering` nor `to_model`: " *
            _cell_free_call(target) :
            "the prototype's centring is fixed: pass the frame's map as `to_model=k.map`, and no `centering`"))
        return (; to_model, from_model=nothing, geometry=nothing, score=nothing, level=nothing)
    end
    isnothing(centering) && throw(ArgumentError(
        "the prototype adapts its centring: pass its frame as `centering=k`" *
        (isnothing(to_model) ? "" : " in place of `to_model`") * ", with `k` what " *
        "`centering_kernels` or `brm_centering_kernels` returns, and the backend that differentiates " *
        (target.density ? "the log density and " : "") *
        "the frame's maps as `ad_backend`, $_BACKEND_LOADED" * target.owed))
    isnothing(to_model) || throw(ArgumentError(
        "with `centering=k` the map is the frame's `k.map`: leave `to_model` out"))
    haskey(centering, :score) || throw(ArgumentError(
        "the centring frame has no field `score`, its leaf score where a block has more than one " *
        "cell or a cell is an HSGP weight. Write `score=nothing` if every block has one cell and " *
        "none is an HSGP weight"))
    for name in (:map, :from_model, :geometry)
        get(centering, name, nothing) isa PureKernel || throw(ArgumentError(
            "the centring frame needs the kernel `$name`"))
    end
    centering.score isa Union{Nothing,PureKernel} || throw(ArgumentError(
        "the centring frame's `score` is a kernel or `nothing`"))
    # A level frame without states adapts its pairs only.
    level = get(centering, :level, nothing)
    (; to_model=centering.map, centering.from_model, centering.geometry, centering.score,
       level=isnothing(level) || isempty(level.effect) ? nothing : level)
end

"""
    warmuphmc_method(; value_and_gradient, prototype, to_model=nothing, centering=nothing,
        ad_backend=nothing, randomness=warmuphmc_randomness(), observers=(), inputs=(;),
        step_size_rule=dual_averaging)
    warmuphmc_method(; logdensity, ad_backend, prototype, ...)

The warm-up of WarmupHMC as a [`QuorumMethod`](@ref) whose rounds run up to
`segment_evaluations` gradient evaluations of every chain in lockstep: each
chain follows its own NUTS tree, one leapfrog step per evaluation, and starts
its next transition as soon as its tree ends, with its own windows. `value_and_gradient(position, control) -> (logdensity, gradient)`
is the sampler-frame target: a [`BlackBoxKernel`](@ref), which every form of the
method calls from outside, or a kernel with those two inputs and two results,
which every form has inside, so that no caller supplies it: a [`PureKernel`](@ref),
or what `@kernel` defines, with the inputs and results of its text. Its one
result may also be the tuple of the two, as in `return pair`. The builder
declares the kernel's inputs as vectors of the prototype's element type, and
refuses a kernel whose own declaration does not hold them.
`prototype` is [`warmuphmc_prototype`](@ref)'s exemplar state.

`logdensity` takes the model's log density in the target's place: a kernel of
ReactiveKernels (a `KernelSpec`, or a `PureKernel`) of the position in the
model's own coordinates, with one result. The method maps a chain's position
to these coordinates and adds the log Jacobian where there are centring cells,
and `ad_backend` names the DifferentiationInterface backend that differentiates
the whole, as in `ad_backend=AutoEnzyme()` after
`using DifferentiationInterface, Enzyme`. Emitted JAX differentiates it with
`jax.value_and_grad`. Every form of the method has the target inside, as with a
`PureKernel`.

Where the prototype has `data`, the target reads them: the model is
`logdensity(position, data)`, and a `value_and_gradient` of either kind is
called with `(position, control, data)`. The data are no part of what a chain
carries. They are an input of the method (`method.data`), so one method serves
every dataset of the model: a chain's state takes them from the prototype it is
made from, a compiled round as declared data
(`prepare_julia(program, prototypes; data=method.data)`), and an emitted module
through `bind(data=module.prepare_data(data))`.

The chains of a batch hold one `segment_evaluations`: the method names it as a
`common` quantity of its [`QuorumMethod`](@ref), and a quorum refuses a batch
whose chains were built with different values.

With centring cells and fixed controls, `to_model(position, control) ->
(model_position, log_jacobian)` maps retained draws to the model frame: the
frame's `k.map`. A prototype that adapts its centring takes the whole frame
instead, `centering=k`, where `k` is what [`centering_kernels`](@ref) or
`brm_centering_kernels` returns. The method reads `k.map`, `k.from_model`,
`k.geometry`, `k.score` and, for level walks, `k.level`. `k.score` is the
frame's own leaf score where a block has more than one cell: it scores a
cell's candidates with the gradient with respect to the cell's innovation, so
that the control of no other cell of its block enters. The control of a cell in
another block still enters if that cell's location contains this one. Where
`k.score` is `nothing` every cell is scored as a block of one. A frame written by hand is a named tuple of the same
fields, and one without `score` is refused: write `score=nothing` if every
block has one cell and none is an HSGP weight. At restarts level walks
use retained halo rows for slope and scale selection and whole-chain checks.

A prototype that adapts its centring also names `ad_backend`, the
DifferentiationInterface backend that differentiates the frame's two maps, as
in `ad_backend=AutoEnzyme()` after `using DifferentiationInterface, Enzyme`.
When a chain changes its controls, that derivative takes each retained halo
row's gradient into the new frame without evaluating the target at the row.
The step between rounds checks the target at the chain's current point in
the proposed frame. This is its only call of the target, in the interpreter,
in a compiled Julia step and in the emitted JAX `between`. If the change is
accepted, the chain carries this log density and gradient into the next round.
If it is rejected, the chain keeps those it had.

The moved gradient is correct when the target is the model's log density
at the first result of `k.map(position, control)` plus the log Jacobian
that `k.map` returns second.
A target given as `logdensity` is built so. A `value_and_gradient` of the
caller's own has to be that function of the position and the controls, and
nothing checks it. Emitted JAX differentiates the maps with
`jax.value_and_grad` and does not use the backend, but the method is built with
it. With fixed controls only `logdensity` reads `ad_backend`.

The NUTS is the reactive NUTS with DynamicHMC's
stopping rule, observing every leaf for the halo.

A frame with HSGP cells brings `k.score` too, also where every block has one
cell: an HSGP cell on its scale floor (spectral log scale at or below -110) is
scored with scale 1 and location 0 for every candidate, as
BayesianRegressionModels scores it. A cell that stays on the floor then goes
to `c = 0` at the first selection after more than two trajectories scored it.
A frame written by hand for such cells should bring that score:
`score=nothing` is right only for a frame without HSGP cells. Nothing checks
this. With `score=nothing` the method takes the frame and scores its HSGP
cells without the rule. In single precision the rule needs
`c * |log scale|` below 88.7 (a control below 0.6 at -150, below 0.9 at -110);
past that the cell has no finite loss and keeps its control.

For fresh histories the default rule shares its dual averaging code with
WarmupHMC 0.3.65. The first update gives the proposed log step weight one.
Start a fresh history when upgrading to RKM 0.1.103. At adaptation limits of
0 and 1 the chain skips fitting and uses a step that passed the search, as
in WarmupHMC 0.3.61. See [`warmuphmc_prototype`](@ref) for the restart rule.

A positive `max_reflections` on the prototype adds the adaptive frame of
WarmupHMC 0.3.64. The chain sets `window_pending` at a window boundary and
completes that window in its own step between rounds. This includes any
centring transport. Individual callers of a round must also run the step
when the flag is true. Other chains can continue their own trees.

The method also adopts the following changes to WarmupHMC since 0.3.14, with
and without reflections.

- the whole-chain check of level walks (WarmupHMC 0.3.46);
- the one-sided limit of the diagonal scale (0.3.20): where the recorded
  gradients of a coordinate all have one sign, the refit takes `sqrt(2)` over
  the size of their mean when that is smaller than `sqrt(sd(q) / sd(g))`. A
  coordinate whose positions did not move, and one whose estimate is not
  usable, are refitted as before;
- the rising log-density gate (0.3.31), set by `max_log_density_rise` and read
  when the divergence gate does not restart a chain that returns four draws or
  more;
- the round-trip check of a centring update (0.3.19): an update is refused when
  a recorded point's model coordinates do not come back from the new frame;
- the centring part of the restart test (0.3.44, as 0.3.54 runs it), set by
  `centering_restart_gap`. A cell whose control is none of the eleven
  candidates is not tested.

Known differences from WarmupHMC 0.3.14 in the rules the method has:

- Without reflections a window with fewer than two leaves restarts because the
  halo has no spread to judge the scales by. With reflections the scales fit
  there, as in WarmupHMC, because OnlineStats reports a variance of 1 below
  two observations. A halo is that small with `recording_target=1`, or when at
  most one leaf of a window has an energy error above `log(0.01)`.
- The online halo (`halo=:online`) keeps sums over the leaves picked in the
  current window, where WarmupHMC keeps the last `recording_target` picked
  leaves. Its statistics differ from WarmupHMC's when a window picks more or
  fewer than `recording_target`.
- A chain ends as `exhausted` when it has not returned its draws after
  `max_windows` windows, or when its step-size search fails to cross the
  threshold. Each search makes one initial trial and up to
  `max_search_iterations` further trials (400 by default). WarmupHMC does not
  bound the number of windows, and DynamicHMC raises an error where the search runs out.

The tests compare with WarmupHMC's own code from a diagonal start with and
without reflections.

`observers` and `inputs` are those of [`reactive_nuts_method`](@ref). On a chain the example is the
input's value unless the prototype that a chain's state is made from has a field of the name. The chain
keeps an observer's fields in its state: zero in a new state, and kept from one transition and one round
to the next. An observer may also listen at `observe_chain_start!`, which the chain calls once, before its
first transition, with the `position` that it starts from. In its header an observer may name `step_size`
and `max_depth` of the transition under way, `epoch_transitions` and `restarts`, and a setting of the prototype.

`pieces` are the texts of [`nuts_pieces`](@ref) in place of the chain's own. The warm-up has no `rule`:
it tests a turn by the rule that its pieces are of, which is DynamicHMC's or Stan's, as in
`pieces=nuts_pieces(:stan, :diagonal)`. Pieces of BlackJAX's rule are refused.

`step_size_rule` has another state held in place of the chain's dual averaging (manual: "Adding code to
a sampler"). A rule gives the input `target`, the updates `restart!(step_size)` and `fit!(acceptance)`,
and the values `step` and `average`. Its header may also name `epoch_transitions` and `restarts`. The
prototype is built with the same rule, which carries the rule's other inputs as `da_<name>`
([`warmuphmc_prototype`](@ref)). A rule may hold a state in its own text, also the package's
`dual_averaging`: it gives that state the rule's own values to keep and calls its updates.

The first transition after a search or an adapting restart uses the exact argument to `restart!`.
Changing `step` inside a custom `restart!` no longer changes that transition. The chain takes `step`
after each `fit!`. It selects `average` at the adaptation limit or on an adapting restart, only if
the epoch has had a fit. Define `average` even before the first fit because `ifelse` can evaluate both arms.
"""
function warmuphmc_method(; value_and_gradient::Union{Nothing,BlackBoxKernel,PureKernel,ReactiveKernels.KernelSpec}=nothing,
        logdensity=nothing, prototype::NamedTuple,
        to_model::Union{Nothing,PureKernel}=nothing, centering::Union{Nothing,NamedTuple}=nothing,
        ad_backend=nothing, randomness=warmuphmc_randomness(), pieces=nothing, layers=(), observers=(), inputs=(;),
        step_size_rule=dual_averaging, retired...)
    (; to_model, from_model, geometry, score, level) = _warmuphmc_frame(prototype, to_model, centering, retired,
        _frame_target(!isnothing(value_and_gradient), !isnothing(logdensity)))
    randomness = _whmc_randomness(randomness, prototype)
    T = eltype(prototype.position)
    d = length(prototype.position)
    initial_metric = _pf_metric_of(prototype)
    factor_metric = initial_metric === :pathfinder
    reflect = _whmc_reflection_cap(prototype) > 0
    # Bind the proposal below. Only the numerical frame enters the graph.
    reflect && (prototype = Base.structdiff(prototype, (; frame_proposal=nothing)))
    record = haskey(prototype, :leaf_positions)
    online_halo = warmuphmc_halo(prototype) === :online
    mapped = !isnothing(to_model)
    mapped == !isempty(prototype.control) || throw(ArgumentError("supply to_model exactly when there are centring cells"))
    _check_target_given("warmuphmc_method", value_and_gradient, logdensity, ad_backend, true)
    holds_data = haskey(prototype, :data)
    adapt_centering = warmuphmc_centering(prototype) === :adapt
    adapt_chains = !isnothing(level)
    score_pairs = adapt_centering && !isempty(prototype.centering_indices)
    ns = adapt_chains ? length(level.effect) : 0
    if adapt_centering
        length(prototype.control) == length(prototype.centering_indices) + 2ns ||
            throw(DimensionMismatch("level states need both c and phi"))
        isnothing(ad_backend) && throw(ArgumentError(
            "the prototype adapts its centring: name the backend that differentiates the frame's maps, " *
            "$_BACKEND_LOADED. It takes the retained gradients into a new frame when a chain changes its controls"))
    end
    k = _nuts_kernels(T, :diagonal, :dynamichmc)
    stream = _stream_kernels(T)
    V = Vector{T}
    rk = _typed_kernel
    condition = rk(_halo_condition, :condition; n=Int, sum_q=V, sum_qq=V, sum_g=V, sum_gg=V, inverse_mass=V)
    refit = rk(_halo_refit, :refit; n=Int, sum_q=V, sum_qq=V, sum_g=V, sum_gg=V, shift_g=V,
        above_g=Vector{Int}, below_g=Vector{Int}, inverse_mass=V)
    summarize = rk(_chain_summary, :summary; phase=Int, step_size=T, divergences=Int, count=Int, estimate=V,
        window_step=T, previous_window_step=T)
    left_out = rk(_whmc_left_out, :stopped; verdict=V)
    count_depth = rk(_count_at, :counted; counts=Vector{Int}, depth=Int)
    density_rise = rk(_whmc_rise, :rise; first_sum=T, second_sum=T, limit=Int, position=V)
    target = _chain_target(value_and_gradient, logdensity, to_model, ad_backend, prototype)
    bindings = (; target, kinetic_velocity=k.velocity, drift=k.drift_velocity,
        k.logaddexp, randomness...,
        record_counts=stream.record_counts, stream_blocks=stream.blocks, stream_mass=stream.mass,
        summarize, left_out, halo_condition=condition, halo_refit=refit, count_depth, density_rise)
    reflect && (bindings = (; bindings..., frame_proposal=_proposal_kernel(T, factor_metric),
        shape_change=_shape_kernel(T, factor_metric)))
    mapped && (bindings = (; bindings..., to_model))
    # The chain holds its step-size rule as `da = dual_averaging(...)`. Another
    # rule (`step_size_rule`) is bound under that name, and the prototype carries
    # its inputs as `da_<name>` (`warmuphmc_prototype(...; step_size_rule, step_size_start)`).
    # The prototype is the one of this rule, whichever rule it is.
    _check_held(step_size_rule, _STEP_SIZE_RULE, "step-size rule")
    _check_carried(:da, step_size_rule, prototype, _held_given(_STEP_SIZE_RULE), "step-size rule",
        "warmuphmc_prototype(...; step_size_rule=$(step_size_rule.name), step_size_start=(; ...))")
    step_size_rule === dual_averaging ||
        (bindings = (; bindings..., dual_averaging=_held_binding(:dual_averaging, step_size_rule, _STEP_SIZE_RULE)))
    if adapt_centering
        # A frame with a block of more than one cell or with HSGP cells brings its own score.
        score_observation = isnothing(score) ?
            _leaf_score_kernel(T, adapt_chains ? _cdar_score_pairs : _score_leaf) : score
        n = length(prototype.control)
        bindings = (; bindings..., model_geometry=geometry, score_observation, from_model,
            select_window=rk(adapt_chains ? _cdar_select_pairs : _select_window, :selected; acc=Matrix{T}, control=V, candidates=V),
            controls_changed=rk(_controls_changed, :changed; selected=V, control=V),
            all_finite=rk(_all_finite, :finite; position=V, gradient=V),
            roundtrip_holds=rk(_roundtrip, :holds; before=V, after=V, tolerance=T),
            transport_gradient=rk(_centering_transport(to_model, from_model, ad_backend), :moved_gradient;
                position=V, old_gradient=V, old_control=V, new_control=V),
            centering_loss_gap=rk(_centering_gap, :gap; acc=Matrix{T}, control=V, candidates=V,
                tolerance=T))
    end
    if adapt_chains
        bindings = (; bindings..., _cdar_selection_kernels(level, T)...)
    end
    z = zero(T)
    hints = (; momentum=zeros(T, d), logdensity=z, gradient=zeros(T, d), velocity=zeros(T, d),
        # Both conditional products in _pf_products preserve the vector layout.
        (factor_metric || reflect ? (; pulled_gradient=zeros(T, d), pushed_velocity=zeros(T, d)) : (;))...,
        (reflect ? (; next_diagonal=zeros(T, d), next_variance=zeros(T, d),
            next_reflections=zero(prototype.reflections), next_count=0, next_frame=1, marginal=z, improvement=z,
            shape_evidence=z,
            (factor_metric ? (; next_pf=zeros(T, d)) : (;))...,
            (adapt_centering ? (; moved_positions=zero(prototype.halo_positions),
                moved_gradients=zero(prototype.halo_gradients)) : (;))...) : (;))...,
        momentum0=zeros(T, d), _whmc_key_hints(prototype.key)..., mass=zeros(T, 3), summary=zeros(T, 9),
        model_position=zeros(T, d), model_jacobian=z, forward=false, signed_step=z,
        halo_q_delta=zeros(T, d), halo_g_delta=zeros(T, d), halo_q_added=zeros(T, d), halo_g_added=zeros(T, d),
        halo_q_dropped=zeros(T, d), halo_g_dropped=zeros(T, d),
        # The chain holds the moved sums whether or not its centring adapts, and
        # their mean and spread are quantities of every build.
        moved_shift_q=zeros(T, d), moved_shift_g=zeros(T, d), moved_sum_q=zeros(T, d),
        moved_sum_qq=zeros(T, d), moved_sum_g=zeros(T, d), moved_sum_gg=zeros(T, d),
        (record ? (; zero_weight=z, stay_probability=z, old_row=0, new_row=0) : (;))...,
        (adapt_chains ? (; chain_regression=zeros(T, ns, 8), chain_scores=zeros(T, ns*11, 8),
            trial_terms=zeros(T, d, 4), trial_moments=zeros(T, d, 5),
            refit_control=zero(prototype.control), trial_control=zero(prototype.control),
            trial_count=0, row_index=0, choice=0, chain_groups=0, trial_options=4) : (;))...,
        (adapt_centering ? (; leaf_model=zeros(T, d), leaf_jacobian=z,
            leaf_location=zeros(T, length(prototype.control)-ns),
            leaf_log_scale=zeros(T, length(prototype.control)-ns), leaf_group=z,
            row_position=zeros(T, d), row_gradient=zeros(T, d), row_model=zeros(T, d), row_jacobian=z,
            moved_position=zeros(T, d), moved_gradient=zeros(T, d),
            moved_model=zeros(T, d), moved_jacobian=z, moved_returns=false,
            recovered_model=zeros(T, d), recovered_jacobian=z, point_returns=false,
            moved_q_delta=zeros(T, d), moved_g_delta=zeros(T, d), moved_above_g=zeros(Int, d),
            moved_below_g=zeros(Int, d), moved_finite=false,
            current_model=zeros(T, d), current_jacobian=z, moved_point=zeros(T, d),
            point_value=z, point_gradient=zeros(T, d), point_finite=false) : (;))...)
    ctx = MethodSource(; inputs=prototype, hints)
    _whmc_axes!(ctx, prototype, hints, ns)
    # An input that an extension adds is given by its example, as in
    # `inputs=(; limit=0.5)`, and comes behind the fields of the prototype
    # (kernel_extensions.jl).
    added = _chain_examples(T, inputs)
    _add_inputs!(ctx, added)
    # The chain names the phase point `point`. Its step-size search starts every
    # trial from `left`, the trajectory's left end, which no tree uses meanwhile.
    groups = (; point=_POINT, left=_SEARCH_START, ring=(; position=:halo_positions, gradient=:halo_gradients),
        diagonal_mass=:inverse_mass)
    # The chain listens at the two points of NUTS (`observe_initial!`, `observe_leaf!`),
    # before any extension does, and names a third, its own start
    # (`_NUTS_CHAIN_POINTS`). Of the fields of the prototype a header names
    # what the chain offers, which is the step size and the depth limit of the
    # transition under way and what the chain offers its step-size rule, and
    # the settings of the prototype (`_chain_settings`).
    # Every other field is the chain's state.
    chain = reflect ? (_whmc_chain, _whmc_reflection_window) : (_whmc_chain,)
    specs = _nuts_method_pieces(:dynamichmc, :diagonal, chain; pieces, layers, observers,
        offered=(_NUTS_CHAIN_OFFERED..., _STEP_SIZE_RULE.offered...), points=_NUTS_CHAIN_POINTS, added=keys(added),
        ruled=false)
    phase = holds_data ? _data_phasepoint : euclidean_phasepoint
    phases = (; z=phase)
    if factor_metric || reflect
        groups = _pf_groups(groups)
        bindings = (; bindings..., leapfrog! = _factor_leapfrog!)
        mass = reflect ? (factor_metric ? _combined_mass : _reflection_mass) : _pf_mass
        products = reflect ? (factor_metric ? _combined_products : _reflection_products) : _pf_products
        phases = (; pf_mass=mass, pf_base=phase, pf_products=products)
    end
    settings = _chain_settings(warmuphmc_prototype, prototype, specs, groups)
    kept = _kept_fields(prototype, settings)
    # The chain has no `rule`: it tests a turn by the rule that its pieces are of.
    # Keep the new choices under the existing name. Each top-level
    # constant reserves a name that an extension could otherwise use.
    # A record here also changes the order of the packed records in
    # the original diagonal program, so keep this choice a scalar.
    mode = reflect ? (factor_metric ? :combined : :reflections) : initial_metric
    constants = (; _nuts_constants(:dynamichmc, :diagonal; record, observe=true,
            zero_turns=_zero_turns(specs, :dynamichmc))...,
        mapped, online_halo, adapt_centering, score_pairs, adapt_chains, holds_data,
        factor_metric=mode)
    # The text writes a row of the ring and a draw where its rule says so, in a
    # branch. Under `vmap` a branch selects each array it writes whole, so these
    # three are stored after their branches (`stored_outside.jl`).
    stored_outside = (:halo_positions, :halo_gradients, :draws)
    # A centring update moves the halo between rounds (`transport!`), for the
    # chains whose `transport_pending` is set.
    boundary = reflect ? :close_window! : :transport!
    round, between = (adapt_centering || reflect) ?
        kernel_method(ctx, specs, (:round!, boundary); bindings, groups, constants, phases, kept, settings,
            stored_outside) :
        (kernel_method(ctx, specs, :round!; bindings, groups, constants, phases, kept, settings, stored_outside), nothing)
    prototypes = method_prototypes(ctx)
    # A round is the same number of evaluations in every chain of a batch.
    QuorumMethod(round, _centering_admission(T); summary=:summary, verdict=:verdict,
        phases=WARMUPHMC_PHASES, statuses=CENTERING_STATUSES, prototypes,
        between, between_when=reflect ? :window_pending : (isnothing(between) ? nothing : :transport_pending),
        common=(:segment_evaluations,), data=holds_data ? (:data,) : (), inputs=added,
        extension_fields=_extension_fields(ctx, prototypes))
end

"""
    warmuphmc_state(method, prototype; key, position, inverse_mass, control=prototype.control)
    warmuphmc_state(method, prototype; key, start, control=prototype.control)

One chain's initial state from WarmupHMC's `init = (; position, squared_scale)`,
with `key` as the chain's root key:
the start position and the diagonal of the initial covariance as inverse mass.
Position, inverse mass and control must match the prototype's vector shapes.
The chain owns its copies of those inputs. The `data` of the prototype it
holds as they are, so the chains of a fit share one dataset. Data of another
kind than the method was built with are refused.
The first round evaluates the target there and runs the initial step-size search.
Alternatively pass the complete usable `start` from [`pathfinder_start_method`](@ref), built for
the prototype's metric. A prototype with `metric=:pathfinder` needs the complete start.
"""
function warmuphmc_state(method::QuorumMethod, prototype::NamedTuple; key, position=nothing,
        inverse_mass=nothing, start=nothing, control=prototype.control)
    T = eltype(prototype.position)
    if isnothing(start)
        _pf_metric_of(prototype) === :pathfinder && throw(ArgumentError(
            "metric=:pathfinder requires a complete start from pathfinder_start_method with the same metric"))
        isnothing(position) && throw(UndefKeywordError(:position))
        isnothing(inverse_mass) && throw(UndefKeywordError(:inverse_mass))
        factor = (;)
    else
        isnothing(position) && isnothing(inverse_mass) ||
            throw(ArgumentError("give either start or position and inverse_mass"))
        factor = _pf_start(prototype, start)
        position, inverse_mass = start.position, start.inverse_mass
    end
    inputs = _whmc_inputs(T, length(prototype.position), length(prototype.control),
        position, inverse_mass, control)
    # Local workspace starts at zero; every local is written before it is read.
    _whmc_check_inputs(method, prototype)
    _whmc_start(method, merge(_whmc_workspace(method), _whmc_added(method, prototype), inputs, factor,
        (; chain_key=_whmc_root_key(prototype.chain_key, key))))
end
# The state of one chain from `values`: its own copies, and the data of its fit as they are.
function _whmc_start(method::QuorumMethod, values::NamedTuple)
    foreach(name -> _check_data(method, name, values[name]), method.data)
    graph = method.method.graph
    sources = (q.name for q in graph.quantities if q.kernel === nothing)
    MethodState(graph; (n => n in method.data ? values[n] : deepcopy(values[n]) for n in sources)...)
end

# The method's layout exemplars, zeroed: they may hold uninitialized memory, and
# an export must not depend on it.
_whmc_workspace(method::QuorumMethod) = map(_whmc_zero, method.prototypes)

# A chain's values are the prototype's, over that zeroed workspace. An input of
# the method that the prototype lacks would therefore start at zero without a
# word. The inputs are the fields of the prototype that the method was built
# with, and the graph keeps a layout for every other value. An input that an
# extension added is no field of that prototype: the method keeps the example
# that its builder was given (`_whmc_added`).
function _whmc_check_inputs(method::QuorumMethod, prototype::NamedTuple)
    graph = method.method.graph
    # A graph entry can belong to an observer. Only a source supplied by
    # the chain's own prototype identifies a Pathfinder factor. Fixed dense
    # chains share this check and have a matrix as their inverse mass.
    factor = !isnothing(graph.entry_types) && haskey(graph.entry_types, :pf_active) &&
        !haskey(method.inputs, :pf_active)
    dense = method.prototypes.inverse_mass isa AbstractMatrix
    cap = method.between_when === :window_pending ? size(method.prototypes.reflections, 2) : 0
    ((!haskey(prototype, :inverse_mass) || dense == (prototype.inverse_mass isa AbstractMatrix)) &&
        (dense || factor == (_pf_metric_of(prototype) === :pathfinder)) &&
        cap == _whmc_reflection_cap(prototype)) ||
        throw(ArgumentError("the warm-up method and prototype must have the same metric"))
    isnothing(graph.layouts) && return
    lacking = Symbol[q.name for q in graph.quantities
        if q.kernel === nothing && !haskey(graph.layouts, q.name) && !haskey(prototype, q.name) &&
            !haskey(method.inputs, q.name)]
    isempty(lacking) || throw(ArgumentError(
        "the prototype has no `$(first(lacking))`, which is an input of this method. A chain's state takes every " *
        "input from the prototype, and what the prototype lacks would start at zero: give the prototype that the " *
        "method was built with"))
end
# The prototype with the inputs that an extension added. Each has the example
# that the method's builder was given, as its value in every chain. A caller
# who wants another value in one chain puts a field of the name into the
# prototype that the chain's state is made from: the chain takes it as an entry
# takes an input that an extension added (`_as_example`), at the type of the
# method's exemplar. A real number for a floating-point input takes the
# method's precision, so that a chain's state has no double where the method
# has none, and a value of another kind is refused. The chain's own fields are
# taken as they are.
function _whmc_added(method::QuorumMethod, prototype::NamedTuple)
    # Validation has read the build setting. A record field such as
    # frame.proposal can share its flattened name and must start at zero.
    if get(prototype, :frame_proposal, nothing) isa _WhmcFrameProposal
        prototype = Base.structdiff(prototype, (; frame_proposal=nothing))
    end
    isempty(method.inputs) && return prototype
    names = keys(method.inputs)
    merge(prototype, NamedTuple{names}(map(names) do name
        haskey(prototype, name) || return method.inputs[name]
        _as_example(name, typeof(method.prototypes[name]), prototype[name])
    end))
end
_whmc_zero(x::Union{Number,AbstractArray{<:Number}}) = zero(x)
_whmc_zero(x) = x

# The keys of a chain that draws from a stream are `Int64`, as its counts are,
# so the spec knows them by name.
const _WHMC_STREAM_KEYS = (:key, :chain_key, :sampling_key, :tree_key, :subtree_key, :choice_key)
_whmc_spec_value(x::UInt64) = (; kind="key")
_whmc_spec_value(x::Bool) = (; kind="bool", value=x)
_whmc_spec_value(x::Integer) = (; kind="int", value=Int(x))
_whmc_spec_value(x::AbstractFloat) = (; kind="float", value=_whmc_json_float(x))
function _whmc_spec_value(x::AbstractArray)
    kind = eltype(x) === Bool ? "bool" : eltype(x) <: Integer ? "int" : "float"
    value = kind == "float" ? _whmc_json_float.(x) : x
    allequal(x) && !isempty(x) ? (; kind, shape=collect(size(x)), fill=first(value)) :
        isempty(x) ? (; kind, shape=collect(size(x)), fill=kind == "float" ? 0.0 : 0) :
        (; kind, shape=collect(size(x)), values=vec(permutedims(value, ndims(x):-1:1)))
end
_whmc_json_float(x) = isfinite(x) ? Float64(x) : isnan(x) ? "nan" : x > 0 ? "inf" : "-inf"

"""
    warmuphmc_state_spec(method)

A JSON-ready description of every carried quantity of `method`, in order, with
`prototype`'s values where it has them:
its kind (`key`, `stream_key`, `bool`, `int`, `float`), shape and value (`fill` for a constant
array, `values` in row-major order otherwise). A `stream_key` is the `Int64` key
of a chain whose draws are kernels (`warmuphmc_randomness(:stream)`). Python's
`rkm_warmuphmc.warmuphmc_state` builds a chain's state from it, so the Julia
prototype stays the one source of the warm-up's settings.
"""
warmuphmc_state_spec(method::QuorumMethod, prototype::NamedTuple) =
    let workspace = (_whmc_check_inputs(method, prototype); _whmc_workspace(method)),
            stream = prototype.key isa Int64, prototype = _whmc_added(method, prototype)
        # A key of a stream is known by its name. An input that an extension
        # added is none under any name: the warm-up has no `sampling_key`, so
        # an extension may add one.
        [merge((; name=String(n)), stream && n in _WHMC_STREAM_KEYS && !haskey(method.inputs, n) ?
                (; kind="stream_key") :
            _whmc_spec_value(n in keys(prototype) ? prototype[n] : workspace[n]))
         for n in warmuphmc_carried(method)]
    end

"""
    warmuphmc_carried(method)

The quantities a chain keeps between rounds: what the prototype names, the
target evaluation at the current point, and the locals that a round reads before
it writes them, which are the NUTS tree a round can end inside of. They are the
resolved quorum module's entry (`jax_source(method, carried)`). Every other
local is scratch of one round. JAX would copy it for every chain in every round.
A field of an observer, of a layer or of a step-size rule that the caller gave
is no scratch: it is carried whether a round reads it or not, if it is a real
number or an array of them.
The data of the method (`method.data`) are an input of a round that no chain
carries, and are not among them.
"""
function warmuphmc_carried(q::QuorumMethod)
    graph = q.method.graph
    sources = Tuple(x.name for x in graph.quantities if x.kernel === nothing)
    entry = (sources..., :logdensity, :gradient)
    carried(names) = Tuple(n for n in names if n ∉ q.data)
    isnothing(graph.layouts) && return carried(entry)
    read = union!(_entry_reads(q.method, entry, entry), (:logdensity, :gradient),
        _entry_reads(MethodSpec(graph, Sequence()), entry, (q.summary,)))
    isnothing(q.between) || union!(read, _entry_reads(MethodSpec(graph, q.between), entry, entry))
    carried(n for n in entry if !haskey(graph.layouts, n) || n in read || n in q.extension_fields)
end
