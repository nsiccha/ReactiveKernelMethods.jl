@kernel _empty_accumulator(control, candidates) = begin
    accumulator = zeros(eltype(control), length(control) * length(candidates), 8)
end

@kernel _score_draw(acc, position, gradient, control, geometry, indices, candidates) = begin
    q = repeat(position[indices]; outer=length(candidates))
    g = repeat(gradient[indices]; outer=length(candidates))
    c = repeat(control; outer=length(candidates))
    t = repeat(candidates; inner=length(control))
    location = repeat(geometry[1]; outer=length(candidates))
    log_scale = repeat(geometry[2]; outer=length(candidates))
    candidate_q, candidate_g, log_jacobians = candidate_observations(q, g, c, t, location, log_scale)
    weights = ones(eltype(control), length(q))
    new_group = one(eltype(control))
    updated = moment_update(acc, candidate_q, candidate_g, log_jacobians, weights, new_group)
    return updated
end

@kernel _select_window(acc, control, candidates) = begin
    losses = candidate_losses(acc, zero(eltype(control)))
    by_cell = reshape(losses, length(control), length(candidates))
    selected = select_controls(by_cell, candidates, control)
end

@traceable function _record_column(buffer, column, index)
    result = copy(buffer)
    # JAX traces the body of a zero-trip method loop. Its zero-column history
    # or draw buffer must therefore also admit tracing the recording kernel.
    if size(buffer, 2) > 0
        for i in eachindex(column)
            result[i, index] = column[i]
        end
    end
    result
end
@kernel _record(buffer, column, index) = begin
    recorded = _record_column(buffer, column, index)
end
@traceable function _record_entry(buffer, value, index)
    result = copy(buffer)
    if length(buffer) > 0
        result[index] = value
    end
    result
end
@kernel _record_value(buffer, value, index) = begin
    recorded = _record_entry(buffer, value, index)
end
@kernel _at_window_end(step_index, window_length) = begin
    at_end = step_index == window_length
end
@kernel _count_divergent(count, divergent) = begin
    updated_count = count + divergent
end

# Phase codes of one chain. The emitted module exports the same labels.
const CENTERING_PHASES = ("warming", "terminal", "sampling", "completed", "exhausted")
@kernel _is_warming(phase) = begin
    flag = phase == 1
end
@kernel _is_terminal(phase) = begin
    flag = phase == 2
end
@kernel _is_sampling(phase) = begin
    flag = phase == 3
end
@kernel _is_active(phase) = begin
    flag = phase <= 3
end
@kernel _is_adapting(phase) = begin
    flag = phase <= 2
end

# Welford moments of one window's sampler-frame positions and gradients.
# Columns: count, mean position, centred position sum of squares, mean
# gradient, centred gradient sum of squares.
@kernel _empty_window(model_position) = begin
    moments = zeros(eltype(model_position), length(model_position), 5)
end
@traceable function _window_moments(moments, position, gradient)
    result = copy(moments)
    for i in eachindex(position)
        n = moments[i, 1] + 1
        dq = position[i] - moments[i, 2]
        dg = gradient[i] - moments[i, 4]
        mean_q = moments[i, 2] + dq / n
        mean_g = moments[i, 4] + dg / n
        result[i, 1] = n
        result[i, 2] = mean_q
        result[i, 3] = moments[i, 3] + dq * (position[i] - mean_q)
        result[i, 4] = mean_g
        result[i, 5] = moments[i, 5] + dg * (gradient[i] - mean_g)
    end
    result
end
@kernel _update_window(moments, position, gradient) = begin
    updated = _window_moments(moments, position, gradient)
end

# WarmupHMC's marginal-scale restart test (`_linear_restart_condition` over
# `_halo_restart_scales!`): in the frame of the metric the window started with,
# each coordinate's scale is sqrt(sd(q) / sd(g)); the condition is the ratio of
# the largest to the smallest. A metric that fits gives scales of about one.
@traceable function _scale_condition(moments, inverse_mass)
    T = eltype(moments)
    lo = convert(T, Inf)
    hi = zero(T)
    bad = zero(T)
    for i in eachindex(inverse_mass)
        scale = sqrt(sqrt(moments[i, 3] / moments[i, 5]) / inverse_mass[i])
        if isfinite(scale)
            if scale > 0
                lo = min(lo, scale)
                hi = max(hi, scale)
            else
                bad = one(T)
            end
        else
            bad = one(T)
        end
    end
    condition = hi / lo
    if moments[1, 1] < 2
        bad = one(T)
    end
    if bad > 0
        condition = convert(T, Inf)
    end
    condition
end
@kernel _window_condition(moments, inverse_mass) = begin
    condition = _scale_condition(moments, inverse_mass)
end
# A sampling round is judged against the frozen metric it sampled with.
@kernel _sampling_condition(moments, tuned) = begin
    condition = _scale_condition(moments, tuned[2])
end

@traceable function _next_warm_phase(index, condition, adaptive, max_windows, target)
    phase = 1
    if index >= max_windows
        phase = 5
    end
    if adaptive
        if condition < target
            phase = 2
        end
    else
        if index >= max_windows
            phase = 2
        end
    end
    phase
end
@kernel _warm_decision(window_index, condition, adaptive, max_windows, target, history) = begin
    next_index = window_index + 1
    next_phase = _next_warm_phase(next_index, condition, adaptive, max_windows, target)
    next_history = _record_entry(history, condition, next_index)
    return next_phase, next_index, next_history
end

# A converged adaptive chain keeps its controls, as WarmupHMC re-selects only at
# windows that restart. A fixed schedule selects at every window.
@traceable function _choose_control(selected, control, phase, adaptive)
    result = copy(control)
    if phase == 1
        result = copy(selected)
    end
    if !adaptive
        result = copy(selected)
    end
    result
end
@kernel _next_control(selected, control, phase, adaptive) = begin
    next = _choose_control(selected, control, phase, adaptive)
end

@traceable function _after_terminal(n_draws)
    phase = 4
    if n_draws > 0
        phase = 3
    end
    phase
end
@kernel _terminal_decision(n_draws) = begin
    next_phase = _after_terminal(n_draws)
end
# As WarmupHMC, a round that keeps draws is tested too, except the one that
# reaches `n_draws`: a failing round restarts warm-up where the chain is.
@traceable function _after_sampling(draw_index, n_draws, condition, adaptive, target)
    phase = 3
    restart = false
    if draw_index >= n_draws
        phase = 4
    else
        if adaptive
            if condition >= target
                restart = true
            end
        end
    end
    return phase, restart
end
@kernel _sampling_decision(draw_index, n_draws, condition, adaptive, target) = begin
    decided = _after_sampling(draw_index, n_draws, condition, adaptive, target)
    next_phase = decided[1]
    restart = decided[2]
    return next_phase, restart
end
@traceable function _restart_phase(index, max_windows)
    phase = 1
    if index >= max_windows
        phase = 5
    end
    phase
end
@kernel _restart_record(window_index, condition, max_windows, history, restarts) = begin
    next_index = window_index + 1
    next_phase = _restart_phase(next_index, max_windows)
    next_history = _record_entry(history, condition, next_index)
    next_restarts = restarts + 1
    no_draws = 0
    no_divergences = 0
    return next_phase, next_index, next_history, next_restarts, no_draws, no_divergences
end
@kernel _is_scoring(phase) = begin
    flag = (phase == 1) | (phase == 3)
end

@traceable function _record_retained(draws, densities, index, divergences, column, density, divergent)
    result = copy(draws)
    next_densities = copy(densities)
    next_index = index
    next_divergences = divergences
    if size(draws, 2) > 0
        if index < size(draws, 2)
            for i in eachindex(column)
                result[i, index + 1] = column[i]
            end
            next_densities[index + 1] = density
            next_index = index + 1
            next_divergences = divergences + divergent
        end
    end
    return result, next_densities, next_index, next_divergences
end
@kernel _record_draw(draws, densities, index, divergences, model_position, logdensity, log_jacobian, divergent) = begin
    recorded = _record_retained(draws, densities, index, divergences, model_position,
        logdensity - log_jacobian, divergent)
    new_draws = recorded[1]
    new_densities = recorded[2]
    new_index = recorded[3]
    new_divergences = recorded[4]
    return new_draws, new_densities, new_index, new_divergences
end

# WarmupHMC's log-mass estimate (`_log_mass_estimate`): the mean model-frame log
# density of the retained draws plus sum(log sd) over their coordinates, with
# no estimate at ten draws or fewer. Its standard error here is from batch means
# (at most 20 batches), where WarmupHMC divides the log density's sd by its ESS.
@traceable function _log_mass(draws, densities, count)
    T = eltype(draws)
    n = size(draws, 2)
    log_mass = convert(T, NaN)
    error = convert(T, NaN)
    if count > 10
        k = convert(T, count)
        mean_density = sum(densities[j] for j in 1:n if j <= count) / k
        means = [sum(draws[i, j] for j in 1:n if j <= count) / k for i in axes(draws, 1)]
        squares = [sum((draws[i, j] - means[i])^2 for j in 1:n if j <= count) for i in axes(draws, 1)]
        log_volume = sum(log.(squares ./ (k - 1))) / 2
        log_mass = mean_density + log_volume
        size_of_batch = max(1, div(count, 20))
        batches = min(20, div(count, size_of_batch))
        batch_means = [sum(densities[j] for j in 1:n if (j > (b - 1) * size_of_batch) & (j <= b * size_of_batch)) / size_of_batch for b in 1:20]
        nb = convert(T, batches)
        mean_batch = sum(batch_means[b] for b in 1:20 if b <= batches) / nb
        spread = sum((batch_means[b] - mean_batch)^2 for b in 1:20 if b <= batches) / (nb - 1)
        error = sqrt(spread / nb)
    end
    [log_mass, error]
end
@kernel _mass_estimate(draws, densities, count) = begin
    estimate = _log_mass(draws, densities, count)
end

# Summary row per chain for the quorum: phase, step size, divergent fraction of
# the retained draws, log mass, its standard error, whether the chain keeps draws.
@traceable function _summarize(phase, step_size, divergences, count, estimate)
    T = eltype(estimate)
    keeps = zero(T)
    if phase == 4
        keeps = one(T)
    end
    if phase == 3
        if count > 0
            keeps = one(T)
        end
    end
    fraction = zero(T)
    if count > 0
        fraction = convert(T, divergences) / convert(T, count)
    end
    [convert(T, phase), convert(T, step_size), fraction, estimate[1], estimate[2], keeps]
end
@kernel _chain_summary(phase, tuned, divergences, count, estimate) = begin
    summary = _summarize(phase, tuned[1], divergences, count, estimate)
end

"""
    adaptive_centering_method(; to_model, from_model, log_jacobian, geometry,
        sampler_init, sampler_step, sampler_tuning)

Construct the online centring warm-up as a [`QuorumMethod`](@ref): one per-chain
round of `window_length` transitions, run in lockstep over a batch of chains.
The pure RK kernels have interfaces `(position, control) -> model_position`,
`(model_position, control) -> position`, `(position, control) -> log_jacobian`
and `model_position -> (location, log_scale)`. Geometry is in the model frame
and lists one entry per adapted cell.

The sampler is opaque:
`init(key, position, control, window_length, step_size, inverse_mass) -> sampler_state`,
`step(key, sampler_state, control, adapting, window_end) ->
(key, sampler_state, position, gradient, logdensity, divergent)` and
`tuning(sampler_state) -> (step_size, inverse_mass)`. It owns NUTS and its
linear tuning; each window starts from the step size and metric the previous
window ended with. Each transition supplies one retained draw to the shared
centring scorer.

Each chain moves through its own phases (`CENTERING_PHASES`): centring windows,
one terminal tuning window, sampling with adaptation frozen, then completed (or
exhausted, when an adaptive chain spends `max_windows` windows without
completing). An adaptive chain's window converges when the window's draws fit
the metric it started with (WarmupHMC's marginal-scale condition below
`variance_cond_target`); a converged chain keeps its controls. As in WarmupHMC,
every sampling round but the one that reaches `n_draws` is tested against the
frozen metric too: a failing round restarts warm-up where the chain is, drops
the retained draws, selects controls from that round's evidence and counts as a
window. A fixed schedule runs exactly `max_windows` windows, selects controls
at each and never restarts. Model-frame draws are independent of subsequent
controls. See [`run!`](@ref) for the quorum.
"""
function adaptive_centering_method(; to_model::PureKernel, from_model::PureKernel,
        log_jacobian::PureKernel, geometry::PureKernel, sampler_init::BlackBoxKernel,
        sampler_step::BlackBoxKernel, sampler_tuning::BlackBoxKernel,
        float_type::Type{T}=Float64, streaming::Bool=false) where {T<:AbstractFloat}
    vector, matrix = Vector{T}, Matrix{T}
    kernel(spec, want, types) = PureKernel(spec; have=Tuple(keys(types)), want, types)
    empty = kernel(_empty_accumulator, :accumulator, (control=vector, candidates=vector))
    score = kernel(_score_draw, :updated, (acc=matrix, position=vector, gradient=vector, control=vector,
        geometry=Tuple{vector, vector}, indices=Vector{Int}, candidates=vector))
    select = kernel(_select_window, :selected, (acc=matrix, control=vector, candidates=vector))
    record = kernel(_record, :recorded, (buffer=matrix, column=vector, index=Int))
    at_end = kernel(_at_window_end, :at_end, (step_index=Int, window_length=Int))
    count_divergent = kernel(_count_divergent, :updated_count, (count=Int, divergent=Bool))
    flag(spec) = kernel(spec, :flag, (phase=Int,))
    empty_window = kernel(_empty_window, :moments, (model_position=vector,))
    update_window = kernel(_update_window, :updated, (moments=matrix, position=vector, gradient=vector))
    condition = kernel(_window_condition, :condition, (moments=matrix, inverse_mass=vector))
    warm_decision = kernel(_warm_decision, (:next_phase, :next_index, :next_history),
        (window_index=Int, condition=T, adaptive=Bool, max_windows=Int, target=T, history=vector))
    next_control = kernel(_next_control, :next, (selected=vector, control=vector, phase=Int, adaptive=Bool))
    terminal_decision = kernel(_terminal_decision, :next_phase, (n_draws=Int,))
    sampling_condition = kernel(_sampling_condition, :condition, (moments=matrix, tuned=Tuple{T, vector}))
    sampling_decision = kernel(_sampling_decision, (:next_phase, :restart),
        (draw_index=Int, n_draws=Int, condition=T, adaptive=Bool, target=T))
    restart_record = kernel(_restart_record, (:next_phase, :next_index, :next_history,
        :next_restarts, :no_draws, :no_divergences),
        (window_index=Int, condition=T, max_windows=Int, history=vector, restarts=Int))
    record_draw = kernel(_record_draw, (:new_draws, :new_densities, :new_index, :new_divergences),
        (draws=matrix, densities=vector, index=Int, divergences=Int, model_position=vector,
         logdensity=T, log_jacobian=T, divergent=Bool))
    mass = kernel(_mass_estimate, :estimate, (draws=matrix, densities=vector, count=Int))
    stream = streaming ? _stream_kernels(T) : nothing
    summarize = kernel(_chain_summary, :summary, (phase=Int, tuned=Tuple{T, vector},
        divergences=Int, count=Int, estimate=vector))
    sources = (:key, :model_position, :control, :indices, :candidates, :window_length,
        :n_draws, :max_windows, :adaptive, :variance_cond_target, :draws, :log_densities,
        :control_history, :condition_history, :draw_index, :window_index, :step_index,
        :phase, :position, :gradient, :logdensity, :divergent, :warmup_divergences,
        :sampling_divergences, :step_size, :inverse_mass, :window_condition, :restart,
        :restarts, :verdict)
    graph = MethodGraph([
        Quantity.(sources)...,
        (streaming ? Quantity.(STREAM_SOURCES) : Quantity[])...,
        Quantity(:warming, (:phase,), flag(_is_warming)),
        Quantity(:terminal, (:phase,), flag(_is_terminal)),
        Quantity(:sampling, (:phase,), flag(_is_sampling)),
        Quantity(:active, (:phase,), flag(_is_active)),
        Quantity(:adapting, (:phase,), flag(_is_adapting)),
        Quantity(:scoring, (:phase,), flag(_is_scoring)),
        Quantity(:initial_position, (:model_position, :control), from_model),
        Quantity(:sampler_state, (:key, :initial_position, :control, :window_length,
            :step_size, :inverse_mass), sampler_init),
        Quantity(:tuned, (:sampler_state,), sampler_tuning),
        Quantity(:current_model, (:position, :control), to_model),
        Quantity(:jacobian, (:position, :control), log_jacobian),
        Quantity(:geometry, (:current_model,), geometry),
        Quantity(:accumulator, (:control, :candidates), empty),
        Quantity(:fresh_accumulator, (:control, :candidates), empty),
        Quantity(:updated_accumulator, (:accumulator, :position, :gradient, :control, :geometry, :indices, :candidates), score),
        Quantity(:selected_control, (:accumulator, :control, :candidates), select),
        Quantity(:next_control, (:selected_control, :control, :phase, :adaptive), next_control),
        Quantity(:window_end, (:step_index, :window_length), at_end),
        Quantity(:window_moments, (:model_position,), empty_window),
        Quantity(:fresh_moments, (:model_position,), empty_window),
        Quantity(:updated_window_moments, (:window_moments, :position, :gradient), update_window),
        streaming ? Quantity(:mass, (:sample_moments, :density_sum, :draw_index,
            :mass_prefix, :mass_prefix_count), stream.mass) :
            Quantity(:mass, (:draws, :log_densities, :draw_index), mass),
        Quantity(:summary, (:phase, :tuned, :sampling_divergences, :draw_index, :mass), summarize),
    ])
    nothing_ = Sequence()
    step = Transition((:key, :sampler_state, :position, :gradient, :logdensity, :divergent),
        sampler_step, (:key, :sampler_state, :control, :adapting, :window_end))
    recording = streaming ? Transition((:draws, :log_densities, :trace_prefix,
        :trace_divergent, :trace_count, :draw_index, :sampling_divergences, :sample_moments,
        :density_sum), stream.record, (:draws, :log_densities, :trace_prefix, :trace_divergent,
        :trace_count, :draw_index, :n_draws, :sampling_divergences, :sample_moments,
        :density_sum, :current_model, :logdensity, :jacobian, :divergent)) :
        Transition((:draws, :log_densities, :draw_index, :sampling_divergences),
            record_draw, (:draws, :log_densities, :draw_index, :sampling_divergences,
                :current_model, :logdensity, :jacobian, :divergent))
    transition = Sequence(step,
        streaming ? Transition(:transitions, stream.increment, (:transitions,)) : nothing_,
        Choose(:adapting, Transition(:warmup_divergences, count_divergent,
            (:warmup_divergences, :divergent)), nothing_),
        Choose(:scoring, Sequence(Assign(:accumulator, :updated_accumulator),
            Assign(:window_moments, :updated_window_moments)), nothing_),
        Choose(:sampling, recording, nothing_))
    warm_boundary = Sequence(
        # The test reads the metric the window started with, before the window's
        # own tuning becomes the next window's starting point.
        Transition(:window_condition, condition, (:window_moments, :inverse_mass)),
        Transition((:step_size, :inverse_mass), sampler_tuning, (:sampler_state,)),
        Transition((:phase, :window_index, :condition_history), warm_decision,
            (:window_index, :window_condition, :adaptive, :max_windows,
             :variance_cond_target, :condition_history)),
        Transition(:control_history, record, (:control_history, :next_control, :window_index)),
        Publish((:model_position, :control), (:current_model, :next_control)),
    )
    restart = Sequence(
        # Warm-start the next window from the frozen kernel the round sampled with.
        Transition((:step_size, :inverse_mass), sampler_tuning, (:sampler_state,)),
        Transition((:phase, :window_index, :condition_history, :restarts, :draw_index,
            :sampling_divergences), restart_record,
            (:window_index, :window_condition, :max_windows, :condition_history, :restarts)),
        Transition(:control_history, record, (:control_history, :selected_control, :window_index)),
        Publish((:model_position, :control), (:current_model, :selected_control)),
        streaming ? Transition((:sample_moments, :density_sum), stream.reset,
            (:sample_moments, :density_sum)) : nothing_,
    )
    sampling_boundary = Sequence(
        Transition(:window_condition, sampling_condition, (:window_moments, :tuned)),
        Transition((:phase, :restart), sampling_decision,
            (:draw_index, :n_draws, :window_condition, :adaptive, :variance_cond_target)),
        Choose(:restart, restart, nothing_),
    )
    boundary = Choose(:warming, warm_boundary,
        Choose(:terminal, Transition(:phase, terminal_decision, (:n_draws,)),
            Choose(:sampling, sampling_boundary, nothing_)))
    # Each round's evidence is its own: the accumulator and window moments restart.
    reset_trace = streaming ? Sequence(SetValue(:trace_count, 0),
        Assign(:trace_epoch, :restarts), Assign(:trace_start, :draw_index),
        Assign(:trace_transition_start, :transitions)) : nothing_
    round = Sequence(reset_trace, Choose(:active, Sequence(
        Assign(:accumulator, :fresh_accumulator), Assign(:window_moments, :fresh_moments),
        Repeat(:window_length, transition; index=:step_index), boundary), nothing_))
    QuorumMethod(MethodSpec(graph, round), _centering_admission(T);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
end

"""
    centering_state(method; key, model_position, control, indices, candidates=0:0.1:1,
        schedule=:quorum, max_windows=16, window_length=100, n_draws=400,
        variance_cond_target=2.0, step_size=1.0, inverse_mass=ones)

One chain's initial state. `schedule=:quorum` runs centring windows until the
chain converges, at most `max_windows`; `schedule=:fixed` runs exactly
`max_windows` windows (zero skips straight to terminal tuning). `step_size` and
`inverse_mass` are the first window's starting tuning.
"""
function centering_state(method::QuorumMethod; key, model_position, control, indices,
        candidates=collect(0.0:0.1:1.0), schedule::Symbol=:quorum,
        max_windows::Integer=(schedule === :quorum ? 16 : 8), window_length::Integer=100,
        n_draws::Integer=400, variance_cond_target::Real=2.0, step_size::Real=1.0,
        inverse_mass=ones(eltype(model_position), length(model_position)))
    length(indices) == length(control) || throw(DimensionMismatch("one control per centring cell"))
    all(i -> 1 <= i <= length(model_position), indices) || throw(ArgumentError("cell index outside model position"))
    length(unique(indices)) == length(indices) || throw(ArgumentError("duplicate centring cell"))
    all(c -> 0 <= c <= 1, control) || throw(ArgumentError("controls must lie in [0, 1]"))
    all(c -> 0 <= c <= 1, candidates) || throw(ArgumentError("candidates must lie in [0, 1]"))
    schedule in (:quorum, :fixed) || throw(ArgumentError("schedule must be :quorum or :fixed"))
    window_length >= 3 && n_draws >= 0 && max_windows >= 0 || throw(ArgumentError("invalid warm-up or draw counts"))
    schedule === :quorum && max_windows < 1 && throw(ArgumentError("a quorum schedule needs at least one window"))
    variance_cond_target > 1 || throw(ArgumentError("variance_cond_target must exceed 1"))
    length(inverse_mass) == length(model_position) && all(x -> isfinite(x) && x > 0, inverse_mass) ||
        throw(ArgumentError("inverse_mass needs one positive finite entry per coordinate"))
    isfinite(step_size) && step_size > 0 || throw(ArgumentError("step_size must be positive and finite"))
    T = eltype(model_position)
    adaptive = schedule === :quorum
    streaming = haskey(method.method.graph.index, :trace_count)
    capacity = streaming ? window_length : n_draws
    stream = streaming ? _stream_initial(T, length(model_position), capacity) : (;)
    MethodState(method.method.graph; key, model_position=copy(model_position), control=copy(control),
        indices=collect(indices), candidates=T.(candidates), window_length, n_draws, max_windows,
        adaptive, variance_cond_target=T(variance_cond_target),
        draws=zeros(T, length(model_position), capacity), log_densities=zeros(T, capacity),
        control_history=zeros(T, length(control), max_windows), condition_history=zeros(T, max_windows),
        draw_index=0, window_index=0, step_index=0, phase=(!adaptive && max_windows == 0) ? 2 : 1,
        position=copy(model_position), gradient=zeros(T, length(model_position)),
        logdensity=zero(T), divergent=false, warmup_divergences=0, sampling_divergences=0,
        step_size=T(step_size), inverse_mass=T.(inverse_mass), window_condition=T(Inf),
        restart=false, restarts=0, verdict=T[0, NaN, NaN, NaN], stream...)
end
