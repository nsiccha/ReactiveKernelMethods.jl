@kernel _empty_accumulator(control, candidates) = begin
    accumulator = zeros(eltype(control), length(control) * length(candidates), 8)
end

# One observation (a retained draw) per call, each its own group.
@kernel _score_draw(acc, position, gradient, control, geometry, indices, candidates) = begin
    new_group = one(eltype(control))
    updated = _score_leaf(acc, position, gradient, control, geometry[1], geometry[2], indices,
        candidates, new_group)
    return updated
end

# One observation (a NUTS leaf) of every cell and candidate, with unit weight;
# `new_group` is one for a trajectory's first scored leaf and zero after it,
# as WarmupHMC's `record_nonlinear!` counts groups per trajectory.
@kernel _score_leaf(acc, position, gradient, control, location, log_scale, indices, candidates,
        new_group) = begin
    candidate_q, candidate_g, log_jacobians = _candidate_frames(position, gradient, control,
        location, log_scale, indices, candidates)
    weights = ones(eltype(control), length(candidate_q))
    updated = moment_update(acc, candidate_q, candidate_g, log_jacobians, weights, new_group)
    return updated
end

@kernel _select_window(acc, control, candidates) = begin
    losses = candidate_losses(acc, zero(eltype(control)))
    selected = _select_cells(losses, control, candidates)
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
@kernel _count_divergent(count, divergent) = begin
    updated_count = count + divergent
end

# Phase codes of one chain. The emitted module exports the same labels.
const CENTERING_PHASES = ("warming", "terminal", "sampling", "completed", "exhausted")
# `fixed_shared_method` binds these two tests; the centring rule states its own.
@kernel _is_warming(phase) = begin
    flag = phase == 1
end
@kernel _is_sampling(phase) = begin
    flag = phase == 3
end

# One window's evidence about the metric: for every coordinate, the running
# moments of the sampler-frame positions and gradients the window has seen.
#
#     n                number of observations
#     mean_q, mean_g   means of position and gradient
#     ssq_q, ssq_g     sums of squares about those means
#
# A matrix stores one field per column, in the order n, mean_q, ssq_q, mean_g,
# ssq_g. Only `_window_fields` and `_window_matrix` know the columns.
@kernel _empty_window(model_position) = begin
    moments = zeros(eltype(model_position), length(model_position), 5)
end
@traceable _window_fields(moments) = (; n=moments[:, 1], mean_q=moments[:, 2], ssq_q=moments[:, 3],
    mean_g=moments[:, 4], ssq_g=moments[:, 5])
@traceable function _window_matrix(moments, w)
    result = copy(moments)
    result[:, 1] = w.n
    result[:, 2] = w.mean_q
    result[:, 3] = w.ssq_q
    result[:, 4] = w.mean_g
    result[:, 5] = w.ssq_g
    result
end
# Welford's update with one position and its gradient.
@traceable function _window_moments(moments, position, gradient)
    w = _window_fields(moments)
    n = w.n .+ 1
    dq = position .- w.mean_q
    dg = gradient .- w.mean_g
    mean_q = w.mean_q .+ dq ./ n
    mean_g = w.mean_g .+ dg ./ n
    updated = (; n, mean_q, ssq_q=w.ssq_q .+ dq .* (position .- mean_q),
        mean_g, ssq_g=w.ssq_g .+ dg .* (gradient .- mean_g))
    _window_matrix(moments, updated)
end
@kernel _update_window(moments, position, gradient) = begin
    updated = _window_moments(moments, position, gradient)
end

# WarmupHMC's marginal-scale restart test (`_linear_restart_condition` over
# `_halo_restart_scales!`): in the frame of the metric the window started with,
# each coordinate's scale is sqrt(sd(q) / sd(g)); the condition is the ratio of
# the largest to the smallest. A metric that fits gives scales of about one.
# There is no condition, written as infinity, before the second observation
# or when a scale is not positive and finite.
@traceable function _scale_condition(moments, inverse_mass)
    T = eltype(moments)
    w = _window_fields(moments)
    scale = sqrt.(sqrt.(w.ssq_q ./ w.ssq_g) ./ inverse_mass)
    usable = isfinite.(scale) .& (scale .> 0)
    smallest = minimum(ifelse.(usable, scale, convert(T, Inf)))
    largest = maximum(ifelse.(usable, scale, zero(T)))
    ifelse(all(usable) & (w.n[1] >= 2), largest / smallest, convert(T, Inf))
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
    use_selected = (phase == 1) | !adaptive
    copy(use_selected ? selected : control)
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

@kernel _adaptive_warmup(key, model_position, control, indices, candidates, window_length, n_draws,
        max_windows, adaptive, variance_cond_target, draws, log_densities, control_history,
        condition_history, draw_index, window_index, step_index, phase, position, gradient,
        logdensity, divergent, warmup_divergences, sampling_divergences, step_size, inverse_mass,
        window_condition, restart, restarts, verdict) = begin
    # A chain warms up over centring windows (1), tunes one terminal window (2),
    # samples (3), and ends completed (4) or exhausted (5).
    warming = phase == 1
    terminal = phase == 2
    sampling = phase == 3
    active = phase <= 3
    adapting = phase <= 2
    # A window scores candidates and the metric on draws of one fixed kernel.
    scoring = warming | sampling
    initial_position = from_model(model_position, control)
    sampler_state = sampler_init(key, initial_position, control, window_length, step_size, inverse_mass)
    tuned = sampler_tuning(sampler_state)
    current_model = to_model(position, control)
    jacobian = log_jacobian(position, control)
    geometry = model_geometry(current_model)
    accumulator = empty_accumulator(control, candidates)
    fresh_accumulator = empty_accumulator(control, candidates)
    updated_accumulator = score(accumulator, position, gradient, control, geometry, indices, candidates)
    selected_control = select(accumulator, control, candidates)
    next_control = choose_control(selected_control, control, phase, adaptive)
    window_end = step_index == window_length
    window_moments = empty_window(model_position)
    fresh_moments = empty_window(model_position)
    updated_window_moments = update_window(window_moments, position, gradient)
    if streaming
        mass = stream_mass(sample_moments, density_sum, draw_index, mass_prefix, mass_prefix_count)
    else
        mass = estimate_mass(draws, log_densities, draw_index)
    end
    summary = summarize(phase, tuned, sampling_divergences, draw_index, mass)

    sampler_step!() = begin
        key, sampler_state, position, gradient, logdensity, divergent =
            sampler_step(key, sampler_state, control, adapting, window_end)
        if streaming
            transitions = increment(transitions)
        end
        if adapting
            warmup_divergences = count_divergent(warmup_divergences, divergent)
        end
        if scoring
            accumulator = updated_accumulator
            window_moments = updated_window_moments
        end
        if sampling
            if streaming
                (draws, log_densities, trace_prefix, trace_divergent, trace_count, draw_index,
                    sampling_divergences, sample_moments, density_sum) =
                    record_stream(draws, log_densities, trace_prefix, trace_divergent,
                        trace_count, draw_index, n_draws, sampling_divergences, sample_moments,
                        density_sum, current_model, logdensity, jacobian, divergent)
            else
                draws, log_densities, draw_index, sampling_divergences =
                    record_draw(draws, log_densities, draw_index, sampling_divergences,
                        current_model, logdensity, jacobian, divergent)
            end
        end
    end

    finish_window!() = begin
        if warming
            # Compare with the starting metric before adopting the window's tuning.
            window_condition = scale_condition(window_moments, inverse_mass)
            step_size, inverse_mass = sampler_tuning(sampler_state)
            phase, window_index, condition_history = warm_decision(window_index,
                window_condition, adaptive, max_windows, variance_cond_target, condition_history)
            control_history = record_control(control_history, next_control, window_index)
            model_position, control = current_model, next_control
        elseif terminal
            phase = terminal_decision(n_draws)
        elseif sampling
            window_condition = sampling_condition(window_moments, tuned)
            phase, restart = sampling_decision(draw_index, n_draws, window_condition,
                adaptive, variance_cond_target)
            if restart
                # Restart from the frozen kernel used for this sampling round.
                step_size, inverse_mass = sampler_tuning(sampler_state)
                phase, window_index, condition_history, restarts, draw_index, sampling_divergences =
                    restart_record(window_index, window_condition, max_windows, condition_history, restarts)
                control_history = record_control(control_history, selected_control, window_index)
                model_position, control = current_model, selected_control
                if streaming
                    sample_moments, density_sum = reset_stream(sample_moments, density_sum)
                end
            end
        end
    end

    advance!() = begin
        if streaming
            trace_count = 0
            trace_epoch = restarts
            trace_start = draw_index
            trace_transition_start = transitions
        end
        if active
            accumulator = fresh_accumulator
            window_moments = fresh_moments
            for step_index in 1:window_length
                sampler_step!()
            end
            finish_window!()
        end
    end
end

"""
    adaptive_centering_method(; to_model, from_model, log_jacobian, geometry,
        value_and_gradient, prototype, randomness=warmuphmc_randomness())

Construct the online centring warm-up as a [`QuorumMethod`](@ref) on the
emitted NUTS. A round is `segment_evaluations` gradient evaluations of every
chain: each chain follows its own NUTS tree, one leapfrog step per evaluation,
starts its next transition as soon as its tree ends, and ends its windows of
`window_length` transitions on its own.

The pure RK kernels have interfaces `(position, control) -> model_position`,
`(model_position, control) -> position`, `(position, control) -> log_jacobian`
and `model_position -> (location, log_scale)`. Geometry is in the model frame
and lists one entry per adapted cell. `value_and_gradient(position, control) ->
(logdensity, gradient)` is the target in the sampler's frame, and `prototype`
is [`adaptive_centering_prototype`](@ref)'s exemplar state, which holds the
settings. [`centering_state`](@ref) starts a chain.

Each chain moves through its own phases (`CENTERING_PHASES`): centring windows,
one terminal tuning window, sampling with adaptation frozen, then completed (or
exhausted, when an adaptive chain spends `max_windows` windows without
completing). While a chain adapts, dual averaging moves its step size after
every transition, and a window ends with the averaged step size. A centring
window also ends with the diagonal metric sd(position) / sd(gradient) of its
draws. An adaptive chain's window converges when the window's draws fit the
metric it started with (WarmupHMC's marginal-scale condition below
`variance_cond_target`); a converged chain keeps its controls. As in WarmupHMC,
every sampling window but the one that reaches `n_draws` is tested against the
frozen metric too: a failing window restarts warm-up where the chain is, drops
the retained draws, selects controls from that window's evidence and counts as a
window. A fixed schedule runs exactly `max_windows` windows, selects controls
at each and never restarts. Each transition supplies one draw to the centring
scorer. Model-frame draws are independent of subsequent controls.

A chain whose controls change continues in the new frame from the next round
on, and does not evaluate before. See [`run!`](@ref) for the quorum and
[`advance_streaming!`](@ref) for the draws.

    adaptive_centering_method(; to_model, from_model, log_jacobian, geometry,
        sampler_init, sampler_step, sampler_tuning, float_type=Float64, streaming=false)

The same rule around an opaque sampler, with rounds of one window of every
chain in lockstep:
`init(key, position, control, window_length, step_size, inverse_mass) -> sampler_state`,
`step(key, sampler_state, control, adapting, window_end) ->
(key, sampler_state, position, gradient, logdensity, divergent)` and
`tuning(sampler_state) -> (step_size, inverse_mass)`. The sampler owns NUTS and
its tuning; each window starts from the step size and metric the previous
window ended with. Its chains start from `centering_state(method; ...)`.
"""
function adaptive_centering_method(; to_model::PureKernel, from_model::PureKernel,
        log_jacobian::PureKernel, geometry::PureKernel,
        value_and_gradient=nothing,
        prototype::Union{Nothing,NamedTuple}=nothing, randomness=nothing,
        sampler_init::Union{Nothing,BlackBoxKernel}=nothing,
        sampler_step::Union{Nothing,BlackBoxKernel}=nothing,
        sampler_tuning::Union{Nothing,BlackBoxKernel}=nothing,
        float_type::Union{Nothing,Type{<:AbstractFloat}}=nothing, streaming::Union{Nothing,Bool}=nothing)
    opaque = (sampler_init, sampler_step, sampler_tuning)
    if all(isnothing, opaque)
        (isnothing(value_and_gradient) || isnothing(prototype)) && throw(ArgumentError(
            "pass value_and_gradient with a prototype, or the three sampler kernels"))
        isnothing(float_type) && isnothing(streaming) || throw(ArgumentError(
            "the prototype holds the float type, and the emitted NUTS always streams its draws"))
        return _centering_nuts_method(; to_model, from_model, log_jacobian, geometry,
            value_and_gradient, prototype,
            randomness=isnothing(randomness) ? warmuphmc_randomness() : randomness)
    end
    any(isnothing, opaque) && throw(ArgumentError("an opaque sampler needs sampler_init, sampler_step and sampler_tuning"))
    all(isnothing, (value_and_gradient, prototype, randomness)) || throw(ArgumentError(
        "pass value_and_gradient with a prototype, or the three sampler kernels, not both"))
    _opaque_centering_method(; to_model, from_model, log_jacobian, geometry, sampler_init,
        sampler_step, sampler_tuning, float_type=something(float_type, Float64),
        streaming=something(streaming, false))
end

function _opaque_centering_method(; to_model, from_model, log_jacobian, geometry, sampler_init,
        sampler_step, sampler_tuning, float_type::Type{T}, streaming::Bool) where {T<:AbstractFloat}
    vector, matrix = Vector{T}, Matrix{T}
    kernel(spec, want, types) = PureKernel(spec; have=Tuple(keys(types)), want, types)
    empty = kernel(_empty_accumulator, :accumulator, (control=vector, candidates=vector))
    score = kernel(_score_draw, :updated, (acc=matrix, position=vector, gradient=vector, control=vector,
        geometry=Tuple{vector, vector}, indices=Vector{Int}, candidates=vector))
    select = kernel(_select_window, :selected, (acc=matrix, control=vector, candidates=vector))
    record = kernel(_record, :recorded, (buffer=matrix, column=vector, index=Int))
    count_divergent = kernel(_count_divergent, :updated_count, (count=Int, divergent=Bool))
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
    bindings = (; sampler_init, sampler_step, sampler_tuning, to_model, from_model, log_jacobian,
        model_geometry=geometry, empty_accumulator=empty, score, select, choose_control=next_control,
        empty_window, update_window, summarize, count_divergent, scale_condition=condition,
        warm_decision, sampling_decision, terminal_decision, sampling_condition, restart_record,
        record_control=record, record_draw, estimate_mass=mass)
    fields = _adaptive_warmup.inputs
    if streaming
        bindings = (; bindings..., stream_mass=stream.mass, increment=stream.increment,
            record_stream=stream.record, reset_stream=stream.reset)
        fields = (fields..., STREAM_SOURCES...)
    end
    # The types of what the state's own equations read.
    types = (; phase=Int, warming=Bool, sampling=Bool, step_index=Int, window_length=Int)
    ctx = MethodSource(types; quantities=Quantity.(fields))
    round = kernel_method(ctx, _adaptive_warmup, :advance!; bindings, constants=(; streaming))
    QuorumMethod(round, _centering_admission(T);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
end

"""
    centering_state(method; key, model_position, control, indices, candidates=0:0.1:1,
        schedule=:quorum, max_windows=16, window_length=100, n_draws=400,
        variance_cond_target=2.0, step_size=1.0, inverse_mass=ones)

One chain's initial state for a method around an opaque sampler. `schedule=:quorum` runs centring windows until the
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
