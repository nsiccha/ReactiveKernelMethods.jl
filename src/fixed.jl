# Fixed warm-up with a within-fit shared metric. This is a separate method:
# no centring windows, restart test or completion-based chain exclusion.
import LinearAlgebra
@kernel _fixed_length(phase, warmup_index, window_length, draw_index, n_draws, segment_length) = begin
    remaining = if phase == 1
        window_length - warmup_index
    else
        n_draws - draw_index
    end
    count = min(segment_length, max(0, remaining))
end

"""Initial dense/shared fixed-method state; `segment_draws` bounds output storage."""
function fixed_state(method::QuorumMethod; key, sampling_key, model_position,
        warmup::Integer=1000, segment_draws::Integer=100, n_draws::Integer=1000,
        step_size::Real=1.0, inverse_mass=nothing)
    T, d = eltype(model_position), length(model_position)
    metric = inverse_mass === nothing ? Matrix{T}(LinearAlgebra.I, d, d) : T.(inverse_mass)
    size(metric) == (d, d) && LinearAlgebra.issymmetric(metric) && LinearAlgebra.isposdef(metric) ||
        throw(ArgumentError("inverse_mass must be a symmetric positive definite dense matrix"))
    warmup >= 3 && segment_draws >= 1 && n_draws >= 0 && isfinite(step_size) && step_size > 0 ||
        throw(ArgumentError("invalid fixed-method settings"))
    MethodState(method.method.graph; key, sampling_key, model_position=copy(model_position),
        control=T[], window_length=warmup, segment_length=segment_draws, n_draws,
        draws=zeros(T, d, segment_draws), log_densities=zeros(T, segment_draws),
        draw_index=0, warmup_index=0, window_index=0, phase=1, position=copy(model_position),
        gradient=zeros(T, d), logdensity=zero(T), divergent=false, warmup_divergences=0,
        sampling_divergences=0, step_size=T(step_size), inverse_mass=metric, restarts=0,
        verdict=T[0, NaN, NaN, NaN], zero_jacobian=zero(T), _stream_initial(T, d, segment_draws)...)
end
@kernel _fixed_end(warmup_index, window_length) = begin
    at_end = warmup_index + 1 == window_length
end
@kernel _fixed_ready(phase) = begin
    ready = phase == 2
end
@kernel _fixed_active(phase) = begin
    flag = (phase == 1) | (phase == 3)
end
@traceable function _fixed_phase(phase, warmup_index, window_length, draw_index, n_draws)
    next = phase
    if phase == 1
        if warmup_index >= window_length
            next = 2
        end
    end
    if phase == 3
        if draw_index >= n_draws
            next = 4
        end
    end
    next
end
@kernel _fixed_boundary(phase, warmup_index, window_length, draw_index, n_draws) = begin
    next = _fixed_phase(phase, warmup_index, window_length, draw_index, n_draws)
end

@traceable function _shared_tuning(steps, metrics, draws)
    # One fit at a time: the leading dimension here is chains, never fits.
    shared_steps = fill(minimum(steps), length(steps))
    shared_metrics = copy(metrics)
    for i in axes(metrics, 2)
        for j in axes(metrics, 3)
            total = zero(eltype(metrics))
            for c in axes(metrics, 1)
                total = total + metrics[c, i, j]
            end
            for c in axes(metrics, 1)
                shared_metrics[c, i, j] = total / size(metrics, 1)
            end
        end
    end
    phases = [if draws[c] > 0; 3; else; 4; end for c in eachindex(draws)]
    return shared_steps, shared_metrics, phases
end
@kernel _share_dense(steps, metrics, draws) = begin
    shared = _shared_tuning(steps, metrics, draws)
    next_steps = shared[1]
    next_metrics = shared[2]
    phases = shared[3]
    return next_steps, next_metrics, phases
end
@traceable function _fixed_verdicts(summaries, verdicts)
    result = copy(verdicts)
    admitted, active = 0, false
    for c in axes(summaries, 1)
        if summaries[c, 1] == 4
            result[c, 1] = convert(eltype(result), 2)
            admitted = admitted + 1
        else
            active = true
        end
    end
    return result, admitted, active
end
@kernel _fixed_admission(summaries, verdicts, settle, thresholds) = begin
    judged = _fixed_verdicts(summaries, verdicts)
    result = judged[1]
    admitted = judged[2]
    active = judged[3]
    return result, admitted, active
end
@kernel _fixed_summary(phase, step_size, divergences, count, model_position) = begin
    estimate = fill(convert(eltype(model_position), NaN), 2)
    summary = _summarize(phase, step_size, divergences, count, estimate)
end

"""
    fixed_shared_method(; sampler_init, sampler_step, sampler_tuning, float_type=Float64)

Fixed-length warm-up of every chain, followed by the arithmetic mean of their
dense inverse mass matrices and minimum step size **within the fit**. Sampling
then freezes that shared kernel and retains every draw and chain. Requires a
dense-capable opaque sampler binding with the adaptive-centering interface.
The method uses a bounded output buffer and has no admission exclusions.
"""
function fixed_shared_method(; sampler_init::BlackBoxKernel, sampler_step::BlackBoxKernel,
        sampler_tuning::BlackBoxKernel, float_type::Type{T}=Float64) where {T<:AbstractFloat}
    vector, matrix = Vector{T}, Matrix{T}
    kernel(spec, want, types) = PureKernel(spec; have=Tuple(keys(types)), want, types)
    flag(spec) = kernel(spec, :flag, (phase=Int,))
    stream = _stream_kernels(T)
    length_kernel = kernel(_fixed_length, :count, (phase=Int, warmup_index=Int,
        window_length=Int, draw_index=Int, n_draws=Int, segment_length=Int))
    at_end = kernel(_fixed_end, :at_end, (warmup_index=Int, window_length=Int))
    ready = kernel(_fixed_ready, :ready, (phase=Int,))
    boundary = kernel(_fixed_boundary, :next, (phase=Int, warmup_index=Int,
        window_length=Int, draw_index=Int, n_draws=Int))
    count_divergent = kernel(_count_divergent, :updated_count, (count=Int, divergent=Bool))
    summary = kernel(_fixed_summary, :summary, (phase=Int, step_size=T,
        divergences=Int, count=Int, model_position=vector))
    share = kernel(_share_dense, (:next_steps, :next_metrics, :phases),
        (steps=vector, metrics=Array{T,3}, draws=Vector{Int}))
    admission = kernel(_fixed_admission, (:result, :admitted, :active),
        (summaries=matrix, verdicts=matrix, settle=Bool, thresholds=vector))
    sources = (:key, :sampling_key, :model_position, :control, :window_length, :segment_length,
        :n_draws, :draws, :log_densities, :draw_index, :warmup_index, :window_index,
        :phase, :position, :gradient, :logdensity, :divergent, :warmup_divergences,
        :sampling_divergences, :step_size, :inverse_mass, :restarts, :verdict, :zero_jacobian)
    graph = MethodGraph([
        Quantity.(sources)..., Quantity.(STREAM_SOURCES)...,
        Quantity(:adapting, (:phase,), flag(_is_warming)),
        Quantity(:sampling, (:phase,), flag(_is_sampling)),
        Quantity(:active, (:phase,), flag(_fixed_active)),
        Quantity(:ready, (:phase,), ready),
        Quantity(:round_length, (:phase, :warmup_index, :window_length, :draw_index,
            :n_draws, :segment_length), length_kernel),
        Quantity(:window_end, (:warmup_index, :window_length), at_end),
        Quantity(:sampler_state, (:key, :model_position, :control, :window_length,
            :step_size, :inverse_mass), sampler_init),
        Quantity(:summary, (:phase, :step_size, :sampling_divergences, :draw_index,
            :model_position), summary),
    ])
    nothing_ = Sequence()
    step = Sequence(
        Transition((:key, :sampler_state, :position, :gradient, :logdensity, :divergent),
            sampler_step, (:key, :sampler_state, :control, :adapting, :window_end)),
        Transition(:transitions, stream.increment, (:transitions,)),
        Choose(:adapting, Sequence(
            Transition(:warmup_index, stream.increment, (:warmup_index,)),
            Transition(:warmup_divergences, count_divergent, (:warmup_divergences, :divergent))),
            Transition((:draws, :log_densities, :trace_prefix, :trace_divergent, :trace_count,
                :draw_index, :sampling_divergences, :sample_moments, :density_sum),
                stream.record, (:draws, :log_densities, :trace_prefix, :trace_divergent,
                    :trace_count, :draw_index, :n_draws, :sampling_divergences, :sample_moments,
                    :density_sum, :position, :logdensity, :zero_jacobian, :divergent))))
    round = Sequence(SetValue(:trace_count, 0), Assign(:trace_start, :draw_index),
        Assign(:trace_transition_start, :transitions),
        Choose(:active, Sequence(Repeat(:round_length, step),
            Transition(:phase, boundary, (:phase, :warmup_index, :window_length, :draw_index, :n_draws)),
            Choose(:ready, Sequence(
                Transition((:step_size, :inverse_mass), sampler_tuning, (:sampler_state,)),
                Assign(:model_position, :position), Assign(:key, :sampling_key),
                SetValue(:window_index, 1)), nothing_)), nothing_))
    synchronize = Transition((:step_size, :inverse_mass, :phase), share,
        (:step_size, :inverse_mass, :n_draws))
    QuorumMethod(MethodSpec(graph, round), admission; summary=:summary, verdict=:verdict,
        phases=CENTERING_PHASES, statuses=CENTERING_STATUSES, synchronize, synchronize_when=:ready)
end
