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

@kernel _fixed_warmup(key, sampling_key, model_position, control, window_length, segment_length,
        n_draws, draws, log_densities, draw_index, warmup_index, window_index, phase, position,
        gradient, logdensity, divergent, warmup_divergences, sampling_divergences, step_size,
        inverse_mass, restarts, verdict, zero_jacobian) = begin
    adapting = is_warming(phase)
    sampling = is_sampling(phase)
    active = is_active(phase)
    ready = is_ready(phase)
    round_length = segment_count(phase, warmup_index, window_length, draw_index, n_draws, segment_length)
    window_end = last_warmup_step(warmup_index, window_length)
    sampler_state = sampler_init(key, model_position, control, window_length, step_size, inverse_mass)
    summary = summarize(phase, step_size, sampling_divergences, draw_index, model_position)

    advance!() = begin
        trace_count = 0
        trace_start = draw_index
        trace_transition_start = transitions
        if active
            for _ in 1:round_length
                key, sampler_state, position, gradient, logdensity, divergent =
                    sampler_step(key, sampler_state, control, adapting, window_end)
                transitions = increment(transitions)
                if adapting
                    warmup_index = increment(warmup_index)
                    warmup_divergences = count_divergent(warmup_divergences, divergent)
                else
                    (draws, log_densities, trace_prefix, trace_divergent, trace_count, draw_index,
                        sampling_divergences, sample_moments, density_sum) =
                        record_sample(draws, log_densities, trace_prefix, trace_divergent, trace_count,
                            draw_index, n_draws, sampling_divergences, sample_moments, density_sum,
                            position, logdensity, zero_jacobian, divergent)
                end
            end
            phase = next_phase(phase, warmup_index, window_length, draw_index, n_draws)
            if ready
                step_size, inverse_mass = sampler_tuning(sampler_state)
                model_position = position
                key = sampling_key
                window_index = 1
            end
        end
    end

    synchronize!() = begin
        step_size, inverse_mass, phase = share_tuning(step_size, inverse_mass, n_draws)
    end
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
    bindings = (; sampler_init, sampler_step, sampler_tuning, count_divergent,
        is_warming=flag(_is_warming), is_sampling=flag(_is_sampling), is_active=flag(_fixed_active),
        is_ready=ready, segment_count=length_kernel, last_warmup_step=at_end,
        next_phase=boundary, summarize=summary, share_tuning=share,
        increment=stream.increment, record_sample=stream.record)
    fields = (_fixed_warmup.inputs..., STREAM_SOURCES...)
    ctx = MethodSource((;); quantities=Quantity.(fields))
    round, sync = kernel_method(ctx, _fixed_warmup, (:advance!, :synchronize!); bindings)
    QuorumMethod(round, admission; summary=:summary, verdict=:verdict,
        phases=CENTERING_PHASES, statuses=CENTERING_STATUSES, synchronize=sync.body, synchronize_when=:ready)
end

# Evaluation-stepped dense NUTS for the lane runner. The older opaque
# fixed_shared_method above is a separate, whole-transition binding API.
@kernel _freeze_dense(averages, metrics, draws, positions, densities, gradients) = begin
    tuning = _shared_tuning(averages, metrics, draws)
    steps = tuning[1]
    masses = tuning[2]
    phases = tuning[3]
    cleared = fill(false, length(draws))
    stopped = fill(false, length(draws))
    changed = fill(true, length(draws))
    return steps, masses, phases, cleared, stopped, changed, positions, densities, gradients
end

# Inverse upper Cholesky transforms a standard normal into momentum.
# A fit's metric changes only at slow-window boundaries and at the freeze.
function _refresh_factor(metric, factor, changed)
    changed || return factor
    Matrix(inv(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(metric)).U))
end

@kernel _dense_chain(point, key, chain_key, sampling_key, inverse_mass, step_size) = begin
    active = (phase == 1) | ((phase == 3) & (trace_count < segment_length))
    summary = summarize(phase, step_size, sampling_divergences, draw_index, position)

    restart_step!() = begin
        da_mu, da_m, da_hbar, da_log_step, da_log_step_bar = dual_restart(step_size)
    end

    adapt!() = begin
        warmup_index += 1
        warmup_depths = count_depth(warmup_depths, depth)
        if diverged
            warmup_divergences += 1
        end
        da_hbar, da_log_step, da_log_step_bar = adapt_step(da_mu, da_m, da_hbar,
            da_log_step, da_log_step_bar, acceptance_rate, target_acceptance)
        da_m += 1
        step_size = exp(da_log_step)
        average_step = exp(da_log_step_bar)
        slow, refit, window_stop, terminal = schedule(warmup, warmup_index, window_stop)
        if slow
            samples, center, m2 = moments(samples, center, m2, position)
            if refit
                inverse_mass, window_stop = covariance(samples, m2, identity_matrix, window_stop, terminal)
                metric_changed = true
                samples = 0
                center = zero(center)
                m2 = zero(m2)
                step_size = average_step
                restart_step!()
            end
        end
        # A round can end partway through an extra tree. Freeze only at a
        # completed point, including its matching cached density and gradient.
        if warmup_index >= warmup
            ready = true
            window_index = 1
            model_position, model_density, model_gradient = position, logdensity, gradient
        end
    end

    evaluation!() = begin
        if !in_transition
            if phase == 1
                key = transition_key(chain_key, warmup_index + 1)
            else
                key = transition_key(sampling_key, draw_index + 1)
            end
            noise, tree_key = momentum_and_tree(key, point.position, unit_mass)
            momentum0 = kinetic_velocity(momentum_factor, noise)
            seed_tree!()
            begin_doubling!()
            in_transition = true
        end
        nuts_advance!()
        evaluations += 1
        if !in_transition
            transitions += 1
            if phase == 1
                adapt!()
            else
                sampling_depths = count_depth(sampling_depths, depth)
                (draws, log_densities, trace_prefix, trace_divergent, trace_count, draw_index,
                    sampling_divergences, sample_moments, density_sum) =
                    record_sample(draws, log_densities, trace_prefix, trace_divergent, trace_count,
                        draw_index, n_draws, sampling_divergences, sample_moments, density_sum,
                        position, logdensity, zero_jacobian, diverged)
                if draw_index >= n_draws
                    phase = 4
                end
            end
        end
    end

    round!() = begin
        trace_count = 0
        trace_start = draw_index
        trace_transition_start = transitions
        if evaluations == 0
            initial_step = step_size
            restart_step!()
        end
        for _ in 1:segment_evaluations
            momentum_factor = refresh_factor(inverse_mass, momentum_factor, metric_changed)
            metric_changed = false
            if active
                evaluation!()
            end
        end
    end
end

"""Initial layout and settings for one dense, evaluation-stepped NUTS chain."""
function fixed_dense_prototype(::Type{T}, d; warmup=1000, n_draws=1000, segment_evaluations=100,
        segment_length=segment_evaluations, max_tree_depth=10, target_acceptance=0.8,
        key=UInt64(0), chain_key=key, sampling_key=key) where {T<:AbstractFloat}
    D = _whmc_depth(max_tree_depth)
    all(x -> x isa Integer && !(x isa Bool), (d, warmup, n_draws, segment_length, segment_evaluations)) &&
        d > 0 && warmup >= 3 && n_draws >= 0 && segment_length >= segment_evaluations > 0 &&
        0 < T(target_acceptance) < 1 || throw(ArgumentError("invalid dense warmup or sampling settings"))
    S = Int(segment_length)
    I = Matrix{T}(LinearAlgebra.I, d, d)
    (; key, chain_key, sampling_key, control=T[], position=zeros(T, d), step_size=one(T),
        initial_step=one(T), average_step=one(T), inverse_mass=I, identity_matrix=copy(I),
        momentum_factor=zeros(T, d, d), metric_changed=true, unit_mass=ones(T, d),
        model_position=zeros(T, d), model_density=zero(T), model_gradient=zeros(T, d),
        max_depth=D, divergence_threshold=T(1000), checkpoint_first=zeros(T, D, d),
        checkpoint_sum=zeros(T, D, d), phase=1, ready=false, in_transition=false,
        segment_evaluations=Int(segment_evaluations), segment_length=S, warmup=Int(warmup),
        warmup_index=0, window_index=0, window_stop=0, samples=0, center=zeros(T, d), m2=zeros(T, d, d),
        target_acceptance=T(target_acceptance), da_mu=zero(T), da_m=1, da_hbar=zero(T),
        da_log_step=zero(T), da_log_step_bar=zero(T), n_draws=Int(n_draws), evaluations=0,
        warmup_depths=zeros(Int, D+1), sampling_depths=zeros(Int, D+1), restarts=0, gate_restarts=0,
        warmup_divergences=0, sampling_divergences=0, draw_index=0, draws=zeros(T, d, S),
        log_densities=zeros(T, S), zero_jacobian=zero(T), _stream_initial(T, d, S)...,
        verdict=T[0, NaN, NaN, NaN])
end

"""
    fixed_dense_method(; value_and_gradient, prototype, randomness=warmuphmc_randomness())

Run one BlackJAX-rule NUTS leaf per evaluation. Each chain finishes the
Stan windows and continues step-size adaptation until the fit can freeze
its mean inverse mass and minimum averaged step. All chains contribute.
"""
function fixed_dense_method(; value_and_gradient, prototype, randomness=warmuphmc_randomness())
    T, d = eltype(prototype.position), length(prototype.position)
    k = _nuts_kernels(T, :dense, :blackjax)
    V, M = Vector{T}, Matrix{T}
    rk(spec, want; types...) = PureKernel(spec; have=Tuple(keys(types)), want, types=(; types...))
    bindings = (; target=value_and_gradient, kinetic_velocity=k.velocity, drift=k.drift_velocity,
        hamiltonian_difference=k.energy_error, uturn=k.turn, k.logaddexp, randomness...,
        refresh_factor=BlackBoxKernel(:refresh_factor; native=NativeBinding(_refresh_factor),
            jax=JAXBinding("rkm_nuts_random", "refresh_factor")),
        _window_kernels(T)..., record_sample=_stream_kernels(T).record,
        count_depth=rk(_count_at, :counted; counts=Vector{Int}, depth=Int),
        summarize=rk(_fixed_summary, :summary; phase=Int, step_size=T, divergences=Int,
            count=Int, model_position=V))
    z = zero(T)
    hints = (; eval=(z, zeros(T,d)), velocity=zeros(T,d), drift_velocity=zeros(T,d),
        noise=zeros(T,d), momentum0=zeros(T,d), _whmc_key_hints(prototype.key)..., summary=zeros(T,6),
        forward=false, signed_step=z, slow=false, refit=false, terminal=0)
    ctx = MethodSource(; inputs=prototype, hints)
    round = kernel_method(ctx, (_euclidean_phasepoint, _nuts_tree, _dense_chain), :round!;
        bindings, groups=_nuts_fields(:blackjax), constants=(; blackjax=true, record=false, observe=false))
    share = rk(_freeze_dense, (:steps, :masses, :phases, :cleared, :stopped, :changed, :positions, :densities, :gradients);
        averages=V, metrics=Array{T,3}, draws=Vector{Int}, positions=M, densities=V, gradients=M)
    sync = Transition((:step_size, :inverse_mass, :phase, :ready, :in_transition, :metric_changed,
            :position, :logdensity, :gradient),
        share, (:average_step, :inverse_mass, :n_draws, :model_position, :model_density, :model_gradient))
    admission = rk(_fixed_admission, (:result, :admitted, :active); summaries=M, verdicts=M, settle=Bool, thresholds=V)
    QuorumMethod(round, admission; summary=:summary, verdict=:verdict, phases=CENTERING_PHASES,
        statuses=CENTERING_STATUSES, prototypes=method_prototypes(ctx), synchronize=sync, synchronize_when=:ready)
end

"""Start one dense chain with separate root keys for warm-up and sampling."""
function fixed_dense_state(method, prototype; key, sampling_key, position=prototype.position,
        step_size=prototype.step_size, inverse_mass=prototype.inverse_mass)
    T = eltype(prototype.position)
    position, step_size, inverse_mass = T.(position), T(step_size), T.(inverse_mass)
    size(position) == size(prototype.position) && all(isfinite, position) &&
        isfinite(step_size) && step_size > 0 && size(inverse_mass) == size(prototype.inverse_mass) &&
        LinearAlgebra.issymmetric(inverse_mass) && LinearAlgebra.isposdef(inverse_mass) ||
        throw(ArgumentError("invalid dense chain start"))
    values = merge(_whmc_workspace(method), prototype, (; chain_key=key, sampling_key,
        position, step_size, inverse_mass))
    graph = method.method.graph
    MethodState(graph; (q.name => deepcopy(values[q.name]) for q in graph.quantities if q.kernel === nothing)...)
end
