# Fixed warm-up of dense NUTS chains, stepped one evaluation at a time, with one
# metric and step size shared within the fit. No centring windows, restart test
# or completion-based chain exclusion.
import LinearAlgebra

# The fit's shared tuning: the smallest step size and the mean metric.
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
    result, admitted, active = _fixed_verdicts(summaries, verdicts)
    return result, admitted, active
end
# Summary row per chain for the quorum, with the columns of the warm-up's
# (`_chain_summary_value`). This method scores no chain and has no windows to
# stop one in: log mass, error, ceiling and window step sizes are NaN.
@kernel _fixed_summary(phase, step_size, divergences, count, model_position) = begin
    missing_value = convert(eltype(model_position), NaN)
    estimate = fill(missing_value, 3)
    summary = _chain_summary_value(phase, step_size, divergences, count, estimate, missing_value, missing_value)
end

@kernel _freeze_dense(averages, metrics, draws, positions, densities, gradients) = begin
    steps, masses, phases = _shared_tuning(averages, metrics, draws)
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

# The same factor as a kernel, for a warm-up whose draws are kernels too
# (`warmuphmc_randomness(:stream)`): Lᵀ⁻¹ of M⁻¹ = L Lᵀ, which is the inverse
# of the upper factor Lᵀ.
#
# A round asks for the factor before every evaluation, and the metric is a new
# one a few times in a chain. Under `jax.vmap` a plain branch computes both arms
# for every chain at every evaluation. `seldom` has the batch factor only where
# some chain has a new metric, as the host function of the other modes does
# (python/rkm_nuts_random.py). Other targets read a plain branch.
@traceable function _momentum_factor(metric, factor, changed)
    refreshed = factor
    if ReactiveKernels.seldom(changed)
        lower = ReactiveKernels.rk_cholesky_lower(metric)
        identity = Matrix{Float64}(LinearAlgebra.I, size(metric, 1), size(metric, 2))
        refreshed = oftype.(metric, transpose(lower) \ identity)
    end
    return refreshed
end
@kernel _refresh_factor_kernel(metric, factor, changed) = begin
    refreshed = _momentum_factor(metric, factor, changed)
end

@kernel _dense_chain(point, key, chain_key, sampling_key, inverse_mass, step_size) = begin
    active = (phase == 1) | ((phase == 3) & (trace_count < segment_length))
    summary = summarize(phase, step_size, sampling_divergences, draw_index, position)
    # BlackJAX's window adaptation: dual averaging of the step size at every
    # warm-up transition, and a dense metric from each slow window's positions.
    da = dual_averaging(; target=target_acceptance)
    schedule = stan_windows(warmup, warmup_index, window_stop)
    covariance = welford(samples, center, m2; eye=identity_matrix)

    adapt!() = begin
        warmup_index += 1
        warmup_depths = count_depth(warmup_depths, depth)
        if diverged
            warmup_divergences += 1
        end
        fit_used!(da, acceptance_rate)
        step_size = da.step
        average_step = da.average
        if schedule.slow
            fit!(covariance, position)
            if schedule.refit
                inverse_mass = covariance.regularized
                metric_changed = true
                next!(schedule, covariance.n)
                reset!(covariance)
                step_size = average_step
                restart!(da, step_size)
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
            point.momentum = momentum0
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
                (draws, log_densities, trace_divergent, trace_count, draw_index, sampling_divergences) =
                    record_sample(draws, log_densities, trace_divergent, trace_count, draw_index,
                        n_draws, sampling_divergences, position, logdensity, zero_jacobian, diverged)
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
            # A round can end before the first completed tree and fit.
            average_step = step_size
            restart!(da, step_size)
            # Once in a chain, in its first round: every round of an active chain evaluates the model.
            observe_chain_start!(; position)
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

"""
Initial layout and settings for one dense, evaluation-stepped NUTS chain. `data` is a named tuple of the model's data,
for a target that reads them, as in [`warmuphmc_prototype`](@ref).
"""
function fixed_dense_prototype(::Type{T}, d; warmup=1000, n_draws=1000, segment_evaluations=100,
        segment_length=segment_evaluations, max_tree_depth=10, target_acceptance=0.8,
        key=UInt64(0), chain_key=key, sampling_key=key,
        data::Union{Nothing,NamedTuple}=nothing) where {T<:AbstractFloat}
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
        max_depth=D, divergence_threshold=T(1000), phase=1, ready=false, in_transition=false,
        segment_evaluations=Int(segment_evaluations), segment_length=S, warmup=Int(warmup),
        warmup_index=0, window_index=0, window_stop=0, samples=0, center=zeros(T, d), m2=zeros(T, d, d),
        target_acceptance=T(target_acceptance),
        _held_slots(:da, dual_averaging, _dual_averaging_fields(T), (:target,)).fields...,
        n_draws=Int(n_draws), evaluations=0,
        warmup_depths=zeros(Int, D+1), sampling_depths=zeros(Int, D+1), restarts=0, gate_restarts=0,
        warmup_divergences=0, sampling_divergences=0, draw_index=0, draws=zeros(T, d, S),
        log_densities=zeros(T, S), zero_jacobian=zero(T), _stream_initial(T, d, S)...,
        verdict=T[0, NaN, NaN, NaN],
        # Last, as in `warmuphmc_prototype`.
        (isnothing(data) ? (;) : (; data))...)
end

"""
    fixed_dense_method(; value_and_gradient=nothing, prototype, logdensity=nothing, ad_backend=nothing,
                       randomness=warmuphmc_randomness(), observers=(), inputs=(;))

Run one BlackJAX-rule NUTS leaf per evaluation. A log density of `+Inf` counts as
`-Inf`, which is not so in BlackJAX ([`reactive_nuts_method`](@ref)). Each chain finishes the
Stan windows and continues step-size adaptation until the fit can freeze
its mean inverse mass and minimum averaged step. All chains contribute.
`value_and_gradient` is a function or a kernel, as for [`warmuphmc_method`](@ref).
In its place `logdensity` takes the model's log density, which `ad_backend`
differentiates, and a prototype with `data` gives either of them the model's
data. Both are as described there. There are no centring cells here, so a
chain moves in the model's own coordinates. Give `ad_backend` only with
`logdensity`. A target that supplies its own gradient needs no backend here.

With `randomness=warmuphmc_randomness(:stream)` and a prototype built with
`Int64` keys (`fixed_dense_prototype(T, d; key=0)`), every draw and the
momentum's factor of the metric are kernels of the package, and the target is
the only function of the host that a round calls
(see [`warmuphmc_randomness`](@ref)).

`observers` and `inputs` are those of [`reactive_nuts_method`](@ref). On a chain the example is the
input's value unless the prototype that a chain's state is made from has a field of the name. The chain
keeps an observer's fields in its state: zero in a new state, and kept from one transition and one round
to the next. An observer may also listen at `observe_chain_start!`, which the chain calls once, before its
first transition, with the `position` that it starts from. In its header an observer may name `step_size`
and `max_depth` of the transition under way, and a setting of the prototype.
"""
function fixed_dense_method(; value_and_gradient=nothing, prototype,
        logdensity=nothing, ad_backend=nothing,
        randomness=warmuphmc_randomness(), pieces=nothing, layers=(), observers=(), inputs=(;))
    _check_target_given("fixed_dense_method", value_and_gradient, logdensity, ad_backend)
    T, d = eltype(prototype.position), length(prototype.position)
    holds_data = haskey(prototype, :data)
    k = _nuts_kernels(T, :dense, :blackjax)
    V, M = Vector{T}, Matrix{T}
    rk = _typed_kernel
    # With the draws as kernels the factor is one too, and the target is the
    # only function of the host. The other modes keep the function, and its numbers.
    refresh_factor = _draws_from_stream(randomness) ?
        rk(_refresh_factor_kernel, :refreshed; metric=M, factor=M, changed=Bool) :
        BlackBoxKernel(:refresh_factor; native=NativeBinding(_refresh_factor),
            jax=JAXBinding("rkm_nuts_random", "refresh_factor"))
    randomness = _whmc_randomness(randomness, prototype)
    target = _chain_target(value_and_gradient, logdensity, nothing, ad_backend, prototype)
    bindings = (; target, kinetic_velocity=k.velocity, drift=k.drift_velocity,
        k.logaddexp, randomness..., refresh_factor,
        record_sample=_stream_kernels(T).record,
        count_depth=rk(_count_at, :counted; counts=Vector{Int}, depth=Int),
        summarize=rk(_fixed_summary, :summary; phase=Int, step_size=T, divergences=Int,
            count=Int, model_position=V))
    z = zero(T)
    hints = (; momentum=zeros(T,d), logdensity=z, gradient=zeros(T,d), velocity=zeros(T,d),
        drift_velocity=zeros(T,d), v_a=zeros(T,d),
        noise=zeros(T,d), momentum0=zeros(T,d), _whmc_key_hints(prototype.key)..., summary=zeros(T,9),
        forward=false, signed_step=z)
    ctx = MethodSource(; inputs=prototype, hints)
    _whmc_axes!(ctx, prototype, hints, 0)
    # An input that an extension adds is given by its example, as in
    # `inputs=(; limit=0.5)`, and comes behind the fields of the prototype
    # (kernel_extensions.jl). Of those fields a header names what the chain
    # offers and the settings of the prototype. Every other field is the
    # chain's state.
    added = _chain_examples(T, inputs)
    _add_inputs!(ctx, added)
    texts = _nuts_method_pieces(:blackjax, :dense, (_dense_chain,); pieces, layers, observers,
        offered=_NUTS_CHAIN_OFFERED, points=_NUTS_CHAIN_POINTS, added=keys(added), ruled=false)
    groups = (; point=_POINT)
    settings = _chain_settings(fixed_dense_prototype, prototype, texts, groups)
    round = kernel_method(ctx, texts, :round!;
        bindings, groups, constants=_nuts_constants(:blackjax, :dense; record=false, observe=_listens(texts),
            zero_turns=_zero_turns(texts, :blackjax)),
        phases=(; z=holds_data ? _data_phasepoint : euclidean_phasepoint), kept=_kept_fields(prototype, settings),
        settings)
    share = rk(_freeze_dense, (:steps, :masses, :phases, :cleared, :stopped, :changed, :positions, :densities, :gradients);
        averages=V, metrics=Array{T,3}, draws=Vector{Int}, positions=M, densities=V, gradients=M)
    sync = Transition((:step_size, :inverse_mass, :phase, :ready, :in_transition, :metric_changed,
            :position, :logdensity, :gradient),
        share, (:average_step, :inverse_mass, :n_draws, :model_position, :model_density, :model_gradient))
    admission = rk(_fixed_admission, (:result, :admitted, :active); summaries=M, verdicts=M, settle=Bool, thresholds=V)
    prototypes = method_prototypes(ctx)
    QuorumMethod(round, admission; summary=:summary, verdict=:verdict, phases=CENTERING_PHASES,
        statuses=CENTERING_STATUSES, prototypes, synchronize=sync, synchronize_when=:ready,
        data=holds_data ? (:data,) : (), inputs=added, extension_fields=_extension_fields(ctx, prototypes))
end

"""
Start one dense chain with separate root keys for warm-up and sampling. It holds the `data` of the prototype as they
are, as in [`warmuphmc_state`](@ref).
"""
function fixed_dense_state(method, prototype; key, sampling_key, position=prototype.position,
        step_size=prototype.step_size, inverse_mass=prototype.inverse_mass)
    T = eltype(prototype.position)
    position, step_size, inverse_mass = T.(position), T(step_size), T.(inverse_mass)
    size(position) == size(prototype.position) && all(isfinite, position) &&
        isfinite(step_size) && step_size > 0 && size(inverse_mass) == size(prototype.inverse_mass) &&
        LinearAlgebra.issymmetric(inverse_mass) && LinearAlgebra.isposdef(inverse_mass) ||
        throw(ArgumentError("invalid dense chain start"))
    _whmc_check_inputs(method, prototype)
    _whmc_start(method, merge(_whmc_workspace(method), _whmc_added(method, prototype),
        (; chain_key=_whmc_root_key(prototype.chain_key, key),
            sampling_key=_whmc_root_key(prototype.sampling_key, sampling_key), position, step_size,
            average_step=step_size, inverse_mass)))
end
