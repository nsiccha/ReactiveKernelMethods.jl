# Online centring on the emitted NUTS. A chain follows its own tree, one
# leapfrog step per evaluation, and its own windows: no chain waits for another
# chain's transition or window.

# The centring evidence of a chain that scores one point per trajectory or
# several: for every cell (row) and candidate (column), the running means of
# position and gradient in that candidate's frame, the sums of squares about
# them and the sum of the products of both deviations. `n` counts the
# observations and `groups` the trajectories that added one, both in the
# moments' floating-point type.
@kernel candidate_moments(n, groups, mean_q, mean_g, ssq_q, ssq_g, comoment) = begin
    # A candidate's loss is the correlation of position and gradient in its
    # frame, which is -1 where the frame makes the cell Gaussian. A candidate
    # has a loss once more than two trajectories have added to it.
    loss = ifelse.(groups > 2, comoment ./ sqrt.(ssq_q .* ssq_g), oftype(groups, NaN))

    # Welford's update with one observation of every cell and candidate.
    # `new_group` is one for a trajectory's first observation and zero after it.
    fit!(q, g, new_group) = begin
        n += 1
        groups += new_group
        share = 1 / n
        dq = q .- mean_q
        dg = g .- mean_g
        mean_q = mean_q .+ share .* dq
        mean_g = mean_g .+ share .* dg
        ssq_q = ssq_q .+ dq .* (q .- mean_q)
        ssq_g = ssq_g .+ dg .* (g .- mean_g)
        comoment = comoment .+ dq .* (g .- mean_g)
    end
    reset!() = begin
        n = zero(n)
        groups = zero(groups)
        mean_q = zero.(mean_q)
        mean_g = zero.(mean_g)
        ssq_q = zero.(ssq_q)
        ssq_g = zero.(ssq_g)
        comoment = zero.(comoment)
    end
end

@kernel _cell_values(values, indices) = begin
    cells = values[indices]
end

@kernel _step_summary(phase, step_size, divergences, count, estimate) = begin
    summary = _summarize(phase, step_size, divergences, count, estimate)
end

@kernel _centering_chain(point, key, chain_key, control, inverse_mass, step_size) = begin
    # A chain warms up over centring windows (1), tunes one terminal window (2),
    # samples (3), and ends completed (4) or exhausted (5).
    warming = phase == 1
    terminal = phase == 2
    sampling = phase == 3
    adapting = warming | terminal
    # A window scores the candidates and the metric on the draws of one kernel.
    scoring = warming | sampling
    window_end = step_index == window_length

    # The step size follows the acceptance rate while the chain adapts. `scores`
    # is the window's evidence about the controls, `spread` about the metric.
    da = dual_averaging(; target=target_acceptance)
    scores = candidate_moments()
    spread = diagonal_moments(; metric=inverse_mass)

    # The chain's point in the model frame, and each cell's location and log
    # scale there.
    model_position = to_model(point.position, control)
    jacobian = log_jacobian(point.position, control)
    location, log_scale = model_geometry(model_position)
    # The point as every candidate's frame would hold it, cells by row and
    # candidates by column. A cell at control c holds q = c l + z exp(c s) for
    # its location l, log scale s and model-frame value z. Candidate t holds
    # t l + z exp(t s), and the gradient of that coordinate scales inversely.
    cell_q = cells(point.position, indices)
    cell_g = cells(point.gradient, indices)
    shift = transpose(candidates) .- control
    candidate_q = transpose(candidates) .* location .+ (cell_q .- control .* location) .* exp.(shift .* log_scale)
    candidate_g = cell_g .* exp.(-shift .* log_scale)
    # Each cell's first candidate with the smallest loss. A cell without a
    # scored candidate keeps its control.
    selected = select(scores.loss, candidates, control)

    # A chain evaluates until it is done, except while it waits to continue in
    # the frame of new controls. A transition that would retain a draw needs
    # room in the round's trace, and the trace holds one epoch's draws.
    active = (phase <= 3) & !reframe_pending
    starting = !in_transition & !(sampling & ((restarts != trace_epoch) | (trace_count >= segment_length)))
    mass = stream_mass(sample_moments, density_sum, draw_index, mass_prefix, mass_prefix_count)
    summary = summarize(phase, step_size, sampling_divergences, draw_index, mass)

    # ---- The NUTS seam: all that this chain reads or writes of the NUTS state,
    # besides the phase point `point` (position, gradient, logdensity).
    start_transition!() = begin
        key = transition_key(chain_key, transitions)
        begin_transition!()
        begin_doubling!()
        in_transition = true
    end
    # One gradient evaluation: a leapfrog step of the chain's tree. The step
    # that ends the tree ends the transition.
    evaluation!() = begin
        if starting
            start_transition!()
        end
        if in_transition
            nuts_advance!()
            evaluations += 1
            if !in_transition
                accepted = acceptance_rate
                divergent = diverged
                finish_transition!()
            end
        end
    end
    # ---- End of the NUTS seam.

    # The work at the end of one transition: step-size adaptation, the
    # window's evidence and a retained draw.
    finish_transition!() = begin
        transitions += 1
        step_index += 1
        if adapting
            if divergent
                warmup_divergences += 1
            end
            if blackjax
                fit_used!(da, accepted)
            else
                fit!(da, accepted)
            end
            step_size = da.step
        end
        if scoring
            fit!(scores, candidate_q, candidate_g, 1)
            fit!(spread, point.position, point.gradient)
        end
        if sampling
            # A draw is kept in the model frame, with the model's log density.
            (draws, log_densities, trace_prefix, trace_divergent, trace_count, draw_index,
                sampling_divergences, sample_moments, density_sum) =
                record_sample(draws, log_densities, trace_prefix, trace_divergent, trace_count,
                    draw_index, n_draws, sampling_divergences, sample_moments, density_sum,
                    model_position, point.logdensity, jacobian, divergent)
        end
        if window_end
            finish_window!()
        end
        if sampling & (draw_index >= n_draws)
            phase = 4
        end
    end

    # The end of a window of `window_length` transitions.
    finish_window!() = begin
        step_index = 0
        if warming
            # Judge the metric the window started with, then adopt the window's tuning.
            window_condition = spread.condition
            step_size = da.average
            inverse_mass = spread.refit
            window_index += 1
            # An adaptive chain converges when the window's draws fit that
            # metric. A fixed schedule runs `max_windows` windows.
            converged = adaptive & (window_condition < variance_cond_target)
            spent = window_index >= max_windows
            # A chain that leaves warm-up keeps its controls, as WarmupHMC
            # selects only at windows that restart. A fixed schedule selects at
            # every window.
            if converged | (adaptive & spent)
                pending_control = control
            else
                pending_control = selected
            end
            if converged | (!adaptive & spent)
                phase = 2
            elseif spent
                phase = 5
            end
            record_window!()
        elseif terminal
            step_size = da.average
            phase = ifelse(n_draws > 0, 3, 4)
        elseif sampling
            # As in WarmupHMC, a window that keeps draws is tested against the
            # frozen metric too, except the one that reaches `n_draws`. One
            # that fails restarts warm-up where the chain is: it drops the kept
            # draws, selects controls from its own evidence and counts as a
            # window.
            window_condition = spread.condition
            if adaptive & (draw_index < n_draws) & (window_condition >= variance_cond_target)
                restarts += 1
                window_index += 1
                phase = ifelse(window_index >= max_windows, 5, 1)
                draw_index = 0
                sampling_divergences = 0
                sample_moments = zero.(sample_moments)
                density_sum = zero(density_sum)
                pending_control = selected
                record_window!()
            end
        end
        reset!(scores)
        reset!(spread)
        if adapting
            restart!(da, step_size)
        end
    end
    # The window's condition and the controls that follow it. New controls
    # change the sampler's frame, which `reframe!` does between rounds.
    record_window!() = begin
        if window_index <= max_windows
            condition_history[window_index] = window_condition
            control_history[:, window_index] = pending_control
        end
        reframe_pending = any(pending_control .!= control)
    end
    # Continue from the same model-frame point in the frame of the new controls.
    reframe!() = begin
        moved = from_model(model_position, pending_control)
        control = pending_control
        point.position = moved
        reframe_pending = false
    end

    round!() = begin
        trace_count = 0
        trace_epoch = restarts
        trace_start = draw_index
        trace_transition_start = transitions
        if evaluations == 0
            restart!(da, step_size)
        end
        for _ in 1:segment_evaluations
            if active
                evaluation!()
            end
        end
    end
end

"""
    adaptive_centering_prototype(T, dimension; indices, control, kwargs...)

Fixed-shape exemplars and settings of one chain of
[`adaptive_centering_method`](@ref) on the emitted NUTS. `indices` gives the
coordinate of each centring cell and `control` its starting control in [0, 1];
`candidates` (default `0:0.1:1`) are the controls every cell is scored at.

`schedule=:quorum` runs centring windows of `window_length` transitions until
the chain converges, at most `max_windows`. `schedule=:fixed` runs exactly
`max_windows` windows, and zero skips straight to the terminal tuning window.
`n_draws` draws are kept after warm-up. `variance_cond_target` bounds the
window condition of a converged chain, and `target_acceptance` is the
acceptance rate dual averaging aims at.

One quorum round is `segment_evaluations` gradient evaluations of every chain.
`segment_length` draws bound a round's streamed trace: a chain waits for the
next round rather than overfill it. `rule` is the NUTS rule, `:dynamichmc` or
`:blackjax`, and also the order of the dual-averaging update. `position`,
`step_size` and the diagonal `inverse_mass` are the defaults a chain starts
from; [`centering_state`](@ref) replaces them per chain.
"""
function adaptive_centering_prototype(::Type{T}, dimension::Integer; indices, control,
        candidates=collect(0.0:0.1:1.0), schedule::Symbol=:quorum,
        max_windows::Integer=(schedule === :quorum ? 16 : 8), window_length::Integer=100,
        n_draws::Integer=400, variance_cond_target::Real=2.0, target_acceptance::Real=0.8,
        max_tree_depth=10, segment_evaluations::Integer=256, segment_length::Integer=128,
        rule::Symbol=:dynamichmc, key=UInt64(0), chain_key=key, position=zeros(T, dimension),
        step_size::Real=1.0, inverse_mass=ones(T, dimension)) where {T<:AbstractFloat}
    D = _whmc_depth(max_tree_depth)
    d = Int(dimension)
    d > 0 || throw(ArgumentError("the warm-up needs a nonempty position"))
    n = length(control)
    n > 0 && length(indices) == n || throw(DimensionMismatch("one coordinate index per centring cell, at least one"))
    all(i -> 1 <= i <= d, indices) || throw(ArgumentError("cell index outside the position"))
    allunique(indices) || throw(ArgumentError("duplicate centring cell"))
    all(c -> 0 <= c <= 1, control) || throw(ArgumentError("controls must lie in [0, 1]"))
    !isempty(candidates) && all(c -> 0 <= c <= 1, candidates) ||
        throw(ArgumentError("candidates must lie in [0, 1], at least one"))
    schedule in (:quorum, :fixed) || throw(ArgumentError("schedule must be :quorum or :fixed"))
    rule in (:dynamichmc, :blackjax) || throw(ArgumentError("rule must be :dynamichmc or :blackjax"))
    window_length >= 3 && n_draws >= 0 && max_windows >= 0 || throw(ArgumentError("invalid warm-up or draw counts"))
    schedule === :quorum && max_windows < 1 && throw(ArgumentError("a quorum schedule needs at least one window"))
    segment_length >= 1 && segment_evaluations >= 1 || throw(ArgumentError("rounds need evaluations and trace room"))
    variance_cond_target > 1 || throw(ArgumentError("variance_cond_target must exceed 1"))
    0 < target_acceptance < 1 || throw(ArgumentError("target_acceptance must lie in (0, 1)"))
    isfinite(step_size) && step_size > 0 || throw(ArgumentError("step_size must be positive and finite"))
    inputs = _whmc_inputs(T, d, n, position, inverse_mass, control)
    adaptive = schedule === :quorum
    S, K = Int(segment_length), length(candidates)
    # A history keeps one entry per window; an empty one still has a layout.
    windows = max(Int(max_windows), 1)
    # DynamicHMC's rule also keeps the last momentum of each pending subtree.
    trees = rule === :dynamichmc ? (; checkpoint_last=zeros(T, D, d)) : (;)
    (; control=inputs.control, inverse_mass=inputs.inverse_mass, key, chain_key, step_size=T(step_size),
       max_depth=D, divergence_threshold=T(1000), position=inputs.position,
       checkpoint_first=zeros(T, D, d), checkpoint_sum=zeros(T, D, d), trees..., in_transition=false,
       phase=(!adaptive && max_windows == 0) ? 2 : 1, segment_evaluations=Int(segment_evaluations),
       segment_length=S, indices=collect(Int, indices), candidates=collect(T, candidates),
       window_length=Int(window_length), n_draws=Int(n_draws), max_windows=Int(max_windows), adaptive,
       variance_cond_target=T(variance_cond_target), target_acceptance=T(target_acceptance),
       da_mu=zero(T), da_m=1, da_hbar=zero(T), da_log_step=zero(T), da_log_step_bar=zero(T),
       scores_n=zero(T), scores_groups=zero(T), scores_mean_q=zeros(T, n, K), scores_mean_g=zeros(T, n, K),
       scores_ssq_q=zeros(T, n, K), scores_ssq_g=zeros(T, n, K), scores_comoment=zeros(T, n, K),
       spread_n=zero(T), spread_mean_q=zeros(T, d), spread_ssq_q=zeros(T, d),
       spread_mean_g=zeros(T, d), spread_ssq_g=zeros(T, d),
       step_index=0, window_index=0, window_condition=T(Inf), restarts=0, evaluations=0,
       warmup_divergences=0, sampling_divergences=0, draw_index=0,
       control_history=zeros(T, n, windows), condition_history=zeros(T, windows),
       pending_control=copy(inputs.control), reframe_pending=false,
       draws=zeros(T, d, S), log_densities=zeros(T, S), _stream_initial(T, d, S)...,
       verdict=T[0, NaN, NaN, NaN])
end

# The NUTS rule a prototype was built for.
_centering_rule(prototype::NamedTuple) = haskey(prototype, :checkpoint_last) ? :dynamichmc : :blackjax

function _centering_nuts_method(; to_model, from_model, log_jacobian, geometry, value_and_gradient,
        prototype::NamedTuple, randomness)
    T = eltype(prototype.position)
    d, n = length(prototype.position), length(prototype.control)
    K = length(prototype.candidates)
    rule = _centering_rule(prototype)
    k = _nuts_kernels(T, :diagonal, rule)
    stream = _stream_kernels(T)
    V = Vector{T}
    rk(spec, want; types...) = PureKernel(spec; have=Tuple(keys(types)), want, types=(; types...))
    bindings = (; target=value_and_gradient, kinetic_velocity=k.velocity, drift=k.drift_velocity,
        hamiltonian_difference=k.energy_error, uturn=k.turn, k.logaddexp, randomness...,
        to_model, from_model, log_jacobian, model_geometry=geometry,
        cells=rk(_cell_values, :cells; values=V, indices=Vector{Int}),
        select=rk(select_controls, :selected; losses=Matrix{T}, candidates=V, current=V),
        record_sample=stream.record, stream_mass=stream.mass,
        summarize=rk(_step_summary, :summary; phase=Int, step_size=T, divergences=Int, count=Int, estimate=V))
    z = zero(T)
    hints = (; eval=(z, zeros(T, d)), velocity=zeros(T, d), drift_velocity=zeros(T, d),
        momentum0=zeros(T, d), _whmc_key_hints(prototype.key)..., forward=false, signed_step=z,
        model_position=zeros(T, d), jacobian=z, location=zeros(T, n), log_scale=zeros(T, n),
        cell_q=zeros(T, n), cell_g=zeros(T, n), selected=zeros(T, n), moved=zeros(T, d),
        mass=zeros(T, 2), summary=zeros(T, 6))
    ctx = MethodSource(; inputs=prototype, hints)
    round, between = kernel_method(ctx, (_euclidean_phasepoint, _nuts_tree, _centering_chain),
        (:round!, :reframe!); bindings, groups=_nuts_fields(rule),
        constants=(; blackjax=rule === :blackjax, record=false, observe=false))
    QuorumMethod(round, _centering_admission(T); summary=:summary, verdict=:verdict,
        phases=CENTERING_PHASES, statuses=CENTERING_STATUSES, prototypes=method_prototypes(ctx),
        between, between_when=:reframe_pending)
end

"""
    centering_state(method, prototype; key, position=prototype.position,
        control=prototype.control, step_size=prototype.step_size,
        inverse_mass=prototype.inverse_mass)

One chain's initial state for [`adaptive_centering_method`](@ref) on the
emitted NUTS, with `key` as the chain's root key. `position` is the start in
the sampler's frame at `control`: for a start `m` in the model frame it is
`invoke_kernel(from_model, m, control)`. `step_size` and the diagonal
`inverse_mass` are the first window's starting tuning. The chain owns its
copies of the inputs.
"""
function centering_state(method::QuorumMethod, prototype::NamedTuple; key, position=prototype.position,
        control=prototype.control, step_size::Real=prototype.step_size, inverse_mass=prototype.inverse_mass)
    T = eltype(prototype.position)
    inputs = _whmc_inputs(T, length(prototype.position), length(prototype.control),
        position, inverse_mass, control)
    all(c -> 0 <= c <= 1, inputs.control) || throw(ArgumentError("controls must lie in [0, 1]"))
    isfinite(step_size) && step_size > 0 || throw(ArgumentError("step_size must be positive and finite"))
    graph = method.method.graph
    # Local workspace starts at zero; every local is written before it is read.
    values = merge(_whmc_workspace(method), prototype, inputs,
        (; chain_key=key, step_size=T(step_size), pending_control=copy(inputs.control)))
    MethodState(graph; (q.name => deepcopy(values[q.name]) for q in graph.quantities if q.kernel === nothing)...)
end
