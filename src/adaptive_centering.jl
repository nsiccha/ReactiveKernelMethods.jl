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
@kernel _at_window_end(step_index, window_length) = begin
    at_end = step_index == window_length
end
@kernel _count_divergent(count, divergent) = begin
    updated_count = count + divergent
end

"""
    adaptive_centering_method(; to_model, from_model, geometry, sampler_init, sampler_step)

Construct the online window method from target-independent quantities.
The three pure RK kernels have interfaces `(position, control) -> model_position`,
`(model_position, control) -> position`, and `model_position -> (location, log_scale)`.
Geometry is in the model frame and lists one entry per adapted cell.

The sampler is opaque: `init(key, position, control, window_length) -> sampler_state` and
`step(key, sampler_state, control, adapting, window_end) ->
(key, sampler_state, position, gradient, divergent)`.
It owns NUTS and its existing linear tuning machinery. Each transition supplies
one retained draw to the shared centring scorer. Controls are selected after
each window. A terminal window tunes the final frame before sampling freezes
all adaptation. Model-frame draws are independent of subsequent controls.
`warmup_divergences` and `sampling_divergences` count the sampler's divergence
flags across every transition in the respective phases, including terminal tuning.
"""
function adaptive_centering_method(; to_model::PureKernel, from_model::PureKernel,
        geometry::PureKernel, sampler_init::BlackBoxKernel, sampler_step::BlackBoxKernel,
        float_type::Type{T}=Float64) where {T<:AbstractFloat}
    vector, matrix = Vector{T}, Matrix{T}
    empty = PureKernel(_empty_accumulator; have=(:control, :candidates), want=:accumulator,
        types=(control=vector, candidates=vector))
    score = PureKernel(_score_draw;
        have=(:acc, :position, :gradient, :control, :geometry, :indices, :candidates), want=:updated,
        types=(acc=matrix, position=vector, gradient=vector, control=vector,
            geometry=Tuple{vector, vector}, indices=Vector{Int}, candidates=vector))
    select = PureKernel(_select_window; have=(:acc, :control, :candidates), want=:selected,
        types=(acc=matrix, control=vector, candidates=vector))
    record = PureKernel(_record; have=(:buffer, :column, :index), want=:recorded,
        types=(buffer=matrix, column=vector, index=Int))
    at_end = PureKernel(_at_window_end; have=(:step_index, :window_length), want=:at_end,
        types=(step_index=Int, window_length=Int))
    count_divergent = PureKernel(_count_divergent; have=(:count, :divergent), want=:updated_count,
        types=(count=Int, divergent=Bool))
    sources = (:key, :model_position, :control, :indices, :candidates, :n_windows,
        :window_length, :n_draws, :draws, :control_history, :draw_index, :window_index,
        :step_index, :adapting, :position, :gradient, :divergent,
        :warmup_divergences, :sampling_divergences)
    graph = MethodGraph([
        Quantity.(sources)...,
        Quantity(:initial_position, (:model_position, :control), from_model),
        Quantity(:sampler_state, (:key, :initial_position, :control, :window_length), sampler_init),
        Quantity(:current_model, (:position, :control), to_model),
        Quantity(:geometry, (:current_model,), geometry),
        Quantity(:accumulator, (:control, :candidates), empty),
        Quantity(:updated_accumulator, (:accumulator, :position, :gradient, :control, :geometry, :indices, :candidates), score),
        Quantity(:selected_control, (:accumulator, :control, :candidates), select),
        Quantity(:window_end, (:step_index, :window_length), at_end),
    ])
    step = Transition((:key, :sampler_state, :position, :gradient, :divergent), sampler_step,
        (:key, :sampler_state, :control, :adapting, :window_end))
    warmup_step = Sequence(step,
        Transition(:warmup_divergences, count_divergent, (:warmup_divergences, :divergent)))
    sampling_step = Sequence(step,
        Transition(:sampling_divergences, count_divergent, (:sampling_divergences, :divergent)))
    window = Sequence(
        Repeat(:window_length, Sequence(warmup_step, Assign(:accumulator, :updated_accumulator)); index=:step_index),
        Transition(:control_history, record, (:control_history, :selected_control, :window_index)),
        Publish((:model_position, :control), (:current_model, :selected_control)),
    )
    MethodSpec(graph, Sequence(
        Repeat(:n_windows, window; index=:window_index),
        Repeat(:window_length, warmup_step; index=:step_index),
        SetValue(:adapting, false),
        Repeat(:n_draws, Sequence(sampling_step,
            Transition(:draws, record, (:draws, :current_model, :draw_index))); index=:draw_index),
    ))
end

function centering_state(method::MethodSpec; key, model_position, control, indices,
        candidates=collect(0.0:0.1:1.0), n_windows=4, window_length=100, n_draws=400)
    length(indices) == length(control) || throw(DimensionMismatch("one control per centring cell"))
    all(i -> 1 <= i <= length(model_position), indices) || throw(ArgumentError("cell index outside model position"))
    length(unique(indices)) == length(indices) || throw(ArgumentError("duplicate centring cell"))
    all(c -> 0 <= c <= 1, control) || throw(ArgumentError("controls must lie in [0, 1]"))
    all(c -> 0 <= c <= 1, candidates) || throw(ArgumentError("candidates must lie in [0, 1]"))
    n_windows >= 0 && window_length >= 3 && n_draws >= 0 || throw(ArgumentError("invalid warm-up or draw counts"))
    T = eltype(model_position)
    MethodState(method.graph; key, model_position=copy(model_position), control=copy(control),
        indices=collect(indices), candidates=T.(candidates), n_windows, window_length, n_draws,
        draws=zeros(T, length(model_position), n_draws), control_history=zeros(T, length(control), n_windows),
        draw_index=0, window_index=0, step_index=0, adapting=true,
        position=copy(model_position), gradient=zeros(T, length(model_position)), divergent=false,
        warmup_divergences=0, sampling_divergences=0)
end
