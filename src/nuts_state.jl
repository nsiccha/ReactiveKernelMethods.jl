const _NUTS_VECTOR_SLOTS = (:position, :momentum0, :momentum, :momentum_sum,
    :first_momentum, :span_first, :span_sum, :saved_first, :saved_sum,
    :merged_sum, :rho, :v_a, :v_d, :old_far, :old_near)
const _NUTS_SCALAR_SLOTS = (:step_size, :divergence_threshold, :energy0, :weight,
    :sum_log_accept, :sub_weight, :sub_accept, :probability, :log_switch, :acceptance_rate)
const _NUTS_COUNT_SLOTS = (:max_depth, :depth, :num_doublings, :valid_depth,
    :n_states, :subtree_size, :leaf_index, :level, :bits)
const _NUTS_FLAG_SLOTS = (:forward, :diverged, :turning, :span_turn, :take, :valid_subtree)
const _NUTS_TAPES = (:leaf_positions, :leaf_gradients, :energy_errors, :leaf_weights)
const _NUTS_KEYS = (:key, :tree_key, :subtree_key, :choice_key)

function _nuts_sources(rule, record)
    names = Symbol[:control, :inverse_mass, _NUTS_KEYS..., _NUTS_VECTOR_SLOTS...,
        _NUTS_SCALAR_SLOTS..., _NUTS_COUNT_SLOTS..., _NUTS_FLAG_SLOTS...,
        :checkpoint_first, :checkpoint_sum]
    for (prefix, fields) in ((:left, _NUTS_PHASE), (:right, _NUTS_PHASE),
            (:proposal, _NUTS_DRAW), (:sub, _NUTS_DRAW))
        append!(names, _nuts_bundle(prefix, fields))
    end
    if rule === :blackjax
        push!(names, :sub_sum)
    else
        append!(names, (:checkpoint_last, :saved_last, :v_c, :v_b, :cross_turn))
    end
    record && append!(names, (_NUTS_TAPES..., :unit_weight, :zero_weight, :stay_probability, :row_weight, :old_row, :new_row))
    Quantity.(names)
end

function _nuts_source(::Type{T}, rule, metric, record) where {T}
    V, M = Vector{T}, Matrix{T}
    types = _nuts_workspace_defaults(record; scalar=T, count=Int, flag=Bool,
        vector=V, checkpoint=M, tape_matrix=M, tape_vector=V)
    merge!(types, pairs((; control=Any, key=Any, tree_key=Any, subtree_key=Any, choice_key=Any,
        inverse_mass=metric === :diagonal ? V : M,
        logdensity=T, gradient=V, eval=Tuple{T,V})))
    groups = (; phase=_NUTS_PHASE, draw=_NUTS_DRAW,
        left=_nuts_bundle(:left, _NUTS_PHASE), right=_nuts_bundle(:right, _NUTS_PHASE),
        proposal=_nuts_bundle(:proposal, _NUTS_DRAW), subtree_proposal=_nuts_bundle(:sub, _NUTS_DRAW))
    MethodSource(types; quantities=_nuts_sources(rule, record), groups)
end

"""Ordered arguments to resolve_method for a cold or cached NUTS transition."""
function nuts_inputs(method::MethodSpec; cached=true)
    sources = Tuple(q.name for q in method.graph.quantities if q.kernel === nothing)
    cached ? (sources..., :logdensity, :gradient) : sources
end

"""Selected chain state, transition diagnostics, endpoints, and optional leaf tape."""
function nuts_outputs(method::MethodSpec)
    common = (:position, :logdensity, :gradient, :energy, :momentum0, :n_states, :depth,
        :num_doublings, :diverged, :turning, :acceptance_rate,
        _nuts_bundle(:left, _NUTS_PHASE)..., _nuts_bundle(:right, _NUTS_PHASE)...)
    haskey(method.graph.index, :leaf_weights) ? (common..., _NUTS_TAPES...) : common
end

_nuts_workspace_defaults(graph::MethodGraph; kwargs...) =
    _nuts_workspace_defaults(haskey(graph.index, :leaf_weights); kwargs...)

function _nuts_workspace_defaults(record::Bool; scalar, count, flag, vector, checkpoint, tape_matrix, tape_vector)
    values = Dict{Symbol,Any}()
    function put(names, prototype)
        for name in names
            values[name] = prototype
        end
    end
    put((_NUTS_VECTOR_SLOTS..., :sub_sum, :saved_last, :v_c, :v_b, :velocity, :drift_velocity), vector)
    put((_NUTS_SCALAR_SLOTS..., :kinetic, :energy, :energy_error, :leaf_log_accept,
        :signed_step, :unit_weight), scalar)
    put(_NUTS_COUNT_SLOTS, count)
    put((_NUTS_FLAG_SLOTS..., :cross_turn, :leaf_diverged, :expanding,
        :integrating, :first_leaf, :merge_pending), flag)
    put((:checkpoint_first, :checkpoint_sum, :checkpoint_last), checkpoint)
    for prefix in (:left, :right, :proposal, :sub)
        put(_nuts_bundle(prefix, (:position, :momentum, :gradient)), vector)
        put(_nuts_bundle(prefix, (:logdensity, :energy)), scalar)
    end
    if record
        put((:old_row,:new_row), count)
        put((:zero_weight,:stay_probability,:row_weight), scalar)
        put((:leaf_positions, :leaf_gradients), tape_matrix)
        put((:energy_errors, :leaf_weights), tape_vector)
    end
    values
end

"""
    reactive_nuts_prototypes(method; key, position, control, step_size, inverse_mass,
        max_depth=10, divergence_threshold=1000, logdensity=nothing, gradient=nothing,
        tree_key=..., subtree_key=..., choice_key=...)

Named entry values and shape exemplars for every intermediate, constructed without
evaluating the target or drawing randomness. A diagonal inverse mass is a vector,
a dense inverse mass is a symmetric positive definite matrix. Array prototypes
are borrowed and can share storage. Record-enabled methods use a fixed tape of
2^max_depth entries. Checkpoints have shape (max_depth, length(position)).
"""
function reactive_nuts_prototypes(method::MethodSpec; key, position, control, step_size,
        inverse_mass, max_depth::Integer=10, divergence_threshold=1000,
        logdensity=nothing, gradient=nothing, tree_key=key, subtree_key=nothing, choice_key=nothing)
    graph = method.graph
    metric_type = graph.quantities[graph.index[:velocity]].kernel.types.metric
    T = eltype(metric_type)
    position isa AbstractVector{T} || throw(ArgumentError("position must be a vector of $T"))
    d = length(position)
    d > 0 || throw(ArgumentError("NUTS requires a nonempty position"))
    0 <= max_depth < 8sizeof(Int) - 1 || throw(ArgumentError("max_depth exceeds the integer tree capacity"))
    depth = Int(max_depth)
    expected = metric_type <: AbstractVector ? (d,) : (d, d)
    size(inverse_mass) == expected || throw(DimensionMismatch("inverse_mass must have shape $expected"))
    mass = convert(metric_type, inverse_mass)
    good_mass = all(isfinite, mass) && (mass isa Vector ? all(>(0), mass) :
        LinearAlgebra.issymmetric(mass) && LinearAlgebra.isposdef(mass))
    good_mass || throw(ArgumentError("inverse_mass must be positive definite"))
    dt, threshold = T(step_size), T(divergence_threshold)
    isfinite(dt) && dt > 0 && threshold >= 0 ||
        throw(ArgumentError("positive finite step_size and nonnegative divergence_threshold required"))
    (logdensity === nothing) == (gradient === nothing) ||
        throw(ArgumentError("supply logdensity and gradient together"))
    gradient === nothing || size(gradient) == (d,) || throw(DimensionMismatch("gradient"))
    vec = zeros(T, d)
    value = logdensity === nothing ? zero(T) : T(logdensity)
    grad = gradient === nothing ? vec : convert(Vector{T}, gradient)
    ckpt = zeros(T, depth, d)
    record = haskey(graph.index, :leaf_weights)
    capacity = record ? 1 << depth : 0
    values = _nuts_workspace_defaults(graph; scalar=zero(T), count=0, flag=false,
        vector=vec, checkpoint=ckpt, tape_matrix=record ? zeros(T, capacity, d) : nothing,
        tape_vector=record ? zeros(T, capacity) : nothing)
    injected = key isa Tuple{AbstractVector, AbstractVector{Bool}, AbstractVector, AbstractVector}
    if injected
        size(key[1]) == (d,) && length(key[2]) >= depth && length(key[3]) >= (1 << depth) - 1 &&
            length(key[4]) >= depth || throw(DimensionMismatch("injected NUTS tape is too short"))
        all(u -> 0 <= u < 1, key[3]) && all(u -> 0 <= u < 1, key[4]) ||
            throw(ArgumentError("injected uniforms must be in [0, 1)"))
        eltype(key[1]) === T || throw(ArgumentError("injected momentum must have element type $T"))
    end
    sub = subtree_key === nothing ? (injected ? (key[3], 1) : key) : subtree_key
    choice = choice_key === nothing ? (injected ? zero(eltype(key[4])) : key) : choice_key
    merge!(values, graph.implicit, pairs((; key, tree_key, subtree_key=sub, choice_key=choice,
        position=convert(Vector{T}, position), control, step_size=dt, inverse_mass=mass,
        max_depth=depth, divergence_threshold=threshold, logdensity=value, gradient=grad,
        eval=(value, grad))))
    (; (q.name => values[q.name] for q in graph.quantities)...)
end

"""Initialize the interpreter. Supplying logdensity and gradient reuses both."""
function reactive_nuts_state(method::MethodSpec; logdensity=nothing, gradient=nothing, kwargs...)
    values = reactive_nuts_prototypes(method; logdensity, gradient, kwargs...)
    inputs = nuts_inputs(method; cached=logdensity !== nothing)
    MethodState(method.graph; (n => getproperty(values, n) for n in inputs)...)
end
