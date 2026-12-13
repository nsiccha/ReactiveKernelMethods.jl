# The caller keeps a transition's variates live. Reconstruct the current
# doubling's three reads on resume so no key in the carry owns a tape.
@kernel _nuts_advance(variates, transition, in_transition) = begin
    advance!() = begin
        key = segment_key(variates, transition)
        if in_transition
            tree_key = key
            forward, subtree_key, choice_key = doubling(tree_key, num_doublings)
        else
            begin_transition!()
            begin_doubling!()
            in_transition = true
        end
        nuts_advance!()
    end
end

# Live across leaves. The caller passes the point separately so it can also
# replace the chart and its cached evaluation at a transition boundary.
function _advance_slots(rule)
    (:in_transition, :n_states, :num_doublings, :valid_depth, :subtree_size, :leaf_index,
        :energy0, :weight, :sum_log_accept, :momentum, :momentum_sum, :old_far, :old_near,
        :first_momentum, :sub_weight, :sub_accept,
        _nuts_bundle(:left, _NUTS_PHASE)..., _nuts_bundle(:right, _NUTS_PHASE)...,
        _nuts_bundle(:proposal, _NUTS_DRAW)..., _nuts_bundle(:sub, _NUTS_DRAW)...,
        :checkpoint_first, :checkpoint_sum,
        (rule === :blackjax ? (:sub_sum,) : (:span_sum, :checkpoint_last))...)
end

"""
    nuts_advance_state(position, max_depth; rule=:dynamichmc)

Initial opaque tree for [`nuts_advance_kernel`](@ref). Supply this once per
chain, then carry the returned tree even across transitions. Its layout
depends on the rule, dimension, positive depth limit and floating-point type.
No target or random inputs are needed.
"""
function nuts_advance_state(position::AbstractVector{T}, max_depth::Integer;
        rule=:dynamichmc) where {T<:AbstractFloat}
    rule in (:blackjax, :dynamichmc) || throw(ArgumentError("unknown stopping rule $rule"))
    1 <= max_depth < 8sizeof(Int) - 1 || throw(ArgumentError("invalid advance depth limit"))
    d = length(position)
    d > 0 || throw(ArgumentError("NUTS requires a nonempty position"))
    values = _nuts_workspace_defaults(false; scalar=zero(T), count=0, flag=false,
        vector=zeros(T, d), checkpoint=zeros(T, max_depth, d), tape_matrix=nothing, tape_vector=nothing)
    values[:in_transition] = false
    (; (n => values[n] for n in _advance_slots(rule))...)
end

const _ADVANCE_OUTPUTS = (:position, :logdensity, :gradient, :depth, :diverged, :acceptance_rate)

function _advance_result(call, slots)
    fields = (_ADVANCE_OUTPUTS..., slots...)
    read(n) = :(updated[$(findfirst(==(n), fields))])
    tree = Expr(:tuple, (Expr(:(=), n, read(n)) for n in slots)...)
    quote
        updated = $call
        (tree=$tree, position=$(read(:position)), logdensity=$(read(:logdensity)),
         gradient=$(read(:gradient)), done=!$(read(:in_transition)), n_states=$(read(:n_states)),
         depth=$(read(:depth)), diverged=$(read(:diverged)), acceptance_rate=$(read(:acceptance_rate)))
    end
end

function _advance_program(T, rule, metric, value_and_gradient; variates, position, control,
        step_size, inverse_mass, max_depth, divergence_threshold, logdensity, gradient,
        metric_directions, metric_variances)
    logdensity === nothing && throw(ArgumentError("advancing requires a cached log density and gradient"))
    method = _replay_method(T, rule, metric, value_and_gradient, _nuts_advance, :advance!,
        (; transition=Int, in_transition=Bool))
    graph = method.graph
    values = _replay_prototypes(method; variates, position, control, step_size, inverse_mass,
        n_transitions=1, max_depth, divergence_threshold, logdensity, gradient,
        metric_directions, metric_variances)
    values[:in_transition] = false
    slots = _advance_slots(rule)
    inputs = nuts_inputs(method)
    outputs = (_ADVANCE_OUTPUTS..., slots...)
    program = resolve_method(method; valid=inputs, outputs)
    prototypes = (; (q.name => values[q.name] for q in graph.quantities)...)
    program, prototypes
end

"""
    nuts_advance_kernel(; value_and_gradient, rule=:dynamichmc, metric=:diagonal,
        float_type=Float64, bindings=(;), variates, position, logdensity, gradient,
        step_size, inverse_mass, control, max_depth=10, divergence_threshold=1000,
        metric_directions=nothing, metric_variances=nothing)

A portable `PureKernel` for one leapfrog step with the metric, variates and
stopping rule of [`nuts_segment_method`](@ref). Prototypes fix types only.
Pass, in order, `tree`, `variates`, `transition` (one-based column), `position`,
`logdensity`, `gradient`, `step_size`, `inverse_mass`, then for `:lowrank` only
`metric_directions` and `metric_variances`, then `control`, `max_depth` (positive)
and `divergence_threshold`. Start with [`nuts_advance_state`](@ref) and a cached
value and gradient. Every call evaluates the target once.

The one result has fields, in order, `tree`, `position`, `logdensity`, `gradient`,
`done`, `n_states`, `depth`, `diverged`, `acceptance_rate`. Feed the first four
back on every call. Until `done`, these include the integrator's current point,
and all other inputs must stay fixed. Only on `done` is the point a draw and
the diagnostic record complete. Then update the step size if adapting, select
the next variates and call again to begin the next tree. A new chart requires
the corresponding point and cache. Use a fresh tree if the layout changes.
"""
function nuts_advance_kernel(; value_and_gradient, rule=:dynamichmc, metric=:diagonal,
        float_type::Type{T}=Float64, bindings::NamedTuple=(;), variates, position, logdensity,
        gradient, step_size, inverse_mass, control, max_depth::Integer=10, divergence_threshold=1000,
        metric_directions=nothing, metric_variances=nothing) where {T<:AbstractFloat}
    program, prototypes = _advance_program(T, rule, metric, value_and_gradient; variates, position,
        logdensity, gradient, step_size, inverse_mass, control, max_depth, divergence_threshold,
        metric_directions, metric_variances)
    graph, inputs = program.graph, program.inputs
    tree = nuts_advance_state(position, max_depth; rule)
    slots = keys(tree)
    advance = resolved_kernel(program, prototypes; bindings)
    entry = (:tree, :variates, :transition, :position, :logdensity, :gradient, :step_size,
        _nuts_metric_entry(metric)..., :control, :max_depth, :divergence_threshold)
    defaults = _replay_defaults(graph, T, :dimension)
    foreach(n -> defaults[n] = n, entry)
    for (i, n) in enumerate(slots)
        defaults[n] = :(tree[$i])
    end
    checks = _replay_checks(graph, :dimension, :transition, true)
    checkpoint = defaults[:checkpoint_first]
    push!(checks.args, quote
        if transition < 1 || max_depth < 1
            throw(ArgumentError("transition and max_depth must be positive"))
        end
        if size($checkpoint, 1) != max_depth || size($checkpoint, 2) != dimension
            throw(DimensionMismatch("tree must match max_depth and position"))
        end
    end)
    _portable_kernel(_portable_entry(:nuts_advance, advance, entry, (; tree, prototypes...),
        defaults, inputs, checks; wrap=call -> _advance_result(call, slots)))
end
