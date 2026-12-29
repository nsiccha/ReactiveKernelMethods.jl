# The caller keeps a transition's variates live, or gives the chain's key again.
# Reconstruct the current doubling's three reads and its signed step size on
# resume, so no key in the carry owns a tape. What names the draws is a state
# of its own, as in a segment (`_tape_draws`).
@kernel _nuts_advance(transition, in_transition) = begin
    advance!() = begin
        name_draws!(transition)
        if in_transition
            tree_key = key
            forward, subtree_key, choice_key = doubling(tree_key, num_doublings)
            signed_step = ifelse(forward, step_size, -step_size)
        else
            begin_transition!()
            begin_doubling!()
            in_transition = true
        end
        nuts_advance!()
    end
end
# With a stream the number of the transition is part of the state to continue
# from: it stays while the tree grows and moves on by one when it is done.
@kernel _nuts_chain_advance(chain_key, transition, in_transition) = begin
    name_draws!(number) = begin
        key = transition_key(chain_key, number)
    end
    chain_advance!() = begin
        transition = counted_from_one(transition)
        advance!()
        transition = ifelse(in_transition, transition, transition + 1)
        transition = counted_from_one(transition)
    end
end

# What a tree carries from one leaf to the next, by the names of the sampler's
# text: the counters and weights, the momentum of the integrator's point, the
# ends of the trajectory, the draw, and the subtrees that wait to be joined.
# The caller passes the point separately so it can also replace the chart and
# its cached evaluation at a transition boundary. A waiting run has the fields
# its text gives it: under BlackJAX's rule two, else the momenta at its ends and
# their sum, and with `keeps` (`_nuts_keeps_velocities`) the velocities at its
# ends too.
# An extra field distinguishes a saved tree in w coordinates from a tree
# in p coordinates. It passes through the call without entering the step.
_momentum_tag(lowrank) = lowrank ? (:standard_momentum,) : ()
_advance_slots(rule, metric::Symbol) =
    _advance_slots(rule, rule !== :blackjax && _nuts_keeps_velocities(metric), metric === :lowrank)
function _advance_slots(rule, keeps::Bool, lowrank::Bool)
    point = (:position, :momentum, :logdensity, :gradient)
    kept(stem, fields) = map(n -> Symbol(stem, :_, n), fields)
    run = rule === :blackjax ? (:first, :sum) :
        keeps ? (:first, :last, :rho, :v_first, :v_last) : (:first, :last, :rho)
    (:in_transition, :n_states, :num_doublings, :half_size, :leaf, :energy0, :weight, :sum_log_accept,
        :half_weight, :half_accept, :momentum,
        kept(:left, point)..., kept(:right, point)...,
        kept(:proposal, (point..., :energy))..., kept(:candidate, (point..., :energy))...,
        (rule === :blackjax ? (:total, :half_sum) : (:num_joined, kept(:path, run)...))...,
        kept(:pending, run)..., _momentum_tag(lowrank)...)
end

# The layouts of the sampler's values for a rule, a metric and a number type,
# read from a method built on a target that is never called.
const _ADVANCE_EXAMPLES = Dict{Tuple{DataType,Symbol,Symbol},MethodGraph}()
const _ADVANCE_EXAMPLES_LOCK = ReentrantLock()
function _advance_example(::Type{T}, rule, metric) where {T}
    lock(_ADVANCE_EXAMPLES_LOCK) do
        get!(_ADVANCE_EXAMPLES, (T, rule, metric)) do
            target = BlackBoxKernel(:eval; native=NativeBinding((q, control) -> (zero(eltype(q)), q)))
            nuts_advance_method(; value_and_gradient=target, rule, metric, float_type=T).graph
        end
    end
end

"""
    nuts_advance_state(position, max_depth; rule=:dynamichmc, metric=:diagonal)
    nuts_advance_state(method, position, max_depth)

Initial tree for [`nuts_advance_kernel`](@ref) and [`nuts_advance_method`](@ref).
Supply this once per chain, then carry the returned tree even across
transitions. No target or random inputs are needed.

The layout depends on the rule, metric, dimension, positive depth limit
and floating-point type. Use `metric=:lowrank` for a low-rank kernel, or
give the method in the second form. Keep the metric fixed until the
transition finishes. The kernel checks the layout by the type of `tree`.

A low-rank tree has an extra field `standard_momentum=true`. Its momenta
and sums use `w = Cᵀp` as in [`nuts_segment_method`](@ref). Finish a
transition saved in the old coordinates with the old version, or restart
from the last completed draw with a fresh tree. Adding the field to an
old tree would leave its momenta in the wrong coordinates.

Under every rule the tree has these fields, and they keep their names:
`in_transition`, `n_states`, `num_doublings`, `energy0`, `weight`,
`sum_log_accept`, `momentum`, the ends of the trajectory `left_position`,
`left_momentum`, `left_logdensity`, `left_gradient` and `right_...` likewise,
and the draw `proposal_position`, `proposal_momentum`, `proposal_logdensity`,
`proposal_gradient`, `proposal_energy`. The other fields follow the sampler's
text and can change with it. Take their names, and the order of all fields,
from `keys` of the tree.

In the first form `rule` is a rule of the package, as its builders take it: a
Symbol, or `DynamicHMCRule()`, `StanRule()` or `BlackJAXRule()`. The tree of a
rule type of another package is its method's to lay out, so the first form
refuses such a type. The second form takes every method.
"""
function nuts_advance_state(position::AbstractVector{T}, max_depth::Integer;
        rule=:dynamichmc, metric=:diagonal) where {T<:AbstractFloat}
    _rule_of_another_package(rule) && throw(ArgumentError(
        "`nuts_advance_state(position, max_depth; rule)` lays a tree out for a rule of the package, and got " *
        "`rule=$(repr(rule))`, a rule type of another package. The tree of such a rule is its method's to " *
        "lay out: write `nuts_advance_state(method, position, max_depth)` with the method that " *
        "`nuts_advance_method` builds for this rule"))
    # The layout is that of the rule's family of kernels: a type of the package has the tree of its Symbol.
    family = nuts_family(rule)
    _advance_tree(_advance_example(T, family, metric), _advance_slots(family, metric), position, max_depth)
end
function nuts_advance_state(method::MethodSpec, position::AbstractVector{<:AbstractFloat}, max_depth::Integer)
    _advance_tree(method.graph, _advance_slots(method), position, max_depth)
end

# The start of a tree: the values of its own fields, in the layouts of a
# method's graph. A low-rank method also keeps arrays whose size is the number
# of directions, which a tree does not have.
function _advance_tree(graph::MethodGraph, slots, position::AbstractVector{T}, max_depth) where {T}
    depth = _nuts_depth(max_depth)
    d = length(position)
    d > 0 || throw(ArgumentError("NUTS requires a nonempty position"))
    values = _nuts_workspace(graph, d, depth; only=slots)
    eltype(values[:momentum]) === T ||
        throw(ArgumentError("the method computes in $(eltype(values[:momentum])) and the position is $T"))
    values[:in_transition] = false
    _nuts_metric_of(graph) === :lowrank && (values[:standard_momentum] = true)
    (; (n => values[n] for n in slots)...)
end

const _ADVANCE_OUTPUTS = (:position, :logdensity, :gradient, :depth, :diverged, :acceptance_rate)

# The outputs that a method with a stream has behind the fields of its tree.
_advance_counted(stream::Bool) = stream ? (:transition,) : ()

function _advance_result(call, slots, stream::Bool, updated::Symbol=:updated)
    counted = _advance_counted(stream)
    fields = (_ADVANCE_OUTPUTS..., slots..., counted...)
    read(n) = :($updated[$(findfirst(==(n), fields))])
    tree = Expr(:tuple, (Expr(:(=), n, read(n)) for n in slots)...)
    quote
        $updated = $call
        (tree=$tree, position=$(read(:position)), logdensity=$(read(:logdensity)),
         gradient=$(read(:gradient)), done=!$(read(:in_transition)), n_states=$(read(:n_states)),
         depth=$(read(:depth)), diverged=$(read(:diverged)), acceptance_rate=$(read(:acceptance_rate)),
         $((Expr(:(=), n, read(n)) for n in counted)...))
    end
end

function _advance_rule(method::MethodSpec)
    haskey(method.graph.index, :in_transition) ||
        throw(ArgumentError("expected a method from nuts_advance_method"))
    haskey(method.graph.index, :pending_last) ? :dynamichmc : :blackjax
end
# The fields of the method's tree: by its rule, and by whether its waiting
# runs keep their velocities.
_advance_slots(method::MethodSpec) =
    _advance_slots(_advance_rule(method), haskey(method.graph.index, :pending_v_first), _nuts_metric_of(method.graph) === :lowrank)

"""
    nuts_advance_method(; logdensity, ad_backend, ...)
    nuts_advance_method(; value_and_gradient, rule=nothing, metric=:diagonal, float_type=Float64,
                        randomness=nothing, pieces=nothing, observers=(), inputs=(;), axes=(;))

The leapfrog step of [`nuts_advance_kernel`](@ref) as a method. Give
`value_and_gradient` or a `logdensity` kernel with `ad_backend`, as for
[`reactive_nuts_method`](@ref). Pass the model's data as `control` to
[`nuts_advance_prototypes`](@ref).

The method can also run natively when
the target is a Julia function, a `BlackBoxKernel` with a `NativeBinding`,
which the kernel cannot emit. Resolve it with
`valid=nuts_advance_inputs(method)` and `outputs=nuts_advance_outputs(method)`,
prepare it with `prepare_julia(program, nuts_advance_prototypes(method; ...);
gradient=:eval)`, naming the target binding, and run it with `transition!`.
Each call evaluates the target once and gives the kernel's result through
[`nuts_advance_result`](@ref). The rules, metrics, variates and `randomness`
are the kernel's.

Start the tree with `nuts_advance_state(method, position, max_depth)`, and
take the names of its fields from that tree or from `nuts_advance_result`. A
caller that passes its tree by name and keeps a list of names of another
layout leaves the other fields at the prototypes' start values on every call,
and no check can see that.

`rule`, which is `:dynamichmc` where it is left out, `pieces`, `observers`,
`inputs` and `axes` are those of [`reactive_nuts_method`](@ref). Leave `rule` out beside
pieces of `:stan`: `rule=:dynamichmc` written out is refused there.
"""
function nuts_advance_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        rule=nothing, metric=:diagonal,
        float_type::Type{T}=Float64, randomness=nothing, pieces=nothing, layers=(), observers=(), inputs=(;),
        axes=(;)) where {T<:AbstractFloat}
    target = _method_target("nuts_advance_method", value_and_gradient, logdensity, ad_backend, T, nothing)
    driver, entry, chain = _replay_from_stream(randomness) ?
        ((_nuts_advance, _nuts_chain_advance), :chain_advance!, (; chain_key=zero(Int64))) :
        ((_nuts_advance, _tape_draws), :advance!, (;))
    # `rule` left out is DynamicHMC's (`_nuts_asked`).
    tag = metric === :lowrank ? (; standard_momentum=true) : (;)
    _replay_method(T, _nuts_asked(rule, pieces), metric, target, driver, entry,
        _ -> (; transition=1, in_transition=false, tag...); randomness, chain, pieces, layers, observers,
        added=_examples(T, inputs), axes,
        # What the step keeps between its calls, which the header of an extension does not name.
        kept=(:in_transition, keys(tag)...))
end

"""
    nuts_advance_inputs(method; outputs=nuts_advance_outputs(method))

The resolve entry of [`nuts_advance_method`](@ref): the values a call reads
at entry, in the order of the method's sources, then the cached `logdensity`
and `gradient`. They are the kernel's arguments, the fields of the tree from
`nuts_advance_state(method, position, max_depth)`, by name, and three values
to take from [`nuts_advance_prototypes`](@ref) unchanged on every call:
`turning`, which is false whenever a call begins, and `depth` and
`acceptance_rate`, which a call returns as it found them while a tree is not
done.

Every other source of the method is workspace that a call writes before it
reads it. It needs no entry value and no call lists it. The list is for
`nuts_advance_outputs(method)` or any part of them. A caller that lists every
source as `valid` instead, as this function did before, still gets the same
program.

`outputs` names what the resolve is for, where that is more than the
method's own outputs: a field of an observer, as in
`outputs = (nuts_advance_outputs(method)..., :visited)`. The list is then the
entry for those outputs. A call makes one leaf, and an observer starts its
fields only in the call that begins a transition. So the list has every
field that a leaf builds on, as a count or a largest value: the caller gives
the first call its value from the prototypes and every later call what the
call before returned for it, as it carries the tree.

The list is kept with its schedule, as [`nuts_inputs`](@ref) says: what a
kept list keeps alive, how many are kept, and the lock around them.
"""
nuts_advance_inputs(method::MethodSpec; outputs=nuts_advance_outputs(method)) =
    (_advance_rule(method); _nuts_entry(method, Tuple(outputs), true))

"""
    nuts_advance_outputs(method)

`position`, `logdensity`, `gradient`, `depth`, `diverged` and
`acceptance_rate`, then the fields of the next tree, and last with a stream
`transition`, the number of the transition that the next call works on. Give
these outputs to `resolve_method`, and pass the values `transition!` returns
to [`nuts_advance_result`](@ref).
"""
nuts_advance_outputs(method::MethodSpec) = (_ADVANCE_OUTPUTS..., _advance_slots(method)...,
    _advance_counted(_nuts_from_stream(method.graph))...)

"""
    nuts_advance_prototypes(method; variates, position, logdensity, gradient, step_size,
        inverse_mass, control, max_depth=10, divergence_threshold=1000,
        metric_directions=nothing, metric_variances=nothing, inputs=(;))
    nuts_advance_prototypes(method; chain_key, transition=1, position, ...)

Values for every source of [`nuts_advance_method`](@ref), constructed
without evaluating the target. Use them for `prepare_julia`, and as the
inputs of each call with the moving values replaced. The tree fields hold a
fresh tree and `transition` is 1. The depth limit must be positive. A
`:lowrank` method takes `metric_directions` (d × k) and
`metric_variances` (length k), as [`nuts_segment_prototypes`](@ref) does;
another takes neither. `inputs` gives a value
for every input that an extension added to the method, by name, as in
`inputs=(; limit=0.5)`. A method with a stream takes `chain_key`, an integer,
in place of `variates`, and can be given the number of its first `transition`,
an integer from 1.
"""
function nuts_advance_prototypes(method::MethodSpec; variates=_NotGiven(), chain_key=nothing, transition=nothing,
        position, logdensity, gradient, step_size, inverse_mass, control, max_depth::Integer=10,
        divergence_threshold=1000, metric_directions=nothing, metric_variances=nothing, inputs::NamedTuple=(;))
    _advance_rule(method)
    draws = _nuts_draws_given(method.graph, :variates => variates, chain_key, :transition => transition)
    logdensity === nothing && throw(ArgumentError("advancing requires a cached log density and gradient"))
    values = _replay_prototypes(method; draws, position, control, step_size, inverse_mass,
        n_transitions=1, max_depth, divergence_threshold, logdensity, gradient,
        metric_directions, metric_variances, inputs)
    values[:in_transition] = false
    _nuts_metric_of(method.graph) === :lowrank && (values[:standard_momentum] = true)
    # The first column of the variates, or the number that the caller gives a chain.
    values[:transition] = get(draws, :transition, 1)
    # With an example of every input that an extension adds and the entry takes.
    _all_values(method, values, inputs, nuts_advance_outputs(method))
end

"""
    nuts_advance_result(method, outputs)

The result of [`nuts_advance_kernel`](@ref) from the values of
[`nuts_advance_outputs`](@ref), in that order: `tree`, `position`,
`logdensity`, `gradient`, `done`, `n_states`, `depth`, `diverged` and
`acceptance_rate`, and last with a stream `transition`. The tree and point
share the arrays `transition!` wrote.
"""
nuts_advance_result(method::MethodSpec, outputs::Tuple) = _nuts_from_stream(method.graph) ?
    _advance_record_of(method, Val(true), outputs) : _advance_record_of(method, Val(false), outputs)
function _advance_record_of(method::MethodSpec, stream::Val, outputs::Tuple)
    if _advance_rule(method) === :blackjax
        return _nuts_metric_of(method.graph) === :lowrank ?
            _advance_record(Val(:blackjax), Val(:lowrank), stream, outputs) :
            _advance_record(Val(:blackjax), Val(:diagonal), stream, outputs)
    end
    haskey(method.graph.index, :pending_v_first) &&
        return _advance_record(Val(:dynamichmc), Val(:dense), stream, outputs)
    _nuts_metric_of(method.graph) === :lowrank ?
        _advance_record(Val(:dynamichmc), Val(:lowrank), stream, outputs) :
        _advance_record(Val(:dynamichmc), Val(:diagonal), stream, outputs)
end
# The marker and the stream counter each add one field. Distinguish equal
# lengths by the last field's type so the tuple still determines the record.
@generated function _advance_record(::Val{rule}, ::Val{metric}, ::Val{stream},
        outputs::Tuple) where {rule, metric, stream}
    slots = _advance_slots(rule, metric)
    n = length(_ADVANCE_OUTPUTS) + length(slots) + length(_advance_counted(stream))
    fieldcount(outputs) == n || return :(throw(ArgumentError($("expected the $n values of nuts_advance_outputs"))))
    if (stream && fieldtype(outputs, n) === Bool) || (metric === :lowrank && !stream && fieldtype(outputs, n) !== Bool)
        return :(throw(ArgumentError("the tree and stream fields do not match this method")))
    end
    _advance_result(:outputs, slots, stream)
end

"""
    nuts_advance_kernel(method; position, logdensity, gradient, step_size, inverse_mass, control, inputs=(;), ...)
    nuts_advance_kernel(; value_and_gradient, rule=:dynamichmc, metric=:diagonal,
        float_type=Float64, randomness=nothing, bindings=(;), variates, position, logdensity,
        gradient, step_size, inverse_mass, control, max_depth=10, divergence_threshold=1000,
        metric_directions=nothing, metric_variances=nothing)
    nuts_advance_kernel(; value_and_gradient, randomness=nuts_randomness(:stream), chain_key,
        position, ...)

A portable `PureKernel` for one leapfrog step with the metric, variates and
stopping rule of [`nuts_segment_method`](@ref). Prototypes fix types only.
For a model kernel `lp`, first build
`method = nuts_advance_method(; logdensity=lp, ad_backend)`. Pass the method
to `nuts_advance_kernel(method; logdensity=value, gradient, ...)`, where
`value` is the number at the initial position. The method gives the rule,
metric, precision and source of random draws. Give the inputs an extension added
as in [`nuts_advance_prototypes`](@ref), for example `inputs=(; limit=0.5)`.

Pass, in order, `tree`, `variates`, `transition` (one-based column), `position`,
`logdensity`, `gradient`, `step_size`, `inverse_mass`, then for `:lowrank` only
`metric_directions` and `metric_variances`, then `control`, `max_depth` (positive)
and `divergence_threshold`, then the added inputs that the step reads, in
the method's order. See `kernel.have` for their names. The kernel is called for every
leaf, so it checks only the shape of `metric_directions`. Check that `UᵀU`
is the identity up to rounding for the active columns U. Start with
[`nuts_advance_state`](@ref) for the same `metric` and `rule` (for a rule type of another package, with the method that
`nuts_advance_method` builds for it), and a cached value and gradient. Every call evaluates
the target once. A tree of another layout is refused before the kernel runs,
by the type of the argument `tree`.

The one result has fields, in order, `tree`, `position`, `logdensity`, `gradient`,
`done`, `n_states`, `depth`, `diverged`, `acceptance_rate`. Feed the first four
back on every call. Until `done`, these include the integrator's current point,
and all other inputs must stay fixed. Only on `done` is the point a draw and
the diagnostic record complete. Then update the step size if adapting, select
the next variates and call again to begin the next tree. The result has no
fields of an observer. To carry such a field between calls, resolve the method
with the field among its outputs as in [`nuts_advance_inputs`](@ref). A new chart requires
the corresponding point and cache. Use a fresh tree if the layout changes.

With `randomness=nuts_randomness(:stream)` the step draws its own random
numbers. Its second argument is then `chain_key`, one integer for each chain,
in place of `variates`, and `transition` is the number of the chain's
transition, counted from 1. The result has `transition` as its last field:
the same number until `done`, and one higher on `done`. Feed it back with the
first four fields. A number below 1 is refused.

The kernel emits its target, so the target must be a ReactiveKernels graph.
For a target given as Julia functions, run [`nuts_advance_method`](@ref)
natively instead.
"""
function nuts_advance_kernel(; value_and_gradient=nothing, rule=:dynamichmc, metric=:diagonal,
        float_type::Type{T}=Float64, randomness=nothing, logdensity, ad_backend=nothing, kwargs...) where {T<:AbstractFloat}
    _advance_cached_density(logdensity)
    isnothing(value_and_gradient) && throw(ArgumentError(
        "`nuts_advance_kernel` without a method needs `value_and_gradient`. " * _ADVANCE_MODEL))
    method = nuts_advance_method(; value_and_gradient, rule, metric, float_type, randomness, ad_backend)
    nuts_advance_kernel(method; logdensity, kwargs...)
end
const _ADVANCE_MODEL = "Give a model to " *
    "`nuts_advance_kernel(nuts_advance_method(; logdensity, ad_backend); logdensity=value, ...)`"
function _advance_cached_density(@nospecialize(logdensity))
    logdensity isa Union{ReactiveKernels.KernelSpec,PureKernel} && throw(ArgumentError(
        "`logdensity` of `nuts_advance_kernel` is the log density at `position`, a number. " * _ADVANCE_MODEL))
end
function nuts_advance_kernel(method::MethodSpec; bindings::NamedTuple=(;), variates=_NotGiven(),
        chain_key=nothing, transition=nothing, position, logdensity, gradient, step_size, inverse_mass, control,
        max_depth::Integer=10, divergence_threshold=1000, metric_directions=nothing, metric_variances=nothing,
        inputs::NamedTuple=(;))
    _advance_cached_density(logdensity)
    prototypes = nuts_advance_prototypes(method; variates, chain_key, transition, position, logdensity, gradient,
        step_size, inverse_mass, control, max_depth, divergence_threshold, metric_directions, metric_variances, inputs)
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs=nuts_advance_outputs(method))
    graph, names = program.graph, program.inputs
    tree = nuts_advance_state(method, position, max_depth)
    slots = keys(tree)
    advance = resolved_kernel(program, prototypes; bindings)
    stream = _nuts_from_stream(graph)
    entry = (:tree, stream ? :chain_key : :variates, :transition, :position, :logdensity, :gradient, :step_size,
        _nuts_metric_entry(_nuts_metric_of(graph))..., :control, :max_depth, :divergence_threshold)
    for name in keys(inputs)
        name in entry && throw(ArgumentError("an extension added `$name`, which is already an argument of " *
            "`nuts_advance_kernel`. Give the input of the extension another name"))
    end
    added = _added_inputs(graph, names, (entry..., slots..., _REPLAY_KEYS...))
    d = _entry_own(:dimension, added)
    defaults = _replay_defaults(graph, eltype(prototypes.position), d, names, added)
    for (i, n) in enumerate(slots)
        defaults[n] = :(tree[$i])
    end
    checks = _replay_checks(graph, d, :transition, true, _entry_agree(graph, names, added, d); directions=false)
    checkpoint = defaults[:pending_first]
    # The program of a method with a stream checks the number itself.
    number = stream ? quote end : quote
        if transition < 1
            throw(ArgumentError("transition must be positive"))
        end
    end
    push!(checks.args, quote
        $(number.args...)
        if size($checkpoint, 1) != max_depth || size($checkpoint, 2) != $d
            throw(DimensionMismatch("tree must match max_depth and position"))
        end
    end)
    updated = _entry_own(:updated, added)
    _portable_kernel(_portable_entry(:nuts_advance, advance, (entry..., added...), (; tree, prototypes...),
        defaults, names, checks; wrap=call -> _advance_result(call, slots, stream, updated)))
end
