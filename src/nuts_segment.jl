# A segment: a runtime number of fixed-metric NUTS transitions of one chain,
# with the step size moved after each transition by a replaceable pure rule.
# The caller supplies every variate, one column per transition, so a run of
# 2n transitions split into two calls of n continues exactly.

# A segment's key is the variate tapes and the transition's column; the
# randomness reads that column in place, as `nuts_randomness(:injected_graph)`
# reads one transition's tapes. Momentum enters as standard normals and is
# mapped by the chosen metric.
@kernel _segment_key(variates, transition) = begin
    key = (variates, transition)
end
@kernel _segment_momentum(key, position, inverse_mass) = begin
    momentum = key[1][1][:, key[2]] ./ sqrt.(inverse_mass)
    tree_key = key
end
# In factor coordinates the normal is the momentum.
@kernel _segment_lowrank_momentum(key, position, inverse_mass) = begin
    momentum = key[1][1][:, key[2]]
    tree_key = key
end
@kernel _segment_doubling(key, depth) = begin
    forward = key[1][2][depth + 1, key[2]]
    subtree_key = (key[1][3], key[2], 1 << depth)
    choice_key = key[1][4][depth + 1, key[2]]
end
@kernel _segment_leaf(key, leaf, probability) = begin
    take = key[1][key[3] + leaf, key[2]] < probability
end

# The kernels and functions of this package that the Julia driver answers for
# (`_reads_only`, bindings.jl). They are the ones that are given a name which
# holds a caller's variates: the randomness of a segment, and of one
# transition that replays supplied variates (`nuts_randomness(:injected)` and
# `(:injected_graph)`). An entry promises that no function its call runs
# writes an argument. These kernels only read the tapes.
# The driver hands an entry the
# caller's own array under any name; before a call of any other kernel it
# copies such an array into the name's storage (`_julia_own_code!`, julia.jl).
# For a segment of 16 transitions that copy was all the variates once or more
# a transition.
#
# The last three are functions of a black box, which ReactiveKernels never
# sees, so nothing but this list answers for them. The eight kernels before
# them call functions of Base alone.
# ReactiveKernels would copy an argument that one of these wrote, but it has no
# way to say so of a kernel. Without their entries the driver would copy the
# variates again.
#
# Put a kernel here only after reading every function it calls, and give it
# its call in test/julia_data.jl ("a kernel that the driver answers for writes
# no argument"): the test calls each entry on fresh arrays, as the interpreter
# and as the driver call it, and compares every argument with its copy bit for
# bit. It fails for an entry without a call.
#
# The eight draws of a stream are not here, and none of them is given a
# caller's variates: a stream's key is an `Int64`, where the key of a segment
# or of a replayed transition holds the caller's arrays. A transition has
# five (nuts_random.jl), a dense and a low-rank metric have a momentum of
# their own (nuts_kernels.jl), and the warm-ups add one (warmuphmc.jl).
#   * `_stream_doubling`, `_stream_leaf` and `_stream_choice` take a key, a
#     count and a probability, and `_stream_transition_key` and the warm-ups'
#     `_stream_halo_uniform` a key and a count. No argument holds an array, so
#     nothing is copied before their calls, on the list or off it. The test
#     named above holds the five to those types.
#   * `_stream_momentum` takes the position, of which it reads the `length`,
#     and a diagonal scale, which it reads entry by entry. It writes neither,
#     so it would keep an entry's promise. No copy is saved by one. The copy
#     before a call is made only of an array that a store kept, under a name
#     that a write has reached (`_julia_own!`), and a store keeps only an
#     array that is itself a lent input (`_julia_lent`, julia.jl). The
#     warm-up and the fixed dense chain, which bind this draw, hand it the
#     position. As an input the position is not lent, since the
#     transition writes it, and no statement of either method assigns a lent
#     input to a position, so no store keeps one under its name. The scale
#     beside it is the warm-up's metric, which a refit writes, or the dense
#     chain's `unit_mass`, which no write reaches and which is handed over
#     as the caller gave it in every version.
#     What an entry would drop is the driver's question before the call,
#     where the position may hold a lent array by the rule that follows
#     names (julia_lent.jl). In a warm-up that adapts centring it may: the
#     lent `centering_candidates` stands in the call that selects a control,
#     that control in the call that moves the point, and the moved point is
#     assigned to the position. The question is one comparison a transition
#     and copies nothing. test/warmup_draws.jl prints the names that the
#     driver asks about, for that warm-up, for one that adapts no centring
#     and for the dense chain.
#   * A NUTS method that draws from a stream (`nuts_randomness(:stream)`)
#     binds `_stream_momentum` too, and for a dense or a low-rank metric
#     `_stream_dense_momentum` or `_stream_lowrank_momentum`
#     (nuts_kernels.jl), which take the position and the metric. Nobody has
#     read these calls for the list, and no test prints what the driver asks
#     before them: the print of test/warmup_draws.jl is of the warm-ups and
#     of the dense chain. Off the list a call can cost a copy and cannot
#     write a caller's array.
append!(_READS_ONLY, (_segment_key, _segment_momentum, _segment_lowrank_momentum, _segment_doubling,
    _segment_leaf, _nuts_graph_momentum, _nuts_graph_doubling, _nuts_graph_leaf,
    _nuts_injected_momentum, _nuts_injected_doubling, _nuts_injected_leaf))

# The segment's step-size rule is a ReactiveKernels kernel over one record,
# which cannot hold a state. So it calls dual averaging's functions over the
# record of its state (`dual_averaging.jl`): `dual_averaging_restart` for the
# state a restart at `step_size` sets, and `dual_averaging_update` for one
# adapting transition. The updates `restart!` and `fit!` of the state
# `dual_averaging` in `adaptation.jl` call the same two.
#
# The segment's rule: while the state's `adapting` flag holds, every transition
# adapts and the next one takes `exp(log_step)`; the averaged step size is kept
# in the state. The caller ends adaptation by taking the settled step and
# clearing the flag, after which the step size stays fixed.
#
# `averaged_step_size`, `adapting` and the settings are fields of the record
# that the segment runs on. Dual averaging's own state has none of them.
@kernel _dual_averaging(adaptation, step_size, acceptance_rate, transition, n_transitions) = begin
    adapting = adaptation.adapting
    before = (; mu=adaptation.mu, m=adaptation.m, hbar=adaptation.hbar, log_step=adaptation.log_step,
        log_step_bar=adaptation.log_step_bar)
    updated = dual_averaging_update(before, acceptance_rate, adaptation.target_acceptance, adaptation.gamma,
        adaptation.t0, adaptation.kappa)
    m = ifelse(adapting, updated.m, adaptation.m)
    hbar = ifelse(adapting, updated.hbar, adaptation.hbar)
    log_step = ifelse(adapting, updated.log_step, adaptation.log_step)
    log_step_bar = ifelse(adapting, updated.log_step_bar, adaptation.log_step_bar)
    # The caller may have halved the step and frozen before the first fit.
    averaged_step_size = ifelse(adapting, exp(log_step_bar),
        ifelse(m == 0, step_size, adaptation.averaged_step_size))
    next_step = ifelse(adapting, exp(log_step), step_size)
    next_adaptation = (; mu=adaptation.mu, m, hbar, log_step, log_step_bar, averaged_step_size, adapting,
        target_acceptance=adaptation.target_acceptance, gamma=adaptation.gamma, t0=adaptation.t0,
        kappa=adaptation.kappa)
end

"""
    dual_averaging_settings(float_type=Float64; target_acceptance=0.8, gamma=0.05, t0=10, kappa=0.75)

Dual averaging's settings as one record: the runtime input from which
[`nuts_step_size_search_method`](@ref) starts the state, and the fields
[`dual_averaging_state`](@ref) copies into it. There is no number of
adapting transitions: the caller ends adaptation (see
[`dual_averaging_rule`](@ref)).
"""
function dual_averaging_settings(::Type{T}=Float64; target_acceptance=0.8,
        gamma=0.05, t0::Integer=10, kappa=0.75) where {T<:AbstractFloat}
    0 < target_acceptance < 1 || throw(ArgumentError("target_acceptance must lie in (0, 1)"))
    (; target_acceptance=T(target_acceptance), gamma=T(gamma), t0=Int(t0), kappa=T(kappa))
end

# The state after a search found `step_size`, as `warmuphmc_method` starts and
# restarts dual averaging, adapting. Native and emitted starts share this
# definition. The averaged step size of a state that no transition has adapted
# is `step_size`: that is this record's choice, and no part of dual averaging's
# own state, whose `log_step_bar` is zero then.
@traceable function _dual_averaging_start(step_size, settings)
    restart = dual_averaging_restart(step_size)
    (; mu=restart.mu, m=restart.m, hbar=restart.hbar, log_step=restart.log_step,
       log_step_bar=restart.log_step_bar,
       averaged_step_size=step_size, adapting=true, target_acceptance=settings.target_acceptance,
       gamma=settings.gamma, t0=settings.t0, kappa=settings.kappa)
end
@kernel _dual_averaging_begin(step_size, settings) = begin
    adaptation = _dual_averaging_start(step_size, settings)
end

"""
    dual_averaging_state(step_size; target_acceptance=0.8, gamma=0.05, t0=10, kappa=0.75)

The state [`dual_averaging_rule`](@ref) starts from after a step-size search
found `step_size`, as `warmuphmc_method` restarts it: `mu = log(10 step_size)`,
`m = 0`, adapting, with `averaged_step_size = step_size` until a transition has
adapted. Every setting is a runtime field of the state (see
[`dual_averaging_settings`](@ref)).
"""
function dual_averaging_state(step_size::T; settings...) where {T<:AbstractFloat}
    isfinite(step_size) && step_size > 0 || throw(ArgumentError("step_size must be positive and finite"))
    _dual_averaging_start(step_size, dual_averaging_settings(T; settings...))
end

"""
    dual_averaging_start(float_type=Float64)

The start of [`dual_averaging_rule`](@ref) as a `PureKernel` from
`(step_size, settings)` to `adaptation`, for
[`nuts_step_size_search_method`](@ref): the same state as
[`dual_averaging_state`](@ref).
"""
dual_averaging_start(::Type{T}=Float64) where {T<:AbstractFloat} =
    PureKernel(_dual_averaging_begin; have=(:step_size, :settings), want=:adaptation,
        types=(; step_size=T, settings=typeof(dual_averaging_settings(T))))

"""
    dual_averaging_rule(float_type=Float64)

WarmupHMC's dual averaging as a step-size rule for [`nuts_segment_method`](@ref).
A rule is a `PureKernel` from `(adaptation, step_size, acceptance_rate,
transition, n_transitions)` to `(step_size, adaptation)`, called after every
transition of a segment; `transition` counts from 1 within the call and
`types.adaptation` names its state's type. This one ignores the call's
boundaries, so splitting a run into calls does not change it.

The count `adaptation.m` advances once per completed adapting transition.
To freeze, set the step to
`dual_averaging_averaged_step_size(adaptation, step_size)` and set `adapting`
to false. Before the first update this keeps the actual step exactly, even
if the caller halved it after the search. Later transitions keep that step.
"""
function dual_averaging_rule(::Type{T}=Float64) where {T<:AbstractFloat}
    A = typeof(dual_averaging_state(one(T)))
    PureKernel(_dual_averaging; have=(:adaptation, :step_size, :acceptance_rate, :transition, :n_transitions),
        want=(:next_step, :next_adaptation),
        types=(; adaptation=A, step_size=T, acceptance_rate=T, transition=Int, n_transitions=Int))
end

@kernel _nuts_segment(point, step_size, adaptation, n_transitions) = begin
    segment!() = begin
        for transition in 1:n_transitions
            name_draws!(transition)
            step!()
            positions[:, transition] = point.position
            gradients[:, transition] = point.gradient
            logdensities[transition] = point.logdensity
            acceptance_rates[transition] = acceptance_rate
            depths[transition] = depth
            gradient_counts[transition] = n_states
            divergences[transition] = diverged
            step_size, adaptation = adapt_step_size(adaptation, step_size, acceptance_rate,
                transition, n_transitions)
        end
    end
end

# What names the draws of transition `number`, for the drivers of a segment
# and of one step: a column of the caller's variates, or with a stream a key
# made of the chain's. A segment with a stream makes the chain's transitions
# from number `first_transition` on, and its state to continue from has the
# number after its last. The step-size rule counts within the call either way.
@kernel _tape_draws(variates) = begin
    name_draws!(number) = begin
        key = segment_key(variates, number)
    end
end
@kernel _nuts_chain_segment(chain_key, first_transition, n_transitions) = begin
    name_draws!(number) = begin
        key = transition_key(chain_key, first_transition + number - 1)
    end
    # The number is checked here and not in the loop, whose body a batch in JAX
    # also runs for the chains that have finished.
    chain_segment!() = begin
        first_transition = counted_from_one(first_transition)
        segment!()
        first_transition += n_transitions
        first_transition = counted_from_one(first_transition)
    end
end

const _SEGMENT_TRACE = (:positions, :gradients, :logdensities, :acceptance_rates, :depths, :gradient_counts, :divergences)
const _SEGMENT_STATE = (:position, :logdensity, :gradient, :step_size, :adaptation)
_segment_entry(graph::MethodGraph) = ((_nuts_from_stream(graph) ? (:chain_key, :first_transition) : (:variates,))...,
    :position, :logdensity, :gradient, :step_size, _nuts_metric_entry(_nuts_metric_of(graph))...,
    :adaptation, :control, :n_transitions, :max_depth, :divergence_threshold)

"""
    nuts_segment_method(; logdensity, ad_backend, ...)
    nuts_segment_method(; value_and_gradient, rule=nothing, metric=:diagonal, float_type=Float64,
                        randomness=nothing, step_size_rule=dual_averaging_rule(float_type),
                        keep_velocities=false, pieces=nothing, observers=(), inputs=(;), axes=(;))

`n_transitions` fixed-metric NUTS transitions of one chain, as one method: the
reactive NUTS of [`reactive_nuts_method`](@ref) (`rule` is `:dynamichmc`, which
it is where it is left out, `:stan` or `:blackjax`) followed after each transition by `step_size_rule` (see
[`dual_averaging_rule`](@ref)). Give `value_and_gradient` or a `logdensity`
kernel with `ad_backend`, as for [`reactive_nuts_method`](@ref).
The model's data go in the `control` of [`nuts_segment_prototypes`](@ref).

`metric` is `:diagonal`, a vector `inverse_mass`, or `:lowrank`, a diagonal
plus a few directions: the inverse metric

    M⁻¹ = D^½ (I + U (S - 1) Uᵀ) D^½

with positive diagonal `D = inverse_mass`, orthonormal active columns of
`U = metric_directions` (d × k) and positive `S = metric_variances` (length k).
The entry and [`nuts_segment_prototypes`](@ref) take U and S immediately after D.
Pad unused directions with zero columns and variance 1. With all columns
unused the result agrees with the diagonal segment up to rounding.

The low-rank segment uses the factor `C = D^½ (I + U (√S − 1) Uᵀ)` and
holds `w = Cᵀp`. The kinetic energy is `dot(w, w)/2`. Each kick uses
`Cᵀgradient`, each drift uses `Cw`, and a turn pairs an endpoint w with
the sum in the same coordinates. The products cost O(dk). Observers see w
as `momentum`, Cw as `velocity` and the target's original `gradient`.
Check replacement inputs yourself. JAX and generic C++ skip the check, so
with `D = I`, a single column `U = [1,1]` and `S = [1/4]` can leave
`q₁ + q₂` fixed forever.

Variates are supplied: `variates = (normals, directions, leaf_uniforms,
doubling_uniforms)`, matrices with one column per transition and, for a depth
limit D, at least d, D, 2^D - 1 and D rows (layout as for
`nuts_randomness(:injected)`). For the standard normal column `z`, the diagonal
segment starts with `p = z ./ sqrt.(D)` and the low-rank segment with
`w = z`. See
[`nuts_segment_outputs`](@ref) for the results; the returned state continues
the run exactly.

With `randomness=nuts_randomness(:stream)` the segment draws its own random
numbers. It then takes the chain's key and the number of the call's first
transition, `chain_key` and `first_transition`, in place of `variates`. A
chain counts its transitions from 1, and the returned state has
`first_transition` moved on by `n_transitions`, so a run split into calls
makes the same transitions as one call. A warm-up that drew from the same
integer has used the numbers of its own transitions, and with a
`stepsize_adaptation_limit` of 0 or 1 one more for each search after a
restart: go on from its `transitions + restarts + 1`. At a higher limit that
leaves a number unused for each restart, which costs nothing. Every other
mode of [`nuts_randomness`](@ref) reads the key of one transition and is
refused.

`keep_velocities=true` is available for `metric=:lowrank` under `:dynamichmc`
and `:stan`. It keeps both endpoint velocities for the turn alongside the
momenta. In standard coordinates these are the same vectors, so leaving
the keyword off saves storage and a join still needs no metric product.

`step_size_rule` is a `PureKernel`, as [`dual_averaging_rule`](@ref) describes. The keyword of this
name on [`warmuphmc_method`](@ref) takes another thing, a state with the updates `restart!` and `fit!`,
which a segment refuses.

`pieces`, `observers`, `inputs` and `axes` are those of [`reactive_nuts_method`](@ref).
Leave `rule` out beside pieces of `:stan`: `rule=:dynamichmc` written out is
refused there.
"""
function nuts_segment_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        rule=nothing, metric=:diagonal, float_type::Type{T}=Float64,
        randomness=nothing, step_size_rule=dual_averaging_rule(float_type),
        keep_velocities::Bool=false, pieces=nothing, layers=(), observers=(), inputs=(;),
        axes=(;)) where {T<:AbstractFloat}
    target = _method_target("nuts_segment_method", value_and_gradient, logdensity, ad_backend, T, nothing)
    # The rule of a segment is a pure kernel. The warm-up's keyword of this name takes a state, so a state
    # is what a caller may bring here: it is refused in words, and not by the type on the keyword, which
    # would print the type of the state.
    step_size_rule isa PureKernel || throw(ArgumentError(
        "the `step_size_rule` of `nuts_segment_method` is a `PureKernel` that the segment calls after every " *
        "transition, as `dual_averaging_rule(float_type)` is, and got " * (step_size_rule isa _KernelState ?
            "the state `$(step_size_rule.name)`. A state with the updates `restart!` and `fit!` is the " *
            "step-size rule of `warmuphmc_method` and `warmuphmc_prototype`, which hold it in place of their " *
            "dual averaging" : "a `$(typeof(step_size_rule))`")))
    # `rule` left out is DynamicHMC's (`_nuts_asked`).
    rule = _nuts_asked(rule, pieces)
    function entries(example)
        d, n = example.dimension, example.transitions
        (; adaptation=nothing, n_transitions=n, positions=zeros(T, d, n), gradients=zeros(T, d, n),
            logdensities=zeros(T, n), acceptance_rates=zeros(T, n), depths=zeros(Int, n),
            gradient_counts=zeros(Int, n), divergences=zeros(Bool, n))
    end
    stream = _replay_from_stream(randomness)
    driver, entry, chain = stream ? ((_nuts_segment, _nuts_chain_segment), :chain_segment!,
        (; chain_key=zero(Int64), first_transition=1)) : ((_nuts_segment, _tape_draws), :segment!, (;))
    _replay_method(T, rule, metric, target, driver, entry,
        entries, (; adaptation=step_size_rule.types.adaptation);
        randomness, chain,
        # An example for an input of an extension takes `float_type` (`_examples`).
        keep_velocities=_segment_keeps_velocities(rule, metric, keep_velocities), pieces, layers, observers,
        added=_examples(T, inputs), axes, adapt_step_size=step_size_rule)
end

# The form of a waiting run in a segment. Its tree lives inside one call, so
# the caller may ask for kept velocities where the metric alone keeps momenta
# only (`_nuts_keeps_velocities`). Asked for where the other form does not
# exist or saves nothing, it is refused with the reason.
function _segment_keeps_velocities(rule, metric, asked::Bool)
    asked || return _nuts_keeps_velocities(metric)
    nuts_family(rule) === :blackjax && throw(ArgumentError("keep_velocities is for rule=:dynamichmc and " *
        "rule=:stan. A waiting run of BlackJAX's rule has one form: it keeps one momentum and a sum"))
    metric === :diagonal && throw(ArgumentError("keep_velocities is for metric=:lowrank. A velocity of a " *
        "diagonal metric is one multiplication per coordinate, so keeping it saves no work"))
    true
end

# The phase point as the drivers and the searches name it.
const _POINT = (; position=:position, momentum=:momentum, logdensity=:logdensity, gradient=:gradient,
    velocity=:velocity, energy=:energy)
# The tree reads the phase record z (velocity w). Only observe_initial!
# and observe_leaf! pass the group point as z (velocity Cw).
_observed_point(metric) = metric === :lowrank ? merge(_POINT, (; velocity=:pushed_velocity)) : _POINT
# A search hands its group directly to the integrator.
_search_point(metric) = metric === :lowrank ?
    (; _POINT..., pulled_gradient=:pulled_gradient, pushed_velocity=:pushed_velocity) : _POINT

# Whether a segment, a step or a search draws from a stream. `nothing` is the
# variates that the caller supplies.
_replay_from_stream(::Nothing) = false
function _replay_from_stream(@nospecialize(randomness))
    randomness isa NamedTuple && _draws_from_stream(randomness) || throw(ArgumentError(
        "a segment, the one-step entry and the step-size search read random numbers that the caller supplies, or " *
        "draw from a stream with `randomness=nuts_randomness(:stream)`. Every other mode of `nuts_randomness` " *
        "reads the key of one transition"))
    true
end

# Whole segments and single leaves have the same phase point, sampler and
# variate indexing. Only the driver owns the trace and adaptation policy.
# `driver` are the states of the builder's own: the driver, and what names its
# draws. `entries` gives the driver's entry values at an example, and `types`
# are the types of those that only bound functions read. With a stream, `chain`
# are the entry values that name its draws. `pieces`, `layers` and `observers`
# are those of `_nuts_method_pieces`.
# `added` are the examples of the inputs that the builder's caller adds for an
# extension, apart from the driver's own inputs (`_add_inputs!`), and `axes` says
# what the axes of the arrays among them follow (`_declared_axes`).
function _replay_method(::Type{T}, rule, metric, value_and_gradient, driver::Tuple, entry, entries, types=(;);
        randomness=nothing, chain=(;), keep_velocities::Bool=_nuts_keeps_velocities(metric), pieces=nothing,
        layers=(), observers=(), kept=(), added=(;), axes=(;), extra_bindings...) where {T}
    declared = _declared_axes(added, axes)
    family = nuts_family(rule)
    metric in (:diagonal, :lowrank) || throw(ArgumentError("unknown segment metric $metric"))
    tapes = isnothing(randomness)
    randomness = tapes ? (;
        momentum_and_tree=PureKernel(metric === :lowrank ? _segment_lowrank_momentum : _segment_momentum;
            have=(:key, :position, :inverse_mass), want=(:momentum, :tree_key)),
        doubling=PureKernel(_segment_doubling; have=(:key, :depth), want=(:forward, :subtree_key, :choice_key)),
        choose_leaf=PureKernel(_segment_leaf; have=(:key, :leaf, :probability), want=:take),
        choose_doubling=nuts_randomness(:injected_graph).choose_doubling,
        segment_key=PureKernel(_segment_key; have=(:variates, :transition), want=:key)) :
        _nuts_draws(randomness, T, metric)
    # `_nuts_bindings` keeps its result's type from its callers. With the type stated, no `merge` of
    # this record has a first value of unknown type. Such a call is one that a method of another package
    # for a type of its own could take, and loading that package would drop this function's compiled
    # code from the image.
    bindings = (; _nuts_bindings(T, family, metric, value_and_gradient, randomness)::NamedTuple..., extra_bindings...)
    supplied = tapes ? (; variates=nothing) : (;)
    function source(example, added)
        made = _nuts_source(T, metric, false; example, chain, inputs=(; supplied..., entries(example)...), added)
        for (name, type) in pairs(tapes ? (; variates=Any, types...) : types)
            made.types[name] = type
        end
        made
    end
    extended = _nuts_extended(rule, pieces, layers, observers, added)
    pieces = _nuts_method_pieces(rule, metric, driver; pieces, layers, observers, added=keys(added))
    _nuts_from(_NUTSBuild(metric, source, pieces, entry, bindings,
        _nuts_constants(family, metric; record=false, observe=_listens(pieces), keep_velocities,
            zero_turns=_zero_turns(pieces, family)),
        (; point=_observed_point(metric), _metric_groups(metric)...), kept), added, extended, declared)
end

"""
    nuts_segment_inputs(method; cached=true, outputs=nuts_segment_outputs(method))

Ordered arguments to resolve_method for a segment: the values the segment
reads at entry, in the order of the method's sources, then the start's
`logdensity` and `gradient` when `cached`. They are the segment's arguments
(`variates`, or `chain_key` and `first_transition` with a stream, `position`,
`step_size`, the metric, `adaptation`, `control`, `n_transitions`,
`max_depth`, `divergence_threshold`), the arrays of its trace, which it fills
one transition at a time, and the values of the tree that the schedule cannot
show to be written first (`pending_...`). Take the names from this list and
their values from [`nuts_segment_prototypes`](@ref).

Every other source of the method is workspace that the segment writes before
it reads it. It needs no entry value and no call lists it:
`resolve_method(method; valid=nuts_segment_inputs(method),
outputs=nuts_segment_outputs(method))` resolves the segment. The list is for
`nuts_segment_outputs(method)` or any part of them. A caller that lists every
source as `valid` instead, as this function did before, still gets the same
program.

`outputs` names what the resolve is for, where that is more than the
method's own outputs: a field of an observer, as in
`outputs = (nuts_segment_outputs(method)..., :visited)`. The list is then the
entry for those outputs, and has the field where the segment reads it as it
was left.

The list is kept with its schedule, as [`nuts_inputs`](@ref) says: what a
kept list keeps alive, how many are kept, and the lock around them.
"""
nuts_segment_inputs(method::MethodSpec; cached=true, outputs=nuts_segment_outputs(method)) =
    _nuts_entry(method, Tuple(outputs), cached)

"""
    nuts_segment_outputs(method)

The per-transition trace (`positions` and the log density's `gradients` there,
one column per transition, then `logdensities`, `acceptance_rates`, `depths`,
`gradient_counts` and `divergences`) followed by the state to continue from (`position`,
`logdensity`, `gradient`, `step_size`, `adaptation`, and last with a stream
`first_transition`, the number of the chain's next transition).
"""
nuts_segment_outputs(method::MethodSpec) = (_SEGMENT_TRACE..., _SEGMENT_STATE...,
    (_nuts_from_stream(method.graph) ? (:first_transition,) : ())...)

"""
    nuts_segment_prototypes(method; variates, position, control, step_size, inverse_mass,
        adaptation, n_transitions, max_depth=10, divergence_threshold=1000,
        logdensity=nothing, gradient=nothing, metric_directions=nothing, metric_variances=nothing,
        inputs=(;))
    nuts_segment_prototypes(method; chain_key, first_transition=1, position, ...)

Values for every source of a segment, constructed without evaluating the
target. Shapes are checked as the emitted entry checks them, and `max_depth`
is at least 1. A `:lowrank`
segment takes `metric_directions` (d × k) and `metric_variances` (length k,
positive). Both arrays must be finite. For the active columns U, each
entry of `UᵀU` must be within 0.01 of the identity in the chain's arithmetic.
Use zero columns with variance 1 for the rest. The prototypes and the
dedicated C++ segment and search check this. A call of the native method,
a bound kernel, JAX or generic C++ leaves replacements to the caller.
`inputs` gives a value for every input that
an extension added to the method, by name, as in `inputs=(; limit=0.5)`. A
segment with a stream takes `chain_key`, an integer, and `first_transition`,
an integer from 1, in place of `variates`.
"""
function nuts_segment_prototypes(method::MethodSpec; variates=_NotGiven(), chain_key=nothing, first_transition=nothing,
        position, control, step_size, inverse_mass, adaptation, n_transitions::Integer, max_depth::Integer=10,
        divergence_threshold=1000, logdensity=nothing, gradient=nothing, metric_directions=nothing,
        metric_variances=nothing, inputs::NamedTuple=(;))
    draws = _nuts_draws_given(method.graph, :variates => variates, chain_key, :first_transition => first_transition)
    values = _replay_prototypes(method; draws, position, control, step_size, inverse_mass,
        n_transitions, max_depth, divergence_threshold, logdensity, gradient, metric_directions,
        metric_variances, inputs)
    T, d, n = eltype(values[:position]), length(position), Int(n_transitions)
    merge!(values, pairs((; adaptation, n_transitions=n, positions=zeros(T, d, n),
        gradients=zeros(T, d, n), logdensities=zeros(T, n), acceptance_rates=zeros(T, n),
        depths=zeros(Int, n), gradient_counts=zeros(Int, n), divergences=zeros(Bool, n))))
    # With an example of every input that an extension adds and the entry takes.
    _all_values(method, values, inputs, nuts_segment_outputs(method))
end

# `draws` names the draws as `_nuts_draws_given` returns it: the variates, or a chain and the number of a transition.
function _replay_prototypes(method; draws, position, control, step_size, inverse_mass,
        n_transitions, max_depth, divergence_threshold, logdensity, gradient, metric_directions,
        metric_variances, inputs)
    graph = method.graph
    T = eltype(graph.quantities[graph.index[:velocity]].kernel.types.p)
    position isa AbstractVector{T} || throw(ArgumentError("position must be a vector of $T"))
    d, n = length(position), Int(n_transitions)
    d > 0 || throw(ArgumentError("NUTS requires a nonempty position"))
    D = _nuts_depth(max_depth)
    n >= 0 || throw(ArgumentError("n_transitions must be nonnegative"))
    size(inverse_mass) == (d,) || throw(DimensionMismatch("inverse_mass must be a vector of length $d"))
    lowrank = _lowrank_prototypes(graph, T, d, metric_directions, metric_variances)
    stream = _nuts_from_stream(graph)
    stream || _segment_variates_fit(draws.variates, d, D, n) || throw(DimensionMismatch(
        "variates must be (normals, directions, leaf uniforms, doubling uniforms) with at least " *
        "$d, $D, $((1 << D) - 1) and $D rows and $n columns"))
    (logdensity === nothing) == (gradient === nothing) ||
        throw(ArgumentError("supply logdensity and gradient together"))
    gradient === nothing || size(gradient) == (d,) || throw(DimensionMismatch("gradient"))
    vec = zeros(T, d)
    value = logdensity === nothing ? zero(T) : T(logdensity)
    grad = gradient === nothing ? vec : convert(Vector{T}, gradient)
    values = _nuts_workspace(graph, d, D; more=(; transitions=n, _lowrank_size(lowrank)...), inputs)
    # The keys are written before they are read, so each only has its form here.
    key = stream ? draws.chain_key : (draws.variates, 0)
    sub, choice = stream ? (key, key) : ((draws.variates[3], 0, 0), zero(T))
    merge!(values, graph.implicit, pairs((; key, tree_key=key, subtree_key=sub, choice_key=choice,
        transition=0, draws..., position=convert(Vector{T}, position), control, step_size=T(step_size),
        inverse_mass=convert(Vector{T}, inverse_mass), max_depth=D,
        divergence_threshold=T(divergence_threshold), logdensity=value, gradient=grad)))
    values[_nuts_joint(graph)] = (value, grad)
    _lowrank_values!(values, lowrank)
end
# The number of directions of a low-rank metric, as a size of the workspace.
_lowrank_size(lowrank::NamedTuple) = isempty(lowrank) ? (;) : (; directions=size(lowrank.metric_directions, 2))

# The low-rank metric's entry values and the derived metric the tree reads.
function _lowrank_values!(values, lowrank::NamedTuple)
    isempty(lowrank) && return values
    merge!(values, pairs(lowrank))
    values[_LOWRANK_METRIC] = (values[:inverse_mass], lowrank.metric_directions, lowrank.metric_variances)
    values
end

function _segment_variates_fit(v, d, D, n)
    v isa Tuple{AbstractMatrix,AbstractMatrix{Bool},AbstractMatrix,AbstractMatrix} || return false
    size(v[1], 1) == d && size(v[2], 1) >= D && size(v[3], 1) >= (1 << D) - 1 &&
        size(v[4], 1) >= D && all(x -> size(x, 2) >= n, v)
end

# The portable entry: every workspace and the trace's buffers are created
# inside the call, sized by the runtime dimension, depth limit and count.
#
# `outputs` names what the result carries, and an input that an extension
# added (kernel_extensions.jl) is a further argument, behind the entry's own,
# as for one transition (`_nuts_cpp_spec`). Both are public on the three
# entries below, and their docstrings say so.
function _nuts_segment_cpp_spec(method::MethodSpec; cached::Bool=true, bindings::NamedTuple=(;),
        outputs=nuts_segment_outputs(method), directions::Bool=true, prototypes...)
    graph = method.graph
    inputs = _nuts_entry(method, outputs, cached)   # for these outputs, as in `_nuts_cpp_spec`
    program = resolve_method(method; valid=inputs, outputs)
    values = _with_added(nuts_segment_prototypes(method; prototypes...), inputs)   # asked for by name
    segment = resolved_kernel(program, values; bindings, outputs)
    T = eltype(values.position)
    entry = _cached_entry(_segment_entry(graph), cached)
    n = :n_transitions
    added = _added_inputs(graph, inputs, (entry..., _REPLAY_KEYS..., _SEGMENT_TRACE...))
    # The entry's own name for the dimension is none that an added input has (`_entry_own`).
    d = _entry_own(:dimension, added)
    defaults = merge!(_replay_defaults(graph, T, d, inputs, added), Dict(
        :positions => :(zeros($T, $d, $n)), :gradients => :(zeros($T, $d, $n)),
        :logdensities => :(zeros($T, $n)),
        :acceptance_rates => :(zeros($T, $n)), :depths => :(zeros(Int, $n)),
        :gradient_counts => :(zeros(Int, $n)), :divergences => :(zeros(Bool, $n))))
    checks = _replay_checks(graph, d, n, cached, _entry_agree(graph, inputs, added, d); directions)
    _portable_entry(:nuts_segment, segment, (entry..., added...), values, defaults, inputs, checks)
end

# The names that this entry gives a start itself, beside the values that the
# method keeps and the arrays of the trace (`_SEGMENT_TRACE`): what the
# randomness makes of the key, and the counter of the transitions.
const _REPLAY_KEYS = (:key, :tree_key, :subtree_key, :choice_key, :transition)

# The workspace as the expressions of an emitted entry, where `d` names the
# dimension and `max_depth` is an argument: those of the program's `inputs`
# that the method keeps. `added` are the added inputs that the entry has as
# arguments.
function _replay_defaults(graph, T, d, inputs, added=())
    function start(@nospecialize(x))
        x isa Number && return zero(x)
        x isa _AxesLayout && return :(zeros($(first(typeof(x).parameters)),
            $(map(a -> _entry_axis(_entry_follows(a, added), d), x.axes)...)))
        nothing
    end
    defaults = Dict{Symbol,Any}(n => start(x) for (n, x) in _nuts_kept(graph) if n in inputs)
    merge!(defaults, _nuts_from_stream(graph) ?
        Dict(:key => :chain_key, :tree_key => :chain_key, :subtree_key => :chain_key, :choice_key => :chain_key) :
        Dict(:key => :((variates, 0)), :tree_key => :((variates, 0)), :subtree_key => :((variates[3], 0, 0)),
            :choice_key => zero(T)), Dict(:transition => 0))
end

function _replay_checks(graph, d, n, cached, agree=(); directions::Bool)
    _nuts_entry_checks(d, cached, quote
        $(_tree_depth_check())
        if $n < 0
            throw(ArgumentError("n_transitions must be nonnegative"))
        end
        if length(inverse_mass) != $d
            throw(DimensionMismatch("inverse mass must be a vector of the position's length"))
        end
        $(_lowrank_checks(graph, d; directions))
        $(_variate_checks(graph, d, n).args...)
        $(agree...)
    end)
end
# The shapes of the supplied variates. A stream has none.
_variate_checks(graph, d, n) = _nuts_from_stream(graph) ? quote end : quote
    if size(variates[1], 1) != $d || size(variates[2], 1) < max_depth ||
            size(variates[3], 1) < (1 << max_depth) - 1 || size(variates[4], 1) < max_depth
        throw(DimensionMismatch("a variate tape has too few rows"))
    end
    if size(variates[1], 2) < $n || size(variates[2], 2) < $n ||
            size(variates[3], 2) < $n || size(variates[4], 2) < $n
        throw(DimensionMismatch("a variate tape has too few columns"))
    end
end

"""
    nuts_segment_kernel(method; cached=true, bindings=(;), outputs=nuts_segment_outputs(method), prototypes...)

The portable entry [`nuts_segment_cpp_source`](@ref) emits, as a
`PureKernel` that another closed method binds. Its arguments are the entry's,
in its order: `variates`, or with a stream `chain_key` and
`first_transition`, `position`, then `logdensity` and `gradient` when
`cached`, `step_size`, `inverse_mass` (then `metric_directions` and
`metric_variances` for `metric = :lowrank`), `adaptation`, `control`,
`n_transitions`, `max_depth` and `divergence_threshold`. Its one result,
`result`, is a named tuple of `outputs` in that order.
Every workspace and the trace's buffers are created inside the call, sized by
the arguments. Shape errors throw natively and are status 1 when emitted.
The kernel does not check that the columns of `metric_directions` are
orthonormal: the method that binds it has to give such columns.
`prototypes` are [`nuts_segment_prototypes`](@ref)'s keywords; they fix types
only. The segment resolved with `valid=nuts_segment_inputs(method)` is not
this kernel: its inputs include the arrays of the trace and of the tree,
which this kernel makes inside the call.

`outputs` names what the result carries: [`nuts_segment_outputs`](@ref), or
those and fields of the method's observers, as in
`outputs = (nuts_segment_outputs(method)..., :visited)`. An input that an
extension added (`inputs=` of the method's builder) is a further argument,
behind the entry's own and in the method's order. Its example is given among
the prototypes, as `inputs=(; name=value)`.

An update of [`compile_state_transition`](@ref) calls it by its binding name,
`seg = segment(variates, position, ...)`, and reads the result by position
(`seg[8]` is the `position` to continue from), since an update cannot read a
local's fields. Give the result's layout as a hint, `hints=(; seg=exemplar)`,
with `exemplar` a result of this kernel (`invoke_kernel(kernel, args...)`).
`resolved_kernel` and [`cpp_source`](@ref) then emit the segment inside that
method's entry, for any dimension, depth limit and count.
"""
nuts_segment_kernel(method::MethodSpec; kwargs...) = _portable_kernel(_nuts_segment_cpp_spec(method; kwargs..., directions=false))

"""
    nuts_segment_cpp_source(method; cached=true, name=:nuts_segment, bindings=(;),
                            outputs=nuts_segment_outputs(method), prototypes...)

Emit [`nuts_segment_method`](@ref) through RK's portable C++ record ABI:
`int name(const name_inputs*, name_outputs*)`. The inputs are `variates`, or
with a stream `chain_key` and `first_transition`, `position`, then
`logdensity` and `gradient` when `cached`, `step_size`,
`inverse_mass` (then `metric_directions` and `metric_variances` for `metric =
:lowrank`), `adaptation`, `control`, `n_transitions`, `max_depth` and
`divergence_threshold`. The result record `rk_result` carries
`outputs` by name. Every workspace is created inside the
call; shape errors, and a `first_transition` below 1, return status 1, and so
do directions or variances that [`nuts_segment_prototypes`](@ref) would refuse.

`outputs` names what the result carries: [`nuts_segment_outputs`](@ref), or
those and fields of the method's observers. An input that an extension added
(`inputs=` of the method's builder) is a further field of the record of
inputs, `rk_<name>`, behind the entry's own, with its example among the
prototypes as `inputs=(; name=value)`. A field left unset in a zeroed record
is 0, and the call runs with 0.

`prototypes` are [`nuts_segment_prototypes`](@ref)'s keywords. They fix types
only: the emitted bytes do not depend on their values or dimensions.
Load ReactiveKernelsCpp first (`using ReactiveKernelsCpp`).
Emitted sources take the publication scope of the model and data they embed: code from a private model stays private.
"""
function nuts_segment_cpp_source(method::MethodSpec; name=:nuts_segment, kwargs...)
    _need_back_end(:cpp, :nuts_segment_cpp_source)
    _portable_cpp_source(_nuts_segment_cpp_spec(method; kwargs...), name)
end

"""
    nuts_segment_cpp_header(method; cached=true, name=:nuts_segment, bindings=(;),
                            outputs=nuts_segment_outputs(method), prototypes...)

The C declarations for [`nuts_segment_cpp_source`](@ref) with the same arguments, which
needs ReactiveKernelsCpp loaded as that does. A comment at the record of
inputs names the fields that an extension added.
"""
function nuts_segment_cpp_header(method::MethodSpec; name=:nuts_segment, kwargs...)
    _need_back_end(:cpp, :nuts_segment_cpp_header)
    spec = _nuts_segment_cpp_spec(method; kwargs...)
    own = _cached_entry(_segment_entry(method.graph), get(kwargs, :cached, true))
    _added_comment(_portable_cpp_header(spec, name), name, Tuple(spec.have_names)[length(own)+1:end])
end

# One trial of a search for a step size: a leapfrog step from the point
# `start`, and the log acceptance ratio of where it ends, -Inf for a NaN.
@kernel _trial_step!(z, start; start_energy, step_size) = begin
    copy!!(z, start)
    leapfrog!(z; step_size)
    log_ratio = start_energy - z.energy
    return ifelse(isnan(log_ratio), oftype(log_ratio, -Inf), log_ratio)
end
# The same, where a trial that ends at a log density of +Inf fails too.
@kernel _finite_trial_step!(z, start; start_energy, step_size) = begin
    log_ratio = _trial_step!(z, start; start_energy, step_size)
    return ifelse(z.logdensity == oftype(z.logdensity, Inf), oftype(log_ratio, -Inf), log_ratio)
end

# DynamicHMC's `find_initial_stepsize(InitialStepsizeSearch(), A)` with
# `local_log_acceptance_ratio`, from the point `z` with its momentum: one
# trial per step size, doubling or halving from `step_size` until the log
# acceptance ratio crosses `log_threshold`, at most `max_iterations` trials
# after the first. It returns the step size where it stopped, whether it
# doubled, whether it crossed and the number of trials after the first. `z`
# ends where it began, and `start` holds that point meanwhile.
# DynamicHMC reads every log density that is not finite as -Inf
# (`evaluate_ℓ`), so a trial that ends at +Inf fails.
@kernel _cross_threshold!(z, start; step_size, log_threshold, max_iterations) = begin
    start_energy = z.energy
    copy!!(start, z)
    log_ratio = _finite_trial_step!(z, start; start_energy, step_size)
    doubled = log_ratio > log_threshold
    crossed, iterations = false, 0
    while !crossed & (iterations < max_iterations)
        step_size = ifelse(doubled, 2 * step_size, step_size / 2)
        log_ratio = _finite_trial_step!(z, start; start_energy, step_size)
        crossed = ifelse(doubled, log_ratio < log_threshold, log_ratio > log_threshold)
        iterations += 1
    end
    copy!!(z, start)
    return step_size, doubled, crossed, iterations
end

# The initial step-size search as an entry of its own. The warm-up runs the
# same one (`search_stepsize!`). The step size where it crosses starts the
# step-size rule; the position is unchanged.
@kernel _step_size_search(point, left, settings, initial_step_size, log_threshold, max_iterations) = begin
    search!() = begin
        draw_momentum!()
        step_size, doubled, crossed, search_iterations = _cross_threshold!(point, left;
            step_size=initial_step_size, log_threshold, max_iterations)
        adaptation = start_step_size(step_size, settings)
    end
end

# PreWarmupHMC's first-step heuristic for one chain (`first_step_size`).
# The same momentum and leapfrog
# step, but a trial passes when its acceptance probability, exp(min(0, H0 -
# H1)), is at least `acceptance_threshold`; a NaN energy error is -Inf, so it
# fails. Doubling keeps the last step size that passed and halving takes each
# trial, until the test turns, doubling reaches `max_step_size` or halving
# reaches `min_step_size`, or after `max_iterations` rounds. The result is at
# least `step_size_floor`. `crossed` is true when the search stopped on its own.
@kernel _first_step_size_search(point, left, settings, initial_step_size, acceptance_threshold,
        max_iterations, max_step_size, min_step_size, step_size_floor) = begin
    searching = !crossed & (search_iterations < max_iterations)
    try_step!(e) = begin
        acceptance_ratio = _trial_step!(point, left; start_energy=search_energy, step_size=e)
        accepted = exp(min(zero(acceptance_ratio), acceptance_ratio)) >= acceptance_threshold
    end
    search!() = begin
        draw_momentum!()
        search_energy = energy
        copy!!(left, point)
        step_size = initial_step_size
        try_step!(step_size)
        doubles = accepted
        halves = !accepted
        search_iterations = 0
        crossed = false
        while searching
            trial = ifelse(doubles, 2 * step_size, step_size / 2)
            try_step!(trial)
            step_size = ifelse((doubles & accepted) | halves, trial, step_size)
            doubles = doubles & accepted & (trial < max_step_size)
            halves = halves & !accepted & (trial > min_step_size)
            crossed = !(doubles | halves)
            search_iterations += 1
        end
        step_size = max(step_size, step_size_floor)
        copy!!(point, left)
        adaptation = start_step_size(step_size, settings)
    end
end

# What gives a search its momentum: the caller's standard normals mapped by the
# metric, or with a stream the draw of a transition's momentum under number 0,
# which no transition of the chain has. The search of a warm-up whose
# transitions adapt the step size draws there too. One whose step size nothing
# adapts searches again after each restart, under a number between those of
# its transitions (`search_stepsize!`).
@kernel _tape_momentum(point, normals, inverse_mass) = begin
    draw_momentum!() = begin
        point.momentum = metric_momentum(inverse_mass, normals)
    end
end
@kernel _chain_momentum(point, chain_key, inverse_mass) = begin
    draw_momentum!() = begin
        search_transition = 0
        key = transition_key(chain_key, search_transition)
        momentum0, tree_key = momentum_and_tree(key, point.position, inverse_mass)
        point.momentum = momentum0
    end
end

# The inputs every search starts from, each rule's settings after them, and
# each rule's authored search.
_search_start(metric, stream) = (stream ? :chain_key : :normals, :position, :logdensity, :gradient,
    _nuts_metric_entry(metric)..., :control, :settings, :initial_step_size)
const _SEARCH_SETTINGS = (; dynamichmc=(:log_threshold, :max_iterations),
    prewarmuphmc=(:acceptance_threshold, :max_iterations, :max_step_size, :min_step_size, :step_size_floor))
const _SEARCH_KERNELS = (; dynamichmc=_step_size_search, prewarmuphmc=_first_step_size_search)
const _SEARCH_OUTPUTS = (:step_size, :adaptation, :crossed, :search_iterations)

# A search's rule, read from its rule's own settings among its quantities.
_search_rule(method::MethodSpec) = haskey(method.graph.index, :acceptance_threshold) ? :prewarmuphmc : :dynamichmc
_search_entry(method::MethodSpec) = (_search_start(_nuts_metric_of(method.graph), _nuts_from_stream(method.graph))...,
    _SEARCH_SETTINGS[_search_rule(method)]...)

"""
    nuts_step_size_search_method(; logdensity, ad_backend, ...)
    nuts_step_size_search_method(; value_and_gradient, rule=:dynamichmc, metric=:diagonal, float_type=Float64,
                                 randomness=nothing, step_size_start=dual_averaging_start(float_type))

Give `value_and_gradient` or a `logdensity` kernel with `ad_backend`, as for
[`reactive_nuts_method`](@ref). Pass the model's data as `control` to
[`nuts_step_size_search_prototypes`](@ref).

An initial step-size search as one method, for a metric of
[`nuts_segment_method`](@ref) (`:diagonal` or `:lowrank`, which then takes
`metric_directions` and `metric_variances` after `inverse_mass`): from
`position` and one column of standard `normals`, one leapfrog step per trial
step size with the same momentum coordinates as the segment,
doubling or halving from `initial_step_size`. `rule` names the search it
reproduces, with its own settings among the inputs
([`nuts_step_size_search_inputs`](@ref)):

- `:dynamichmc`, the search of `warmuphmc_method` (DynamicHMC's
  `InitialStepsizeSearch`): it stops at the first trial whose log acceptance
  ratio crosses `log_threshold`, at most `max_iterations` trials after the
  first (DynamicHMC: 0.1, log(0.8), 400).
- `:prewarmuphmc`, PreWarmupHMC's first-step heuristic (`first_step_size`): a
  trial passes when its acceptance probability `exp(min(0, ΔH))` is at least
  `acceptance_threshold`. Doubling keeps the last step size that passed, and
  stops at `max_step_size`. Halving stops at the first step size that passes
  or at `min_step_size`. Both take at most `max_iterations` rounds after the
  first trial. The result is at least `step_size_floor`. PreWarmupHMC starts
  from the chain's current step size, or `8 d^(-1/4)` the first time. See
  [`nuts_step_size_search_prototypes`](@ref) for the bounds in each precision.

With `randomness=nuts_randomness(:stream)` the search draws its momentum
itself and takes the chain's key, `chain_key`, in place of `normals`. Give it
the integer that the chain's segments get. It draws under number 0, and a
chain's transitions count from 1, so the two share no draw. The warm-ups'
search (`warmuphmc_randomness(:stream)`) draws the same momentum from the same
key.

Every setting is a runtime input. `step_size_start` turns the found step size
and `settings` into the step-size rule's state. Outputs:
[`nuts_step_size_search_outputs`](@ref).

Run it natively by resolving it with its workspace local to the call, which
also takes a native target (`BlackBoxKernel(:eval; native=NativeBinding(f))`),
as the emitted entry cannot:

    program = resolve_method(search; valid=nuts_step_size_search_inputs(search; cached),
        outputs=nuts_step_size_search_outputs(search), locals=nuts_step_size_search_locals(search))
    ws = prepare_julia(program, nuts_step_size_search_prototypes(search; exemplar...); gradient=:eval)
    transition!(ws, destinations, oracle!; inputs)   # in nuts_step_size_search_inputs order

`run_resolved(program, inputs...)` interprets the same program. A closed
target can also be emitted: [`nuts_step_size_search_kernel`](@ref),
[`nuts_step_size_search_cpp_source`](@ref).
"""
function nuts_step_size_search_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        rule=:dynamichmc, metric=:diagonal,
        float_type::Type{T}=Float64, randomness=nothing,
        step_size_start::PureKernel=dual_averaging_start(float_type)) where {T<:AbstractFloat}
    target = _method_target("nuts_step_size_search_method", value_and_gradient, logdensity, ad_backend, T, nothing)
    rule in keys(_SEARCH_KERNELS) || throw(ArgumentError("unknown step-size search rule $rule"))
    metric in (:diagonal, :lowrank) || throw(ArgumentError("unknown search metric $metric"))
    k = _nuts_kernels(T, metric, :dynamichmc)
    q = zeros(T, _NUTS_EXAMPLE.dimension)
    # What the momentum is made of, the function that makes it, and examples of what a stream's draw returns.
    if _replay_from_stream(randomness)
        draws, root = _nuts_draws(randomness, T, metric), zero(Int64)
        piece, from = _chain_momentum, (; chain_key=root)
        drawn, made = (; draws.transition_key, draws.momentum_and_tree), (; key=root, tree_key=root, momentum0=q)
    else
        piece, from, drawn, made = _tape_momentum, (; normals=q), (; metric_momentum=k.momentum), (;)
    end
    bindings = (; target, kinetic_velocity=k.velocity,
        start_step_size=step_size_start, drawn..., _factor_bindings(T, metric)...)
    settings = NamedTuple{_SEARCH_SETTINGS[rule]}(map(n -> n === :max_iterations ? 0 : one(T), _SEARCH_SETTINGS[rule]))
    # The point that every trial starts from.
    start = (; left_position=q, left_momentum=q, left_logdensity=zero(T), left_gradient=q)
    source = _phase_source(T, metric;
        inputs=(; from..., settings=nothing, initial_step_size=one(T), settings..., start...),
        hints=(; acceptance_ratio=zero(T), adaptation=nothing, made...))
    _coordinate_axes!(source, (:normals, :left_position, :left_momentum, :left_gradient, :momentum0))
    source.types[:settings] = step_size_start.types.settings
    source.types[:adaptation] = Any
    kernel_method(source, (_SEARCH_KERNELS[rule], piece), :search!; bindings, phases=(; z=_nuts_phase(metric)),
        groups=(; point=_search_point(metric), left=_SEARCH_START, _metric_groups(metric)...))
end
const _SEARCH_START = (; position=:left_position, momentum=:left_momentum, logdensity=:left_logdensity,
    gradient=:left_gradient)

"""
    nuts_step_size_search_inputs(method; cached=true)

Ordered arguments to resolve_method for a search: `normals`, or `chain_key`
with a stream, `position`, then `logdensity` and `gradient` when `cached`,
`inverse_mass` (then `metric_directions` and `metric_variances` for
`metric = :lowrank`), `control`, `settings`, `initial_step_size` and the rule's settings, `log_threshold` and
`max_iterations` (`:dynamichmc`) or `acceptance_threshold`, `max_iterations`,
`max_step_size`, `min_step_size` and `step_size_floor` (`:prewarmuphmc`).
These are the entry's arguments. The method's other sources are its
workspace, [`nuts_step_size_search_locals`](@ref).
"""
nuts_step_size_search_inputs(method::MethodSpec; cached=true) = _cached_entry(_search_entry(method), cached)

"""
    nuts_step_size_search_locals(method)

The search's workspace: every source of the method that is not among
[`nuts_step_size_search_inputs`](@ref), whether or not it is `cached`. The
search writes each before it reads it, so they need no entry values:
`resolve_method(method; valid=nuts_step_size_search_inputs(method; cached),
outputs)` resolves it. `locals=nuts_step_size_search_locals(method)` in that
call changes nothing since 0.1.94. Before 0.1.94 the resolve refused without
it (`missing source quantity`). See [`nuts_step_size_search_method`](@ref) for
running it natively.
"""
nuts_step_size_search_locals(method::MethodSpec) = (entry = _search_entry(method);
    Tuple(q.name for q in method.graph.quantities if q.kernel === nothing && !(q.name in entry)))

"""
    nuts_step_size_search_outputs(method)

`step_size` (where the search stopped, or its last trial), `adaptation` (the
step-size rule's state from it), `crossed` and `search_iterations`, the number
of trials or rounds after the first trial. `crossed` is false when the search
ran out of `max_iterations` while still going: under `:dynamichmc` no trial
crossed (DynamicHMC raises an error there); under `:prewarmuphmc` neither the
test turned nor a bound was reached.
"""
nuts_step_size_search_outputs(::MethodSpec) = _SEARCH_OUTPUTS

# Each rule's settings, their defaults and their checks. A setting of the other
# rule is refused.
_search_settings(rule::Symbol, ::Type{T}; kwargs...) where {T} = _search_settings(Val(rule), T; kwargs...)
function _search_settings(::Val{:dynamichmc}, ::Type{T}; log_threshold=log(0.8), max_iterations::Integer=400) where {T}
    max_iterations >= 0 || throw(ArgumentError("max_iterations must be nonnegative"))
    log_threshold < 0 || throw(ArgumentError("log_threshold must be negative"))
    (; log_threshold=T(log_threshold), max_iterations=Int(max_iterations))
end
function _check_first_step_settings(acceptance_threshold, min_step_size, max_step_size, step_size_floor, context)
    0 < acceptance_threshold < 1 || throw(ArgumentError("acceptance_threshold must lie in (0, 1)$context"))
    min_step_size > 0 || throw(ArgumentError("min_step_size must be positive$context"))
    min_step_size < max_step_size || throw(ArgumentError("min_step_size must be less than max_step_size$context"))
    isfinite(step_size_floor) && step_size_floor > 0 ||
        throw(ArgumentError("step_size_floor must be positive and finite$context"))
end
function _search_settings(::Val{:prewarmuphmc}, ::Type{T}; acceptance_threshold=0.8, max_iterations::Integer=220,
        max_step_size=1e6, min_step_size=T === Float32 ? floatmin(T) : 1e-250,
        step_size_floor=T === Float32 ? floatmin(T) : 1e-290) where {T}
    max_iterations >= 0 || throw(ArgumentError("max_iterations must be nonnegative"))
    _check_first_step_settings(acceptance_threshold, min_step_size, max_step_size, step_size_floor, "")
    values = (; acceptance_threshold=T(acceptance_threshold), max_iterations=Int(max_iterations),
        max_step_size=T(max_step_size), min_step_size=T(min_step_size), step_size_floor=T(step_size_floor))
    _check_first_step_settings(values.acceptance_threshold, values.min_step_size, values.max_step_size,
        values.step_size_floor, " after conversion to $T")
    values
end

"""
    nuts_step_size_search_prototypes(method; normals, position, control, inverse_mass,
        settings=dual_averaging_settings(eltype(position)), initial_step_size=0.1,
        logdensity=nothing, gradient=nothing, metric_directions=nothing, metric_variances=nothing,
        adaptation=dual_averaging_state(one(eltype(position)); settings...), rule_settings...)
    nuts_step_size_search_prototypes(method; chain_key, position, ...)

Values for every source of a search, constructed without evaluating the target.
A search with a stream takes `chain_key`, an integer, in place of `normals`.
A `:lowrank` search takes `metric_directions` and `metric_variances` as
[`nuts_segment_prototypes`](@ref) does. `rule_settings` are the method's rule's: `log_threshold=log(0.8)` and
`max_iterations=400` (`:dynamichmc`), or `acceptance_threshold=0.8`,
`max_iterations=220`, `max_step_size=1e6`, `min_step_size` and
`step_size_floor` (`:prewarmuphmc`). Each rule refuses the other's settings.

For `:prewarmuphmc`, use `Float64` to retain the reference defaults
`min_step_size=1e-250` and `step_size_floor=1e-290`. Both round to zero in
`Float32`, so each omitted bound defaults to `floatmin(Float32)`, the smallest
positive normal number of that type. If every trial from `0.1f0` fails, the
123rd halving falls below that minimum and the search returns the floor.
Each bound can be supplied independently. The settings and starting step
must remain valid after conversion to the method's floating-point type.

`adaptation` is the example of the state that `step_size_start` returns. Give
it where the method has a `step_size_start` of its own: the emitted search
holds the state to this example's type.
"""
function nuts_step_size_search_prototypes(method::MethodSpec; normals=_NotGiven(), chain_key=nothing,
        position, control, inverse_mass, settings=dual_averaging_settings(eltype(position)), initial_step_size=0.1,
        logdensity=nothing, gradient=nothing, metric_directions=nothing, metric_variances=nothing,
        adaptation=_dual_averaging_start(one(eltype(position)), settings), rule_settings...)
    graph = method.graph
    draws = _nuts_draws_given(graph, :normals => normals, chain_key)
    T = eltype(graph.quantities[graph.index[:velocity]].kernel.types.p)
    position isa AbstractVector{T} || throw(ArgumentError("position must be a vector of $T"))
    d = length(position)
    d > 0 || throw(ArgumentError("the search requires a nonempty position"))
    if haskey(draws, :normals)
        size(normals) == (d,) || throw(DimensionMismatch("normals must be a vector of length $d"))
        draws = (; normals=convert(Vector{T}, normals))
    else
        # _nuts_workspace leaves out the keys. The search writes both before
        # reading either, and both have the form of the chain's key.
        draws = (; draws..., key=draws.chain_key, tree_key=draws.chain_key)
    end
    size(inverse_mass) == (d,) || throw(DimensionMismatch("inverse_mass must be a vector of length $d"))
    lowrank = _lowrank_prototypes(graph, T, d, metric_directions, metric_variances)
    rule = _search_rule(method)
    unknown = filter(n -> !(n in _SEARCH_SETTINGS[rule]), collect(keys(rule_settings)))
    isempty(unknown) || throw(ArgumentError("the $rule search takes no setting $(join(unknown, ", "))"))
    rule_values = _search_settings(rule, T; rule_settings...)
    isfinite(initial_step_size) && initial_step_size > 0 ||
        throw(ArgumentError("initial_step_size must be positive and finite"))
    step = T(initial_step_size)
    if rule === :prewarmuphmc && !(isfinite(step) && step > 0)
        throw(ArgumentError("initial_step_size must be positive and finite after conversion to $T"))
    end
    (logdensity === nothing) == (gradient === nothing) ||
        throw(ArgumentError("supply logdensity and gradient together"))
    gradient === nothing || size(gradient) == (d,) || throw(DimensionMismatch("gradient"))
    vec = zeros(T, d)
    value = logdensity === nothing ? zero(T) : T(logdensity)
    grad = gradient === nothing ? vec : convert(Vector{T}, gradient)
    values = _nuts_workspace(graph, d, 0; more=_lowrank_size(lowrank))
    merge!(values, graph.implicit, pairs((;
        draws..., settings, initial_step_size=step,
        rule_values..., left_position=vec, left_momentum=vec, left_logdensity=zero(T), left_gradient=vec,
        adaptation, position=convert(Vector{T}, position), control, inverse_mass=convert(Vector{T}, inverse_mass),
        logdensity=value, gradient=grad)))
    values[_nuts_joint(graph)] = (value, grad)
    _lowrank_values!(values, lowrank)
    (; (q.name => values[q.name] for q in graph.quantities)...)
end

"""
Resolve a search for the given entry values: the transition's workspace is
local to it.
"""
_resolve_step_size_search(method::MethodSpec; cached=true) = resolve_method(method;
    valid=nuts_step_size_search_inputs(method; cached), outputs=nuts_step_size_search_outputs(method),
    locals=nuts_step_size_search_locals(method))

# The emitted entry's checks of each rule's own settings, as
# `_search_settings` checks them natively.
_search_checks(::Val{:dynamichmc}) = quote
    if !(log_threshold < 0)
        throw(ArgumentError("log_threshold must be negative"))
    end
end
_search_checks(::Val{:prewarmuphmc}) = quote
    if !(acceptance_threshold > 0) || !(acceptance_threshold < 1)
        throw(ArgumentError("acceptance_threshold must lie in (0, 1)"))
    end
    if !(min_step_size > 0) || !(min_step_size < max_step_size)
        throw(ArgumentError("the step-size bounds must satisfy 0 < min_step_size < max_step_size"))
    end
    if !(step_size_floor > 0) || !isfinite(step_size_floor)
        throw(ArgumentError("step_size_floor must be positive and finite"))
    end
end

# The portable search entry: its inputs are the entry's arguments.
function _nuts_step_size_search_cpp_spec(method::MethodSpec; cached::Bool=true, bindings::NamedTuple=(;),
        directions::Bool=true, prototypes...)
    inputs = nuts_step_size_search_inputs(method; cached)
    outputs = nuts_step_size_search_outputs(method)
    values = nuts_step_size_search_prototypes(method; prototypes...)
    search = resolved_kernel(_resolve_step_size_search(method; cached), values; bindings, outputs)
    d = :dimension
    lengths = _nuts_from_stream(method.graph) ? quote
        if length(inverse_mass) != $d
            throw(DimensionMismatch("inverse mass must be a vector of the position's length"))
        end
    end : quote
        if length(normals) != $d || length(inverse_mass) != $d
            throw(DimensionMismatch("normals and inverse mass must be vectors of the position's length"))
        end
    end
    checks = _nuts_entry_checks(d, cached, quote
        $(lengths.args...)
        $(_lowrank_checks(method.graph, d; directions))
        if max_iterations < 0
            throw(ArgumentError("max_iterations must be nonnegative"))
        end
        if !(initial_step_size > 0) || !isfinite(initial_step_size)
            throw(ArgumentError("initial_step_size must be positive and finite"))
        end
        $(_search_checks(Val(_search_rule(method))))
    end)
    _portable_entry(:nuts_step_size_search, search, inputs, values, Dict{Symbol,Any}(), inputs, checks)
end

"""
    nuts_step_size_search_kernel(method; cached=true, bindings=(;), prototypes...)

The portable entry [`nuts_step_size_search_cpp_source`](@ref) emits, as a
`PureKernel` that another closed method binds. Its arguments are
[`nuts_step_size_search_inputs`](@ref)`(method; cached)` in that order and its
one result, `result`, is a named tuple of
[`nuts_step_size_search_outputs`](@ref) in that order. The transition's
workspace is created inside the call. Shape and argument errors throw natively
and are status 1 when emitted. The kernel does not check that the columns of
`metric_directions` are orthonormal: the method that binds it has to give such
columns. `prototypes` are
[`nuts_step_size_search_prototypes`](@ref)'s keywords; they fix types only. See
[`nuts_segment_kernel`](@ref) for binding one. The kernel emits the target, so
the target must be closed (an RK graph); a native target runs through the
resolve in [`nuts_step_size_search_method`](@ref).
"""
nuts_step_size_search_kernel(method::MethodSpec; kwargs...) =
    _portable_kernel(_nuts_step_size_search_cpp_spec(method; kwargs..., directions=false))

"""
    nuts_step_size_search_cpp_source(method; cached=true, name=:nuts_step_size_search,
        bindings=(;), prototypes...)

Emit [`nuts_step_size_search_method`](@ref) through RK's portable C++ record
ABI: `int name(const name_inputs*, name_outputs*)` with inputs
[`nuts_step_size_search_inputs`](@ref)`(method; cached)` (`normals`, or
`chain_key` with a stream, `position`, then `logdensity` and `gradient` when
`cached`, `inverse_mass`, `metric_directions` and `metric_variances` for `metric = :lowrank`,
`control`, `settings`, `initial_step_size` and the method's rule's settings),
and the result record carrying [`nuts_step_size_search_outputs`](@ref) by
name. The entry emits the rule the method was built with. Shape errors, a
negative `max_iterations`, a nonpositive or nonfinite initial step size and a
setting outside its rule's range (`:dynamichmc`: a nonnegative
`log_threshold`; `:prewarmuphmc`: an `acceptance_threshold` outside (0, 1),
bounds without `0 < min_step_size < max_step_size`, a nonpositive or nonfinite
`step_size_floor`) return status 1, and so do directions or variances
that [`nuts_segment_prototypes`](@ref) would refuse. `prototypes` are
[`nuts_step_size_search_prototypes`](@ref)'s keywords; they fix types only.
Load ReactiveKernelsCpp first (`using ReactiveKernelsCpp`).
Emitted sources take the publication scope of the model and data they embed: code from a private model stays private.
"""
function nuts_step_size_search_cpp_source(method::MethodSpec; name=:nuts_step_size_search, kwargs...)
    _need_back_end(:cpp, :nuts_step_size_search_cpp_source)
    _portable_cpp_source(_nuts_step_size_search_cpp_spec(method; kwargs...), name)
end

"""
    nuts_step_size_search_cpp_header(method; cached=true, name=:nuts_step_size_search,
        bindings=(;), prototypes...)

The C declarations for [`nuts_step_size_search_cpp_source`](@ref) with the same arguments,
which needs ReactiveKernelsCpp loaded as that does.
"""
function nuts_step_size_search_cpp_header(method::MethodSpec; name=:nuts_step_size_search, kwargs...)
    _need_back_end(:cpp, :nuts_step_size_search_cpp_header)
    _portable_cpp_header(_nuts_step_size_search_cpp_spec(method; kwargs...), name)
end

# ---------------------------------------------------------------- the variates from a seed

# The segment's variates drawn from a seed with ReactiveKernels' counter-based
# draws (Threefry2x32-20): transition t's tapes use keys folded from the seed
# by tape (1 normals, 2 directions, 3 leaf uniforms, 4 doubling uniforms) and
# then by t, each counter (the row, from 0) once. A run of transitions is the
# same whatever calls it is split into. Transition 0 is the initial step-size
# search's: its normals are that search's momentum.
@traceable _variate_key(seed, tape, transition) = random_fold(random_fold(seed, tape), transition)
@traceable function _segment_variates(seed, first_transition, n_transitions, dimension, max_depth)
    leaves = (1 << max_depth) - 1
    normals = zeros(dimension, n_transitions)
    directions = fill(false, max_depth, n_transitions)
    leaf_uniforms = zeros(leaves, n_transitions)
    doubling_uniforms = zeros(max_depth, n_transitions)
    for j in 1:n_transitions
        t = first_transition + j - 1
        normal_key = _variate_key(seed, 1, t)
        for i in 1:dimension
            normals[i, j] = random_normal(normal_key, i - 1)
        end
        direction_key = _variate_key(seed, 2, t)
        doubling_key = _variate_key(seed, 4, t)
        for i in 1:max_depth
            directions[i, j] = random_bool(direction_key, i - 1)
            doubling_uniforms[i, j] = random_uniform(doubling_key, i - 1)
        end
        leaf_key = _variate_key(seed, 3, t)
        for i in 1:leaves
            leaf_uniforms[i, j] = random_uniform(leaf_key, i - 1)
        end
    end
    (normals, directions, leaf_uniforms, doubling_uniforms)
end

@kernel _nuts_variates(seed::Int64, first_transition::Int64, n_transitions::Int64, dimension::Int64,
        max_depth::Int64) = begin
    result = begin
        if n_transitions < 0
            throw(ArgumentError("n_transitions must be nonnegative"))
        end
        if first_transition < 0
            throw(ArgumentError("first_transition must be nonnegative"))
        end
        if dimension < 1
            throw(ArgumentError("dimension must be at least 1"))
        end
        if max_depth < 0 || max_depth > 62
            throw(ArgumentError("max_depth must be in 0:62, and 0 draws the momentum of a step-size search alone"))
        end
        _segment_variates(seed, first_transition, n_transitions, dimension, max_depth)
    end
end
const _NUTS_VARIATES = Ref{Any}(nothing)
function _nuts_variates_entry()
    entry = _NUTS_VARIATES[]
    entry === nothing || return entry
    _NUTS_VARIATES[] = prepare(_nuts_variates; want=:result)
end

"""
    nuts_variates(seed, first_transition, n_transitions, dimension, max_depth)

The variates of transitions `first_transition` to `first_transition +
n_transitions - 1` of one chain, drawn from the `Int64` `seed` with
ReactiveKernels' counter-based draws (Threefry2x32-20): the segment's
`variates`, the tuple `(normals, directions, leaf_uniforms, doubling_uniforms)`
of [`nuts_segment_method`](@ref), with one column per transition and
`dimension`, `max_depth`, `2^max_depth - 1` and `max_depth` rows. `max_depth` is
in `0:62`, and 0 gives the `normals` alone. Each transition's columns depend only
on the seed and the transition's number, so a run is the same whatever calls
it is split into. Transition 0 is reserved for the initial step-size search:
`nuts_variates(seed, 0, 1, d, 0)[1][:, 1]` are its `normals` (see
[`nuts_step_size_search_method`](@ref)); sampling transitions count from 1.
Use one seed per chain. [`nuts_variates_cpp_source`](@ref) emits the same
function.
"""
function nuts_variates(seed::Integer, first_transition::Integer, n_transitions::Integer,
        dimension::Integer, max_depth::Integer)
    _nuts_variates_entry()(Int64(seed), Int64(first_transition), Int64(n_transitions),
        Int64(dimension), Int64(max_depth))
end

const _VARIATES_ENTRY = (:seed, :first_transition, :n_transitions, :dimension, :max_depth)

"""
    nuts_variates_kernel()

[`nuts_variates`](@ref) as a `PureKernel` from `(seed, first_transition,
n_transitions, dimension, max_depth)`, each an `Int64`, to `result`, the
segment's `variates` tuple `(normals, directions, leaf_uniforms,
doubling_uniforms)` of `Float64`, `Bool`, `Float64` and `Float64` matrices. A
closed method that binds it draws a segment's variates inside its own entry,
so no host sequences the draws between calls: `resolved_kernel` and
[`cpp_source`](@ref) emit it inline, with the draws of `nuts_variates` and
[`nuts_variates_cpp_source`](@ref). Its argument checks throw `ArgumentError`
natively and return status 1 when emitted.

`jax_source` of such a method emits it inline as well when `n_transitions`,
`dimension` and `max_depth` are known while JAX traces (integer literals,
array sizes, and integers computed from these), since they size the tapes. A
failed argument check then raises a JAX runtime error. The leaf count's
`1 << max_depth` stays static through ReactiveKernels' JAX translation of
integer shifts (RK 0.1.590). Emitted on its own,
`jax_kernels((; variates = nuts_variates_kernel()))` traces the sizes as
data, and RK refuses it ("an array whose length depends on data").
"""
nuts_variates_kernel() = PureKernel(_nuts_variates; have=_VARIATES_ENTRY, want=:result,
    types=NamedTuple{_VARIATES_ENTRY}(ntuple(_ -> Int64, length(_VARIATES_ENTRY))))

"""
    nuts_variates_cpp_source(; name=:nuts_variates)

Emit [`nuts_variates`](@ref) through RK's portable C++ record ABI: `int
name(const name_inputs*, name_outputs*)` with inputs `rk_seed`,
`rk_first_transition`, `rk_n_transitions`, `rk_dimension`, `rk_max_depth` and
the four tapes, in the order and layout of the segment's `variates`, in the
result record `rk_result` (column-major, caller-owned buffers). A negative count or first transition, a dimension below 1 or a depth
limit outside 0 to 62 is status 1; a buffer too small for the tapes is
status 6. Load ReactiveKernelsCpp first (`using ReactiveKernelsCpp`).
"""
function nuts_variates_cpp_source(; name=:nuts_variates)
    _need_back_end(:cpp, :nuts_variates_cpp_source)
    _portable_cpp_source(_nuts_variates, name)
end

"""
    nuts_variates_cpp_header(; name=:nuts_variates)

The C declarations for [`nuts_variates_cpp_source`](@ref), which needs
ReactiveKernelsCpp loaded as that does.
"""
function nuts_variates_cpp_header(; name=:nuts_variates)
    _need_back_end(:cpp, :nuts_variates_cpp_header)
    _portable_cpp_header(_nuts_variates, name)
end
