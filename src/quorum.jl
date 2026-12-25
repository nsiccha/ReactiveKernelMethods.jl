"""
    QuorumMethod(method, admission; summary, verdict, phases, statuses, common=(), data=())

A per-chain [`MethodSpec`](@ref) whose body is one round, run in lockstep over a
batch of chains. After every round the pure RK kernel
`admission(summaries, verdicts, settle, thresholds) -> (verdicts, admitted, active)`
reads one `summary` row and one `verdict` row per chain and returns the new
verdicts, the number of admitted chains and whether any chain still runs. The
loop stops once `min_completed` chains are admitted or no chain is active; a
final pass with `settle = true` decides every chain that is still waiting. The
first verdict entry is a status code, an index into `statuses` from zero.

`synchronize` writes what the chains share after a round in which
`synchronize_when` holds, and `between` is a step of each chain whose
`between_when` holds after its round. Both run on the state of the round. A
`between` that is given as a [`MethodSpec`](@ref) is a method of the round's
graph, built together with the round, and neither of the two writes a name
that an array of the round's text takes its number of entries from, other than
as that text writes it.

`common` names source quantities that every chain of a batch holds with the
same value, such as the number of steps in a round: a tuple of names, or one
name. A quorum refuses a batch whose chains differ in one of them. A target
that runs the batch as one program gives the chains one value for each: in
emitted JAX a loop that counts to a common quantity then runs equally long in
every chain, and `jax.vmap` does not select every value the loop carries at
each of its steps. The chains are asked once, where a quorum begins, so no
text of the method writes a common quantity: a method whose round, step
between rounds or synchronization writes one is refused where it is made, by
the name of that text.

`data` names source quantities that stay the same for a whole run, such as a
model's data. The method may not write one. Every chain of a batch holds the
same dataset, and a chain does not carry it from round to round: a compiled
round takes it as declared data (`prepare_julia(program, prototypes;
data=method.data)`), and an emitted module once, through `bind`
(`jax_source(method, carried)`). `data` too is a tuple of names, or one name.
Where the method has `prototypes`, another dataset has the names, the types and
the numbers of axes of the one there, and any lengths. Data of another kind are
refused by the name of the entry.
"""
struct QuorumMethod
    method::MethodSpec
    admission::PureKernel
    summary::Symbol
    verdict::Symbol
    phases::Vector{String}
    statuses::Vector{String}
    synchronize::Union{Nothing,Transition}
    synchronize_when::Union{Nothing,Symbol}
    # Exemplars of every quantity, for a method authored from input exemplars.
    prototypes::Union{Nothing,NamedTuple}
    # A per-chain step between rounds, run on each chain whose Boolean
    # `between_when` holds after its round (the warm-up's centring transport).
    between::Union{Nothing,MethodInstruction}
    between_when::Union{Nothing,Symbol}
    # Source quantities that every chain of a batch holds with the same value.
    common::Vector{Symbol}
    # Source quantities that nothing writes and no chain carries: the data of a run.
    data::Vector{Symbol}
    # The examples of the inputs that the builder's caller added for an
    # extension, by name (`inputs`, kernel_extensions.jl). Each is the
    # input's value in a chain's state, unless the prototype that the state is
    # made from has a field of the name.
    inputs::NamedTuple
    # The quantities that hold what the texts of the builder's caller keep, as
    # the fields of an observer (`_extension_fields`). A chain carries them
    # between its rounds, whether the method reads them or not.
    extension_fields::Vector{Symbol}
    function QuorumMethod(method::MethodSpec, admission::PureKernel; summary::Symbol,
            verdict::Symbol, phases, statuses, synchronize=nothing, synchronize_when=nothing,
            prototypes=nothing, between=nothing, between_when=nothing, common=(), data=(), inputs=(;),
            extension_fields=())
        _require_quantity(method.graph, summary)
        _require_quantity(method.graph, verdict)
        method.graph.quantities[method.graph.index[verdict]].kernel === nothing ||
            throw(ArgumentError("the verdict must be a source quantity"))
        if synchronize !== nothing
            synchronize isa Transition && synchronize.kernel isa PureKernel ||
                throw(ArgumentError("synchronization must be a pure transition"))
            _require_quantity(method.graph, synchronize_when)
            foreach(n -> _require_quantity(method.graph, n), (synchronize.inputs..., synchronize.outputs...))
            # The build of the round has not seen what the synchronization writes.
            _check_kept_lengths(method.graph, synchronize, :synchronize)
        elseif synchronize_when !== nothing
            throw(ArgumentError("synchronize_when requires a synchronization transition"))
        end
        isnothing(between) == isnothing(between_when) ||
            throw(ArgumentError("a between-rounds step needs its condition, and the condition its step"))
        isnothing(between_when) || _require_quantity(method.graph, between_when)
        # The step runs on the state of the round. As a method it is one of the round's graph, which the build
        # checked together with the round. As an instruction it is asked what `MethodSpec` asks over that graph.
        if between isa MethodSpec
            between.graph === method.graph || throw(ArgumentError(_other_graph_said(method.graph, between.graph)))
            between = between.body
        elseif between isa MethodInstruction
            _validate(method.graph, between)
            _check_kept_lengths(method.graph, between, :between)
        end
        # One name stands for itself, as in `common=:steps`: it can mean nothing else here.
        common = collect(Symbol, common isa Symbol ? (common,) : common)
        allunique(common) || throw(ArgumentError("a common quantity is named once"))
        # No text of the method writes a common quantity or a data quantity, and `writers` has the text that writes
        # a name. A method that names neither kind is not walked.
        writers = isempty(common) ? nothing : _quorum_writers(method.body, between, synchronize)
        for name in common
            _require_quantity(method.graph, name)
            method.graph.quantities[method.graph.index[name]].kernel === nothing ||
                throw(ArgumentError("the common quantity $name must be a source quantity"))
            name == verdict && throw(ArgumentError("the verdict is each chain's own, not common"))
            # A batch is asked once, where a quorum begins, whether its chains agree. After a write the native round
            # would run each chain on a value of its own, and an emitted round gives every chain the first chain's.
            haskey(writers, name) && throw(ArgumentError(
                "$(writers[name]) writes $name, and a common quantity is one that no text of the method writes: " *
                "the chains of a batch are asked once, where a quorum begins, whether they hold the same $name"))
        end
        data = collect(Symbol, data isa Symbol ? (data,) : data)
        allunique(data) || throw(ArgumentError("a data quantity is named once"))
        if !isempty(data)
            isnothing(writers) && (writers = _quorum_writers(method.body, between, synchronize))
            for name in data
                _require_quantity(method.graph, name)
                method.graph.quantities[method.graph.index[name]].kernel === nothing ||
                    throw(ArgumentError("the data quantity $name must be a source quantity"))
                name == verdict && throw(ArgumentError("the verdict is each chain's own, and no data"))
                name in common && throw(ArgumentError(
                    "the data quantity $name is the same for every chain of a batch already, and is not `common` too"))
                haskey(writers, name) && throw(ArgumentError(
                    "$(writers[name]) writes $name, and data stays the same for a whole run"))
            end
        end
        inputs isa NamedTuple || throw(ArgumentError(
            "`inputs` holds the examples of the inputs that an extension added, by name, as in `inputs=(; limit=0.5)`; " *
            "it is a `$(typeof(inputs))`"))
        extension_fields = collect(Symbol, extension_fields)
        foreach(n -> _require_quantity(method.graph, n), extension_fields)
        new(method, admission, summary, verdict, collect(String, phases), collect(String, statuses),
            synchronize, synchronize_when, prototypes, between, between_when, common, data, inputs, extension_fields)
    end
end

# The text of a quorum method that writes each quantity which one of its texts writes, in the words of a refusal: the
# round, the step between rounds or the synchronization, and the first of them in this order where several write the
# name. A copy of fields into a quantity writes it. `rounds` is the body of the method and `between` the step's
# instruction, or `nothing`.
Base.@nospecializeinfer function _quorum_writers(@nospecialize(rounds), @nospecialize(between),
        @nospecialize(synchronize))
    writers = Dict{Symbol,String}()
    for (text, body) in (("the round", rounds), ("the step between rounds", between))
        isnothing(body) && continue
        _each_write(name -> get!(writers, name, text), body)
        _each_copy((destination, _) -> get!(writers, destination, text), body)
    end
    isnothing(synchronize) || foreach(name -> get!(writers, name, "the synchronization"), synchronize.outputs)
    writers
end

# What sets the data `value` of a run apart from `example`, the data that the method was built with: one sentence
# about the entry `name` for "... in the data that the method was built with", or `nothing`. A compiled round says the
# same of its declared data (`_JuliaData`), and an emitted module what of it is not NumPy's own choice
# (`_JAX_DATA_CHECK`).
Base.@nospecializeinfer function _data_fault(name::String, @nospecialize(example), @nospecialize(value))
    if example isa NamedTuple && value isa NamedTuple
        keys(value) == keys(example) || return "`$name` has the fields ($(join(keys(value), ", "))), and " *
            "($(join(keys(example), ", ")))"
        for field in keys(example)
            fault = _data_fault("$name.$field", example[field], value[field])
            isnothing(fault) || return fault
        end
        return nothing
    elseif example isa Tuple && value isa Tuple
        length(value) == length(example) || return "`$name` has $(_counted(length(value), "entry", "entries")), and " *
            _counted(length(example), "entry", "entries")
        for i in eachindex(example)
            fault = _data_fault("$name[$i]", example[i], value[i])
            isnothing(fault) || return fault
        end
        return nothing
    elseif example isa AbstractArray && value isa AbstractArray
        (T, axes), (V, given) = _entries_and_axes(example), _entries_and_axes(value)
        V === T || return "`$name` holds $V values$(_converted(V, T, ".(values)")) and $T values"
        return given == axes ? nothing : "`$name` has $(_counted(given, "axis", "axes")), and " *
            _counted(axes, "axis", "axes")
    end
    T, V = typeof(example), typeof(value)
    V === T ? nothing : "`$name` is of type $V$(_converted(V, T, "(value)")) and of type $T"
end
_entries_and_axes(::AbstractArray{T,N}) where {T,N} = T, N
# What to write where the type `T` of the method holds the numbers of a run, as `Float64` does integers.
_converted(@nospecialize(V), @nospecialize(T), values) =
    V <: Number && T <: Number && promote_type(V, T) === T ? ", which `$T$values` converts," : ","
_counted(n, one, many) = "$n $(n == 1 ? one : many)"

# Refuse data of another kind than the method's own. The interpreter would run with them, and a compiled round and an
# emitted module would not.
Base.@nospecializeinfer function _check_data(q::QuorumMethod, name::Symbol, @nospecialize(value))
    examples = q.prototypes
    !isnothing(examples) && haskey(examples, name) || return nothing
    fault = _data_fault(String(name), examples[name], value)
    isnothing(fault) || throw(_other_data(fault))
    nothing
end
_other_data(fault) = ArgumentError("$fault in the data that the method was built with. Other data of a model have " *
    "the same names, types and numbers of axes, and any lengths")

"""
    run!(states, method::QuorumMethod; min_completed=length(states),
        stuck_stepsize_ratio=10, max_admitted_divergent_fraction=0.1,
        max_admitted_log_mass_gap=25, log_mass_gap_standard_errors=4,
        warmup_stepsize_margin=10, running_reference=true)

Run rounds of every active chain in lockstep, then judge the batch, until
`min_completed` chains are admitted or none is active. The thresholds are
WarmupHMC's completion-quorum defaults (`completion_warmup_mcmc`), named in
[`CHAIN_VERDICT_DEFAULTS`](@ref); `Inf`, `1` and `Inf` switch the first three
checks off, and `warmup_stepsize_margin=Inf` the early stop of a chain whose
step size collapsed. Returns `states`.
"""
function run!(states::AbstractVector{MethodState}, q::QuorumMethod; kwargs...)
    carry = quorum_state(states, q; kwargs...)
    advance!(carry)
    states
end
run!(state::MethodState, q::QuorumMethod; kwargs...) = (run!([state], q; min_completed=1, kwargs...); state)

"""A resumable quorum, including the last admission result and its settings.

Construct with [`quorum_state`](@ref), then call [`advance!`](@ref). A budget
boundary does not judge or settle the chains. Treat `states` as owned by this
carry until it finishes; modifying them externally invalidates its decision.
After a round that throws, the carry and its chains hold the last complete round;
after a call of [`advance_streaming!`](@ref) that throws, what they held before the call.
"""
mutable struct QuorumState
    states::Vector{MethodState}
    method::QuorumMethod
    min_completed::Int
    thresholds::Vector{Float64}
    admitted::Int
    active::Bool
    finished::Bool
    rounds::Int
end

function _judge!(carry::QuorumState, settle)
    states, q = carry.states, carry.method
    summaries = reduce(vcat, (permutedims(read!(s, q.summary)) for s in states))
    verdicts = reduce(vcat, (permutedims(read!(s, q.verdict)) for s in states))
    next, admitted, active = invoke_kernel(q.admission, summaries, verdicts, settle, carry.thresholds)
    for (i, s) in enumerate(states)
        assign!(s, q.verdict, next[i, :])
    end
    carry.admitted, carry.active = admitted, active
    carry
end

function _settle!(carry::QuorumState)
    if !carry.finished && (carry.admitted >= carry.min_completed || !carry.active)
        _judge!(carry, true)
        carry.finished = true
    end
    carry
end

# Both native drivers call this once, after all per-chain work and after the
# round's draws were stored. Admission must see the synchronized phase.
function _finish_round!(carry::QuorumState)
    _synchronize!(carry.states, carry.method)
    carry.rounds += 1
    _settle!(_judge!(carry, false))
end

"""Start a quorum with the same keywords as `run!`, judging its initial state once.

Each chain needs a distinct `MethodState`. Separate chains may use identical
inputs and keys. The chains must agree in the method's `common` quantities and
in its `data`, which are of the kind that the method was built with. Chains that
hold the same arrays agree without a comparison of their entries. If the judging
throws, the chains are as they were given.
"""
function quorum_state(states::AbstractVector{MethodState}, q::QuorumMethod;
        min_completed::Integer=length(states),
        stuck_stepsize_ratio::Real=CHAIN_VERDICT_DEFAULTS.stuck_stepsize_ratio,
        max_admitted_divergent_fraction::Real=CHAIN_VERDICT_DEFAULTS.max_admitted_divergent_fraction,
        max_admitted_log_mass_gap::Real=CHAIN_VERDICT_DEFAULTS.max_admitted_log_mass_gap,
        log_mass_gap_standard_errors::Real=CHAIN_VERDICT_DEFAULTS.log_mass_gap_standard_errors,
        warmup_stepsize_margin::Real=CHAIN_VERDICT_DEFAULTS.warmup_stepsize_margin,
        running_reference::Bool=CHAIN_VERDICT_DEFAULTS.running_reference)
    isempty(states) && throw(ArgumentError("a quorum needs at least one chain"))
    1 <= min_completed <= length(states) || throw(ArgumentError("min_completed must lie in 1:$(length(states))"))
    seen = IdDict{MethodState,Int}()
    for (i, state) in pairs(states)
        state.graph === q.method.graph || throw(ArgumentError("states belong to a different method graph"))
        first_index = get!(seen, state, i)
        first_index == i || throw(ArgumentError("chains $first_index and $i share the same MethodState"))
    end
    # `isequal` here, and `==` in the text that a module is emitted with (`_emit_quorum_common`). The two differ for
    # a floating-point quantity alone: a batch whose chains all hold NaN is taken here and refused there, and one
    # with 0.0 beside -0.0 the other way round. A count, which is what the warm-up names, meets neither.
    for name in q.common
        value = read!(first(states), name)
        all(state -> isequal(read!(state, name), value), states) ||
            throw(ArgumentError("the chains of a batch must hold the same $name"))
    end
    for name in q.data
        value = read!(first(states), name)
        for state in states
            other = read!(state, name)
            _check_data(q, name, other)
            other === value || isequal(other, value) || throw(ArgumentError(
                "the chains of a batch have the same data, and `$name` differs between them"))
        end
    end
    thresholds = _quorum_thresholds(stuck_stepsize_ratio, max_admitted_divergent_fraction,
        max_admitted_log_mass_gap, log_mass_gap_standard_errors, warmup_stepsize_margin, running_reference)
    carry = QuorumState(collect(states), q, min_completed, thresholds, 0, true, false, 0)
    # The judging writes a verdict to every chain. If it throws, the chains are as the caller gave them.
    _or_as_it_was(() -> _settle!(_judge!(carry, false)), carry)
end

"""Advance by at most `max_rounds` complete rounds (default: run to completion).

Zero is a no-op. Only reaching the quorum or exhausting all chains settles
verdicts; reaching the budget leaves the carry resumable without re-judging.

A round that throws, by an error of a kernel or by an interrupt, leaves the
carry and every chain as the last complete round left them, and the rounds
before it stand. `advance!` can be called again and starts with that round.
"""
function advance!(carry::QuorumState, max_rounds::Integer=typemax(Int))
    max_rounds >= 0 || throw(ArgumentError("max_rounds must be nonnegative"))
    conditions = carry.method.method.graph.conditions
    for _ in 1:max_rounds
        carry.finished && break
        _or_as_it_was(carry) do
            # A branch that the build decided by a size or a type: what each chain
            # holds at the start of a round decides it the same way, as `run!` tests it.
            isempty(conditions) || foreach(s -> _check_entry(conditions, name -> s.values[s.graph.index[name]]), carry.states)
            foreach(s -> _run!(s, carry.method.method.body), carry.states)
            foreach(s -> _between!(s, carry.method), carry.states)
            _finish_round!(carry)
        end
    end
    carry
end

# The carry and its chains as they are now (`_saved` of a state, state.jl).
_saved(carry::QuorumState) = (map(_saved, carry.states), carry.admitted, carry.active, carry.finished, carry.rounds)
function _restore!(carry::QuorumState, saved)
    states, carry.admitted, carry.active, carry.finished, carry.rounds = saved
    foreach(_restore!, carry.states, states)
    carry
end

_between!(state, q::QuorumMethod) =
    isnothing(q.between) || !read!(state, q.between_when) ? state : (_run!(state, q.between); state)

function _synchronize!(states, q)
    sync = q.synchronize
    sync === nothing && return states
    all(s -> read!(s, q.synchronize_when), states) || return states
    batch(values::AbstractVector{<:Number}) = values
    batch(values) = begin
        n = ndims(first(values))
        permutedims(cat(values...; dims=n + 1), (n + 1, (1:n)...))
    end
    args = map(n -> batch([read!(s, n) for s in states]), sync.inputs)
    result = invoke_kernel(sync.kernel, args...)
    results = length(sync.outputs) == 1 ? (result,) : result
    for (i, state) in enumerate(states)
        values = map(v -> ndims(v) == 1 ? v[i] : copy(selectdim(v, 1, i)), results)
        assign!(state, sync.outputs, values)
    end
    states
end

"""
    CHAIN_VERDICT_DEFAULTS

The thresholds of the verdict on a fit's chains, by name and in the order of
the admission kernel's threshold vector. The first three are the keywords of
WarmupHMC's `completion_warmup_mcmc`, the next two its constants
`_LOG_MASS_GAP_STANDARD_ERRORS` and `_WARMUP_STEPSIZE_MARGIN`:

- `stuck_stepsize_ratio = 10`: a finished chain is left out when its step
  size is this many times below the median of its siblings'.
- `max_admitted_divergent_fraction = 0.1`: the largest share of divergent
  draws of a kept chain.
- `max_admitted_log_mass_gap = 25`: how many nats below the reference a
  chain's score may lie.
- `log_mass_gap_standard_errors = 4`: the same gap in combined standard errors.
  A chain is left out for its score only beyond both.
- `warmup_stepsize_margin = 10`: a chain that still runs is left out when
  its step size at each of its last two window ends is
  `stuck_stepsize_ratio` times this margin below the median.
- `running_reference = true`: whether a chain that still runs, or waits for a
  step-size reference, can be the reference of the score. WarmupHMC compares
  finished chains only, which is `false`.
"""
const CHAIN_VERDICT_DEFAULTS = (; stuck_stepsize_ratio=10.0, max_admitted_divergent_fraction=0.1,
    max_admitted_log_mass_gap=25.0, log_mass_gap_standard_errors=4.0, warmup_stepsize_margin=10.0,
    running_reference=true)

function _quorum_thresholds(ratio, divergent_fraction, mass_gap,
        standard_errors=CHAIN_VERDICT_DEFAULTS.log_mass_gap_standard_errors,
        margin=CHAIN_VERDICT_DEFAULTS.warmup_stepsize_margin,
        running_reference=CHAIN_VERDICT_DEFAULTS.running_reference)
    ratio >= 1 || throw(ArgumentError("stuck_stepsize_ratio must be at least 1 (Inf switches it off)"))
    0 <= divergent_fraction <= 1 || throw(ArgumentError("max_admitted_divergent_fraction must lie in [0, 1]"))
    mass_gap >= 0 || throw(ArgumentError("max_admitted_log_mass_gap must be nonnegative (Inf switches it off)"))
    0 <= standard_errors < Inf || throw(ArgumentError("log_mass_gap_standard_errors must be nonnegative and finite"))
    margin >= 1 || throw(ArgumentError("warmup_stepsize_margin must be at least 1 (Inf switches the early stop off)"))
    Float64[ratio, divergent_fraction, mass_gap, standard_errors, margin, running_reference ? 1 : 0]
end

# Phase codes of one chain. The emitted module exports the same labels.
const CENTERING_PHASES = ("warming", "terminal", "sampling", "completed", "exhausted")

# Status codes (verdict column 1). WarmupHMC's completion statuses, plus the two
# outcomes a lockstep budget adds: `unconverged` (no converged window within
# `max_windows`) and `unfinished` (still running when the quorum was reached).
const CENTERING_STATUSES = ("running", "awaiting_reference", "admitted", "stuck_divergence",
    "stuck_stepsize", "stuck_low_mass", "unconverged", "unfinished")

# For every chain, the median of the eligible values of its siblings (NaN when
# it has none). Removing a chain moves each order statistic by at most one
# rank, so three order statistics of the whole set serve every chain. One sort
# gives them: the eligible values in ascending order, the others after them.
@traceable function _sibling_medians(values, eligible)
    T = eltype(values)
    n = length(values)
    total = sum(eligible)
    half = floor(total / 2)
    sorted = sort(ifelse.(eligible .> 0, values, convert(T, Inf)))
    # The eligible values of rank `half`, `half + 1` and `half + 2`. No chain
    # below reads a rank that is no eligible value's; such a rank is held
    # inside the vector.
    rank = Int(half)
    a = sorted[max(rank, 1)]
    b = sorted[min(rank + 1, n)]
    c = sorted[min(rank + 2, n)]
    medians = zeros(T, length(values))
    for i in eachindex(values)
        own = eligible[i]
        m = total - own
        low_rank = floor((m + 1) / 2)
        high_rank = floor(m / 2) + 1
        # The r-th smallest sibling is order statistic r of the whole set, or
        # r + 1 when the chain itself is eligible and lies at or below it.
        # Both middle ranks are `half` or `half + 1`.
        low = b
        next_low = c
        if low_rank == half
            low = a
            next_low = b
        end
        if own > 0
            if values[i] <= low
                low = next_low
            end
        end
        high = b
        next_high = c
        if high_rank == half
            high = a
            next_high = b
        end
        if own > 0
            if values[i] <= high
                high = next_high
            end
        end
        median = (low + high) / 2
        if m < 1
            median = convert(T, NaN)
        end
        medians[i] = median
    end
    medians
end

# Which chains are step-size references, and their step sizes (WarmupHMC's
# `_sibling_stepsize`): the chains that keep draws and were not left out for
# divergences, for their step size or for not converging. A chain left out for
# its score still counts, because that verdict can change.
@traceable function _step_references(summary, status)
    T = eltype(summary)
    n = size(summary, 1)
    eligible = zeros(T, n)
    steps = ones(T, n)
    for k in 1:n
        left_out = (status[k] == 3) | (status[k] == 4) | (status[k] == 6)
        if (summary[k, 6] > 0) & (summary[k, 2] > 0) & !left_out
            eligible[k] = one(T)
            steps[k] = summary[k, 2]
        end
    end
    return eligible, steps
end

# For every chain, the median step size of its siblings among the chains that
# are step-size references under `status` (NaN when it has none).
@traceable function _reference_medians(summary, status)
    references = _step_references(summary, status)
    medians = _sibling_medians(references[2], references[1])
    medians
end

# The completion admission of WarmupHMC 0.3.53 (`_settle_admissions!`) as one
# pass over all chains of a fit, in WarmupHMC's order:
#
# 1. A chain that ended takes its first status (`_admit!`): `unconverged`
#    without a converged window, `stuck_divergence` above the divergent
#    fraction, else `awaiting_reference`.
# 2. A chain that still runs is left out as `stuck_stepsize` when its step
#    size at each of its last two window ends is below the median of its
#    siblings by `stuck_stepsize_ratio * warmup_stepsize_margin`
#    (`_judge_warming!`). Its step size and metric have collapsed, and its
#    remaining windows would cost far more than its siblings'. At the settling
#    pass a chain that still runs becomes `unfinished`.
# 3. A waiting chain is compared with the median step size of its siblings,
#    without the chains step 2 left out (`_judge_stepsize!`). It waits only
#    while it has no sibling to compare with and one can still finish.
#    Steps 2 and 3 each repeat until nobody more is left out: a chain that
#    was just left out is no sibling of the others.
# 4. Every chain that passed, and every chain left out for its score, is
#    judged on its score again (`_judge_masses!`, `_low_mass`). The reference
#    is the highest score that has an error. Against it a chain with an error
#    is left out when the gap exceeds both `max_admitted_log_mass_gap` and
#    `log_mass_gap_standard_errors` combined errors. A chain without an error
#    is read at its ceiling, against the reference that many of its errors
#    low. Without a reference that has an error nobody is left out, and the
#    highest score is recorded. So a chain left out for its score can come
#    back, and an admitted one can be left out, until the fit settles.
#
# WarmupHMC judges its chains one after the other in the order of its slots,
# and a chain it has just left out is no sibling of the next. Many chains can
# end in one pass here, so steps 2 and 3 each judge their chains together and
# then again without the ones just left out, until a pass leaves nobody out.
# That is one pass of a step when nobody's step size collapsed, and one more
# for every pass that leaves a chain out. The verdict does not depend on the
# order of the chains. It is WarmupHMC's when its slots come in ascending order of
# the step size that is judged, the larger of the two window steps in step 2,
# as long as no running chain's own step size lies above that
# (`test/quorum.jl` compares). In another order WarmupHMC can keep a chain that
# this verdict leaves out: one it judged while a collapsed sibling, not yet
# left out, still pulled the median down. With step sizes of 1e-6, 0.06, 1, 1
# and 1e-6 both leave the 0.06 chain out, against a median of 1; WarmupHMC
# admits it when its slot comes first, against a median of 0.5.
#
# With `running_reference` a chain that still runs, or that waits for a
# step-size reference, can be the reference of step 4 once it has an error;
# WarmupHMC takes finished chains only. A reference is the best of all chains,
# the judged chain included.
#
# Summary columns: phase, step size, divergent fraction, log mass, its standard
# error (NaN without one), keeps draws, the ceiling of the log mass, the step
# size at the latest window end and at the one before (NaN before there is
# one). Verdict columns: status, reference step size, reference log mass, its
# standard error. Thresholds: as `CHAIN_VERDICT_DEFAULTS` orders them.
@traceable function _admit(summary, verdict, settle, thresholds)
    T = eltype(summary)
    n = size(summary, 1)
    ratio = thresholds[1]
    max_fraction = thresholds[2]
    max_gap = thresholds[3]
    standard_errors = thresholds[4]
    warming_ratio = thresholds[1] * thresholds[5]
    running_reference = thresholds[6] > 0
    result = copy(verdict)
    status = verdict[:, 1]
    # 1. The first status of a chain that ended.
    for i in 1:n
        if status[i] == 0
            phase = summary[i, 1]
            if phase == 5
                status[i] = convert(T, 6)
            end
            if phase == 4
                status[i] = one(T)
                if summary[i, 3] > max_fraction
                    status[i] = convert(T, 3)
                end
            end
        end
    end
    # 2. Chains whose step size collapsed while they run. A pass judges them
    # against the same medians; the next takes the medians without the chains
    # this one left out. A chain that was left out is judged no more, so the
    # passes end: the last one leaves nobody out.
    if isfinite(warming_ratio)
        warming_left_out = true
        while warming_left_out
            warming_left_out = false
            warming_medians = _reference_medians(summary, status)
            for i in 1:n
                if (status[i] == 0) & (summary[i, 1] < 4)
                    reference = warming_medians[i]
                    if !isnan(summary[i, 8]) & !isnan(summary[i, 9]) & !isnan(reference)
                        if max(summary[i, 8], summary[i, 9]) < reference / warming_ratio
                            status[i] = convert(T, 4)
                            result[i, 2] = reference
                            warming_left_out = true
                        end
                    end
                end
            end
        end
    end
    if settle
        for i in 1:n
            if (status[i] == 0) & (summary[i, 1] < 4)
                status[i] = convert(T, 7)
            end
        end
    end
    # 3. Step sizes of the chains that wait, against the siblings still
    # eligible, in passes as in step 2. Whoever no pass left out is admitted,
    # or waits for a sibling to compare with. The last pass left nobody out,
    # so its medians are those of the chains as they stand.
    medians = zeros(T, n)
    if isfinite(ratio)
        waiting_left_out = true
        while waiting_left_out
            waiting_left_out = false
            medians = _reference_medians(summary, status)
            for i in 1:n
                if status[i] == 1
                    reference = medians[i]
                    if !isnan(reference)
                        if summary[i, 2] < reference / ratio
                            status[i] = convert(T, 4)
                            result[i, 2] = reference
                            waiting_left_out = true
                        end
                    end
                end
            end
        end
    end
    running = 0
    for k in 1:n
        if (status[k] == 0) & (summary[k, 1] < 4)
            running = running + 1
        end
    end
    for i in 1:n
        if status[i] == 1
            waiting = false
            if isfinite(ratio)
                reference = medians[i]
                if isnan(reference)
                    waiting = !settle & (running > 0)
                else
                    result[i, 2] = reference
                end
            end
            if !waiting
                status[i] = convert(T, 2)
            end
        end
    end
    # 4. Scores, judged again at every pass.
    if isfinite(max_gap)
        best = convert(T, -Inf)
        best_error = convert(T, NaN)
        highest = convert(T, -Inf)
        scored = 0
        for k in 1:n
            finished = (status[k] == 2) | (status[k] == 5)
            unfinished = (status[k] == 0) | (status[k] == 1) | (status[k] == 7)
            if isfinite(summary[k, 4]) & (finished | (running_reference & unfinished))
                scored = scored + 1
                if summary[k, 4] > highest
                    highest = summary[k, 4]
                end
                if isfinite(summary[k, 5])
                    if summary[k, 4] > best
                        best = summary[k, 4]
                        best_error = summary[k, 5]
                    end
                end
            end
        end
        for i in 1:n
            if ((status[i] == 2) | (status[i] == 5)) & isfinite(summary[i, 4])
                low = false
                result[i, 3] = convert(T, NaN)
                result[i, 4] = convert(T, NaN)
                if scored >= 2
                    if isfinite(best)
                        result[i, 3] = best
                        result[i, 4] = best_error
                        if isfinite(summary[i, 5])
                            gap = best - summary[i, 4]
                            if gap > max_gap
                                if gap > standard_errors * sqrt(summary[i, 5]^2 + best_error^2)
                                    low = true
                                end
                            end
                        else
                            if best - standard_errors * best_error - summary[i, 7] > max_gap
                                low = true
                            end
                        end
                    else
                        result[i, 3] = highest
                    end
                end
                status[i] = convert(T, 2)
                if low
                    status[i] = convert(T, 5)
                end
            end
        end
    end
    admitted = 0
    active = false
    for i in 1:n
        result[i, 1] = status[i]
        if status[i] == 2
            admitted = admitted + 1
        end
        # A chain that was left out while it ran no longer holds the fit open.
        if (status[i] == 0) & (summary[i, 1] < 4)
            active = true
        end
    end
    return result, admitted, active
end

@kernel _centering_admit(summaries, verdicts, settle, thresholds) = begin
    judged = _admit(summaries, verdicts, settle, thresholds)
    next_verdicts = judged[1]
    admitted = judged[2]
    active = judged[3]
    return next_verdicts, admitted, active
end

_centering_admission(::Type{T}) where {T} = PureKernel(_centering_admit;
    have=(:summaries, :verdicts, :settle, :thresholds), want=(:next_verdicts, :admitted, :active),
    types=(summaries=Matrix{T}, verdicts=Matrix{T}, settle=Bool, thresholds=Vector{T}))
