"""
    QuorumMethod(method, admission; summary, verdict, phases, statuses)

A per-chain [`MethodSpec`](@ref) whose body is one round, run in lockstep over a
batch of chains. After every round the pure RK kernel
`admission(summaries, verdicts, settle, thresholds) -> (verdicts, admitted, active)`
reads one `summary` row and one `verdict` row per chain and returns the new
verdicts, the number of admitted chains and whether any chain still runs. The
loop stops once `min_completed` chains are admitted or no chain is active; a
final pass with `settle = true` decides every chain that is still waiting. The
first verdict entry is a status code, an index into `statuses` from zero.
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
    # The fields of the prototype that the builder's caller added for an
    # extension (not public yet, kernel_extensions.jl). A chain's state takes
    # each at the type of the method's exemplar of it.
    inputs::Tuple{Vararg{Symbol}}
    function QuorumMethod(method::MethodSpec, admission::PureKernel; summary::Symbol,
            verdict::Symbol, phases, statuses, synchronize=nothing, synchronize_when=nothing,
            prototypes=nothing, between=nothing, between_when=nothing, inputs=())
        _require_quantity(method.graph, summary)
        _require_quantity(method.graph, verdict)
        method.graph.quantities[method.graph.index[verdict]].kernel === nothing ||
            throw(ArgumentError("the verdict must be a source quantity"))
        if synchronize !== nothing
            synchronize isa Transition && synchronize.kernel isa PureKernel ||
                throw(ArgumentError("synchronization must be a pure transition"))
            _require_quantity(method.graph, synchronize_when)
            foreach(n -> _require_quantity(method.graph, n), (synchronize.inputs..., synchronize.outputs...))
        elseif synchronize_when !== nothing
            throw(ArgumentError("synchronize_when requires a synchronization transition"))
        end
        isnothing(between) == isnothing(between_when) ||
            throw(ArgumentError("a between-rounds step needs its condition, and the condition its step"))
        isnothing(between_when) || _require_quantity(method.graph, between_when)
        between isa MethodSpec && (between = between.body)
        new(method, admission, summary, verdict, collect(String, phases), collect(String, statuses),
            synchronize, synchronize_when, prototypes, between, between_when, Tuple(unique(inputs)))
    end
end

"""
    run!(states, method::QuorumMethod; min_completed=length(states),
        stuck_stepsize_ratio=10, max_admitted_divergent_fraction=0.1,
        max_admitted_log_mass_gap=25)

Run rounds of every active chain in lockstep, then judge the batch, until
`min_completed` chains are admitted or none is active. The thresholds are
WarmupHMC's completion-quorum defaults (`completion_warmup_mcmc`); `Inf`, `1`
and `Inf` switch the three checks off. Returns `states`.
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

# Both native drivers call this once, after all per-chain work and any
# streaming prefix updates. Admission must see the synchronized phase.
function _finish_round!(carry::QuorumState)
    _synchronize!(carry.states, carry.method)
    carry.rounds += 1
    _settle!(_judge!(carry, false))
end

"""Start a quorum with the same keywords as `run!`, judging its initial state once.

Each chain needs a distinct `MethodState`. Separate chains may use identical
inputs and keys.
"""
function quorum_state(states::AbstractVector{MethodState}, q::QuorumMethod;
        min_completed::Integer=length(states), stuck_stepsize_ratio::Real=10,
        max_admitted_divergent_fraction::Real=0.1, max_admitted_log_mass_gap::Real=25)
    isempty(states) && throw(ArgumentError("a quorum needs at least one chain"))
    1 <= min_completed <= length(states) || throw(ArgumentError("min_completed must lie in 1:$(length(states))"))
    seen = IdDict{MethodState,Int}()
    for (i, state) in pairs(states)
        state.graph === q.method.graph || throw(ArgumentError("states belong to a different method graph"))
        first_index = get!(seen, state, i)
        first_index == i || throw(ArgumentError("chains $first_index and $i share the same MethodState"))
    end
    thresholds = _quorum_thresholds(stuck_stepsize_ratio, max_admitted_divergent_fraction, max_admitted_log_mass_gap)
    carry = QuorumState(collect(states), q, min_completed, thresholds, 0, true, false, 0)
    _settle!(_judge!(carry, false))
end

"""Advance by at most `max_rounds` complete rounds (default: run to completion).

Zero is a no-op. Only reaching the quorum or exhausting all chains settles
verdicts; reaching the budget leaves the carry resumable without re-judging.
"""
function advance!(carry::QuorumState, max_rounds::Integer=typemax(Int))
    max_rounds >= 0 || throw(ArgumentError("max_rounds must be nonnegative"))
    for _ in 1:max_rounds
        carry.finished && break
        foreach(s -> _run!(s, carry.method.method.body), carry.states)
        foreach(s -> _between!(s, carry.method), carry.states)
        _finish_round!(carry)
    end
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

function _quorum_thresholds(ratio, divergent_fraction, mass_gap)
    ratio >= 1 || throw(ArgumentError("stuck_stepsize_ratio must be at least 1 (Inf switches it off)"))
    0 <= divergent_fraction <= 1 || throw(ArgumentError("max_admitted_divergent_fraction must lie in [0, 1]"))
    mass_gap >= 0 || throw(ArgumentError("max_admitted_log_mass_gap must be nonnegative (Inf switches it off)"))
    Float64[ratio, divergent_fraction, mass_gap]
end

# Phase codes of one chain. The emitted module exports the same labels.
const CENTERING_PHASES = ("warming", "terminal", "sampling", "completed", "exhausted")

# Status codes (verdict column 1). WarmupHMC's completion statuses, plus the two
# outcomes a lockstep budget adds: `unconverged` (no converged window within
# `max_windows`) and `unfinished` (still running when the quorum was reached).
const CENTERING_STATUSES = ("running", "awaiting_reference", "admitted", "stuck_divergence",
    "stuck_stepsize", "stuck_low_mass", "unconverged", "unfinished")

# The k-th smallest of the eligible values by bisection in log space (values are
# positive step sizes): count(<= lo) < k <= count(<= hi) holds throughout, and
# the answer is the smallest eligible value above `lo`. Linear in the chains.
@traceable function _kth_smallest(values, eligible, k)
    T = eltype(values)
    lo = convert(T, Inf)
    hi = convert(T, -Inf)
    for i in eachindex(values)
        if eligible[i] > 0
            lo = min(lo, log(values[i]))
            hi = max(hi, log(values[i]))
        end
    end
    lo = lo - 1
    for iteration in 1:80
        mid = (lo + hi) / 2
        below = zero(T)
        for i in eachindex(values)
            if eligible[i] > 0
                if log(values[i]) <= mid
                    below = below + 1
                end
            end
        end
        if below >= k
            hi = mid
        else
            lo = mid
        end
    end
    result = convert(T, Inf)
    for i in eachindex(values)
        if eligible[i] > 0
            if log(values[i]) > lo
                result = min(result, values[i])
            end
        end
    end
    result
end

# For every chain, the median of the eligible values of its siblings (NaN when
# it has none). Removing a chain moves each order statistic by at most one
# rank, so three order statistics of the whole set serve every chain.
@traceable function _sibling_medians(values, eligible)
    T = eltype(values)
    total = sum(eligible)
    half = floor(total / 2)
    a = _kth_smallest(values, eligible, half)
    b = _kth_smallest(values, eligible, half + 1)
    c = _kth_smallest(values, eligible, half + 2)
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

# The completion admission of WarmupHMC 0.3.14 (`_admit!`, `_judge_against_siblings!`),
# with every waiting chain judged against the statuses at the start of the pass.
# Summary columns: phase, step size, divergent fraction, log mass, its standard
# error, keeps draws. Verdict columns: status, reference step size, reference log
# mass, its standard error.
@traceable function _admit(summary, verdict, settle, thresholds)
    T = eltype(summary)
    n = size(summary, 1)
    ratio = thresholds[1]
    max_fraction = thresholds[2]
    max_gap = thresholds[3]
    result = copy(verdict)
    # Siblings that may still finish; step-size and mass references.
    running = zeros(T, n)
    step_eligible = zeros(T, n)
    steps = ones(T, n)
    for k in 1:n
        status = verdict[k, 1]
        stuck = zero(T)
        if status >= 3
            if status <= 6
                stuck = one(T)
            end
        end
        if status == 0
            if summary[k, 1] < 4
                running[k] = one(T)
            end
        end
        if summary[k, 6] > 0
            if stuck < 1
                if summary[k, 2] > 0
                    step_eligible[k] = one(T)
                    steps[k] = summary[k, 2]
                end
            end
        end
    end
    medians = _sibling_medians(steps, step_eligible)
    best = convert(T, -Inf)
    best_error = convert(T, NaN)
    best_index = 0
    second = convert(T, -Inf)
    second_error = convert(T, NaN)
    for k in 1:n
        status = verdict[k, 1]
        mass = summary[k, 4]
        if isfinite(mass)
            if (status < 3) | (status > 6)
                if mass > best
                    second = best
                    second_error = best_error
                    best = mass
                    best_error = summary[k, 5]
                    best_index = k
                else
                    if mass > second
                        second = mass
                        second_error = summary[k, 5]
                    end
                end
            end
        end
    end
    total_running = sum(running)
    admitted = 0
    active = false
    for i in 1:n
        status = verdict[i, 1]
        phase = summary[i, 1]
        if phase < 4
            active = true
        end
        if status == 0
            if phase == 5
                status = convert(T, 6)
            end
            if phase == 4
                status = one(T)
                if summary[i, 3] > max_fraction
                    status = convert(T, 3)
                end
            end
            if phase < 4
                if settle
                    status = convert(T, 7)
                end
            end
        end
        if status == 1
            can_wait = (total_running - running[i]) > 0
            if settle
                can_wait = false
            end
            waiting = false
            if isfinite(ratio)
                if isnan(result[i, 2])
                    reference = medians[i]
                    if isnan(reference)
                        waiting = can_wait
                    else
                        result[i, 2] = reference
                        if summary[i, 2] < reference / ratio
                            status = convert(T, 4)
                        end
                    end
                end
            end
            if status == 1
                if !waiting
                    if isfinite(max_gap)
                        if isfinite(summary[i, 4])
                            if isnan(result[i, 3])
                                reference = best
                                reference_error = best_error
                                if best_index == i
                                    reference = second
                                    reference_error = second_error
                                end
                                if isfinite(reference)
                                    result[i, 3] = reference
                                    result[i, 4] = reference_error
                                    gap = reference - summary[i, 4]
                                    combined = sqrt(summary[i, 5]^2 + reference_error^2)
                                    if gap > max_gap
                                        if gap > 4 * combined
                                            status = convert(T, 5)
                                        end
                                    end
                                else
                                    waiting = can_wait
                                end
                            end
                        end
                    end
                end
            end
            if status == 1
                if !waiting
                    status = convert(T, 2)
                end
            end
        end
        result[i, 1] = status
        if status == 2
            admitted = admitted + 1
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
