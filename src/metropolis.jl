@kernel density_point(position, control, density) = begin
    logdensity = density(position, control)
end

# A proposal returns y and log q(x | y) - log q(y | x).
@kernel random_walk(x, noise, scale, control) = begin
    y = x .+ scale .* noise
    log_hastings = zero(scale)
end
@kernel everywhere(x, control) = begin
    supported = true
end

@kernel metropolis!(x; noise, scale, uniform, propose, in_support) = begin
    y = copy(x)
    y.position, log_hastings = propose(x.position, noise, scale, x.control)
    accepted, log_acceptance = false, oftype(scale, -Inf)
    if in_support(y.position, y.control)
        log_ratio = y.logdensity - x.logdensity + log_hastings
        log_acceptance = ifelse(isnan(log_ratio), oftype(log_ratio, -Inf), min(zero(log_ratio), log_ratio))
        accepted = log(uniform) < log_acceptance
    end
    accepted && copy!(x, y)
    return accepted, log_acceptance
end

"""
    metropolis_hastings(logdensity; position, noise, uniform, scale=1, control=(),
                        proposal=nothing, in_support=nothing, cached_logdensity=nothing)

Construct a random-walk Metropolis step. Omit both variates to draw fresh
standard-normal noise and an independent uniform for each Julia step.
Supply both to replay a step, or pass an RNG to `transition!(prepared, rng)`.
A general `proposal(position, noise, scale,
control)` returns the proposed position and `log q(old | new) - log q(new | old)`.
The optional `in_support(candidate, control)` guards evaluation of the proposed
density. A supplied initial log density is reusable on rejection.
For JAX batches with a partial target, `jax.lax.map` over the single-chain
transition preserves the support guard for each lane.

Functions take ordinary Julia values. Bind the JAX counterparts by the names
`logdensity`, `proposal` and `in_support` when emitting a Julia callable.
Existing `PureKernel` and `BlackBoxKernel` values keep their own bindings.
"""
function metropolis_hastings(logdensity; position::AbstractVector{T}, noise=nothing, uniform=nothing,
        scale=one(eltype(position)), control=(), proposal=nothing, in_support=nothing,
        cached_logdensity=nothing) where {T<:Union{Float32,Float64}}
    draws, random_inputs = _initial_variates(position, :noise, noise, uniform)
    step = T(scale)
    isfinite(step) && step >= 0 || throw(ArgumentError("proposal scale must be finite and nonnegative"))
    q = Vector{T}(position)
    entry = (; position=q, draws..., scale=step, control)
    isnothing(cached_logdensity) || (entry = (; entry..., logdensity=T(cached_logdensity)))
    bindings = (; density=_sampler_binding(:logdensity, logdensity),
        propose=_sampler_binding(:proposal, something(proposal, random_walk)),
        in_support=_sampler_binding(:in_support, something(in_support, everywhere)))
    outputs = (:position, :logdensity, :accepted, :log_acceptance)
    _standard_transition(density_point, metropolis!, entry, outputs;
        hints=(; logdensity=zero(T), propose=(q, zero(T))), bindings, random_inputs)
end
