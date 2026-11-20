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
    auto = isnothing(noise)
    auto == isnothing(uniform) || throw(ArgumentError("supply noise and uniform together"))
    noise = auto ? zeros(T,length(position)) : Vector{T}(noise)
    uniform = auto ? zero(T) : _sampler_uniform(T(uniform))
    length(noise) == length(position) || throw(DimensionMismatch("random walk noise must match position"))
    step = T(scale)
    isfinite(step) && step >= 0 || throw(ArgumentError("proposal scale must be finite and nonnegative"))
    q = Vector{T}(position)
    z = zero(T)
    entry = (; position=q, noise, uniform, scale=step, control)
    isnothing(cached_logdensity) || (entry = (; entry..., logdensity=T(cached_logdensity)))
    # Only foreign call results need shape contracts.
    hints = (; logdensity=z, proposed_logdensity=z)
    isnothing(proposal) || (hints = (; hints..., candidate=q, log_hastings=z))
    isnothing(in_support) || (hints = (; hints..., supported=false))
    ctx = MethodSource(; inputs=entry, hints)
    k = (; density=_sampler_binding(:logdensity,logdensity),
        proposal=isnothing(proposal) ? nothing : _sampler_binding(:proposal,proposal),
        support=isnothing(in_support) ? nothing : _sampler_binding(:in_support,in_support))
    random_walk, guarded = isnothing(proposal), !isnothing(in_support)
    body = @steps ctx begin
        @derived logdensity = k.density(position, control)
        if $random_walk
            candidate = position .+ scale .* noise
            log_hastings = zero(scale)
        else
            candidate, log_hastings = k.proposal(position, noise, scale, control)
        end
        if $guarded
            supported = k.support(candidate, control)
        else
            supported = true
        end
        accepted = false
        log_acceptance = oftype(scale, -Inf)
        if supported
            proposed_logdensity = k.density(candidate, control)
            log_ratio = proposed_logdensity - logdensity + log_hastings
            log_acceptance = ifelse(isnan(log_ratio), oftype(log_ratio, -Inf), min(zero(log_ratio), log_ratio))
            accepted = log(uniform) < log_acceptance
            if accepted
                position, logdensity = candidate, proposed_logdensity
            end
        end
    end
    draw(rng, entry) = (; noise=randn(rng, T, length(entry.position)), uniform=rand(rng,T))
    _sampler_transition(MethodSpec(method_graph(ctx), body), method_prototypes(ctx), keys(entry),
        (:position, :logdensity, :accepted, :log_acceptance); draw, validate=_standard_sampler_inputs, random_inputs=auto ? (:noise,:uniform) : ())
end
