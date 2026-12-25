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

# y = propose(x, noise) with noise ~ N(0, I), and a Metropolis-Hastings test. A caller
# that supplies `noise` and `uniform` repeats a step and needs no stream `rng`.
@kernel metropolis!(x; rng = nothing, scale, propose, in_support,
        noise = randn(rng, length(x.position)), uniform = rand(rng)) = begin
    start = _from_usable_start(x.logdensity, x.logdensity)
    y = copy(x)
    y.position, log_hastings = propose(x.position, noise, scale, x.control)
    accepted, log_acceptance = false, oftype(scale, -Inf)
    if in_support(y.position, y.control)
        log_ratio = y.logdensity - start + log_hastings
        log_acceptance = _proposal_log_acceptance(log_ratio, y.logdensity)
        accepted = log(uniform) < log_acceptance
    end
    accepted && copy!(x, y)
    return accepted, log_acceptance
end

"""
    metropolis_hastings(logdensity; position, noise, uniform, rng, scale=1, control=(),
                        proposal=nothing, in_support=nothing, cached_logdensity=nothing)

Construct a random-walk Metropolis step. Omit both variates to draw fresh
standard-normal noise and an independent uniform for each Julia step.
Supply both to replay a step, or pass an RNG to `transition!(prepared, rng)`.
With a stream, `rng = random_stream(key)`, the step draws both inside its
method, and every target computes the draws from the same key by the same
definition ([`random_stream`](@ref) says how far they agree). The result then
also holds `rng`, the stream after the step's draws. A `Float32` position
takes the stream's normal numbers rounded to `Float32`.
A general `proposal(position, noise, scale,
control)` returns the proposed position and `log q(old | new) - log q(new | old)`.
The optional `in_support(candidate, control)` guards evaluation of the proposed
density. A supplied initial log density is reusable on rejection.

A proposal whose log density is NaN or `Inf` is refused, and so is a start
there, with an `ArgumentError`: the chain would never leave it. A start at
`-Inf` is left with the first proposal whose log density is finite.

For JAX batches with a partial target, `jax.lax.map` over the single-chain
transition preserves the support guard for each lane.

Functions take ordinary Julia values. Bind the JAX counterparts by the names
`logdensity`, `proposal` and `in_support` when emitting a Julia callable.
Existing `PureKernel` and `BlackBoxKernel` values keep their own bindings.
"""
Base.@nospecializeinfer function metropolis_hastings(@nospecialize(logdensity);
        position::AbstractVector{T}, noise=nothing, uniform=nothing, rng=nothing,
        scale=one(eltype(position)), control=(), @nospecialize(proposal=nothing), @nospecialize(in_support=nothing),
        cached_logdensity=nothing) where {T<:Union{Float32,Float64}}
    inside = !isnothing(rng)
    draws, random_inputs = inside ? _stream_variates(position, rng, :noise, noise, uniform) :
        _initial_variates(position, :noise, noise, uniform)
    step = T(scale)
    isfinite(step) && step >= 0 || throw(ArgumentError("proposal scale must be finite and nonnegative"))
    q = Vector{T}(position)
    entry = (; position=q, draws..., scale=step, control)
    if !isnothing(cached_logdensity)
        entry = (; entry..., logdensity=T(cached_logdensity))
        _check_start("`cached_logdensity`", entry.logdensity)
    end
    bindings = (; density=_sampler_binding(:logdensity, logdensity),
        propose=_sampler_binding(:proposal, something(proposal, random_walk)),
        in_support=_sampler_binding(:in_support, something(in_support, everywhere)))
    outputs = (:position, :logdensity, :accepted, :log_acceptance)
    # A step that draws inside also returns its stream after the draws.
    inside && (outputs = (outputs..., :rng))
    _standard_transition(density_point, metropolis!, entry, outputs, bindings, nothing;
        hints=(; logdensity=zero(T), propose=(q, zero(T))), random_inputs,
        draw=inside ? _stream_key : _noise_draw(T))
end
