# PROTOTYPE (design decision pending): samplers that draw their own random numbers.
#
# The two standard methods of `src/hamiltonian.jl` and `src/metropolis.jl`, with
# the draws written where a paper writes them. The phase points, the leapfrog
# step and the proposal are the package's own, so a step computes what the
# shipped constructors compute from the same draws.
module RandomDraws

using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel, euclidean_phasepoint, leapfrog!, density_point, random_walk, everywhere,
    random_stream, draws_from

# ---- Draws as the defaults of arguments ----------------------------------
#
# A value that a caller may supply is an argument, and its draw is the default.
# Julia evaluates defaults in order when the caller omits them, so an omitted
# `momentum` takes d normals and an omitted `uniform` the next number. A caller
# that passes both gets the same step again and needs no generator, which is
# why `rng` may be left out.

# p ~ N(0, M), n_steps leapfrog steps, and a Metropolis test of the end point.
@kernel hmc!(z; rng = nothing, step_size, n_steps,
        momentum = randn(rng, length(z.position)) ./ sqrt.(z.inverse_mass),
        uniform = rand(rng)) = begin
    z.momentum = momentum
    z0 = copy(z)
    for _ in 1:n_steps
        leapfrog!(z; step_size)
    end
    energy_error = z.energy - z0.energy
    log_acceptance = ifelse(isfinite(energy_error), min(zero(energy_error), -energy_error), oftype(energy_error, -Inf))
    accepted = log(uniform) < log_acceptance
    accepted || copy!(z, z0)
    return accepted, log_acceptance, energy_error
end

# y = x + scale * noise with noise ~ N(0, I), and a Metropolis-Hastings test.
@kernel metropolis!(x; rng = nothing, scale, propose, in_support,
        noise = randn(rng, length(x.position)), uniform = rand(rng)) = begin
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

# ---- Draws in the body ---------------------------------------------------
#
# The same HMC step with each draw where it is used. A caller repeats a step by
# passing the same generator; it cannot supply the momentum itself.

@kernel hmc_in_body!(z; rng, step_size, n_steps) = begin
    z.momentum = randn(rng, length(z.position)) ./ sqrt.(z.inverse_mass)
    z0 = copy(z)
    for _ in 1:n_steps
        leapfrog!(z; step_size)
    end
    energy_error = z.energy - z0.energy
    log_acceptance = ifelse(isfinite(energy_error), min(zero(energy_error), -energy_error), oftype(energy_error, -Inf))
    accepted = log(rand(rng)) < log_acceptance
    accepted || copy!(z, z0)
    return accepted, log_acceptance, energy_error
end

# ---- Draws in loops and branches -----------------------------------------
#
# A draw inside a loop or a branch advances the generator only when it runs.
# `truncated_normal!` draws until a value lies in [low, high]; `coin_walk!`
# moves each coordinate up or down by a fair coin and takes a step size from an
# exponential draw only when the first coin is heads.

@kernel number(x) = begin
    value = x
end

@kernel truncated_normal!(s; rng, low, high, limit) = begin
    tries = 0
    candidate = s.value
    while tries < limit
        tries += 1
        candidate = randn(rng)
        inside = (low <= candidate) & (candidate <= high)
        inside && break
    end
    s.x = candidate
    return tries
end

@kernel coin_walk!(s; rng, n_moves) = begin
    scale = one(s.value)
    if rand(rng, Bool)
        scale = randexp(rng)
    end
    for _ in 1:n_moves
        s.x = s.value + ifelse(rand(rng, Bool), scale, -scale)
    end
    return scale
end

# ---- Transitions ---------------------------------------------------------

const HMC_OUTPUTS = (:position, :logdensity, :gradient, :accepted, :log_acceptance, :energy_error)
const METROPOLIS_OUTPUTS = (:position, :logdensity, :accepted, :log_acceptance)

# `rng` is a stream `random_stream(key)`: an entry input of the step, like the
# step size. Without one, the caller supplies the values the draws would give.
const named = ReactiveKernelMethods._sampler_binding
stream_entry(rng) = isnothing(rng) ? (;) : (; rng)
keyed(transition, rng) = isnothing(rng) ? transition : draws_from(transition, :rng)

"""
    hmc(value_and_gradient; position, rng, step_size, n_steps, inverse_mass, method=hmc!, advanced=false, supplied...)

A fixed-length HMC transition with a diagonal inverse mass that draws inside
the method from the stream `rng = random_stream(key)`. Supply `momentum` and
`uniform` instead to compile the step that takes them from its caller.
`advanced=true` also returns the stream after the step's draws.
"""
function hmc(value_and_gradient; position::Vector{Float64}, rng=nothing, step_size, n_steps::Integer,
        inverse_mass=ones(length(position)), control=(), method=hmc!, advanced=false, supplied...)
    entry = (; position, stream_entry(rng)..., supplied..., step_size=Float64(step_size), n_steps=Int(n_steps),
        inverse_mass, control)
    outputs = advanced ? (HMC_OUTPUTS..., :rng) : HMC_OUTPUTS
    # The bindings carry the names the shipped constructor gives them.
    target = named(:value_and_gradient, value_and_gradient)
    kinetic_velocity = named(:velocity, ReactiveKernelMethods._nuts_diagonal_velocity)
    transition = compile_state_transition(euclidean_phasepoint, method, entry; outputs,
        bindings=(; target, kinetic_velocity),
        hints=(; logdensity=0.0, gradient=position, velocity=position), cache_mode=:static)
    keyed(transition, rng)
end

"""
    metropolis(logdensity; position, rng, scale, advanced=false, supplied...)

A random-walk Metropolis transition that draws inside the method from `rng`.
Supply `noise` and `uniform` instead to compile the step that takes them from
its caller.
"""
function metropolis(logdensity; position::Vector{Float64}, rng=nothing, scale, control=(), advanced=false, supplied...)
    entry = (; position, stream_entry(rng)..., supplied..., scale=Float64(scale), control)
    outputs = advanced ? (METROPOLIS_OUTPUTS..., :rng) : METROPOLIS_OUTPUTS
    transition = compile_state_transition(density_point, metropolis!, entry; outputs,
        bindings=(; density=named(:logdensity, logdensity), propose=named(:proposal, random_walk),
            in_support=named(:in_support, everywhere)),
        hints=(; logdensity=0.0, propose=(position, 0.0)), cache_mode=:static)
    keyed(transition, rng)
end

end
