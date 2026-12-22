# Updates that draw their own random numbers.
#
# The package's HMC and Metropolis steps have their draws as the defaults of
# the arguments a caller may supply (`src/hamiltonian.jl`, `src/metropolis.jl`).
# This file shows the other places a draw can stand: in the body, in a loop and
# in a branch.
module RandomDraws

using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel, euclidean_phasepoint, leapfrog!

# ---- Draws in the body ---------------------------------------------------
#
# The HMC step with each draw where it is used. A caller repeats a step by
# passing the same stream; it cannot supply the momentum itself.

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
# A draw inside a loop or a branch advances the stream only when it runs.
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

# ---- A transition -------------------------------------------------------

const HMC_OUTPUTS = (:position, :logdensity, :gradient, :accepted, :log_acceptance, :energy_error, :rng)

"""
    hmc_in_body(value_and_gradient; position, rng, step_size, n_steps, inverse_mass=ones(...))

The fixed-length HMC transition of `hmc_in_body!`, with a diagonal inverse
mass. `rng` is a stream `random_stream(key)`: an entry input of the step, like
the step size. `transition!(prepared, generator)` gives each step one key from
a Julia generator.
"""
function hmc_in_body(value_and_gradient; position::Vector{Float64}, rng, step_size, n_steps::Integer,
        inverse_mass=ones(length(position)), control=())
    entry = (; position, rng, step_size=Float64(step_size), n_steps=Int(n_steps), inverse_mass, control)
    # The bindings carry the names the package's constructor gives them.
    named = ReactiveKernelMethods._sampler_binding
    transition = compile_state_transition(euclidean_phasepoint, hmc_in_body!, entry; outputs=HMC_OUTPUTS,
        bindings=(; target=named(:value_and_gradient, value_and_gradient),
            kinetic_velocity=named(:velocity, ReactiveKernelMethods._nuts_diagonal_velocity)),
        hints=(; logdensity=0.0, gradient=position, velocity=position), cache_mode=:static)
    draws_from(transition, :rng)
end

end
