# Updates that draw their own random numbers.
#
# The package's HMC and Metropolis steps have their draws as the defaults of
# the arguments a caller may supply (`src/hamiltonian.jl`, `src/metropolis.jl`).
# This file shows the other places a draw can stand: in the body, in a loop and
# in a branch. It also shows a draw named by its purpose and position, a drawn
# index, and a chain that gives each transition a stream of its own.
module RandomDraws

using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel, euclidean_phasepoint, leapfrog!
using ReactiveKernelMethods: _from_usable_point, _proposal_log_acceptance
using ReactiveKernels: random_fold, random_uniform, random_bool

# ---- Draws in the body ---------------------------------------------------
#
# The HMC step with each draw where it is used. A caller repeats a step by
# passing the same stream; it cannot supply the momentum itself. When a proposal
# is taken, and which start a chain would never leave, the package's samplers say
# in one place (`src/acceptance.jl`), and this step asks it there.

@kernel hmc_in_body!(z; rng, step_size, n_steps) = begin
    z.momentum = randn(rng, length(z.position)) ./ sqrt.(z.inverse_mass)
    z0 = copy(z)
    finite_gradient = all(isfinite.(z0.gradient))
    energy0 = _from_usable_point(z0.energy, z0.logdensity, finite_gradient)
    for _ in 1:n_steps
        leapfrog!(z; step_size)
    end
    energy_error = z.energy - energy0
    log_acceptance = _proposal_log_acceptance(-energy_error, z.logdensity)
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

# ---- Draws by purpose and position ----------------------------------------
#
# A draw that must not move when another draw is skipped or added names its
# place: a stream of its own for a purpose and an index, and a position in it.
# "Leaf choice, doubling 3, leaf 5" is draw 5 of the stream (2, 3), where 2 is
# the number this update gives the purpose "leaf choice". These are
# ReactiveKernels' functions on the stream's key, written as ordinary calls;
# the stream's counter plays no part.

@kernel tree_draws!(s; rng, doubling, leaf) = begin
    directions = random_fold(rng.key, 1)                        # purpose 1: the direction of each doubling
    choices = random_fold(random_fold(rng.key, 2), doubling)    # purpose 2: the leaf choices of this doubling
    forward = random_bool(directions, doubling)
    uniform = random_uniform(choices, leaf)
    s.x = s.value + uniform
    return forward, uniform
end

# ---- A drawn index --------------------------------------------------------
#
# Reservoir sampling: item number `seen` of a sequence takes the place of a
# kept one with probability length(kept) / seen. The index that is drawn
# chooses the entry that is written.

@kernel reservoir(kept) = begin
    total = sum(kept)
end

@kernel keep!(s; rng, item, seen) = begin
    slot = rand(rng, 1:seen)
    if slot <= length(s.kept)
        s.kept[slot] = item
    end
    return slot
end

# ---- A chain ----------------------------------------------------------------

"""
    hmc_chain(value_and_gradient, position, seed, n; step_size, n_steps, options...)

The position after `n` HMC transitions that draw inside the method. Transition
`t` of the chain `seed` has the stream `random_stream(seed, t, 0)`, so the chain
is the same whatever calls it is split into and wherever it stands in a batch.
"""
function hmc_chain(value_and_gradient, position, seed, n; options...)
    step = hamiltonian_monte_carlo(value_and_gradient; position, options..., rng=random_stream(seed, 1, 0))
    prepared = prepare_julia(step)
    out = transition!(prepared)
    for t in 2:n
        out = transition!(prepared; position=out.position, rng=random_stream(seed, t, 0))
    end
    copy(out.position)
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
