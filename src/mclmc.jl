# Microcanonical Langevin Monte Carlo (MCLMC) and its tuning.
#
# The chain is a position x and a unit direction u in d dimensions. It moves at
# unit speed, and the gradient of the log density turns its direction:
#
#     dx/dt = u,    du/dt = (I - u u') ∇log p(x) / (d - 1),
#
# with a noise on the direction that keeps it a unit vector. The position's
# stationary law is the target p, for every strength of the noise (Robnik and
# Seljak 2023, arXiv:2303.18221, eq. 1 and 11, theorems 1 to 3). A step
# integrates the two deterministic parts in turn, as a symmetric splitting
# (splitting.jl), and nothing accepts or rejects it: the step size is the one
# source of bias.
#
# The energy that the exact flow conserves is
#
#     E = (d - 1) log w - log p(x),
#
# where w is the weight that the direction's equation carries along (Robnik,
# De Luca, Silverstein and Seljak 2023, arXiv:2212.08549, eq. 8 and 16; that
# paper writes d where the later one has d - 1). Only its change over a step is
# read, so the phase point holds `kinetic`, the change of (d - 1) log w since
# the step began.
#
# With a diagonal `scale` s the flow runs in the coordinates y = x ./ s, in
# which the gradient is s .* ∇log p(x).

@kernel microcanonical_phasepoint(position, direction, kinetic, scale, control, target) = begin
    logdensity, gradient = target(position, control)
    energy = kinetic - logdensity
end

# The drift: the position moves along the direction for the time `step_size`.
@kernel microcanonical_drift!(z; step_size) = begin
    z.position = z.position .+ step_size .* z.scale .* z.direction
end

# The kick: the direction turns towards the gradient for the time `step_size`,
# on the sphere. With e the unit vector along the gradient, c = e'u and
# δ = step_size |gradient| / (d - 1), the flow of du/dt = (I - u u') ∇log p / (d - 1)
# is (arXiv:2212.08549, eq. 16)
#
#     u  <-  (u + (sinh δ + c (cosh δ - 1)) e) / (cosh δ + c sinh δ),
#
# a unit vector again, and (d - 1) log w grows by (d - 1) log(cosh δ + c sinh δ).
# Both are written below with every term multiplied by 2 exp(-δ), so that a
# large δ gives no overflow and a small one loses no digits:
# `near` is 1 - exp(-δ) and `far` is 1 - exp(-2δ).
# A step backwards in time turns the direction away from the gradient: it is
# the same flow for the time -step_size towards -e. Where the gradient is zero
# the direction stays.
@kernel microcanonical_kick!(z; step_size) = begin
    force = z.scale .* z.gradient
    strength = sqrt(dot(force, force))
    freedom = length(z.position) - 1
    turn = abs(step_size) * strength / freedom
    toward = ifelse(strength > 0, sign(step_size) / strength, zero(strength)) .* force
    cosine = dot(toward, z.direction)
    near = -expm1(-turn)
    far = -expm1(-2 * turn)
    z.direction = (2 * (1 - near) .* z.direction .+ (far + cosine * near * near) .* toward) ./ (2 - far * (1 - cosine))
    z.kinetic += freedom * (turn + log1p(-far * (1 - cosine) / 2))
end

# The partial refresh of the direction for the time `duration`: the direction
# takes a normal noise and is made a unit vector again,
#
#     u  <-  (u + ν noise) / |u + ν noise|,    ν = sqrt((exp(2 duration / L) - 1) / d),
#
# with L the `decoherence_length`: after the time t the direction remembers
# its start by the factor exp(-t / L) (arXiv:2212.08549, eq. 27 to 30). The
# vector below is u + ν noise times exp(-duration / L), which is the same
# direction and stays finite for every L: an infinite L leaves the direction
# as it is, and a vanishing L replaces it by the noise's direction.
@kernel partial_refresh!(z; duration, decoherence_length, noise) = begin
    rate = duration / decoherence_length
    turned = exp(-rate) .* z.direction .+ sqrt(-expm1(-2 * rate) / length(z.position)) .* noise
    z.direction = turned ./ sqrt(dot(turned, turned))
end

# One MCLMC step: half a refresh, a step of the splitting, half a refresh
# (Robnik, Cohn-Gordon and Seljak, arXiv:2412.08876, eq. 5; arXiv:2212.08549
# refreshes once, after the step, which gives the direction the same memory
# exp(-step_size / L) a step). It returns the energy error of the splitting's
# step, which the refreshes do not change.
#
# No accept step follows. One case is refused all the same: where the energy
# error is not finite (the target is not finite at the new position, or a
# number overflowed), the position stays where it was, and the second half of
# the refresh still turns the direction. The papers say nothing of this case.
@kernel mclmc!(z; rng = nothing, step_size, decoherence_length, kicks, drifts,
        noise_before = randn(rng, length(z.position)), noise_after = randn(rng, length(z.position))) = begin
    partial_refresh!(z; duration = step_size / 2, decoherence_length, noise = noise_before)
    z.kinetic = zero(step_size)
    z0 = copy(z)
    symmetric_splitting!(z; kick! = microcanonical_kick!, drift! = microcanonical_drift!, step_size, kicks, drifts)
    energy_error = z.energy - z0.energy
    isfinite(energy_error) || copy!(z, z0)
    partial_refresh!(z; duration = step_size / 2, decoherence_length, noise = noise_after)
    return energy_error
end

# ---- The methods ---------------------------------------------------------

# What both methods take of a chain: a position of at least two `Float64`
# coordinates, a scale, a stream, a step size and a decoherence length.
function _mclmc_chain(position, scale, rng, step_size, decoherence_length)
    position isa AbstractVector{Float64} || throw(ArgumentError(
        "MCLMC draws from a stream, which gives 64-bit numbers: the position is a vector of Float64, got $(typeof(position))"))
    d = length(position)
    d >= 2 || throw(ArgumentError("MCLMC needs a position of at least two coordinates: its direction lies on a sphere, got $d"))
    rng isa NamedTuple{(:key, :counter),Tuple{Int64,Int64}} || throw(ArgumentError("`rng` is a stream made with " *
        "`random_stream(key)`; a Julia generator goes to `transition!(prepared, rng)`"))
    scale isa AbstractVector && length(scale) == d || throw(DimensionMismatch("scale must be a vector matching position"))
    all(s -> isfinite(s) && s > 0, scale) || throw(ArgumentError("scale must be finite and positive"))
    isfinite(step_size) && step_size > 0 || throw(ArgumentError("step_size must be finite and positive"))
    decoherence_length > 0 || throw(ArgumentError("decoherence_length must be positive; `Inf` switches the refresh off"))
    (; position=Vector{Float64}(position), scale=Vector{Float64}(scale), rng,
        step_size=Float64(step_size), decoherence_length=Float64(decoherence_length))
end

"""
    mclmc_method(; value_and_gradient, position, direction, rng, step_size, decoherence_length,
                 scale=ones(length(position)), splitting=:minimal_norm, control=(), cached=nothing)

One step of microcanonical Langevin Monte Carlo (MCLMC) as a
[`SamplerTransition`](@ref): the chain is a `position` and a unit `direction`,
it moves at unit speed along the direction while the gradient of the log
density turns the direction, and a noise on the direction makes it forget
where it came from over the `decoherence_length`.

**The chain is biased by its step size.** No accept step follows a step, so
the positions follow a law that differs from the target, by more the larger
`step_size` is. What measures the step size against a target is the variance
of the energy error of a step, divided by the dimension, which
[`mclmc_tuning_method`](@ref) brings to a number you choose; see there for
what that number buys. A chain that needs the target's law exactly needs
another step: `hamiltonian_monte_carlo`, or NUTS (`reactive_nuts_method`).

A step is half a refresh of the direction, one step of the `splitting`
(a row of [`SYMMETRIC_SPLITTINGS`](@ref) by name, or a row of your own) and
the other half of the refresh. It costs as many gradients as the row has
drifts, two for `:minimal_norm`, and the same work every time: there is no
tree and no loop that ends on the data, so chains stepped side by side stay in
step.

- `value_and_gradient(position, control)` returns the log density and its
  gradient, as for `hamiltonian_monte_carlo`.
- `direction` is the chain's direction: the one the last step or the tuning
  returned, or any vector that is not zero for a first step (the step makes it
  a unit vector).
- `rng` is a stream, `random_stream(key)`. The step draws two normal vectors
  from it inside its method, so every target computes them from the same key.
  Pass each step its own stream, `transition!(prepared; rng=random_stream(seed, t, 0))`,
  or a Julia generator, `transition!(prepared, generator)`.
- `scale` is a diagonal preconditioner: the step runs in the coordinates
  `position ./ scale`, and `step_size` and `decoherence_length` are lengths
  there. `decoherence_length = Inf` switches the refresh off, which leaves the
  deterministic flow.
- `cached = (logdensity, gradient)` saves the target's evaluation at the
  start.

The outputs are `position`, `direction`, `logdensity`, `gradient`,
`energy_error` and `rng`, the stream after the draws. `energy_error` is the
change of the energy that the exact flow conserves, over the splitting's step.
Where it is not finite, the step is not taken: the position stays, and the
direction is still refreshed.

The weights of the splitting are the inputs `kicks` and `drifts`, so a
prepared step takes another scheme of as many stages at a call. The position
is `Float64`, as a stream draws 64-bit numbers, and has at least two
coordinates.

The step is Robnik and Seljak's (arXiv:2303.18221), in the discrete form of
Robnik, De Luca, Silverstein and Seljak (arXiv:2212.08549, eq. 15 and 16) with
the refresh in two halves around the step (Robnik, Cohn-Gordon and Seljak,
arXiv:2412.08876, eq. 5).
"""
function mclmc_method(; value_and_gradient, position, direction, rng, step_size, decoherence_length,
        scale=ones(length(position)), splitting=:minimal_norm, control=(), cached=nothing)
    chain = _mclmc_chain(position, scale, rng, step_size, decoherence_length)
    q = chain.position
    direction isa AbstractVector && length(direction) == length(q) ||
        throw(DimensionMismatch("direction must be a vector matching position"))
    all(isfinite, direction) && any(!iszero, direction) ||
        throw(ArgumentError("direction must be finite and not zero"))
    row = _splitting_row(Float64, splitting)
    entry = (; position=q, direction=Vector{Float64}(direction), chain.scale, control, chain.rng,
        chain.step_size, chain.decoherence_length, row.kicks, row.drifts, _target_cache(q, cached)...)
    outputs = (:position, :direction, :logdensity, :gradient, :energy_error, :rng)
    step = compile_state_transition(microcanonical_phasepoint, mclmc!, entry; outputs,
        bindings=(; target=_sampler_binding(:value_and_gradient, value_and_gradient)),
        hints=(; logdensity=0.0, gradient=q))
    draws_from(step, :rng)
end
