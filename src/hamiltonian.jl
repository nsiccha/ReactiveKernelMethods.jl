# The metric that a caller gives: the variances of a diagonal one, or a square matrix. A matrix that is not symmetric has a
# refusal of its own, since `L * L'` can differ from its transpose by rounding and is then no less positive definite. It
# is refused all the same: which of the two halves counts is the caller's choice.
function _check_inverse_mass(mass)
    finite = all(isfinite, mass)
    if finite && mass isa AbstractMatrix && !LinearAlgebra.issymmetric(mass)
        i, j = Tuple(findfirst(at -> mass[at] != mass[at[2], at[1]], CartesianIndices(mass)))
        throw(ArgumentError("inverse_mass must be symmetric, and here inverse_mass[$i, $j] is $(mass[i, j]) and " *
            "inverse_mass[$j, $i] is $(mass[j, i]). A product such as `L * L'` can differ so by rounding. Give " *
            "`Symmetric(M)`, which takes the upper half of `M`, or `Symmetric(M, :L)`, which takes the lower one"))
    end
    finite && (mass isa AbstractVector ? all(>(0), mass) : LinearAlgebra.isposdef(mass)) ||
        throw(ArgumentError("inverse_mass must be positive definite"))
    nothing
end

# A point z = (q, p) of H(q, p) = p' M⁻¹ p / 2 - logdensity(q).
@kernel euclidean_phasepoint(position, momentum, inverse_mass, control, target, kinetic_velocity) = begin
    logdensity, gradient = target(position, control)
    velocity = kinetic_velocity(inverse_mass, momentum)
    energy = dot(momentum, velocity) / 2 - logdensity
end
# The same point where the target reads the data of its model. They are an input of the method, as the metric and the
# control are, so no copy of a point holds them.
@kernel _data_phasepoint(position, momentum, inverse_mass, control, target, kinetic_velocity, data) = begin
    logdensity, gradient = target(position, control, data)
    velocity = kinetic_velocity(inverse_mass, momentum)
    energy = dot(momentum, velocity) / 2 - logdensity
end

# p ~ N(0, M), n_steps leapfrog steps, and a Metropolis test of the end point.
# `kinetic_momentum(M⁻¹, ξ)` is M^½ ξ for standard normal numbers ξ. A caller that
# supplies `momentum` and `uniform` repeats a step and needs neither `rng` nor
# `kinetic_momentum`.
@kernel hmc!(z; rng = nothing, kinetic_momentum = nothing, step_size, n_steps,
        momentum = kinetic_momentum(z.inverse_mass, randn(rng, length(z.position))),
        uniform = rand(rng)) = begin
    z.momentum = momentum
    z0 = copy(z)
    finite_gradient = all(isfinite.(z0.gradient))
    energy0 = _from_usable_point(z0.energy, z0.logdensity, finite_gradient)
    for _ in 1:n_steps
        leapfrog!(z; step_size)
    end
    energy_error = z.energy - energy0
    log_acceptance = _proposal_log_acceptance(-energy_error, z.logdensity)
    accepted = log(uniform) < log_acceptance
    accepted || copy!(z, z0)
    return accepted, log_acceptance, energy_error
end

# The momentum p ~ N(0, inverse_mass^-1) and the uniform of the acceptance test.
# This stands outside the constructor: a function in there that assigns
# `momentum` would assign the constructor's argument of that name, which all
# chains of the sampler share.
_momentum_draw(::Type{T}) where T = function (rng, entry)
    standard_normal = randn(rng, T, length(entry.position))
    A = entry.inverse_mass
    momentum = A isa AbstractVector ? standard_normal ./ sqrt.(A) :
        LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A)).U \ standard_normal
    (; momentum, uniform=rand(rng, T))
end

"""
    hamiltonian_monte_carlo(; logdensity, ad_backend, position, step_size, n_steps, ...)
    hamiltonian_monte_carlo(value_and_gradient; position, momentum, uniform, rng,
                            step_size, n_steps, inverse_mass=ones(...), control=(),
                            cached=nothing)

Construct a fixed-length Euclidean HMC transition. Julia draws a new momentum
from the normal distribution with covariance `inv(inverse_mass)` and an
independent acceptance uniform per step, or both draws can be supplied for
replay. Pass an RNG to `transition!(prepared, rng)` for a seeded chain.

With a stream, `rng = random_stream(key)`, the step draws both inside its
method, and every target computes the draws from the same key by the same
definition ([`random_stream`](@ref) says how far they agree). Pass each
transition its own stream,
`transition!(prepared; rng=random_stream(seed, t, 0))`, or a Julia generator,
`transition!(prepared, rng)`, which gives each step one key. The result then
also holds `rng`, the stream after the step's draws. With a matrix as inverse
mass the step factors it for each draw, as the draw at
`transition!(prepared, rng)` does. A `Float32` position takes the stream's
normal numbers rounded to `Float32`.

The inverse mass can be a diagonal
vector or a symmetric positive-definite matrix. `cached=(logdensity, gradient)`
saves the initial target evaluation. A rejected transition returns the
original position, density and gradient together.

To supply the model alone, omit the positional argument. Give `logdensity`
a kernel with one scalar result and `ad_backend` the backend that
differentiates it in the position, as for [`reactive_nuts_method`](@ref).
Pass the data as `control` for a kernel of the position and the data.
Leave `control=()` for a kernel of the position alone.

The joint callable accepts `(position, control)` and returns the log density
and its gradient. It writes neither argument. It may fill and return the same
gradient array at every call, as a kernel made by `prepare_nonallocating` does:
the step keeps its own copy of what it saves, under `run!` and under
`transition!`. The `gradient` that a call or `cached` gives may be that array
too. Use `module.bind(value_and_gradient=...)` to supply its
JAX implementation when constructing the method with a plain Julia callable.
The energy error is the proposed Hamiltonian minus the initial Hamiltonian.

A proposal whose log density is NaN or `Inf` is refused, and so is a start
there, with an `ArgumentError`: the chain would never leave it. The same holds
for a start with a gradient that is not finite. A start at `-Inf` is left with
the first trajectory that ends at a finite log density. Its energy error is
`-Inf`.
"""
Base.@nospecializeinfer function hamiltonian_monte_carlo(@nospecialize(value_and_gradient=nothing);
        @nospecialize(logdensity=nothing), @nospecialize(ad_backend=nothing),
        position::AbstractVector{T}, momentum=nothing,
        uniform=nothing, rng=nothing, step_size, n_steps::Integer,
        inverse_mass=ones(eltype(position),length(position)), control=(),
        cached=nothing) where {T<:Union{Float32,Float64}}
    joint = _method_target("hamiltonian_monte_carlo", value_and_gradient, logdensity, ad_backend, T, typeof(control))
    inside = !isnothing(rng)
    draws, random_inputs = inside ? _stream_variates(position, rng, :momentum, momentum, uniform) :
        _initial_variates(position, :momentum, momentum, uniform)
    q = Vector{T}(position)
    n_steps >= 0 || throw(ArgumentError("n_steps must be nonnegative"))
    dt = T(step_size)
    isfinite(dt) && dt > 0 || throw(ArgumentError("step_size must be finite and positive"))
    diagonal = inverse_mass isa AbstractVector
    expected = diagonal ? (length(q),) : (length(q), length(q))
    size(inverse_mass) == expected || throw(DimensionMismatch("inverse mass has wrong shape"))
    mass = diagonal ? Vector{T}(inverse_mass) : Matrix{T}(inverse_mass)
    _check_inverse_mass(mass)
    cache = _target_cache(q, cached)
    _check_cached(cache)
    entry = (; position=q, draws..., step_size=dt, n_steps=Int(n_steps), inverse_mass=mass, control, cache...)
    hints = (; logdensity=zero(T), gradient=q, velocity=q)
    target = _sampler_binding(:value_and_gradient, joint)
    kinetic_velocity = _sampler_binding(:velocity, diagonal ? _nuts_diagonal_velocity : _nuts_dense_velocity)
    outputs = (:position, :logdensity, :gradient, :accepted, :log_acceptance, :energy_error)
    if inside
        # A step that draws inside turns its standard normal numbers into a
        # momentum itself, and returns its stream after the draws.
        kinetic_momentum = diagonal ? _typed_kernel(_nuts_diagonal_momentum, :momentum; metric=Vector{T}, z=Vector{T}) :
            _typed_kernel(_dense_momentum, :momentum; metric=Matrix{T}, z=Vector{T})
        # Written out, since `(; bindings..., kinetic_momentum)` is a `merge`
        # that Julia compiles for the type of each new target.
        bindings = (; target, kinetic_velocity, kinetic_momentum)
        hints = (; hints..., kinetic_momentum=q)
        outputs = (outputs..., :rng)
    else
        bindings = (; target, kinetic_velocity)
    end
    _standard_transition(euclidean_phasepoint, hmc!, entry, outputs, bindings, target;
        hints, draw=inside ? _stream_key : _momentum_draw(T), random_inputs)
end
