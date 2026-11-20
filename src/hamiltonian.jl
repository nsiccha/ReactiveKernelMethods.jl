function _check_inverse_mass(mass)
    positive = mass isa AbstractVector ? all(>(0), mass) :
        LinearAlgebra.issymmetric(mass) && LinearAlgebra.isposdef(mass)
    all(isfinite, mass) && positive || throw(ArgumentError("inverse mass must be positive definite"))
    nothing
end

"""
    hamiltonian_monte_carlo(value_and_gradient; position, momentum, uniform,
                            step_size, n_steps, inverse_mass=ones(...), control=(),
                            cached=nothing)

Construct a fixed-length Euclidean HMC transition. Julia draws a new momentum
from the normal distribution with covariance `inv(inverse_mass)` and an
independent acceptance uniform per step, or both draws can be supplied for
replay. Pass an RNG to `transition!(prepared, rng)` for a seeded chain.
The inverse mass can be a diagonal
vector or a symmetric positive-definite matrix. `cached=(logdensity, gradient)`
saves the initial target evaluation. A rejected transition returns the
original position, density and gradient together.

The joint callable accepts `(position, control)` and returns the log density
and its gradient. Use `module.bind(value_and_gradient=...)` to supply its
JAX implementation when constructing the method with a plain Julia callable.
The energy error is the proposed Hamiltonian minus the initial Hamiltonian.
"""
function hamiltonian_monte_carlo(value_and_gradient; position::AbstractVector{T}, momentum=nothing,
        uniform=nothing, step_size, n_steps::Integer, inverse_mass=ones(eltype(position),length(position)), control=(),
        cached=nothing) where {T<:Union{Float32,Float64}}
    auto = isnothing(momentum)
    auto == isnothing(uniform) || throw(ArgumentError("supply momentum and uniform together"))
    q = Vector{T}(position)
    p = auto ? zeros(T,length(q)) : Vector{T}(momentum)
    u = auto ? zero(T) : _sampler_uniform(T(uniform))
    length(q) == length(p) || throw(DimensionMismatch("momentum must match position"))
    n_steps >= 0 || throw(ArgumentError("n_steps must be nonnegative"))
    dt = T(step_size)
    isfinite(dt) && dt > 0 || throw(ArgumentError("step_size must be finite and positive"))
    diagonal = inverse_mass isa AbstractVector
    expected = diagonal ? (length(q),) : (length(q), length(q))
    size(inverse_mass) == expected || throw(DimensionMismatch("inverse mass has wrong shape"))
    mass = diagonal ? Vector{T}(inverse_mass) : Matrix{T}(inverse_mass)
    _check_inverse_mass(mass)
    z = zero(T)
    isnothing(cached) || (cached isa Tuple && length(cached) == 2) ||
        throw(ArgumentError("cached must be a (logdensity, gradient) pair"))
    value, g = isnothing(cached) ? (z, similar(q)) : (T(cached[1]), Vector{T}(cached[2]))
    length(g) == length(q) || throw(DimensionMismatch("cached gradient must match position"))
    proto = (; position=q, momentum=p, uniform=u, inverse_mass=mass,
        step_size=dt, n_steps=Int(n_steps), control, evaluation=(value,g),
        logdensity=value, gradient=g, velocity=similar(q), energy=z, energy0=z,
        initial_position=similar(q), initial_logdensity=z, initial_gradient=similar(q),
        energy_error=z, log_acceptance=z, accepted=false)
    ctx = MethodSource(map(typeof,proto))
    k = (; target=_sampler_binding(:value_and_gradient,value_and_gradient))
    body = @steps ctx begin
        @derived evaluation = k.target(position, control)
        @derived logdensity = evaluation[1]
        @derived gradient = evaluation[2]
        if $diagonal
            @derived velocity = inverse_mass .* momentum
        else
            @derived velocity = inverse_mass * momentum
        end
        @derived energy = dot(momentum, velocity) / 2 - logdensity
        initial_position, initial_logdensity, initial_gradient = position, logdensity, gradient
        energy0 = energy
        for _ in 1:n_steps
            momentum = momentum .+ (step_size / 2) .* gradient
            position = position .+ step_size .* velocity
            momentum = momentum .+ (step_size / 2) .* gradient
        end
        energy_error = energy - energy0
        log_acceptance = ifelse(isfinite(energy_error), min(zero(energy_error), -energy_error), oftype(energy_error, -Inf))
        accepted = log(uniform) < log_acceptance
        if !accepted
            position, logdensity, gradient = initial_position, initial_logdensity, initial_gradient
        end
    end
    inputs = (:position, :momentum, :uniform, :step_size, :n_steps, :inverse_mass, :control)
    isnothing(cached) || (inputs = (inputs..., :logdensity, :gradient))
    target = k.target isa BlackBoxKernel ? k.target.name : nothing
    function draw(rng, entry)
        standard_normal = randn(rng, T, length(entry.position))
        A = entry.inverse_mass
        momentum = A isa AbstractVector ? standard_normal ./ sqrt.(A) :
            LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A)).U \ standard_normal
        (; momentum, uniform=rand(rng,T))
    end
    _sampler_transition(MethodSpec(method_graph(ctx), body), proto, inputs,
        (:position, :logdensity, :gradient, :accepted, :log_acceptance, :energy_error);
        gradient=target, draw, validate=_standard_sampler_inputs, random_inputs=auto ? (:momentum,:uniform) : ())
end
