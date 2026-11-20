using LinearAlgebra: diag, diagm
using ReactiveKernels: rk_cholesky_lower

# G = L*L', hence G⁻¹ = L⁻ᵀ*L⁻¹. These quantities change only with position.
@kernel _riemannian_metric_terms(metric) = begin
    lower = rk_cholesky_lower(metric)
    inverse_factor = lower \ diagm(one.(diag(metric)))
    # Keep the sampler's scalar precision at the boundary of the factorization.
    factor = oftype.(metric, lower)
    precision = oftype.(metric, transpose(inverse_factor) * inverse_factor)
    log_volume = oftype(metric[1,1], sum(log.(diag(lower))))
end

@kernel _riemannian_energy(logdensity, terms, momentum) = begin
    precision = terms[2]
    log_volume = terms[3]
    energy = -logdensity + log_volume + dot(momentum, precision * momentum) / 2
end

# For v = G⁻¹p, the kth kinetic derivative is
# tr[(G⁻¹ - vv') ∂G/∂qₖ]/2. Each column of derivatives is vec(∂G/∂qₖ).
@kernel _riemannian_position_derivative(gradient, precision, velocity, metric_jacobian) = begin
    derivatives = reshape(metric_jacobian, length(velocity)^2, length(velocity))
    vvT = reshape(velocity, :, 1) .* reshape(velocity, 1, :)
    derivative = (transpose(derivatives) * vec(precision .- vvT)) ./ 2 .- gradient
end

# Girolami & Calderhead (2011), equations (16)–(18). Keep the physical state
# fixed while solving for the half-step momentum and the trial position.
function _riemannian_path(ctx, k)
    separate_metric = !isnothing(k.metric_only)
    @steps ctx begin
        @derived half_step = step_size / 2
        @derived half_velocity = precision * half_momentum
        @derived position_derivative = k.derivative(gradient, precision, half_velocity, metric_jacobian)
        @derived next_momentum = momentum .- half_step .* position_derivative
        @derived trial_precision = trial_terms[2]
        @derived trial_velocity = trial_precision * half_momentum
        @derived next_position = position .+ half_step .* (half_velocity .+ trial_velocity)
        @derived momentum_residual = maximum(abs.(next_momentum .- half_momentum))
        @derived position_residual = maximum(abs.(next_position .- trial_position))
        @derived refining_momentum = (iteration < max_iterations) & (momentum_residual > tolerance)
        @derived refining_position = (iteration < max_iterations) & (position_residual > tolerance)
        @derived advancing = (step < n_steps) & converged

        step = 0
        while advancing
            half_momentum = momentum
            iteration = 0
            while refining_momentum
                half_momentum = next_momentum
                iteration += 1
            end
            converged = momentum_residual <= tolerance
            if converged
                trial_position, trial_terms = position, metric_terms
                if $(!separate_metric)
                    trial_data = metric_data
                end
                iteration = 0
                while refining_position
                    trial_position = next_position
                    if $separate_metric
                        trial_metric = k.metric_only(trial_position, control)
                    else
                        trial_data = k.metric(trial_position, control)
                        trial_metric = trial_data[1]
                    end
                    trial_terms = k.factorize(trial_metric)
                    iteration += 1
                end
                converged = position_residual <= tolerance
                if converged
                    if $separate_metric
                        position, metric_terms = trial_position, trial_terms
                    else
                        position, metric_data, metric_terms = trial_position, trial_data, trial_terms
                    end
                    momentum = half_momentum .- half_step .* position_derivative
                    converged = isfinite(logdensity) & all(isfinite.(momentum))
                end
            end
            step += 1
        end
    end
end

"""
    riemannian_hmc(value_and_gradient, metric_and_jacobian; position, noise, uniform,
                   step_size, n_steps, control=(), metric_only=nothing, max_iterations=50,
                   tolerance=32eps(eltype(position)), reverse_tolerance=...)

One Riemannian HMC transition with a dense position-dependent mass matrix.
The target returns `(logdensity, gradient)`. The metric returns `(G, dG)`
with `dG[i,j,k] = ∂G[i,j]/∂position[k]`. Both callbacks take
`(position, control)`; G must be symmetric positive definite throughout the
integrator's domain. For ordinary Julia callables, bind JAX implementations
under `value_and_gradient` and `metric_and_jacobian`. Supply an optional
`metric_only(position, control)` returning the same G to skip constructing
the Jacobian at trial positions. Bind it under `metric_only` in JAX.

Supply fresh standard-normal `noise` and an independent `uniform` in [0,1)
for each transition, or call `run!(sampler, rng)` or `transition!(prepared, rng)`.
The emitted method computes the momentum as `cholesky(G).L * noise`.
Its two implicit equations use absolute maximum-coordinate residuals.
A solve that exhausts its iteration budget above tolerance rejects the
proposal. A backward trajectory must reconstruct the initial position and
negated momentum to within `reverse_tolerance`. Both tolerances are numerical
approximations to the reversible, volume-preserving implicit map.

The returned position, log density, gradient and unflipped momentum describe
the accepted phase point (the starting point after rejection). Diagnostics
include convergence in both directions, reconstruction error, and the log
acceptance probability. See Girolami & Calderhead (2011), generalized leapfrog.
"""
function riemannian_hmc(value_and_gradient, metric_and_jacobian;
        position::AbstractVector{T}, noise=nothing, uniform=nothing, step_size, n_steps::Integer,
        control=(), metric_only=nothing, max_iterations::Integer=50, tolerance=32eps(eltype(position)),
        reverse_tolerance=16 * tolerance, cached=nothing) where {T<:Union{Float32,Float64}}
    q = Vector{T}(position)
    d = length(q)
    d > 0 || throw(ArgumentError("Riemannian HMC requires a nonempty position"))
    auto = isnothing(noise)
    auto == isnothing(uniform) || throw(ArgumentError("supply noise and uniform together"))
    auto || size(noise) == (d,) || throw(DimensionMismatch("normal draw must match the position"))
    h, tol, revtol = T(step_size), T(tolerance), T(reverse_tolerance)
    isfinite(h) && h > 0 || throw(ArgumentError("step_size must be positive and finite"))
    n_steps >= 0 && max_iterations >= 1 || throw(ArgumentError("invalid step or solver iteration count"))
    isfinite(tol) && tol > 0 && isfinite(revtol) && revtol > 0 ||
        throw(ArgumentError("solver and reversal tolerances must be positive and finite"))
    z, v = zero(T), zero(q)
    isnothing(cached) || (cached isa Tuple && length(cached) == 2) ||
        throw(ArgumentError("cached must be a (logdensity, gradient) pair"))
    value, grad = isnothing(cached) ? (z,v) : (T(cached[1]), Vector{T}(cached[2]))
    length(grad) == d || throw(DimensionMismatch("cached gradient must match the position"))
    matrix, tensor = zeros(T,d,d), zeros(T,d,d,d)
    proto = (; position=q, control, noise=auto ? v : Vector{T}(noise), uniform=auto ? z : _sampler_uniform(T(uniform)),
        step_size=h, n_steps=Int(n_steps), max_iterations=Int(max_iterations), tolerance=tol,
        reverse_tolerance=revtol, step=0, iteration=0, target=(z,v), metric_data=(matrix,tensor),
        metric=matrix, metric_jacobian=tensor, metric_terms=(matrix,matrix,z), factor=matrix,
        precision=matrix, logdensity=value, gradient=grad, proposal_energy=z,
        position_derivative=v, half_step=z, momentum=v, half_momentum=v, half_velocity=v,
        trial_position=v, trial_data=(matrix,tensor), trial_metric=matrix, trial_terms=(matrix,matrix,z),
        trial_precision=matrix, trial_velocity=v,
        next_momentum=v, next_position=v, momentum_residual=z, position_residual=z,
        refining_momentum=false, refining_position=false, advancing=false, converged=false,
        start_position=v, start_momentum=v, start_logdensity=z, start_gradient=v,
        start_energy=z, proposal_position=v, proposal_momentum=v, proposal_logdensity=z,
        proposal_gradient=v, forward_converged=false, reverse_converged=false,
        reverse_error=z, reversible=false, accepted=false, log_acceptance=z, energy_change=z)
    ctx = MethodSource(map(typeof, proto))
    V, M = Vector{T}, Matrix{T}
    k = (; target=_sampler_binding(:value_and_gradient, value_and_gradient),
        metric=_sampler_binding(:metric_and_jacobian, metric_and_jacobian),
        metric_only=isnothing(metric_only) ? nothing : _sampler_binding(:metric_only, metric_only),
        hamiltonian=PureKernel(_riemannian_energy; have=(:logdensity,:terms,:momentum), want=:energy,
            types=(logdensity=T,terms=Tuple{M,M,T},momentum=V)),
        factorize=PureKernel(_riemannian_metric_terms; have=(:metric,),
            want=(:factor,:precision,:log_volume), types=(metric=M,)),
        derivative=PureKernel(_riemannian_position_derivative;
            have=(:gradient,:precision,:velocity,:metric_jacobian), want=:derivative,
            types=(gradient=V,precision=M,velocity=V,metric_jacobian=Array{T,3})))
    path = _riemannian_path(ctx, k)
    body = @steps ctx begin
        @derived target = k.target(position, control)
        @derived logdensity = target[1]
        @derived gradient = target[2]
        @derived metric_data = k.metric(position, control)
        @derived metric = metric_data[1]
        @derived metric_jacobian = metric_data[2]
        @derived metric_terms = k.factorize(metric)
        @derived factor = metric_terms[1]
        @derived precision = metric_terms[2]

        momentum = factor * noise
        start_position, start_momentum, start_logdensity, start_gradient = position, momentum, logdensity, gradient
        start_energy = k.hamiltonian(logdensity, metric_terms, momentum)
        converged = isfinite(start_energy)
        $path
        forward_converged = converged
        reverse_converged = false
        reversible = false
        reverse_error = oftype(step_size, Inf)
        log_acceptance = oftype(step_size, -Inf)
        accepted = false
        if forward_converged
            proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient =
                position, momentum, logdensity, gradient
            proposal_energy = k.hamiltonian(logdensity, metric_terms, momentum)
            energy_change = start_energy - proposal_energy
            momentum = .-momentum
            $path
            reverse_converged = converged
            if reverse_converged
                reverse_error = max(maximum(abs.(position .- start_position)), maximum(abs.(momentum .+ start_momentum)))
                reversible = reverse_error <= reverse_tolerance
                if reversible
                    log_acceptance = ifelse(isfinite(energy_change), min(zero(energy_change), energy_change), oftype(energy_change, -Inf))
                    accepted = log(uniform) < log_acceptance
                end
            end
            if accepted
                position, momentum, logdensity, gradient =
                    proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient
            end
        end
        if !accepted
            position, momentum, logdensity, gradient = start_position, start_momentum, start_logdensity, start_gradient
        end
    end
    inputs = (:position,:control,:noise,:uniform,:step_size,:n_steps,:max_iterations,:tolerance,:reverse_tolerance)
    isnothing(cached) || (inputs = (inputs..., :logdensity, :gradient))
    outputs = (:position,:logdensity,:gradient,:momentum,:accepted,:log_acceptance,
        :forward_converged,:reverse_converged,:reverse_error,:reversible)
    draw(rng, entry) = (noise=randn(rng,T,length(entry.position)), uniform=rand(rng,T))
    _sampler_transition(MethodSpec(method_graph(ctx),body), proto, inputs, outputs;
        gradient=k.target isa BlackBoxKernel ? k.target.name : nothing, draw,
        random_inputs=auto ? (:noise,:uniform) : ())
end
