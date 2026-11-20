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

# For v = G⁻¹p, the kth kinetic derivative is
# tr[(G⁻¹ - vv') ∂G/∂qₖ]/2. Each column of derivatives is vec(∂G/∂qₖ).
@kernel _riemannian_position_derivative(gradient, precision, velocity, metric_jacobian) = begin
    derivatives = reshape(metric_jacobian, length(velocity)^2, length(velocity))
    vvT = velocity * transpose(velocity)
    derivative = (transpose(derivatives) * vec(precision .- vvT)) ./ 2 .- gradient
end

@kernel _riemannian_phasepoint(position, momentum, control, value_and_gradient, metric_and_jacobian,
        factorize_metric) = begin
    target = value_and_gradient(position, control)
    logdensity = target[1]
    gradient = target[2]
    metric_data = metric_and_jacobian(position, control)
    metric = metric_data[1]
    metric_jacobian = metric_data[2]
    metric_terms = factorize_metric(metric)
    factor = metric_terms[1]
    precision = metric_terms[2]
    log_volume = metric_terms[3]
    velocity = precision * momentum
    energy = -logdensity + log_volume + dot(momentum, velocity) / 2
end

# Girolami & Calderhead (2011), equations (16)–(18). The first implicit
# equation holds position fixed; the second holds the half-step momentum fixed.
@kernel _implicit_leapfrog(point, step_size, max_iterations, tolerance, control;
        metric_only, metric_and_jacobian, factorize_metric, hamiltonian_derivative) = begin
    half_step = step_size / 2
    half_velocity = point.precision * half_momentum
    position_derivative = hamiltonian_derivative(point.gradient, point.precision, half_velocity, point.metric_jacobian)
    next_momentum = point.momentum .- half_step .* position_derivative

    if separate_metric
        trial_metric = metric_only(trial.position, control)
    else
        trial_data = metric_and_jacobian(trial.position, control)
        trial_metric = trial_data[1]
    end
    trial_terms = factorize_metric(trial_metric)
    trial_precision = trial_terms[2]
    trial_velocity = trial_precision * half_momentum
    next_position = point.position .+ half_step .* (half_velocity .+ trial_velocity)
    momentum_residual = maximum(abs.(next_momentum .- half_momentum))
    position_residual = maximum(abs.(next_position .- trial.position))

    generalized_leapfrog!() = begin
        half_momentum = point.momentum
        iteration = 0
        while (iteration < max_iterations) & (momentum_residual > tolerance)
            half_momentum = next_momentum
            iteration += 1
        end
        converged = momentum_residual <= tolerance
        if converged
            copy!!(trial, point)
            iteration = 0
            while (iteration < max_iterations) & (position_residual > tolerance)
                trial.position = next_position
                iteration += 1
            end
            converged = position_residual <= tolerance
            if converged
                copy!!(point, trial)
                point.momentum = half_momentum .- half_step .* position_derivative
                converged = isfinite(point.logdensity) & all(isfinite.(point.momentum))
            end
        end
    end
end

@kernel _riemannian_state(point, noise, uniform, step_size, n_steps, max_iterations,
        tolerance, reverse_tolerance) = begin
    integrate!() = begin
        step = 0
        while (step < n_steps) & converged
            generalized_leapfrog!()
            step += 1
        end
    end

    step!() = begin
        point.momentum = point.factor * noise
        copy!!(initial, point)
        start_energy = point.energy
        converged = isfinite(start_energy)
        integrate!()
        forward_converged = converged
        reverse_converged = false
        reversible = false
        reverse_error = oftype(step_size, Inf)
        log_acceptance = oftype(step_size, -Inf)
        accepted = false
        if forward_converged
            copy!!(proposal, point)
            energy_change = start_energy - point.energy
            point.momentum = .-point.momentum
            integrate!()
            reverse_converged = converged
            if reverse_converged
                reverse_error = max(maximum(abs.(point.position .- initial.position)),
                                    maximum(abs.(point.momentum .+ initial.momentum)))
                reversible = reverse_error <= reverse_tolerance
                if reversible
                    log_acceptance = ifelse(isfinite(energy_change), min(zero(energy_change), energy_change), oftype(energy_change, -Inf))
                    accepted = log(uniform) < log_acceptance
                end
            end
            if accepted
                copy!!(point, proposal)
            end
        end
        if !accepted
            copy!!(point, initial)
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
    _check_solver_tolerance(tol)
    _check_solver_tolerance(revtol)
    z, v = zero(T), zero(q)
    isnothing(cached) || (cached isa Tuple && length(cached) == 2) ||
        throw(ArgumentError("cached must be a (logdensity, gradient) pair"))
    value, grad = isnothing(cached) ? (z,v) : (T(cached[1]), Vector{T}(cached[2]))
    length(grad) == d || throw(DimensionMismatch("cached gradient must match the position"))
    entry = (; position=q, control, noise=auto ? v : Vector{T}(noise),
        uniform=auto ? z : _sampler_uniform(T(uniform)), step_size=h, n_steps=Int(n_steps),
        max_iterations=Int(max_iterations), tolerance=tol, reverse_tolerance=revtol)
    if !isnothing(cached)
        entry = (; entry..., logdensity=value, gradient=grad)
    end
    matrix = zeros(T,d,d)
    hints = (; target=(z,v), metric_data=(matrix,zeros(T,d,d,d)),
        metric_terms=(matrix,matrix,z), position_derivative=v)
    isnothing(metric_only) || (hints = (; hints..., trial_metric=matrix))
    ctx = MethodSource(; inputs=entry, hints)
    V, M = Vector{T}, Matrix{T}
    target = _sampler_binding(:value_and_gradient, value_and_gradient)
    bindings = (; value_and_gradient=target,
        metric_and_jacobian=_sampler_binding(:metric_and_jacobian, metric_and_jacobian),
        metric_only=isnothing(metric_only) ? nothing : _sampler_binding(:metric_only, metric_only),
        factorize_metric=PureKernel(_riemannian_metric_terms; have=(:metric,),
            want=(:factor,:precision,:log_volume), types=(metric=M,)),
        hamiltonian_derivative=PureKernel(_riemannian_position_derivative;
            have=(:gradient,:precision,:velocity,:metric_jacobian), want=:derivative,
            types=(gradient=V,precision=M,velocity=V,metric_jacobian=Array{T,3})))
    point = (; _phasepoint_fields()..., precision=:precision, metric_jacobian=:metric_jacobian,
        metric_data=:metric_data, metric_terms=:metric_terms, factor=:factor, energy=:energy)
    trial = (; position=:trial_position, metric_terms=:trial_terms)
    if isnothing(metric_only)
        trial = (; trial..., metric_data=:trial_data)
    end
    groups = (; point, trial, initial=_phasepoint_fields(:start), proposal=_phasepoint_fields(:proposal))
    method = kernel_method(ctx, (_riemannian_phasepoint, _implicit_leapfrog, _riemannian_state), :step!;
        bindings, groups, constants=(; separate_metric=!isnothing(metric_only)))
    outputs = (:position,:logdensity,:gradient,:momentum,:accepted,:log_acceptance,
        :forward_converged,:reverse_converged,:reverse_error,:reversible)
    draw(rng, entry) = (noise=randn(rng,T,length(entry.position)), uniform=rand(rng,T))
    _sampler_transition(method, method_prototypes(ctx), keys(entry), outputs;
        gradient=target isa BlackBoxKernel ? target.name : nothing, draw,
        random_inputs=auto ? (:noise,:uniform) : (), validate=_standard_sampler_inputs)
end
