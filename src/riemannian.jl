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

# A point of H(q, p) = -logdensity(q) + log det G(q) / 2 + p' G(q)⁻¹ p / 2.
@kernel riemannian_phasepoint(position, momentum, control, value_and_gradient, metric_and_jacobian,
        metric_only, factorize, position_derivative) = begin
    logdensity, gradient = value_and_gradient(position, control)
    metric, metric_jacobian = metric_and_jacobian(position, control)
    @recipe metric = metric_only(position, control)
    factor, precision, log_volume = factorize(metric)
    velocity = precision * momentum
    energy = -logdensity + log_volume + dot(momentum, velocity) / 2
    dH_dq = position_derivative(gradient, precision, velocity, metric_jacobian)
end

# Girolami & Calderhead (2011), equations (16)-(18). Each equation gives
# the trial and the current iterate. The solver decides whether to take it.

# p = p0 - ε/2 ∂H/∂q(q0, p)
@kernel _momentum_equation!(z, p0, half_step) = begin
    p = p0 .- half_step .* z.dH_dq
    return p, z.momentum
end
@kernel _take_momentum!(z, p) = begin
    z.momentum = p
end

# q = q0 + ε/2 (∂H/∂p(q0, p) + ∂H/∂p(q, p))
@kernel _position_equation!(z, start, half_step) = begin
    q = start.q0 .+ half_step .* (start.v0 .+ z.velocity)
    return q, z.position
end
@kernel _take_position!(z, q) = begin
    z.position = q
end

@kernel _implicit_solve!(z, equation!, take_trial!, start; half_step, max_iterations, tolerance) = begin
    converged = false
    for _ in 0:max_iterations
        trial, current = equation!(z, start, half_step)
        residual = maximum(abs.(trial .- current))
        converged = residual <= tolerance
        (converged | isnan(residual)) && break
        take_trial!(z, trial)
    end
    return converged
end

@kernel generalized_leapfrog!(z; step_size, max_iterations, tolerance) = begin
    half_step = step_size / 2
    q0, p0 = z.position, z.momentum
    _implicit_solve!(z, _momentum_equation!, _take_momentum!, p0;
        half_step, max_iterations, tolerance) || return false
    start = (; q0, v0=z.velocity)
    _implicit_solve!(z, _position_equation!, _take_position!, start;
        half_step, max_iterations, tolerance) || return false
    z.momentum = z.momentum .- half_step .* z.dH_dq
    return isfinite(z.logdensity) & all(isfinite.(z.momentum))
end

@kernel integrate!(z; step_size, n_steps, max_iterations, tolerance) = begin
    for _ in 1:n_steps
        generalized_leapfrog!(z; step_size, max_iterations, tolerance) || return false
    end
    return true
end

@kernel riemannian_hmc!(z; noise, uniform, step_size, n_steps, max_iterations, tolerance, reverse_tolerance) = begin
    z.momentum = z.factor * noise
    z0 = copy(z)
    accepted, reversible, reverse_converged = false, false, false
    log_acceptance, reverse_error = oftype(step_size, -Inf), oftype(step_size, Inf)
    finite_gradient = all(isfinite.(z0.gradient))
    forward_converged = !isnan(_from_usable_point(z0.energy, z0.logdensity, finite_gradient)) &&
        integrate!(z; step_size, n_steps, max_iterations, tolerance)
    if forward_converged
        proposal = copy(z)
        # The exact map is an involution up to the sign of the momentum. Check
        # that integrating back from the proposal recovers the start.
        z.momentum = .-z.momentum
        reverse_converged = integrate!(z; step_size, n_steps, max_iterations, tolerance)
        if reverse_converged
            reverse_error = max(maximum(abs.(z.position .- z0.position)), maximum(abs.(z.momentum .+ z0.momentum)))
            reversible = reverse_error <= reverse_tolerance
        end
        # The check keeps the balance between two positions. A start at -Inf has no probability to balance, and the way
        # back stops there, so a chain leaves it without the check.
        comparable = reversible | (z0.logdensity == oftype(z0.logdensity, -Inf))
        if comparable
            energy_change = z0.energy - proposal.energy
            log_acceptance = _proposal_log_acceptance(energy_change, proposal.logdensity)
            accepted = log(uniform) < log_acceptance
        end
    end
    accepted ? copy!(z, proposal) : copy!(z, z0)
    return accepted, log_acceptance, forward_converged, reverse_converged, reverse_error, reversible
end

# The routines of this method that a binding may replace, each under the name
# by which the method's text calls it (`bindings`, kernel_extensions.jl).
# `generalized_leapfrog!(z; step_size, max_iterations, tolerance)` takes one
# step on the phase point `z` and returns whether its solves converged. The
# routine bound in its place reads `z` and its arguments, writes of `z` what
# the standard step writes, and calls the standard step as `next`.
const _RIEMANNIAN_OPEN = (; generalized_leapfrog!)

function _riemannian_replaced(bindings::NamedTuple)
    open = join(("`$n`" for n in keys(_RIEMANNIAN_OPEN)), ", ")
    for (name, routine) in pairs(bindings)
        haskey(_RIEMANNIAN_OPEN, name) || throw(ArgumentError(
            "`riemannian_hmc` takes no binding `$name`: a binding replaces a routine of the method, and those are $open"))
        routine isa _KernelRoutine || throw(ArgumentError(
            "the binding `$name` of `riemannian_hmc` is a `$(typeof(routine))`. It replaces a routine of the method, " *
            "so it is one itself, as in `@kernel my_step!(z; step_size, max_iterations, tolerance) = begin ... end`"))
    end
    NamedTuple{keys(bindings)}(map(name -> _bound_layer(name, bindings[name], _RIEMANNIAN_OPEN[name]), keys(bindings)))
end

"""
    riemannian_hmc(value_and_gradient, metric_and_jacobian; position, noise, uniform,
                   step_size, n_steps, control=(), metric_only=nothing, max_iterations=50,
                   tolerance=32eps(eltype(position)), reverse_tolerance=..., bindings=(;))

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

A trajectory stops, and its proposal is refused, at the first position whose
log density is not finite. A start whose log density is NaN or `Inf`, or whose
gradient is not finite, is refused with an `ArgumentError`, since the chain
would never leave it. A start at `-Inf` is left with the first trajectory whose
solves all converge and whose positions all have a finite log density. The
reversal check is not asked there: the way back stops where it meets `-Inf`
again, and leaves `reverse_converged` and `reversible` at `false` for a proposal
that is taken.

`bindings=(; generalized_leapfrog! = my_step!)` puts a routine in place of the implicit step (manual:
"Adding code to a sampler"). The routine takes `(z; step_size, max_iterations, tolerance)` and calls the
step it replaces as `next`. It reads its arguments and what they hold, and writes of the phase point
what the standard step writes.
"""
Base.@nospecializeinfer function riemannian_hmc(@nospecialize(value_and_gradient), @nospecialize(metric_and_jacobian);
        position::AbstractVector{T}, noise=nothing, uniform=nothing, step_size, n_steps::Integer,
        control=(), @nospecialize(metric_only=nothing), max_iterations::Integer=50, tolerance=32eps(eltype(position)),
        reverse_tolerance=16 * tolerance, cached=nothing,
        bindings::NamedTuple=(;)) where {T<:Union{Float32,Float64}}
    # The two functions and `metric_only` are of a type of their own for every
    # target, so the builder takes them as `@nospecialize` and Julia compiles
    # its text once (the rule at the head of `src/bindings.jl`,
    # `test/builder_new_target.jl`). `metric_only` comes by keyword, so the
    # method that sorts the keywords of a call is still made for its type.
    # `bindings` replaces routines of `_RIEMANNIAN_OPEN`.
    replaced = _riemannian_replaced(bindings)
    q = Vector{T}(position)
    d = length(q)
    d > 0 || throw(ArgumentError("Riemannian HMC requires a nonempty position"))
    draws, random_inputs = _initial_variates(q, :noise, noise, uniform)
    h, tol, revtol = T(step_size), T(tolerance), T(reverse_tolerance)
    isfinite(h) && h > 0 || throw(ArgumentError("step_size must be positive and finite"))
    n_steps >= 0 && max_iterations >= 1 || throw(ArgumentError("invalid step or solver iteration count"))
    _check_solver_tolerance(tol)
    _check_solver_tolerance(revtol)
    cache = _target_cache(q, cached)
    _check_cached(cache)
    entry = (; position=q, control, draws..., step_size=h, n_steps=Int(n_steps),
        max_iterations=Int(max_iterations), tolerance=tol, reverse_tolerance=revtol, cache...)
    v, matrix = isnothing(noise) ? draws.noise : zero(q), zeros(T,d,d)
    hints = (; logdensity=zero(T), gradient=v, metric=matrix, metric_jacobian=zeros(T,d,d,d),
        factor=matrix, precision=matrix, log_volume=zero(T), dH_dq=v)
    V, M = Vector{T}, Matrix{T}
    target = _sampler_binding(:value_and_gradient, value_and_gradient)
    # The kernels under their names, in this order: the four of the method, then
    # `metric_only` where it is given, then the routines that replace one of the
    # method's. They are gathered as two lists and made into one named tuple,
    # since `(; bindings..., name=kernel)` is a `merge` that Julia compiles for
    # the type of each new target. No name of `replaced` is one of the others.
    names = Symbol[:value_and_gradient, :metric_and_jacobian, :factorize, :position_derivative]
    kernels = Any[target,
        _sampler_binding(:metric_and_jacobian, metric_and_jacobian),
        PureKernel(_riemannian_metric_terms; have=(:metric,),
            want=(:factor,:precision,:log_volume), types=(metric=M,)),
        PureKernel(_riemannian_position_derivative;
            have=(:gradient,:precision,:velocity,:metric_jacobian), want=:derivative,
            types=(gradient=V,precision=M,velocity=V,metric_jacobian=Array{T,3}))]
    if !isnothing(metric_only)
        push!(names, :metric_only)
        push!(kernels, _sampler_binding(:metric_only, metric_only))
    end
    for name in keys(replaced)
        push!(names, name)
        push!(kernels, replaced[name])
    end
    bindings = NamedTuple{(names...,)}((kernels...,))
    outputs = (:position,:logdensity,:gradient,:momentum,:accepted,:log_acceptance,
        :forward_converged,:reverse_converged,:reverse_error,:reversible)
    _standard_transition(riemannian_phasepoint, riemannian_hmc!, entry, outputs, bindings, target; hints, random_inputs)
end
