# The Laplace approximation of a log density ℓ(θ) with the gradient g(θ): the Gaussian N(θ̂, H⁻¹) at the maximum
# θ̂ with the observed information H = -∇²ℓ(θ̂) (Tierney and Kadane 1986, "Accurate approximations for posterior
# moments and marginal densities", JASA 81).
#
# The maximum is that of the L-BFGS path of lbfgs.jl. H is taken from the gradient alone: its column j is the
# central difference (g(θ̂ - hⱼeⱼ) - g(θ̂ + hⱼeⱼ)) / 2hⱼ with hⱼ = `spacing` max(1, |θ̂ⱼ|), two gradients per
# coordinate, and the matrix of these columns is made symmetric by the mean with its transpose (Nocedal and
# Wright 2006, section 8.1: the error of a central difference is least for a spacing near the cube root of the
# unit roundoff). H is a dense matrix of the size of θ squared, so the method is for small models.

# The information H = L Lᵀ with a lower triangle L: L, its inverse W, log det L, and whether H has such a factor.
# Where it has none, the lower triangle of L and all of W are NaN, and nothing is thrown.
@kernel _information_factor(information) = begin
    factored = ReactiveKernels.rk_try_cholesky_lower(information)
    positive = factored[2]
    solved = ReactiveKernels.rk_try_triangular_solve(factored[1],
        LinearAlgebra.diagm(one.(LinearAlgebra.diag(information))))
    lower = oftype.(information, factored[1])
    whitening = oftype.(information, solved[1])
    log_root = sum(log.(LinearAlgebra.diag(factored[1])))
    return lower, whitening, log_root, positive
end

@kernel _laplace(rng, spacing, information, draws) = begin
    # H at the maximum, one coordinate at a time.
    information!() = begin
        shifted = position
        for j in eachindex(position)
            width = spacing * max(1, abs(position[j]))
            shifted[j] = position[j] + width
            _, above = target(shifted, control)
            shifted[j] = position[j] - width
            _, below = target(shifted, control)
            shifted[j] = position[j]
            information[:, j] = (below .- above) ./ (2 * width)
        end
        information = (information .+ transpose(information)) ./ 2
        evaluations += 2 * length(position)
    end

    # θ̂, H = L Lᵀ, and draws θ̂ + L⁻ᵀz for standard normal numbers z, which have the covariance H⁻¹. The integral
    # of exp ℓ under the approximation is exp ℓ(θ̂) (2π)^(N/2) / det L.
    laplace!() = begin
        maximize!()
        information!()
        lower, whitening, log_root, positive = information_factor(information)
        log_evidence = logdensity + length(position) * 0.9189385332046727 - log_root
        for m in 1:size(draws, 2)
            draws[:, m] = position .+ transpose(whitening) * randn(rng, length(position))
        end
    end
end

"""
    laplace_method(value_and_gradient; position, rng, control = (), ndraws = 100, spacing = cbrt(eps),
                   history_length = 6, max_iterations = 1000, first_inverse_hessian = :diagonal, first_step = 1,
                   sufficient_increase = 1e-4, curvature = 0.9, max_trials = 64, gradient_tolerance = sqrt(eps),
                   relative_tolerance = 100eps, init_radius = nothing, max_tries = 100)

The Laplace approximation of a small model as a `SamplerTransition`: one text for `run!`, `prepare_julia`,
`jax_source` and `cpp_source`. `value_and_gradient(position, control)` returns the log density and its gradient,
and `rng = random_stream(key)` is the stream of the draws.

The maximum is found by the path of [`lbfgs_method`](@ref), with its settings and its start. The observed
information there is taken from central differences of the gradient, two calls of `value_and_gradient` per
coordinate with the step `spacing * max(1, abs(position[j]))`, and made symmetric. No second derivative of the
model is asked for. The approximation is the Gaussian with the maximum as its mean and the inverse of the
information as its covariance.

The results are

- `position`, `logdensity`, `gradient`, `converged`, `iterations` and `evaluations` of the path, as
  [`lbfgs_method`](@ref) gives them, with `finite` and `tries` after a start that was drawn;
- `information`, its lower Cholesky factor `lower`, so that `lower * lower'` is the information, and `positive`,
  whether the information has that factor;
- `log_evidence`, the log of the integral of the density under the approximation,
  `logdensity + N * log(2π) / 2 - sum(log, diag(lower))` for `N` coordinates;
- `draws`, one draw per column, and `rng`, the stream after the draws.

Where the information is not positive definite, `positive` is false and nothing is thrown: the lower triangle of
`lower`, `log_evidence` and the draws are then NaN. Read `converged` too, since the information away from a maximum
describes no Gaussian.

The information is a dense matrix, and its factor costs the cube of the number of coordinates: the method is for
small models. The element type of `position` is `Float64`. `spacing` and the settings of the path except
`history_length` are inputs of the transition; the number of draws is the size of the example `draws`.
"""
function laplace_method(value_and_gradient; position::AbstractVector{T}, rng, control=(), ndraws::Integer=100,
        spacing=cbrt(eps(T)), history_length::Integer=6, max_iterations::Integer=1000,
        first_inverse_hessian::Symbol=:diagonal, first_step=1, sufficient_increase=1e-4, curvature=0.9,
        max_trials::Integer=64, gradient_tolerance=sqrt(eps(T)), relative_tolerance=100eps(T),
        init_radius=nothing, max_tries::Integer=100) where {T<:Union{Float32,Float64}}
    q = Vector{T}(position)
    settings = _lbfgs_settings(T, q, history_length, max_iterations, max_trials, first_step, sufficient_increase,
        curvature, gradient_tolerance, relative_tolerance)
    first_inverse_hessian in (:diagonal, :scalar) ||
        throw(ArgumentError("first_inverse_hessian is :diagonal or :scalar, not $(repr(first_inverse_hessian))"))
    _check_stream(T, rng, "the Laplace approximation")
    ndraws >= 1 || throw(ArgumentError("ndraws must be at least one"))
    isfinite(spacing) && spacing > 0 || throw(ArgumentError("spacing must be finite and positive"))
    start, starts, drawn = _lbfgs_start(q, rng, init_radius, max_tries)
    square = zeros(T, length(q), length(q))
    inputs = (; position=q, control, settings..., start..., rng, spacing=T(spacing), information=square,
        draws=zeros(T, length(q), ndraws))
    outputs = (:position, :logdensity, :gradient, :converged, :iterations, :evaluations, :information, :lower,
        :positive, :log_evidence, :draws)
    compile_state_transition((_lbfgs_path, _laplace, starts...), :laplace!, inputs;
        bindings=(; target=_sampler_binding(:value_and_gradient, value_and_gradient),
            information_factor=_information_factor),
        constants=(; diagonal=first_inverse_hessian === :diagonal, drawn...),
        hints=(; target=(zero(T), q), information_factor=(square, square, zero(T), true)),
        outputs=drawn.random_start ? (outputs..., :finite, :tries, :rng) : (outputs..., :rng))
end
