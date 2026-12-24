# Pathfinder, one path: Zhang, Carpenter, Gelman and Vehtari (2022), "Pathfinder: parallel quasi-Newton variational
# inference", JMLR 23, Algorithm 1, on the L-BFGS path of lbfgs.jl.
#
# At every iterate θ of the path the stored pairs give a Gaussian N(μ, Σ): Σ is the BFGS inverse Hessian
# approximation of the pairs on the diagonal first inverse Hessian diag(α) (their Algorithm 3), and μ = θ + Σ g.
# Its ELBO is estimated from a fixed number of draws (their Algorithm 2), and the draws of the method come from
# the Gaussian of the iterate with the largest ELBO. The path itself takes the scalar first inverse Hessian of
# standard L-BFGS, as theirs does (`scalar_path`), or the Gaussians' diagonal.
#
# Σ is never formed. Their Algorithm 4 draws from it through a thin QR factorization of the pairs. This text holds
# the same matrix as a product instead: the BFGS update of H by one pair (s, y), ρ = 1 / sᵀy, is F H Fᵀ with the
# rank-one factor F = I + s vᵀ, v = √(ρ / sᵀB s) B s - ρ y and B = H⁻¹ (Brodlie, Gourlay and Greenstadt 1973,
# "Rank-one and rank-two corrections to positive definite matrices expressed in product form", IMA Journal of
# Applied Mathematics 11). Hence
#
#     Σ = C Cᵀ,   C = F_J ⋯ F₁ diag(√α),
#     log |det C| = Σₙ log(αₙ) / 2 + Σᵢ log δᵢ,   δᵢ = 1 + vᵢᵀsᵢ = √(ρᵢ sᵢᵀBᵢ₋₁sᵢ),
#
# for the pairs from the oldest (1) to the newest (J) and the diagonal α of the first inverse Hessian. A factor
# and its inverse, F⁻¹ = I - s vᵀ / δ, are applied with one dot product. A draw then costs J dot products, the
# factors of an iterate cost J² of them, 2 (i - 1) for the vector B s of factor i and one for sᵀB s, and its mean
# 2 J more. Nothing needs a matrix of the size of Σ, and few coordinates are no special case.

@kernel _pathfinder(rng, n_draws_elbo, draws, log_ratios) = begin
    # N(μ, C Cᵀ) at the iterate θ. Factor i needs B s for the product of the factors before it,
    # B = Fᵢ₋₁⁻ᵀ ⋯ F₁⁻ᵀ diag(α)⁻¹ F₁⁻¹ ⋯ Fᵢ₋₁⁻¹. The mean is μ = θ + C Cᵀ g: Fᵀ = I + v sᵀ from the newest factor
    # to the oldest, then diag(α), then F from the oldest to the newest. Where the path takes the same first
    # inverse Hessian, C Cᵀ g is its direction p.
    gaussian!() = begin
        spread = scale
        log_volume = sum(log.(scale)) / 2
        rank = stored
        for i in 1:rank
            at = _ring_place(newest, rank - i + 1, history_length)
            kept = history[at]
            along = kept.shift
            across = along
            for j in 1:(i - 1)
                before = factors[i - j]
                across = across .- (dot(before.across, across) / before.gain) .* before.along
            end
            across = across ./ spread
            for j in 1:(i - 1)
                before = factors[j]
                across = across .- (dot(before.along, across) / before.gain) .* before.across
            end
            stretch = dot(along, across)
            across = sqrt(kept.rate / stretch) .* across .- kept.rate .* kept.drop
            gain = sqrt(kept.rate * stretch)
            factors[i] = (; along, across, gain)
            log_volume += log(gain)
        end
        climb = gradient
        for i in 1:rank
            turn = factors[rank - i + 1]
            climb = climb .+ dot(turn.along, climb) .* turn.across
        end
        climb = spread .* climb
        for i in 1:rank
            turn = factors[i]
            climb = climb .+ dot(turn.across, climb) .* turn.along
        end
        mean = position .+ climb
    end

    # One draw φ = μ + C z for standard normal numbers z, with its log density
    # log N(φ; μ, C Cᵀ) = -zᵀz / 2 - log |det C| - N log(2π) / 2.
    draw!() = begin
        normal = randn(rng, length(position))
        sample = sqrt.(spread) .* normal
        for i in 1:rank
            turn = factors[i]
            sample = sample .+ dot(turn.across, sample) .* turn.along
        end
        sample = mean .+ sample
        log_gaussian = -dot(normal, normal) / 2 - log_volume - length(position) * 0.9189385332046727
    end

    # The ELBO of the Gaussian: the mean of ℓ(φ) - log N(φ) over `n_draws_elbo` draws, and -∞ where that is not
    # finite. Only the value of ℓ is read; the gradient that the model's call computes with it is dropped.
    elbo!() = begin
        elbo = zero(logdensity)
        for _ in 1:n_draws_elbo
            draw!()
            value, _ = target(sample, control)
            elbo += (value - log_gaussian) / n_draws_elbo
        end
        elbo = ifelse(isfinite(elbo), elbo, oftype(elbo, -Inf))
    end

    # The Gaussian is kept as the best one, and taken back.
    keep!() = begin
        best_elbo = elbo
        best_iteration = iterations
        best_mean = mean
        best_spread = spread
        best_log_volume = log_volume
        best_rank = rank
        for i in 1:rank
            turn = factors[i]
            best_factors[i] = turn
        end
    end
    restore!() = begin
        elbo = best_elbo
        mean = best_mean
        spread = best_spread
        log_volume = best_log_volume
        rank = best_rank
        for i in 1:rank
            turn = best_factors[i]
            factors[i] = turn
        end
    end

    # The draws of the method with their log ratios ℓ(φ) - log N(φ), which is -∞ where ℓ is not finite.
    take_draws!() = begin
        for m in eachindex(log_ratios)
            draw!()
            value, _ = target(sample, control)
            draws[:, m] = sample
            log_ratios[m] = ifelse(isfinite(value), value - log_gaussian, oftype(value, -Inf))
        end
    end

    # The path, the Gaussian of every iterate after the first point with its ELBO, and draws from the best one.
    # Before any iterate the best Gaussian is the one at the first point, N(θ + g, I), with the ELBO -∞, so a path
    # with no iterate after its first point still returns draws, and says so with `best_iteration = 0`.
    approximate!() = begin
        start!()
        direction!()
        along = zero(position)
        across = zero(position)
        gain = one(logdensity)
        factor = (; along, across, gain)
        factors = Vector{typeof(factor)}(undef, history_length)
        best_factors = Vector{typeof(factor)}(undef, history_length)
        elbo = oftype(logdensity, -Inf)
        gaussian!()
        keep!()
        while running
            advance!()
            direction!()
            if found
                gaussian!()
                elbo!()
                if (elbo > best_elbo) | (best_iteration == 0)
                    keep!()
                end
            end
        end
        restore!()
        take_draws!()
        resample!()
    end
end

# The two results of `psis_log_weights`, each as a function of one result. A kernel that Julia compiles takes one
# result from each call: ReactiveKernels 0.2.267 prepares no call that a kernel takes apart
# (`prepare_nonallocating requires single-output recipes`), and prepares a function that takes one apart inside
# itself. So the smoothing runs once for each of the two; one call with both results serves again when
# ReactiveKernels prepares it.
#
# No weight is made of ratios that are no ratios. A NaN or +Inf is none, and of ratios that are all -Inf every
# weight would be 0 / 0; a -Inf among finite ratios is a weight of zero. The largest ratio says which it is: `max`
# gives NaN where one ratio is NaN, +Inf where one is +Inf, and -Inf where all are. The refusal is an
# `ArgumentError` on the interpreter and in compiled Julia; the JAX module raises it as its runtime checks do, and
# the C++ function returns the status 1, as for any argument it refuses. It stands in the function of the weights,
# which every form computes.
@traceable function _smoothed_log_weights(log_ratios, n)
    top = -Inf
    for i in 1:n
        top = max(top, log_ratios[i])
    end
    top < Inf || throw(ArgumentError("log_ratios holds a NaN or +Inf; a log ratio is a number below +Inf"))
    top != -Inf || throw(ArgumentError("log_ratios are all -Inf, so no draw has a weight; one must be finite"))
    log_weights, pareto_shape = psis_log_weights(log_ratios, n)
    log_weights
end
@traceable function _smoothed_pareto_shape(log_ratios, n)
    log_weights, pareto_shape = psis_log_weights(log_ratios, n)
    pareto_shape
end

# Pareto-smoothed log weights of log ratios, their Pareto shape and the Kish effective size of the weights.
@kernel _importance_weights(log_ratios) = begin
    log_weights = _smoothed_log_weights(log_ratios, length(log_ratios))
    pareto_shape = _smoothed_pareto_shape(log_ratios, length(log_ratios))
    effective_size = kish_effective_size(log_weights, length(log_ratios))
    return log_weights, pareto_shape, effective_size
end

# The same for Pathfinder, whose caller gave no `log_ratios`: the refusals say what Pathfinder found. Its ratios are
# finite or -Inf where the kept Gaussian has a finite log density at every draw (`keep!`), so they are all -Inf
# where no draw has a finite log density of the target.
@traceable function _pathfinder_log_weights(log_ratios, n)
    top = -Inf
    for i in 1:n
        top = max(top, log_ratios[i])
    end
    top < Inf || throw(ArgumentError("the kept Gaussian has no finite log density at one of its draws"))
    top != -Inf || throw(ArgumentError("no draw of the kept Gaussian has a finite log density"))
    log_weights, pareto_shape = psis_log_weights(log_ratios, n)
    log_weights
end
@kernel _pathfinder_weights(log_ratios) = begin
    log_weights = _pathfinder_log_weights(log_ratios, length(log_ratios))
    pareto_shape = _smoothed_pareto_shape(log_ratios, length(log_ratios))
    effective_size = kish_effective_size(log_weights, length(log_ratios))
    return log_weights, pareto_shape, effective_size
end

# Importance resampling of M draws with the log ratios log p - log q: the weights are smoothed (Vehtari, Simpson,
# Gelman, Yao and Gabry 2024, "Pareto smoothed importance sampling", JMLR 25) and the draws are resampled
# systematically (Kitagawa 1996, "Monte Carlo filter and smoother for non-Gaussian nonlinear state space models",
# JCGS 5): with one uniform u, resampled draw i is the first draw at which the cumulative weight reaches
# (u + i - 1) / M. Draw k is then taken ⌊M wₖ⌋ or ⌈M wₖ⌉ times, M wₖ times in expectation.
@kernel _importance_resampling(log_ratios, rng, resampled) = begin
    resample!() = begin
        log_weights, pareto_shape, effective_size = importance_weights(log_ratios)
        offset = rand(rng)
        chosen = 1
        cumulative = exp(log_weights[1])
        for i in eachindex(log_ratios)
            level = (offset + i - 1) / length(log_ratios)
            while (cumulative < level) & (chosen < length(log_ratios))
                chosen += 1
                cumulative += exp(log_weights[chosen])
            end
            resampled[i] = chosen
        end
    end
end

"""
    pathfinder_method(; value_and_gradient, position, rng, control = (), n_draws = 100, n_draws_elbo = 5,
                      history_length = 6, max_iterations = 1000, first_inverse_hessian = :diagonal,
                      scalar_path = true, first_step = 1, sufficient_increase = 1e-4, curvature = 0.9,
                      max_trials = 64, gradient_tolerance = sqrt(eps), relative_tolerance = 100eps,
                      init_radius = nothing, max_tries = 100)

One path of Pathfinder (Zhang, Carpenter, Gelman and Vehtari 2022, Algorithm 1) as a `SamplerTransition`: one text
that `run!` interprets, `prepare_julia` compiles, `jax_source` emits as a JAX module and `cpp_source` with
`cpp_header` as C++. `value_and_gradient(position, control)` returns the log density and its gradient, and
`rng = random_stream(key)` is the stream of every draw. A call takes its stream as `rng = random_stream(key)` or
one key from a Julia generator, `transition!(prepared, generator)`.

The path is that of [`lbfgs_method`](@ref), with its settings and its start. At every iterate the stored pairs
give a Gaussian: its covariance is the BFGS inverse Hessian approximation of the pairs on the first inverse
Hessian that `first_inverse_hessian` names, and its mean is the quasi-Newton estimate of the maximum with that
covariance. Its ELBO is the mean of `logdensity - log_gaussian` over `n_draws_elbo` draws.
The method returns `n_draws` draws from the Gaussian with the largest ELBO, and resamples them by their importance
([`importance_resampling_method`](@ref)).

With `scalar_path = true` the path takes the scalar first inverse Hessian of standard L-BFGS whatever the
Gaussians take. That and `first_inverse_hessian = :diagonal`, the defaults, are the pair of Zhang et al. (their
Algorithm 3). With `scalar_path = false` the path takes the Gaussians' first inverse Hessian. With
`first_inverse_hessian = :scalar` both take the scalar either way.

The results are

- `draws`, one draw per column, and `log_ratios`, the log density minus the Gaussian's log density at each;
- `resampled`, the columns of `draws` that importance resampling takes, in increasing order, with `log_weights`,
  `pareto_shape` and `effective_size` of the smoothed weights; `draws[:, resampled]` is the weighted sample, and
  one draw of it is a column chosen uniformly from `resampled`;
- `elbo` of the best Gaussian, `best_iteration`, its `mean` and `spread`. `spread` is the diagonal of the first
  inverse Hessian there, in the unit of a variance: the Gaussian's variances where no pair is stored, and with
  pairs the diagonal that their rank-one factors act on;
- `position`, `logdensity`, `converged`, `iterations`, `evaluations` and `finite` of the path, as
  [`lbfgs_method`](@ref) gives them, with `tries` after a start that was drawn; the Gaussians call the model
  `iterations * n_draws_elbo + n_draws` times more, which `evaluations` does not count;
- `rng`, the stream after the draws.

`best_iteration` is 0 and `elbo` is `-Inf` where the path has no iterate after its first point: the first point
meets the gradient test already, as the maximum does (`converged` is true), or `max_iterations` is 0, or the first
search found no step, or the first point is not finite (`finite` is false). The draws are then from the Gaussian
with the mean `position .+ gradient` and the unit covariance, whatever the scale of the target: start Pathfinder
away from the maximum, not where an optimizer ended. Where the first gradient is not finite, neither is any draw,
and the call is refused as below, unless the target has a finite value at such a draw.

A draw at which the log density is not finite has the log ratio `-Inf` and the weight zero. Where no draw has a
finite log density there are no weights, and the call is refused after the path and the draws, with the
`ArgumentError` "no draw of the kept Gaussian has a finite log density": with few draws, give more, or catch the
refusal and take another start. The JAX module raises the same words as its runtime checks do (`runtime_checks`);
with the default `:raise`, a raise in one lane of `jax.vmap` ends the call for every lane. The C++ function returns
the status 1 and no message ([`cpp_source`](@ref)).

`pareto_shape` is a number only where the largest ratios were fitted and smoothed ([`psis_log_weights`](@ref)).
It is `Inf` with fewer than 25 draws, where the largest ratios are all equal, and where fewer draws have a finite
log density than the smoothed tail is long; otherwise it is `NaN` with 25 to 29 draws, and with more where the fit
gives no shape. Both say that no shape was estimated and that the weights are the plain normalized ratios, and
neither says how good the sample is; `effective_size` says what the weights are worth. Hold the shape to a
threshold as `pareto_shape <= 0.7`, which is false for both, and not as `pareto_shape > 0.7`, which is false for a
`NaN` too. Pathfinder comes to `Inf` by itself on a target with a bounded support in which few of its draws fall.

The covariance is held as its diagonal and one rank-one factor per stored pair, never as a matrix: a draw costs
`history_length` dot products. An ELBO draw calls `value_and_gradient` and reads the value alone. The element type
of `position` is `Float64`, that of the draws. `n_draws_elbo` and the settings of the path are inputs of the
transition; `history_length`, `first_inverse_hessian` and `scalar_path` are fixed when the method is built, and
are no inputs of a call, of the JAX module or of the C++ entry.
A prepared call lends its result arrays, as that of [`lbfgs_method`](@ref) does: `transition!` writes them into one
of two buffers in turn, so the second call after it overwrites them. Copy what you keep of several paths, as
`[deepcopy(transition!(prepared; rng = random_stream(k))) for k in 1:4]`; `draws[:, resampled]` is a copy.
`n_draws` is the size of its arrays `draws`, `log_ratios` and `resampled`, which the method is built for.
`run!` and `transition!` hold an input of a call to what this constructor asks of it, as [`lbfgs_method`](@ref)
does: `n_draws_elbo = 0` is refused at a call as it is here, and so is a `position` of another length than the
method was built with. `control` is not held to the build, as there.
"""
function pathfinder_method(; value_and_gradient, position::AbstractVector{T}, rng, control=(),
        n_draws::Integer=100, n_draws_elbo::Integer=5, history_length::Integer=6, max_iterations::Integer=1000,
        first_inverse_hessian::Symbol=:diagonal, scalar_path::Bool=true, first_step=1, sufficient_increase=1e-4,
        curvature=0.9, max_trials::Integer=64, gradient_tolerance=sqrt(eps(eltype(position))),
        relative_tolerance=100eps(eltype(position)), init_radius=nothing,
        max_tries::Integer=100) where {T<:Union{Float32,Float64}}
    q = Vector{T}(position)
    settings = _lbfgs_settings(T, q, history_length, max_iterations, max_trials, first_step, sufficient_increase,
        curvature, gradient_tolerance, relative_tolerance)
    first_inverse_hessian in (:diagonal, :scalar) ||
        throw(ArgumentError("first_inverse_hessian is :diagonal or :scalar, not $(repr(first_inverse_hessian))"))
    _check_stream(T, rng, "Pathfinder")
    n_draws >= 1 || throw(ArgumentError("n_draws must be at least one"))
    _check_settings((; n_draws_elbo))
    start, starts, drawn = _lbfgs_start(q, rng, init_radius, max_tries)
    inputs = (; position=q, control, settings..., start..., rng, n_draws_elbo=Int(n_draws_elbo),
        draws=zeros(T, length(q), n_draws), log_ratios=zeros(T, n_draws), resampled=zeros(Int, n_draws))
    outputs = (:draws, :log_ratios, :resampled, :log_weights, :pareto_shape, :effective_size, :elbo, :best_iteration,
        :mean, :spread, :position, :logdensity, :converged, :iterations, :evaluations, :finite)
    path = compile_state_transition((_lbfgs_path, _pathfinder, _importance_resampling, starts...), :approximate!,
        inputs;
        bindings=(; target=_sampler_binding(:value_and_gradient, value_and_gradient),
            importance_weights=_pathfinder_weights),
        constants=(; diagonal=first_inverse_hessian === :diagonal, scalar_path, history_length=Int(history_length),
            drawn...),
        hints=(; target=(zero(T), q), importance_weights=(zeros(T, n_draws), zero(T), zero(T))),
        outputs=drawn.random_start ? (outputs..., :tries, :rng) : (outputs..., :rng))
    draws_from(_checks_entry(path, _check_settings; sized=(:position, :draws, :log_ratios, :resampled),
        numbers=(_settings_of(settings, start)..., :n_draws_elbo)), :rng)
end

"""
    importance_resampling_method(; log_ratios, rng)

Importance resampling as a `SamplerTransition`. `log_ratios[m]` is the log of the target's density over the
proposal's at draw `m`, up to a constant, and `rng = random_stream(key)` is the stream of the one uniform number
that the resampling takes. A call takes its stream as `rng = random_stream(key)` or one key from a Julia
generator, `transition!(prepared, generator)`.

The number of draws is fixed when the method is built: it is the length of the `log_ratios` given there, and
`run!` and `transition!` refuse `log_ratios` of another length with a `DimensionMismatch` that names the input.
Build one method for each number of draws.

The results are `resampled`, `log_weights`, `pareto_shape`, `effective_size` and the stream `rng` after the draw.
`log_weights`, with their Pareto shape, are those of [`psis_log_weights`](@ref), and `effective_size` is their
[`kish_effective_size`](@ref). `resampled` holds as many draw numbers as there are draws, in increasing order:
systematic resampling takes draw `m` either `floor(M * w[m])` or that plus one times, for its weight `w[m]` and
`M` draws, so `draws[:, resampled]` is an equally weighted sample. One draw of it is a column chosen uniformly
from `resampled`.

`pareto_shape` is a number only where the largest ratios were fitted and smoothed ([`psis_log_weights`](@ref)).
It is `Inf` with fewer than 25 draws, where the largest ratios are all equal, and where fewer ratios are finite
than the smoothed tail is long; otherwise it is `NaN` with 25 to 29 draws, and with more where the fit gives no
shape. Both say that no shape was estimated and that the weights are the plain normalized ratios, and neither says
how good the sample is; `effective_size` says what the weights are worth. Hold the shape to a threshold as
`pareto_shape <= 0.7`, which is false for both, and not as `pareto_shape > 0.7`, which is false for a `NaN` too.

A log ratio is a number below `+Inf`, or `-Inf` for a draw of weight zero, which is never taken: where the
smoothed tail would reach such a draw, nothing is smoothed. Ratios with a `NaN` or `+Inf` among them, and ratios
that are all `-Inf`, have no weights: a call with them is refused with an `ArgumentError` that names `log_ratios`,
and returns nothing. The JAX module raises the same words as its runtime checks do (`runtime_checks`), and the
C++ function returns the status 1 and no message ([`cpp_source`](@ref)).

A prepared call lends its result arrays, as that of [`lbfgs_method`](@ref) does: copy what you keep past the next
call.
"""
function importance_resampling_method(; log_ratios::AbstractVector{Float64}, rng)
    isempty(log_ratios) && throw(ArgumentError("log_ratios needs at least one draw"))
    _check_stream(Float64, rng, "importance resampling")
    ratios = Vector{Float64}(log_ratios)
    again = compile_state_transition((_importance_resampling,), :resample!,
        (; log_ratios=ratios, rng, resampled=zeros(Int, length(ratios)));
        bindings=(; importance_weights=_importance_weights),
        hints=(; importance_weights=(zero(ratios), 0.0, 0.0)),
        outputs=(:resampled, :log_weights, :pareto_shape, :effective_size, :rng))
    draws_from(_checks_entry(again; sized=(:log_ratios, :resampled)), :rng)
end
