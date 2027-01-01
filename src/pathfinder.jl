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

@kernel _pathfinder(rng, n_draws_elbo) = begin
    # N(μ, C Cᵀ) at the iterate θ. Factor i needs B s for the product of the factors before it,
    # B = Fᵢ₋₁⁻ᵀ ⋯ F₁⁻ᵀ diag(α)⁻¹ F₁⁻¹ ⋯ Fᵢ₋₁⁻¹. The mean is μ = θ + C Cᵀ g: Fᵀ = I + v sᵀ from the newest factor
    # to the oldest, then diag(α), then F from the oldest to the newest. Where the path takes the same first
    # inverse Hessian, C Cᵀ g is its direction p. After the first of the two loops of a factor `across` is
    # F⁻¹s for the product F of the factors before it, and sᵀB s = |diag(α)^(-1/2) F⁻¹s|² is taken there: as a sum of
    # squares it is not negative in rounded numbers either, and its root is taken below.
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
            stretch = dot(across, across ./ spread)
            across = across ./ spread
            for j in 1:(i - 1)
                before = factors[j]
                across = across .- (dot(before.along, across) / before.gain) .* before.across
            end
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
        log_gaussian = -dot(normal, normal) / 2 - log_volume - length(position) * oftype(log_volume, 0.9189385332046727)
    end

    # The ELBO of the Gaussian: the mean of ℓ(φ) - log N(φ) over `n_draws_elbo` draws, and -∞ where that is not
    # finite. Only the value of ℓ is read. The gradient that the model's call computes with it is dropped, but for a
    # chain that may start at the last of these draws (`chain_start`).
    elbo!() = begin
        elbo = zero(logdensity)
        for _ in 1:n_draws_elbo
            draw!()
            if chain_start
                value, slopes = target(unit .* sample, control)
            else
                value, _ = target(sample, control)
            end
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
        if chain_start
            keep_start!()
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

    # The path and the Gaussian of every iterate after the first point with its ELBO, of which the best one is held at
    # the end. Before any iterate the best Gaussian is the one at the first point, N(θ + g, I), with the ELBO -∞, so
    # a path with no iterate after its first point still has one, and says so with `best_iteration = 0`.
    fit_path!() = begin
        direction!()
        along = zero(position)
        across = zero(position)
        gain = one(logdensity)
        factor = (; along, across, gain)
        factors = Vector{typeof(factor)}(undef, history_length)
        best_factors = Vector{typeof(factor)}(undef, history_length)
        elbo = oftype(logdensity, -Inf)
        if chain_start
            open_start!()
        end
        gaussian!()
        keep!()
        while running
            advance!()
            direction!()
            if found
                if chain_start
                    visit!()
                end
                gaussian!()
                elbo!()
                if (elbo > best_elbo) | (best_iteration == 0)
                    keep!()
                end
            end
        end
        restore!()
    end
end

# Pathfinder itself: draws from the best Gaussian of one path, and their importance resampling.
@kernel _pathfinder_draws(rng, draws, log_ratios) = begin
    # The draws of the method with their log ratios ℓ(φ) - log N(φ), which is -∞ where ℓ is not finite.
    take_draws!() = begin
        for m in eachindex(log_ratios)
            draw!()
            value, _ = target(sample, control)
            draws[:, m] = sample
            log_ratios[m] = ifelse(isfinite(value), value - log_gaussian, oftype(value, -Inf))
        end
    end
    approximate!() = begin
        start!()
        fit_path!()
        take_draws!()
        resample!()
    end
end

# The start of a chain from the best of several paths, as WarmupHMC takes it: the point is a draw of the path's best
# Gaussian, and the first metric is the diagonal of that Gaussian's covariance. Every outcome is a result, and none
# is a raise: the start computes no importance weights, and a path that gives no start leaves the choice to the
# others. The constant `chain_start` of a build says that the texts of the path and of the Gaussians call this one.
#
# A path runs in the coordinates θ = u / `unit` of the target's point u, with the gradient `unit` ∘ ∇ℓ(u). The unit
# is one, and a second path from the same point takes another where the first one gave a Gaussian of no use. ℓ, the
# ratios of the checks below and the comparison of densities are the same in both coordinates.
@kernel _chain_start(rng) = begin
    # What is held along a path beside the Gaussians: the draw of the ELBO, the pair that was dropped, and the last
    # `span_length` = `history_length` + 1 iterates with their gradients, a ring as that of the pairs.
    open_start!() = begin
        sample = position
        value = logdensity
        slopes = gradient
        dropped = zero(position)
        dropped_curve = one(logdensity)
        since_dropped = history_length
        visit = (; position, gradient)
        visited = Vector{typeof(visit)}(undef, span_length)
        latest = 0
        visits = 0
        visit!()
    end
    visit!() = begin
        latest = ifelse(latest == span_length, 1, latest + 1)
        visits = min(visits + 1, span_length)
        visited[latest] = (; position, gradient)
    end

    # What the start reads of the best iterate, beside its Gaussian: the point with its ℓ, and the draw that the
    # ELBO was taken from, the last one where there are several. A chain needs a finite gradient too, so a draw
    # without one counts as a draw outside of the support.
    keep_start!() = begin
        best_point = position
        best_logdensity = logdensity
        best_draw = sample
        best_value = ifelse(all(isfinite.(slopes)), value, oftype(value, -Inf))
        measure_width!()
        measure_unit!()
    end

    # Whether the Gaussian is far wider than a curvature that the path has measured. For a target that is a Gaussian
    # a pair has sᵀy = yᵀS y with the target's covariance S, and a fit is right along y where yᵀΣy is sᵀy too. A fit
    # with yᵀΣy > 10⁸ sᵀy for a pair of its history is no start, whatever ℓ is at its draw: where ℓ falls slowly, a
    # draw from it can lie far outside of the mass and pass for a plausible one. The pairs in the history bound their
    # own ratio in practice. The one that a fit forgets is a pair that `remember!` drops for its curvature.
    measure_width!() = begin
        too_wide = false
        for i in 1:rank
            at = _ring_place(newest, i, history_length)
            kept = history[at]
            probe = kept.drop
            width!()
            too_wide = too_wide | (width * kept.rate > 1e8)
        end
        if since_dropped < history_length
            probe = dropped
            width!()
            too_wide = too_wide | (width / dropped_curve > 1e8)
        end
    end
    # yᵀΣy = |Cᵀy|² for the y in `probe`.
    width!() = begin
        for j in 1:rank
            turn = factors[rank - j + 1]
            probe = probe .+ dot(turn.along, probe) .* turn.across
        end
        width = dot(probe, spread .* probe)
    end

    # The dropped pair with 0 < sᵀy that the check reads: of those that the history spans, the one with the largest
    # yᵀdiag(α)y / sᵀy, where diag(α) is the first inverse Hessian at the time of the comparison. The history spans
    # a dropped pair while fewer than `history_length` pairs have been kept since. One pair is held and not each,
    # whose number has no bound: where it leaves the span, a dropped pair that it had won against is not asked again.
    note_dropped!() = begin
        if curve > 0
            if (since_dropped >= history_length) |
                    (dot(drop, scale .* drop) / curve >= dot(dropped, scale .* dropped) / dropped_curve)
                dropped = drop
                dropped_curve = curve
                since_dropped = 0
            end
        end
    end

    # The unit of each coordinate that the last iterates of the path measured: (var θₙ / var gₙ)^(1/4) over them,
    # which is the standard deviation of a Gaussian target of independent coordinates. A coordinate that did not
    # move has none, and takes 1 / √|gₙ| at the first of these iterates, or 1 where gₙ is zero. Differences are taken
    # from the newest iterate, which keeps the digits of a narrow coordinate far from zero.
    measure_unit!() = begin
        shift_mean = zero(position)
        slope_mean = zero(position)
        for j in 1:visits
            at = _ring_place(latest, j, span_length)
            seen = visited[at]
            shift_mean = shift_mean .+ (seen.position .- position) ./ visits
            slope_mean = slope_mean .+ (seen.gradient .- gradient) ./ visits
        end
        moved = zero(position)
        turned = zero(position)
        for j in 1:visits
            at = _ring_place(latest, j, span_length)
            seen = visited[at]
            from_mean = seen.position .- position .- shift_mean
            moved = moved .+ from_mean .* from_mean
            from_mean = seen.gradient .- gradient .- slope_mean
            turned = turned .+ from_mean .* from_mean
        end
        at = _ring_place(latest, visits, span_length)
        seen = visited[at]
        fallback = 1 ./ sqrt.(abs.(seen.gradient))
        fallback = ifelse.(isfinite.(fallback), fallback, zero.(fallback) .+ 1)
        measured = sqrt.(sqrt.(moved ./ turned))
        best_unit = ifelse.(isfinite.(measured) .& (measured .> 0), measured, fallback)
    end

    # The diagonal of Σ = C Cᵀ, C = F_J ⋯ F₁ diag(√α). With H₀ = diag(α) and Hᵢ = Fᵢ Hᵢ₋₁ Fᵢᵀ for F = I + s vᵀ,
    # diag Hᵢ = diag Hᵢ₋₁ + 2 s ∘ w + (vᵀw) s ∘ s with w = Hᵢ₋₁ v, which is applied factor by factor.
    variances!() = begin
        variance = spread
        for i in 1:rank
            turn = factors[i]
            image = turn.across
            for j in 1:(i - 1)
                before = factors[i - j]
                image = image .+ dot(before.along, image) .* before.across
            end
            image = spread .* image
            for j in 1:(i - 1)
                before = factors[j]
                image = image .+ dot(before.across, image) .* before.along
            end
            variance = variance .+ 2 .* turn.along .* image .+ dot(turn.across, image) .* turn.along .* turn.along
        end
        variance = unit .* unit .* variance
    end

    # The point at which a chain would start after a path, its metric, and whether they are accepted. The point is the
    # draw that was scored; where the density is not finite there, up to ten new draws are taken from the same
    # Gaussian, and where it is finite at none, the iterate of the Gaussian stands in. A draw whose log density is
    # more than 10 (N + 10) below the one at the iterate comes from a Gaussian that is far too wide, so that Gaussian
    # is refused. So is one that the path's own curvature refutes (`measure_width!`). The ELBO of a path is that of
    # its Gaussian in the target's coordinates, whose log density is lower by Σ log `unit`.
    judge!() = begin
        redraws = 0
        while (best_iteration > 0) & !too_wide & !isfinite(best_value) & (redraws < 10)
            redraws += 1
            draw!()
            value, slopes = target(unit .* sample, control)
            best_draw = sample
            best_value = ifelse(all(isfinite.(slopes)), value, oftype(value, -Inf))
        end
        calls += evaluations + iterations * n_draws_elbo + redraws
        variances!()
        accepted = (best_iteration > 0) & !too_wide & all(isfinite.(variance)) & all(variance .> 0)
        if isfinite(best_value)
            candidate = unit .* best_draw
            accepted = accepted & (best_value >= best_logdensity - 10 * (length(position) + 10))
        else
            candidate = unit .* best_point
        end
        score = elbo + sum(log.(unit))
    end

    # One path and what it proposes. Where its Gaussian is refused, a second path runs from the same first point in
    # the unit that the first one measured. Where that one gives no start either, the proposal is the iterate of the
    # first path's Gaussian with the squares of that unit as its metric. A path without an iterate after its first
    # point proposes nothing. The two paths are one text in a loop, which a program for many chains runs a second
    # time only if one of them needs it.
    propose!() = begin
        first_point!()
        calls += evaluations
        first_position = position
        first_logdensity = logdensity
        first_gradient = gradient
        refused_point = position
        refused_score = oftype(logdensity, -Inf)
        unit = zero.(position) .+ 1
        again = false
        trying = true
        while trying
            position = first_position ./ unit
            logdensity = first_logdensity
            gradient = unit .* first_gradient
            evaluations = 0
            open_path!()
            fit_path!()
            judge!()
            if save_factor
                # The fallback below can be usable even though this Gaussian failed.
                fitted = accepted
            end
            trying = (best_iteration > 0) & !accepted & !again
            if again & !accepted
                candidate = refused_point
                variance = unit .* unit
                score = refused_score
                accepted = all(isfinite.(variance)) & all(variance .> 0)
            end
            if trying
                refused += 1
                refused_point = best_point
                refused_score = elbo
                unit = best_unit
                again = true
            end
        end
    end

    # What the chain starts with while no path has given a start: the point that was handed in and a unit metric.
    no_start!() = begin
        # A batch or a path can make no draw. Read the incoming counter before the loops so that the static
        # schedule has a counter on every path, including those that return the stream unchanged.
        rng.counter = rng.counter
        start_position = position
        start_variance = zero.(position) .+ 1
        start_elbo = oftype(first_step, -Inf)
        chosen = false
        batches = 0
        refused = 0
        calls = 0
        if save_factor
            clear_factor!()
        end
    end

    # The start with the largest ELBO, and of equal ones the first.
    choose!() = begin
        if accepted & (!chosen | (score > start_elbo))
            start_position = candidate
            start_variance = variance
            start_elbo = score
            chosen = true
            if save_factor
                save_winner!()
            end
        end
    end

    give_start!() = begin
        position = start_position
        inverse_mass = start_variance
        elbo = start_elbo
        evaluations = calls
    end

    # A start from the point θ that was given. A path from a maximum has no iterate after its first point, so where θ
    # gives no start a path runs from θ + 0.05 z and then from θ + z, z ~ N(0, I). Where neither gives one the chain
    # starts at θ itself with a unit metric and the ELBO -∞. Only a θ that is not finite, or at which ℓ or g is not,
    # gives no start.
    start_at_point!() = begin
        no_start!()
        origin = position
        usable = all(isfinite.(position))
        while usable & !chosen & (batches < 3)
            if batches > 0
                jitter = oftype(first_step, ifelse(batches == 1, 0.05, 1.0))
                position = origin .+ jitter .* randn(rng, length(position))
            end
            propose!()
            choose!()
            usable = ifelse(batches == 0, finite, usable)
            batches += 1
        end
        give_start!()
    end
end

# A shorter winning history must also erase the previous winner's extra columns.
# Leave an identity factor, marked inactive, when the path returned only a diagonal.
@kernel _start_factor(pf_along, pf_across, pf_gain) = begin
    clear_factor!() = begin
        pf_active = false
        pf_unit = zero.(position) .+ 1
        pf_scale = zero.(position) .+ 1
        pf_along = zero(pf_along)
        pf_across = zero(pf_across)
        pf_gain = zero.(pf_gain) .+ 1
    end
    save_winner!() = begin
        clear_factor!()
        if fitted
            pf_unit = unit
            pf_scale = sqrt.(spread)
            for i in 1:rank
                turn = factors[i]
                pf_along[:, i] = turn.along
                pf_across[:, i] = turn.across
                pf_gain[i] = turn.gain
            end
            pf_active = _pf_resolved(pf_scale, pf_along, pf_across, pf_gain)
            if !pf_active
                clear_factor!()
            end
        end
    end
end

# A start from `n_paths` paths, each from a uniform point of its own (`_finite_start`). Only where none of them
# gives one, the next batch runs, and at most `max_batches` do.
@kernel _batched_start(n_paths, max_batches) = begin
    start_anywhere!() = begin
        no_start!()
        while !chosen & (batches < max_batches)
            batches += 1
            for _ in 1:n_paths
                propose!()
                choose!()
            end
        end
        usable = chosen
        give_start!()
    end
end

# The Pareto-smoothed log weights of log ratios and their Pareto shape, from one run of the smoothing.
#
# No weight is made of ratios that are no ratios. A NaN or +Inf is none, and of ratios that are all -Inf every
# weight would be 0 / 0; a -Inf among finite ratios is a weight of zero. The largest ratio says which it is: `max`
# gives NaN where one ratio is NaN, +Inf where one is +Inf, and -Inf where all are. The refusal is an
# `ArgumentError` on the interpreter and in compiled Julia; the JAX module raises it as its runtime checks do, and
# the C++ function returns the status 1, as for any argument it refuses.
@traceable function _smoothed_weights(log_ratios, n)
    top = -Inf
    for i in 1:n
        top = max(top, log_ratios[i])
    end
    top < Inf || throw(ArgumentError("log_ratios holds a NaN or +Inf; a log ratio is a number below +Inf"))
    top != -Inf || throw(ArgumentError("log_ratios are all -Inf, so no draw has a weight; one must be finite"))
    log_weights, pareto_shape = psis_log_weights(log_ratios, n)
    (log_weights, pareto_shape)
end

# Pareto-smoothed log weights of log ratios, their Pareto shape and the Kish effective size of the weights.
@kernel _importance_weights(log_ratios) = begin
    log_weights, pareto_shape = _smoothed_weights(log_ratios, length(log_ratios))
    effective_size = kish_effective_size(log_weights, length(log_ratios))
    return log_weights, pareto_shape, effective_size
end

# The same for Pathfinder, whose caller gave no `log_ratios`: the refusals say what Pathfinder found. Its ratios are
# finite or -Inf where the kept Gaussian has a finite log density at every draw (`keep!`), so they are all -Inf
# where no draw has a finite log density of the target.
@traceable function _smoothed_pathfinder_weights(log_ratios, n)
    top = -Inf
    for i in 1:n
        top = max(top, log_ratios[i])
    end
    top < Inf || throw(ArgumentError("the kept Gaussian has no finite log density at one of its draws"))
    top != -Inf || throw(ArgumentError("no draw of the kept Gaussian has a finite log density"))
    log_weights, pareto_shape = psis_log_weights(log_ratios, n)
    (log_weights, pareto_shape)
end
@kernel _pathfinder_weights(log_ratios) = begin
    log_weights, pareto_shape = _smoothed_pathfinder_weights(log_ratios, length(log_ratios))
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
    pathfinder_method(; logdensity, ad_backend, position, rng, ...)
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

To have the method take the gradient, give a `logdensity` kernel and `ad_backend` in place of
`value_and_gradient`, as for [`hamiltonian_monte_carlo`](@ref). The model's data go in `control`.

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
function pathfinder_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        position::AbstractVector{T}, rng, control=(),
        n_draws::Integer=100, n_draws_elbo::Integer=5, history_length::Integer=6, max_iterations::Integer=1000,
        first_inverse_hessian::Symbol=:diagonal, scalar_path::Bool=true, first_step=1, sufficient_increase=1e-4,
        curvature=0.9, max_trials::Integer=64, gradient_tolerance=sqrt(eps(eltype(position))),
        relative_tolerance=100eps(eltype(position)), init_radius=nothing,
        max_tries::Integer=100) where {T<:Union{Float32,Float64}}
    joint = _method_target("pathfinder_method", value_and_gradient, logdensity, ad_backend, T, typeof(control))
    q = Vector{T}(position)
    settings = _lbfgs_settings(T, q, history_length, max_iterations, max_trials, first_step, sufficient_increase,
        curvature, gradient_tolerance, relative_tolerance)
    diagonal = _first_is_diagonal(first_inverse_hessian)
    _check_stream(T, rng, "Pathfinder")
    n_draws >= 1 || throw(ArgumentError("n_draws must be at least one"))
    _check_settings((; n_draws_elbo))
    start, starts, drawn = _lbfgs_start(q, rng, init_radius, max_tries)
    inputs = (; position=q, control, settings..., start..., rng, n_draws_elbo=Int(n_draws_elbo),
        draws=zeros(T, length(q), n_draws), log_ratios=zeros(T, n_draws), resampled=zeros(Int, n_draws))
    outputs = (:draws, :log_ratios, :resampled, :log_weights, :pareto_shape, :effective_size, :elbo, :best_iteration,
        :mean, :spread, :position, :logdensity, :converged, :iterations, :evaluations, :finite)
    path = compile_state_transition((_lbfgs_path, _pathfinder, _pathfinder_draws, _importance_resampling, starts...),
        :approximate!,
        inputs;
        bindings=(; target=_sampler_binding(:value_and_gradient, joint),
            importance_weights=_pathfinder_weights),
        constants=(; diagonal, scalar_path, history_length=Int(history_length),
            chain_start=false, drawn...),
        hints=(; target=_LikeEntry(:position, (zero(T), q)),
            importance_weights=_LikeEntry(:log_ratios, (zeros(T, n_draws), zero(T), zero(T)))),
        outputs=drawn.random_start ? (outputs..., :tries, :rng) : (outputs..., :rng))
    draws_from(_checks_entry(path, _check_settings; sized=(:position, :draws, :log_ratios, :resampled),
        numbers=(_settings_of(settings, start)..., :n_draws_elbo)), :rng)
end

"""
    pathfinder_start_method(; logdensity, ad_backend, position, rng, ...)
    pathfinder_start_method(; value_and_gradient, position, rng, control = (), init_radius = 2, n_paths = 4,
                            max_batches = 10, n_draws_elbo = 1, history_length = 6, max_iterations = 100,
                            metric = :diagonal,
                            first_inverse_hessian = :diagonal, scalar_path = true, first_step = 1,
                            sufficient_increase = 1e-4, curvature = 0.9, max_trials = 64,
                            gradient_tolerance = sqrt(eps), relative_tolerance = 100eps, max_tries = 100)

The start of a chain from Pathfinder as a `SamplerTransition`: a point and a first diagonal metric, by the rules of
WarmupHMC's default start. One text is interpreted by `run!`, compiled by `prepare_julia`, emitted as a JAX module
by `jax_source` and as C++ by `cpp_source`. `value_and_gradient(position, control)` returns the log density and its
gradient, and `rng = random_stream(key)` is the stream of every draw. A call takes its stream as
`rng = random_stream(key)` or one key from a Julia generator, `transition!(prepared, generator)`.

To have the method take the gradient, give a `logdensity` kernel and `ad_backend` in place of
`value_and_gradient`, as for [`hamiltonian_monte_carlo`](@ref). The model's data go in `control`.

`n_paths` paths of [`pathfinder_method`](@ref) run one after another, each from a point drawn uniformly from
`[-init_radius, init_radius]` in every coordinate ([`finite_start_method`](@ref), with its `max_tries`). Each path
proposes a start:

- **The point** is the draw that the ELBO of its best Gaussian was taken from. Where the log density or its gradient
  is not finite there, up to ten new draws are taken from the same Gaussian, and where all of them fail the point is
  the iterate of that Gaussian.
- **The metric** is the diagonal of that Gaussian's covariance.
- **A Gaussian that is far too wide is refused.** The draw shows it where the log density there is more than
  `10 * (length(position) + 10)` below the one at the iterate. The path shows it where the Gaussian's variance along
  a change of the gradient is more than `1e8` times the one that a step of the path measured there, among the steps
  that its `history_length` pairs span. This is what a path gives for scales such as `1e-12` beside `0.5`.
- **A second path then runs** from the same point, in the units that the first one measured: for each coordinate
  `(var(position) / var(gradient))^(1/4)` over the last `history_length + 1` iterates, which is the standard deviation
  of a Gaussian target of independent coordinates. Its draw and its metric are taken back to the target's
  coordinates. Where its Gaussian is refused as well, the start is the iterate of the first one, with the squares of
  the units as the metric.
- **A path gives no start** where it has no iterate after its first point.

The chain gets the start of the path with the largest ELBO. Where no path gives one, `n_paths` new ones run, and at
most `max_batches` such batches do.

With `init_radius = nothing` the start is made from the `position` of the call, by one path. Where that path gives
no start, as from a maximum of the log density, another one runs from `position .+ 0.05 .* z` and then one from
`position .+ z`, with standard normal numbers `z`; where these give none either, the chain starts at `position`
itself with a unit metric. `n_paths`, `max_batches` and `max_tries` belong to the uniform points and are no inputs
of such a method.

The results are

- `position` and `inverse_mass`, the point and the variances of the metric, for a warm-up's state or a sampler;
- `usable`, whether they are a start. It is false where all batches failed, and for a given `position` that is not
  finite, or where the log density or its gradient is not. `position` is then the one of the call and `inverse_mass`
  is one in every coordinate. **Nothing is raised for it:** ask for it before you use the start;
- `elbo` of the path that gave the start, `-Inf` where its ELBO was not finite and where a given `position` is
  itself the start;
- `batches`, how many ran, and with a given `position` how many points a path ran from;
- `refused`, how many paths gave a Gaussian that was refused, so that a second path ran;
- `evaluations`, how often `value_and_gradient` was called in all;
- `rng`, the stream after the draws.

With `metric=:pathfinder` the start also returns the winning Gaussian's factor C. Its covariance is C Cᵀ.
`pf_unit` scales the outside of the product and `pf_scale` the inside. The columns of `pf_along` and
`pf_across` describe the successive rank-one updates, with determinants `pf_gain`.
`pf_active` is false for a diagonal fallback or when the updates together could lose
a direction in the working precision. In the units of the initial diagonal, the product
of their reciprocal condition numbers must exceed three times machine epsilon.
In either case the position and the marginal variances in `inverse_mass` are unchanged.
With `max_reflections=0`, a warm-up uses a valid factor until its first restart and a refitted diagonal after it.
With reflections enabled the factor stays eligible at later restarts even after another frame wins
([`warmuphmc_prototype`](@ref)).
The default `metric=:diagonal` omits these additional fields.

One ELBO draw for each iterate, the default, is enough to choose a path: for a draw from any Gaussian the logarithm
of the density ratio exceeds the logarithm of the target's mass by `t` with a probability of at most `exp(-t)`, so a
path that ended far from the mass does not win by luck.

The element type of `position` is `Float64` or `Float32`; the start draws vectors of that type. `history_length`,
`first_inverse_hessian`, `scalar_path` and whether the points are drawn are fixed when the method is built. The
other settings are inputs of the transition, and `run!` and `transition!` hold them to what this constructor asks,
as [`lbfgs_method`](@ref) does. A prepared call lends its result arrays, as that one does.
"""
function pathfinder_start_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        position::AbstractVector{T}, rng, control=(), init_radius=2, metric::Symbol=:diagonal,
        n_paths::Union{Nothing,Integer}=nothing, max_batches::Union{Nothing,Integer}=nothing,
        max_tries::Union{Nothing,Integer}=nothing, n_draws_elbo::Integer=1, history_length::Integer=6,
        max_iterations::Integer=100, first_inverse_hessian::Symbol=:diagonal, scalar_path::Bool=true, first_step=1,
        sufficient_increase=1e-4, curvature=0.9, max_trials::Integer=64,
        gradient_tolerance=sqrt(eps(eltype(position))),
        relative_tolerance=100eps(eltype(position))) where {T<:Union{Float32,Float64}}
    joint = _method_target("pathfinder_start_method", value_and_gradient, logdensity, ad_backend, T, typeof(control))
    q = Vector{T}(position)
    settings = _lbfgs_settings(T, q, history_length, max_iterations, max_trials, first_step, sufficient_increase,
        curvature, gradient_tolerance, relative_tolerance)
    diagonal = _first_is_diagonal(first_inverse_hessian)
    # The stream's vectors of draws have the element type of the position in both precisions.
    _check_stream(Float64, rng, "a start from Pathfinder")
    _check_settings((; n_draws_elbo))
    drawn = !isnothing(init_radius)
    batched = (; n_paths, max_batches, max_tries)
    drawn || all(isnothing, values(batched)) || throw(ArgumentError("`init_radius = nothing` starts from " *
        "`position`: one path, and a given `$(findfirst(!isnothing, batched))` belongs to points that are drawn"))
    start = drawn ? (; init_radius, n_paths=something(n_paths, 4), max_batches=something(max_batches, 10),
        max_tries=something(max_tries, 100)) : (;)
    _check_settings(start)
    start = drawn ? (; init_radius=T(init_radius), n_paths=Int(start.n_paths), max_batches=Int(start.max_batches),
        max_tries=Int(start.max_tries)) : (;)
    numbers = (; settings..., start..., n_draws_elbo=Int(n_draws_elbo))
    save_factor = _pf_enabled(metric)
    columns = save_factor ? _pf_columns(T, length(q), Int(history_length)) : (;)
    result = save_factor ? (:pf_active, :pf_unit, :pf_scale, keys(columns)...) : ()
    chain = compile_state_transition(
        (_lbfgs_path, _pathfinder, _chain_start, (drawn ? (_batched_start, _finite_start) : ())...,
            (save_factor ? (_start_factor,) : ())...),
        drawn ? :start_anywhere! : :start_at_point!, (; position=q, control, numbers..., rng, columns...);
        bindings=(; target=_sampler_binding(:value_and_gradient, joint)),
        constants=(; diagonal, scalar_path, history_length=Int(history_length),
            span_length=Int(history_length) + 1, chain_start=true, random_start=drawn, save_factor),
        hints=(; target=_LikeEntry(:position, (zero(T), q))),
        outputs=(:position, :inverse_mass, :usable, :elbo, :batches, :refused, :evaluations, :rng, result...))
    draws_from(_checks_entry(chain, _check_settings; sized=(:position, keys(columns)...), numbers=keys(numbers)), :rng)
end

"""
    write_pathfinder_starts(directory, prototype; runtime_checks = :checkify)

Load the printer first (`using ReactiveKernelsJAX`).

Write the starts from Pathfinder of a `WarmupHMCBundle` beside its `method.py`, for the position and the control of
`prototype` ([`warmuphmc_prototype`](@ref)). `start.py` is [`pathfinder_start_method`](@ref) from points that it
draws, and `start_at_point.py` the one from a point that is given, each with its default settings. The runner binds
the bundle's model to them, as it does to `method.py`.

The result is what the bundle's `export.json` holds under the name `pathfinder`: for each file the inputs of its
module, but for `position`, `control` and `rng`, which the runner gives. An input is described as
[`warmuphmc_state_spec`](@ref) describes a quantity of a chain.

`export_brm_method` calls this. Who writes a bundle by hand calls it too, or leaves it out: such a bundle runs with
`init="start"`. The runner maps the modules over chains, so they are written with `runtime_checks = :checkify`, as
`method.py` must be.
"""
function write_pathfinder_starts(directory, prototype::NamedTuple; runtime_checks=:checkify)
    _need_back_end(:jax, :write_pathfinder_starts)
    mkpath(directory)
    target = BlackBoxKernel(:value_and_gradient;
        native=NativeBinding((q, control) -> throw(ArgumentError("bind the model to value_and_gradient"))))
    start(; settings...) = pathfinder_start_method(; value_and_gradient=target, prototype.position,
        prototype.control, rng=random_stream(0), metric=_pf_metric_of(prototype), settings...)
    Dict(map(("start.py" => start(), "start_at_point.py" => start(; init_radius=nothing))) do (name, method)
        write(joinpath(directory, name), jax_source(method; runtime_checks))
        name => [merge((; name=String(n)), _whmc_spec_value(x)) for (n, x) in pairs(method.inputs)
            if n ∉ (:position, :control, :rng)]
    end)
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
        hints=(; importance_weights=_LikeEntry(:log_ratios, (zero(ratios), 0.0, 0.0))),
        outputs=(:resampled, :log_weights, :pareto_shape, :effective_size, :rng))
    draws_from(_checks_entry(again; sized=(:log_ratios, :resampled)), :rng)
end
