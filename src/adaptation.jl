# The adaptation rules of the shipped warm-ups. Each is written once, as a state
# with its own updates. A warm-up holds one inside its chain state,
#
#     da = dual_averaging(; target=target_acceptance)
#
# calls its updates on it, `fit!(da, acceptance_rate)`, and reads its fields,
# `da.step`. The chain carries the instance's own fields under its name: `da_m`.

# Dual averaging of the logarithm of a step size towards the acceptance rate
# `target` (Hoffman and Gelman 2014, section 3.2.1). `mu` is the point the
# iterates shrink to, `m` the iteration, `hbar` the averaged acceptance error,
# `log_step` the step of the next transition and `log_step_bar` the average
# that gives the step size to keep.
@kernel dual_averaging(mu, m, hbar, log_step, log_step_bar; target,
        gamma=oftype(target, 0.05), t0=10, kappa=oftype(target, 0.75)) = begin
    step = exp(log_step)
    average = exp(log_step_bar)

    # Start again from `step_size`: the iterates shrink to ten times it.
    restart!(step_size) = begin
        mu = log(oftype(step_size, 10)) + log(step_size)
        m = 1
        hbar = zero(step_size)
        log_step = log(step_size)
        log_step_bar = zero(step_size)
    end

    # One transition's acceptance rate. This is Stan's update as DynamicHMC and
    # WarmupHMC run it: the restart was iteration one, so the first update is
    # iteration two, and the average takes the step this update proposes.
    fit!(acceptance) = begin
        m += 1
        t = oftype(hbar, m)
        hbar += (target - acceptance - hbar) / (t + t0)
        log_step = mu - sqrt(t) / gamma * hbar
        log_step_bar += t^(-kappa) * (log_step - log_step_bar)
    end

    # The same update as BlackJAX runs it. It differs in two places: the first
    # update is iteration one, and the average takes the step the transition
    # used, before this update moves it.
    fit_used!(acceptance) = begin
        t = oftype(hbar, m)
        hbar += (target - acceptance - hbar) / (t + t0)
        log_step_bar += t^(-kappa) * (log_step - log_step_bar)
        log_step = mu - sqrt(t) / gamma * hbar
        m += 1
    end
end

# Welford's running mean of vectors and sum of the outer products of their
# deviations from it. After `n` values `m2 / (n - 1)` is the sample covariance.
@kernel welford(n, mean, m2; eye) = begin
    # Stan's estimate for a metric: the sample covariance shrunk towards 0.001 I.
    weight = oftype(m2[1, 1], n)
    regularized = (weight / ((weight + 5) * (weight - 1))) .* m2 .+
        (oftype(weight, 0.005) / (weight + 5)) .* eye

    fit!(x) = begin
        n += 1
        delta = x .- mean
        mean = mean .+ delta ./ n
        m2 = m2 .+ (x .- mean) * transpose(delta)
    end
    reset!() = begin
        n = 0
        mean = zero(mean)
        m2 = zero(m2)
    end
end

# Welford's running means of positions and of their gradients, with the sums of
# squares about them, coordinate by coordinate. `n` counts the observations in
# the moments' floating-point type.
@kernel diagonal_moments(n, mean_q, ssq_q, mean_g, ssq_g; metric) = begin
    # WarmupHMC's diagonal metric gives a coordinate's position and gradient
    # the same spread: sd(position) / sd(gradient), a Gaussian coordinate's own
    # variance. `refit` keeps `metric` where that estimate is not usable.
    variance = sqrt.(ssq_q ./ ssq_g)
    refit = ifelse.(isfinite.(variance) .& (variance .> 0), variance, metric)
    # WarmupHMC's test of `metric` (`_linear_restart_condition` over
    # `_halo_restart_scales!`): in the frame of `metric` a coordinate has the
    # scale sqrt(variance / metric), and the condition is the largest scale
    # over the smallest. A metric that fits gives scales of about one. There is
    # no condition, written as infinity, before the second observation or when
    # a scale is not positive and finite.
    scale = sqrt.(variance ./ metric)
    usable = isfinite.(scale) .& (scale .> 0)
    condition = ifelse(all(usable) & (n >= 2), maximum(scale) / minimum(scale), oftype(n, Inf))

    fit!(q, g) = begin
        n += 1
        dq = q .- mean_q
        dg = g .- mean_g
        mean_q = mean_q .+ dq ./ n
        mean_g = mean_g .+ dg ./ n
        ssq_q = ssq_q .+ dq .* (q .- mean_q)
        ssq_g = ssq_g .+ dg .* (g .- mean_g)
    end
    reset!() = begin
        n = zero(n)
        mean_q = zero.(mean_q)
        ssq_q = zero.(ssq_q)
        mean_g = zero.(mean_g)
        ssq_g = zero.(ssq_g)
    end
end

# The other running moments of the warm-ups: the sum of the values a recorder
# holds and of their squares, coordinate by coordinate. Unlike Welford's, these
# can give a value back. Both sums are of the values less `shift`, the first
# value taken, so that they do not cancel when every value is far from zero.
@kernel shifted_sums(shift, total, squares) = begin
    start!(x) = begin
        shift = x
    end
    add!(x) = begin
        delta = x .- shift
        total = total .+ delta
        squares = squares .+ delta .* delta
    end
    # Take `x` in where `adds` holds, and `old` out where `drops` holds.
    replace!(x, adds, old, drops) = begin
        added = ifelse.(adds, x .- shift, zero(shift))
        dropped = ifelse.(drops, old .- shift, zero(shift))
        total = total .+ added .- dropped
        squares = squares .+ added .* added .- dropped .* dropped
    end
    empty!() = begin
        total = zero(total)
        squares = zero(squares)
    end
end
