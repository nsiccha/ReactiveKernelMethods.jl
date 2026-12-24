# The adaptation rules of the shipped warm-ups. Each is written once, as a state
# with its own updates. A warm-up holds one inside its chain state,
#
#     da = dual_averaging(; target=target_acceptance)
#
# calls its updates on it, `fit!(da, acceptance_rate)`, and reads its fields,
# `da.step`. The chain carries the instance's own fields under its name: `da_m`.

# A rule that a package can take is a file of plain functions: no module, no
# `using`, no macro of this package. The package takes such a file with
# `@traceable` on each definition, so that a kernel can call the functions and
# every form of a method is printed from the one text. A docstring stays on
# its definition. Anything but a function definition is refused.
#
# Whether Revise keeps this wrapper when such a file is edited in a running
# session is not checked: start a new Julia process after an edit of one.
function _traceable_text(x)
    Meta.isexpr(x, :macrocall) && x.args[1] == GlobalRef(Core, Symbol("@doc")) &&
        return Expr(:macrocall, x.args[1:end-1]..., _traceable_text(x.args[end]))
    Meta.isexpr(x, :function, 2) || (Meta.isexpr(x, :(=), 2) && Meta.isexpr(x.args[1], (:call, :where))) ||
        throw(ArgumentError("a rule that a package can take holds function definitions alone; got `$x`"))
    Expr(:macrocall, Symbol("@traceable"), LineNumberNode(@__LINE__, Symbol(@__FILE__)), x)
end

# Dual averaging's arithmetic: `dual_averaging_restart`, `dual_averaging_update`,
# `dual_averaging_update_used` and `dual_averaging_averaged_step_size`, over the
# record of its state.
include(_traceable_text, "dual_averaging.jl")

# Dual averaging of the logarithm of a step size towards the acceptance rate
# `target` (Hoffman and Gelman 2014, section 3.2.1), as a state. `mu` is the
# point the iterates shrink to, `m` the iteration, `hbar` the averaged
# acceptance error, `log_step` the step of the next transition and
# `log_step_bar` the average that gives the step size to keep. The arithmetic
# is that of `dual_averaging.jl`, which each update calls: the text is written
# once, and a kernel over a record, which cannot hold a state, calls the same
# functions (`nuts_segment.jl`).
#
# An update gives the function the fields as one record, written in the call
# with each field's name, and takes the fields of what it returns. A record
# under a name of its own would be one more value that the state keeps.
#
# `average` is the step size to keep, by the text's own function. A state that
# no update has moved since its restart gives the step size it was restarted
# from, and not `exp(0)`: a chain that reads `average` before the first `fit!`
# of an epoch goes on with the step size it had (`warmuphmc_method` with a
# `stepsize_adaptation_limit` of 0 or 1). The rule is said in that function
# alone, so every chain that holds this state has it, and so has a package
# that calls the function on a record of its own.
#
# `t` is the iteration as a float. The functions compute it for themselves;
# the state keeps it under its name, as it did when the arithmetic stood here.
# A name that a held state keeps is one that an extension cannot use for a
# value of its own (`da_t` in a warm-up, kernel_extensions.jl), so a state does
# not lose one because its arithmetic moved.
@kernel dual_averaging(mu, m, hbar, log_step, log_step_bar; target,
        gamma=oftype(target, 0.05), t0=10, kappa=oftype(target, 0.75)) = begin
    step = exp(log_step)
    average = dual_averaging_averaged_step_size(
        (; mu = mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar))

    # Start again from `step_size`: the iterates shrink to ten times it.
    restart!(step_size) = begin
        (; mu, m, hbar, log_step, log_step_bar) = dual_averaging_restart(step_size)
    end

    # One transition's acceptance rate. This is Stan's update as DynamicHMC and
    # WarmupHMC run it: the restart was iteration one, so the first update is
    # iteration two, and the average takes the step this update proposes.
    fit!(acceptance) = begin
        (; m, hbar, log_step, log_step_bar) = dual_averaging_update(
            (; mu = mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar),
            acceptance, target, gamma, t0, kappa)
        t = oftype(hbar, m)
    end

    # The same update as BlackJAX runs it. It differs in two places: the first
    # update is iteration one, and the average takes the step the transition
    # used, before this update moves it.
    fit_used!(acceptance) = begin
        t = oftype(hbar, m)
        (; m, hbar, log_step, log_step_bar) = dual_averaging_update_used(
            (; mu = mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar),
            acceptance, target, gamma, t0, kappa)
    end
end
# What a chain carries for it before the first restart, by its own names.
_dual_averaging_fields(::Type{T}) where {T} =
    (; mu=zero(T), m=1, hbar=zero(T), log_step=zero(T), log_step_bar=zero(T))

# What the chain of `warmuphmc_method` uses of the step-size rule it holds. A
# state that gives these can be held in place of `dual_averaging` (not public
# yet, kernel_extensions.jl).
#
#   - `inputs`: the chain gives the target acceptance rate as `target`.
#   - `offered`: a header may also name `epoch_transitions`, the number of
#     transitions done in the window so far (0 in the first `fit!` of a window;
#     in the `restart!` that closes a window, still that window's count), and
#     `restarts`, the number of windows closed, the closing one included.
#   - `updates`: `restart!(step_size)` starts the rule again from a step size,
#     and `fit!(acceptance)` tells it the acceptance rate of one transition. An
#     update writes the rule's own values and not what it is told. A rule may
#     hold a state in its own text, also `dual_averaging` itself, give it of
#     the rule's own values to keep, and call its updates from its own.
#   - `values`: the chain reads the step size of the next transition (`step`)
#     and the one to keep (`average`).
#
# Every other input of the rule is its own: the prototype carries it as
# `da_<name>`. The text of the rule names nothing else of the chain. A binding
# under the name `dual_averaging` stands for this state, so anything bound there
# is a state. The fixed-metric chain (fixed.jl) holds the same rule and calls
# `fit_used!` too; it has no such door, and its promise would name that update.
const _STEP_SIZE_RULE = (; inputs=(:target,), offered=(:epoch_transitions, :restarts),
    updates=(; restart! = 1, fit! = 1), values=(:step, :average))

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

# One coordinate of `count` values from their sum and their sum of squares,
# both taken less a shift: the mean, and the corrected standard deviation, which
# is NaN below two values.
@traceable _sums_mean(count, shift, total) = shift + total / oftype(total, count)
@traceable function _sums_sd(count, total, squares)
    k = oftype(total, count)
    variance = (squares - total * total / k) / (k - 1)
    ifelse(count > 1, sqrt(max(variance, zero(total))), oftype(total, NaN))
end

# The other running moments of the warm-ups: the sum of the values a recorder
# holds and of their squares, coordinate by coordinate. Unlike Welford's, these
# can give a value back. Both sums are of the values less `shift`, the first
# value taken, so that they do not cancel when every value is far from zero.
# `count` is how many values the sums hold. Whoever holds the sums counts them,
# because a recorder that gives values back counts in its own way.
@kernel shifted_sums(shift, total, squares; count) = begin
    mean = _sums_mean.(count, shift, total)
    sd = _sums_sd.(count, total, squares)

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

# How many of the values a recorder holds lie above zero and how many below,
# coordinate by coordinate. Like the sums, the counts can give a value back,
# which a running minimum or maximum cannot. A zero is in neither count, so a
# coordinate whose values all lie on one side, zeros included, has one count
# at zero.
@kernel sign_counts(above, below) = begin
    add!(x) = begin
        above = above .+ ifelse.(x .> 0, 1, 0)
        below = below .+ ifelse.(x .< 0, 1, 0)
    end
    # Take `x` in where `adds` holds, and `old` out where `drops` holds.
    replace!(x, adds, old, drops) = begin
        above = above .+ ifelse.(adds, ifelse.(x .> 0, 1, 0), 0) .-
            ifelse.(drops, ifelse.(old .> 0, 1, 0), 0)
        below = below .+ ifelse.(adds, ifelse.(x .< 0, 1, 0), 0) .-
            ifelse.(drops, ifelse.(old .< 0, 1, 0), 0)
    end
    empty!() = begin
        above = zero(above)
        below = zero(below)
    end
end

# The scale rule of the diagonal metric, for one coordinate of a window of
# positions and gradients: sqrt(sd(position) / sd(gradient)). In a Gaussian
# with standard deviation `s` the positions spread by `s` and the gradients by
# `1 / s`, so the rule gives `s`. `_is_scale` says whether an estimate is a
# scale: finite and not below the smallest normal number. A window of fewer
# than two points, a spread of zero and a spread that is not finite all fail it.
@traceable _spread_scale(position_sd, gradient_sd) = sqrt(max(position_sd / gradient_sd, zero(position_sd)))
@traceable _is_scale(estimate) = isfinite(estimate) & (estimate >= floatmin(typeof(estimate)))

# The rule as a warm-up holds it, on the spreads of two `shifted_sums`:
#
#     q = shifted_sums(; count=n)
#     g = shifted_sums(; count=n)
#     fit = diagonal_scale(q.sd, g.sd, scales)
#
# `fit.scale` is the new scale of every coordinate, and `fit.skipped` says
# which coordinates the window did not determine. A skipped coordinate keeps
# its `previous` scale, so the result is never zero, NaN or an exception. The
# spreads are in whatever frame their values were added in.
@kernel diagonal_scale(position_sd, gradient_sd, previous) = begin
    estimate = _spread_scale.(position_sd, gradient_sd)
    skipped = .!_is_scale.(estimate)
    scale = ifelse.(skipped, previous, estimate)
end
# The same from positions alone: the scale is sd(position).
@kernel position_scale(position_sd, previous) = begin
    skipped = .!_is_scale.(position_sd)
    scale = ifelse.(skipped, previous, position_sd)
end

# The scale of one coordinate from a window of positions and gradients, as
# WarmupHMC's `update_loss!(::Diagonal, …)` computes it (`src/MatrixExpressions.jl`,
# lines 489 to 519 at WarmupHMC 0.3.54). Its inputs are per coordinate: the
# spread of the positions `s1` and of the gradients `s2`, the mean gradient,
# how many gradients lie above and below zero, and the previous scale `old`.
#
#     ordinary window     sqrt(s1 / s2), the shared rule, with the loss s1 * s2
#     one-sided window    tail / abs(mean_g), where that is the smaller scale
#     constant gradient   tail / abs(mean_g)
#     positions at rest   max(old, 1 / s2)
#
# `tail` is `sqrt(2)`: under a Laplace tail the slope is constant, and
# `sqrt(2) / abs(slope)` is that distribution's standard deviation. A window is
# one-sided when no gradient lies above zero or none below; roundoff or slight
# curvature then gives the gradients a spread that says nothing about the
# scale. An estimate that is not finite or underflows is not usable, and the
# coordinate keeps `old`. The loss is `Inf` wherever the window does not
# determine the scale by its two spreads. `limited` says where the slope set
# the scale.
@traceable function _diagonal_scale(s1, s2, mean_g, above, below, old, tail)
    T = eltype(old)
    slope_scale = tail ./ abs.(mean_g)
    curvature_scale = _spread_scale.(s1, s2)
    constant = s2 .== 0
    at_rest = (s2 .!= 0) .& (s1 .== 0)
    one_sided = (above .== 0) .| (below .== 0)
    use_slope = isfinite.(s1) .& (slope_scale .< curvature_scale) .& one_sided
    ordinary = ifelse.(use_slope, slope_scale, curvature_scale)
    moved = ifelse.(at_rest, max.(old, 1 ./ s2), ordinary)
    estimate = ifelse.(constant, slope_scale, moved)
    usable = _is_scale.(estimate)
    determined = usable .& (s2 .!= 0) .& (s1 .!= 0)
    (; scale=ifelse.(usable, estimate, old), usable,
       loss=ifelse.(determined, s1 .* s2, convert(T, Inf)),
       limited=ifelse.(constant, usable, usable .& (s1 .!= 0) .& use_slope))
end

# How far the log density of a run of retained draws is still rising: the mean
# over its second half less the mean over its first half, in units of
# `sqrt(dimension / 2)`, the standard deviation of the log density of a Gaussian
# of that dimension (WarmupHMC's `_log_density_rise`,
# `src/adaptive_warmup_mcmc.jl`, line 1528 at WarmupHMC 0.3.54). Positive when
# rising. How often a warm-up restarts on it belongs to the warm-up.
@traceable _log_density_rise(first_mean, second_mean, dimension) =
    (second_mean - first_mean) / sqrt(oftype(first_mean, dimension) / 2)

# Whether a change of coordinates and its way back return every model
# coordinate: `before` and `after` are the same point's model coordinates, and
# each must be finite and agree within `tolerance`, absolutely or relative to
# the larger of the two (WarmupHMC's `_roundtrip_failure`,
# `src/Reparametrizations.jl`, line 1929 at WarmupHMC 0.3.54, where the
# tolerance is `sqrt(eps)`). Each coordinate is compared on its own, so that a
# large coordinate cannot hide the loss of a small one: a tiny group effect
# added to a large location can round away entirely.
@traceable function _roundtrip_holds(before, after, tolerance)
    bound = max.(tolerance, tolerance .* max.(abs.(before), abs.(after)))
    all(isfinite.(before) .& isfinite.(after) .& (abs.(before .- after) .<= bound))
end
