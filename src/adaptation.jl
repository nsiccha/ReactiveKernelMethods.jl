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
#     update writes the rule's own values and not what it is told.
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
