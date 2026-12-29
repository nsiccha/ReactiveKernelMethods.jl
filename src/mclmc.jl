# Microcanonical Langevin Monte Carlo (MCLMC) and its tuning.
#
# The chain is a position x and a unit direction u in d dimensions. It moves at
# unit speed, and the gradient of the log density turns its direction:
#
#     dx/dt = u,    du/dt = (I - u u') ∇log p(x) / (d - 1),
#
# with a noise on the direction that keeps it a unit vector. The position's
# stationary law is the target p, for every strength of the noise (Robnik and
# Seljak 2023, arXiv:2303.18221, eq. 1 and 11, theorems 1 to 3). A step
# integrates the two deterministic parts in turn, as a symmetric splitting
# (splitting.jl), and nothing accepts or rejects it: the step size is the one
# source of bias.
#
# The energy that the exact flow conserves is
#
#     E = (d - 1) log w - log p(x),
#
# where w is the weight that the direction's equation carries along (Robnik,
# De Luca, Silverstein and Seljak 2023, arXiv:2212.08549, eq. 8 and 16; that
# paper writes d where the later one has d - 1). Only its change over a step is
# read, so the phase point holds `kinetic`, the change of (d - 1) log w since
# the step began.
#
# With a diagonal `scale` s the flow runs in the coordinates y = x ./ s, in
# which the gradient is s .* ∇log p(x).

@kernel microcanonical_phasepoint(position, direction, kinetic, scale, control, target) = begin
    logdensity, gradient = target(position, control)
    energy = kinetic - logdensity
end

# The drift: the position moves along the direction for the time `step_size`.
@kernel microcanonical_drift!(z; step_size) = begin
    z.position = z.position .+ step_size .* z.scale .* z.direction
end

# The kick: the direction turns towards the gradient for the time `step_size`,
# on the sphere. With e the unit vector along the gradient, c = e'u and
# δ = step_size |gradient| / (d - 1), the flow of du/dt = (I - u u') ∇log p / (d - 1)
# is (arXiv:2212.08549, eq. 16)
#
#     u  <-  (u + (sinh δ + c (cosh δ - 1)) e) / (cosh δ + c sinh δ),
#
# a unit vector again, and (d - 1) log w grows by (d - 1) log(cosh δ + c sinh δ).
# Both are written below with every term multiplied by 2 exp(-δ), so that a
# large δ gives no overflow and a small one loses no digits:
# `near` is 1 - exp(-δ) and `far` is 1 - exp(-2δ).
# A step backwards in time turns the direction away from the gradient: it is
# the same flow for the time -step_size towards -e. Where the gradient is zero
# the direction stays.
#
# For a large δ straight against the direction the sum is zero, and rounding can
# put it a last place below. There `log1p` is a `DomainError` in Julia, a failed
# runtime check in JAX and an error status in C++, each of which ends the call.
# So the argument stops at -1: the kinetic energy is then -Inf, and the step is
# not taken.
@kernel microcanonical_kick!(z; step_size) = begin
    force = z.scale .* z.gradient
    strength = sqrt(dot(force, force))
    freedom = length(z.position) - 1
    turn = abs(step_size) * strength / freedom
    toward = ifelse(strength > 0, sign(step_size) / strength, zero(strength)) .* force
    cosine = dot(toward, z.direction)
    near = -expm1(-turn)
    far = -expm1(-2 * turn)
    z.direction = (2 * (1 - near) .* z.direction .+ (far + cosine * near * near) .* toward) ./ (2 - far * (1 - cosine))
    z.kinetic += freedom * (turn + log1p(max(-far * (1 - cosine) / 2, -one(far))))
end

# The partial refresh of the direction for the time `duration`: the direction
# takes a normal noise and is made a unit vector again,
#
#     u  <-  (u + ν noise) / |u + ν noise|,    ν = sqrt((exp(2 duration / L) - 1) / d),
#
# with L the `decoherence_length`: after the time t the direction remembers
# its start by the factor exp(-t / L) (arXiv:2212.08549, eq. 27 to 30). The
# vector below is u + ν noise times exp(-duration / L), which is the same
# direction and stays finite for every L: an infinite L leaves the direction
# as it is, and a vanishing L replaces it by the noise's direction.
@kernel partial_refresh!(z; duration, decoherence_length, noise) = begin
    rate = duration / decoherence_length
    turned = exp(-rate) .* z.direction .+ sqrt(-expm1(-2 * rate) / length(z.position)) .* noise
    z.direction = turned ./ sqrt(dot(turned, turned))
end

# A chain starts where the target and its gradient are finite. From any other
# start no step is ever taken, as the energy error of each is NaN or infinite,
# and the chain stands still. So the text of each method begins with this
# function, which returns the step size of a chain that can start and throws
# for another. It hands a value on because a result that nothing reads would
# leave the text, and the refusal with it.
#
# It stands in the text because a build never evaluates a target: only a run
# finds the value. It is an `ArgumentError` on the interpreter and in compiled
# Julia; the JAX module raises it as its runtime checks do, and the C++ function
# returns the status 1. The words are a constant of the text, so they hold no
# number. Where the entry holds the target (`cached`), `_mclmc_entry` refuses it
# before the text runs, and gives the number.
@traceable function _from_finite_start(step_size, logdensity, finite_gradient)
    isfinite(logdensity) || throw(ArgumentError(
        "the log density at the start is not finite, and an MCLMC chain never leaves such a position; give another start"))
    finite_gradient || throw(ArgumentError(
        "the gradient at the start is not finite, and an MCLMC chain never leaves such a position; give another start"))
    step_size
end

# One MCLMC step: half a refresh, a step of the splitting, half a refresh
# (Robnik, Cohn-Gordon and Seljak, arXiv:2412.08876, eq. 5; arXiv:2212.08549
# refreshes once, after the step: the direction then keeps the same share,
# exp(-step_size / L) a step). It returns the energy error of the splitting's
# step, which the refreshes do not change.
#
# No accept step follows. One case is refused all the same: where the energy
# error is not finite (the target is not finite at the new position, or a
# number overflowed), the position stays where it was, and the second half of
# the refresh still turns the direction. The papers say nothing of this case.
@kernel mclmc!(z; rng = nothing, step_size, decoherence_length, kicks, drifts,
        noise_before = randn(rng, length(z.position)), noise_after = randn(rng, length(z.position))) = begin
    partial_refresh!(z; duration = step_size / 2, decoherence_length, noise = noise_before)
    z.kinetic = zero(step_size)
    z0 = copy(z)
    symmetric_splitting!(z; kick! = microcanonical_kick!, drift! = microcanonical_drift!, step_size, kicks, drifts)
    energy_error = z.energy - z0.energy
    isfinite(energy_error) || copy!(z, z0)
    partial_refresh!(z; duration = step_size / 2, decoherence_length, noise = noise_after)
    return energy_error
end

# The step as a method: the start is looked at once, and then one step is run.
# The tuning looks at its start itself and calls the step alone, whose starts
# are then finite by themselves: a step that is taken ends at a finite value,
# and one that is not goes back to where it began.
@kernel mclmc_step!(z; rng, step_size, decoherence_length, kicks, drifts) = begin
    finite_gradient = all(isfinite.(z.gradient))
    step_size = _from_finite_start(step_size, z.logdensity, finite_gradient)
    energy_error = mclmc!(z; rng, step_size, decoherence_length, kicks, drifts)
    return energy_error
end

# ---- The tuning ----------------------------------------------------------
#
# Three stages, each a counted number of steps (arXiv:2212.08549, section 2.6;
# arXiv:2412.08876, section 6.2 and appendix E):
#
# 1. the step size at which the variance of a step's energy error, divided by
#    the dimension, is at its target;
# 2. a diagonal scale from the variances of the positions, and with it the
#    first decoherence length, sqrt(d) in the scale's unit;
# 3. the decoherence length from the effective sample size of the positions.
#
# The step size keeps adapting through all three ("continuously adapted
# throughout the burn-in", appendix E).
#
# Each stage also counts its steps that were not taken. A stage in which many
# failed has fewer positions than its number of steps says, and nothing else
# that the tuning returns shows it.

# The rule of the step size (arXiv:2412.08876, appendix E, eq. 21 to 23 and
# algorithm 1). A splitting of order p has an energy error of the order
# step_size^(p + 1), so the variance of the error per dimension is
# c step_size^q with q = 2 (p + 1), which is the paper's 6 for a scheme of
# order two. One step at the size h, with the error ΔE, estimates
#
#     excess = ΔE^2 / (d target) ≈ c h^q / target,
#
# and the size h* with c h*^q = target obeys h*^-q ≈ excess / h^q. The rule
# averages these estimates and proposes the size (average)^(-1/q). An estimate
# counts with a weight that forgets (the factor (n - 1) / (n + 1) a step, which
# is an average over n = `n_averaged` steps), times a confidence in the
# estimate that is small where the step size it was made at is far from the
# one it proposes: a log-normal weight in the ratio h* / h = excess^(-1/q),
# whose width is the number `trust`.
#
# The paper prints that weight as exp(-(log ξ)^2 / (2 σ^2)) with ξ = excess / h^6,
# which depends on the unit of length; the sentence beside it describes a
# weight that is small for an estimate made at a step size too large or too
# small, which is the unit-free form written here. Its width is the authors'
# code's too: σ = 1.5 in log(h* / h) = -log(excess) / q. Read into the printed
# formula with a unit-free ξ, 1.5 would be the width in log(excess), q times
# narrower.
#
# An energy error that is not finite, of a step that was not taken, counts as
# the excess 2^q: an estimate that proposes half the step size, averaged with
# the others. This is not in the papers.
#
# `rule` is `(; total, weight, target, order, n_averaged, trust)`: the two sums and
# the rule's numbers. The update returns the step size for the next step, and
# the step size given while no estimate has a weight.
@kernel fit_step_size!(rule; energy_error, step_size, dimension) = begin
    power = 2 * (rule.order + 1)
    excess = energy_error * energy_error / (dimension * rule.target)
    excess = ifelse(isfinite(excess), excess, oftype(excess, 2)^power)
    deviation = log(excess) / (power * rule.trust)
    confidence = exp(-deviation * deviation / 2)
    forgetting = (rule.n_averaged - 1) / (rule.n_averaged + 1)
    rule.total = forgetting * rule.total + confidence * excess / step_size^power
    rule.weight = forgetting * rule.weight + confidence
    proposed = ifelse((rule.total > 0) & isfinite(rule.total), (rule.total / rule.weight)^(-1 / power), step_size)
    return proposed
end

# The rule of the scale: the running mean and variance of positions that
# count with a weight each (West's update of weighted moments, 1979).
# `moments` is `(; weight, mean, spread)`, and `spread ./ weight` is the
# variance. With the weight at zero the next position starts the moments anew.
#
# The weight of a position is the step size that led to it: steps of unequal
# sizes sample the path at unequal times, and the time average along the path
# weights each piece by its duration. The papers name the estimate (a
# diagonal preconditioner from a prerun) and give no formula for it.
@kernel fit_moments!(moments; x, weight) = begin
    moments.weight += weight
    delta = x .- moments.mean
    moments.mean = moments.mean .+ (weight / moments.weight) .* delta
    moments.spread = moments.spread .+ weight .* delta .* (x .- moments.mean)
end

# Stage 1: `n` steps, each followed by the rule of the step size.
@kernel tune_step_size!(z, rule; rng, n, step_size, decoherence_length, kicks, drifts) = begin
    failed = 0
    for _ in 1:n
        energy_error = mclmc!(z; rng, step_size, decoherence_length, kicks, drifts)
        failed += ifelse(isfinite(energy_error), 0, 1)
        step_size = fit_step_size!(rule; energy_error, step_size, dimension = length(z.position))
    end
    return step_size, failed
end

# Stage 2: `n` more steps. The positions of its first part give the scale, the
# standard deviation of each coordinate where the steps found one, and the last
# fifth of its steps, at least five, runs at that scale. A step that was not
# taken gives no position. The decoherence length becomes sqrt(d), which is the
# size of a target of unit variances (arXiv:2212.08549, section 2.6).
#
# The flow's unit of length changes with the scale, and the step size with it.
# Coordinate i, with the scale s_i and the standard deviation σ_i, adds to the
# variance of the energy error in proportion to (step_size s_i / σ_i)^q, with q
# the rule's exponent. If the new scale is the standard deviation, the step size
# at the same target is the old one times
#
#     carry = mean((old scale / new scale)^q)^(1 / q),
#
# which the coordinate sets whose scale shrank most. The rule's estimates are
# taken along: each stands for a size to the power -q, so their sum is divided
# by carry^q. Written with logarithms and the largest term taken out, the sum
# does not overflow, and with a scale that is left the carry is exactly 1.
#
# The scale is an estimate, and of positions that are not independent: after a
# short stage the scale of a narrow coordinate can be a fraction of its standard
# deviation, and the size carried over is then too large by the inverse of that
# fraction. A size `c` times too large multiplies the variance of the energy
# error by c^6, and MCLMC has no accept step to remove the bias. So the rule
# goes on for the last fifth of the stage, and the size that the stage returns
# was tried at the new scale (test/mclmc.jl, "the second stage tries the step
# size at the scale it sets"). An estimate that is too large counts with its
# q-th power, so a few steps bring such a size down. The steps are the stage's
# own: no call of the target is added. BlackJAX 1.7.1 does this with steps of
# its own, a third of the stage's number, and leaves the step size as it was
# (read in its source, not run).
#
# The step that sets the scale is one of the loop's, and the loop is one. With a
# loop for each part the program would hold the step twice.
#
# A first part with fewer than ten positions leaves the scale, as one position
# does, so the stage needs fifteen steps to set one. Two positions give a
# coordinate half of its move from the one to the other, which is near zero for
# a coordinate that the direction hardly points along, and at that scale the
# coordinate hardly moves again. Ten is the count from which the standard
# deviation of `n` independent normal draws (divisor `n`) is above half of the
# true one 98 times in 100, by the chi-square distribution; for two draws it is
# 48 times, for five 87.
# The positions of a chain are not independent, so ten is a lower bound for a
# stage that estimates anything, and no length to choose.
#
# Whether the steps found a coordinate's variance is asked inside the line
# that takes the new scale, and has no name of its own. A dotted comparison
# under a name is a `BitVector` in Julia, where the method's example of it is
# a `Vector{Bool}`, and the form that C++ and wasm are printed from refuses a
# name with two types. Asked inside, no array of Booleans is a value of the
# method, and the scale that the line gives is the same.
#
# The root is taken of the variance's size. It is computed for every entry,
# also where the test fails, and Julia raises an error for the root of a
# number below zero, as the C++ form does. A spread can be below zero by a
# last place: where the weights so far are less than 2^-53 of a new one, the
# mean's update can pass the position, and the term that the spread takes is
# then below zero. That needs a step size that grows by sixteen digits in one
# step, which the rule of the step size does not forbid. For a variance that
# is taken, its size is the variance, so no scale changes.
@kernel tune_scale!(z, rule, moments; rng, n, step_size, decoherence_length, kicks, drifts) = begin
    moments.weight = zero(moments.weight)
    moments.spread = zero(moments.spread)
    failed = 0
    last_position = n - max(div(n, 5), 5)
    for i in 1:n
        energy_error = mclmc!(z; rng, step_size, decoherence_length, kicks, drifts)
        failed += ifelse(isfinite(energy_error), 0, 1)
        if isfinite(energy_error)
            fit_moments!(moments; x = z.position, weight = step_size)
        end
        step_size = fit_step_size!(rule; energy_error, step_size, dimension = length(z.position))
        if i == last_position
            variance = moments.spread ./ moments.weight
            enough = i - failed >= 10
            new_scale = ifelse.(enough .& (variance .> 0) .& isfinite.(variance), sqrt.(abs.(variance)), z.scale)
            power = 2 * (rule.order + 1)
            narrowing = log.(z.scale ./ new_scale)
            most = maximum(narrowing)
            carry = exp(most + log(sum(exp.(power .* (narrowing .- most))) / length(z.position)) / power)
            z.scale = new_scale
            rule.total = rule.total / carry^power
            step_size = step_size * carry
            decoherence_length = sqrt(oftype(step_size, length(z.position)))
        end
    end
    # A stage of fewer than six steps has no step that sets the length.
    decoherence_length = sqrt(oftype(step_size, length(z.position)))
    return step_size, decoherence_length, failed
end

# The mean over the coordinates of 1 / n_eff, with n_eff the effective sample
# size of the first `n` columns of `draws`, a coordinate a row. `n` times it
# is the mean number of steps for one effective draw of a coordinate. Each
# coordinate is one chain, not split, with the estimator of
# `effective_sample_size`. A coordinate that did not move is left out, and so
# is one without a finite size; with none left the mean is NaN.
#
# Whether a coordinate moved is read from its positions, the largest above
# the smallest. The estimator asks the same of the values it is given and has
# no size for values that never change, so the two agree. Neither goes by the
# variance: copies of one number can have one by rounding. The mean of sixty
# copies of 0.3 comes out 4e-16 above 0.3, and the variance is 1.5e-31 where
# it should be 0 (test/mclmc.jl has such a coordinate).
#
# Positions that differ in their last places only are counted, and rounding
# sets their size: of sixty copies of 0.3 with one a last place up it is
# 1.04. It takes steps at the sixteenth digit of a position to get there.
@traceable function mean_inverse_effective_sample_size(draws, n)
    V = zeros(size(draws, 2))
    total = 0.0
    counted = 0
    for j in 1:size(draws, 1)
        lowest = draws[j, 1] + 0.0
        highest = draws[j, 1] + 0.0
        for i in 1:n
            x = draws[j, i] + 0.0
            V[i] = x
            lowest = min(lowest, x)
            highest = max(highest, x)
        end
        ess = effective_sample_size(V, 1, n)
        if (highest > lowest) & isfinite(ess) & (ess > 0)
            total = total + 1.0 / ess
            counted = counted + 1
        end
    end
    total / counted
end

# Stage 3: `n` more steps, whose positions are stored in the columns of
# `positions`, at most as many as it has. The stage makes that matrix before
# its first step, of zeros and of the size of `trace`. The method's `trace`
# is read for its size and its element type and is never written: it is an
# input so that the build fixes the size of the storage.
#
# The stage does not fill `trace` itself. A value that an update is told is
# held across the call where the update writes it, and the hold is an
# assignment. The form that C++ and wasm are printed from copies an array at
# every write of a column when an assignment names it, so a stage that filled
# `trace` would copy the whole matrix at each step there. An array that a
# call makes inside the update has no such name and is written in place.
#
# A coordinate with the effective sample size n_eff takes n / n_eff steps for
# one effective draw. The chain forgets its position over the distance of the
# mean of these numbers over the coordinates, and the decoherence length is
# 0.4 of it:
#
#     L = 0.4 (time passed) mean(1 / n_eff).
#
# The time passed stands for step_size n, since the step size still adapts;
# a step that was not taken adds none. The mean is the one of the authors'
# code (BlackJAX 1.7.1, `make_adaptation_L`; read, not run).
# arXiv:2212.08549, eq. 33, as printed has
# L = 0.4 step_size n / mean(n_eff): the harmonic mean of the same
# numbers of steps, which the coordinate that forgets fastest sets, where the
# length has to serve the slow ones. The paper asks for a stage of more than
# ten of these lengths. Without an estimate the decoherence length stays as
# it is.
@kernel tune_length!(z, rule; rng, n, trace, step_size, decoherence_length, kicks, drifts) = begin
    stored = min(n, size(trace, 2))
    positions = zero(trace)
    elapsed = zero(step_size)
    failed = 0
    for t in 1:stored
        energy_error = mclmc!(z; rng, step_size, decoherence_length, kicks, drifts)
        failed += ifelse(isfinite(energy_error), 0, 1)
        elapsed += ifelse(isfinite(energy_error), step_size, zero(step_size))
        positions[:, t] = z.position
        step_size = fit_step_size!(rule; energy_error, step_size, dimension = length(z.position))
    end
    inverse_ess = mean_inverse_effective_sample_size(positions, stored)
    measured = isfinite(inverse_ess) & (inverse_ess > 0)
    decoherence_length = ifelse(measured, oftype(step_size, 0.4) * elapsed * inverse_ess, decoherence_length)
    return step_size, decoherence_length, failed
end

# The tuning: a direction drawn uniformly on the sphere, then the three
# stages. Their lengths are values of the run. A chain does the same amount of
# work whatever it finds, so chains tuned side by side end together.
#
# The target is read once before the first stage, its log density and its
# gradient: the tuning refuses a start where one of them is not finite
# (`_from_finite_start`). Every call evaluates the target there in any case: at
# the first kick, or for the outputs `logdensity` and `gradient` where no stage
# has a step. So the two reads cost no call of the target.
#
# The schedule does not ask for the two reads. A step reads the log density and
# the gradient before it moves the position, and ends with both at hand, so
# without the reads the way into the first stage's loop lacks what the end of a
# round has. The scheduler then computes both before that loop, since every
# path from the loop's head reads them first: a round does, the next stage does,
# and a call without a step returns them (`_compute_earlier!`,
# resolve_method.jl). Either way the target is evaluated once at the start, and
# the scheduled program holds a step once for each stage.
#
# Up to 0.1.95 the two reads stood here for the schedule alone, because the
# scheduler then answered such a loop by setting its first round apart, and
# copied the later stages into both of its exits. test/mclmc.jl counts the
# places at which the program calls the target: seven.
@kernel mclmc_tune!(z; rng, step_size, decoherence_length, kicks, drifts, order, energy_error_target, n_averaged,
        trust, n_step_size, n_scale, n_length, trace, direction = randn(rng, length(z.position))) = begin
    z.direction = direction ./ sqrt(dot(direction, direction))
    rule = (; total = zero(step_size), weight = zero(step_size), target = energy_error_target, order, n_averaged, trust)
    moments = (; weight = zero(step_size), mean = zero(z.position), spread = zero(z.position))
    finite_gradient = all(isfinite.(z.gradient))
    step_size = _from_finite_start(step_size, z.logdensity, finite_gradient)
    step_size, n_step_size_failed = tune_step_size!(z, rule; rng, n = n_step_size, step_size, decoherence_length,
        kicks, drifts)
    step_size, decoherence_length, n_scale_failed = tune_scale!(z, rule, moments; rng, n = n_scale, step_size,
        decoherence_length, kicks, drifts)
    step_size, decoherence_length, n_length_failed = tune_length!(z, rule; rng, n = n_length, trace, step_size,
        decoherence_length, kicks, drifts)
    return step_size, decoherence_length, n_step_size_failed, n_scale_failed, n_length_failed
end

# ---- The methods ---------------------------------------------------------

# What an entry of the two methods must hold, each condition under the name of its input. This is the one place
# that says it. A constructor asks it of its keywords, and every call of `run!` and of `transition!` asks it of
# its entry (`_checks_entry`), the values of the call over those of the build. So a call refuses what the
# constructor refuses, in the same words. A record holds the names that its method has, and a name that it lacks
# is not asked for. The weights of a row are asked of a call alone: where a method is built, `_splitting_row` has
# asked them (`_check_weights`).
#
# `position` is the array that sizes what a method returns, so a call's has the axes of the build's (`sized` of
# `_checks_entry`), and `direction`, `scale` and a cached `gradient` have its length by the conditions below.
# `kicks` and `drifts` size nothing: the text walks the row it is given (`symmetric_splitting!`), so the
# interpreter takes a row with any number of stages, and compiled Julia one with the build's, or any where its
# `data` names both.
#
# Nothing here makes an array, so the check of a compiled call allocates nothing.
#
# The JAX module and the C++ function are not asked. Each takes the numbers it is given, and its caller holds
# them to these conditions. One refusal stands in the text and so in every form: the target at the start is finite
# (`_from_finite_start`).
_is_step_count(n) = n isa Integer && n >= 0
function _mclmc_entry(x::NamedTuple)
    position = x.position
    position isa AbstractVector{Float64} || throw(ArgumentError(
        "MCLMC is written for Float64: the position is a vector of Float64, got $(typeof(position))"))
    d = length(position)
    d >= 2 || throw(ArgumentError("MCLMC needs a position of at least two coordinates: its direction lies on a sphere, got $d"))
    at = findfirst(!isfinite, position)
    isnothing(at) || throw(ArgumentError(
        "position must be finite, as the chain starts there; position[$at] is $(position[at])"))
    if haskey(x, :rng)
        x.rng isa NamedTuple{(:key, :counter),Tuple{Int64,Int64}} || throw(ArgumentError("`rng` is a stream made with " *
            "`random_stream(key)`; a Julia generator goes to `transition!(prepared, rng)`"))
    end
    if haskey(x, :scale)
        scale = x.scale
        scale isa AbstractVector && length(scale) == d || throw(DimensionMismatch("scale must be a vector matching position"))
        all(s -> isfinite(s) && s > 0, scale) || throw(ArgumentError("scale must be finite and positive"))
    end
    # A step size below zero would run the flow backwards, and without the refresh nothing else would stop it.
    if haskey(x, :step_size)
        step_size = x.step_size
        step_size isa Real && isfinite(step_size) && step_size > 0 ||
            throw(ArgumentError("step_size must be finite and positive"))
    end
    if haskey(x, :decoherence_length)
        decoherence_length = x.decoherence_length
        decoherence_length isa Real && decoherence_length > 0 ||
            throw(ArgumentError("decoherence_length must be positive; `Inf` switches the refresh off"))
    end
    if haskey(x, :direction)
        direction = x.direction
        direction isa AbstractVector && length(direction) == d ||
            throw(DimensionMismatch("direction must be a vector matching position"))
        all(isfinite, direction) && any(!iszero, direction) ||
            throw(ArgumentError("direction must be finite and not zero"))
    end
    if haskey(x, :n_step_size)
        _is_step_count(x.n_step_size) && _is_step_count(x.n_scale) && _is_step_count(x.n_length) ||
            throw(ArgumentError("n_step_size, n_scale and n_length are numbers of steps, each an integer of zero " *
                "or more; got $((; x.n_step_size, x.n_scale, x.n_length))"))
    end
    if haskey(x, :energy_error_target)
        target = x.energy_error_target
        target isa Real && isfinite(target) && target > 0 ||
            throw(ArgumentError("energy_error_target must be finite and positive"))
    end
    if haskey(x, :n_averaged)
        n_averaged = x.n_averaged
        n_averaged isa Real && isfinite(n_averaged) && n_averaged > 1 || throw(ArgumentError(
            "n_averaged is the number of steps the rule of the step size averages over, above 1; got $n_averaged"))
    end
    if haskey(x, :trust)
        trust = x.trust
        trust isa Real && isfinite(trust) && trust > 0 || throw(ArgumentError("trust must be finite and positive"))
    end
    if haskey(x, :kicks)
        kicks, drifts = x.kicks, x.drifts
        kicks isa AbstractVector{<:Real} && drifts isa AbstractVector{<:Real} || throw(ArgumentError(
            "kicks and drifts are the weights of a splitting, each a vector of numbers; got $(typeof(kicks)) " *
            "and $(typeof(drifts))"))
        _check_weights(Float64, kicks, drifts)
    end
    haskey(x, :order) && _check_order(x.order)
    # The target at the start, where the entry holds it. The text refuses the same where it evaluates the target.
    if haskey(x, :logdensity)
        logdensity = x.logdensity
        logdensity isa Real && isfinite(logdensity) || throw(ArgumentError("the log density at the start is not " *
            "finite: it is $logdensity, and an MCLMC chain never leaves such a position; give another start"))
    end
    if haskey(x, :gradient)
        gradient = x.gradient
        _sampler_vector(position, :gradient, gradient)
        at = findfirst(!isfinite, gradient)
        isnothing(at) || throw(ArgumentError("the gradient at the start is not finite: gradient[$at] is " *
            "$(gradient[at]), and an MCLMC chain never leaves such a position; give another start"))
    end
    nothing
end

# A step with a cached target is asked, of the names that a call gave, what the other built-in samplers ask: the
# target with the position.
@inline _holds_given(::typeof(_mclmc_entry), entry, updates) = _cached_target_given(entry, updates)

# What both methods hold of a chain, in the types of their text.
function _mclmc_chain(position, scale, rng, step_size, decoherence_length)
    (; position=Vector{Float64}(position), scale=Vector{Float64}(scale), rng,
        step_size=Float64(step_size), decoherence_length=Float64(decoherence_length))
end

"""
    mclmc_method(; logdensity, ad_backend, position, direction, rng, ...)
    mclmc_method(; value_and_gradient, position, direction, rng, step_size, decoherence_length,
                 scale=ones(length(position)), splitting=:minimal_norm, control=(), cached=nothing)

One step of microcanonical Langevin Monte Carlo (MCLMC) as a
[`SamplerTransition`](@ref), one text for `run!`, `prepare_julia`, `jax_source`
and `cpp_source`. The chain is a `position` and a unit `direction`: it moves at
unit speed along the direction while the gradient of the log density turns the
direction, and a noise on the direction makes it forget where it came from
over the `decoherence_length`.

**The chain is biased by its step size.** No accept step follows a step, so
the positions follow a law that differs from the target, by more the larger
`step_size` is. What measures the step size against a target is the variance
of the energy error of a step, divided by the dimension, which
[`mclmc_tuning_method`](@ref) brings to a number you choose; see there for
what that number buys. A chain that needs the target's law exactly needs
another step: `hamiltonian_monte_carlo`, or NUTS (`reactive_nuts_method`).

A step is half a refresh of the direction, one step of the `splitting`
(a row of [`SYMMETRIC_SPLITTINGS`](@ref) by name, or a row of your own) and
the other half of the refresh. It evaluates the target once for each drift of
the row, twice for `:minimal_norm`, and once more at its start unless the
last step's `logdensity` and `gradient` come back in as `cached`. The work is
the same every time: there is no tree and no loop that ends on the data, so
chains stepped side by side stay in step.

- `value_and_gradient(position, control)` returns the log density and its
  gradient. Or give a `logdensity` kernel with `ad_backend`, as for
  [`hamiltonian_monte_carlo`](@ref). The model's data go in `control`.
- `direction` is the chain's direction: the one the last step or the tuning
  returned, or any vector that is not zero for a first step (the step makes it
  a unit vector).
- `rng` is a stream, `random_stream(key)`. The step draws two normal vectors
  from it inside its method, so every target computes them from the same key.
  Pass each step its own stream, `transition!(prepared; rng=random_stream(seed, t, 0))`,
  or a Julia generator, `transition!(prepared, generator)`. **A call without
  either draws from the stream that the method was built with, so every such
  call draws the same numbers:** a loop of `transition!(prepared; position,
  direction)` turns the direction by the same two vectors at every step, and
  its chain is no MCLMC chain.
- `scale` is a diagonal preconditioner, a standard deviation for each
  coordinate (not a variance): the step runs in the coordinates
  `position ./ scale`, and `step_size` and `decoherence_length` are lengths
  there. `decoherence_length = Inf` switches the refresh off, which leaves the
  deterministic flow.
- `cached = (logdensity, gradient)` saves the target's evaluation at the
  start: the step then has the entry inputs `logdensity` and `gradient`, which
  take what the last step returned.

The outputs are `position`, `direction`, `logdensity`, `gradient`,
`energy_error` and `rng`, the stream after the draws. `energy_error` is the
change of the energy that the exact flow conserves, over the splitting's step.
Where it is not finite, the step is not taken: the position stays, and the
direction is still refreshed.

**A start that is not finite is refused.** From a position where the log
density or its gradient is not finite no step would ever be taken, and the
chain would stand still without a word. So a `position` with a NaN or an
infinity is refused where the method is built and at a call of `run!` or
`transition!`, and so is a `cached` target that is not finite. A build never
evaluates the target, so the target's value at a finite position is looked at
where the step runs: before anything else, in every form, with the words "the
log density at the start is not finite" or "the gradient at the start is not
finite". It is an `ArgumentError` in Julia. The JAX module raises it as its
runtime checks do (`runtime_checks`). In a batch of chains one such start ends
the call for every chain, with `:raise` and with `:checkify`, and the words do
not say which chain it was: evaluate the target at every start before the
call. The C++ function returns the status 1 and no message
([`cpp_source`](@ref)). A step whose outputs a chain hands to the next one
never meets this refusal: a step that is not taken goes back to its start.
[`finite_start_method`](@ref) draws a start at which both are finite.

**A call is held to what this constructor asks.** `position`, `direction`,
`scale`, `step_size`, `decoherence_length`, `control` and `rng` are inputs of
the transition, and so are the weights of the splitting, `kicks` and `drifts`:
a call of `run!` or `transition!` can give each of them anew. Both ask of a
call's values what the constructor asks of its keywords, by one function and
in the same words, and convert a number as it does (`step_size = 1` is taken):

- A step size that is not finite and positive is refused, whatever the
  decoherence length. So are a decoherence length that is not positive, a
  scale that is not finite and positive, and a direction that is zero or not
  finite.
- `kicks` and `drifts` of a call are the weights of a symmetric splitting, as
  a row of your own is where the method is built. **Name the scheme where the
  method is built, with `splitting`:** compiled Julia takes a row with as many
  stages as the build's alone, and refuses another with a `DimensionMismatch`
  that names the input. The interpreter walks the row it is given, whatever
  its number of stages, and so does compiled Julia where
  `prepare_julia(method; data=(:kicks, :drifts))` names both.
- A `position` of another length than the build's is refused with a
  `DimensionMismatch` that names it, and so are a `direction`, a `scale` and a
  cached `gradient` that do not match the position. Build a method for each
  number of coordinates. `control` is not held to the build by this check, as
  the method only hands it to the target: the interpreter takes one
  of any size, and compiled Julia one of the build's, or of any where
  `prepare_julia(method; data=(:control,))` names it.
- A step built with `cached` is given the target with the position. A call
  that gives `position` or `control` gives `logdensity` and `gradient` too,
  and a call that gives one of the two gives the other. Without them the call
  is refused, as the other samplers refuse it ("supply the cached target for
  the updated position or control").
- A call takes its stream as `rng = random_stream(key)`, or one key from a
  Julia generator, `transition!(prepared, generator)`, and not both.

A call that is refused for one of these runs no step and takes no key from a
generator. The target at the start is found when the step runs, after the key
is taken.

The JAX module and the C++ function do not ask any of this. Each computes with
the numbers it is given: a step size below zero runs the flow backwards there
where the refresh is off. Hold the numbers of a call of theirs to the same
conditions. A position with a NaN or an infinity they refuse where the target
has no finite value there, in the words above.

The method is written for `Float64`, so the position is a vector of `Float64`.
It has at least two coordinates.

The step is Robnik and Seljak's (arXiv:2303.18221), in the discrete form of
Robnik, De Luca, Silverstein and Seljak (arXiv:2212.08549, eq. 15 and 16) with
the refresh in two halves around the step (Robnik, Cohn-Gordon and Seljak,
arXiv:2412.08876, eq. 5).

`test/mclmc.jl` runs three of the four forms and holds them to one another:
the interpreter, compiled Julia, and the JAX module, a chain alone and chains
as lanes of one batched call with a stream each. The step's C++ source is
emitted there and not compiled by itself; the tuning's, which holds the step,
is compiled and run.
"""
function mclmc_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        position, direction, rng, step_size, decoherence_length,
        scale=ones(length(position)), splitting=:minimal_norm, control=(), cached=nothing)
    joint = _method_target("mclmc_method", value_and_gradient, logdensity, ad_backend, Float64, typeof(control))
    _mclmc_entry((; position, rng, scale, step_size, decoherence_length, direction))
    chain = _mclmc_chain(position, scale, rng, step_size, decoherence_length)
    q = chain.position
    row = _splitting_row(Float64, splitting)
    start = _target_cache(q, cached)
    _mclmc_entry((; position=q, start...))
    entry = (; position=q, direction=Vector{Float64}(direction), chain.scale, control, chain.rng,
        chain.step_size, chain.decoherence_length, row.kicks, row.drifts, start...)
    outputs = (:position, :direction, :logdensity, :gradient, :energy_error, :rng)
    step = _compile_state_transition(microcanonical_phasepoint, mclmc_step!, entry; outputs,
        coordinates=(:direction, :scale, :gradient),
        bindings=(; target=_sampler_binding(:value_and_gradient, joint)),
        hints=(; logdensity=0.0, gradient=q))
    # A call is held to what this constructor asks, its numbers are converted as they are here, and it takes its
    # stream's key from a Julia generator.
    draws_from(_checks_entry(step, _mclmc_entry; sized=(:position,), numbers=(:step_size, :decoherence_length)), :rng)
end

"""
    mclmc_tuning_method(; logdensity, ad_backend, position, rng, ...)
    mclmc_tuning_method(; value_and_gradient, position, rng, n_step_size, n_scale, n_length,
                        step_size, energy_error_target=5e-4,
                        decoherence_length=sqrt(length(position)), scale=ones(length(position)),
                        splitting=:minimal_norm, control=(), n_averaged=50, trust=1.5,
                        capacity=max(n_length, 1))

The tuning of MCLMC ([`mclmc_method`](@ref)) as one [`SamplerTransition`](@ref),
one text for `run!`, `prepare_julia`, `jax_source` and `cpp_source`. A call
runs the chain through three stages and returns the `step_size`, the `scale`
(standard deviations) and the `decoherence_length` to sample with, and the
chain's `position` and `direction` to go on from.

**What the tuning sets is the size of the bias.** An MCLMC chain has no accept
step, and its positions follow the target's law only up to an error that
grows with the step size. The tuning chooses the step size at which the
variance of a step's energy error, divided by the dimension, is
`energy_error_target`. A smaller target gives a smaller step size, a smaller
bias and more gradients for each independent draw.

How much smaller: with a splitting of order two the bias grows as the square
of the step size and the variance of the energy error as its sixth power, so
a bias ten times smaller costs a target a thousand times smaller, and a step
size about three times smaller. For a scale, take Hamiltonian Monte Carlo
with the leapfrog and no accept step on a Gaussian target: there a variance
`v` of the energy error per dimension goes with variances of the positions
that are too large by the fraction `(v / 4)^(1/3)`, which is 5% at `5e-4` and
1% at `4e-6` (Robnik, Cohn-Gordon and Seljak, arXiv:2412.08876, lemma 4.1 and
table 2). This package's tests hold the bias on one target, a correlated
Gaussian of five coordinates, with the default splitting. At `5e-5`, where
the scale gives 2.3%, a chain of 400,000 steps has its five variances off by
less than 8% on average, each mean within 0.15 of its coordinate's standard
deviation, and each entry of the covariance within 0.15 of the product of the
two standard deviations. At `5e-2`, where the scale gives 23%, the variances
are further off than at `5e-5`. These are the tolerances of the test, and no
measurement of the bias. The default `5e-4` is that paper's value for MCLMC.
Check a result that matters against a chain with a smaller target, or against
a sampler with an accept step.

The stages, of `n_step_size`, `n_scale` and `n_length` steps:

1. **Step size.** Each step's energy error gives an estimate of the step size
   at the target, and the rule averages them. `n_averaged` is the number of
   steps the rule of the step size averages over: an estimate's weight falls
   by the factor `(n_averaged - 1) / (n_averaged + 1)` a step (BlackJAX calls
   this number `num_effective_samples`; nothing is stored for it). The rule
   also trusts an estimate less the further it proposes to move: a log-normal
   weight of the width `trust` in the ratio of the two step sizes. The step
   size keeps adapting through the other two stages.
2. **Scale.** The standard deviation of each coordinate, from the positions of
   the stage's first part weighted by their step sizes, becomes the `scale`
   (standard deviations, not variances), and the decoherence length becomes
   `sqrt(d)`. The step size is carried over into the scale's unit, and the last
   fifth of the stage's steps, at least five, runs at the new scale with the
   rule going on. The stage should be many times as long as the chain takes to
   forget its position in its slowest coordinate: with the effective sample
   size `n_eff` a coordinate's standard deviation is off by the fraction
   `1 / sqrt(2 n_eff)`, 7% at a hundred, and a stage that sees a piece of the
   path alone gives a scale that is too small. A stage of fewer than fifteen
   steps leaves the scale as it was, as `n_scale=0` does, and so does a longer
   one whose first part has fewer than ten positions; a step that was not taken
   gives none. Ten independent draws are the fewest whose standard deviation is
   above half of the true one 98 times in 100, and two give one near zero for
   some coordinate, which then hardly moves again. Fifteen is where the stage
   begins to estimate, and no length to choose. Nothing bounds the new scale
   against the old one.
3. **Decoherence length.** The stage's `n` positions give each coordinate an
   effective sample size `n_eff` ([`effective_sample_size`](@ref), one chain,
   not split), and `n / n_eff` is the number of steps the chain takes for one
   effective draw of that coordinate. The length is 0.4 of the distance the
   chain covers in the mean of these numbers over the coordinates, so the
   coordinates that are slow to forget set it. A step's distance is its step
   size, and a step that was not taken has none. A coordinate that did not
   move in the stage is left out, and where none moved the length stays as it
   is. The stage should be several times as long as the chain takes to forget
   its position. A stage of fewer than five steps has no estimate and leaves
   the length at `sqrt(d)`: the estimator has no size for fewer than five
   positions. From five steps on the positions can set it. The estimator
   gives `n` positions at most the size `n log10(n)`, which is below `n` for
   fewer than ten.

**The returned step size was tried at the returned scale, whatever the length
of the third stage.** Where the second stage sets the scale, it converts the
step size and the rule's estimates to it by the rule's own law: the size at the
target goes as `mean((old scale / new scale)^q)^(1 / q)` with `q = 2 (order + 1)`,
if the new scale is the standard deviation. A scale from few positions is not,
so the stage's last fifth runs at the new scale, and the third stage goes on
with the same estimates.

- With `n_length=0` the returned size is the one that the second stage ends
  with, and the returned length is `sqrt(d)`: a caller who samples with that
  length needs no third stage. `test/mclmc.jl` holds that size between a
  quarter of the one that the rule settles at with that scale and three times
  it, on a Gaussian of five coordinates with a narrow one, for 200 streams each
  at a second stage of 100 and of 300 steps.
- Once settled, the size still varies from run to run. `n_averaged` sets that
  spread, and longer stages do not lower it further.
- A tuning of fewer than `n_averaged` steps in all has only its own few
  estimates. An energy error is a random number and its square one estimate,
  so after one step the variance at the returned size can be many times the
  target, or a small part of it.

The three numbers of steps are inputs of a run under the same names, so a
prepared tuning runs stages of other lengths at a call
(`transition!(prepared; n_scale=5000)`). The third stage stores its positions,
in `capacity` columns that the method is built with: it runs at most that
many steps. `step_size` is where the step size starts, and the rule moves it
from there within the first steps.

Every number of the rule is an input under its keyword's name as well:
`energy_error_target`, `n_averaged` and `trust`. The weights of the splitting
are the inputs `kicks` and `drifts`, as for a step, with the row's `order`,
which sets the rule's exponent: a call that gives another row's weights gives
that row's order too. In compiled Julia it has as many stages as the build's
row, or any number where `prepare_julia(method; data=(:kicks, :drifts))` names
both. To run one scheme alone, name it where the method is built, with
`splitting`.

**A call is held to what this constructor asks,** as a call of
[`mclmc_method`](@ref) is: `run!` and `transition!` refuse, in the
constructor's words, a number of steps that is no integer of zero or more, an
`energy_error_target` or a `trust` that is not finite and positive, an
`n_averaged` that is not above 1, a step size, a decoherence length or a scale
that the step refuses, weights that are no row of a symmetric splitting and an
order that is no even number. A `position` of another length than the build's
is refused with a `DimensionMismatch` that names it. A call takes a stream or
a Julia generator, not both, and a refused call runs no step. One thing that
the constructor refuses a call does not: an `n_length` above the `capacity`,
which is fixed where the method is built, runs `capacity` steps. The JAX module
and the C++ function do not ask any of this, and compute with the numbers they
are given.

A step whose energy error is not finite is not taken, counts in the rule as a
step size twice too large, and gives the scale no position. **The tuning
counts these steps:** `n_step_size_failed`, `n_scale_failed` and
`n_length_failed` are the numbers of steps of the three stages that were not
taken. In the first stage some are no fault: they bring down a `step_size` that
started too large. A second or third stage in which many failed has run into a
region without a finite log density again and again, and its scale or its
decoherence length comes from fewer positions than its number of steps says.

**A start that is not finite is refused,** as [`mclmc_method`](@ref) refuses
it: a `position` with a NaN or an infinity where the method is built and at a
call, and a start at which the log density or its gradient is not finite where
the tuning runs, before its first step and in every form.

The target (`value_and_gradient` or `logdensity` with `ad_backend`),
`rng`, `scale`, `splitting` and `control` are as for
[`mclmc_method`](@ref), with `scale` and `decoherence_length` the ones the
tuning starts from. The first direction is drawn from the stream, uniformly
on the sphere. A call without a stream or a generator repeats the draws of the
stream that the tuning was built with. The outputs are `step_size`, `decoherence_length`, `scale`,
`position`, `direction`, `logdensity`, `gradient`, `rng` and the three counts
`n_step_size_failed`, `n_scale_failed` and `n_length_failed`. A call evaluates
the target once at its start and then once for each drift of the row in every
step. Its work is fixed by the three numbers alone, so chains tuned side by
side end together.

Where the papers and the authors' code (BlackJAX 1.7.1,
`mclmc_find_L_and_step_size`) differ, this follows the papers, with two
exceptions, the weight of an estimate and the mean in the decoherence length.
What is said here of the code was read in its source and not run:

- The step-size rule is appendix E of arXiv:2412.08876 with its average over
  50 steps (`n_averaged`) and nothing added to the estimate; the code averages
  over 150 steps and adds `1e-8`.
- The weight of an estimate in the rule of the step size is not the formula
  the paper prints (eq. 23): that one weighs an estimate by
  `excess / step_size^6`, a number that changes with the unit of length. The
  weight here is a log-normal in the ratio of the proposed step
  size to the one the estimate was made at, which is what the sentence beside
  the formula describes and what the code computes. Its width is the code's
  too: `trust = 1.5` is the width in the logarithm of that ratio. Read into
  the printed formula, 1.5 would be the width in the logarithm of the excess,
  which is a weight narrower by the rule's exponent, six times for a
  splitting of order two.
- The decoherence length takes the mean over the coordinates of `n / n_eff`,
  the steps for one effective draw, which is the code's mean. Eq. 33 of
  arXiv:2212.08549 as printed has `n` over the mean of `n_eff` in its place.
  The two agree where every coordinate has one size. Where the sizes differ
  the printed form gives the shorter length, and the coordinate that forgets
  fastest sets it, where the length has to serve the slow ones. Of five
  coordinates over 5000 steps, four with the size 300 and one at the
  estimator's bound of 18,495, the printed form gives a length thirteen times
  shorter than with all five at 300, and the code's mean one a fifth shorter.
  As in the code, a coordinate that did not move is left out and the length
  stays where none is left.
- The exponent of the rule follows the order of the splitting (6 for order
  two, 10 for order four); the paper and the code have 6 throughout.
- The papers give no formula for the scale and none for a step that fails.
  As in the code, a position counts with its step size, and steps at the new
  scale follow once it is set. Unlike the code, those steps are the last fifth
  of the stage's own and not a third of its number in addition, the step size
  is first converted to the new scale, and the rule keeps its estimates, where
  the code's begins again. A failed step counts as one estimate of a step size
  twice too large, among those that the rule averages: the first of all halves
  the step size, and one after many settled estimates lowers it by about 18%
  for a splitting of order two and by about 30% for one of order four. The code
  caps the next step size at 0.8 of the failed one.

`test/mclmc.jl` holds the four forms to one another: the interpreter,
compiled Julia, the JAX module (a chain alone and chains as lanes of one
batched call) and the compiled C++. The JAX module and the C++ run the tuning
at two settings of its stages against compiled Julia: 2, 1 and 1 steps, where
neither the scale nor the decoherence length has an estimate, and second and
third stages long enough that both are estimated. The stream after a call is
the same in each form. Every other output agrees to nine digits between the
interpreter, compiled Julia and JAX, and within 1e-9 between compiled Julia
and the compiled C++.
"""
function mclmc_tuning_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        position, rng, n_step_size, n_scale, n_length, step_size,
        energy_error_target=5e-4, decoherence_length=sqrt(length(position)), scale=ones(length(position)),
        splitting=:minimal_norm, control=(), n_averaged=50, trust=1.5, capacity=nothing)
    joint = _method_target("mclmc_tuning_method", value_and_gradient, logdensity, ad_backend,
        Float64, typeof(control))
    _mclmc_entry((; position, rng, scale, step_size, decoherence_length, n_step_size, n_scale, n_length,
        energy_error_target, n_averaged, trust))
    chain = _mclmc_chain(position, scale, rng, step_size, decoherence_length)
    q = chain.position
    # The storage is fixed where the method is built. A call with a longer third stage runs as many steps as it holds.
    capacity = something(capacity, max(n_length, 1))
    capacity isa Integer && capacity >= max(n_length, 1) || throw(ArgumentError(
        "capacity is the number of positions the third stage can store: at least its $n_length steps and at least 1"))
    row = _splitting_row(Float64, splitting)
    entry = (; position=q, chain.scale, control, chain.rng, chain.step_size, chain.decoherence_length,
        row.kicks, row.drifts, row.order, energy_error_target=Float64(energy_error_target),
        n_averaged=Float64(n_averaged), trust=Float64(trust), n_step_size=Int(n_step_size), n_scale=Int(n_scale),
        n_length=Int(n_length), trace=zeros(length(q), Int(capacity)))
    outputs = (:step_size, :decoherence_length, :scale, :position, :direction, :logdensity, :gradient, :rng,
        :n_step_size_failed, :n_scale_failed, :n_length_failed)
    tuning = _compile_state_transition(microcanonical_phasepoint, mclmc_tune!, entry; outputs,
        coordinates=(:scale, :gradient),
        bindings=(; target=_sampler_binding(:value_and_gradient, joint)),
        hints=(; logdensity=0.0, gradient=q, inverse_ess=0.0))
    # A call is held to what this constructor asks, its numbers are converted as they are here, and it takes its
    # stream's key from a Julia generator.
    draws_from(_checks_entry(tuning, _mclmc_entry; sized=(:position,), numbers=(:step_size, :decoherence_length,
        :order, :energy_error_target, :n_averaged, :trust, :n_step_size, :n_scale, :n_length)), :rng)
end
