# Dual averaging of the logarithm of a step size towards an acceptance rate
# (Hoffman and Gelman 2014, "The No-U-Turn Sampler", JMLR 15, section 3.2.1).
#
# This file is plain Julia: functions over one record, which name `Base` and
# nothing else. A package can take the file as it is.
#
# The record is the state of dual averaging,
#
#     (; mu, m, hbar, log_step, log_step_bar)
#
# with `mu` the point the iterates shrink to, `m` the iteration, `hbar` the
# averaged acceptance error, `log_step` the logarithm of the step of the next
# transition and `log_step_bar` the average that gives the step size to keep.
# The next transition takes the step `exp(state.log_step)`. The step size to
# keep is `dual_averaging_averaged_step_size(state)`: `exp(state.log_step_bar)`
# once an update has run, and before that the step size of the restart.
#
# Nothing is checked here. An acceptance rate outside 0 to 1, a NaN, or a step
# size that is not positive goes through the arithmetic, so a caller that
# wants such a check makes it at its call. Every number of the record but `m`
# has the float type of the step size it was started from.

"""
    dual_averaging_restart(step_size)

The state of dual averaging that starts at `step_size`, as the record
`(; mu, m, hbar, log_step, log_step_bar)`: the iterates shrink to ten times
`step_size`, the restart is iteration one, and the next transition takes
`exp(state.log_step) == step_size`. No update has averaged a step yet, so
`log_step_bar` is zero until [`dual_averaging_update`](@ref) or
[`dual_averaging_update_used`](@ref) has run once. Read the step size to keep
with [`dual_averaging_averaged_step_size`](@ref), which knows this.
"""
dual_averaging_restart(step_size) =
    (; mu = log(oftype(step_size, 10)) + log(step_size), m = 1, hbar = zero(step_size),
       log_step = log(step_size), log_step_bar = zero(step_size))

"""
    dual_averaging_update(state, acceptance_rate, target, gamma, t0, kappa)

The state after one transition with the acceptance rate `acceptance_rate`,
towards the rate `target`. This is Stan's update as DynamicHMC and WarmupHMC
run it: the restart was iteration one, so the first update is iteration two,
and the average takes the step that this update proposes. The usual settings
are `gamma = 0.05`, `t0 = 10` and `kappa = 0.75`.

The update at iteration `m` moves `log_step_bar` by the weight `m^-kappa`
towards the proposed `log_step`. The first weight is `2^-kappa` and not one, so
`log_step_bar` keeps weight on the zero of the restart:
[`dual_averaging_averaged_step_size`](@ref) says how much, and what a caller
with few updates keeps.

Nothing is checked, and the numbers keep the float type of the state (see
[`dual_averaging_restart`](@ref)).
"""
function dual_averaging_update(state, acceptance_rate, target, gamma, t0, kappa)
    m = state.m + 1
    hbar = state.hbar + (target - acceptance_rate - state.hbar) / (m + t0)
    log_step = state.mu - sqrt(oftype(hbar, m)) / gamma * hbar
    log_step_bar = state.log_step_bar + oftype(hbar, m)^(-kappa) * (log_step - state.log_step_bar)
    (; mu = state.mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar)
end

"""
    dual_averaging_update_used(state, acceptance_rate, target, gamma, t0, kappa)

The same update as BlackJAX runs it. It differs from
[`dual_averaging_update`](@ref) in two places: the first update is iteration
one, and the average takes the step that the transition used, before this
update moves it.
"""
function dual_averaging_update_used(state, acceptance_rate, target, gamma, t0, kappa)
    t = oftype(state.hbar, state.m)
    hbar = state.hbar + (target - acceptance_rate - state.hbar) / (t + t0)
    log_step_bar = state.log_step_bar + t^(-kappa) * (state.log_step - state.log_step_bar)
    log_step = state.mu - sqrt(t) / gamma * hbar
    (; mu = state.mu, m = state.m + 1, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar)
end

"""
    dual_averaging_averaged_step_size(state)

The step size to keep when adaptation ends: `exp(state.log_step)` for a state
with `state.m == 1`, and `exp(state.log_step_bar)` for every other state.

A state that no update has moved since [`dual_averaging_restart`](@ref) made
it has averaged no step. Its `log_step_bar` is the zero of the restart, and
`exp(0) = 1` is a step size that has nothing to do with the one the state was
started from. For such a state this gives the step size of the restart: what a
caller keeps when it ends adaptation before the first update is the step size
it began with.

What `exp(state.log_step_bar)` is depends on the update that moved the state.

- After [`dual_averaging_update_used`](@ref) the first update has the weight
  one. `log_step_bar` is then a weighted average of the logarithms of the
  steps that the transitions used, and nothing of the restart's zero is in it.
- After [`dual_averaging_update`](@ref) the first update has the weight
  `2^-kappa`, and `log_step_bar` keeps weight on the zero it started from:
  `w = prod(1 - j^-kappa for j in 2:k+1)` after `k` updates. The rest of the
  weight is on the logarithms of the proposed steps. So the step size kept is
  pulled towards 1: where every proposed step is `s`, it is `s^(1 - w)`.

With `kappa = 0.75`, `w` is 0.405 after one update, 0.228 after two, 0.103
after four, 0.031 after nine and 0.0008 after 49. A caller that ends adaptation
after few updates of [`dual_averaging_update`](@ref) therefore keeps a step
size nearer to 1 than the steps it adapted. Where those are 0.01, it keeps
0.065 after one update, 0.016 after four and 0.0100 after 49.

`state.m == 1` says that no update has run for a state that
[`dual_averaging_restart`](@ref) made: the restart is iteration one and each
update of either kind adds one. It does not say so for a record written by
hand with another count: one written with `m == 0` has `m == 1` after its
first [`dual_averaging_update`](@ref).
"""
dual_averaging_averaged_step_size(state) =
    exp(ifelse(state.m == 1, state.log_step, state.log_step_bar))
