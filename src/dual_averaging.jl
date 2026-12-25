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
# The next transition takes the step `exp(state.log_step)`, and after the last
# update the step size to keep is `exp(state.log_step_bar)`.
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
[`dual_averaging_update_used`](@ref) has run once.
"""
dual_averaging_restart(step_size) =
    (; mu = log(oftype(step_size, 10)) + log(step_size), m = 1, hbar = zero(step_size),
       log_step = log(step_size), log_step_bar = zero(step_size))

"""
    dual_averaging_update(state, acceptance_rate, target, gamma, t0, kappa)

The state after one transition with the acceptance rate `acceptance_rate`,
towards the rate `target`. The average takes the step that this update
proposes, as in Hoffman and Gelman (2014, Algorithm 6) and in Stan. The count
is that of DynamicHMC and WarmupHMC: the restart was iteration one, so the
first update is iteration two. In the paper and in Stan the first update is
iteration one. The usual settings are `gamma = 0.05`, `t0 = 10` and
`kappa = 0.75`.

After the last update the step size to keep is `exp(state.log_step_bar)`. The
update at iteration `m` moves `log_step_bar` by the weight `m^-kappa` towards
the proposed `log_step`. The first weight is `2^-kappa` and not one, so
`log_step_bar` keeps the weight `w = prod(1 - j^-kappa for j in 2:k+1)` on the
zero of the restart after `k` updates, and the step size to keep is pulled
towards 1: where every proposed step is `s`, it is `s^(1 - w)`. With
`kappa = 0.75`, `w` is 0.405 after one update, 0.228 after two, 0.103 after
four, 0.031 after nine and 0.0008 after 49. So a caller that ends adaptation
after few updates keeps a step size nearer to 1 than the steps it adapted:
where those are 0.01, it keeps 0.065 after one update, 0.016 after four and
0.0100 after 49. Before the first update `exp(state.log_step_bar)` is 1,
whatever step size the state was restarted from.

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
