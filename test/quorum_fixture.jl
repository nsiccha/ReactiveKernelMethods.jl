# Deterministic sampler fixture for the quorum state machine; mirrored exactly
# by `quorum_fixture.py`. Sampler-frame positions jitter around their start
# with key-derived offsets; gradients are those of independent Gaussians with
# variances `FIXTURE_VARIANCES`. The tuning learns those variances at each
# adapting window's end, so a window that starts from a learned metric fits
# (condition 1) and the first window, from a unit metric, does not (condition 3).
# Key ranges mark chain kinds: (10000, 20000) a collapsed step size,
# (20000, 30000) half its sampling transitions divergent, (30000, 40000) a minor
# mode 100 nats below the others, (40000, 50000) a tuner that never learns the
# metric, and in (50030, 50040], the first sampling round of a chain started at
# 50001, gradients of variances `FIXTURE_SHIFTED`, which the frozen metric fails.
const FIXTURE_VARIANCES = [1.0, 9.0, 1.0]
const FIXTURE_SHIFTED = [9.0, 9.0, 1.0]
fixture_offset(key) = [0.3sin(key), 0.9cos(1.3key), 0.3sin(0.7key)]
function fixture_bindings()
    init = BlackBoxKernel(:sampler_init;
        native=NativeBinding((key, q, c, n, step_size, inverse_mass) ->
            (copy(q), 0, step_size, copy(inverse_mass))),
        jax=JAXBinding("rkm_blackjax", "sampler_init"))
    step = BlackBoxKernel(:sampler_step;
        native=NativeBinding(function (key, state, control, adapting, at_end)
            q = state[1] .+ fixture_offset(key) .- fixture_offset(key - 1)
            g = -q ./ (50030 < key <= 50040 ? FIXTURE_SHIFTED : FIXTURE_VARIANCES)
            density = -sum(abs2, q ./ sqrt.(FIXTURE_VARIANCES)) / 2 - (30000 < key < 40000 ? 100.0 : 0.0)
            learned = adapting && at_end
            step_size = learned ? (10000 < key < 20000 ? 1e-3 : 0.5) : state[3]
            metric = learned ? (40000 < key < 50000 ? ones(3) : copy(FIXTURE_VARIANCES)) : state[4]
            divergent = (!adapting && 20000 < key < 30000 && iseven(key)) || key % 97 == 0
            (key + 1, (q, state[2] + 1, step_size, metric), q, g, density, divergent)
        end), jax=JAXBinding("rkm_blackjax", "sampler_step"))
    tuning = BlackBoxKernel(:sampler_tuning;
        native=NativeBinding(state -> (state[3], state[4])),
        jax=JAXBinding("rkm_blackjax", "sampler_tuning"))
    (; init, step, tuning)
end

# Quorum cases shared with the JAX parity test: chain keys, quorum, schedule.
const QUORUM_CASES = [
    (name="stepsize", keys=[1, 200, 10001, 400], min_completed=3),
    (name="divergence", keys=[1, 20001, 200], min_completed=2),
    (name="low_mass", keys=[1, 30001, 200, 400], min_completed=3),
    (name="unfinished", keys=[1, 200, 40001], min_completed=2),
    (name="awaiting", keys=[1, 40001], min_completed=2),
    (name="single", keys=[1], min_completed=1),
    (name="restart", keys=[1, 50001, 200], min_completed=3),
]
