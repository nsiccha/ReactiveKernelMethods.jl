# What the centring rule computes, written as bits, to compare two versions of
# the package:
#
#     julia --project=<environment with the package's dependencies> \
#         test/centering_bits.jl <package path> <output file> [number of quorum cases]
#
# The package is loaded from <package path>, whatever the environment says;
# every other package comes from the environment. Two versions compute the
# same centring rule exactly when their output files are equal. The script
# uses only what both versions have: the public centring kernels, the
# functions of the window moments and of the chain selection, and the rule
# around an opaque sampler, here a deterministic one, so that both versions
# see the same transitions.
#
# In a session that has the package loaded, `include` this file and call
# `centering_bits(output, cases)`.
if abspath(PROGRAM_FILE) == @__FILE__
    pushfirst!(LOAD_PATH, abspath(ARGS[1]))
end
using ReactiveKernelMethods
const RKM = ReactiveKernelMethods
using ReactiveKernels: @kernel
using Random: Xoshiro
if abspath(PROGRAM_FILE) == @__FILE__
    pkgdir(RKM) == abspath(ARGS[1]) || error("loaded $(pkgdir(RKM)), not $(abspath(ARGS[1]))")
end

bits(x::Bool) = string(x)
bits(x::Integer) = string(x)
bits(x::AbstractFloat) = string(reinterpret(Unsigned, x); base=16)
bits(x::Union{Tuple,AbstractArray}) = "[" * join(map(bits, x), " ") * "]"
const lines = String[]
record(name, value) = push!(lines, string(name, " ", bits(value)))

# ---- The kernels on the same numbers ---------------------------------------
kernel_bits() = for T in (Float64, Float32)
    rng = Xoshiro(20261222)
    k = centering_primitives(T)
    rows = 12
    left, right = zeros(T, rows, 8), zeros(T, rows, 8)
    for step in 1:6
        q, g, jacobian = randn(rng, T, rows), randn(rng, T, rows), randn(rng, T, rows)
        # Some rows are not observed, and observations have unequal weights.
        weights = T.(rand(rng, 0:3, rows))
        group = T(step % 2)
        left = invoke_kernel(k.observe, left, q, g, jacobian, weights, group)
        isodd(step) && (right = invoke_kernel(k.observe, right, g, q, jacobian, reverse(weights), one(T)))
        record("$T observe $step", left)
        record("$T observe function $step", RKM._moment_update(left, q, g, jacobian, ones(T, rows), one(T)))
    end
    merged = invoke_kernel(k.merge, left, right)
    record("$T merge", merged)
    for weight in (zero(T), T(0.3))
        losses = invoke_kernel(k.losses, merged, weight)
        record("$T losses $weight", losses)
        record("$T select $weight", invoke_kernel(k.select, reshape(losses, 4, 3), T[0, 0.5, 1], fill(T(0.25), 4)))
    end

    d = 5
    moments = zeros(T, d, 5)
    metric = T[1, 4, 0.25, 2, 9]
    for step in 1:5
        q = randn(rng, T, d) .* sqrt.(metric)
        moments = RKM._window_moments(moments, q, .-q ./ metric .+ T(0.1) .* randn(rng, T, d))
        record("$T window $step", moments)
        record("$T condition $step", RKM._scale_condition(moments, metric))
        record("$T condition other metric $step", RKM._scale_condition(moments, ones(T, d)))
    end
    record("$T chain terms", RKM._cdar_terms(zeros(T, d, 4), moments, 2))
    record("$T chain refit", RKM._cdar_refit(fill(T(0.5), 2 * rows), merged))
end

# ---- The rule on the same transitions ---------------------------------------
# A three-coordinate triangular example. The model frame is (z, location,
# log_scale); only z is adapted.
@kernel bits_to_model(position, control) = begin
    z = (position[1] - control[1] * position[2]) * exp(-control[1] * position[3])
    model_position = [z, position[2], position[3]]
end
@kernel bits_from_model(model_position, control) = begin
    v = control[1] * model_position[2] + model_position[1] * exp(control[1] * model_position[3])
    position = [v, model_position[2], model_position[3]]
end
@kernel bits_log_jacobian(position, control) = begin
    log_jacobian = -control[1] * position[3]
end
@kernel bits_geometry(model_position) = begin
    location = [model_position[2]]
    log_scale = [model_position[3]]
    return location, log_scale
end

# A deterministic sampler. Positions jitter around their start with key-derived
# offsets; gradients are those of independent Gaussians. The tuning learns the
# variances at each adapting window's end, so a window that starts from a
# learned metric fits and the first window, from a unit metric, does not. Key
# ranges mark chain kinds: a collapsed step size, divergent sampling
# transitions, a minor mode, a tuner that never learns the metric, and a
# sampling round whose gradients the frozen metric fails.
const VARIANCES = [1.0, 9.0, 1.0]
const SHIFTED = [9.0, 9.0, 1.0]
offset(key) = [0.3sin(key), 0.9cos(1.3key), 0.3sin(0.7key)]
function deterministic_sampler()
    init = BlackBoxKernel(:sampler_init; native=NativeBinding((key, q, c, n, step_size, inverse_mass) ->
        (copy(q), 0, step_size, copy(inverse_mass))))
    step = BlackBoxKernel(:sampler_step; native=NativeBinding(function (key, state, control, adapting, at_end)
        q = state[1] .+ offset(key) .- offset(key - 1)
        g = -q ./ (50030 < key <= 50040 ? SHIFTED : VARIANCES)
        density = -sum(abs2, q ./ sqrt.(VARIANCES)) / 2 - (30000 < key < 40000 ? 100.0 : 0.0)
        learned = adapting && at_end
        step_size = learned ? (10000 < key < 20000 ? 1e-3 : 0.5) : state[3]
        metric = learned ? (40000 < key < 50000 ? ones(3) : copy(VARIANCES)) : state[4]
        divergent = (!adapting && 20000 < key < 30000 && iseven(key)) || key % 97 == 0
        (key + 1, (q, state[2] + 1, step_size, metric), q, g, density, divergent)
    end))
    tuning = BlackBoxKernel(:sampler_tuning; native=NativeBinding(state -> (state[3], state[4])))
    (; init, step, tuning)
end

const CASES = [
    (name="restart", keys=[1, 50001, 200], min_completed=3),
    (name="stepsize", keys=[1, 200, 10001, 400], min_completed=3),
    (name="divergence", keys=[1, 20001, 200], min_completed=2),
    (name="low_mass", keys=[1, 30001, 200, 400], min_completed=3),
    (name="unfinished", keys=[1, 200, 40001], min_completed=2),
    (name="fixed", keys=[1, 200], min_completed=2),
]
const READ = (:phase, :window_index, :restarts, :draw_index, :control, :model_position, :step_size,
    :inverse_mass, :window_condition, :warmup_divergences, :sampling_divergences, :condition_history,
    :control_history, :draws, :log_densities, :accumulator, :window_moments, :verdict)

function rule_bits(count)
    V = Vector{Float64}
    sampler = deterministic_sampler()
    method = adaptive_centering_method(;
        to_model=PureKernel(bits_to_model; have=(:position, :control), want=:model_position,
            types=(position=V, control=V)),
        from_model=PureKernel(bits_from_model; have=(:model_position, :control), want=:position,
            types=(model_position=V, control=V)),
        log_jacobian=PureKernel(bits_log_jacobian; have=(:position, :control), want=:log_jacobian,
            types=(position=V, control=V)),
        geometry=PureKernel(bits_geometry; have=(:model_position,), want=(:location, :log_scale),
            types=(model_position=V,)),
        sampler_init=sampler.init, sampler_step=sampler.step, sampler_tuning=sampler.tuning)
    for case in CASES[1:min(count, end)]
        schedule = case.name == "fixed" ? :fixed : :quorum
        states = [centering_state(method; key, model_position=[0.3, 1.2, -0.5], control=[0.4],
            indices=[1], window_length=10, n_draws=20, max_windows=6, schedule) for key in case.keys]
        carry = quorum_state(states, method; min_completed=case.min_completed)
        while !carry.finished
            advance!(carry, 1)
            for (i, state) in enumerate(states), name in READ
                record("$(case.name) round $(carry.rounds) chain $i $name", read!(state, name))
            end
        end
        record("$(case.name) rounds", carry.rounds)
    end
end
function centering_bits(output, cases=length(CASES))
    empty!(lines)
    kernel_bits()
    rule_bits(cases)
    write(output, join(lines, "\n") * "\n")
    println("wrote ", length(lines), " lines to ", output)
end
if abspath(PROGRAM_FILE) == @__FILE__
    centering_bits(ARGS[2], length(ARGS) >= 3 ? parse(Int, ARGS[3]) : length(CASES))
end
