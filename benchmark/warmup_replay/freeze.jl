# Freeze what one version of ReactiveKernelMethods computes for the warm-ups.
#   julia --project=<environment holding that version> freeze.jl <package path> <output directory> [case ...]
# Each case writes the emitted JAX module (method.py), the native run's initial
# and final carried values (case.json) and its measurements (measure.json).
# The cases are the repository's own replay cases (README, "replay") and the
# same at other dimensions and in Float32. `replay.sh` runs this and the JAX
# side; `compare.py` compares two versions' outputs.
using ReactiveKernelMethods, JSON, Random
# Before 0.1.103 the package loads the JAX printer itself, and an environment of
# such a version need not name it.
if pkgversion(ReactiveKernelMethods) >= v"0.1.103"
    import ReactiveKernelsJAX
end
import ReactiveKernelMethods as RKM

const CHECKOUT, OUT = realpath(ARGS[1]), ARGS[2]
startswith(realpath(pathof(ReactiveKernelMethods)), CHECKOUT) || error(
    "the active environment loads ReactiveKernelMethods from $(pathof(ReactiveKernelMethods)), not from $CHECKOUT")
include(joinpath(CHECKOUT, "test", "fixed_dense_emit.jl"))   # also warmuphmc_emit.jl and the targets

# The same targets, counting their calls.
const CALLS = Ref(0)
gaussian_target(g) = BlackBoxKernel(:value_and_gradient;
    native=NativeBinding((q, control) -> (CALLS[] += 1; s = eltype(q).(g.scale); (-sum(abs2, q ./ s) / 2, -q ./ s .^ 2))))
one_cell_target(m) = BlackBoxKernel(:value_and_gradient;
    native=NativeBinding((q, control) -> (CALLS[] += 1; _one_cell_sampler(m, q, control[1]))))

# `emit_dense_case` at any dimension and precision.
function dense_case(directory; T=Float64, d=3, depth=4, chains=2)
    mkpath(directory)
    tapes = [warmuphmc_replay_tapes(Xoshiro(i), T, d, 256; max_tree_depth=depth) for i in 1:2chains]
    p = fixed_dense_prototype(T, d; key=RKM._whmc_replay_key(tapes[1], 0), chain_key=tapes[1],
        sampling_key=tapes[2], segment_evaluations=5, n_draws=12, warmup=40, max_tree_depth=depth)
    scales = [1.0, 1.5, 0.75, 2.0, 0.5][1:d]
    m = fixed_dense_method(; value_and_gradient=gaussian_target(ScaledGaussian(scales)), prototype=p,
        randomness=warmuphmc_randomness(:replay))
    carried = warmuphmc_carried(m)
    write(joinpath(directory, "method.py"), jax_source(m, carried))
    start = T[0.1, 0.2, -0.1, 0.3, -0.2][1:d]
    states = [fixed_dense_state(m, p; key=tapes[i], sampling_key=tapes[i+chains], position=copy(start)) for i in 1:chains]
    snapshot() = [Dict(String(n) => state_json(read!(s, n)) for n in carried) for s in states]
    initial = snapshot()
    c = quorum_state(states, m)
    advance_streaming!(c)
    open(joinpath(directory, "case.json"), "w") do io
        JSON.print(io, (; scales, chains, min_completed=chains, rounds=c.rounds, initial, final=snapshot(),
            dtype=string(T)))
    end
    c
end

# For timing on a GPU: the emitted module and the chains' initial states at a
# larger dimension, without the native run. Replayed variates, as the other
# cases, so every tree and both precisions do the same work.
function initial_case(directory; d, halo, T=Float32, chains=4, seed=31, transitions=800, max_tree_depth=6)
    mkpath(directory)
    scales = exp.(range(-2, 2; length=d))
    tapes = [warmuphmc_replay_tapes(Xoshiro(seed + i), T, d, transitions; max_tree_depth) for i in 1:chains]
    proto = warmuphmc_prototype(T, d; key=RKM._whmc_replay_key(tapes[1], 0), chain_key=tapes[1], n_draws=60,
        segment_evaluations=64, segment_length=32, max_tree_depth, recording_target=200, n_evaluations=200, halo)
    method = warmuphmc_method(; value_and_gradient=gaussian_target(ScaledGaussian(scales)), prototype=proto,
        randomness=warmuphmc_randomness(:replay))
    carried = warmuphmc_carried(method)
    write(joinpath(directory, "method.py"), jax_source(method, carried))
    states = [warmuphmc_state(method, proto; key=tapes[i], position=T.(randn(Xoshiro(seed + 100 + i), d)),
        inverse_mass=ones(T, d)) for i in 1:chains]
    initial = [Dict(String(n) => state_json(read!(s, n)) for n in carried) for s in states]
    open(joinpath(directory, "case.json"), "w") do io
        JSON.print(io, Dict("model" => "gaussian", "scales" => scales, "chains" => chains,
            "min_completed" => chains - 1, "rounds" => 0, "initial" => initial, "final" => [],
            "dtype" => string(T)))
    end
    (; rounds=0, admitted=0)
end

cases = [
    "ring" => dir -> emit_case(dir; seed=21, scales=exp.(range(-2, 2; length=5)), halo=:ring),
    "online" => dir -> emit_case(dir; seed=21, scales=exp.(range(-2, 2; length=5)), halo=:online),
    "centring" => dir -> emit_case(dir; seed=21, model=:one_cell, transitions=2000),
    "ring_d1" => dir -> emit_case(dir; seed=5, scales=[1.5], halo=:ring),
    "ring_d3_f32" => dir -> emit_case(dir; seed=7, scales=exp.(range(-1, 1; length=3)), halo=:ring, float_type=Float32),
    "online_d2_f32" => dir -> emit_case(dir; seed=9, scales=[0.5, 2.0], halo=:online, float_type=Float32),
    "dense" => dir -> emit_dense_case(dir),
    "dense_d5" => dir -> dense_case(dir; d=5),
    "dense_d2_f32" => dir -> dense_case(dir; T=Float32, d=2),
    "gpu_ring_d100" => dir -> initial_case(dir; d=100, halo=:ring),
    "gpu_online_d100" => dir -> initial_case(dir; d=100, halo=:online),
]
# The cases for timing on a GPU run only when named.
selected = length(ARGS) > 2 ? ARGS[3:end] : filter(n -> !startswith(n, "gpu_"), first.(cases))
for (name, run) in cases
    name in selected || continue
    dir = joinpath(OUT, name)
    mkpath(dir)
    CALLS[] = 0
    measure = try
        seconds = @elapsed carry = run(dir)
        # The repository's own dense helper returns nothing; its case.json holds the rounds.
        (; ok=true, seconds, target_calls=CALLS[], rounds=isnothing(carry) ? -1 : carry.rounds,
           admitted=isnothing(carry) ? -1 : carry.admitted,
           source_lines=countlines(joinpath(dir, "method.py")))
    catch e
        (; ok=false, error=sprint(showerror, e)[1:min(end, 2000)], target_calls=CALLS[])
    end
    open(io -> JSON.print(io, measure), joinpath(dir, "measure.json"), "w")
    println(name, ": ", measure)
    flush(stdout)
end
