# Emit the WarmupHMC warm-up for a scaled Gaussian with replayed randomness, run
# it natively, and write the module, its initial and final states and the
# Gaussian's scales to a caller-owned directory for test/warmuphmc_jax.py.
using ReactiveKernelMethods, JSON, Random
import ReactiveKernelMethods as RKM
import LogDensityProblems as LDP

include(joinpath(@__DIR__, "warmuphmc_targets.jl"))

state_json(x::Tuple) = Dict("tuple" => [state_json(v) for v in x])
state_json(x::AbstractArray) = Dict("dtype" => string(eltype(x)), "shape" => collect(size(x)),
    "values" => vec(permutedims(x, ndims(x):-1:1)) .|> json_value)
state_json(x::Number) = Dict("dtype" => string(typeof(x)), "value" => json_value(x))
json_value(x::AbstractFloat) = isfinite(x) ? x : isnan(x) ? "nan" : x > 0 ? "inf" : "-inf"
json_value(x) = x

function emit_case(directory; seed, scales, chains=3, n_draws=60, segment_evaluations=64,
        segment_length=32, max_tree_depth=6, halo=:ring,
        transitions=4000, float_type::Type{T}=Float64) where {T}
    g = ScaledGaussian(scales)
    d = length(scales)
    tapes = [warmuphmc_replay_tapes(Xoshiro(seed + i), T, d, transitions; max_tree_depth) for i in 1:chains]
    proto = warmuphmc_prototype(T, d; key=RKM._whmc_replay_key(tapes[1], 0), chain_key=tapes[1],
        n_draws, segment_evaluations, segment_length, max_tree_depth, recording_target=200, n_evaluations=200,
        halo)
    method = warmuphmc_method(; value_and_gradient=gaussian_target(g), prototype=proto,
        randomness=warmuphmc_randomness(:replay))
    carried = warmuphmc_carried(method)
    write(joinpath(directory, "method.py"), jax_source(method, carried))
    starts = [T.(randn(Xoshiro(seed + 100 + i), d)) for i in 1:chains]
    states = [warmuphmc_state(method, proto; key=tapes[i], position=starts[i], inverse_mass=ones(T, d))
              for i in 1:chains]
    initial = [Dict(String(n) => state_json(read!(s, n)) for n in carried) for s in states]
    carry = quorum_state(states, method; min_completed=chains - 1)
    advance_streaming!(carry)
    final = [Dict(String(n) => state_json(read!(s, n)) for n in carried) for s in states]
    open(joinpath(directory, "case.json"), "w") do io
        JSON.print(io, Dict("scales" => scales, "chains" => chains, "min_completed" => chains - 1,
            "rounds" => carry.rounds, "initial" => initial, "final" => final,
            "dtype" => string(T)))
    end
    carry
end

if abspath(PROGRAM_FILE) == @__FILE__
    directory = ARGS[1]
    halo = length(ARGS) > 1 ? Symbol(ARGS[2]) : :ring
    carry = emit_case(directory; seed=21, scales=exp.(range(-2, 2; length=5)), halo)
    println("native quorum: ", carry.rounds, " rounds, ", carry.admitted, " admitted")
end
