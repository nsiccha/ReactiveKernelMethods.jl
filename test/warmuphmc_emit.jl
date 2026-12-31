# Emit the WarmupHMC warm-up for a scaled Gaussian with replayed randomness, run
# it natively, and write the module, its initial and final states and the
# Gaussian's scales to a caller-owned directory for test/warmuphmc_jax.py.
using ReactiveKernelMethods, JSON, Random
import ReactiveKernelsJAX
import ReactiveKernelMethods as RKM
import LogDensityProblems as LDP
# A warm-up that adapts its centring is built with the backend that
# differentiates its frame's maps.
import DifferentiationInterface as DI
import Enzyme

include(joinpath(@__DIR__, "warmuphmc_targets.jl"))

state_json(x::Tuple) = Dict("tuple" => [state_json(v) for v in x])
state_json(x::AbstractArray) = Dict("dtype" => string(eltype(x)), "shape" => collect(size(x)),
    "values" => vec(permutedims(x, ndims(x):-1:1)) .|> json_value)
state_json(x::Number) = Dict("dtype" => string(typeof(x)), "value" => json_value(x))
json_value(x::AbstractFloat) = isfinite(x) ? x : isnan(x) ? "nan" : x > 0 ? "inf" : "-inf"
json_value(x) = x

# `model=:one_cell` replays the one-cell funnel (y, sigma) with adaptive
# centring from control c0, so the case exercises selection and transport.
function emit_case(directory; seed, scales=Float64[], chains=3, n_draws=60, segment_evaluations=64,
        segment_length=32, max_tree_depth=6, halo=:ring, model=:gaussian, y=1.5, sigma=0.05, c0=0.0,
        transitions=4000, float_type::Type{T}=Float64) where {T}
    d = model === :one_cell ? 3 : length(scales)
    tapes = [warmuphmc_replay_tapes(Xoshiro(seed + i), T, d, transitions; max_tree_depth) for i in 1:chains]
    common = (; key=RKM._whmc_replay_key(tapes[1], 0), chain_key=tapes[1], n_draws, segment_evaluations,
        segment_length, max_tree_depth, recording_target=200, n_evaluations=200, halo)
    if model === :one_cell
        k = one_cell_kernels(T)
        proto = warmuphmc_prototype(T, d; common..., n_cells=1, control=T[c0], centering=:adapt, indices=[1])
        method = warmuphmc_method(; value_and_gradient=one_cell_target(OneCellFunnel(y, sigma)), prototype=proto,
            centering=k, ad_backend=DI.AutoEnzyme(), randomness=warmuphmc_randomness(:replay))
    else
        proto = warmuphmc_prototype(T, d; common...)
        method = warmuphmc_method(; value_and_gradient=gaussian_target(ScaledGaussian(scales)), prototype=proto,
            randomness=warmuphmc_randomness(:replay))
    end
    carried = warmuphmc_carried(method)
    mkpath(directory)
    write(joinpath(directory, "method.py"), jax_source(method, carried))
    starts = [T.((model === :one_cell ? 0.5 : 1.0) .* randn(Xoshiro(seed + 100 + i), d)) for i in 1:chains]
    states = [warmuphmc_state(method, proto; key=tapes[i], position=starts[i], inverse_mass=ones(T, d))
              for i in 1:chains]
    initial = [Dict(String(n) => state_json(read!(s, n)) for n in carried) for s in states]
    carry = quorum_state(states, method; min_completed=chains - 1)
    # A nonlinear target turns the two compilers' last-digit differences into
    # different trajectories over a whole run; the centring case stops at the
    # end of the round of its first transport, which is what it checks.
    stop = model === :one_cell ? (c -> any(s -> read!(s, :centering_updates) > 0, c.states)) : (c -> false)
    advance_streaming!(carry; stop)
    final = [Dict(String(n) => state_json(read!(s, n)) for n in carried) for s in states]
    open(joinpath(directory, "case.json"), "w") do io
        JSON.print(io, Dict("model" => String(model), "y" => y, "sigma" => sigma,
            "scales" => scales, "chains" => chains, "min_completed" => chains - 1,
            "rounds" => carry.rounds, "initial" => initial, "final" => final,
            "dtype" => string(T)))
    end
    carry
end

if abspath(PROGRAM_FILE) == @__FILE__
    directory = ARGS[1]
    kind = length(ARGS) > 1 ? Symbol(ARGS[2]) : :ring
    # The tape length sets every variate, so it selects the trajectories. With
    # 2000 transitions all three chains reach the first transport well
    # conditioned: one unit in the last place of a start moves no final value
    # by more than 1e-9. With 4000 the second chain turns that into 1e-6, more
    # than any two compilers can agree on.
    carry = kind === :centring ? emit_case(directory; seed=21, model=:one_cell, transitions=2000) :
        emit_case(directory; seed=21, scales=exp.(range(-2, 2; length=5)), halo=kind)
    println("native quorum: ", carry.rounds, " rounds, ", carry.admitted, " admitted")
end
