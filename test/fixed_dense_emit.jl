# The JAX replay checker and serialization are shared with the WarmupHMC case.
include("warmuphmc_emit.jl")

function emit_dense_case(directory)
    d, depth, chains = 3, 4, 2
    mkpath(directory)
    tapes = [warmuphmc_replay_tapes(Xoshiro(i), Float64, d, 256; max_tree_depth=depth) for i in 1:2chains]
    p = fixed_dense_prototype(Float64, d; key=RKM._whmc_replay_key(tapes[1],0), chain_key=tapes[1],
        sampling_key=tapes[2], segment_evaluations=5, n_draws=12, warmup=40, max_tree_depth=depth)
    scales = [1., 1.5, 0.75]
    m = fixed_dense_method(; value_and_gradient=gaussian_target(ScaledGaussian(scales)), prototype=p,
        randomness=warmuphmc_randomness(:replay))
    carried = warmuphmc_carried(m)
    write(joinpath(directory, "method.py"), jax_source(m, carried))
    states = [fixed_dense_state(m,p; key=tapes[i], sampling_key=tapes[i+chains],
        position=[0.1,0.2,-0.1]) for i in 1:chains]
    snapshot() = [Dict(String(n) => state_json(read!(s,n)) for n in carried) for s in states]
    initial = snapshot()
    c = quorum_state(states,m)
    advance_streaming!(c)
    @assert c.finished && c.admitted == chains
    open(joinpath(directory,"case.json"),"w") do io
        JSON.print(io, (; scales, chains, min_completed=chains, rounds=c.rounds, initial, final=snapshot()))
    end
    println("Dense replay: ", c.rounds, " rounds, warmup transitions ", read!.(states, :warmup_index))
end

if abspath(PROGRAM_FILE) == @__FILE__
    emit_dense_case(only(ARGS))
end
