# Emit centring on the emitted NUTS with replayed randomness, run it natively,
# and write the module with its initial and final states to a caller-owned
# directory for test/warmuphmc_jax.py. The JAX replay checker and the
# serialization are shared with the WarmupHMC case.
include("warmuphmc_emit.jl")

# Any number of partially centred cells. The sampler holds (v, mu, s), a cell's
# three values at its index in each third. The model frame is (z, mu, s) with
# z = (v - c mu) exp(-c s) at centredness c, and its density is standard normal.
@kernel cells_to_model(position, control) = begin
    n = length(control)
    mu = position[n+1:2n]
    s = position[2n+1:3n]
    z = (position[1:n] .- control .* mu) .* exp.(-control .* s)
    model_position = vcat(z, mu, s)
end
@kernel cells_from_model(model_position, control) = begin
    n = length(control)
    mu = model_position[n+1:2n]
    s = model_position[2n+1:3n]
    v = control .* mu .+ model_position[1:n] .* exp.(control .* s)
    position = vcat(v, mu, s)
end
@kernel cells_log_jacobian(position, control) = begin
    n = length(control)
    log_jacobian = -sum(control .* position[2n+1:3n])
end
@kernel cells_geometry(model_position) = begin
    n = div(length(model_position), 3)
    location = model_position[n+1:2n]
    log_scale = model_position[2n+1:3n]
    return location, log_scale
end
# The density in the sampler's frame and its gradient, in the order of
# operations of the checker's JAX target.
function cells_sampler(q, c)
    n = length(c)
    mu, s = q[n+1:2n], q[2n+1:3n]
    a = exp.(-c .* s)
    z = (q[1:n] .- c .* mu) .* a
    value = -(sum(z .* z) + sum(mu .* mu) + sum(s .* s)) / 2 - sum(c .* s)
    (value, vcat(-z .* a, -mu .+ c .* z .* a, -s .+ c .* z .* z .- c))
end
function cells_method(prototype)
    V = Vector{eltype(prototype.position)}
    pure(spec, have, want) = PureKernel(spec; have, want, types=NamedTuple{have}((V, V)[1:length(have)]))
    adaptive_centering_method(; to_model=pure(cells_to_model, (:position, :control), :model_position),
        from_model=pure(cells_from_model, (:model_position, :control), :position),
        log_jacobian=pure(cells_log_jacobian, (:position, :control), :log_jacobian),
        geometry=pure(cells_geometry, (:model_position,), (:location, :log_scale)),
        value_and_gradient=BlackBoxKernel(:value_and_gradient; native=NativeBinding(cells_sampler)),
        prototype, randomness=warmuphmc_randomness(:replay))
end

function centering_case(directory, method, prototype, tapes, starts, source, model)
    T = eltype(prototype.position)
    carried = warmuphmc_carried(method)
    mkpath(directory)
    write(joinpath(directory, "method.py"), source)
    states = [centering_state(method, prototype; key=tapes[i], position=starts[i]) for i in eachindex(tapes)]
    snapshot() = [Dict(String(n) => state_json(read!(s, n)) for n in carried) for s in states]
    initial = snapshot()
    carry = quorum_state(states, method; min_completed=length(states))
    # The two compilers round differently in the last digit, and a chain
    # amplifies that over a whole run. The case stops at the end of the round in
    # which a chain first continues in the frame of new controls: by then it
    # has adapted the step size, scored a window, refitted the metric, selected
    # and moved.
    moved(c) = any(s -> read!(s, :control) != prototype.control, c.states)
    advance_streaming!(carry; stop=moved)
    moved(carry) || error("no chain changed its controls")
    open(joinpath(directory, "case.json"), "w") do io
        JSON.print(io, merge(model, Dict("scales" => Float64[], "chains" => length(states),
            "min_completed" => length(states), "rounds" => carry.rounds, "initial" => initial,
            "final" => snapshot(), "dtype" => string(T))))
    end
    println("Centring replay (", model["model"], "): ", carry.rounds, " rounds, transitions ",
        read!.(states, :transitions), ", windows ", read!.(states, :window_index),
        ", controls ", read!.(states, :control))
    carry
end

# One cell of a funnel with an informative observation, where the centred
# frame is the better one, with the NUTS rule of DynamicHMC.
function emit_centering_case(directory; seed=41, chains=2, y=1.5, sigma=0.05, c0=0.0,
        rule=:dynamichmc, float_type::Type{T}=Float64) where {T}
    d, depth = 3, 5
    V = Vector{T}
    tapes = [warmuphmc_replay_tapes(Xoshiro(seed + i), T, d, 400; max_tree_depth=depth) for i in 1:chains]
    prototype = adaptive_centering_prototype(T, d; indices=[1], control=T[c0],
        key=RKM._whmc_replay_key(tapes[1], 0), chain_key=tapes[1], window_length=20, n_draws=40,
        max_windows=6, segment_evaluations=24, segment_length=12, max_tree_depth=depth, rule)
    k = one_cell_kernels(T)
    frame(want) = PureKernel(one_cell_map; have=(:position, :control), want,
        types=(position=V, control=V))
    method = adaptive_centering_method(; to_model=frame(:model_position),
        log_jacobian=frame(:log_jacobian), from_model=k.from_model, geometry=k.geometry,
        value_and_gradient=one_cell_target(OneCellFunnel(y, sigma)), prototype,
        randomness=warmuphmc_randomness(:replay))
    starts = [T.(0.5 .* randn(Xoshiro(seed + 100 + i), d)) for i in 1:chains]
    centering_case(directory, method, prototype, tapes, starts, jax_source(method, warmuphmc_carried(method)),
        Dict("model" => "one_cell", "y" => y, "sigma" => sigma))
end

# The emitted module takes every size and setting from the states it is given.
# The module written here is emitted for one cell, eleven candidates, trees of
# depth five and a quorum schedule; the case runs two cells, five candidates
# and trees of depth four on a fixed schedule, which selects controls at every
# window, with other window, round and trace lengths. Both use BlackJAX's rule.
function emit_sizes_case(directory; seed=61, chains=2, float_type::Type{T}=Float64) where {T}
    settings(cells, depth; kwargs...) = begin
        tapes = [warmuphmc_replay_tapes(Xoshiro(seed + i), T, 3cells, 400; max_tree_depth=depth) for i in 1:chains]
        prototype = adaptive_centering_prototype(T, 3cells; indices=collect(1:cells), rule=:blackjax,
            key=RKM._whmc_replay_key(tapes[1], 0), chain_key=tapes[1], max_tree_depth=depth, kwargs...)
        (; tapes, prototype, method=cells_method(prototype))
    end
    emitted = settings(1, 5; control=T[0.5])
    run = settings(2, 4; control=T[0.4, 0.7], candidates=T[0, 0.25, 0.5, 0.75, 1], schedule=:fixed,
        max_windows=2, window_length=16, n_draws=24, segment_evaluations=20, segment_length=7)
    source = jax_source(emitted.method, warmuphmc_carried(emitted.method))
    source == jax_source(run.method, warmuphmc_carried(run.method)) ||
        error("the emitted module depends on the sizes of its prototype")
    starts = [T.(0.5 .* randn(Xoshiro(seed + 100 + i), 6)) for i in 1:chains]
    centering_case(directory, run.method, run.prototype, run.tapes, starts, source, Dict("model" => "cells"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) > 1 && ARGS[2] == "sizes" ? emit_sizes_case(ARGS[1]) : emit_centering_case(ARGS[1])
end
