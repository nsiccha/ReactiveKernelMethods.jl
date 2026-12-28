# Run from the RKM project with the native emitter's RK extensions loaded.
using ReactiveKernelMethods
using LinearAlgebra: Diagonal, diag
isdefined(@__MODULE__, :DHMCReplay) || include("replay.jl")

function replay_arguments(input, value_gradient!; rule=:dynamichmc)
    position = input.position
    gradient = similar(position)
    logdensity = value_gradient!(gradient, position)
    diagonal = input.inverse_mass isa Diagonal
    inverse_mass = diagonal ? diag(input.inverse_mass) : input.inverse_mass
    depth = input.max_depth
    forward = [isodd(input.directions >> i) for i in 0:(depth-1)]
    uniforms = input.uniforms
    # Reference and candidate visit the same leaves, but select proposals in
    # different orders. The comparison tests the full marginal probability.
    leaf_draws = [uniforms[mod1(i, length(uniforms))] for i in 1:(2^depth-1)]
    doubling_draws = [uniforms[mod1(i, length(uniforms))] for i in 1:depth]
    key = (input.momentum, forward, leaf_draws, doubling_draws)
    entry = (; key, position, control=0.0, step_size=input.step_size, inverse_mass,
             max_depth=depth, divergence_threshold=-input.min_delta, logdensity, gradient)
    joint(q, control) = begin
        g = similar(q)
        value_gradient!(g, q), g
    end
    target = BlackBoxKernel(:eval; native=NativeBinding(joint), jax=JAXBinding("rkm_nuts", "value_gradient"))
    method = reactive_nuts_method(; value_and_gradient=target, rule,
        metric=diagonal ? :diagonal : :dense, randomness=nuts_randomness(:injected), record_leaves=true)
    method, entry
end

replay_destination(x::AbstractArray) = similar(x)
replay_destination(x::Tuple) = map(replay_destination, x)
replay_destination(x) = nothing

function candidate_replay(backend, input, value_gradient!)
    method, entry = replay_arguments(input, value_gradient!)
    outputs = nuts_outputs(method)
    state = reactive_nuts_state(method; entry...)
    if backend === :interpreter
        run!(state, method)
        values = map(name -> read!(state, name), outputs)
    else
        program = resolve_method(method, state; outputs)
        args = resolved_inputs(program, state)
        if backend === :resolved
            values = run_resolved(program, args...)
        elseif backend === :native
            prototypes = reactive_nuts_prototypes(method; entry...)
            workspace = prepare_julia(program, prototypes; gradient=:eval)
            destinations = map(name -> replay_destination(prototypes[name]), outputs)
            oracle!(g, q, control) = value_gradient!(g, q)
            values = transition!(workspace, destinations, oracle!; inputs=args)
        else
            throw(ArgumentError("unknown replay backend $backend"))
        end
    end
    result = NamedTuple{outputs}(values)
    termination = result.diverged ? :divergent : result.turning ? :turning : :max_depth
    retained = 1:(result.n_states + 1)
    (; steps=result.n_states, result.depth, termination, result.acceptance_rate,
       energy_errors=result.energy_errors[retained], weights=result.leaf_weights[retained])
end

const REPLAY_BACKENDS = (:interpreter, :resolved, :native)

# Every stored transition on each backend. test/dhmc_transitions.jl calls this too.
function check_backends(backends=REPLAY_BACKENDS)
    for backend in backends
        DHMCReplay.check_replay((input, oracle!) -> candidate_replay(backend, input, oracle!);
            name="DynamicHMC trajectory replay, $backend")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) ? check_backends() : check_backends(Symbol.(ARGS))
end
