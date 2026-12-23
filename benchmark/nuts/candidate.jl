# Load after references.jl in a comparator environment that includes RKM.
import ReactiveKernelMethods as RKM

struct CandidateState{V,T}
    position::V
    logdensity::T
    gradient::V
    bank::Bool
end
chain_position(state::CandidateState) = state.position

function initialize(::Val{:Candidate}, rng, target, q, step_size)
    joint(q, _) = LDP.logdensity_and_gradient(target, q)
    # Local names: `value` and `gradient` below belong to the enclosing function, and a
    # closure that assigned to them would box both and lose the type of its result.
    function oracle!(destination, q, control)
        local_value, local_gradient = joint(q, control)
        copyto!(destination, local_gradient)
        local_value
    end
    binding = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding(joint),
        jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
    method = RKM.reactive_nuts_method(; value_and_gradient=binding, rule=:dynamichmc)
    value, gradient = joint(q, nothing)
    prototypes = RKM.reactive_nuts_prototypes(method; key=zero(UInt64), position=q,
        control=0.0, step_size, inverse_mass=ones(length(q)), max_depth=SETTINGS["max_depth"],
        logdensity=value, gradient)
    inputs = RKM.nuts_inputs(method)
    program = RKM.resolve_method(method; valid=inputs, locals=RKM.nuts_locals(method),
        outputs=(:position, :logdensity, :gradient, :n_states, :diverged))
    workspace = RKM.prepare_julia(program, prototypes; gradient=:eval)
    template = NamedTuple{inputs}(prototypes)
    banks = ntuple(_ -> (similar(q), nothing, similar(q), nothing, nothing), 2)
    function transition(state)
        arguments = RKM.resolved_inputs(template,
            (; key=rand(rng, UInt64), state.position, state.logdensity, state.gradient))
        dest = banks[1 + state.bank]
        pos, logp, grad, n, divergent = RKM.transition!(workspace, dest, oracle!; inputs=arguments)
        CandidateState(pos, logp, grad, !state.bank), n, divergent
    end
    transition, CandidateState(q, value, gradient, false)
end
