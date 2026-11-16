module ReactiveKernelMethodsWarmupHMCExt

using ReactiveKernelMethods
using WarmupHMC
using Random: Xoshiro
using LinearAlgebra: Diagonal
import LogDensityProblems

struct NativeNUTS{F}
    problem_factory::F
    max_tree_depth::Int
end

function (binding::NativeNUTS)(rng, position, stepsize, inverse_mass, control)
    problem = binding.problem_factory(control)
    next_rng = copy(rng)
    step_rng = Xoshiro(rand(next_rng, UInt64))
    initial = FixedKernelNUTSState(step_rng, position;
        metric=Diagonal(sqrt.(inverse_mass)), stepsize,
        max_tree_depth=binding.max_tree_depth)
    result = fixed_kernel_nuts_step(initial, problem)
    q = copy(result.state.position)
    _, gradient = LogDensityProblems.logdensity_and_gradient(problem, q)
    (next_rng, q, gradient, result.stats.acceptance_rate, result.divergent)
end

function ReactiveKernelMethods.native_nuts(problem_factory;
        max_tree_depth=10, jax=JAXBinding("rkm_blackjax", "nuts_step"))
    BlackBoxKernel(:nuts; native=NativeBinding(NativeNUTS(problem_factory, max_tree_depth)), jax)
end

"""
Use WarmupHMC's existing diagonal continuous adaptation inside each frame.
Each window starts from the metric the previous window ended with
(`init = (; position, squared_scale)`); WarmupHMC's own initial step-size
search then finds the step size under that metric, so the method's
`step_size` input is not read natively.
"""
function ReactiveKernelMethods.native_adaptive_nuts(problem_factory)
    initialize = function (rng, position, control, window_length, step_size, inverse_mass)
        seed_rng = copy(rng)
        ContinuousNUTSState(Xoshiro(rand(seed_rng, UInt64)), problem_factory(control);
            init=(; position=copy(position), squared_scale=collect(Float64, inverse_mass)))
    end
    step = function (rng, state, control, adapting, window_end)
        # The public WHMC operation mutates its state. The method's published
        # cache values are read-only, so advance an independent copy.
        next_state = deepcopy(state)
        next_rng = copy(rng)
        rand(next_rng, UInt64)
        problem = problem_factory(control)
        result = continuous_nuts_step(next_state, problem; adapt=adapting)
        position = copy(result.state.position)
        density, gradient = LogDensityProblems.logdensity_and_gradient(problem, position)
        (next_rng, next_state, position, gradient, density, result.divergent)
    end
    tuning = state -> (state.stepsize, abs2.(state.scale.diag))
    (init=BlackBoxKernel(:sampler_init; native=NativeBinding(initialize),
            jax=JAXBinding("rkm_blackjax", "sampler_init")),
     step=BlackBoxKernel(:sampler_step; native=NativeBinding(step),
            jax=JAXBinding("rkm_blackjax", "sampler_step")),
     tuning=BlackBoxKernel(:sampler_tuning; native=NativeBinding(tuning),
            jax=JAXBinding("rkm_blackjax", "sampler_tuning")))
end

end
