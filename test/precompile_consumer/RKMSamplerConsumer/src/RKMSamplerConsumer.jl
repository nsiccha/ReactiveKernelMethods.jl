module RKMSamplerConsumer

import ReactiveKernelMethods as RKM
using PrecompileTools: @compile_workload

# The generated driver calls the oracle supplied to transition!.
unbound_target(q, control) = error("missing runtime oracle")

function prepare_sampler(method; entry...)
    prototypes = RKM.reactive_nuts_prototypes(method; entry...)
    inputs = RKM.nuts_inputs(method; cached=get(entry, :logdensity, nothing) !== nothing)
    outputs = RKM.nuts_outputs(method)
    program = RKM.resolve_method(method; valid=inputs, outputs)
    workspace = RKM.prepare_julia(program, prototypes; gradient=:eval)
    destinations = map(outputs) do name
        p = prototypes[name]
        p isa AbstractArray ? similar(p) : nothing
    end
    (; workspace, destinations, inputs=map(n -> prototypes[n], program.inputs), outputs)
end

function fixture()
    target = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding(unbound_target),
        jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
    method = RKM.reactive_nuts_method(; value_and_gradient=target, rule=:dynamichmc)
    q = zeros(8)
    prepare_sampler(method; key=UInt64(97), position=q, control=1.0,
        inverse_mass=ones(8), step_size=0.25, max_depth=4, logdensity=0.0, gradient=-q)
end

# A named entry makes the whole sampler specialization visible to --trace-compile.
@noinline function step(data, oracle::F) where F
    RKM.transition!(data.workspace, data.destinations, oracle; inputs=data.inputs)
end

struct TrainingGaussian end
function (::TrainingGaussian)(dest, q, control)
    @. dest = -control * q
    -control * sum(abs2, q) / 2
end

# Keep only types in the image. Each process prepares its own workspace and callback.
const trained_workspace = Ref{Type}()
const trained_oracle = Ref{Type}()
# RK's first preparation defines the generated kernel methods in this package.
# Train the transition in the next top-level expression, where those methods are visible.
@compile_workload fixture()
@compile_workload let data = fixture()
    model = TrainingGaussian()
    bound = RKM.bind_julia_oracle(data.workspace, model)
    trained_workspace[] = typeof(data.workspace)
    trained_oracle[] = typeof(bound)
    step(data, model)
    step(data, bound)
end

end
