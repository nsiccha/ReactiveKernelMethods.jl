using LinearAlgebra, JSON
import ReactiveKernelMethods as RKM
import RKMSamplerConsumer as C
include(joinpath(@__DIR__, "../../nuts/workspace.jl")) # GaussianOracle
include("sampler.jl")

# The direct arm is the target compiled into the transition, which `transition!` made of a
# target handed over as itself up to 0.1.95 and which takes `specialize_julia_oracle` after it.
function compare_workspace(sampler, target, bound)
    direct = C.step(separate_outputs(sampler), RKM.specialize_julia_oracle(target))
    target.calls = 0
    result = C.step(sampler, bound)
    n = NamedTuple{sampler.outputs}(result).n_states
    @assert isequal(result, direct) && target.calls == n > 0
    target.calls = 0
    bytes = @allocated C.step(sampler, bound)
    @assert target.calls == n && bytes == 0
    (; calls=target.calls, leaves=n, bytes, outputs=length(result))
end

function check_config(T, rule, metric, record)
    binding = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding(C.unbound_target),
        jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
    method = RKM.reactive_nuts_method(; value_and_gradient=binding, rule, metric,
        float_type=T, record_leaves=record)
    q = collect(range(T(-0.4), T(0.3); length=8))
    mass = metric === :diagonal ? ones(T, 8) : Matrix(SymTridiagonal(ones(T, 8), fill(T(0.08), 7)))
    sampler = C.prepare_sampler(method; position=q, control=zero(T), step_size=T(0.25),
        key=UInt64(97), inverse_mass=mass, max_depth=4, logdensity=-dot(q,q)/2, gradient=-q)
    target = GaussianOracle(0)
    bound = RKM.bind_julia_oracle(sampler.workspace, target)
    result = compare_workspace(sampler, target, bound)
    (; precision=string(T), rule, metric, record, result...)
end

BLAS.set_num_threads(1)
rows = [check_config(T, rule, metric, record)
    for T in (Float32, Float64) for rule in (:dynamichmc, :blackjax)
    for metric in (:diagonal, :dense) for record in (false, true)]
open(io -> JSON.print(io, rows, 2), only(ARGS), "w")
println("Verified ", length(rows), " cached NUTS workspace configurations")
