push!(LOAD_PATH, @__DIR__)
import RKMSamplerConsumer as C
using Serialization: serialize

# This callable exists only after the consumer image has been loaded.
struct HeldOutGaussian
    precision::Float64
    calls::Base.RefValue{Int}
end
function (model::HeldOutGaussian)(dest, q, control)
    model.calls[] += 1
    scale = control * model.precision
    @. dest = -scale * q
    -scale * sum(abs2, q) / 2
end

mode, result_file, image_id = ARGS
@assert string(Base.module_build_id(C)) == image_id "the probe loaded a different consumer image"

function first_transition(mode)
    data = C.fixture()
    @assert isassigned(C.trained_workspace) "the downstream package workload did not run"
    @assert typeof(data.workspace) === C.trained_workspace[] "workspace or driver type changed across processes"
    model = HeldOutGaussian(1.75, Ref(0))
    if mode == "bound"
        oracle = C.RKM.bind_julia_oracle(data.workspace, model)
        @assert typeof(oracle) === C.trained_oracle[]
    elseif mode == "direct"
        oracle = model
    else
        error("unknown probe mode $mode")
    end

    result = NamedTuple{data.outputs}(C.step(data, oracle))
    @assert model.calls[] == result.n_states > 0
    @assert any(!iszero, result.position)
    @assert result.gradient == -model.precision .* result.position
    @assert result.logdensity == -model.precision * sum(abs2, result.position) / 2
    result
end

result = first_transition(mode)
open(io -> serialize(io, result), result_file, "w")
