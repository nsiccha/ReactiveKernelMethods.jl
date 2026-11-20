# Held out from the sampler workload. Both models use the same callback signature.
mutable struct PrecisionGaussian
    precision::Float64
    calls::Int
end
function (m::PrecisionGaussian)(dst::Vector{Float64}, q::Vector{Float64}, control::Float64)
    m.calls += 1
    dst .= -m.precision .* q
    -m.precision * dot(q, q) / 2
end

function make_gaussian(settings)
    (; target=PrecisionGaussian(1.25, 0), q=collect(range(-0.4, 0.3; length=8)),
        control=0.0, step_size=settings["gaussian"]["step_size"])
end
