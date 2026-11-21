# Analytic targets shared by the WarmupHMC warm-up tests.
import LogDensityProblems as LDP
using ReactiveKernelMethods: BlackBoxKernel, NativeBinding

struct ScaledGaussian
    scale::Vector{Float64}
end
LDP.dimension(g::ScaledGaussian) = length(g.scale)
LDP.capabilities(::Type{ScaledGaussian}) = LDP.LogDensityOrder{1}()
LDP.logdensity(g::ScaledGaussian, q) = -sum(abs2, q ./ g.scale) / 2
LDP.logdensity_and_gradient(g::ScaledGaussian, q) = (LDP.logdensity(g, q), -q ./ g.scale .^ 2)

# The JAX target is bound by the consumer: module.bind(value_and_gradient=...).
gaussian_target(g) = BlackBoxKernel(:value_and_gradient;
    native=NativeBinding((q, control) -> (s = eltype(q).(g.scale); (-sum(abs2, q ./ s) / 2, -q ./ s .^ 2))))
