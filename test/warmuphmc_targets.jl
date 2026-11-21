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

# Independent logistic coordinates (density ∝ sech²(q / 2s)): heavier tails and
# a bounded gradient, so the halo's leaves decide the refit, where a Gaussian's
# sd(q)/sd(g) is its variance for any leaves.
struct ScaledLogistic
    scale::Vector{Float64}
end
_logcosh(z) = abs(z) + log1p(exp(-2abs(z))) - log(oftype(z, 2))
LDP.dimension(g::ScaledLogistic) = length(g.scale)
LDP.capabilities(::Type{ScaledLogistic}) = LDP.LogDensityOrder{1}()
_logistic_value_and_gradient(s, q) = (-2sum(_logcosh.(q ./ (2 .* s))), -tanh.(q ./ (2 .* s)) ./ s)
LDP.logdensity(g::ScaledLogistic, q) = first(_logistic_value_and_gradient(g.scale, q))
LDP.logdensity_and_gradient(g::ScaledLogistic, q) = _logistic_value_and_gradient(g.scale, q)
logistic_target(g) = BlackBoxKernel(:value_and_gradient;
    native=NativeBinding((q, control) -> _logistic_value_and_gradient(eltype(q).(g.scale), q)))
