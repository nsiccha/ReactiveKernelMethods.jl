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

# A standard Gaussian inside a box of half-width `radius` around `center`. Outside
# the box the log density is +Inf, with the Gaussian's gradient: a value that a
# sampler must not take for a good one.
struct WalledGaussian
    center::Vector{Float64}
    radius::Float64
end
LDP.dimension(w::WalledGaussian) = length(w.center)
LDP.capabilities(::Type{WalledGaussian}) = LDP.LogDensityOrder{1}()
_walled(w, q) = (maximum(abs, q .- w.center) < w.radius ? -sum(abs2, q) / 2 : oftype(sum(q), Inf), -q)
LDP.logdensity(w::WalledGaussian, q) = first(_walled(w, q))
LDP.logdensity_and_gradient(w::WalledGaussian, q) = _walled(w, q)
walled_target(w) = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, control) -> _walled(w, q)))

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

# One partially centred cell. The model frame is (z, mu, log_tau), with
# x = mu + exp(log_tau) z observed as y with noise sigma; the sampler's first
# coordinate is x's frame at centredness c (z = (v - c mu) exp(-c log_tau)).
struct OneCellFunnel
    y::Float64
    sigma::Float64
end
LDP.dimension(::OneCellFunnel) = 3
LDP.capabilities(::Type{OneCellFunnel}) = LDP.LogDensityOrder{1}()
function _one_cell_model(m, x)
    z, mu, log_tau = x
    r = m.y - mu - exp(log_tau) * z
    value = -(z^2 + mu^2 + log_tau^2) / 2 - r^2 / (2 * m.sigma^2)
    (value, [-z + r * exp(log_tau) / m.sigma^2, -mu + r / m.sigma^2,
             -log_tau + r * exp(log_tau) * z / m.sigma^2])
end
LDP.logdensity(m::OneCellFunnel, x) = first(_one_cell_model(m, x))
LDP.logdensity_and_gradient(m::OneCellFunnel, x) = _one_cell_model(m, x)
function _one_cell_sampler(m, v, c)
    s = exp(-c * v[3])
    z = (v[1] - c * v[2]) * s
    value, g = _one_cell_model(m, [z, v[2], v[3]])
    (value - c * v[3], [g[1] * s, g[2] - c * s * g[1], g[3] - c * z * g[1] - c])
end
one_cell_target(m) = BlackBoxKernel(:value_and_gradient;
    native=NativeBinding((q, control) -> _one_cell_sampler(m, q, control[1])))

using ReactiveKernels: @kernel
using ReactiveKernelMethods: PureKernel
@kernel one_cell_map(position, control) = begin
    z = (position[1] - control[1] * position[2]) * exp(-control[1] * position[3])
    model_position = [z, position[2], position[3]]
    log_jacobian = -control[1] * position[3]
    return model_position, log_jacobian
end
@kernel one_cell_inverse(model_position, control) = begin
    v = control[1] * model_position[2] + model_position[1] * exp(control[1] * model_position[3])
    position = [v, model_position[2], model_position[3]]
end
@kernel one_cell_geometry(model_position) = begin
    location = [model_position[2]]
    log_scale = [model_position[3]]
    return location, log_scale
end
one_cell_kernels(::Type{T}=Float64) where {T} = (
    map=PureKernel(one_cell_map; have=(:position, :control), want=(:model_position, :log_jacobian),
        types=(position=Vector{T}, control=Vector{T})),
    from_model=PureKernel(one_cell_inverse; have=(:model_position, :control), want=:position,
        types=(model_position=Vector{T}, control=Vector{T})),
    geometry=PureKernel(one_cell_geometry; have=(:model_position,), want=(:location, :log_scale),
        types=(model_position=Vector{T},)),
    # One cell is a block of one: the warm-up's own leaf score is the right one.
    score=nothing)
