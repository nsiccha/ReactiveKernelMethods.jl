using LinearAlgebra: dot

# Policies whose arithmetic is shared by multiple NUTS tree operations.
@kernel _nuts_diagonal_velocity(metric, p) = begin
    velocity = metric .* p
end
@kernel _nuts_dense_velocity(metric, p) = begin
    velocity = metric * p
end

# C = D^½ R with R = I + U (S^½ - I) Uᵀ. Store w = Cᵀp and draw it
# directly from a standard normal. The kick takes Cᵀg and the drift Cw.
# Even with imperfect columns these are transposes of one another. No
# inverse or subtraction S - 1 enters the kinetic energy or the velocity.
@traceable _lowrank_root(U, S, x) = x .+ U * ((sqrt.(S) .- 1) .* (transpose(U) * x))
@kernel _lowrank_pull(metric, g) = begin
    pulled = _lowrank_root(metric[2], metric[3], sqrt.(metric[1]) .* g)
end
@kernel _lowrank_push(metric, w) = begin
    pushed = sqrt.(metric[1]) .* _lowrank_root(metric[2], metric[3], w)
end
# The derivative of the kinetic energy in w coordinates. Tests of a turn
# pair it with the sum of momenta in those same coordinates.
@kernel _nuts_standard_velocity(metric, p) = begin
    velocity = copy(p)
end
@kernel _lowrank_phasepoint(position, momentum, inverse_mass, control, target, kinetic_velocity,
        pull_gradient, push_velocity) = begin
    logdensity, gradient = target(position, control)
    velocity = kinetic_velocity(inverse_mass, momentum)
    pulled_gradient = pull_gradient(inverse_mass, gradient)
    pushed_velocity = push_velocity(inverse_mass, momentum)
    energy = dot(momentum, momentum) / 2 - logdensity
end
_nuts_phase(metric) = metric === :lowrank ? _lowrank_phasepoint : euclidean_phasepoint
function _factor_bindings(::Type{T}, metric) where T
    metric === :lowrank || return (;)
    K = _nuts_metric_type(T, metric)
    (; leapfrog! = _factor_leapfrog!,
       pull_gradient=_typed_kernel(_lowrank_pull, :pulled; metric=K, g=Vector{T}),
       push_velocity=_typed_kernel(_lowrank_push, :pushed; metric=K, w=Vector{T}))
end

# The low-rank metric's three entry arguments as the one value the shared tree
# reads where the other metrics read `inverse_mass`.
@kernel _nuts_lowrank_metric(inverse_mass, metric_directions, metric_variances) = begin
    metric = (inverse_mass, metric_directions, metric_variances)
end
# A momentum from standard normals `z`, distributed with covariance M.
@kernel _nuts_diagonal_momentum(metric, z) = begin
    momentum = z ./ sqrt.(metric)
end
@kernel _nuts_lowrank_momentum(metric, z) = begin
    momentum = copy(z)
end
# The same for a matrix M⁻¹ = L L': L'⁻¹ z has the covariance (L L')⁻¹ = M.
# The factor is a 64-bit one, and the momentum has the type of z.
@kernel _dense_momentum(metric, z) = begin
    lower = ReactiveKernels.rk_cholesky_lower(metric)
    momentum = oftype.(z, transpose(lower) \ z)
end

# The momentum's draw from a stream (`_stream_momentum`) for these two metrics:
# the same normal numbers, rounded to the chain's type and mapped as above.
@kernel _stream_dense_momentum(key, position, inverse_mass) = begin
    normals = oftype.(position, random_normals(random_fold(key, 0), 0, length(position)))
    momentum = _dense_momentum(inverse_mass, normals)
    tree_key = key
end
@kernel _stream_lowrank_momentum(key, position, inverse_mass) = begin
    normals = oftype.(position, random_normals(random_fold(key, 0), 0, length(position)))
    momentum = _nuts_lowrank_momentum(inverse_mass, normals)
    tree_key = key
end
const _STREAM_MOMENTA = (; dense=_stream_dense_momentum, lowrank=_stream_lowrank_momentum)

@kernel _nuts_error(initial, energy) = begin
    delta = initial - energy
    error = ifelse(isnan(delta), oftype(delta, -Inf), delta)
end
@kernel _nuts_logaddexp(a, b) = begin
    total = LogExpFunctions.logaddexp(a, b)
end

# The type of each metric's value, as the shared tree reads it.
_nuts_metric_type(::Type{T}, metric::Symbol) where {T} = _nuts_metric_type(T, Val(metric))
_nuts_metric_type(::Type{T}, ::Val{:diagonal}) where {T} = Vector{T}
_nuts_metric_type(::Type{T}, ::Val{:dense}) where {T} = Matrix{T}
_nuts_metric_type(::Type{T}, ::Val{:lowrank}) where {T} = Tuple{Vector{T},Matrix{T},Vector{T}}
_nuts_metric_type(::Type{T}, ::Val{M}) where {T,M} = throw(ArgumentError("unknown metric $M"))

# Whether a run of the tree that waits keeps the velocities at its ends
# (`nuts`), on every target. One method for each metric that keeps them.
# Under any other metric a waiting run keeps its momenta only.
#
# The dense metric keeps them to save a matrix product. For low rank the
# turning velocity is w itself. The optional kept form of a segment is
# retained for callers that ask for that layout.
_nuts_keeps_velocities(metric::Symbol) = _nuts_keeps_velocities(Val(metric))
_nuts_keeps_velocities(::Val) = false
_nuts_keeps_velocities(::Val{:dense}) = true

function _nuts_kernels(::Type{T}, metric, rule) where {T}
    V = Vector{T}
    K = _nuts_metric_type(T, metric)
    rk = _typed_kernel
    velocity = metric === :diagonal ? _nuts_diagonal_velocity :
        metric === :lowrank ? _nuts_standard_velocity : _nuts_dense_velocity
    momentum = metric === :diagonal ? rk(_nuts_diagonal_momentum, :momentum; metric=K, z=V) :
        metric === :lowrank ? rk(_nuts_lowrank_momentum, :momentum; metric=K, z=V) : nothing
    (; velocity=rk(velocity, :velocity; metric=K, p=V),
       # BlackJAX moves the position along the gradient of dot(M⁻¹ p, p) / 2,
       # which it differentiates in both occurrences of p: two products with
       # a dense M⁻¹, each halved. M⁻¹ is symmetric, so that is M⁻¹ p, the
       # velocity, and one product.
       drift_velocity=rk(velocity, :velocity; metric=K, p=V),
       energy_error=rk(_nuts_error, :error; initial=T, energy=T),
       logaddexp=rk(_nuts_logaddexp, :total; a=T, b=T), momentum)
end
