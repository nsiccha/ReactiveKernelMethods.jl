using LinearAlgebra: dot

# Policies whose arithmetic is shared by multiple NUTS tree operations.
@kernel _nuts_diagonal_velocity(metric, p) = begin
    velocity = metric .* p
end
@kernel _nuts_dense_velocity(metric, p) = begin
    velocity = metric * p
end

# The low-rank metric `(D, U, S)`: M⁻¹ = D^½ (I + U (S - 1) Uᵀ) D^½, with `D` the
# diagonal inverse mass, `U` (d × k) orthonormal columns and `S` the variance
# along each column in the frame scaled by `D`. Every product is O(dk). The
# diagonal term is computed as the diagonal metric computes it, so a metric
# with zero columns and `S = 1` gives the diagonal's velocity and momentum bit
# for bit: the added low-rank terms are exact zeros.
@traceable _lowrank_velocity(D, U, S, p) =
    D .* p .+ sqrt.(D) .* (U * ((S .- 1) .* (transpose(U) * (sqrt.(D) .* p))))
# Momentum from standard normals `z` with covariance M: p = D^-½ (z + U (S^-½ - 1) Uᵀ z).
@traceable _lowrank_momentum(D, U, S, z) = (z .+ U * ((inv.(sqrt.(S)) .- 1) .* (transpose(U) * z))) ./ sqrt.(D)
@kernel _nuts_lowrank_velocity(metric, p) = begin
    velocity = _lowrank_velocity(metric[1], metric[2], metric[3], p)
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
    momentum = _lowrank_momentum(metric[1], metric[2], metric[3], z)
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
    (; momentum) = _dense_momentum(inverse_mass, normals)
    tree_key = key
end
@kernel _stream_lowrank_momentum(key, position, inverse_mass) = begin
    normals = oftype.(position, random_normals(random_fold(key, 0), 0, length(position)))
    (; momentum) = _nuts_lowrank_momentum(inverse_mass, normals)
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
# The dense metric keeps them: its velocity is a product with a full matrix.
# The low-rank metric does not, though its velocity is a product too. Kept
# velocities made its native transition faster (0.63 to 0.68 of the time) and
# a call for 512 chains on a GPU slower (1.5 to 1.7 times in the segment, and
# 1.4 to 1.6 times in the one-step form at 100 dimensions). The tree of the
# one-step form is a state that its callers keep and save, so its fields must
# not depend on where it runs. The tree of a segment lives inside one call,
# so there a caller can ask for the other form (`nuts_segment_method`,
# `keep_velocities`).
_nuts_keeps_velocities(metric::Symbol) = _nuts_keeps_velocities(Val(metric))
_nuts_keeps_velocities(::Val) = false
_nuts_keeps_velocities(::Val{:dense}) = true

function _nuts_kernels(::Type{T}, metric, rule) where {T}
    V = Vector{T}
    K = _nuts_metric_type(T, metric)
    rk = _typed_kernel
    velocity = metric === :diagonal ? _nuts_diagonal_velocity :
        metric === :lowrank ? _nuts_lowrank_velocity : _nuts_dense_velocity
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
