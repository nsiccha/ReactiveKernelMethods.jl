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

# BlackJAX differentiates dot(metric * p, p) / 2 with respect to both
# occurrences of p. Preserve this arithmetic order for exact same-key replay.
@kernel _nuts_dense_kinetic_gradient(metric, p) = begin
    velocity = ((metric * p) ./ 2) .+ vec(transpose(p ./ 2) * metric)
end
@kernel _nuts_error(initial, energy) = begin
    delta = initial - energy
    error = ifelse(isnan(delta), oftype(delta, -Inf), delta)
end
@kernel _nuts_blackjax_turn(left, right, rho) = begin
    turn = (dot(left, rho) <= 0) | (dot(right, rho) <= 0)
end
@kernel _nuts_dhmc_turn(left, right, rho) = begin
    turn = (dot(left, rho) < 0) | (dot(right, rho) < 0)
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
# (`nuts`). One method for each metric whose velocity is a product with a
# matrix. Under any other metric a waiting run keeps its momenta only.
_nuts_keeps_velocities(metric::Symbol) = _nuts_keeps_velocities(Val(metric))
_nuts_keeps_velocities(::Val) = false
_nuts_keeps_velocities(::Val{:dense}) = true
_nuts_keeps_velocities(::Val{:lowrank}) = true

function _nuts_kernels(::Type{T}, metric, rule) where {T}
    V = Vector{T}
    K = _nuts_metric_type(T, metric)
    rk = _typed_kernel
    velocity = metric === :diagonal ? _nuts_diagonal_velocity :
        metric === :lowrank ? _nuts_lowrank_velocity : _nuts_dense_velocity
    drift = metric === :dense && rule === :blackjax ? _nuts_dense_kinetic_gradient : velocity
    turn = rule === :blackjax ? _nuts_blackjax_turn : _nuts_dhmc_turn
    momentum = metric === :diagonal ? rk(_nuts_diagonal_momentum, :momentum; metric=K, z=V) :
        metric === :lowrank ? rk(_nuts_lowrank_momentum, :momentum; metric=K, z=V) : nothing
    (; velocity=rk(velocity, :velocity; metric=K, p=V),
       drift_velocity=rk(drift, :velocity; metric=K, p=V),
       energy_error=rk(_nuts_error, :error; initial=T, energy=T),
       turn=rk(turn, :turn; left=V, right=V, rho=V),
       logaddexp=rk(_nuts_logaddexp, :total; a=T, b=T), momentum)
end
