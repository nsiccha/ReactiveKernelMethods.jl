using LinearAlgebra: dot

# Policies whose arithmetic is shared by multiple NUTS tree operations.
@kernel _nuts_value(pair) = begin
    value = pair[1]
end
@kernel _nuts_gradient(pair) = begin
    gradient = pair[2]
end
@kernel _nuts_diagonal_velocity(metric, p) = begin
    velocity = metric .* p
end
@kernel _nuts_dense_velocity(metric, p) = begin
    velocity = metric * p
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
    high = max(a, b)
    total = ifelse(isfinite(high), high + log1p(exp(-abs(a - b))), high)
end

function _nuts_kernels(::Type{T}, metric, rule) where {T}
    V = Vector{T}
    K = metric === :diagonal ? V : Matrix{T}
    rk(spec, want; types...) = PureKernel(spec; have=Tuple(keys(types)), want, types=(; types...))
    velocity = metric === :diagonal ? _nuts_diagonal_velocity : _nuts_dense_velocity
    drift = metric === :dense && rule === :blackjax ? _nuts_dense_kinetic_gradient : velocity
    turn = rule === :blackjax ? _nuts_blackjax_turn : _nuts_dhmc_turn
    (; value=rk(_nuts_value, :value; pair=Tuple{T,V}),
       gradient=rk(_nuts_gradient, :gradient; pair=Tuple{T,V}),
       velocity=rk(velocity, :velocity; metric=K, p=V),
       drift_velocity=rk(drift, :velocity; metric=K, p=V),
       energy_error=rk(_nuts_error, :error; initial=T, energy=T),
       turn=rk(turn, :turn; left=V, right=V, rho=V),
       logaddexp=rk(_nuts_logaddexp, :total; a=T, b=T))
end
