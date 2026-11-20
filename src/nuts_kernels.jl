# Pure RK recipes used by the reactive transition. Indices passed to row
# operations are zero-based, including the initial entry of the leaf tape.
using LinearAlgebra: dot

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
# Both occurrences of p contribute to the derivative of dot(metric*p, p)/2.
# BlackJAX's dense integrator uses this evaluation order even for symmetric A.
@kernel _nuts_dense_kinetic_gradient(metric, p) = begin
    velocity = ((metric * p) ./ 2) .+ vec(transpose(p ./ 2) * metric)
end
@kernel _nuts_kinetic(p, v) = begin
    kinetic = dot(v, p) / 2
end
@kernel _nuts_energy(kinetic, value) = begin
    energy = -value + kinetic
end
@kernel _nuts_signed_step(forward, step) = begin
    dt = ifelse(forward, step, -step)
end
@kernel _nuts_kick(p, dt, g) = begin
    next = p .+ (dt / 2) .* g
end
@kernel _nuts_drift(q, dt, v) = begin
    next = q .+ dt .* v
end
@kernel _nuts_error(initial, energy) = begin
    delta = initial - energy
    error = ifelse(isnan(delta), oftype(delta, -Inf), delta)
end
@kernel _nuts_divergence(error, threshold) = begin
    divergent = error < -threshold
end
@kernel _nuts_accept(error) = begin
    log_accept = min(error, zero(error))
end
@kernel _nuts_outer(depth, limit, divergent, turning) = begin
    active = (depth < limit) & !divergent & !turning
end
@kernel _nuts_merge_pending(bits, turning) = begin
    active = (rem(bits, 2) == 1) & !turning
end
@kernel _nuts_bisect(bits) = begin
    parent = div(bits, 2)
end
@kernel _nuts_increment(i) = begin
    next = i + 1
end
@kernel _nuts_twice(i) = begin
    next = 2 * i
end
@kernel _nuts_first(i) = begin
    first = i == 0
end
@kernel _nuts_valid(divergent, turning) = begin
    valid = !divergent & !turning
end
@kernel _nuts_sum(a, b) = begin
    total = a .+ b
end
@kernel _nuts_from_prefix(running, prefix, first) = begin
    total = (running .- prefix) .+ first
end
@kernel _nuts_center_sum(total, a, b) = begin
    rho = total .- (b .+ a) ./ 2
end
@kernel _nuts_blackjax_turn(left, right, rho) = begin
    turn = (dot(left, rho) <= 0) | (dot(right, rho) <= 0)
end
@kernel _nuts_dhmc_turn(left, right, rho) = begin
    turn = (dot(left, rho) < 0) | (dot(right, rho) < 0)
end
@kernel _nuts_either(a, b) = begin
    either = a | b
end
@kernel _nuts_logadd(a, b) = begin
    high = max(a, b)
    total = ifelse(isfinite(high), high + log1p(exp(-abs(a - b))), high)
end
@kernel _nuts_leaf_prob(weight, old) = begin
    probability = inv(one(old) + exp(old - weight))
end
@kernel _nuts_switch_prob(weight, old) = begin
    log_switch = min(weight - old, zero(old))
    probability = exp(log_switch)
end
@kernel _nuts_rate(log_accept, count) = begin
    rate = exp(log_accept) / count
end
@kernel _nuts_row(matrix, i) = begin
    row = matrix[i + 1, :]
end
@traceable function _nuts_with_row(matrix, i, row)
    result = copy(matrix)
    for j in eachindex(row)
        result[i + 1, j] = row[j]
    end
    result
end
@kernel _nuts_put_row(matrix, i, row) = begin
    result = _nuts_with_row(matrix, i, row)
end
@traceable function _nuts_with_entry(buffer, i, x)
    result = copy(buffer)
    result[i + 1] = x
    result
end
@kernel _nuts_put_entry(buffer, i, x) = begin
    result = _nuts_with_entry(buffer, i, x)
end
# At a successful doubling, scale all old marginal probabilities by the
# probability of staying. The new subtree is multinomial conditional on entry.
@traceable function _nuts_marginals(weights, errors, first, log_new, log_switch)
    result = copy(weights)
    stay = -expm1(log_switch)
    switch = exp(log_switch)
    for i in 1:first
        result[i] = weights[i] * stay
    end
    # New rows still have the zero weight installed at transition entry.
    if switch > 0
        for i in (first + 1):(2 * first)
            result[i] = switch * exp(errors[i] - log_new)
        end
    end
    result
end
@kernel _nuts_reweight(weights, errors, first, log_new, log_switch) = begin
    result = _nuts_marginals(weights, errors, first, log_new, log_switch)
end
@kernel _nuts_reset_weights(weights) = begin
    empty_weights = zero.(weights)
end
@kernel _nuts_zero(x) = begin
    result = zero(x)
end
@kernel _nuts_one(x) = begin
    result = one(x)
end
@kernel _nuts_neginf(x) = begin
    result = oftype(x, -Inf)
end

function _nuts_kernels(::Type{T}, metric, rule) where {T}
    V = Vector{T}
    M = Matrix{T}
    K = metric === :diagonal ? V : M
    rk(spec, want; types...) = PureKernel(spec; have=Tuple(keys(types)), want, types=(; types...))
    velocity = metric === :diagonal ? _nuts_diagonal_velocity : _nuts_dense_velocity
    drift_velocity = metric === :dense && rule === :blackjax ? _nuts_dense_kinetic_gradient : velocity
    turn = rule === :blackjax ? _nuts_blackjax_turn : _nuts_dhmc_turn
    (; value=rk(_nuts_value, :value; pair=Tuple{T,V}),
        gradient=rk(_nuts_gradient, :gradient; pair=Tuple{T,V}),
        velocity=rk(velocity, :velocity; metric=K, p=V),
        drift_velocity=rk(drift_velocity, :velocity; metric=K, p=V),
        kinetic=rk(_nuts_kinetic, :kinetic; p=V, v=V),
        energy=rk(_nuts_energy, :energy; kinetic=T, value=T),
        dt=rk(_nuts_signed_step, :dt; forward=Bool, step=T),
        kick=rk(_nuts_kick, :next; p=V, dt=T, g=V),
        drift=rk(_nuts_drift, :next; q=V, dt=T, v=V),
        error=rk(_nuts_error, :error; initial=T, energy=T),
        divergence=rk(_nuts_divergence, :divergent; error=T, threshold=T),
        accept=rk(_nuts_accept, :log_accept; error=T),
        active=rk(_nuts_outer, :active; depth=Int, limit=Int, divergent=Bool, turning=Bool),
        merge=rk(_nuts_merge_pending, :active; bits=Int, turning=Bool),
        bisect=rk(_nuts_bisect, :parent; bits=Int),
        inc=rk(_nuts_increment, :next; i=Int),
        twice=rk(_nuts_twice, :next; i=Int),
        first=rk(_nuts_first, :first; i=Int),
        valid=rk(_nuts_valid, :valid; divergent=Bool, turning=Bool),
        sum=rk(_nuts_sum, :total; a=V, b=V),
        from_prefix=rk(_nuts_from_prefix, :total; running=V, prefix=V, first=V),
        center=rk(_nuts_center_sum, :rho; total=V, a=V, b=V),
        turn=rk(turn, :turn; left=V, right=V, rho=V),
        either=rk(_nuts_either, :either; a=Bool, b=Bool),
        logadd=rk(_nuts_logadd, :total; a=T, b=T),
        leaf_prob=rk(_nuts_leaf_prob, :probability; weight=T, old=T),
        switch_prob=rk(_nuts_switch_prob, (:log_switch, :probability); weight=T, old=T),
        rate=rk(_nuts_rate, :rate; log_accept=T, count=Int),
        row=rk(_nuts_row, :row; matrix=M, i=Int),
        put_row=rk(_nuts_put_row, :result; matrix=M, i=Int, row=V),
        put_entry=rk(_nuts_put_entry, :result; buffer=V, i=Int, x=T),
        reweight=rk(_nuts_reweight, :result; weights=V, errors=V, first=Int, log_new=T, log_switch=T),
        reset_weights=rk(_nuts_reset_weights, :empty_weights; weights=V),
        zero=rk(_nuts_zero, :result; x=T), one=rk(_nuts_one, :result; x=T),
        neginf=rk(_nuts_neginf, :result; x=T))
end
