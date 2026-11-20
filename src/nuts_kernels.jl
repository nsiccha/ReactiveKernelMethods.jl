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
# Marginal probabilities are published only for the live rows of the tape.
@kernel _nuts_stay(log_switch) = begin
    stay = -expm1(log_switch)
end
@kernel _nuts_old_weight(weight, stay) = begin
    scaled = weight * stay
end
@kernel _nuts_new_weight(error, log_new, switch) = begin
    weight = ifelse(switch > 0, switch * exp(error - log_new), zero(switch))
end
@kernel _nuts_offset(i, offset) = begin
    index = i + offset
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
        row=_ReadSlice{1}(0), put_row=_ReplaceSlice{1}(0), put_entry=_ReplaceSlice{1}(0),
        get_one=_ReadSlice{1}(1), put_one=_ReplaceSlice{1}(1),
        stay=rk(_nuts_stay, :stay; log_switch=T),
        old_weight=rk(_nuts_old_weight, :scaled; weight=T, stay=T),
        new_weight=rk(_nuts_new_weight, :weight; error=T, log_new=T, switch=T),
        offset=rk(_nuts_offset, :index; i=Int, offset=Int),
        zero=rk(_nuts_zero, :result; x=T), one=rk(_nuts_one, :result; x=T),
        neginf=rk(_nuts_neginf, :result; x=T))
end
