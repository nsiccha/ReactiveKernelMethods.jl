# BlackJAX's Stan windows, with one counter for the next covariance update.
# Welford sees completed transitions in slow windows only. After the last
# window, dual averaging can continue for as long as the fit needs it.
# See THIRD_PARTY_NOTICES.md for the BlackJAX reference.
@kernel _window_schedule(total, index, stop) = begin
    initial = ifelse(total < 150, div(15 * total, 100), 75)
    terminal = total - ifelse(total < 150, div(total, 10), 50)
    slow = (total >= 20) & (index > initial) & (index <= terminal)
    # Fold a short remainder into the first window, just as at later refits.
    first_stop = ifelse((total >= 150) & (terminal - initial >= 3 * 25), initial + 25, terminal)
    boundary = ifelse(stop == 0, first_stop, stop)
    refit = slow & (index == boundary)
    return slow, refit, boundary, terminal
end

@kernel _dense_window_moments(n, mean, m2, position) = begin
    count = n + 1
    delta = position .- mean
    center = mean .+ delta ./ count
    updated = m2 .+ (position .- center) * transpose(delta)
    return count, center, updated
end

@kernel _window_metric(n, m2, identity_matrix, boundary, terminal) = begin
    # Regularize the unbiased sample covariance towards 0.001 I.
    weight = oftype(m2[1, 1], n)
    metric = (weight / ((weight + 5) * (weight - 1))) .* m2 .+
        (oftype(weight, 0.005) / (weight + 5)) .* identity_matrix
    next_stop = ifelse(6 * n <= terminal - boundary, boundary + 2 * n, terminal)
    return metric, next_stop
end

# Unlike WarmupHMC, BlackJAX averages the log step *used* for this
# transition and counts the first adaptation update as iteration one.
@kernel _window_step(mu, m, hbar, log_step, log_step_bar, acceptance, target) = begin
    t = oftype(acceptance, m)
    error = hbar + (target - acceptance - hbar) / (t + 10)
    next_log = mu - sqrt(t) / oftype(t, 0.05) * error
    average = log_step_bar + t^oftype(t, -0.75) * (log_step - log_step_bar)
    return error, next_log, average
end

function _window_kernels(::Type{T}) where {T}
    V, M = Vector{T}, Matrix{T}
    rk(spec, want; types...) = PureKernel(spec; have=Tuple(keys(types)), want, types=(; types...))
    (; schedule=rk(_window_schedule, (:slow, :refit, :boundary, :terminal); total=Int, index=Int, stop=Int),
       moments=rk(_dense_window_moments, (:count, :center, :updated); n=Int, mean=V, m2=M, position=V),
       covariance=rk(_window_metric, (:metric, :next_stop); n=Int, m2=M, identity_matrix=M, boundary=Int, terminal=Int),
       dual_restart=rk(_dual_averaging_restarted, (:mu, :m, :hbar, :log_step, :log_step_bar); step_size=T),
       adapt_step=rk(_window_step, (:error, :next_log, :average); mu=T, m=Int, hbar=T, log_step=T,
           log_step_bar=T, acceptance=T, target=T))
end
