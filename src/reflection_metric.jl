# The :adaptive frame of WarmupHMC 0.3.64 (MatrixExpressions.jl). Columns of H
# are Householder vectors in order of fitting. Zero entries outside the current
# block implement its index set. Positions and gradients enter the frame in
# fitting order, velocities leave it in reverse order.
@traceable function _reflect(x, v)
    x .- (2 * dot(v, x)) .* v
end

@traceable function _reflect_columns(x, v)
    x .- (2 .* v) .* transpose(transpose(x) * v)
end

@traceable function _reflect_vector(x, H, count, reverse)
    y = copy(x)
    for j in 1:count
        i = ifelse(reverse, count - j + 1, j)
        y = _reflect(y, H[:, i])
    end
    y
end

# The ring is capacity × dimension. All fits see the same n valid rows, even
# just after a restart, when the unused suffix holds the previous epoch.
@traceable function _window_columns(rows, n)
    X = permutedims(rows)
    ifelse.(permutedims(axes(X, 2)) .<= n, X, zero(eltype(X)))
end

@traceable function _window_moments(X, n)
    T = eltype(X)
    live = permutedims(axes(X, 2)) .<= n
    # A rounded mean of identical gradients can create a spurious spread.
    # Center differences from a live column, even when the absolute mean
    # would round back to that column. Padding must contribute no difference.
    shift = ifelse.(n > 0, X[:, 1], zero(T))
    delta = ifelse.(live, X .- shift, zero(T))
    average = vec(sum(delta; dims=2)) ./ convert(T, max(n, 1))
    mu = shift .+ average
    centered = ifelse.(live, delta .- average, zero(T))
    sd = sqrt.(vec(sum(centered .* centered; dims=2)) ./ convert(T, max(n - 1, 1)))
    (; mu, centered, sd)
end

# The scale and loss of a frame are fitted together. An axis with no evidence
# keeps the usable scale returned by the shared diagonal fit, but prevents the
# frame from winning against a measured one.
@traceable function _window_fit(P, G, n, old)
    T = eltype(P)
    p = _window_moments(P, n)
    g = _window_moments(G, n)
    above = vec(sum(G .> 0; dims=2))
    below = vec(sum(G .< 0; dims=2))
    fit = _diagonal_scale(p.sd, g.sd, g.mu, above, below, sqrt.(old), sqrt(convert(T, 2)))
    variance = fit.scale .* fit.scale
    usable = isfinite.(variance) .& (variance .> 0) .& (n >= 2)
    losses = ifelse.(usable, fit.loss, convert(T, Inf))
    (; variance=ifelse.(usable, variance, old), loss=sum(losses) / length(old), worst=maximum(losses))
end

@traceable function _direction_passes(v, P, G, n, threshold)
    p = transpose(P) * v
    g = transpose(G) * v
    sd_product = sqrt(dot(p, p)) * sqrt(dot(g, g)) / (n - 1)
    log(sd_product)^2 <= threshold
end

# Singular vectors are those of the *uncentered* gradients on the surviving
# bad coordinates. A collective first reflection uses all centered positions
# instead. The projected-spread check in both cases uses centered observations.
@traceable function _window_direction(X, P, G, n, mask, limit, threshold)
    T = eltype(X)
    block = ifelse.(mask, X, zero(T))
    F = LinearAlgebra.svd(block)
    U = F.U
    S = F.S
    v = zeros(T, size(X, 1))
    found = false
    j = 0
    last = min(limit, n, sum(mask), length(S))
    floor = eps(T) * max(size(X, 1), n) * S[1]
    while (j < last) & !found
        j += 1
        u = ifelse.(mask, U[:, j], zero(T))
        if (S[j] > floor) & _direction_passes(u, P, G, n, threshold)
            v = u
            found = true
        end
    end
    # The largest entry with its own sign added avoids cancellation. Changing
    # the sign returned by the library changes the sign of v and preserves H.
    if found
        pivot = argmax(abs.(v))
        v[pivot] = v[pivot] + sign(v[pivot])
        v = v ./ sqrt(dot(v, v))
    end
    (; found, v)
end

# Two searches share the same loop. In the second one only the first step
# differs. A failed collective first direction cannot enter the comparison.
@traceable function _fit_reflections(P, G, n, previous, old, collective)
    T = eltype(P)
    threshold = log(convert(T, 2))
    H = zeros(T, size(previous, 1), size(previous, 2))
    count = 0
    X = copy(P)
    Y = copy(G)
    mask = fill(true, size(P, 1))
    searching = (n > 1) & all(isfinite.(X)) & all(isfinite.(Y))
    while searching & (count < size(H, 2))
        p = _window_moments(X, n)
        g = _window_moments(Y, n)
        bad = mask .& (log.(p.sd .* g.sd).^2 .>= threshold)
        searching = any(bad)
        if searching
            first = collective & (count == 0)
            mask = ifelse.(first, mask, bad)
            direction = _window_direction(first ? p.centered : Y, p.centered, g.centered, n,
                mask, ifelse(first, 1, 10), threshold)
            searching = direction.found
            if searching
                count += 1
                H[:, count] = direction.v
                X = _reflect_columns(X, direction.v)
                Y = _reflect_columns(Y, direction.v)
            end
        end
    end
    fit = _window_fit(X, Y, n, old)
    (; H, count, fit)
end

@traceable function _adaptive_fit(P, G, n, previous, old)
    ordinary = _fit_reflections(P, G, n, previous, old, false)
    best = ordinary
    if isfinite(ordinary.fit.loss)
        other = _fit_reflections(P, G, n, previous, ordinary.fit.variance, true)
        if (other.count > 0) & (oftype(other.fit.loss, 1.1) * other.fit.loss < ordinary.fit.loss)
            best = other
        end
    end
    best
end

# Evaluate the marginal restart test and both loss statistics in the *old*
# frame. P and G have already passed through the non-diagonal part of the
# frame. Its last diagonal cancels from each sd product.
@traceable function _frame_summary(P, G, n, variance)
    T = eltype(P)
    p = _window_moments(P, n).sd
    g = _window_moments(G, n).sd
    scales = _spread_scale.(p, g) ./ sqrt.(variance)
    measured = all(isfinite.(scales) .& (scales .> 0))
    condition = ifelse(measured, maximum(scales) / minimum(scales), convert(T, Inf))
    losses = p .* g
    (; condition=ifelse(n > 1, condition, one(T)), loss=sum(losses) / length(variance), worst=maximum(losses))
end

@traceable function _reflection_summary(P, G, n, H, count, variance)
    X = copy(P)
    Y = copy(G)
    for i in 1:count
        X = _reflect_columns(X, H[:, i])
        Y = _reflect_columns(Y, H[:, i])
    end
    _frame_summary(X, Y, n, variance)
end

# Apply _pf_solve and _pf_transpose to the columns together. The number of
# rank-one updates stays fixed as the window grows.
@traceable function _pathfinder_window(P, G, unit, scale, along, across, gain)
    X = P ./ unit
    Y = G .* unit
    for j in eachindex(gain)
        i = length(gain) - j + 1
        a = along[:, i]
        b = across[:, i]
        X = X .- a .* transpose((transpose(X) * b) ./ gain[i])
        Y = Y .+ b .* transpose(transpose(Y) * a)
    end
    (; P=X ./ scale, G=Y .* scale)
end

# Comparison order on a tie is diagonal, Pathfinder, adaptive. All infinite
# means keep the active frame. The adaptive candidate can improve on *itself*
# because the next fit starts afresh.
@traceable function _choose_frame(active, current, diagonal, pathfinder, adaptive, n)
    T = eltype(diagonal.variance)
    plain = diagonal.loss
    factor = pathfinder.loss
    reflected = adaptive.loss
    best = min(plain, factor, reflected)
    winner = ifelse(isfinite(best), ifelse(plain == best, 1, ifelse(factor == best, 2, 3)), active)
    improvement = one(T)
    if (n > 2) & isfinite(best) & ((winner != active) | (winner == 3))
        ratio = current.loss / best
        if isfinite(ratio) & (ratio > 1)
            improvement = ratio
            if (winner == 3) & (ratio > convert(T, 1.1))
                improvement = max(ratio, current.worst / adaptive.worst)
            end
        end
    end
    (; winner, improvement)
end

# Both variants reuse the phase point of the factor metric, with its momentum
# in the active frame. Only the map into that frame and its adjoint change.
@kernel _reflection_mass(diagonal_mass, reflection_active, reflection_variance) = begin
    pf_metric = ifelse.(reflection_active, reflection_variance, diagonal_mass)
end
@kernel _combined_mass(diagonal_mass, reflection_active, reflection_variance, pf_active, pf_variance) = begin
    pf_metric = ifelse.(pf_active, pf_variance, ifelse.(reflection_active, reflection_variance, diagonal_mass))
end

@kernel _reflection_products(reflection_active, reflections, reflection_count, gradient, velocity) = begin
    pulled_gradient = reflection_active ? _reflect_vector(gradient, reflections, reflection_count, false) : gradient
    pushed_velocity = reflection_active ? _reflect_vector(velocity, reflections, reflection_count, true) : velocity
end
@kernel _combined_products(reflection_active, reflections, reflection_count,
        pf_active, pf_unit, pf_scale, pf_along, pf_across, gradient, velocity) = begin
    pulled_gradient = pf_active ? _pf_transpose(pf_unit, pf_scale, pf_along, pf_across, gradient) :
        (reflection_active ? _reflect_vector(gradient, reflections, reflection_count, false) : gradient)
    pushed_velocity = pf_active ? _pf_apply(pf_unit, pf_scale, pf_along, pf_across, velocity) :
        (reflection_active ? _reflect_vector(velocity, reflections, reflection_count, true) : velocity)
end

@traceable function _frame_proposal(positions, gradients, n, mass, active, H, count, variance, pf)
    T = eltype(mass)
    P = _window_columns(positions, n)
    G = _window_columns(gradients, n)
    diagonal = _window_fit(P, G, n, mass)
    adaptive = _adaptive_fit(P, G, n, H, variance)
    current = active ? _reflection_summary(P, G, n, H, count, variance) : _frame_summary(P, G, n, mass)
    frame = ifelse(active, 3, 1)
    inf = convert(T, Inf)
    pathfinder = (; variance=mass, loss=inf, worst=inf)
    if !isnothing(pf)
        if pf.available
            window = _pathfinder_window(P, G, pf.unit, pf.scale, pf.along, pf.across, pf.gain)
            pathfinder = _window_fit(window.P, window.G, n, pf.variance)
            if pf.active
                frame = 2
                current = _frame_summary(window.P, window.G, n, pf.variance)
            end
        end
    end
    choice = _choose_frame(frame, current, diagonal, pathfinder, adaptive.fit, n)
    (; diagonal, pathfinder, adaptive, condition=current.condition,
       winner=choice.winner, improvement=choice.improvement)
end

@kernel _reflection_proposal(positions, gradients, n, mass, active, H, count, variance) = begin
    proposal = _frame_proposal(positions, gradients, n, mass, active, H, count, variance, nothing)
    diagonal = proposal.diagonal.variance
    rotated = proposal.adaptive.fit.variance
    vectors = proposal.adaptive.H
    used = proposal.adaptive.count
    condition = proposal.condition
    winner = proposal.winner
    improvement = proposal.improvement
end

@kernel _combined_proposal(positions, gradients, n, mass, active, H, count, variance,
        enabled, available, pf_variance, unit, scale, along, across, gain) = begin
    factor = (; active=enabled, available=available | enabled, variance=pf_variance, unit, scale, along, across, gain)
    proposal = _frame_proposal(positions, gradients, n, mass, active, H, count, variance, factor)
    diagonal = proposal.diagonal.variance
    rotated = proposal.adaptive.fit.variance
    vectors = proposal.adaptive.H
    used = proposal.adaptive.count
    condition = proposal.condition
    winner = proposal.winner
    improvement = proposal.improvement
    stretched = proposal.pathfinder.variance
end

function _proposal_kernel(T, pathfinder)
    V, M = Vector{T}, Matrix{T}
    types = (; positions=M, gradients=M, n=Int, mass=V, active=Bool, H=M, count=Int, variance=V)
    outputs = (:diagonal, :rotated, :vectors, :used, :condition, :winner, :improvement)
    pathfinder || return _typed_kernel(_reflection_proposal, outputs, types)
    _typed_kernel(_combined_proposal, (outputs..., :stretched);
        types..., enabled=Bool, available=Bool, pf_variance=V, unit=V, scale=V, along=M, across=M, gain=V)
end

# For scales A and B the two normal products needed by WarmupHMC's shape
# test are (A⁻¹B)'(A⁻¹B) and the same expression with A and B exchanged.
# A scale consists of the frame followed on its right by the fitted diagonal.
# The Pathfinder columns are the start's in either frame.
@traceable function _pf_adjoint_solve(unit, scale, along, across, gain, x)
    y = x ./ scale
    for i in eachindex(gain)
        y = y .- (dot(along[:, i], y) / gain[i]) .* across[:, i]
    end
    y ./ unit
end

@traceable function _relative_normal(x, A, B, pf)
    y = sqrt.(B.variance) .* x
    if B.kind == 3
        y = _reflect_vector(y, B.H, B.count, true)
    elseif !isnothing(pf) && B.kind == 2
        y = _pf_apply(pf.unit, pf.scale, pf.along, pf.across, y)
    end
    if A.kind == 3
        y = _reflect_vector(y, A.H, A.count, false)
    elseif !isnothing(pf) && A.kind == 2
        y = _pf_solve(pf.unit, pf.scale, pf.along, pf.across, pf.gain, y)
    end
    y = y ./ A.variance
    if A.kind == 3
        y = _reflect_vector(y, A.H, A.count, true)
    elseif !isnothing(pf) && A.kind == 2
        y = _pf_adjoint_solve(pf.unit, pf.scale, pf.along, pf.across, pf.gain, y)
    end
    if B.kind == 3
        y = _reflect_vector(y, B.H, B.count, false)
    elseif !isnothing(pf) && B.kind == 2
        y = _pf_transpose(pf.unit, pf.scale, pf.along, pf.across, y)
    end
    sqrt.(B.variance) .* y
end

# Both ends of the change of frame use that frame's own diagonal. The
# proposed frame has its new scale, the active one still has its old scale.
@traceable function _metric_frame(kind, H, count, variance, diagonal, factor)
    v = ifelse.(kind == 3, variance, ifelse.(kind == 2, factor, diagonal))
    (; kind, H, count, variance=v)
end

# WarmupHMC takes the smaller of the loss improvement and the condition
# number of the change in scale. An unresolved shape supplies no evidence
# for a restart. The two estimates are *squared* singular values.
@traceable function _shape_evidence(improvement, forward, backward)
    condition = sqrt(max(zero(improvement), first(forward))) * sqrt(max(zero(improvement), first(backward)))
    ok = last(forward) & last(backward) & isfinite(condition)
    ifelse(ok, min(improvement, condition), one(improvement))
end

# Use WarmupHMC's deterministic start in each frame. The library checks
# the relative residual of each eigenpair. A starting vector orthogonal to
# a leading eigenspace can still converge to a smaller eigenvalue.
@traceable function _shape_start(variance)
    T = eltype(variance)
    ones(T, length(variance)) .+ (axes(variance, 1) .- 1) ./ convert(T, length(variance))
end

@traceable function _shape_estimates(A, B, pf, start, rtol)
    forward = ReactiveKernels.rk_try_largest_eigenvalue(_relative_normal, start, rtol, A, B, pf)
    backward = ReactiveKernels.rk_try_largest_eigenvalue(_relative_normal, start, rtol, B, A, pf)
    (; forward, backward)
end

@traceable function _shape_change(improvement, A, B, pf)
    T = eltype(A.variance)
    estimates = _shape_estimates(A, B, pf, _shape_start(A.variance), sqrt(eps(T)))
    _shape_evidence(improvement, estimates.forward, estimates.backward)
end

@kernel _reflection_shape(improvement, active, H, count, variance, mass,
        winner, vectors, used, rotated, diagonal) = begin
    A = _metric_frame(ifelse(active, 3, 1), H, count, variance, mass, mass)
    B = _metric_frame(winner, vectors, used, rotated, diagonal, diagonal)
    evidence = _shape_change(improvement, A, B, nothing)
end

@kernel _combined_shape(improvement, active, H, count, variance, mass,
        winner, vectors, used, rotated, diagonal, enabled, pf_variance, stretched,
        unit, scale, along, across, gain) = begin
    A = _metric_frame(ifelse(enabled, 2, ifelse(active, 3, 1)), H, count, variance, mass, pf_variance)
    B = _metric_frame(winner, vectors, used, rotated, diagonal, stretched)
    factor = (; unit, scale, along, across, gain)
    evidence = _shape_change(improvement, A, B, factor)
end

function _shape_kernel(T, pathfinder)
    V, M = Vector{T}, Matrix{T}
    types = (; improvement=T, active=Bool, H=M, count=Int, variance=V, mass=V,
        winner=Int, vectors=M, used=Int, rotated=V, diagonal=V)
    pathfinder || return _typed_kernel(_reflection_shape, :evidence, types)
    _typed_kernel(_combined_shape, :evidence; types..., enabled=Bool, pf_variance=V,
        stretched=V, unit=V, scale=V, along=M, across=M, gain=V)
end
