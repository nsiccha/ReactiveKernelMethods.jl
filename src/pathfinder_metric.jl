# The winning Gaussian in the target's coordinates. With U the units of the path
# (ones before a retry) and S the square roots of its initial variances,
#
#     C = diag(U) Fₖ … F₁ diag(S),    Fᵢ = I + aᵢ bᵢᵀ.
#
# The columns of along and across are a and b, oldest first. An unused column
# is zero, with gain one. The fit already has gain = 1 + bᵀa as a positive
# square root. Use it in the solve for the refit, never in the momentum draw.
@traceable function _pf_apply(unit, scale, along, across, x)
    y = scale .* x
    for i in axes(along, 2)
        y = y .+ dot(across[:, i], y) .* along[:, i]
    end
    unit .* y
end

@traceable function _pf_transpose(unit, scale, along, across, x)
    y = unit .* x
    for j in axes(along, 2)
        i = size(along, 2) - j + 1
        y = y .+ dot(along[:, i], y) .* across[:, i]
    end
    scale .* y
end

@traceable function _pf_solve(unit, scale, along, across, gain, x)
    y = x ./ unit
    for j in eachindex(gain)
        i = length(gain) - j + 1
        y = y .- (dot(across[:, i], y) / gain[i]) .* along[:, i]
    end
    y ./ scale
end

# In the units of the initial diagonal S, a stretch has a = S⁻¹s and
# b = Sv. On the span of a and b its two singular values have product
# g = 1 + bᵀa and difference r = ‖a‖ ‖b‖. Pad a one-dimensional span by
# the singular value 1. The other singular values are 1 too. Multiplying
# the reciprocal condition numbers bounds that of the product from below.
# Check the stored columns as well as the intended gain, since the rank-one
# addition in the kick and drift can round a positive gain away.
@traceable function _pf_resolved(scale, along, across, gain)
    T = eltype(scale)
    bound = one(T)
    for i in eachindex(gain)
        s = along[:, i]
        v = across[:, i]
        a = s ./ scale
        b = v .* scale
        r = sqrt(dot(a, a)) * sqrt(dot(b, b))
        g = one(T) + dot(s, v)
        largest = (sqrt(r*r + 4 * max(g, gain[i])) + r) / 2
        bound *= max(zero(T), min(g, gain[i])) / (largest * largest)
    end
    # Three ulps at one correspond to a variance ratio of 1.28e-13 in Float32.
    isfinite(bound) & (bound > 3 * eps(T))
end

function _pf_enabled(metric)
    metric in (:diagonal, :pathfinder) ||
        throw(ArgumentError("metric must be :diagonal or :pathfinder, got $(repr(metric))"))
    metric === :pathfinder
end

_pf_columns(T, d, k) = (; pf_along=zeros(T, d, k), pf_across=zeros(T, d, k), pf_gain=ones(T, k))
_pf_initial(T, d, k) = (; pf_active=false, pf_unit=ones(T, d), pf_scale=ones(T, d), _pf_columns(T, d, k)...)

# Momentum is w = Cᵀp. The ordinary Euclidean phase point, refresh and tree
# all use the same diagonal m. In particular a turn compares m .* w against
# the sum of w, and no energy evaluation reconstructs p from a rounded factor.
@kernel _pf_mass(diagonal_mass, pf_active, pf_variance) = begin
    pf_metric = ifelse.(pf_active, pf_variance, diagonal_mass)
end
@kernel _pf_products(pf_active, pf_unit, pf_scale, pf_along, pf_across, gradient, velocity) = begin
    pulled_gradient = pf_active ? _pf_transpose(pf_unit, pf_scale, pf_along, pf_across, gradient) : gradient
    pushed_velocity = pf_active ? _pf_apply(pf_unit, pf_scale, pf_along, pf_across, velocity) : velocity
end

# Both the search (point) and the tree (z) call the same leapfrog routine.
# Observers see velocity in q. Only the inside of the tree uses m .* w.
function _pf_groups(groups)
    fields = (; _POINT..., pulled_gradient=:pulled_gradient, pushed_velocity=:pushed_velocity)
    (; groups..., inverse_mass=:pf_metric, z=(; fields..., inverse_mass=:pf_metric),
        point=(; fields..., velocity=:pushed_velocity))
end

_pf_metric_of(prototype) = haskey(prototype, :pf_active) ? :pathfinder : :diagonal

function _pf_start(prototype, start)
    _pf_metric_of(prototype) === _pf_metric_of(start) || throw(ArgumentError(
        "the warm-up prototype has metric=$(_pf_metric_of(prototype)) and the start has " *
        "metric=$(_pf_metric_of(start)). Give pathfinder_start_method the same metric as warmuphmc_prototype"))
    start.usable || throw(ArgumentError("Pathfinder found no usable start"))
    _pf_metric_of(start) === :diagonal && return (;)
    names = (:pf_active, :pf_unit, :pf_scale, :pf_along, :pf_across, :pf_gain)
    all(n -> haskey(start, n), names) || throw(ArgumentError("the Pathfinder start lacks part of its factor"))
    start.pf_active isa Bool || throw(ArgumentError("pf_active must be a Bool"))
    for n in Base.tail(names)
        x = start[n]
        size(x) == size(prototype[n]) || throw(DimensionMismatch(
            "the start's $n has size $(size(x)), expected $(size(prototype[n]))"))
        eltype(x) === eltype(prototype[n]) || throw(ArgumentError("the start and prototype differ in precision at $n"))
        all(isfinite, x) || throw(ArgumentError("the start's $n must be finite"))
        if n in (:pf_unit, :pf_scale, :pf_gain)
            all(>(0), x) || throw(ArgumentError("the start's $n must be positive"))
        end
    end
    NamedTuple{names}(start)
end
