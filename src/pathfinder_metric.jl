# The winning Gaussian in the target's coordinates. With U the units of the path
# (ones before a retry) and S the square roots of its initial variances,
#
#     C = diag(U) Fₖ … F₁ diag(S),    Fᵢ = I + aᵢ bᵢᵀ.
#
# The columns of along and across are a and b, oldest first. An unused column
# is zero, with gain one. The fit already has gain = 1 + bᵀa as a positive
# square root. Recomputing it by subtraction can lose the small remainder.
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

@traceable function _pf_solve_transpose(unit, scale, along, across, gain, x)
    y = x ./ scale
    for i in eachindex(gain)
        y = y .- (dot(along[:, i], y) / gain[i]) .* across[:, i]
    end
    y ./ unit
end

# The diagonal m is fitted in the coordinates C⁻¹q. The velocity is C diag(m) Cᵀp.
@traceable function _pf_velocity(unit, scale, along, across, m, p)
    v = _pf_transpose(unit, scale, along, across, p)
    _pf_apply(unit, scale, along, across, m .* v)
end

function _pf_enabled(metric)
    metric in (:diagonal, :pathfinder) ||
        throw(ArgumentError("metric must be :diagonal or :pathfinder, got $(repr(metric))"))
    metric === :pathfinder
end

_pf_columns(T, d, k) = (; pf_along=zeros(T, d, k), pf_across=zeros(T, d, k), pf_gain=ones(T, k))
_pf_initial(T, d, k) = (; pf_active=false, pf_unit=ones(T, d), pf_scale=ones(T, d), _pf_columns(T, d, k)...)

# The Euclidean phase point and the tree both see one metric, as for the low-rank
# NUTS segment. Only the two diagonal fits change. The tree's endpoint velocities,
# the leapfrog drift and the energy all call the same product.
@kernel _pf_metric(inverse_mass, pf_active, pf_unit, pf_scale, pf_along, pf_across, pf_variance) = begin
    metric = (inverse_mass, pf_active, pf_unit, pf_scale, pf_along, pf_across, pf_variance)
end
@kernel _pf_kinetic_velocity(metric, p) = begin
    velocity = metric[2] ? _pf_velocity(metric[3], metric[4], metric[5], metric[6], metric[7], p) :
        metric[1] .* p
end

# Draw z ./ sqrt.(m) with the chain's ordinary key or replay tape. C⁻ᵀ then
# gives the momentum with covariance (C diag(m) Cᵀ)⁻¹. A search draws exactly
# as a transition does, including the key for the tree.
@kernel _pf_refresh(z, key, diagonal_mass, pf_active, pf_unit, pf_scale, pf_along, pf_across, pf_gain,
        pf_variance) = begin
    refresh!() = begin
        draw_mass = ifelse.(pf_active, pf_variance, diagonal_mass)
        momentum0, tree_key = momentum_and_tree(key, z.position, draw_mass)
        if pf_active
            z.momentum = _pf_solve_transpose(pf_unit, pf_scale, pf_along, pf_across, pf_gain, momentum0)
        else
            z.momentum = momentum0
        end
    end
end

function _pf_phase!(source, specs, ::Type{T}) where {T}
    parts = (:inverse_mass, :pf_active, :pf_unit, :pf_scale, :pf_along, :pf_across, :pf_variance)
    _source_recipe(source, true, :pf_metric, PureKernel(_pf_metric; have=parts, want=:metric), parts)
    _layout_rule!(_layout_tuple, source, (:pf_metric,), parts)
    V, M = Vector{T}, Matrix{T}
    velocity = _typed_kernel(_pf_kinetic_velocity, :velocity; metric=Tuple{V,Bool,V,V,M,M,V}, p=V)
    any(s -> s === euclidean_refresh, specs.states) ||
        throw(ArgumentError("metric=:pathfinder needs the Euclidean momentum refresh in the NUTS pieces"))
    states = map(s -> s === euclidean_refresh ? _pf_refresh : s, specs.states)
    _pieces(specs; states), velocity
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
