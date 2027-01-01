# The linear coupling of a station to the global draw in BRM's
# station-minibatched SVI (design/svi-source.md, piece 3).
#
# A station's factor is Gaussian with its own mean. Its coupling adds V ζ to
# the mean of the rows `rows` of its block, where ζ holds the standard normals
# of the global draw that the station reads. V is the loading: one row per
# coupled row, one column per entry of ζ. Each coupled row also keeps the
# running mean square of its steps in conditional standard deviations
# (`noise`, over `updates` visits), which scales its later steps.
#
# Three flags that `constants` fixes say which station it is: whether its
# factor is `structured`, whether the rows are `scaled` by their earlier steps,
# and whether `rows` is a `subset` of the station's coordinates.
using ReactiveKernels: rk_cholesky_lower

@kernel _station_coupling(loading, noise, updates, rows, structured, scaled, subset) = begin
    # One natural-gradient step of V. `gradient` is the gradient of the
    # station's term in its coordinates, averaged over the visit's draws at ζ,
    # and `factor` is the station's factor from before the visit's own step:
    # `(; root, precision)` if dense, `(; log_scale, low_rank)` if structured.
    step!(; gradient, zeta, factor, rate, trust) = begin
        length(loading) > 0 || return
        rate > 0 || return
        any(zeta .!= 0) || return
        g = gradient[rows]
        # The direction is C g, for C the covariance of the coupled rows given
        # the station's other rows.
        if structured
            log_scale = factor.log_scale[rows]
            low_rank = factor.low_rank[rows, :]
            direction = structured_direction(log_scale, low_rank, g)
        elseif subset
            # The precision is stored in its upper triangle.
            precision = factor.precision[rows, rows]
            root = oftype.(precision, rk_cholesky_lower(transpose(precision)))
            direction = coupling_direction(root, g)
        else
            root, precision = factor.root, factor.precision
            direction = coupling_direction(root, g)
        end
        metric = dot(g, direction)
        if scaled
            if structured
                variance = structured_variances(log_scale, low_rank)
            else
                variance = coupling_variances(root)
            end
            # The scales come from the earlier steps; this one joins them.
            scale, noise, updates = coupling_row_update(noise, updates, direction, variance)
            if !all(scale .== 1)
                direction = scale .* direction
                if structured
                    metric = structured_metric(log_scale, low_rank, direction)
                else
                    metric = coupling_metric(precision, direction)
                end
            end
        end
        loading = coupling_step(loading, direction, zeta, metric, rate, trust)
    end
end

"""
    station_coupling_step(kernels; loading, noise, updates, rows, gradient, zeta,
                          factor, rate, trust, scaled=true)

One step of a station's coupling as a `SamplerTransition`. Every keyword but
`scaled` is an example of that input, and the transition takes its inputs in
this order. It returns the next `loading`, `noise` and `updates`.

`factor` is `(; root, precision)` for a dense station and `(; log_scale,
low_rank)` for a structured one. `rows` holds Julia's indices; rows that cover
the station are `1:length(gradient)`. With `scaled = false` every row keeps a
scale of one, and `noise` and `updates` come back as they were.

`kernels` holds BRM's equations by name, as `problem.kernels` does:
`coupling_step`, with `scaled` also `coupling_row_update`, and for a dense
station `coupling_direction`, `coupling_variances` and `coupling_metric`, for a
structured one `structured_direction`, `structured_variances` and
`structured_metric`.
"""
function station_coupling_step(kernels; loading::AbstractMatrix{T}, noise, updates::Integer, rows, gradient, zeta,
        factor::NamedTuple, rate, trust, scaled::Bool=true) where {T<:Union{Float32,Float64}}
    structured = keys(factor) == (:log_scale, :low_rank)
    structured || keys(factor) == (:root, :precision) || throw(ArgumentError(
        "factor is (; root, precision) for a dense station or (; log_scale, low_rank) for a structured one"))
    d, r = length(gradient), length(rows)
    size(loading) == (r, length(zeta)) ||
        throw(DimensionMismatch("loading needs one row per coupled row and one column per entry of zeta"))
    length(noise) == r || throw(DimensionMismatch("noise needs one entry per coupled row"))
    allunique(rows) && all(in(1:d), rows) ||
        throw(ArgumentError("rows must be distinct indices into the station's $d coordinates"))
    subset = r < d
    subset || rows == 1:d || throw(ArgumentError("rows that cover the station must be 1:$d"))
    if structured
        length(factor.log_scale) == size(factor.low_rank, 1) == d ||
            throw(DimensionMismatch("log_scale and low_rank need one row per coordinate of the station"))
    else
        size(factor.root) == size(factor.precision) == (d, d) ||
            throw(DimensionMismatch("root and precision must be $d by $d"))
    end
    row = zeros(T, r)
    # Each equation with what it returns, where that does not follow from the text.
    used = if structured
        (; structured_direction=row, (scaled ? (; structured_variances=row, structured_metric=zero(T)) : (;))...)
    else
        (; coupling_direction=row, (scaled ? (; coupling_variances=row, coupling_metric=zero(T)) : (;))...)
    end
    scaled && (used = (; used..., coupling_row_update=(row, row, zero(updates))))
    bindings = _svi_equations(kernels, (keys(used)..., :coupling_step))
    hints = !structured && subset ? (; used..., root=zeros(T, r, r)) : used
    inputs = (; loading, noise, updates, rows, gradient, zeta, factor, rate=T(rate), trust=T(trust))
    compile_state_transition(_station_coupling, :step!, inputs; bindings,
        constants=(; structured, scaled, subset), hints, outputs=(:loading, :noise, :updates))
end
