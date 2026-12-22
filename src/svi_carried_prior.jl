# The carried prior of a station of a minibatch SVI fit.
#
# Not yet included by the module (see src/svi_centering.jl).
#
# A station that returns in a later window takes its posterior of the previous
# window as its prior. That posterior is Gaussian in the point z the station
# had then, with a mean that may follow some of the globals:
#
#     log q(z; g) = log N(z − m − E W (g[columns] − center); 0, Σ).
#
# E places the shift at the coupled rows of the point. Σ⁻¹ is dense with the
# root of Σ, or diagonal plus low rank.
#
# BRM derived the slope of this density by hand. The density is written with
# that slope, so that a derivative through it has BRM's numbers.
#
# The tables of `prior` have the station on the last axis, and indices start
# at 1. `prior.logits` holds the control logits a station had in the previous
# window, by cell. A cell that was packed then has the logit of its packed
# centering, -Inf for 0 and +Inf for 1, so its control is exactly that
# centering. `streaming_dense`, `streaming_unit`, `structured_precision`,
# `global_logdet`, `carried_shift` and `carried_gradient` are BRM's kernels.

# The log density of N(0, Σ) at a deviation, with its slope in the deviation,
# for Σ = diag(exp(log_scale))² + loading loading′.
@kernel _structured_gaussian(deviation, log_scale, loading) = begin
    pull = structured_precision(log_scale, loading, deviation)
    density, slope = streaming_unit(deviation, pull, -global_logdet(log_scale, loading) / 2)
    return density, slope
end

# The same for the Σ of `station`, which is dense or structured in a bucket.
@kernel _carried_gaussian(deviation, prior, station) = begin
    density, slope = isnothing(prior.log_scale) ?
        streaming_dense(deviation, prior.precision[:, :, station], prior.root[:, :, station]) :
        _structured_gaussian(deviation, prior.log_scale[:, station], prior.loading[:, :, station])
    return density, slope
end

@kernel _carried_station_prior(prior) = begin
    # The density of the carried prior of `station` at its previous point, and
    # what a change of the density by `density_bar` asks of the point and of
    # the coupled globals, `coupled = globals[columns]`.
    density_and_slopes(point, coupled, density_bar; station) = begin
        deviation = point .- prior.mean[:, station]
        coupling = prior.coupling
        if !isnothing(coupling)
            rows, weights = coupling.rows[:, station], coupling.weights[:, :, station]
            deviation[rows] -= carried_shift(weights, coupled, coupling.center[:, station])
        end
        density, slope = _carried_gaussian(deviation, prior, station)
        point_bar = density_bar .* slope
        coupled_bar = isnothing(coupling) ? nothing : density_bar .* carried_gradient(weights, slope[rows])
        return density, point_bar, coupled_bar
    end
end
_carried_density_rule(density_and_slopes) = derivative_rule(density_and_slopes;
    primal=:density, covector=:density_bar, cotangents=(point=:point_bar, coupled=:coupled_bar, station=nothing),
    name=:carried_density)
