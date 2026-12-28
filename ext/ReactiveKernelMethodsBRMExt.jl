module ReactiveKernelMethodsBRMExt

using ReactiveKernelMethods, BayesianRegressionModels
using ReactiveKernels: @traceable

# The scale of an HSGP cell is BayesianRegressionModels' own function of the
# cell's scale record, so its spectra and hyperparameter kinds are written once,
# there. `m` is the frame's metadata, which holds that package's table of the
# records, and `m.hsgp[p]` is cell `p`'s record in it, 0 for another family.
# That function's constants are double precision, so its value is converted to
# the frame's number type: a single-precision frame then decides whether a cell
# is on its floor on the number its map uses, natively as in an emitted program.
@traceable _centering_add_hsgp(value, x, m, p) = m.hsgp[p] != 0 ?
    value + convert(eltype(x), adaptive_centering_log_scale(x, m, m.hsgp[p])) : value

ReactiveKernelMethods._centering_hsgp_scales(scales, ::Type{T}) where {T<:AbstractFloat} =
    (; table=adaptive_centering_scale_table(scales; float_type=T), add=_centering_add_hsgp)

"""
    brm_centering_kernels(model; float_type=Float64, block_means=nothing, kwargs...)

Build RK kernels from BRM's public `adaptive_centering_frame`. When a grouping's
mean can be separated, specify `block_means=true` to match the default
`adaptive_centering_problem` or `block_means=false` to match a wrapper built
with `block_means=false`. Otherwise the keyword is optional. Even at control
zero a split grouping changes coordinates. Convert a model point with
`from_model`. See [`centering_kernels`](@ref) for the map, inverse,
log-Jacobian, geometry and control order.

With `fields=true` an active `cdar` walk uses BRM's level map by default. Use the returned `initial_control` for BRM's declared
starts. Pass `cdar_coordinates=:innovations` for per-innovation cells.
"""
function ReactiveKernelMethods.brm_centering_kernels(model; float_type=Float64,
        block_means=nothing, kwargs...)
    # An RKBRMI alone cannot tell us how a separate wrapper was built.
    # Ask BRM whether this model has a choice, using the same family options.
    rows = adaptive_centering_frame(model; block_means=something(block_means, true), kwargs...)
    if isnothing(block_means) && !isnothing(rows.fixed) &&
            get(rows.fixed, :kind, nothing) === :block_means
        throw(ArgumentError("this model can separate grouping means. Pass block_means=true " *
            "to match the default adaptive_centering_problem, or block_means=false " *
            "to match adaptive_centering_problem built with block_means=false."))
    end
    centering_kernels(rows; float_type)
end

end
