module ReactiveKernelMethodsBRMExt

using ReactiveKernelMethods, BayesianRegressionModels

"""
    brm_centering_kernels(model; float_type=Float64, kwargs...)

Build RK kernels from BRM's public `adaptive_centering_frame(model)`. Pass the
same options to `adaptive_centering_problem`. See [`centering_kernels`](@ref)
for the map, inverse, log-Jacobian, geometry and control order.

With `fields=true` an active `cdar` walk uses BRM's level map by default. Use the returned `initial_control` for BRM's declared
starts. Pass `cdar_coordinates=:innovations` for per-innovation cells.
"""
ReactiveKernelMethods.brm_centering_kernels(model; float_type=Float64, kwargs...) =
    centering_kernels(adaptive_centering_frame(model; kwargs...); float_type)

end
