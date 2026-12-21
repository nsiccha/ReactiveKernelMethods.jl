module ReactiveKernelMethodsBRMExt

using ReactiveKernelMethods, BayesianRegressionModels

"""
    brm_centering_kernels(model; float_type=Float64, kwargs...)

Build RK kernels from BRM's public `adaptive_centering_frame(model)` (BRM
0.3.116 and later) or `adaptive_centering_cells(model)`. Pass the same
options to `adaptive_centering_problem`. See [`centering_kernels`](@ref)
for the map, inverse, log-Jacobian, geometry and control order.

With `fields=true` an active `cdar` walk uses BRM's level map by default
from BRM 0.3.116. Use the returned `initial_control` for BRM's declared
starts. Pass `cdar_coordinates=:innovations` for per-innovation cells.
BRM 0.2.580 through 0.3.115 require that keyword for active walks.
"""
function ReactiveKernelMethods.brm_centering_kernels(model; float_type=Float64, kwargs...)
    rows = isdefined(BayesianRegressionModels, :adaptive_centering_frame) ?
        adaptive_centering_frame(model; kwargs...) : adaptive_centering_cells(model; kwargs...)
    centering_kernels(rows; float_type)
end

end
