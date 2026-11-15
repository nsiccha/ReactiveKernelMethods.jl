module ReactiveKernelMethodsBRMExt

using ReactiveKernelMethods, BayesianRegressionModels

"""
    brm_centering_kernels(model; float_type=Float64)

Build RK kernels from BRM's public `adaptive_centering_cells(model)` rows.
Load BayesianRegressionModels first. The returned `indices` follow BRM's
control order, and `to_model`, `from_model`, and `geometry` plug directly into
`adaptive_centering_method`. `map` additionally returns the log-Jacobian.
"""
ReactiveKernelMethods.brm_centering_kernels(model; kwargs...) =
    centering_kernels(adaptive_centering_cells(model); kwargs...)

end
