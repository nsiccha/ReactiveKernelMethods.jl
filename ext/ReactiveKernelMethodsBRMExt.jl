module ReactiveKernelMethodsBRMExt

using ReactiveKernelMethods, BayesianRegressionModels

"""
    brm_centering_kernels(model; float_type=Float64, kwargs...)

Build RK kernels from BRM's public `adaptive_centering_cells(model)` rows.
Load BayesianRegressionModels first. The returned `indices` follow BRM's
control order, and `to_model`, `from_model`, `log_jacobian` and `geometry` plug
directly into `adaptive_centering_method`. `map` returns the model position and
the log-Jacobian together. Other keywords (`hsgp`, `hsgp_levels`, `fields` and,
from BRM 0.2.580, `cdar_coordinates`) are passed to `adaptive_centering_cells`;
pass the same values to BRM's `adaptive_centering_problem` so that both describe
the same cells in the same control order.

From BRM 0.2.580 the wrapper samples active `cdar` walks (`fields = true`) in
level-path coordinates by default. Cell rows cannot describe that frame, so BRM
raises here for such a model. Pass `cdar_coordinates = :innovations` to both
functions to use the per-innovation frame, which these kernels can build.
"""
ReactiveKernelMethods.brm_centering_kernels(model; float_type=Float64, kwargs...) =
    centering_kernels(adaptive_centering_cells(model; kwargs...); float_type)

end
