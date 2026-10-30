# The shared benchmark helpers (`_repro_guard.jl`, the clean-candidate guard, and
# `_enzyme_variants.jl`, the Enzyme-variant runner) stay in ReactiveKernels. The
# sampler drivers load them from the ReactiveKernels checkout the active
# environment resolves, so run them with `--project=<environment>` built by
# `deps/setup.jl`.
const _RK_ROOT = let path = Base.find_package("ReactiveKernels")
    path === nothing && error(
        "ReactiveKernels is not in the active environment; run the driver with " *
        "--project=<environment built by deps/setup.jl>")
    dirname(dirname(path))
end
include(joinpath(_RK_ROOT, "benchmark", "_repro_guard.jl"))
include(joinpath(_RK_ROOT, "benchmark", "_enzyme_variants.jl"))
