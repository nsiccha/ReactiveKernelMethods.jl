# Where `cbe_bundle.jl` and `wasm_bundle.jl` find `benchmark/cpp_export/export.py`
# of ReactiveKernels. Since 0.2.404 the package is the directory
# `packages/ReactiveKernels` of its repository, so an installed copy does not
# hold the tool. A checkout does, two directories above the package.
#
#   RKM_RK_CHECKOUT    a checkout of the ReactiveKernels repository at the commit
#                      that Project.toml pins (default: the one that the loaded
#                      package is in, if it is developed from a checkout)
using ReactiveKernels

function rk_export_py()
    root = get(ENV, "RKM_RK_CHECKOUT", normpath(pkgdir(ReactiveKernels), "..", ".."))
    export_py = joinpath(root, "benchmark", "cpp_export", "export.py")
    isfile(export_py) || error("there is no $export_py: set RKM_RK_CHECKOUT to a checkout of the ReactiveKernels ",
        "repository at the commit that Project.toml pins (an installed package does not hold the tool)")
    export_py
end
