using Pkg
using TOML

# Build an environment for this repository's tests and docs on Julia 1.10,
# which ignores Project.toml `[sources]`:
#
#   julia --startup-file=no deps/setup.jl <environment> [<ReactiveKernels checkout>]
#
# ReactiveKernels is unregistered. Without a checkout argument it is cloned at
# the exact revision this package's `[sources]` pins. Its own source pins
# (OutputSignatures) come from its `deps/source_dependencies.jl`. The nested
# sampler packages and ReactiveKernels' compatibility, distribution-kernel and
# PPL examples (the Eight Schools graph) are developed from their paths,
# together with the test dependencies.
1 <= length(ARGS) <= 2 ||
    error("usage: julia deps/setup.jl <environment> [<ReactiveKernels checkout>]")
const ROOT = normpath(joinpath(@__DIR__, ".."))
const ENV_DIR = abspath(ARGS[1])
const TEST_DEPS = ["DifferentiationInterface", "Enzyme", "LambertW", "LinearAlgebra",
                   "LogExpFunctions", "Random", "SHA", "StableRNGs", "Statistics", "TOML",
                   "Test"]

function reactivekernels_checkout()
    length(ARGS) == 2 && return abspath(ARGS[2])
    sources = get(TOML.parsefile(joinpath(ROOT, "Project.toml")), "sources", Dict())
    haskey(sources, "ReactiveKernels") ||
        error("Project.toml pins no ReactiveKernels source; pass a checkout")
    url, revision = sources["ReactiveKernels"]["url"], sources["ReactiveKernels"]["rev"]
    occursin(r"^[0-9a-f]{40}$", revision) ||
        error("expected an exact ReactiveKernels revision, got $revision")
    path = joinpath(ENV_DIR, ".rk-deps", "ReactiveKernels-" * revision)
    if !isdir(path)
        run(`git clone --quiet $url $path`)
        run(`git -C $path checkout --quiet --detach $revision`)
    end
    strip(read(`git -C $path rev-parse HEAD`, String)) == revision ||
        error("ReactiveKernels checkout at $path is not $revision")
    path
end

mkpath(ENV_DIR)
Pkg.activate(ENV_DIR)
rk = reactivekernels_checkout()
include(joinpath(rk, "deps", "source_dependencies.jl"))
Pkg.develop([PackageSpec[
    PackageSpec(path = rk),
    PackageSpec(path = joinpath(rk, "packages", "ReactiveKernelsCompatibilityExamples")),
    PackageSpec(path = joinpath(rk, "packages", "ReactiveKernelsDistributionKernels")),
    PackageSpec(path = joinpath(rk, "packages", "ReactiveKernelsPPLExamples")),
    PackageSpec(path = ROOT),
    PackageSpec(path = joinpath(ROOT, "packages", "ReactiveKernelsNUTSExamples")),
    PackageSpec(path = joinpath(ROOT, "packages", "ReactiveKernelsStreamingStats")),
    PackageSpec(path = joinpath(ROOT, "packages", "ReactiveKernelsHMCDiagnostics")),
]; rk_source_dependencies(; project = joinpath(rk, "Project.toml"))])
Pkg.add(TEST_DEPS)
Pkg.precompile()
println("ReactiveKernelMethods environment at ", ENV_DIR, " on ReactiveKernels ", rk)
