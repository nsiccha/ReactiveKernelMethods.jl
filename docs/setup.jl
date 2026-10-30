using Pkg

# Build the docs environment on a fleet host (the repository is private and
# runs no GitHub Actions):
#
#   julia --startup-file=no docs/setup.jl <ReactiveKernels checkout>
#   julia --startup-file=no --project=docs docs/make.jl
#
# The docs helpers render with AlgebraOfVega, HTMX and HTMXObjects, which are
# unregistered, as are their dependencies DynamicObjects and Treebars; they are
# cloned at the same pins the ReactiveKernels docs build uses. ReactiveKernels and its source pins come from the given checkout.
length(ARGS) == 1 || error("usage: julia docs/setup.jl <ReactiveKernels checkout>")
const ROOT = normpath(joinpath(@__DIR__, ".."))
const RK = abspath(only(ARGS))
const DEPS = joinpath(@__DIR__, ".docs-deps")
const PINS = (
    ("AlgebraOfVega", "https://github.com/nsiccha/AlgebraOfVega.jl.git",
     "194b837ba6ec9f80850d737bb2e2e98e05d2780b"),
    ("DynamicObjects", "https://github.com/nsiccha/DynamicObjects.jl.git",
     "872311e13739b0dd6440fd63072718c9957e1ad3"),
    ("HTMX", "https://github.com/nsiccha/HTMX.jl.git",
     "d52ce5be0f42e3c375370c85499ba5c395f781a8"),
    ("HTMXObjects", "https://github.com/nsiccha/HTMXObjects.jl.git",
     "aaffb38fa1e430becd8ba1e9199b55c659d2418c"),
    ("Treebars", "https://github.com/nsiccha/Treebars.jl.git",
     "e502929e702b5bf6bf92512bde678c152eac320f"),
)

function pinned_checkout(name, url, revision)
    path = joinpath(DEPS, name * "-" * revision)
    if !isdir(path)
        run(`git clone --quiet $url $path`)
        run(`git -C $path checkout --quiet --detach $revision`)
    end
    strip(read(`git -C $path rev-parse HEAD`, String)) == revision ||
        error("$name checkout at $path is not $revision")
    PackageSpec(path = path)
end

Pkg.activate(@__DIR__)
include(joinpath(RK, "deps", "source_dependencies.jl"))
Pkg.develop([PackageSpec[
    PackageSpec(path = RK),
    PackageSpec(path = joinpath(RK, "packages", "ReactiveKernelsCompatibilityExamples")),
    PackageSpec(path = ROOT),
    PackageSpec(path = joinpath(ROOT, "packages", "ReactiveKernelsNUTSExamples")),
    PackageSpec(path = joinpath(ROOT, "packages", "ReactiveKernelsStreamingStats")),
    PackageSpec(path = joinpath(ROOT, "packages", "ReactiveKernelsHMCDiagnostics")),
    [pinned_checkout(pin...) for pin in PINS]...,
]; rk_source_dependencies(; project = joinpath(RK, "Project.toml"))])
Pkg.instantiate()
Pkg.precompile()
