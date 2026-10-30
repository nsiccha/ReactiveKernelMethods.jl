using Documenter, DocumenterVitepress, ReactiveKernels, ReactiveKernelMethods
using ReactiveKernelsCompatibilityExamples
using ReactiveKernelsHMCDiagnostics
using ReactiveKernelsNUTSExamples
using ReactiveKernelsStreamingStats

# Opt into the standalone nutpie/nuts-rs diagonal-adaptation compiler corpus.
# It remains an external mathematical example rather than a package API.
include(joinpath(@__DIR__, "..", "examples", "nutpie_diagonal_adaptation.jl"))
import .NutpieDiagonalAdaptationExample

# NUTS and WALNUTS authoring fixtures are deliberately not included here.
# Their pages read the source files as inert text; docs builds must not parse,
# lower, compile, or execute either moving compiler/runtime surface.

# Load the accepted ReactiveHMC compiler-corpus authorities themselves. The
# corpus page extracts source from these exact files and inspects their captured
# MethodIR; malformed or rejected source therefore fails the docs build.
include(joinpath(@__DIR__, "..", "benchmark", "reactivehmc_algorithm_corpus.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "reactivehmc_rke_kernel_fixture.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "reactivehmc_rke_functional_lowering.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "reactivehmc_integrator_kernel_fixture.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "reactivehmc_statistics_kernel_fixture.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "reactivehmc_hmc_kernel_fixture.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "reactivehmc_docs_interactions.jl"))

include("kernel_examples.jl")
Base.include(ReactiveKernelMethodsDocs, joinpath(@__DIR__, "result_views.jl"))
include("check_rendered.jl")
include("hmc_transpiler.jl")

site_pages = [
    "Home" => "index.md",
    "Iterative-method compiler" => "compiler.md",
    "Sampling" => [
        "Multinomial HMC transpiler" => "hmc-transpiler.md",
        "Pathfinder approximation" => "pathfinder.md",
        "ReactiveHMC kernel corpus" => "reactivehmc-corpus.md",
        "NUTS source and receipts (not executed)" => "nuts.md",
        "Nutpie diagonal adaptation" => "nutpie-diagonal.md",
        "WALNUTS-D source (not executed)" => "walnuts.md",
        "Online statistics" => "online-stats.md",
    ],
    "Historical Reactant receipts" => [
        "ProbProg MCMC (NUTS sampling)" => "probprog-mcmc.md",
        "Adaptive NUTS receipt (static)" => "nuts-reactant.md",
    ],
]

makedocs(
    sitename = "ReactiveKernelMethods.jl",
    repo = "https://github.com/nsiccha/ReactiveKernelMethods.jl",
    modules = [
        ReactiveKernelMethods,
        ReactiveKernelsNUTSExamples,
        ReactiveKernelsStreamingStats,
        ReactiveKernelsHMCDiagnostics,
    ],
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/ReactiveKernelMethods.jl",
        devurl = "dev",
        devbranch = "main",
    ),
    pages = site_pages,
    checkdocs = :none,
    # Treat every docs warning as an error; build-executed examples must fail closed.
    warnonly = false,
)

# A successful build must have run every ReactiveHMC corpus interaction exactly once.
ReactiveKernelMethodsDocs.assert_reactivehmc_docs_interacted!()

# Ensure a root index.html redirect exists
let redirect = joinpath(@__DIR__, "build", "index.html")
    isfile(redirect) || write(redirect, """
    <!DOCTYPE html>
    <html><head>
    <meta http-equiv="refresh" content="0; url=dev/">
    </head><body>Redirecting to <a href="dev/">dev</a>...</body></html>
    """)
end

check_rendered_docs(joinpath(@__DIR__, "build"), site_pages)

# The repository is private and runs nothing expensive on GitHub Actions, so
# this build is run on a fleet host on request and is not deployed.
