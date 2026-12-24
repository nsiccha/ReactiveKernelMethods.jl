using Documenter, DocumenterVitepress, ReactiveKernelMethods

# Compile the documented examples and refuse to build from stale programs.
# The pages take their excerpts, complete files and results from this module.
include("kernel_pages.jl")
KernelPages.prepare!()

makedocs(
    sitename = "ReactiveKernelMethods.jl",
    repo = Documenter.Remotes.GitHub("nsiccha", "ReactiveKernelMethods.jl"),
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/ReactiveKernelMethods.jl",
        description = "Authored sampler methods and their generated Julia and JAX kernels.",
        devurl = "dev",
        devbranch = "master",
    ),
    pages = [
        "Authoring" => ["Harmonic trajectory" => "index.md", "Random draws" => "draws.md",
            "Adding code to a sampler" => "extending.md"],
        "Samplers" => [
            "Metropolis–Hastings" => "samplers/metropolis.md",
            "Hamiltonian Monte Carlo" => "samplers/hmc.md",
            "Riemannian HMC" => "samplers/rmhmc.md",
            "No-U-Turn sampler" => "samplers/nuts.md",
            "Warm-up schedules" => "samplers/warmup.md",
        ],
    ],
    checkdocs = :none,
    # Every docs warning is an error: a page must not build around a problem.
    warnonly = false,
)

# Deployment is separate from this local documentation build.
