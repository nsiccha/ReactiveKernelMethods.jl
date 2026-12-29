using Documenter, DocumenterVitepress, ReactiveKernelMethods

# Compile the documented examples and refuse to build from stale programs.
# The pages take their excerpts, complete files and results from this module.
include("kernel_pages.jl")
KernelPages.prepare!()

# A build that goes online is one on GitHub's runner, in this repository, for
# `master`, at a push or a manual run: .github/workflows/Docs.yml then runs
# docs/deploy.jl on what this file built. Such a build is made for the address
# it will have, under `dev/`. Documenter decides that itself only with a token
# in its environment, and this build has none, so the decision is written here.
# docs/deploy.jl has the token, and there Documenter decides once more before
# anything is written. Every other build is as it was.
online = get(ENV, "GITHUB_ACTIONS", "") == "true" &&
    get(ENV, "GITHUB_REPOSITORY", "") == "nsiccha/ReactiveKernelMethods.jl" &&
    get(ENV, "GITHUB_REF", "") == "refs/heads/master" &&
    get(ENV, "GITHUB_EVENT_NAME", "") in ("push", "workflow_dispatch")
decision = online ? Documenter.DeployDecision(; all_ok = true, branch = "gh-pages",
    repo = "github.com/nsiccha/ReactiveKernelMethods.jl", subfolder = "dev") : nothing

makedocs(
    sitename = "ReactiveKernelMethods.jl",
    repo = Documenter.Remotes.GitHub("nsiccha", "ReactiveKernelMethods.jl"),
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/ReactiveKernelMethods.jl",
        description = "Authored sampler methods and their generated Julia and JAX kernels.",
        devurl = "dev",
        devbranch = "master",
        deploy_decision = decision,
        # The site's npm packages are those of docs/package-lock.json, which
        # `npm ci` installs before this file runs (README, "Documentation").
        install_npm = false,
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

# This file builds the pages and writes to no branch. docs/deploy.jl writes
# the built pages to the branch `gh-pages`.
