# Writes the pages that docs/make.jl built to the branch `gh-pages`, under
# `dev/`.
#
#   julia --project=<Documenter and DocumenterVitepress> docs/deploy.jl
#
# .github/workflows/Docs.yml runs this in the job that publishes, on a machine
# of its own with a token that can write the repository. The built pages come
# from the other job, which installs the site's npm packages and runs them. So
# the pages are checked first, for the one place that Documenter chooses
# (check_rendered.jl): each page of this commit with its headings and its
# scripts, every asset and download that they name in the forms this site has,
# and no other file.
# After templates/docs/deploy.jl of the shared template for public manuals.
#
# Documenter also publishes for a release tag and for a scheduled run. The
# workflow starts for neither, and its job runs for `master` alone. Where
# Documenter does not publish, on a machine of one's own for one, it would say
# so and end well; this file stops with an error instead. Nothing is written.
#
# In `gh-pages` the folder `dev/` is replaced. A folder `stable/` or one of a
# version stays as it is. DocumenterVitepress writes the list of versions
# (`versions.js`) anew, and the page at the root that leads to `stable/` where
# there is one and to `dev/` where there is none; a page that somebody wrote
# there by hand stays.
using Documenter, DocumenterVitepress

include("check_rendered.jl")

repo = "github.com/nsiccha/ReactiveKernelMethods.jl"
devbranch = "master"
decision = Documenter.deploy_folder(Documenter.GitHubActions();
    repo, devbranch, devurl = "dev", push_preview = false)
decision.all_ok || error("Documenter does not publish for this event")
check_rendered(joinpath(@__DIR__, "build"),
    DocumenterVitepress.determine_bases(decision.subfolder; keep=:breaking), decision.subfolder)
DocumenterVitepress.deploydocs(; root = @__DIR__, repo, devbranch)
