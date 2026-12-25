# Writes the pages that docs/make.jl built to the branch `gh-pages`, under
# `dev/`, with a page at the root that leads there.
#
#   julia --project=<the manual's environment> docs/deploy.jl
#
# .github/workflows/Docs.yml runs this in a step of its own, after the build.
# It is the one step with the token that can write the repository: the build
# installs the site's npm packages and runs them, and has no token in its
# environment. This file loads the deploying call and nothing of the manual.
#
# The call reads `docs/build/bases.txt`, which the build wrote. Anywhere but
# on GitHub's runner, for `master`, at a push or a manual run, it finds
# nothing to deploy, says so and writes nothing.
using DocumenterVitepress

DocumenterVitepress.deploydocs(
    repo = "github.com/nsiccha/ReactiveKernelMethods.jl",
    devbranch = "master",
)
