# Writes the pages that docs/make.jl built to the branch `gh-pages`, under
# `dev/`, with a page at the root that leads there.
#
#   julia --project=<Documenter and DocumenterVitepress> docs/deploy.jl
#
# .github/workflows/Docs.yml runs this in the job that publishes, on a machine
# of its own with a token that can write the repository. The built pages come
# from the other job, which installs the site's npm packages and runs them. So
# the pages are checked first: they may name no place in `gh-pages` but the one
# Documenter chooses for this run, and hold no link and no Git file. After
# templates/docs/deploy.jl of the shared template for public manuals.
#
# Anywhere but on GitHub's runner, for `master`, at a push or a manual run,
# Documenter refuses, and this file stops with an error and writes nothing.
using Documenter, DocumenterVitepress

function check_rendered(root, decision)
    decision.all_ok || error("Documenter does not publish for this event")
    bases = DocumenterVitepress.determine_bases(decision.subfolder; keep = :breaking)
    isempty(bases) && error("Documenter names no place for this run")
    !islink(root) && isdir(root) || error("$root is missing or a link")
    expected = ["bases.txt"; string.(eachindex(bases))]
    readdir(root) == sort(expected) || error("$root may hold $expected alone")
    for (dir, dirs, files) in walkdir(root; follow_symlinks = false)
        for name in Iterators.flatten((dirs, files))
            path = joinpath(dir, name)
            !islink(path) && (isfile(path) || isdir(path)) || error("$path is neither a plain file nor a folder")
            startswith(lowercase(name), ".git") && error("$path is a Git file")
        end
    end
    readlines(joinpath(root, "bases.txt")) == bases || error("bases.txt must name $bases")
    for i in eachindex(bases)
        site = joinpath(root, string(i))
        isfile(joinpath(site, "index.html")) || error("$(bases[i]) has no index.html")
        marker = "var DOCUMENTER_CURRENT_VERSION = $(repr(decision.subfolder));"
        chomp(read(joinpath(site, "siteinfo.js"), String)) == marker ||
            error("the pages of $(bases[i]) were built for another place")
    end
end

repo = "github.com/nsiccha/ReactiveKernelMethods.jl"
devbranch = "master"
decision = Documenter.deploy_folder(Documenter.GitHubActions();
    repo, devbranch, devurl = "dev", push_preview = false)
check_rendered(joinpath(@__DIR__, "build"), decision)
DocumenterVitepress.deploydocs(; root = @__DIR__, repo, devbranch)
