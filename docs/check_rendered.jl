# What the built manual has to look like before it goes to the branch
# `gh-pages`. Both jobs of .github/workflows/Docs.yml ask:
#
# - `build`, about the tree that docs/make.jl left, before a page is moved or
#   uploaded. The upload follows a link and leaves out a broken one, so only
#   this check sees the tree as it was built:
#   `julia docs/check_rendered.jl docs/build dev`
# - `publish`, on another machine, about what it was handed (docs/deploy.jl).
#   The build runs code of others, so nothing it says about itself counts there.
#
# What is expected comes from the commit that is checked out: its pages under
# docs/src/, and its files, which the pages offer as downloads.
const SITE = "/ReactiveKernelMethods.jl/"

plain(path) = !islink(path) && (isfile(path) || isdir(path))
# The files below `root` by their paths from there. No link is followed, and a
# link, a pipe, a device or a Git file is refused.
function plain_files(root)
    plain(root) || error("$root is neither a plain file nor a folder")
    isfile(root) && return String[]
    found = String[]
    for (dir, dirs, files) in walkdir(root; follow_symlinks=false), name in Iterators.flatten((dirs, files))
        path = joinpath(dir, name)
        plain(path) || error("$path is neither a plain file nor a folder")
        startswith(lowercase(name), ".git") && error("$path is a Git file")
        isfile(path) && push!(found, replace(relpath(path, root), '\\' => '/'))
    end
    found
end

# The pages of the manual: every Markdown file below docs/src/.
function manual_pages(repository)
    source = joinpath(repository, "docs", "src")
    [chop(p; tail=3) for p in plain_files(source) if endswith(p, ".md")]
end

function check_site(site, address, version, repository)
    files = Set(plain_files(site))
    text(path) = read(joinpath(site, path), String)
    for path in sort!(collect(files))
        filesize(joinpath(site, path)) == 0 && error("$path is empty")
    end
    need(path, why) = path in files || error("$path is missing: $why")

    # The pages, whole, each with its two scripts. Their names hold a hash.
    pages = manual_pages(repository)
    isempty(pages) && error("$repository has no page of a manual")
    named = Set(["404.html", "siteinfo.js", "hashmap.json", "objects.inv"])
    foreach(p -> need(p, "every manual has it"), named)
    chomp(text("siteinfo.js")) == "var DOCUMENTER_CURRENT_VERSION = $(repr(version));" ||
        error("the pages were built for another place than $version")
    scripts = filter(startswith("assets/"), files)
    for page in pages
        need(page * ".html", "docs/src/$page.md is a page")
        push!(named, page * ".html")
        stem = "assets/" * replace(page, '/' => '_') * ".md."
        for (kind, form) in ("script" => r"^[\w-]{8}\.js$", "short script" => r"^[\w-]{8}\.lean\.js$")
            own = filter(s -> startswith(s, stem) && occursin(form, chopprefix(s, stem)), scripts)
            length(own) == 1 || error("the page $page needs one $kind under $stem")
            union!(named, own)
        end
    end
    for path in filter(endswith(".html"), named)
        endswith(rstrip(text(path)), "</html>") || error("$path is cut off")
    end

    # Whatever a page, a style or a script names is there, and an asset that
    # none of them names does not belong to the site.
    texts = Dict(p => text(p) for p in files if startswith(p, "assets/") && !endswith(p, ".woff2") || p in named)
    here = Regex("\\Q$address\\E((?:assets|files)/[^\"'`()<>#?\\s]+)")
    for (path, content) in texts
        for m in eachmatch(here, content)
            need(m[1], "$path names it")
        end
        endswith(path, ".js") || continue
        for m in eachmatch(r"[\"'`](?:\.\.?/|assets/)((?:chunks/)?[\w@.-]+\.[\w-]{8}\.js)[\"'`]", content)
            any(p -> p in files, ("assets/" * m[1], "assets/chunks/" * m[1])) ||
                error("$(m[1]) is missing: $path names it")
        end
    end
    for path in files
        path in named && continue
        if startswith(path, "files/")
            # A download is a file of this commit, to the last byte.
            origin = joinpath(repository, chopprefix(path, "files/"))
            isfile(origin) && read(origin) == read(joinpath(site, path)) ||
                error("$path is not the file of the repository")
        elseif occursin(r"^assets/(chunks/)?[^/]+\.(js|css|woff2)$", path)
            name = last(split(path, '/'))
            any(((p, content),) -> p != path && occursin(name, content), texts) ||
                error("$path is an asset that nothing names")
        else
            error("$path does not belong to the manual")
        end
    end
end

# `root` holds one numbered folder for each of `bases`, the places in
# `gh-pages`, and `bases.txt`, which names them. The build's own tree has the
# site's sources beside them; what is handed over holds nothing else (`alone`).
function check_rendered(root, bases, version; repository=dirname(@__DIR__), alone=true)
    isempty(bases) && error("no place is named for the pages")
    !islink(root) && isdir(root) || error("$root is missing or a link")
    expected = ["bases.txt"; string.(eachindex(bases))]
    present = filter(n -> alone || n == "bases.txt" || isdigit(first(n)), readdir(root))
    sort(present) == sort(expected) || error("$root may hold $expected$(alone ? " alone" : "")")
    for name in expected
        path = joinpath(root, name)
        plain(path) && isfile(path) == (name == "bases.txt") || error("$path is not what it should be")
    end
    readlines(joinpath(root, "bases.txt")) == bases || error("bases.txt must name $bases")
    for (i, base) in pairs(bases)
        check_site(joinpath(root, string(i)), string(SITE, base, isempty(base) ? "" : "/"), version, repository)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: julia docs/check_rendered.jl <built tree> <version>")
    check_rendered(ARGS[1], [ARGS[2]], ARGS[2]; alone=false)
    println("The pages in $(ARGS[1]) are complete.")
end
