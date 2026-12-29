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
# What every built manual has beside its pages, their assets and the downloads.
const COMMON = ["404.html", "siteinfo.js", "hashmap.json", "objects.inv"]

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

# The headings of a page's source, as a reader sees them, without the lines of
# its code blocks.
function source_headings(markdown)
    found, fence = String[], ""
    for line in eachline(IOBuffer(markdown))
        mark = match(r"^\s*(`{3,}|~{3,})", line)
        if mark !== nothing
            fence = isempty(fence) ? mark[1] : startswith(mark[1], fence) ? "" : fence
        elseif isempty(fence)
            heading = match(r"^#{1,6}\s+(.+?)\s*$", line)
            heading === nothing && continue
            push!(found, replace(heading[1], r"\[([^\]]*)\]\([^)]*\)" => s"\1", r"[`*]" => ""))
        end
    end
    found
end
# The headings in the main part of a built page, which leaves out the menus.
function built_headings(html)
    from, to = findfirst("<main", html), findlast("</main>", html)
    (from === nothing || to === nothing) && return String[]
    seen(text) = strip(replace(replace(text, r"<[^>]*>" => "", '\u200b' => ""), "&#39;" => "'", "&quot;" => "\"",
        "&lt;" => "<", "&gt;" => ">", "&amp;" => "&"))
    [seen(m[1]) for m in eachmatch(r"<h[1-6][^>]*>(.*?)</h[1-6]>"s, SubString(html, first(from), last(to)))]
end

# The assets and downloads that a page, a style or a script names, by their
# whole paths in the site, in the forms that this site has: an address that
# begins with the site's own, anywhere; in a style also `url(...)` with a path
# from the style's folder; in a script also a quoted path to a script with a
# hash, from its own folder (`./x.js`) or from the site's (`assets/x.js`).
function named_files(path, content, address)
    found = String[m[1] for m in eachmatch(Regex("\\Q$address\\E((?:assets|files)/[^\"'`()<>#?\\\\\\s]+)"), content)]
    if endswith(path, ".css")
        for m in eachmatch(r"url\(\s*[\"']?([\w@.-][\w@./-]*)[\"']?\s*\)", content)
            push!(found, normpath(joinpath(dirname(path), m[1])))
        end
    end
    endswith(path, ".js") || return found
    for m in eachmatch(r"[\"'`]((?:\.\.?/|assets/)[\w@./-]*\.[\w-]{8}\.js)[\"'`]", content)
        push!(found, startswith(m[1], "assets/") ? m[1] : normpath(joinpath(dirname(path), m[1])))
    end
    found
end

# `hashmap.json` as VitePress writes it: the hash of each page's scripts, by the
# page's name. The site asks this map for a page's script when a reader follows
# a link.
function page_hashes(text)
    entry = "\"[^\"\\\\]+\":\"[\\w-]{8}\""
    occursin(Regex("^\\{(?:$entry(?:,$entry)*)?\\}\\s*\$"), text) || error("hashmap.json is not a map from pages to hashes")
    Dict(m[1] => m[2] for m in eachmatch(r"\"([^\"]+)\":\"([\w-]{8})\"", text))
end

# What this finds: a page, a script of a page or a file that one of them names
# is missing; a file is empty; a page has no end, or lacks a heading of its
# source; a page's scripts do not have the hash that `hashmap.json` gives; a
# file that nothing names, or of a kind that the site does not have. It does
# not read a script or a style for whether it is whole.
function check_site(site, address, version, repository)
    files = Set(plain_files(site))
    text(path) = read(joinpath(site, path), String)
    for path in sort!(collect(files))
        filesize(joinpath(site, path)) == 0 && error("$path is empty")
    end
    need(path, why) = path in files || error("$path is missing: $why")

    foreach(p -> need(p, "every manual has it"), COMMON)
    ended(path) = endswith(rstrip(text(path)), "</html>") || error("$path is cut off")
    ended("404.html")
    chomp(text("siteinfo.js")) == "var DOCUMENTER_CURRENT_VERSION = $(repr(version));" ||
        error("the pages were built for another place than $version")

    # The pages, each with its two scripts, which have one hash.
    pages = manual_pages(repository)
    isempty(pages) && error("$repository has no page of a manual")
    names = Dict(page => replace(page, '/' => '_') * ".md" for page in pages)
    hashes = page_hashes(text("hashmap.json"))
    Set(keys(hashes)) == Set(lowercase.(values(names))) || error("hashmap.json does not name the pages of docs/src/")
    pending = ["404.html"]
    for page in pages
        path, hash = page * ".html", hashes[lowercase(names[page])]
        need(path, "docs/src/$page.md is a page")
        ended(path)
        script = "assets/$(names[page]).$hash.js"
        short = "assets/$(names[page]).$hash.lean.js"
        need(script, "hashmap.json names it for the page $page")
        need(short, "it belongs to $script")
        content = text(path)
        short in named_files(path, content, address) || error("$path does not name its script $short")
        built = built_headings(content)
        for heading in source_headings(read(joinpath(repository, "docs", "src", page * ".md"), String))
            heading in built || error("$path lacks the heading \"$heading\" of its source")
        end
        append!(pending, (path, script, short))
    end

    # From the pages and their scripts to all that they name, and what that
    # names in turn. Each has to be there, and nothing else belongs to the site.
    known = union(Set(COMMON), pending)
    while !isempty(pending)
        path = pop!(pending)
        endswith(path, r"\.(html|js|css)") && !startswith(path, "files/") || continue
        for file in named_files(path, text(path), address)
            need(file, "$path names it")
            file in known || (push!(known, file); push!(pending, file))
        end
    end
    fixed = union(COMMON, pages .* ".html")
    for path in sort!(collect(files))
        path in known || error("$path does not belong to the manual: nothing names it")
        path in fixed || startswith(path, "files/") || occursin(r"^assets/(chunks/)?[^/]+\.(js|css|woff2)$", path) ||
            error("$path does not belong to the manual: it is no script, style or font")
    end
    # A download is a file of this commit, to the last byte.
    for path in filter(startswith("files/"), files)
        origin = joinpath(repository, chopprefix(path, "files/"))
        isfile(origin) && read(origin) == read(joinpath(site, path)) || error("$path is not the file of the repository")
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
    println("The pages in $(ARGS[1]) passed the check.")
end
