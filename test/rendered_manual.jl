# docs/check_rendered.jl decides what goes to the branch `gh-pages`. A small
# manual of two pages stands for the built one, and a folder for the repository.
module RenderedManual
using Test
include(joinpath(@__DIR__, "..", "docs", "check_rendered.jl"))

put(path, text) = (mkpath(dirname(path)); write(path, text))
const PLACE = SITE * "dev/"
html(page, script) = """<html><script src="$(SITE)dev/assets/app.aaaaaaaa.js"></script><link href="$(PLACE)assets/style.bbbbbbbb.css">
<link href="$(PLACE)assets/$script"><a href="$(PLACE)files/src/a.jl" download>$page</a></html>\n"""

function repository(dir)
    put(joinpath(dir, "docs", "src", "index.md"), "# Start\n")
    put(joinpath(dir, "docs", "src", "samplers", "one.md"), "# One\n")
    put(joinpath(dir, "src", "a.jl"), "a = 1\n")
    dir
end
function manual(root)
    put(joinpath(root, "bases.txt"), "dev\n")
    site(name, text) = put(joinpath(root, "1", split(name, '/')...), text)
    site("index.html", html("Start", "index.md.cccccccc.lean.js"))
    site("samplers/one.html", html("One", "samplers_one.md.d-_ddddd.lean.js"))
    site("404.html", "<html></html>")
    site("siteinfo.js", "var DOCUMENTER_CURRENT_VERSION = \"dev\";\n")
    site("hashmap.json", "{}")
    site("objects.inv", "inventory")
    for script in ("index.md.cccccccc", "samplers_one.md.d-_ddddd"), form in (".js", ".lean.js")
        site("assets/$script$form", "import{a}from\"./chunks/theme.eeeeeeee.js\";")
    end
    site("assets/app.aaaaaaaa.js", "import\"./chunks/theme.eeeeeeee.js\";")
    site("assets/chunks/theme.eeeeeeee.js", "export{a};")
    site("assets/style.bbbbbbbb.css", "@font-face{src:url($(PLACE)assets/font.ffffffff.woff2)}")
    site("assets/font.ffffffff.woff2", "font")
    site("files/src/a.jl", "a = 1\n")
    root
end

# What the check says of the manual after `change`, which gets its root and the folder of the pages.
function said(change=(root, site) -> nothing; alone=true)
    mktempdir() do dir
        repo, root = repository(joinpath(dir, "repo")), manual(joinpath(dir, "build"))
        change(root, joinpath(root, "1"))
        try
            check_rendered(root, ["dev"], "dev"; repository=repo, alone)
            "complete"
        catch err
            err isa ErrorException || rethrow()
            replace(err.msg, root => "build")
        end
    end
end
refused(words, change; kwargs...) = @test occursin(words, said(change; kwargs...))

@testset "the built manual is checked before it goes online" begin
    @test said() == "complete"
    # The build's own tree has the site's sources beside the pages.
    sources(root, site) = put(joinpath(root, ".documenter", "index.md"), "")
    @test said(sources; alone=false) == "complete"
    refused("alone", sources)

    @testset "a part of it" begin
        refused("samplers/one.html is missing", (r, s) -> rm(joinpath(s, "samplers", "one.html")))
        refused("index.html is empty", (r, s) -> write(joinpath(s, "index.html"), ""))
        refused("index.html is cut off", (r, s) -> write(joinpath(s, "index.html"), "<html><p>Sta"))
        refused("needs one script", (r, s) -> rm(joinpath(s, "assets", "index.md.cccccccc.js")))
        refused("needs one short script", (r, s) -> rm(joinpath(s, "assets", "index.md.cccccccc.lean.js")))
        refused("needs one script", (r, s) -> rm(joinpath(s, "assets"); recursive=true))
        refused("theme.eeeeeeee.js is missing", (r, s) -> rm(joinpath(s, "assets", "chunks"); recursive=true))
        refused("font.ffffffff.woff2 is missing", (r, s) -> rm(joinpath(s, "assets", "font.ffffffff.woff2")))
        refused("files/src/a.jl is missing", (r, s) -> rm(joinpath(s, "files"); recursive=true))
        # An empty start page beside the version's line, and nothing else.
        refused("is empty", function (r, s)
            line = read(joinpath(s, "siteinfo.js"))
            rm(s; recursive=true)
            mkpath(s)
            write(joinpath(s, "siteinfo.js"), line)
            write(joinpath(s, "index.html"), "")
        end)
        refused("is missing", (r, s) -> rm(r; recursive=true))
    end

    @testset "something else in it" begin
        refused("other.html does not belong", (r, s) -> put(joinpath(s, "other.html"), "<html></html>"))
        refused("notes.txt does not belong", (r, s) -> put(joinpath(s, "notes.txt"), "x"))
        refused("needs one script", (r, s) -> put(joinpath(s, "assets", "index.md.gggggggg.js"), "x"))
        refused("that nothing names", (r, s) -> put(joinpath(s, "assets", "index.md.cccccccc.more.js"), "x"))
        refused("that nothing names", (r, s) -> put(joinpath(s, "assets", "chunks", "x.hhhhhhhh.js"), "x"))
        refused("not the file of the repository", (r, s) -> put(joinpath(s, "files", "src", "a.jl"), "a = 2\n"))
        refused("not the file of the repository", (r, s) -> put(joinpath(s, "files", "src", "b.jl"), "b = 1\n"))
        refused("is a Git file", (r, s) -> put(joinpath(s, "assets", ".GitModules"), "x"))
        refused("alone", (r, s) -> mkpath(joinpath(r, "2")))
        refused("may hold", (r, s) -> mkpath(joinpath(r, "2")); alone=false)
    end

    @testset "links, also broken ones" begin
        for alone in (true, false)
            refused("neither a plain file", (r, s) -> symlink("/etc/hostname", joinpath(s, "assets", "x.js")); alone)
            refused("neither a plain file", (r, s) -> symlink("nowhere", joinpath(s, "assets", "x.js")); alone)
            refused("not what it should be", function (r, s)
                mv(s, joinpath(dirname(r), "pages"))
                symlink(joinpath(dirname(r), "pages"), s)
            end; alone)
            refused("not what it should be", function (r, s)
                rm(joinpath(r, "bases.txt"))
                symlink(joinpath(s, "siteinfo.js"), joinpath(r, "bases.txt"))
            end; alone)
        end
    end

    @testset "another place" begin
        refused("bases.txt must name", (r, s) -> write(joinpath(r, "bases.txt"), "../x\n"))
        refused("another place than dev", (r, s) -> write(joinpath(s, "siteinfo.js"), "var DOCUMENTER_CURRENT_VERSION = \"stable\";\n"))
    end
end
end
