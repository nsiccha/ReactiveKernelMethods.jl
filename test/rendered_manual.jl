# docs/check_rendered.jl decides what goes to the branch `gh-pages`. A small
# manual of two pages stands for the built one, and a folder for the repository.
module RenderedManual
using Test
include(joinpath(@__DIR__, "..", "docs", "check_rendered.jl"))

put(path, text) = (mkpath(dirname(path)); write(path, text))
const PLACE = SITE * "dev/"
html_text(page, script) = """<html><script src="$(PLACE)assets/app.aaaaaaaa.js"></script><link href="$(PLACE)assets/style.bbbbbbbb.css">
<link href="$(PLACE)assets/$script"><h2>Menu</h2><main><h1 id="x">$page<a href="#x">&ZeroWidthSpace;</a></h1>
<h2>It&#39;s <code>a</code></h2><a href="$(PLACE)files/src/a.jl" download>a</a></main></html>\n"""
html(page, script) = replace(html_text(page, script), "&ZeroWidthSpace;" => "\u200b")

function repository(dir)
    put(joinpath(dir, "docs", "src", "index.md"), "# [Start](@id start)\n\n```julia\n# no heading\n```\n\n## It's `a`\n")
    put(joinpath(dir, "docs", "src", "samplers", "one.md"), "# One\n")
    put(joinpath(dir, "src", "a.jl"), "a = 1\n")
    dir
end
const MAP = """{"index.md":"cccccccc","samplers_one.md":"d-_ddddd"}\n"""
function manual(root)
    put(joinpath(root, "bases.txt"), "dev\n")
    site(name, text) = put(joinpath(root, "1", split(name, '/')...), text)
    site("index.html", html("Start", "index.md.cccccccc.lean.js"))
    site("samplers/one.html", html("One", "samplers_one.md.d-_ddddd.lean.js"))
    site("404.html", "<html></html>")
    site("siteinfo.js", "var DOCUMENTER_CURRENT_VERSION = \"dev\";\n")
    site("hashmap.json", MAP)
    site("objects.inv", "inventory")
    for script in ("index.md.cccccccc", "samplers_one.md.d-_ddddd"), form in (".js", ".lean.js")
        site("assets/$script$form", "import{a}from\"./chunks/theme.eeeeeeee.js\";")
    end
    # A script names another from its own folder or from the site's.
    site("assets/app.aaaaaaaa.js", "import\"./chunks/theme.eeeeeeee.js\";")
    site("assets/chunks/theme.eeeeeeee.js", "export{a};import(`./search.iiiiiiii.js`);m=[\"assets/chunks/late.jjjjjjjj.js\"]")
    site("assets/chunks/search.iiiiiiii.js", "import{a}from\"./theme.eeeeeeee.js\";")
    site("assets/chunks/late.jjjjjjjj.js", "import{b}from\"../app.aaaaaaaa.js\";")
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
        refused("index.md.cccccccc.js is missing", (r, s) -> rm(joinpath(s, "assets", "index.md.cccccccc.js")))
        refused("index.md.cccccccc.lean.js is missing", (r, s) -> rm(joinpath(s, "assets", "index.md.cccccccc.lean.js")))
        refused(".js is missing", (r, s) -> rm(joinpath(s, "assets"); recursive=true))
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
        refused("nothing names it", (r, s) -> put(joinpath(s, "assets", "index.md.gggggggg.js"), "x"))
        refused("nothing names it", (r, s) -> put(joinpath(s, "assets", "index.md.cccccccc.more.js"), "x"))
        refused("nothing names it", (r, s) -> put(joinpath(s, "assets", "chunks", "x.hhhhhhhh.js"), "x"))
        refused("not the file of the repository", (r, s) -> put(joinpath(s, "files", "src", "a.jl"), "a = 2\n"))
        refused("b.jl does not belong", (r, s) -> put(joinpath(s, "files", "src", "b.jl"), "b = 1\n"))
        # A file of the repository that no page offers.
        refused("index.md does not belong", (r, s) -> put(joinpath(s, "files", "docs", "src", "index.md"),
            read(joinpath(dirname(r), "repo", "docs", "src", "index.md"))))
        refused("is a Git file", (r, s) -> put(joinpath(s, "assets", ".GitModules"), "x"))
        refused("alone", (r, s) -> mkpath(joinpath(r, "2")))
        refused("may hold", (r, s) -> mkpath(joinpath(r, "2")); alone=false)
    end

    @testset "a page without what its source has" begin
        change(old, new) = (r, s) -> (p = joinpath(s, "index.html"); t = read(p, String); @assert(occursin(old, t)); write(p, replace(t, old => new)))
        refused("does not name its script", (r, s) -> write(joinpath(s, "index.html"), "<html></html>"))
        refused("does not name its script", change("index.md.cccccccc.lean.js", "samplers_one.md.d-_ddddd.lean.js"))
        refused("lacks the heading \"Start\"", change(r"<main>.*</main>"s, ""))
        refused("lacks the heading \"It's a\"", change("It&#39;s", "Its"))
        # A menu can have a heading's words.
        refused("lacks the heading \"Start\"", change("<h1 id=\"x\">Start", "<h1 id=\"x\">Menu"))
    end

    @testset "scripts of two builds" begin
        assets(s, name) = joinpath(s, "assets", name)
        refused("index.md.cccccccc.js is missing", (r, s) -> mv(assets(s, "index.md.cccccccc.js"), assets(s, "index.md.gggggggg.js")))
        stale(text) = (r, s) -> write(joinpath(s, "hashmap.json"), text)
        refused("index.md.gggggggg.js is missing", stale(replace(MAP, "cccccccc" => "gggggggg")))
        refused("does not name the pages", stale("{}"))
        refused("does not name the pages", stale(replace(MAP, "samplers_one" => "samplers_two")))
        refused("not a map", stale(MAP[1:end-3]))
    end

    @testset "the whole path counts" begin
        refused("assets/theme.eeeeeeee.js does not belong", (r, s) -> put(joinpath(s, "assets", "theme.eeeeeeee.js"), "x"))
        for name in ("theme.eeeeeeee.js", "search.iiiiiiii.js", "late.jjjjjjjj.js")
            refused("assets/chunks/$name is missing", (r, s) -> mv(joinpath(s, "assets", "chunks", name), joinpath(s, "assets", name)))
        end
        # Two files that name each other, and no page names either.
        refused("does not belong", function (r, s)
            put(joinpath(s, "assets", "one.kkkkkkkk.js"), "import\"./two.llllllll.js\"")
            put(joinpath(s, "assets", "two.llllllll.js"), "import\"./one.kkkkkkkk.js\"")
        end)
        # What the inventory's bytes spell is no name.
        refused("font.mmmmmmmm.woff2 does not belong", function (r, s)
            write(joinpath(s, "objects.inv"), PLACE * "assets/font.mmmmmmmm.woff2")
            put(joinpath(s, "assets", "font.mmmmmmmm.woff2"), "font")
        end)
    end

    @testset "a named file of another kind" begin
        # The start page names it, as it names the download.
        name(s, file) = (p = joinpath(s, "index.html"); write(p, replace(read(p, String), "<h2>" => "<a href=\"$(PLACE)$file\">x</a><h2>"; count=1)))
        for file in ("assets/notes.txt", "assets/other.html", "assets/more/x.nnnnnnnn.js")
            refused("$file does not belong to the manual: it is no script", (r, s) -> (name(s, file); put(joinpath(s, file), "x")))
            refused("$file does not belong to the manual: nothing names it", (r, s) -> put(joinpath(s, file), "x"))
        end
    end

    @testset "a style names a font from its own folder" begin
        style(s, text) = write(joinpath(s, "assets", "style.bbbbbbbb.css"), "@font-face{src:$text}")
        for text in ("url(./font.ffffffff.woff2)", "url(\"font.ffffffff.woff2\")", "url( '../assets/font.ffffffff.woff2' )")
            @test said((r, s) -> style(s, text)) == "complete"
            refused("font.ffffffff.woff2 is missing", (r, s) -> (style(s, text); rm(joinpath(s, "assets", "font.ffffffff.woff2"))))
        end
        # What stands in the style itself is no file.
        refused("font.ffffffff.woff2 does not belong", (r, s) -> style(s, "url(data:font/woff2;base64,aa),url(#a)"))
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
