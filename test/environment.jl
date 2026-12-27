# The environment the test groups run in (test/groups.jl), built in a directory
# of its own: this checkout by path, and the dependencies of test/Project.toml,
# each at the commit a [sources] table names.
#
#   julia --startup-file=no test/environment.jl <directory>   build the environment
#   julia --startup-file=no test/environment.jl --pins        print the pins and where each comes from
#   julia --startup-file=no test/environment.jl --read <address>   read one Project.toml as a pin's is read
#
# Julia 1.10 reads no [sources] table, so this script hands the pins to Pkg
# itself, all in one call: Pkg refuses a package whose unregistered dependency
# it has not been given yet. For a package that several tables pin, the nearest
# table decides:
#
#   1. test/Project.toml,
#   2. Project.toml,
#   3. the tables of the pinned packages themselves, read at their pinned
#      commit: first those of the packages that 1 and 2 pin, then those of the
#      packages found that way, and so on. Such a table counts for the
#      packages its own [deps] name, and for those of its [weakdeps] that
#      test/Project.toml depends on itself.
#
# `--pins` reads these tables and builds nothing. It ends with code 1 on a
# CONFLICT: a pinned package whose version the [compat] of this project or of
# another pinned package does not allow, which Pkg would refuse too. A
# dependency of test/Project.toml that only a far table pins gets a NOTE: the
# tests then run against the commit another package asks for, and a pin in
# test/Project.toml is what settles it. An unregistered package that no table
# pins stops the build with Pkg's "expected package ... to be registered".
#
# A table of a pinned package is asked for up to five times, over two and a half
# minutes: GitHub's file server answers 5xx now and then, and such answers ended
# hosted jobs before their build. `--read` asks for one address in the same way and prints
# the name and the version it finds, for a check of that against a server of
# one's own.
#
# Enzyme and EnzymeCore come from one checkout of their pinned commit, cloned
# into the environment and developed by path. Before anything loads Enzyme,
# that checkout's deps/dogfood-libenzyme/install.jl provides the native
# libEnzyme build the commit declares, and canaries.jl checks it. That build is
# public for official Julia 1.10 on x86_64 Linux, so this script builds for
# Julia 1.10 only.
#
# The directory can be kept from one build to the next (a cache on a hosted
# runner). A later build then keeps every registered package at the version the
# manifest already holds, and the Enzyme checkout keeps the times of its files,
# so Julia compiles again only what changed.
#
# docs/environment.jl builds the manual's environment by the same rule, with
# docs/Project.toml in the place of test/Project.toml. It includes this file
# for the reading of the tables, so `collect_pins` takes the tables that are
# nearest, and the command line at the end is read only where this file is
# the script that Julia was started with.
using Downloads, Pkg, TOML

const ROOT = dirname(@__DIR__)
# The tables that decide first, nearest first. The first one is the project
# whose environment is built: its [deps] are the direct dependencies.
const NEAR = ("test/Project.toml" => joinpath(@__DIR__, "Project.toml"), "Project.toml" => joinpath(ROOT, "Project.toml"))
# This package comes by path: a build develops this checkout.
const SELF = "ReactiveKernelMethods"
const GITHUB = r"^https://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$"

is_commit(rev) = occursin(r"^[0-9a-f]{40}$", rev)
same(a, b) = (replace(a.url, r"(\.git)?/?$" => ""), a.rev, a.subdir) == (replace(b.url, r"(\.git)?/?$" => ""), b.rev, b.subdir)
short(rev) = is_commit(rev) ? rev[1:10] : rev
place(pin) = string(pin.url, isempty(pin.subdir) ? "" : " (" * pin.subdir * ")", " at ", short(pin.rev))

function pin(source, from)
    haskey(source, "url") && haskey(source, "rev") || return nothing
    (url = String(source["url"]), rev = String(source["rev"]), subdir = String(get(source, "subdir", "")), from = from)
end

# The seconds between two tries of one table, which is asked for once more than
# there are pauses. GitHub has answered 503 for longer than ten seconds.
const PAUSES = (5, 15, 45, 90)

# The Project.toml at `url`. An answer that says the fault is the server's
# (5xx), or no answer, is tried again after a pause. Every other answer is
# final: a 404 is the private or missing commit that the hint is about.
function read_table(url, what)
    answer = ""
    for pause in (PAUSES..., nothing)
        io = IOBuffer()
        try
            Downloads.download(url, io)
            return TOML.parse(String(take!(io)))
        catch err
            err isa Downloads.RequestError || rethrow()
            answer = sprint(showerror, err)
            0 < err.response.status < 500 && error("cannot read $url ($what): is that commit public? ", answer)
            isnothing(pause) || sleep(pause)
        end
    end
    error("cannot read $url ($what) in $(length(PAUSES) + 1) attempts; the last answer: ", answer)
end

# The Project.toml of a pinned package at its pinned commit.
function table_at(name, p)
    m = match(GITHUB, p.url)
    m === nothing && error("$name is pinned at $(p.url): this script reads a dependency's tables from github.com only")
    file = isempty(p.subdir) ? "Project.toml" : p.subdir * "/Project.toml"
    read_table("https://raw.githubusercontent.com/$(m[1])/$(m[2])/$(p.rev)/$file", "the pin of $name, from $(p.from)")
end

function collect_pins(near = NEAR)
    pins = Dict{String,Any}()
    tables = Dict{String,Any}()
    notes = String[]
    function offer(name, p, by)
        if !haskey(pins, name)
            pins[name] = p
            return true
        end
        used = pins[name]
        same(used, p) ||
            push!(notes, "$by names $name at $(short(p.rev)); the pin of $(used.from) at $(short(used.rev)) is used")
        false
    end
    for (label, path) in near
        for (name, source) in sort!(collect(get(TOML.parsefile(path), "sources", Dict{String,Any}())); by = first)
            name == SELF && haskey(source, "path") && continue
            p = pin(source, label)
            p === nothing && error("$label gives $name a source without `url` and `rev`; this script takes those two")
            offer(name, p, label)
        end
    end
    nearest, others = first(first(near)), join(first.(Base.tail(near)), " or ")
    direct = TOML.parsefile(last(first(near)))["deps"]
    frontier = sort!(collect(keys(pins)))
    while !isempty(frontier)
        found = String[]
        for owner in frontier
            project = tables[owner] = table_at(owner, pins[owner])
            deps, weakdeps = get(project, "deps", Dict{String,Any}()), get(project, "weakdeps", Dict{String,Any}())
            for (name, source) in sort!(collect(get(project, "sources", Dict{String,Any}())); by = first)
                haskey(deps, name) || (haskey(weakdeps, name) && haskey(direct, name)) || continue
                p = pin(source, "$owner's Project.toml")
                p === nothing && continue
                offer(name, p, "$owner's Project.toml") && push!(found, name)
            end
        end
        frontier = sort!(found)
    end
    for name in sort!(collect(keys(direct)))
        haskey(pins, name) && !(pins[name].from in first.(near)) &&
            push!(notes, "$name is a dependency of $nearest without a pin there or in $others; $(pins[name].from) decides ($(short(pins[name].rev)))")
    end
    unpinned = [name for name in sort!(collect(keys(direct))) if !haskey(pins, name) && name != SELF && !isdir(joinpath(Sys.STDLIB, name))]
    isempty(unpinned) || push!(notes, "from the registry, as $nearest's [compat] allows: " * join(unpinned, ", "))
    pins, notes, conflicts(tables, near)
end

# Pinned packages at a version that a [compat] table in force does not allow.
function conflicts(tables, near = NEAR)
    found = String[]
    owners = Any[label => TOML.parsefile(path) for (label, path) in near]
    append!(owners, ["$name's Project.toml" => tables[name] for name in sort!(collect(keys(tables)))])
    for (label, project) in owners
        needs = merge(get(project, "deps", Dict{String,Any}()), get(project, "weakdeps", Dict{String,Any}()))
        for (name, allowed) in sort!(collect(get(project, "compat", Dict{String,Any}())); by = first)
            haskey(needs, name) && haskey(tables, name) && haskey(tables[name], "version") || continue
            version = VersionNumber(tables[name]["version"])
            version in Pkg.Types.semver_spec(allowed) ||
                push!(found, "$label allows $name \"$allowed\"; the pinned $name is $version")
        end
    end
    found
end

function show_pins(pins, notes, conflicts)
    for name in sort!(collect(keys(pins)))
        println("=== PIN ", name, " ", place(pins[name]), " (", pins[name].from, ")")
        is_commit(pins[name].rev) ||
            println("=== NOTE ", name, " is pinned at `", pins[name].rev, "`, which is no commit: what it names can change between builds")
    end
    foreach(note -> println("=== NOTE ", note), notes)
    foreach(conflict -> println("=== CONFLICT ", conflict), conflicts)
    isempty(conflicts)
end

function write_project(env, deps, compat, carried)
    open(joinpath(env, "Project.toml"), "w") do io
        TOML.print(io, merge(Dict{String,Any}("deps" => deps, "compat" => compat), carried))
    end
end

function build(env)
    VERSION.major == 1 && VERSION.minor == 10 ||
        error("test/environment.jl builds for Julia 1.10; this is Julia $VERSION (the pinned Enzyme has a public native library for Julia 1.10 only)")
    start = Ref(time())
    step(name) = (println("=== ENVIRONMENT STEP ", name, " secs=", round(time() - start[]; digits = 1)); flush(stdout); start[] = time())
    began = time()

    project = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))
    deps, compat = project["deps"], get(project, "compat", Dict{String,Any}())
    carried = Dict{String,Any}(key => project[key] for key in ("extras",) if haskey(project, key))
    pins, notes, conflicts = collect_pins()
    show_pins(pins, notes, conflicts)
    step("pins")

    haskey(pins, "Enzyme") && haskey(pins, "EnzymeCore") || error("test/Project.toml must pin Enzyme and EnzymeCore")
    enzyme, core = pins["Enzyme"], pins["EnzymeCore"]
    (enzyme.url, enzyme.rev) == (core.url, core.rev) && isempty(enzyme.subdir) && core.subdir == "lib/EnzymeCore" && is_commit(enzyme.rev) ||
        error("Enzyme and EnzymeCore must be pinned at one commit of one repository, EnzymeCore in lib/EnzymeCore")
    mkpath(env)
    checkout = joinpath(env, "Enzyme.jl")
    isdir(checkout) || run(`git clone --quiet --filter=blob:none --no-checkout $(enzyme.url) $checkout`)
    run(`git -C $checkout fetch --quiet origin`)
    run(`git -C $checkout checkout --quiet --detach $(enzyme.rev)`)
    step("enzyme-checkout")

    paths = Dict("ReactiveKernelMethods" => ROOT, "Enzyme" => checkout, "EnzymeCore" => joinpath(checkout, "lib", "EnzymeCore"))
    without_paths(table) = filter(pair -> !haskey(paths, first(pair)), table)
    # Add the pinned packages to the project without the three developed by
    # path, then write the whole project and develop those. Nothing compiles yet.
    write_project(env, without_paths(deps), without_paths(compat), carried)
    Pkg.activate(env)
    withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
        Pkg.add([Pkg.PackageSpec(; name, url = p.url, rev = p.rev, subdir = isempty(p.subdir) ? nothing : p.subdir)
                 for (name, p) in sort!(collect(without_paths(pins)); by = first)])
        step("add")
        write_project(env, deps, compat, carried)
        Pkg.develop([Pkg.PackageSpec(; name, path) for (name, path) in paths])
    end
    Pkg.instantiate(; allow_autoprecomp = false)
    step("develop")

    # Fresh processes: the installer writes Enzyme_jll's preferences, which must
    # be in place before Enzyme is first loaded or compiled.
    julia = `$(Base.julia_cmd()) --startup-file=no`
    libenzyme = joinpath(checkout, "deps", "dogfood-libenzyme")
    run(`$julia $(joinpath(libenzyme, "install.jl")) $env`)
    step("libenzyme")
    run(`$julia --project=$env $(joinpath(libenzyme, "canaries.jl"))`)
    step("canaries")
    run(`$julia --project=$env -e 'using Pkg; Pkg.precompile()'`)
    step("precompile")

    Pkg.status()
    println("=== ENVIRONMENT END secs=", round(time() - began; digits = 1), " julia=", VERSION,
        " cpu=", replace(Sys.cpu_info()[1].model, r"\s+" => " "), " threads=", Sys.CPU_THREADS, " project=", env)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if ARGS == ["--pins"]
        show_pins(collect_pins()...) || exit(1)
    elseif length(ARGS) == 2 && ARGS[1] == "--read"
        table = read_table(ARGS[2], "asked for with --read")
        println("=== READ ", get(table, "name", "no name"), " ", get(table, "version", "no version"))
    elseif length(ARGS) == 1 && !startswith(ARGS[1], "-")
        build(abspath(ARGS[1]))
    else
        error("usage: julia --startup-file=no test/environment.jl <directory>, or --pins, or --read <address>")
    end
end
