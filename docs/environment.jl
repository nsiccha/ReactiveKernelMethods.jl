# The environment the manual is built in (docs/make.jl), in a directory of its
# own: this checkout by path, and the dependencies of docs/Project.toml, each
# at the commit a [sources] table names.
#
#   julia --startup-file=no docs/environment.jl <directory>   build the environment
#   julia --startup-file=no docs/environment.jl --pins        print the pins and where each comes from
#
# The manual is then built, with the site's npm packages installed (README,
# "Documentation"), by
#
#   julia --startup-file=no --project=<directory> docs/make.jl
#
# Julia 1.10 reads no [sources] table. test/environment.jl hands the pins to
# Pkg for the tests and says which table decides for a package that several
# tables pin. This script takes that reading, with docs/Project.toml as the
# nearest table and Project.toml as the second: no address is written here,
# and a pin that moves in a table moves the manual's build with it. `--pins`
# prints the same lines as there and ends with code 1 on a CONFLICT.
#
# The tests' environment needs Enzyme and is built for Julia 1.10 only. This
# one needs neither. The directory can be kept from one build to the next, as
# there: a later build keeps every registered package at the version the
# manifest already holds.
include(normpath(joinpath(@__DIR__, "..", "test", "environment.jl")))

const MANUAL = ("docs/Project.toml" => joinpath(@__DIR__, "Project.toml"), "Project.toml" => joinpath(ROOT, "Project.toml"))

function build_manual(env)
    start = Ref(time())
    step(name) = (println("=== ENVIRONMENT STEP ", name, " secs=", round(time() - start[]; digits = 1)); flush(stdout); start[] = time())
    began = time()

    project = TOML.parsefile(last(first(MANUAL)))
    deps, compat = project["deps"], get(project, "compat", Dict{String,Any}())
    # The preference that leaves out the package's NUTS workload comes along.
    carried = Dict{String,Any}(key => project[key] for key in ("preferences",) if haskey(project, key))
    pins, notes, conflicts = collect_pins(MANUAL)
    show_pins(pins, notes, conflicts)
    step("pins")

    mkpath(env)
    paths = Dict(SELF => ROOT)
    without_paths(table) = filter(pair -> !haskey(paths, first(pair)), table)
    # As for the tests: add the pinned packages to the project without the one
    # developed by path, then write the whole project and develop that one.
    # Nothing compiles yet.
    write_project(env, without_paths(deps), without_paths(compat), carried)
    Pkg.activate(env)
    withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
        Pkg.add([Pkg.PackageSpec(; name, url = p.url, rev = p.rev, subdir = isempty(p.subdir) ? nothing : p.subdir)
                 for (name, p) in sort!(collect(pins); by = first)])
        step("add")
        write_project(env, deps, compat, carried)
        Pkg.develop([Pkg.PackageSpec(; name, path) for (name, path) in paths])
    end
    Pkg.instantiate(; allow_autoprecomp = false)
    step("develop")

    run(`$(Base.julia_cmd()) --startup-file=no --project=$env -e 'using Pkg; Pkg.precompile()'`)
    step("precompile")

    Pkg.status()
    println("=== ENVIRONMENT END secs=", round(time() - began; digits = 1), " julia=", VERSION,
        " cpu=", replace(Sys.cpu_info()[1].model, r"\s+" => " "), " threads=", Sys.CPU_THREADS, " project=", env)
end

if ARGS == ["--pins"]
    show_pins(collect_pins(MANUAL)...) || exit(1)
elseif length(ARGS) == 1 && !startswith(ARGS[1], "-")
    build_manual(abspath(ARGS[1]))
else
    error("usage: julia --startup-file=no docs/environment.jl <directory>, or --pins")
end
