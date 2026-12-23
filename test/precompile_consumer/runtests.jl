# Run with julia --startup-file=no --project=<resolved RKM environment> test/precompile_consumer/runtests.jl
#
# This is the one check that builds the package image with the NUTS precompile
# workload on. A git checkout builds without it (`src/precompile.jl`), and so does
# every other test. The processes below that need the workload start with a load
# path whose first environment sets the package's preference `nuts_workload`
# to `true`: Julia reads a package's preferences from every environment on the load
# path that names the package, the first one first, and keeps one image per value.
# A source state whose image with the workload is not in the depot is built here,
# which takes minutes on one core.
using Serialization: deserialize
using Test

const RKM_ID = Base.identify_package("ReactiveKernelMethods")
const PROJECT = dirname(Base.active_project())

const JULIA = `$(Base.julia_cmd()) --startup-file=no --project=$PROJECT`

# `command` with `environment` first on its load path, before the active project.
first_on_load_path(command, environment) = addenv(command,
    "JULIA_LOAD_PATH" => join((environment, "@", "@v#.#", "@stdlib"), Sys.iswindows() ? ';' : ':'))

function preference_environment(dir, value::Bool)
    write(joinpath(dir, "Project.toml"), """
        [extras]
        ReactiveKernelMethods = "$(RKM_ID.uuid)"

        [preferences.ReactiveKernelMethods]
        nuts_workload = $value
        """)
    dir
end

# What an image says of itself.
const IMAGE_SAYS = raw"""
import ReactiveKernelMethods as RKM
println("WORKLOAD\t", RKM._NUTS_WORKLOAD[])
println("CHECKOUT\t", ispath(joinpath(pkgdir(RKM), ".git")))
println("PREFERENCE\t", something(RKM._nuts_preference(), "unset"))
println("RULE\t", join((RKM._precompile_nuts(nothing, true), RKM._precompile_nuts(nothing, false),
    RKM._precompile_nuts(true, true), RKM._precompile_nuts(false, false)), ' '))
println("NOT_A_BOOL\t", try RKM._precompile_nuts("true", false) catch e; e isa ArgumentError ? "refused" : "other error" end)
"""

# A first NUTS: its method, program, driver and JAX text.
const FIRST_NUTS = raw"""
target = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)),
    jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
method = RKM.reactive_nuts_method(; value_and_gradient=target, rule=:dynamichmc)
q = [0.3, -0.2, 0.1, 0.4]
prototypes = RKM.reactive_nuts_prototypes(method; key=UInt64(5), position=q, control=0.0, step_size=0.25,
    inverse_mass=ones(4), max_depth=5, logdensity=-sum(abs2, q) / 2, gradient=-q)
program = RKM.resolve_method(method; valid=RKM.nuts_inputs(method),
    outputs=(:position, :logdensity, :gradient, :n_states, :diverged))
RKM.prepare_julia(program, prototypes; gradient=:eval)
println("TEXT\t", length(RKM.jax_nuts_source(RKM.reactive_nuts_method(; value_and_gradient=target, rule=:blackjax))))
"""

# A fresh process with `run_with`'s load path: what its image says, and with `nuts`
# how many functions of this package a first NUTS still compiles.
function fresh_process(run_with, dir, label; nuts::Bool)
    trace = joinpath(dir, label * ".trace")
    said = Dict{String,String}()
    started = time()
    for line in eachline(run_with(`$JULIA --trace-compile=$trace -e $(nuts ? IMAGE_SAYS * FIRST_NUTS : IMAGE_SAYS)`))
        fields = split(line, '\t')
        length(fields) == 2 && (said[fields[1]] = fields[2])
    end
    compiled = count(line -> occursin("ReactiveKernelMethods", line), eachline(trace))
    println("=== IMAGE ", label, " workload=", get(said, "WORKLOAD", "?"), " preference=",
        get(said, "PREFERENCE", "?"), " checkout=", get(said, "CHECKOUT", "?"),
        nuts ? " first_nuts_compiled=$compiled" : "", " secs=", round(time() - started; digits=1))
    (; said, compiled)
end

mktempdir() do dir
    workload = preference_environment(mkpath(joinpath(dir, "workload")), true)
    on(command) = first_on_load_path(command, workload)

    # One set, so that a failure in one part still runs the others.
    @testset "the image with the precompile workload" begin
        @testset "the precompile workload runs where the rule says" begin
            with = fresh_process(on, dir, "with"; nuts=true)
            @test with.said["PREFERENCE"] == "true"
            @test with.said["WORKLOAD"] == "true"
            # Unset: a checkout builds without, an installed package with; a set preference
            # decides, and a value that is neither `true` nor `false` stops the build.
            @test with.said["RULE"] == "false true true false"
            @test with.said["NOT_A_BOOL"] == "refused"
            # The image with the workload holds the builders: a first method, program,
            # driver and JAX text compiled 18 functions of this package on the day this
            # was written, and 1022 with the image of a checkout.
            @test haskey(with.said, "TEXT")
            @test with.compiled < 100
            as_is = fresh_process(identity, dir, "as_is"; nuts=false)
            checkout, preference = as_is.said["CHECKOUT"] == "true", as_is.said["PREFERENCE"]
            expected = preference == "true" || (preference == "unset" && !checkout)
            @test as_is.said["WORKLOAD"] == string(expected)
        end

        @testset "other packages' methods drop no code of this package's making from the image with the workload" begin
            @test success(pipeline(on(`$JULIA $(joinpath(@__DIR__, "..", "image_invalidation.jl"))`); stdout, stderr))
        end

        @testset "a downstream image reuses the NUTS driver for an unseen model" begin
            build = """
                push!(LOAD_PATH, ARGS[1])
                Base.compilecache(Base.identify_package("RKMSamplerConsumer"))
                import RKMSamplerConsumer
                print(Base.module_build_id(RKMSamplerConsumer))
                """
            image_id = readchomp(on(`$JULIA -e $build $(@__DIR__)`))
            function probe(mode)
                trace = joinpath(dir, mode * ".trace")
                result = joinpath(dir, mode * ".bin")
                run(on(`$JULIA --trace-compile=$trace $(joinpath(@__DIR__, "probe.jl")) $mode $result $image_id`))
                entries = filter(line -> occursin("typeof(RKMSamplerConsumer.step)", line), readlines(trace))
                (; entries, result=open(deserialize, result))
            end
            bound = probe("bound")
            direct = probe("direct")
            @test isequal(bound.result, direct.result)
            @test isempty(bound.entries)
            @test any(line -> occursin("Main.HeldOutGaussian", line), direct.entries)
        end
    end
end
