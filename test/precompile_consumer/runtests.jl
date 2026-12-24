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
println("KEPT_LISTS\t", length(RKM._NUTS_ENTRIES))
println("CHECKOUT\t", ispath(joinpath(pkgdir(RKM), ".git")))
println("PREFERENCE\t", something(RKM._nuts_preference(), "unset"))
println("RULE\t", join((RKM._precompile_nuts(nothing, true), RKM._precompile_nuts(nothing, false),
    RKM._precompile_nuts(true, true), RKM._precompile_nuts(false, false)), ' '))
println("NOT_A_BOOL\t", try RKM._precompile_nuts("true", false) catch e; e isa ArgumentError ? "refused" : "other error" end)
"""

# A first NUTS: its method, program, driver and JAX text. The call is the documented one,
# that of examples/samplers/nuts.jl (no control, every output of `nuts_outputs`, the
# keywords in its order), under the other stopping rule and with the sizes of a user's
# model where the workload has 3 coordinates and a depth of 3.
const FIRST_NUTS = raw"""
target = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)),
    jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
method = RKM.reactive_nuts_method(; value_and_gradient=target, rule=:dynamichmc)
q = collect(range(-0.4, 0.3; length=50))
prototypes = RKM.reactive_nuts_prototypes(method; position=q, logdensity=-sum(abs2, q) / 2,
    gradient=-q, inverse_mass=ones(50), step_size=0.25, max_depth=10,
    key=UInt64(5), control=())
inputs, outputs = RKM.nuts_inputs(method), RKM.nuts_outputs(method)
program = RKM.resolve_method(method; valid=inputs, outputs)
RKM.prepare_julia(program, prototypes; gradient=:eval)
println("TEXT\t", length(RKM.jax_nuts_source(RKM.reactive_nuts_method(; value_and_gradient=target, rule=:blackjax))))
"""

# A first transition after `FIRST_NUTS`, for three targets no image has seen: one handed
# to `transition!` as the handle of `bind_julia_oracle`, one as the function itself, which
# `transition!` binds, and one that asks for a transition of its own.
const FIRST_TRANSITION = raw"""
bound_target!(g, q, control) = (g .= .-q; -sum(abs2, q) / 2)
direct_target!(g, q, control) = (g .= .-q; -sum(abs2, q) / 2)
own_target!(g, q, control) = (g .= .-q; -sum(abs2, q) / 2)
workspace = RKM.prepare_julia(program, prototypes; gradient=:eval)
arguments = Tuple(NamedTuple{inputs}(prototypes))
destinations() = map(n -> prototypes[n] isa AbstractArray ? similar(prototypes[n]) : nothing, outputs)
bound = NamedTuple{outputs}(RKM.transition!(workspace, destinations(), RKM.bind_julia_oracle(workspace, bound_target!); inputs=arguments))
direct = NamedTuple{outputs}(RKM.transition!(workspace, destinations(), direct_target!; inputs=arguments))
println("BOUND\t", bound.n_states, ' ', bound.position)
println("DIRECT\t", direct.n_states, ' ', direct.position)
RKM.transition!(workspace, destinations(), RKM.specialize_julia_oracle(own_target!); inputs=arguments)
"""

# The shipped example as it stands, and then what the image says of itself.
const EXAMPLE = joinpath(dirname(dirname(@__DIR__)), "examples", "samplers", "nuts.jl")
const SHIPPED_EXAMPLE = raw"""
include(ARGS[1])
println("WORKLOAD\t", ReactiveKernelMethods._NUTS_WORKLOAD[])
println("STATES\t", result.n_states, ' ', calls[])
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
            # The workload asks five lists of inputs, and each is kept with the
            # schedule it was read off (`nuts_inputs`). A kept list is found again by
            # the vectors of its method, which no method of a session can be, so the
            # workload empties the table where it ends: right after loading, before
            # the first call, the image holds none.
            @test with.said["KEPT_LISTS"] == "0"
            as_is = fresh_process(identity, dir, "as_is"; nuts=false)
            checkout, preference = as_is.said["CHECKOUT"] == "true", as_is.said["PREFERENCE"]
            expected = preference == "true" || (preference == "unset" && !checkout)
            @test as_is.said["WORKLOAD"] == string(expected)
        end

        @testset "the image with the workload holds the transition that a bound target runs" begin
            trace = joinpath(dir, "transition.trace")
            said = Dict{String,String}()
            for line in eachline(on(`$JULIA --trace-compile=$trace -e $(IMAGE_SAYS * FIRST_NUTS * FIRST_TRANSITION)`))
                fields = split(line, '\t')
                length(fields) == 2 && (said[fields[1]] = fields[2])
            end
            entries = filter(line -> occursin("typeof(ReactiveKernelMethods.transition!)", line), readlines(trace))
            println("=== IMAGE transition workload=", get(said, "WORKLOAD", "?"), " transitions_compiled=", length(entries))
            foreach(line -> println("    ", first(line, 400)), entries)
            @test get(said, "WORKLOAD", "") == "true"
            # Both targets are the same density from the same inputs: the same tree and position.
            @test haskey(said, "BOUND") && get(said, "BOUND", 1) == get(said, "DIRECT", 2)
            @test !startswith(get(said, "BOUND", "0 "), "0 ")
            # The workload ran its transition through a handle, and the handle is of one type
            # for every target. So a workspace of the workload's types compiles no transition
            # for a new target that is bound, whatever its sizes: 50 coordinates and a depth
            # of 10 here. Handed the function itself, `transition!` binds it and runs the same
            # transition: up to 0.1.95 the trace named a transition compiled for that function,
            # and now no signature of `transition!` that Julia compiles here names it. (How
            # many it compiles at all is printed above and not held: the workload makes this
            # call too, so the image should hold its entry, which no run has shown yet.)
            @test !any(line -> occursin("_BoundJuliaOracle", line), entries)
            @test !any(line -> occursin("direct_target!", line), entries)
            # The two lines above, and the example's empty list below, say something only
            # where the trace does name a transition that is compiled here. This one is.
            @test any(line -> occursin("own_target!", line), entries)
        end

        @testset "the shipped NUTS example compiles no transition where the image has the workload" begin
            # The file a user copies, run as it stands at the top level of a fresh process.
            # It hands its target over as it is, and the workload makes that call, so the
            # trace names no `transition!` at all: the image holds the one the example runs.
            trace = joinpath(dir, "example.trace")
            said = Dict{String,String}()
            for line in eachline(on(`$JULIA --trace-compile=$trace -e $SHIPPED_EXAMPLE $EXAMPLE`))
                fields = split(line, '\t')
                length(fields) == 2 && (said[fields[1]] = fields[2])
            end
            entries = filter(line -> occursin("typeof(ReactiveKernelMethods.transition!)", line), readlines(trace))
            println("=== IMAGE example workload=", get(said, "WORKLOAD", "?"), " states_and_calls=", get(said, "STATES", "?"),
                " transitions_compiled=", length(entries))
            foreach(line -> println("    ", first(line, 400)), entries)
            @test get(said, "WORKLOAD", "") == "true"
            # It ran to its end and built a tree: the states of the tree, and the target's calls.
            @test haskey(said, "STATES") && !startswith(said["STATES"], "0 ")
            @test isempty(entries)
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
