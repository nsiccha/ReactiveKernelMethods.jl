using ReactiveKernelMethods, Test

# ReactiveKernels writes C++ in a package of its own, ReactiveKernelsCpp, which this
# package's module does not load (`src/back_ends.jl`): a change to that printer leaves
# this package's image as it is. Four things follow, and a fresh process asks them,
# because a session that ran other tests has the printer loaded.
#
# 1. After `using ReactiveKernelMethods` alone ReactiveKernelsCpp is not among the
#    loaded packages, and nothing answers for C++.
# 2. Each function that writes C++ stops there before any work, with an error that
#    names the function that was called and the package to load. Every call below hands
#    over something that the function's work refuses, except the two on the variates,
#    which take a name alone. So an error of the work would show that it had begun.
# 3. Loading the printer afterwards drops no compiled function of this package.
# 4. The same calls then reach the work, and the two on the variates give their text.
const _CPP_REQUESTS = ("cpp_source", "cpp_header", "nuts_cpp_source", "nuts_cpp_header", "nuts_segment_cpp_source",
    "nuts_segment_cpp_header", "nuts_step_size_search_cpp_source", "nuts_step_size_search_cpp_header",
    "nuts_variates_cpp_source", "nuts_variates_cpp_header", "wasm_sources")

const _CPP_PROBE = raw"""
using ReactiveKernelMethods
const RKM = ReactiveKernelMethods
const Emission = RKM.ReactiveKernels.Emission
const MI = Core.MethodInstance
loaded() = any(id -> id.name == "ReactiveKernelsCpp", keys(Base.loaded_modules))
println("ALONE\t", loaded(), "\t", Emission.has_target(:cpp))
RKM.@kernel point(x) = begin
    energy = x * x
end
RKM.@kernel halve!(s) = begin
    s.x = s.x / 2
end
const SAMPLER = compile_state_transition(point, halve!, (; x=1.0); outputs=(:x,))
const PROGRAM, METHOD = SAMPLER.program, SAMPLER.method
const DIRECTORY = joinpath(mktempdir(), "module")
# A method that is no NUTS method, a program without prototypes, an output that the
# transition does not have, and a module without entries.
calls = Any[
    "cpp_source" => () -> cpp_source(PROGRAM, (;)),
    "cpp_header" => () -> cpp_header(PROGRAM, (;)),
    "cpp_source" => () -> cpp_source(SAMPLER; outputs=(:absent,)),
    "cpp_header" => () -> cpp_header(SAMPLER; outputs=(:absent,)),
    "nuts_cpp_source" => () -> nuts_cpp_source(METHOD),
    "nuts_cpp_header" => () -> nuts_cpp_header(METHOD),
    "nuts_segment_cpp_source" => () -> nuts_segment_cpp_source(METHOD),
    "nuts_segment_cpp_header" => () -> nuts_segment_cpp_header(METHOD),
    "nuts_step_size_search_cpp_source" => () -> nuts_step_size_search_cpp_source(METHOD),
    "nuts_step_size_search_cpp_header" => () -> nuts_step_size_search_cpp_header(METHOD),
    "nuts_variates_cpp_source" => () -> nuts_variates_cpp_source(; name=:probe_variates),
    "nuts_variates_cpp_header" => () -> nuts_variates_cpp_header(; name=:probe_variates),
    "wasm_sources" => () -> wasm_sources(DIRECTORY, []),
]
function ask(phase)
    for (name, call) in calls
        said = try
            text = Base.invokelatest(call)
            string("text\t", text isa String && occursin("probe_variates", text))
        catch error
            message = replace(first(sprint(showerror, error), 400), r"\s+" => " ")
            string(error isa Emission.MissingTargetError ? "missing" : "work", "\t", message)
        end
        println(phase, "\t", name, "\t", said)
    end
end
ask("WITHOUT")
println("DIRECTORY\t", ispath(DIRECTORY))
# This package's functions in the compiler's record of what `f()` dropped.
function dropped(f)
    record = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
    try
        f()
    finally
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
    end
    unique!(MI[x for x in record if x isa MI && x.def isa Method && Base.moduleroot(x.def.module) === RKM])
end
if VERSION < v"1.11-"
    # Positive control: the record names a function of this package that a new method drops.
    struct GuardValue end
    guard_predicate(x::Int) = x > 0
    Core.eval(RKM, :(_back_end_probe_control(f, values::Vector{Any}) = f(values[1])))
    Base.invokelatest(RKM._back_end_probe_control, guard_predicate, Any[1, 2])
    println("CONTROL\t", length(dropped(() -> Core.eval(Main, :(guard_predicate(::GuardValue) = false)))))
    lost = dropped(() -> Core.eval(Main, :(using ReactiveKernelsCpp)))
    println("LOST\t", length(lost))
    foreach(mi -> println("PLACE\t", mi.def.name, " (", basename(string(mi.def.file)), ":", mi.def.line, ")"), lost)
else
    @eval Main using ReactiveKernelsCpp
end
println("LOADED\t", loaded(), "\t", Emission.has_target(:cpp))
ask("WITH")
"""

function cpp_probe()
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $_CPP_PROBE`
    lines = [split(line, '\t') for line in eachline(pipeline(command; stderr))]
    said(word) = [String.(fields[2:end]) for fields in lines if fields[1] == word]
    (; alone=said("ALONE"), without=said("WITHOUT"), directory=said("DIRECTORY"), control=said("CONTROL"),
        lost=said("LOST"), places=said("PLACE"), loaded=said("LOADED"), with=said("WITH"))
end

@testset "C++ is written once ReactiveKernelsCpp is loaded, and refused by name before that" begin
    probe = cpp_probe()
    foreach(row -> println("=== WITHOUT ", join(row, " | ")), probe.without)
    foreach(row -> println("=== WITH ", join(row, " | ")), probe.with)
    foreach(row -> println("=== DROPPED ", only(row)), probe.places)
    @test probe.alone == [["false", "false"]]
    # All eleven are asked, and each is refused under its own name. A new exported function
    # that writes C++ belongs in the list.
    @test Set(string(n) for n in names(ReactiveKernelMethods) if occursin(r"cpp|wasm", string(n))) == Set(_CPP_REQUESTS)
    @test Set(first.(probe.without)) == Set(_CPP_REQUESTS)
    @testset "$name without the printer" for (name, kind, message) in probe.without
        @test kind == "missing"
        @test occursin("`$name` needs the back end for C++", message)
        @test occursin("`using ReactiveKernelsCpp`", message)
    end
    @test probe.directory == [["false"]]
    @test probe.loaded == [["true", "true"]]
    @test first.(probe.with) == first.(probe.without)
    @testset "$name with the printer" for (name, kind, said) in probe.with
        if startswith(name, "nuts_variates")
            @test (kind, said) == ("text", "true")
        else
            @test kind == "work"
        end
    end
    if VERSION < v"1.11-"
        @test parse(Int, only(only(probe.control))) > 0
        @test probe.lost == [["0"]]
    else
        # Julia 1.11 and later keep the compiler's record in another form.
        @test_skip VERSION < v"1.11-"
    end
end
