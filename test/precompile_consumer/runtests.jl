# Run with julia --startup-file=no --project=<resolved RKM environment> test/precompile_consumer/runtests.jl
using Serialization: deserialize
using Test

@testset "a downstream image reuses the NUTS driver for an unseen model" begin
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project()))`
    build = """
        push!(LOAD_PATH, ARGS[1])
        Base.compilecache(Base.identify_package("RKMSamplerConsumer"))
        import RKMSamplerConsumer
        print(Base.module_build_id(RKMSamplerConsumer))
        """
    image_id = readchomp(`$julia -e $build $(@__DIR__)`)
    mktempdir() do dir
        function probe(mode)
            trace = joinpath(dir, mode * ".trace")
            result = joinpath(dir, mode * ".bin")
            run(`$julia --trace-compile=$trace $(joinpath(@__DIR__, "probe.jl")) $mode $result $image_id`)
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
