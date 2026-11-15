using Test, Random, JSON
include(joinpath(@__DIR__, "..", "examples", "brm_diagnostics.jl"))

@testset "Python draw layout and diagnostics" begin
    mktempdir() do directory
        # C-order (draw, chain, coordinate): coordinate varies fastest.
        raw = randn(Xoshiro(320), 2, 4, 200)
        for chain in 1:4
            raw[2, chain, :] .+= 5chain
        end
        write(joinpath(directory, "draws-0.f64"), raw)
        open(joinpath(directory, "runs.json"), "w") do io
            JSON.print(io, [(; seed=0, shape=[200, 4, 2],
                warmup_divergences=[0, 1, 0, 0], sampling_divergences=[1, 0, 2, 0],
                provenance=(; fixture="synthetic layout check"))])
        end
        diagnose_brm_runs(directory)
        report = only(JSON.parsefile(joinpath(directory, "diagnostics.json")))
        @test report["rhat"][1] < 1.05
        @test report["rhat"][2] > 1.1
        @test report["shape"] == [200, 4, 2]
        @test report["sampling_divergent_fraction"] == 3 / 800
    end
end
