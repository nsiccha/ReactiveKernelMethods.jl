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
        @test report["all_full_chains"] === nothing
    end
    # A quorum run: three admitted chains in the draw file, one left out apart.
    mktempdir() do directory
        raw = randn(Xoshiro(321), 2, 4, 200)
        raw[2, 4, :] .+= 20
        write(joinpath(directory, "draws-1.f64"), raw[:, 1:3, :])
        write(joinpath(directory, "left-out-draws-1.f64"), raw[:, 4:4, :])
        chains = [(; status="admitted", retained_draws=200) for _ in 1:3]
        open(joinpath(directory, "runs.json"), "w") do io
            JSON.print(io, [(; seed=1, shape=[200, 3, 2], left_out_shape=[200, 1, 2],
                admitted_chains=[1, 2, 4], left_out_chains=[3],
                chains=[chains[1], chains[2], (; status="stuck_low_mass", retained_draws=200), chains[3]],
                warmup_divergences=[0, 1, 9, 0], sampling_divergences=[1, 0, 50, 2],
                provenance=(; fixture="synthetic quorum layout check"))])
        end
        report = only(diagnose_brm_runs(directory))
        @test report.max_rhat < 1.05
        @test report.sampling_divergences == [1, 0, 2]
        @test report.all_full_chains.chains == 4
        @test report.all_full_chains.left_out == [3]
        @test report.all_full_chains.max_rhat > 1.1
    end
end
