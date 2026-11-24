# julia --project=test test/fit_diagnostics.jl
using JSON, MCMCDiagnosticTools, Random, Test

@testset "Fit manifest agreement against MCMCDiagnosticTools" begin
    mktempdir() do dir
        rng = Xoshiro(921)
        # Written in Python C-order (chain, draw, quantity). Include serial
        # correlation, a location shift, and a scale change with equal means.
        raw = randn(rng, 4, 1000, 4)
        for c in axes(raw, 3), t in 2:size(raw, 2)
            raw[2, t, c] += 0.85 * raw[2, t-1, c]
        end
        raw[3, :, 1] .+= 2
        raw[4, :, 1] .*= 5
        samples = permutedims(raw, (2, 3, 1))
        # ArviZ estimates autocovariances through the available chain length.
        # Match that convention for a chain still correlated beyond lag 250.
        rank = ess_rhat(samples; kind=:rank, maxlag=size(samples, 1))
        write(joinpath(dir, "trace.bin"), raw)
        open(joinpath(dir, "oracle.json"), "w") do io
            JSON.print(io, (; rhat=rank.rhat, bulk=rank.ess, tail=ess(samples; kind=:tail, maxlag=size(samples, 1))))
        end
        python = get(ENV, "RK_JAX_PYTHON", "kb-jax-python")
        @test success(pipeline(`$python $(joinpath(@__DIR__, "fit_diagnostics.py")) $dir`;
                               stdout, stderr))
    end
end
