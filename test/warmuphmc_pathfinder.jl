# WarmupHMC's own Pathfinder start (its default `init`) on the targets of
# test/warmuphmc_pathfinder.py, with the same statistics, for comparison.
# Usage: julia --project=test test/warmuphmc_pathfinder.jl targets.json
using WarmupHMC, LogDensityProblems, LinearAlgebra, Random, JSON

struct CorrelatedGaussian
    precision::Matrix{Float64}
end
LogDensityProblems.dimension(g::CorrelatedGaussian) = size(g.precision, 1)
LogDensityProblems.capabilities(::Type{CorrelatedGaussian}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(g::CorrelatedGaussian, q) = -dot(q, g.precision * q) / 2
LogDensityProblems.logdensity_and_gradient(g::CorrelatedGaussian, q) = (-dot(q, g.precision * q) / 2, -(g.precision * q))

median(x) = (s = sort(x); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

function pathfinder_reference(path; seeds=1:32)
    map(JSON.parsefile(path)) do target
        cov = Float64.(reduce(hcat, target["cov"]))
        g = CorrelatedGaussian(inv(Symmetric(cov)))
        d = size(cov, 1)
        starts = [WarmupHMC.initialize_mcmc(g, missing; rng=Xoshiro(seed), progress=nothing) for seed in seeds]
        mahalanobis = [dot(s.position, g.precision * s.position) / d for s in starts]
        ratio = reduce(hcat, [log.(diag(s.squared_scale) ./ diag(cov)) for s in starts])
        (; d, rho=target["rho"], mahalanobis_median=median(mahalanobis),
           log_ratio_median=[median(ratio[i, :]) for i in 1:d],
           jax_mahalanobis_median=target["mahalanobis_median"], jax_log_ratio_median=target["log_ratio_median"])
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    for r in pathfinder_reference(only(ARGS))
        println("d=$(r.d) rho=$(r.rho): WarmupHMC start Mahalanobis^2/d median $(round(r.mahalanobis_median; digits=2)) ",
            "(JAX $(round(r.jax_mahalanobis_median; digits=2)))")
        println("   WarmupHMC per coordinate median log ratio: ", round.(r.log_ratio_median; digits=2))
        println("   JAX                                      : ", round.(r.jax_log_ratio_median; digits=2))
    end
end
