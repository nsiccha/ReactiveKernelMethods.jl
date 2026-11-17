using Test, Distributions, CategoricalArrays
include(joinpath(@__DIR__, "..", "examples", "brm_export.jl"))

@testset "BRM native density checkpoint" begin
    data = (; y=[1.0, 1.2, 2.0, 2.2], g=categorical(["a", "a", "b", "b"]))
    model = @brm data begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(1.5, 2)
        sd(:, g) ~ Exponential(1)
        y ~ Normal(mu, 0.2)
    end
    rk = RKBRMI(model)
    mktempdir() do dir
        exported = export_brm_method(dir, rk; emit=false)
        saved = JSON.parsefile(joinpath(dir, "native-check.json"))
        @test saved["check"]["value"] == exported.payload.check.value
        @test Float64.(saved["check"]["gradient"]) == exported.payload.check.gradient
        @test saved["check"]["value"] ≈
            LogDensityProblems.logdensity(exported.problem, Float64.(saved["check"]["model_point"])) +
            saved["check"]["log_jacobian"]
        @test !isfile(joinpath(dir, "export.json"))
        snapshot = read(get(ENV, "KB_PROGRESS_FILE", joinpath(dir, "export.progress")), String)
        @test startswith(snapshot, "treebars snapshot · final")
        @test occursin("✓ BRM centering export", snapshot)
        @test occursin("Native density and gradient", snapshot)
        println("native map/Jacobian/density and four directional gradients passed; value ",
                exported.payload.check.value)
    end
    if haskey(ENV, "RKM_BRM_FIT_EXPORT")
        for kind in (:centering, :fixed_dense)
            dir = joinpath(ENV["RKM_BRM_FIT_EXPORT"], string(kind))
            exported = export_brm_method(dir, rk; streaming=true, kind)
            saved = JSON.parsefile(joinpath(dir, "export.json"))
            @test saved["streaming"] && saved["kind"] == string(kind)
            @test occursin("trace_count", read(joinpath(dir, "method.py"), String))
            @test saved["dtype"] == "float64" && isempty(saved["values"])
            # The same model in the consumer's precision, with a named value
            # for predictions; the native checkpoint above stays Float64.
            dir = joinpath(ENV["RKM_BRM_FIT_EXPORT"], "$(kind)-Float32")
            exported = export_brm_method(dir, rk; streaming=true, kind, float_type=Float32, values=(:mu,))
            saved = JSON.parsefile(joinpath(dir, "export.json"))
            @test saved["dtype"] == "float32" && saved["values"] == ["mu"]
            @test saved["check"]["value"] == exported.payload.check.value
            @test occursin("trace_count", read(joinpath(dir, "method.py"), String))
        end
    end
end
