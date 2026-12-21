using Test, Distributions, CategoricalArrays
include(joinpath(@__DIR__, "..", "examples", "brm_export.jl"))

# A cell-free target with density q[1] and a deliberately reversed derivative.
struct WrongBRMGradient end
LogDensityProblems.logdensity(::WrongBRMGradient, q) = only(q)
LogDensityProblems.logdensity_and_gradient(p::WrongBRMGradient, q) =
    (LogDensityProblems.logdensity(p, q), [-1.0])
prepare_brm_method(p::WrongBRMGradient; kwargs...) =
    (; kernels=(; indices=Int[]), target=Returns(p), method=nothing, prototype=nothing, rows=nothing)

@testset "BRM export rejects invalid checkpoint settings and wrong gradients" begin
    # At zero the true slope of x^3 is zero and the central difference has
    # magnitude step^2. This exercises both the step and the absolute tolerance.
    cubic(q) = only(q)^3
    settings = brm_checkpoint_settings(step=0.1, atol=0.011, rtol=0)
    slopes = brm_directional_checks(cubic, [0.0], [0.0], settings, 4, nothing)
    @test all(s -> abs(s.numeric) ≈ 0.01 && iszero(s.analytic), slopes)
    @test_throws ErrorException brm_directional_checks(cubic, [0.0], [0.0],
        merge(settings, (; atol=0.009)), 4, nothing)
    # A density with evaluation error: a smooth quadratic plus a ripple of
    # amplitude 1e-7, checked against the gradient of the smooth part. The
    # default step resolves the ripple and refuses; a step of 1e-2 averages it.
    rippled(q) = -sum(abs2, q) / 2 + 1e-7 * sin(1e6 * (q[1] - 3))
    point = [3.0, 2.0]
    @test_throws r"choose `checkpoint=\(; step, atol, rtol\)` from these rows" brm_directional_checks(
        rippled, point, -point, brm_checkpoint_settings(), 4, nothing)
    @test length(brm_directional_checks(rippled, point, -point,
        brm_checkpoint_settings(step=1e-2), 4, nothing)) == 4
    mktempdir() do dir
        attempt(checkpoint) = export_brm_method(dir, WrongBRMGradient(); start=[0.0],
            kind=:warmuphmc, checkpoint)
        for settings in ((; step=0), (; step=NaN), (; atol=-0.1), (; rtol=Inf))
            @test_throws ArgumentError attempt(settings)
        end
        refusal = try
            attempt((; step=1e-2, atol=0.05))
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("along directions 1, 2, 3 and 4 (step=0.01, atol=0.05, rtol=0.0001)", refusal)
        @test occursin(r"direction 1: numeric=-?1\.0\S*, analytic=-?1\.0\n", refusal)
        # The reversed slope is off by two at every reported step: an error in
        # the gradient, not evaluation error of the density.
        @test occursin(r"numeric - analytic at steps 0\.01, 0\.001, 0\.0001, 1\.0e-5, 1\.0e-6, 1\.0e-7:\ndirection 1: (-?2\.0, ){5}-?2\.0\n", refusal)
        @test !isfile(joinpath(dir, "export.json"))
    end
    # No kind is chosen for the caller: the fixed-window centring method is not
    # WarmupHMC's warm-up (todo 06b9old). The refusal comes before any output.
    mktempdir() do dir
        out = joinpath(dir, "export")
        @test_throws r"choose kind = :warmuphmc \(WarmupHMC's warm-up\) or :fixed_dense" export_brm_method(
            out, WrongBRMGradient(); start=[0.0])
        @test_throws r"unknown method kind :fixed. Please choose" export_brm_method(
            out, WrongBRMGradient(); start=[0.0], kind=:fixed)
        @test_throws r"kind=:warmuphmc.*centering=:adapt" export_brm_method(
            out, WrongBRMGradient(); start=[0.0], kind=:centering)
        @test !ispath(out)
        @test_throws r"choose kind" prepare_brm_method(nothing)
    end
end

@testset "BRM native density checkpoint" begin
    data = (; y=[1.0, 1.2, 2.0, 2.2], g=categorical(["a", "a", "b", "b"]))
    model = @brm data begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(1.5, 2)
        sd(:, g) ~ Exponential(1)
        y .~ Normal.(mu, 0.2)
    end
    rk = RKBRMI(model)
    mktempdir() do dir
        exported = export_brm_method(dir, rk; emit=false, kind=:fixed_dense)
        saved = JSON.parsefile(joinpath(dir, "native-check.json"))
        @test saved["check"]["value"] == exported.payload.check.value
        @test Float64.(saved["check"]["gradient"]) == exported.payload.check.gradient
        @test saved["check"]["settings"] == Dict("step"=>1e-5, "atol"=>1e-4, "rtol"=>1e-4)
        @test length(saved["check"]["directions"]) == 4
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
    mktempdir() do dir
        export_brm_method(dir, rk; emit=false, kind=:fixed_dense, checkpoint=(; rtol=2e-4))
        check = JSON.parsefile(joinpath(dir, "native-check.json"))["check"]
        @test check["settings"] == Dict("step"=>1e-5, "atol"=>1e-4, "rtol"=>2e-4)
        @test length(check["directions"]) == 4
    end
    if haskey(ENV, "RKM_BRM_FIT_EXPORT")
        let kind = :fixed_dense
            dir = joinpath(ENV["RKM_BRM_FIT_EXPORT"], string(kind))
            exported = export_brm_method(dir, rk; streaming=true, kind)
            saved = JSON.parsefile(joinpath(dir, "export.json"))
            @test saved["streaming"] && saved["kind"] == string(kind)
            @test any(x -> x["name"] == "metric_changed", saved["state_spec"])
            @test !isfile(joinpath(dir, "centering.py"))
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

@testset "BRM warmuphmc export adapts centring cells on request" begin
    data = (; y=[1.0, 1.2, 2.0, 2.2], g=categorical(["a", "a", "b", "b"]))
    rk = RKBRMI(@brm data begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(1.5, 2)
        sd(:, g) ~ Exponential(1)
        y .~ Normal.(mu, 0.2)
    end)
    for centering in (:adapt, :fixed)
        mktempdir() do dir
            export_brm_method(dir, rk; kind=:warmuphmc, checkpoint=(; step=1e-3),
                warmuphmc=(; centering, n_draws=100, segment_length=32))
            saved = JSON.parsefile(joinpath(dir, "export.json"))
            method = read(joinpath(dir, "method.py"), String)
            @test saved["settings"]["centering"] == String(centering)
            @test saved["check"]["settings"] == Dict("step"=>1e-3, "atol"=>1e-4, "rtol"=>1e-4)
            @test length(saved["check"]["directions"]) == 4
            @test !isempty(saved["indices"])
            @test occursin(centering === :adapt ? r"BETWEEN_WHEN = \d+" : r"BETWEEN_WHEN = None", method)
            @test isfile(joinpath(dir, "centering.py"))
        end
    end
end

@testset "BRM export shares centering family options" begin
    x = collect(range(-1.0, 1.0; length=12))
    data = (; x, y=sin.(x), g=repeat(1:3; inner=4))
    rk = RKBRMI(@brm data begin
        mu ~ 1 + hsgp(x; k=3) + (1 | g)
        y .~ Normal.(mu, 0.2)
    end)
    for hsgp in (true, false)
        mktempdir() do dir
            exported = export_brm_method(dir, rk; emit=false, kind=:fixed_dense, hsgp)
            saved = JSON.parsefile(joinpath(dir, "native-check.json"))
            @test saved["centering_options"]["hsgp"] == hsgp
            @test length(saved["cells"]) == length(exported.kernels.indices) == (hsgp ? 6 : 3)
            @test count(c -> c["family"] == "hsgp", saved["cells"]) == (hsgp ? 3 : 0)
        end
    end
end

@testset "BRM export rebuilds cdar field cells in the wrapper's frame" begin
    # Under `fields = true` a `cdar` walk adapts. The native checkpoint raises
    # unless the kernels rebuilt from BRM's rows reproduce its wrapper's map,
    # so from BRM 0.2.580 both must be in the per-innovation frame.
    x = collect(range(-1.0, 1.0; length=24))
    data = (; y=sin.(2 .* x), g=repeat(1:3; inner=8), step=repeat(1:8, 3),
            C=[1.0 0.4 0.2; 0.4 1.0 0.3; 0.2 0.3 1.0])
    rk = RKBRMI(@brm data begin
        mu ~ 1 + (1 | g) + cdar(step; by=g, cor=C)
        y .~ Normal.(mu, 0.3)
    end)
    mktempdir() do dir
        exported = export_brm_method(dir, rk; emit=false, kind=:fixed_dense, fields=true)
        saved = JSON.parsefile(joinpath(dir, "native-check.json"))
        options = saved["centering_options"]
        @test options["fields"]
        @test get(options, "cdar_coordinates", nothing) ==
            (isempty(brm_row_frame()) ? nothing : "innovations")
        @test any(c -> c["family"] == "cdar", saved["cells"])
        @test length(saved["cells"]) == length(exported.kernels.indices)
    end
end
