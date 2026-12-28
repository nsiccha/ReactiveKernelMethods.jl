using Test, Distributions, CategoricalArrays, JSON, Random
import TOML
# `export_brm_method` is a function of the package. Its methods are in an
# extension that Julia loads once these five packages are loaded.
using BayesianRegressionModels, ReactiveKernelsPPL, WarmupHMC, Enzyme, LogDensityProblems
using ReactiveKernelMethods
# The draws of an export held in distribution: references and statistics.
include(joinpath(@__DIR__, "brm_draws.jl"))

# The extension. `export_brm_method` is the one name of it that a caller
# writes. The sets below that check a part of the export take the part from
# this module.
const BRMExport = Base.get_extension(ReactiveKernelMethods, :ReactiveKernelMethodsBRMExportExt)
# What the extension defines besides the methods of `export_brm_method`.
const BRM_EXPORT_PARTS = (:json_rows, :brm_states, :brm_cells, :brm_method_kind, :prepare_brm_method,
    :brm_restore_phi!, :brm_target, :prepare_brm_warmuphmc, :brm_checkpoint_settings,
    :BRM_CHECKPOINT_REPORT_STEPS, :brm_directional_checks, :brm_directional_failure,
    :brm_warmuphmc_checkpoint, :brm_native_checkpoint, :brm_map_check, :export_brm_method_body)

@testset "export_brm_method is the package's function and one extension holds its code" begin
    @test BRMExport isa Module
    @test Base.isexported(ReactiveKernelMethods, :export_brm_method)
    @test parentmodule(export_brm_method) === ReactiveKernelMethods
    # The docstring stands in the package, so it is there before the five
    # packages are loaded.
    @test haskey(Base.Docs.meta(ReactiveKernelMethods),
        Base.Docs.Binding(ReactiveKernelMethods, :export_brm_method))
    @test !isempty(methods(export_brm_method))
    @test all(m -> parentmodule(m) === BRMExport, methods(export_brm_method))
    # The parts are the extension's own. Neither the package nor the module
    # that runs this file has them.
    @test all(name -> isdefined(BRMExport, name), BRM_EXPORT_PARTS)
    @test !any(name -> isdefined(ReactiveKernelMethods, name), BRM_EXPORT_PARTS)
    @test !any(name -> isdefined(@__MODULE__, name), BRM_EXPORT_PARTS)
    # `examples/brm_export.jl` held the code before. A script that includes it
    # still gets the function, and the packages its `using` lines named: the
    # file loads them and defines nothing.
    script = Module(:Script)
    before = names(script; all=true)
    Base.include(script, joinpath(pkgdir(ReactiveKernelMethods), "examples", "brm_export.jl"))
    @test names(script; all=true) == before
    @test script.export_brm_method === export_brm_method
    @test all(name -> isdefined(script, name), (:RKBRMI, :coordinate_names, :ReactiveKernels,
        :warmuphmc_method, :WarmupHMC, :LogDensityProblems, :Xoshiro, :Enzyme, :AutoEnzyme, :JSON,
        :with_progress, :snapshot_progress))
end

@testset "a call without the extension says which packages to load" begin
    rkm = ReactiveKernelMethods
    # What Julia appends to the `MethodError`, for a session in which `loaded`
    # says which packages are there and the extension is not.
    hint(raised; loaded, extension_loaded=Returns(false), packages=rkm._PACKAGE_EXTENSION_PACKAGES) = sprint() do io
        rkm._package_extension_error_hint(io, raised, (), (); loaded, extension_loaded, packages)
    end
    plain = MethodError(export_brm_method, ("dir", nothing))
    # A call with keywords raises the error in this form on Julia 1.10.
    keywords = MethodError(Core.kwcall, ((; kind=:warmuphmc), export_brm_method, "dir", nothing))
    defined = "\n`export_brm_method` is defined once BayesianRegressionModels, ReactiveKernelsPPL, " *
        "WarmupHMC, Enzyme and LogDensityProblems are loaded. "
    nothing_loaded = defined * "None of them is loaded here. Add `using BayesianRegressionModels, " *
        "ReactiveKernelsPPL, WarmupHMC, Enzyme`, which loads LogDensityProblems too."
    @test hint(plain; loaded=Returns(false)) == hint(keywords; loaded=Returns(false)) == nothing_loaded
    # A caller who holds a model of BRM has three of the five loaded.
    @test hint(keywords; loaded=id -> !(id.name in ("WarmupHMC", "Enzyme"))) ==
        defined * "Not loaded here: WarmupHMC and Enzyme. Add `using WarmupHMC, Enzyme`."
    @test hint(plain; loaded=id -> id.name != "Enzyme") ==
        defined * "Not loaded here: Enzyme. Add `using Enzyme`."
    # The advice leaves LogDensityProblems out only beside a package that
    # loads it, and each package that is said to load it depends on it.
    @test hint(plain; loaded=id -> !(id.name in ("Enzyme", "LogDensityProblems"))) ==
        defined * "Not loaded here: Enzyme and LogDensityProblems. Add `using Enzyme, LogDensityProblems`."
    loading = Dict("BayesianRegressionModels" => BayesianRegressionModels, "WarmupHMC" => WarmupHMC)
    for (name, others) in rkm._PACKAGE_EXTENSION_LOADED_BY, other in others
        depends = TOML.parsefile(joinpath(pkgdir(loading[other]), "Project.toml"))["deps"]
        @test (other, name, haskey(depends, name)) == (other, name, true)
    end
    # All five are loaded and the extension is not: its loading failed.
    failed = hint(plain; loaded=Returns(true))
    @test startswith(failed, defined * "All of them are loaded here, and the extension " *
        "`ReactiveKernelMethodsBRMExportExt` that holds the methods is not.")
    @test occursin("Base.retry_load_extensions()", failed)
    # The other function whose methods an extension holds says the same.
    @test hint(MethodError(brm_centering_kernels, (nothing,)); loaded=Returns(false)) ==
        "\n`brm_centering_kernels` is defined once BayesianRegressionModels is loaded. " *
        "It is not loaded here. Add `using BayesianRegressionModels`."
    # Julia has no public function that says whether a package is loaded.
    # Where the one the package asks has no answer, for all packages or for
    # one, the sentence still names what to load and leaves out which is
    # missing.
    unknown = defined * "Add `using` for each of them that is not loaded yet; " *
        "loading the others loads LogDensityProblems too."
    @test hint(plain; loaded=Returns(nothing)) == unknown
    @test hint(keywords; loaded=id -> id.name == "Enzyme" ? nothing : true) == unknown
    @test hint(MethodError(brm_centering_kernels, (nothing,)); loaded=Returns(nothing)) ==
        "\n`brm_centering_kernels` is defined once BayesianRegressionModels is loaded. " *
        "Add `using BayesianRegressionModels` if it is not loaded yet."
    # On the Julia of this run it has an answer: yes for a package that is
    # loaded, no for one that is not.
    @test rkm._package_loaded(Base.PkgId(rkm)) === true
    @test rkm._package_loaded(Base.PkgId(Base.UUID("00000000-0000-0000-0000-000000000000"), "NoSuchPackage")) === false
    # A package that was compiled without its `Project.toml` beside it has an
    # empty table. The sentence then names the extension.
    @test hint(plain; loaded=Returns(false), packages=Dict{Symbol,Vector{Base.PkgId}}()) ==
        "\n`export_brm_method` is defined once the extension `ReactiveKernelMethodsBRMExportExt` is loaded. " *
        "Julia loads it when the packages that `Project.toml` of ReactiveKernelMethods names for it are loaded."
    # The packages are the ones `Project.toml` names for the extension, with
    # the identifiers it gives them.
    asked = Base.PkgId[]
    hint(plain; loaded=id -> (push!(asked, id); false))
    project = TOML.parsefile(joinpath(pkgdir(rkm), "Project.toml"))
    @test [id.name for id in asked] == project["extensions"]["ReactiveKernelMethodsBRMExportExt"]
    @test all(id -> string(id.uuid) == project["weakdeps"][id.name], asked)
    # Every function in the table has its extension in `Project.toml`, and
    # the package itself gives it no method.
    @test all(((f, extension),) -> haskey(project["extensions"], String(extension)) &&
        !any(m -> parentmodule(m) === rkm, methods(f)), rkm._PACKAGE_EXTENSION_FUNCTIONS)
    # In this session the extensions are loaded. A call that no method takes
    # then gets Julia's own words, and so does every other function.
    silent(raised) = sprint(io -> rkm._package_extension_error_hint(io, raised, (), ()))
    @test silent(plain) == silent(keywords) == silent(MethodError(brm_centering_kernels, ())) == ""
    @test hint(MethodError(centering_kernels, ()); loaded=Returns(false)) == ""
    # `streaming` was a keyword that nothing read. A call that passes it is
    # refused as a call of this function that no method takes, before anything
    # is written. The start is given, so no default is computed first.
    mktempdir() do dir
        out = joinpath(dir, "export")
        refused = try
            export_brm_method(out, nothing; start=[0.0], kind=:fixed_dense, streaming=true)
        catch raised
            raised
        end
        @test refused isa MethodError
        @test any(x -> x === export_brm_method, (refused.f, refused.args...))
        @test !ispath(out)
    end
    # A session that has loaded the package alone: the function is there
    # without a method, and the error of a call carries the sentence. None of
    # the five is loaded with the package.
    script = """
        using ReactiveKernelMethods
        println("methods: ", length(methods(export_brm_method)))
        try
            export_brm_method("dir", nothing; kind = :warmuphmc)
        catch raised
            showerror(stdout, raised)
        end
        """
    shown = read(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`, String)
    @test occursin(r"^methods: 0\nMethodError: no method matching (ReactiveKernelMethods\.)?export_brm_method\(", shown)
    @test occursin(nothing_loaded, shown)
end

# A cell-free target with density q[1] and a deliberately reversed derivative.
struct WrongBRMGradient end
LogDensityProblems.logdensity(::WrongBRMGradient, q) = only(q)
LogDensityProblems.logdensity_and_gradient(p::WrongBRMGradient, q) =
    (LogDensityProblems.logdensity(p, q), [-1.0])
BRMExport.prepare_brm_method(p::WrongBRMGradient; kwargs...) =
    (; kernels=(; indices=Int[]), target=Returns(p), method=nothing, prototype=nothing, rows=nothing)

@testset "BRM export rejects invalid checkpoint settings and wrong gradients" begin
    (; brm_checkpoint_settings, brm_directional_checks) = BRMExport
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
    # WarmupHMC's warm-up. The refusal comes before any output.
    mktempdir() do dir
        out = joinpath(dir, "export")
        @test_throws r"choose kind = :warmuphmc \(WarmupHMC's warm-up\) or :fixed_dense" export_brm_method(
            out, WrongBRMGradient(); start=[0.0])
        @test_throws r"unknown method kind :fixed. Please choose" export_brm_method(
            out, WrongBRMGradient(); start=[0.0], kind=:fixed)
        @test_throws r"kind=:warmuphmc.*centering=:adapt" export_brm_method(
            out, WrongBRMGradient(); start=[0.0], kind=:centering)
        @test !ispath(out)
        @test_throws r"choose kind" BRMExport.prepare_brm_method(nothing)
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
        @test exported.rows.fixed.kind === :block_means
        @test saved["centering_options"]["block_means"]
        @test count(c -> c["level"] == "mean", saved["cells"]) == 1
        @test saved["check"]["map_max_error"] < 1e-11
        @test saved["check"]["jacobian_error"] < 1e-11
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
        exported = export_brm_method(dir, rk; emit=false, kind=:fixed_dense,
            block_means=false, checkpoint=(; rtol=2e-4))
        saved = JSON.parsefile(joinpath(dir, "native-check.json"))
        @test isnothing(exported.rows.fixed)
        @test !saved["centering_options"]["block_means"]
        check = saved["check"]
        @test check["settings"] == Dict("step"=>1e-5, "atol"=>1e-4, "rtol"=>2e-4)
        @test length(check["directions"]) == 4
    end
    mktempdir() do dir
        # Even at zero controls the split moves a nonzero model start.
        start = 0.1 .* collect(1:length(coordinate_names(rk.model.layout)))
        out = export_brm_method(dir, rk; start, emit=false, kind=:warmuphmc,
            warmuphmc=(; centering=:adapt))
        check = out.payload.check
        @test out.payload.centering_options.block_means
        @test all(iszero, check.control)
        @test !isapprox(check.point, start)
        @test invoke_kernel(out.native_kernels.to_model, check.point, check.control) ≈ start
        @test check.map_max_error < 1e-11
    end
    if haskey(ENV, "RKM_BRM_FIT_EXPORT")
        let kind = :fixed_dense
            dir = joinpath(ENV["RKM_BRM_FIT_EXPORT"], string(kind))
            exported = export_brm_method(dir, rk; kind)
            saved = JSON.parsefile(joinpath(dir, "export.json"))
            @test saved["streaming"] && saved["kind"] == string(kind)
            @test any(x -> x["name"] == "metric_changed", saved["state_spec"])
            @test !isfile(joinpath(dir, "centering.py"))
            @test occursin("trace_count", read(joinpath(dir, "method.py"), String))
            @test saved["dtype"] == "float64" && isempty(saved["values"])
            # The same model in the consumer's precision, with a named value
            # for predictions; the native checkpoint above stays Float64.
            dir = joinpath(ENV["RKM_BRM_FIT_EXPORT"], "$(kind)-Float32")
            exported = export_brm_method(dir, rk; kind, float_type=Float32, values=(:mu,))
            saved = JSON.parsefile(joinpath(dir, "export.json"))
            @test saved["dtype"] == "float32" && saved["values"] == ["mu"]
            @test saved["check"]["value"] == exported.payload.check.value
            @test occursin("trace_count", read(joinpath(dir, "method.py"), String))
        end
    end
end

@testset "BRM fixed-dense export takes a model without centring cells" begin
    # A regression without group-level terms has no centring cells. The dense
    # method samples the model's own coordinates, so the export builds no
    # centring kernels, and its checkpoint has no control and no map: it checks
    # the density and gradient in the model's own coordinates. Everything that
    # reads the cells runs before emission, so no module is emitted here.
    data = (; y=[1.0, 1.2, 2.0, 2.2], x=[-1.0, -0.5, 0.5, 1.0])
    rk = RKBRMI(@brm data begin
        mu ~ 1 + x
        y .~ Normal.(mu, 0.2)
    end)
    mktempdir() do dir
        exported = export_brm_method(dir, rk; emit=false, kind=:fixed_dense)
        @test isempty(exported.rows.cells)
        @test isnothing(exported.native_kernels) && isempty(exported.kernels.indices)
        saved = JSON.parsefile(joinpath(dir, "native-check.json"))
        @test saved["kind"] == "fixed_dense"
        @test isempty(saved["indices"]) && isempty(saved["cells"])
        check = saved["check"]
        @test isempty(check["control"]) && check["point"] == check["model_point"]
        @test !haskey(check, "log_jacobian") && !haskey(check, "map_max_error")
        @test check["value"] ≈
            LogDensityProblems.logdensity(exported.problem, Float64.(check["model_point"]))
        @test length(check["gradient"]) == length(saved["names"]) == length(saved["start"])
        @test length(check["directions"]) == 4
    end
end

@testset "BRM fixed-dense export emits a model without centring cells" begin
    # The statement of the set above with another predictor, emitted. The
    # method is built without the cells, and the emission takes the method,
    # the model and its bound data, so the bundle is the three files of a
    # dense export: no centring module.
    # `export.json` carries the native checkpoint, and the emitted model gives
    # that checkpoint's density and gradient when Python loads the bundle as a
    # fit does (test/brm_export.py, which states the tolerances).
    #
    # The same script then runs one round of the emitted method, started as a
    # fit starts a lane, and writes the states that the round left: the chain's
    # point, both ends of its tree and its proposal, each with the log density
    # and gradient that the emitted method carries for it. The native target
    # is held to each of them here. This does not hold that compiled Julia
    # makes the same transition: an export draws with the host's generator, so
    # the two targets have no draws in common. The dense transition is held
    # between the interpreter, compiled Julia and JAX in test/warmup_draws.jl,
    # for the same method with its draws as kernels of the package.
    #
    # Last, the script of test/brm_draws.py fits the export, and its draws are
    # held in distribution to the model's posterior, as test/brm_draws.jl says.
    # That posterior is Gaussian: the model gives both coefficients the prior
    # Normal(0, 1), and its intercept is the coefficient of a column of ones,
    # so it is `mu` at `x = 0` and not at the mean of `x`. The constant gap to
    # the native target holds both. The predictor does not sum to zero, so the
    # posterior has a correlation of -0.78 between the two coefficients, and
    # the entries of the dense metric off its diagonal have work. The fit is
    # 4 chains of 4000 draws from one fixed seed. Its first run (a hosted
    # runner, 25 December 2026) had a predictor that summed to zero, and so a
    # posterior without correlation. It printed an effective sample size of
    # 15,000 and 15,900 for the two means, of 7,500 and 7,700 for the squares
    # and of 8,400 for the product. At these the case catches, nine times in
    # ten, a mean off by 0.05 posterior standard deviations, a variance 10 %
    # too small or 10.5 % too large, and a correlation of 0.07 between the two
    # whitened coordinates. The numbers of the correlated posterior are set
    # from the first run that has it. There the second whitened coordinate is
    # the slope given the intercept, so a mean off by some part of a standard
    # deviation is counted in the slope's standard deviation given the
    # intercept, which is 0.63 of its own.
    data = (; y=[1.0, 1.2, 2.0, 2.2], x=[0.0, 0.5, 1.5, 2.0])
    rk = RKBRMI(@brm data begin
        mu ~ 1 + x
        y .~ Normal.(mu, 0.2)
    end)
    mktempdir() do dir
        exported = export_brm_method(dir, rk; kind=:fixed_dense)
        saved = JSON.parsefile(joinpath(dir, "export.json"))
        @test saved["kind"] == "fixed_dense" && saved["dtype"] == "float64"
        @test isempty(saved["indices"]) && isempty(saved["cells"]) && isempty(saved["values"])
        @test isnothing(exported.native_kernels) && isempty(exported.kernels.indices)
        @test saved["check"] == JSON.parsefile(joinpath(dir, "native-check.json"))["check"]
        @test isempty(saved["check"]["control"])
        @test length(saved["names"]) == length(saved["start"]) == length(saved["check"]["gradient"])
        @test any(x -> x["name"] == "metric_changed", saved["state_spec"])
        @test haskey(saved, "inputs")
        @test isfile(joinpath(dir, "model.py")) && !isfile(joinpath(dir, "centering.py"))
        # The Python loader asks a dense method for its shared tuning.
        method = read(joinpath(dir, "method.py"), String)
        @test occursin(r"SYNC_WHEN = \d+", method) && occursin("BETWEEN_WHEN = None", method)
        reference = linear_reference(hcat(ones(4), data.x), data.y, 0.2, zeros(2), ones(2))
        @test constant_gap(q -> LogDensityProblems.logdensity(exported.problem, q), reference.logdensity, 2) < 1e-9
        # The correlation that the comment above names. Data that lose it fail here.
        correlation = reference.covariance[1, 2] / prod(reference.sd)
        @test -0.8 < correlation < -0.75
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to evaluate the emitted model at the native checkpoint"
        else
            script = joinpath(@__DIR__, "brm_export.py")
            command = addenv(`$python -B $script $dir`, "JAX_PLATFORMS" => "cpu")
            passed = success(pipeline(command; stdout, stderr))
            @test passed
            if passed
                # The script holds what it asked of the round: the count of
                # evaluations, read from the state, and that a state left the
                # start. Where one fails it ends with an error, which `passed`
                # carries. Held here is what the script cannot hold: where the
                # loader starts, and the native target at each state.
                stepped = JSON.parsefile(joinpath(dir, "round.json"))
                @test stepped["start"] == saved["start"]
                for point in stepped["points"]
                    value, gradient = LogDensityProblems.logdensity_and_gradient(exported.problem,
                        Float64.(point["position"]))
                    # A state that is too far apart is shown with its name.
                    @test (point["name"], isapprox(point["logdensity"], value; rtol=1e-9, atol=1e-9)) ==
                        (point["name"], true)
                    @test (point["name"], isapprox(Float64.(point["gradient"]), gradient; rtol=1e-8, atol=1e-8)) ==
                        (point["name"], true)
                end
            end
            fit = exported_draws(python, dir; chains=4, draws=4000, seed=20261224)
            @test !isnothing(fit)
            isnothing(fit) ||
                hold_draws("fixed_dense, no centring cells", fit, whitened_moments(fit_draws(fit), reference),
                    reference)
        end
    end
end

# Both restarts ask rkm_fits for a key. It imports treebars from Treebars.jl's python directory.
function check_brm_restart(python, file, dir)
    script = joinpath(@__DIR__, file)
    treebars = joinpath(pkgdir(ReactiveKernelMethods.Treebars), "python")
    path = join(filter(!isempty, [treebars, get(ENV, "PYTHONPATH", "")]), ':')
    command = addenv(`$python -B $script $dir`, "JAX_PLATFORMS" => "cpu", "PYTHONPATH" => path)
    seconds = @elapsed passed = success(pipeline(command; stdout, stderr))
    println("test/$file took ", round(seconds; digits=1), " s")
    passed
end

@testset "BRM warmuphmc export adapts centring cells on request" begin
    data = (; y=[1.0, 1.2, 2.0, 2.2], g=categorical(["a", "a", "b", "b"]))
    rk = RKBRMI(@brm data begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(1.5, 2)
        sd(:, g) ~ Exponential(1)
        y .~ Normal.(mu, 0.2)
    end)
    # The model has centring cells and no walk states. The first export starts
    # at the default control, zero. The second is given a control of 0.5 for
    # every cell: with fixed centring the whole fit runs in that frame. Each
    # export records the control that its method starts at, which is the one
    # its native checkpoint ran at, and a bundle of the second starts its
    # chains at that control and at the checkpoint (test/brm_cells.py). The
    # second export starts away from the prior's median: there the effects are
    # zero, and a point with zero effects is the same point at every control.
    #
    # The first export is also the one whose draws are held in distribution to
    # the model's posterior (test/brm_draws.jl): it takes the method's own
    # sizes of a round and 4000 draws a chain, and test/brm_draws.py fits it
    # with 4 chains from one fixed seed. The posterior is not Gaussian. Its
    # reference is exact all the same: given the log of the group scale the
    # other coordinates are Gaussian, and the log of the scale has a density
    # in one dimension. The draws are compared through that factorisation, so
    # a mean and a variance below are of the normal score of the log of the
    # scale, and of the intercept and the effects in their standard deviations
    # given the scale. The comparison needs every one of its 16 quantities to
    # have an effective sample size of 1,000 at least: below that the case
    # fails by its floor, with correct draws too, and the answer is more
    # draws. Every run prints each quantity's effective sample size and the
    # least of them. The first run (a hosted runner, 25 December 2026) printed
    # 6,000 to 14,600 for the four means, 6,800 to 8,300 for the squares,
    # 5,700 to 10,300 for the products and 7,500 and 8,400 for the two tails.
    # At these this case catches, nine times in ten, a mean off by 0.08 of
    # those standard deviations for the score of the log of the scale (0.07
    # for the intercept, 0.05 for the effects), a variance 10.5 % too small or
    # 11 % too large, a product off by 0.08, and a tail of the log of the
    # scale that holds 7.9 % or 12.2 % of the draws where it should hold 10 %.
    # At an effective sample size of 2,000, below which the draws are to go
    # up, the numbers are 0.14, a variance 19 % too small or 21 % too large,
    # and a tail of 6.0 % or 14.4 %.
    #
    # Kind and cells are confounded between this case and the dense one above.
    # When only this case fails, the first thing to run by hand is the model
    # of the dense case, which has no cells, as `kind=:warmuphmc`.
    cells = 0
    median = brm_start(rk, (;); base=:prior_median)
    for centering in (:adapt, :fixed)
        mktempdir() do dir
            given = centering === :fixed ? (; n_draws=100, segment_length=32, control=fill(0.5, cells)) :
                (; n_draws=4000)
            start = centering === :fixed ? median .+ 0.1 .* eachindex(median) : median
            # The adaptation test below counts the selection of two per-level
            # effects centred on the intercept. The fixed case uses the default.
            options = centering === :adapt ? (; block_means=false) : (;)
            exported = export_brm_method(dir, rk; kind=:warmuphmc, start, checkpoint=(; step=1e-3),
                warmuphmc=(; centering, given...), options...)
            saved = JSON.parsefile(joinpath(dir, "export.json"))
            @test saved["centering_options"]["block_means"] == (centering === :fixed)
            method = read(joinpath(dir, "method.py"), String)
            @test saved["settings"]["centering"] == String(centering)
            @test saved["check"]["settings"] == Dict("step"=>1e-3, "atol"=>1e-4, "rtol"=>1e-4)
            @test length(saved["check"]["directions"]) == 4
            @test !isempty(saved["indices"])
            @test occursin(centering === :adapt ? r"BETWEEN_WHEN = \d+" : r"BETWEEN_WHEN = None", method)
            @test isfile(joinpath(dir, "centering.py"))
            # The starts from Pathfinder, for `WarmupHMCBundle`'s default `init`.
            @test sort(collect(keys(saved["pathfinder"]))) == ["start.py", "start_at_point.py"]
            @test all(file -> isfile(joinpath(dir, file)), keys(saved["pathfinder"]))
            cells = length(saved["check"]["control"])
            @test cells == length(saved["indices"]) && !haskey(saved, "n_states")
            @test get(saved, "initial_control", nothing) == saved["check"]["control"] ==
                (centering === :fixed ? fill(0.5, cells) : zeros(cells))
            python = get(ENV, "RK_JAX_PYTHON", "")
            if centering === :adapt
                # The reference is written in this order of the coordinates.
                @test saved["names"] == ["mu_Intercept", "b_mu__g_g.tau.1", "b_mu__g_g.z.1.1", "b_mu__g_g.z.2.1"]
                reference = group_scale_reference(data.y, Int.(levelcode.(data.g)), 0.2, 1.5, 2.0)
                native = q -> LogDensityProblems.logdensity(exported.problem, q)
                @test constant_gap(native, reference.logdensity, 4) < 1e-9
                @test constant_gap(reference.factored, reference.logdensity, 4) < 1e-9
                # The part of the map that is summed over a grid, held by a grid five times as coarse:
                # the two tail points, and the score of the log scale at them and between them.
                coarse = group_scale_reference(data.y, Int.(levelcode.(data.g)), 0.2, 1.5, 2.0;
                    grid=range(-40.0, 8.0; step=0.01))
                @test maximum(abs, collect(coarse.tails) .- collect(reference.tails)) < 1e-3
                for s in (reference.tails[1], 0.0, reference.tails[2])
                    q = [1.5, s, 0.0, 0.0]
                    @test (s, abs(coarse.white(q)[1] - reference.white(q)[1]) < 1e-3) == (s, true)
                end
                if isempty(python)
                    @test_skip "set RK_JAX_PYTHON to hold the draws of the export in distribution"
                    return
                end
                fit = exported_draws(python, dir; chains=4, draws=4000, seed=20261224)
                @test !isnothing(fit)
                isnothing(fit) && return
                draws = fit_draws(fit)
                # That the cells adapted is held chain by chain. The export starts every control at 0,
                # and each chain must end its warm-up with both controls away from 0. In the first run
                # (a hosted runner, 25 December 2026) each of the four chains ended with both controls
                # at 1.0, after one centring update. Where the controls end is printed and not held.
                #
                # Why a right chain moves both cells, counted from the model in plain arithmetic,
                # without the package. A candidate's loss is the correlation of position and gradient
                # in its frame. Under the model's posterior the candidate 0 has a loss of -0.16 and
                # the candidate 1.0 one of -0.97, for either cell: the worst and the best of the
                # eleven. (The two numbers keep the log of the scale between its 1e-4 and 1 - 1e-4
                # quantiles.) A selection over 30 independent draws of the posterior picked 0 for a
                # cell in none of 666,000 trials, and one over 20 draws in one of 1,000,000. The
                # count takes each cell as centred on the intercept, as BayesianRegressionModels
                # describes the cell of a group's intercept. For cells centred on zero the best
                # candidate is 0.6, and a selection over 100 draws keeps 0 for a cell in 4 % of the
                # trials: this assertion would then fail right fits. Not counted: a window's leaves
                # are not independent draws, and its first ones come from the start. No run has
                # shown more than the one seed.
                @test !isempty(fit["outcomes"]) && all(o -> length(get(o, "control", [])) == cells, fit["outcomes"])
                println("controls after the warm-up, chain by chain (every cell starts at 0): ",
                    [get(o, "control", nothing) for o in fit["outcomes"]], "; centring updates: ",
                    [get(o, "centering_updates", nothing) for o in fit["outcomes"]])
                for (chain, outcome) in enumerate(fit["outcomes"])
                    control = get(outcome, "control", [])
                    # A chain that ended with a control at 0 is shown with its number. The script's
                    # line for that chain has its centring updates, those it rejected and its
                    # restarts. Both controls at 0, with rejections and no update: every move it
                    # asked for was refused. With no update and no rejection: no selection asked
                    # for a move. With two updates or more: it left 0 and came back. One control at
                    # 0 and the other away from it: a move sets both controls at once, so the last
                    # move the chain took was to a selection that gave that cell 0. A selection
                    # does that in two ways. The cell had no finite loss and kept the 0 it stood
                    # at: a cell whose losses are never finite never moves while the other does,
                    # and that is the fault this assertion is for. Or the candidate 0 had the
                    # cell's least finite loss, which is the pick that the count above is of. A
                    # chain without controls fails here too, with its number.
                    @test (chain, control, !isempty(control) && all(!iszero, control)) == (chain, control, true)
                end
                hold_draws("warmuphmc, adaptive centring", fit,
                    [whitened_moments(draws, reference); tail_shares(draws[2, :], "log tau", reference.tails)],
                    reference)
                # The same export once more, as someone fits it who gives no setting: each chain
                # starts at a draw of Pathfinder, and the fit ends once three of the four chains are
                # admitted. A chain that still runs then is left out, so three or four chains are
                # held, 12,000 or 16,000 draws, to the same reference and the same 16 quantities.
                # test/brm_draws.jl says what keeping the first chains to finish can do to a
                # comparison. Three chains have three quarters of the draws of the case above,
                # whose least effective sample size was 5,700 in its first run: about 4,300 if the
                # kept chains mix as those four did, which no run has shown. The script prints
                # each chain's status and what the fit's diagnostics say of a chain that was left
                # out, and holds that the diagnostics read `ok` or `unchecked`.
                default_fit = exported_draws(python, dir; chains=4, draws=4000, seed=20261224, defaults=true)
                @test !isnothing(default_fit)
                isnothing(default_fit) && return
                default_draws = fit_draws(default_fit)
                hold_draws("warmuphmc, adaptive centring, the bundle's defaults", default_fit,
                    [whitened_moments(default_draws, reference);
                     tail_shares(default_draws[2, :], "log tau", reference.tails)], reference)
                return
            end
            @test saved["check"]["point"] != saved["start"]
            if isempty(python)
                @test_skip "set RK_JAX_PYTHON to start a bundle of the export at its control"
            else
                @test check_brm_restart(python, "brm_cells.py", dir)
            end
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
            @test saved["centering_options"]["block_means"]
            @test length(saved["cells"]) == length(exported.kernels.indices) == (hsgp ? 6 : 3)
            @test count(c -> c["family"] == "hsgp", saved["cells"]) == (hsgp ? 3 : 0)
        end
    end
end

# Compare every chain grid loss to the public WarmupHMC oracle on exactly
# the same evidence, including the derivative contributed by the next state.
function check_chain_scores(k, adaptive, d, control)
    rng = Xoshiro(65)
    l = k.level
    n = length(l.effect)
    p = length(k.indices) - n
    positions, gradients = 0.3randn(rng, d, 19), randn(rng, d, 19)
    rows = WarmupHMC.candidate_scoring_losses(adaptive, positions, gradients)
    chain_rows = filter(row -> hasproperty(row, :chain_number), rows)
    @test length(chain_rows) == n * 11
    grid = collect(0.0:0.1:1.0)
    acc = zeros(n, 8)
    scores = zeros(11*n, 8)
    rkm = ReactiveKernelMethods
    evidence = map(eachcol(positions)) do q
        model, _ = invoke_kernel(k.map, collect(q), control)
        loc, ls = invoke_kernel(k.geometry, model)
        (; model, loc, ls)
    end
    for e in evidence
        acc = rkm._cdar_regress(acc, e.model, e.loc, e.ls, control, l, false)
    end
    proposal = rkm._cdar_refit(control, acc)
    for (e, g) in zip(evidence, eachcol(gradients))
        scores = rkm._cdar_scores(scores, e.model, g, e.loc, e.ls, control, proposal, grid, l)
    end
    losses = reshape(rkm._candidate_losses(scores, 0.0), n, :)
    selected = rkm._cdar_select_scales(proposal, scores, grid)
    for row in chain_rows
        j = findfirst(==(row.index), l.effect)
        @test proposal[p+n+j] ≈ row.phi atol=1e-12
        @test losses[j, findfirst(==(row.candidate), grid)] ≈ row.loss atol=1e-11
        @test selected[p+j] == grid[argmin(losses[j, :])]
    end
    # The unchanged coordinate must not dilute the 10% margin.
    @test rkm._cdar_choice([10.0 9.0 10.1 10.5; 1000 1000 1000 1000]) == 2
    @test rkm._cdar_choice([10.0 9.2 10.1 10.5; 1000 1000 1000 1000]) == 1
end

function exercise_transport(out)
    proto = out.prototype
    control = proto.control
    d = length(proto.position)
    pos = 0.1randn(Xoshiro(73), d)
    state = warmuphmc_state(out.method, proto; key=UInt64(41), position=pos, inverse_mass=ones(d))
    X = 0.25randn(Xoshiro(84), size(proto.halo_positions))
    target = out.target(control)
    G = reduce(hcat, [last(LogDensityProblems.logdensity_and_gradient(target, collect(q))) for q in eachrow(X)])'
    assign!(state, :halo_positions, X)
    assign!(state, :halo_gradients, Matrix(G))
    assign!(state, :halo_size, size(X, 1))
    assign!(state, :transport_pending, true)
    assign!(state, :pending_control, control)
    ReactiveKernelMethods._between!(state, out.method)
    @test read!(state, :centering_rejections) == 0
    @test read!(state, :centering_updates) == 1
    @test read!(state, :halo_size) == 0
    @test !read!(state, :transport_pending)
    @test invoke_kernel(out.native_kernels.to_model,read!(state, :position), read!(state, :control)) ≈
        invoke_kernel(out.native_kernels.to_model, pos, control)
    (; pos, X, G, expected=read!(state, :control), position=read!(state, :position),
        inverse_mass=read!(state, :inverse_mass))
end

@testset "BRM export rebuilds cdar field cells in the wrapper's frame" begin
    # Under `fields = true` a `cdar` walk adapts. The native checkpoint raises
    # unless the kernels rebuilt from BRM's rows reproduce its wrapper's map,
    # including the fixed rotation and scale shift in a level frame.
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
        @test !haskey(options, "cdar_coordinates")
        @test any(c -> c["family"] == "cdar", saved["cells"])
        @test length(saved["cells"]) == length(exported.kernels.indices)
        @test length(exported.rows.chains) == 24
        @test exported.payload.check.map_max_error < 1e-10
        python = get(ENV, "RK_JAX_PYTHON", "")
        for mode in (:fixed, :adapt)
            emit = mode == :adapt && (!isempty(python) || haskey(ENV, "RKM_BRM_OUTPUT"))
            folder = emit ? joinpath(get(ENV, "RKM_BRM_OUTPUT", dir), "exports", "walk") : dir
            out = export_brm_method(folder, rk; emit, kind=:warmuphmc, fields=true,
                warmuphmc=(; centering=mode, recording_target=8))
            check = out.payload.check
            n = length(out.kernels.indices)
            @test check.control[1:n] == exported.kernels.initial_control
            @test length(check.control) == n + (mode == :adapt ? 24 : 0)
            @test invoke_kernel(out.native_kernels.to_model, check.point, check.control) ≈ out.payload.start
            if mode == :adapt
                control = rand(Xoshiro(91), n + 24)
                point = randn(Xoshiro(13), length(check.point))
                lj, y = WarmupHMC.reparametrizer(out.target(control))(copy(point))
                u, jac = invoke_kernel(out.native_kernels.map, point, control)
                @test u ≈ y
                @test jac ≈ lj
                check_chain_scores(out.native_kernels, out.target(control), length(point), control)
                result = exercise_transport(out)
                if emit
                    write(joinpath(folder, "transport.json"), JSON.json(BRMExport.json_rows(result)))
                end
                if isempty(python)
                    @test_skip "set RK_JAX_PYTHON to check the adaptive cdar walk in JAX"
                else
                    @test check_brm_restart(python, "brm_cdar.py", folder)
                end
            end
        end
        @test isempty(BRMExport.prepare_brm_method(rk; kind=:warmuphmc, fields=true,
            cdar_coordinates=:innovations).rows.chains)
    end
end
