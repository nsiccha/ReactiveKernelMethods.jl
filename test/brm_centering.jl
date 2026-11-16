# Integration oracle: BRM's native wrapper, queried only through public APIs.
using Test, Random, BayesianRegressionModels, Distributions, CategoricalArrays
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using ReactiveKernelMethods, WarmupHMC, LogDensityProblems, Enzyme
using DifferentiationInterface: AutoEnzyme

const BRM_AD = AutoEnzyme(; mode=Enzyme.Reverse)
const BRM_OUTPUT = get(ENV, "RKM_BRM_OUTPUT", joinpath(@__DIR__, "generated_brm"))

# A numeric fixture format: one CSV per vector or matrix, plus the raw bound
# data stored by the JSON exporter below. No model-data preparation is copied.
function fixture_csv(path, values)
    open(path, "w") do io
        for row in eachrow(reshape(values, size(values, 1), :))
            println(io, join(row, ','))
        end
    end
end

function check_brm_centering(name, brmi; gradient=false,
                             emit=get(ENV, "RKM_BRM_EMIT", "1") == "1")
    println("BRM centering: ", name); flush(stdout)
    rk = RKBRMI(brmi)
    rows = adaptive_centering_cells(rk)
    kernels = brm_centering_kernels(rk)
    d = length(coordinate_names(rk.model.layout))
    problem = rk_logdensity_problem(rk; ad_backend=BRM_AD)
    rng = Xoshiro(41)
    n = length(rows.cells)
    @test_throws DimensionMismatch invoke_kernel(kernels.map, zeros(d), zeros(n + 1))
    dir = joinpath(BRM_OUTPUT, name)
    mkpath(dir)
    for trial in 1:2
        control = rand(rng, n)
        x = 0.3randn(rng, d)
        adaptive = adaptive_centering_problem(rk, problem, BRM_AD; centeredness=control)
        expected_jac, expected_y = WarmupHMC.reparametrizer(adaptive)(copy(x))
        y, jac = invoke_kernel(kernels.map, x, control)
        @test y ≈ expected_y rtol=1e-12 atol=1e-12
        @test jac ≈ expected_jac rtol=1e-12 atol=1e-12
        @test invoke_kernel(kernels.from_model, y, control) ≈ x rtol=1e-12 atol=1e-12
        @test invoke_kernel(kernels.to_model, x, control) == y
        @test invoke_kernel(kernels.log_jacobian, x, control) == jac
        loc, ls = invoke_kernel(kernels.geometry, y)
        target = [rows.blocks[c.block].target for c in rows.cells]
        @test y[kernels.indices] ≈ target .* loc .+
            (x[kernels.indices] .- control .* loc) .* exp.((target .- control) .* ls) rtol=1e-12
        fixture_csv(joinpath(dir, "x$trial.csv"), x)
        fixture_csv(joinpath(dir, "control$trial.csv"), control)
        fixture_csv(joinpath(dir, "model$trial.csv"), y)
        fixture_csv(joinpath(dir, "geometry$trial.csv"), hcat(loc, ls))
        fixture_csv(joinpath(dir, "jac$trial.csv"), [jac])
        # Independently differentiate a quadratic model composed with BRM's
        # wrapper. This exercises the emitted map's gradient without sharing
        # the RK implementation or a model's own AD implementation.
        reference(v) = begin
            lj, u = WarmupHMC.reparametrizer(adaptive)(copy(v))
            lj - sum(abs2, u) / 2
        end
        h = 1e-5
        numeric = map(1:d) do j
            hi, lo = copy(x), copy(x)
            hi[j] += h; lo[j] -= h
            (reference(hi) - reference(lo)) / (2h)
        end
        fixture_csv(joinpath(dir, "map_gradient$trial.csv"), numeric)
        if gradient
            value, grad = LogDensityProblems.logdensity_and_gradient(adaptive, x)
            @test value ≈ LogDensityProblems.logdensity(problem, y) + jac rtol=1e-10
            fixture_csv(joinpath(dir, "value$trial.csv"), [value])
            fixture_csv(joinpath(dir, "gradient$trial.csv"), grad)
        end
    end
    println("BRM centering: ", name, " native parity passed"); flush(stdout)
    if emit
        source = jax_kernels((; map=kernels.map, inverse=kernels.from_model, geometry=kernels.geometry))
        write(joinpath(dir, "centering.py"), source)
        println("BRM centering: ", name, " JAX emission passed"); flush(stdout)
    end
    (; rk, rows, kernels)
end

function centering_fixture_data()
    rng = Xoshiro(17)
    g = repeat(1:6; inner=4)
    t = repeat([-1.0, -0.2, 0.3, 1.0], 6)
    (; y=50 .+ 5randn(rng, 6)[g] .+ t .+ randn(rng, 24), t, t2=t.^2,
       g=categorical(string.(g)), band=categorical(string.(cld.(g, 2))),
       f=categorical(string.(mod1.(g, 2))), se=ones(24))
end

@testset "BRM public centering cells" begin
    df = centering_fixture_data()
    check_brm_centering("correlated", @brm df begin
        mu ~ 1 + t + t2 + (1 + t + t2 | g)
        effect(mu, Intercept) ~ Normal(50, 20)
        sd(:, g) ~ Exponential(5)
        y ~ Normal(mu, se)
    end)
    check_brm_centering("nested_student", @brm df begin
        mu ~ 1 + t + (1 | band) + (1 + t | g)
        effect(mu, Intercept) ~ Normal(50, 20)
        ranef(:, g) ~ TDist(4.0)
        sd(:, g) ~ Exponential(5)
        y ~ Normal(mu, se)
    end)
    check_brm_centering("known", @brm df begin
        mu ~ 1 + t + (1 + t | g)
        effect(mu, Intercept) ~ Normal(50, 20)
        sd(mu, g, Intercept) = 5.0
        sd(mu, g, t) = 0.7
        cor(:, g) = [1.0 0.3; 0.3 1.0]
        y ~ Normal(mu, se)
    end)
    check_brm_centering("bounded", @brm df begin
        mu ~ 1 + t + (1 + t || g)
        effect(mu, Intercept) ~ Normal(50, 20)
        sd(mu, g, Intercept) ~ Uniform(0.0, 10.0)
        sd(mu, g, t) ~ truncated(Normal(0.0, 5.0); lower=0.1)
        y ~ Normal(mu, se)
    end)
    check_brm_centering("stratified_factor", @brm df begin
        mu ~ 1 + t + factor(f) + (1 + t | gr(g, by=band))
        effect(mu, Intercept) ~ Normal(50, 20)
        sd(:, g) ~ Exponential(5)
        y ~ Normal(mu, se)
    end)
end
