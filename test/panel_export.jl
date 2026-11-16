using Test
include(joinpath(@__DIR__, "..", "examples", "panel_export.jl"))

@testset "Panel runtime priors" begin
    data = panel(; seed=1)
    @test sum(data.y) ≈ 33313.685919 atol=5e-7 rtol=0
    rk = RKBRMI(panel_model(data))
    names = coordinate_names(rk.model.layout)
    @test length(names) == 56
    @test length(adaptive_centering_cells(rk).cells) == 48
    alternate = RKBRMI(panel_model(data; intercept_scale=17.0, slope_scale=2.5,
        population_mean=0.7, population_scale=1.9))
    @test coordinate_names(alternate.model.layout) == names
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    original_problem = rk_logdensity_problem(rk; ad_backend=backend)
    alternate_problem = rk_logdensity_problem(alternate; ad_backend=backend)
    # At zero free coordinates, every population coefficient is zero and all
    # four SDs are one. Likelihood, random effects, and transform Jacobians are
    # identical, leaving this independently computed prior-density difference.
    position = zeros(length(names))
    expected = 4 * (logpdf(Normal(0.7, 1.9), 0) - logpdf(Normal(0, 1), 0)) +
        logpdf(Exponential(17.0), 1) - logpdf(Exponential(30.0), 1) +
        3 * (logpdf(Exponential(2.5), 1) - logpdf(Exponential(1.0), 1))
    actual = LogDensityProblems.logdensity(alternate_problem, position) -
        LogDensityProblems.logdensity(original_problem, position)
    @test actual ≈ expected atol=1e-7 rtol=1e-7
end
