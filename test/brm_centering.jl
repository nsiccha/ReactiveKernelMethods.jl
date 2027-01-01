# Integration oracle: BRM's native wrapper, queried only through public APIs.
using Test, Random, BayesianRegressionModels, Distributions, CategoricalArrays
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using ReactiveKernelMethods, WarmupHMC, LogDensityProblems, Enzyme
import ReactiveKernelsJAX
using DifferentiationInterface: AutoEnzyme
# BRM builds a `car` term through SelectedInversion, a weak dependency of it
# since BRM 0.2.355.
import SelectedInversion

const BRM_AD = AutoEnzyme(; mode=Enzyme.Reverse)
const BRM_OUTPUT = get(ENV, "RKM_BRM_OUTPUT", joinpath(@__DIR__, "generated_brm"))
const BRM_EMIT = get(ENV, "RKM_BRM_EMIT", "1") == "1"

# A numeric fixture format: one CSV per vector or matrix, plus the raw bound
# data stored by the JSON exporter below. No model-data preparation is copied.
function fixture_csv(path, values)
    open(path, "w") do io
        for row in eachrow(reshape(values, size(values, 1), :))
            println(io, join(row, ','))
        end
    end
end

function hsgp_fixture_data()
    x = collect(range(-1.0, 1.0; length=24))
    (; x, x2=cos.(3 .* x), t=12 .* (x .+ 1), y=sin.(2 .* x),
       g=repeat(1:3; inner=8), step=repeat(1:8, 3),
       C=[1.0 0.4 0.2; 0.4 1.0 0.3; 0.2 0.3 1.0])
end

# Single-precision kernels keep their element type and agree with the
# double-precision map of the same rows.
function check_float32(case; kwargs...)
    d = length(coordinate_names(case.rk.model.layout))
    x = 0.2 .* randn(Xoshiro(5), d)
    control = rand(Xoshiro(6), length(case.kernels.indices))
    k32 = brm_centering_kernels(case.rk; float_type=Float32, kwargs...)
    y32, j32 = invoke_kernel(k32.map, Float32.(x), Float32.(control))
    y64, j64 = invoke_kernel(case.kernels.map, x, control)
    @test eltype(y32) === Float32 && j32 isa Float32
    @test y32 ≈ y64 rtol=1e-4 atol=1e-5
    @test j32 ≈ j64 rtol=1e-4 atol=1e-4
    loc32, ls32 = invoke_kernel(k32.geometry, y32)
    @test eltype(loc32) === Float32 && eltype(ls32) === Float32
end

# BayesianRegressionModels' own candidate score beside this package's, on one
# leaf: the sampler-frame point `x` with controls `control` and a gradient.
# WarmupHMC scores a leaf of BRM's wrapper by `plan.prepare`, BRM's frame of the
# point, and `plan.score`, BRM's `_score_candidate`, which returns a candidate's
# change in log-Jacobian, coordinate and gradient. This package's leaf score
# puts the same three numbers into an empty accumulator as that row's means.
# This comparison was written against BayesianRegressionModels 0.3.124
# and WarmupHMC 0.3.53. The current test bounds are in test/Project.toml.
# `_score_candidate` and the frames are internals of BRM's WarmupHMC
# extension and `_indexed_map` is WarmupHMC's, so a later version may move them.
# Both scores are functions of the leaf alone, so any gradient compares them.
const BRM_WARMUPHMC = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsWarmupHMCExt)

function check_brm_score(case, x, control; kwargs...)
    (; rk, kernels) = case
    problem = rk_logdensity_problem(rk; ad_backend=BRM_AD)
    adaptive = adaptive_centering_problem(rk, problem, BRM_AD; centeredness=control, kwargs...)
    # The map with the pairs, as WarmupHMC hands it to the plan.
    ir = WarmupHMC._indexed_map(WarmupHMC.reparametrizer(adaptive))
    plan = WarmupHMC.candidate_scoring_plan(adaptive)
    @test plan isa WarmupHMC.CandidateScoringPlan
    @test plan.score === BRM_WARMUPHMC._score_candidate
    @test first.(ir.pairs) == kernels.indices
    gradient = randn(Xoshiro(43), length(x))
    frame = plan.prepare(ir, x, gradient)
    candidates = collect(0.0:0.1:1.0)
    n, K = length(control), length(candidates)
    expected = [BRM_WARMUPHMC._score_candidate(frame, p, idx, value, WarmupHMC.PartiallyCentered(t))
                for (p, (idx, value)) in enumerate(ir.pairs), t in candidates]
    y, _ = invoke_kernel(kernels.map, x, control)
    location, log_scale = invoke_kernel(kernels.geometry, y)
    # The frame's own leaf score, or the warm-up's where the frame brings none.
    score = isnothing(kernels.score) ?
        ReactiveKernelMethods._leaf_score_kernel(Float64, ReactiveKernelMethods._score_leaf) : kernels.score
    scored = ReactiveKernelMethods._candidate_moments(invoke_kernel(score, zeros(n * K, 8), x, gradient,
        control, location, log_scale, kernels.indices, candidates, 1.0))
    # Rows run through the cells for the first candidate, then for the second,
    # as `expected` does column by column. Scales differ by many orders of
    # magnitude between cells, so every entry is compared on its own.
    agree(a, b) = all(isapprox.(a, b; rtol=1e-9, atol=1e-300))
    @test agree(scored.mean_log_jacobian, vec(getindex.(expected, 1)))
    @test agree(scored.mean_q, vec(getindex.(expected, 2)))
    @test agree(scored.mean_g, vec(getindex.(expected, 3)))
    @test all(isfinite, scored.mean_q) && all(isfinite, scored.mean_g)
    (; frame, location, log_scale, scored, expected)
end

# The cases whose scores are compared with BRM's, each built by a function of
# its own so that the comparisons can run without the rest of this file.
hsgp_basis_case(data) = check_brm_centering("hsgp_basis", @brm data begin
    mu ~ 1 + hsgp(x; k=4)
    y .~ Normal.(mu, 0.2)
end)

hsgp_predicted_levels_case(data) = check_brm_centering("hsgp_levels_predicted", @brm(data, begin
    Omega ~ LKJCholesky(3, 2.0)
    mu ~ 1 + hsgp(x; k=2, by=g, cor=Omega)
    log(sd(hsgp(x))) ~ 1 + (1 | g)
    log(length_scale(hsgp(x))) ~ 1 + (1 | g)
    y .~ Normal.(mu, 0.3)
end); hsgp=false, hsgp_levels=true)

correlated_case(df) = check_brm_centering("correlated", @brm df begin
    mu ~ 1 + t + t2 + (1 + t + t2 | g)
    effect(mu, Intercept) ~ Normal(50, 20)
    sd(:, g) ~ Exponential(5)
    y .~ Normal.(mu, se)
end)

# The points the basis-weight checks read: every weight above its scale floor
# (`x`) and, with a long length scale, every weight on it (`tail`).
function hsgp_basis_points(basis)
    x = fill(0.2, length(coordinate_names(basis.rk.model.layout)))
    tail = copy(x)
    tail[only(first(basis.rows.cells).scale.length_scales).coordinate] = 5.0
    (; x, control=[0.0, 0.3, 0.7, 1.0], tail)
end

# A frame with HSGP cells brings its own leaf score: a weight on its scale
# floor (spectral log scale at or below -110) is scored with scale 1 and
# location 0 for every candidate, as BRM scores it. Three points: every
# weight above the floor, every weight on it, and the first above with the
# last on it. `mixed` puts the last weight's log scale near -130.
function check_hsgp_weight_scores(basis)
    (; x, control, tail) = hsgp_basis_points(basis)
    @test basis.kernels.score isa PureKernel
    ordinary = check_brm_score(basis, x, control)
    @test all(>(-110), ordinary.log_scale)
    floored = check_brm_score(basis, tail, control)
    @test all(==(1), floored.frame.scale) && all(iszero, floored.frame.location)
    @test all(iszero, floored.scored.mean_log_jacobian)
    for b in 1:4
        @test all(==(floored.scored.mean_q[b]), floored.scored.mean_q[b:4:end])
        @test all(==(floored.scored.mean_g[b]), floored.scored.mean_g[b:4:end])
    end
    length_scale = only(first(basis.rows.cells).scale.length_scales)
    rho = sqrt(4 * 130 / only(last(basis.rows.cells).scale.omega2))
    mixed = copy(x)
    mixed[length_scale.coordinate] = isfinite(length_scale.upper) ?
        log((rho - length_scale.lower) / (length_scale.upper - rho)) : log(rho - length_scale.lower)
    partly = check_brm_score(basis, mixed, control)
    @test partly.log_scale[1] > -110 && partly.log_scale[4] <= -110
    @test partly.frame.scale[1] != 1 && partly.frame.scale[4] == 1
end

# The levels of a grouped term follow the same rule, in a block of more than
# one cell: above the floor, and with every level's SD on it (the shared
# intercept of the log SD at -300).
function check_hsgp_level_scores(levels)
    kwargs = (; hsgp=false, hsgp_levels=true)
    level_x = 0.3randn(Xoshiro(44), length(coordinate_names(levels.rk.model.layout)))
    level_control = rand(Xoshiro(45), length(levels.kernels.indices))
    @test levels.kernels.score isa PureKernel
    above = check_brm_score(levels, level_x, level_control; kwargs...)
    @test all(>(-110), above.log_scale)
    low = copy(level_x)
    log_sd = first(levels.rows.cells).scale.sigma
    @test log_sd.kind === :log_predictor && log_sd.intercept > 0
    low[log_sd.intercept] = -300
    on_floor = check_brm_score(levels, low, level_control; kwargs...)
    @test all(==(1), on_floor.frame.scale) && all(iszero, on_floor.frame.location)
    @test all(iszero, on_floor.scored.mean_log_jacobian)
end

# A block of three cells per group: the frame's own leaf score beside BRM's
# `_score_candidate`, which is the rule this package's score states.
function check_block_scores(correlated)
    @test correlated.kernels.score isa PureKernel
    for trial in 1:2
        rng = Xoshiro(46 + trial)
        check_brm_score(correlated, 0.3randn(rng, length(coordinate_names(correlated.rk.model.layout))),
            rand(rng, length(correlated.kernels.indices)))
    end
end

# This suite shares the same native-wrapper and emitted-gradient oracle as
# the random-effect fixtures below; family switches reach both targets.
function check_hsgp_and_field_cells()
    data = hsgp_fixture_data()
    basis = hsgp_basis_case(data)
    @test length(basis.rows.cells) == 4
    @test all(c -> c.family === :hsgp, basis.rows.cells)
    check_float32(basis)
    # The reported second form: a value statement combines the formulas.
    value_plan = check_brm_centering("hsgp_value_plan", @brm data begin
        f ~ 0 + hsgp(x; k=4)
        mu = 0.5 .+ f
        y .~ Normal.(mu, 0.2)
    end)
    @test [c.family for c in value_plan.rows.cells] == fill(:hsgp, 4)
    (; x, control, tail) = hsgp_basis_points(basis)
    problem = rk_logdensity_problem(basis.rk; ad_backend=BRM_AD)
    native = adaptive_centering_problem(basis.rk, problem, BRM_AD; centeredness=control)
    expected_jac, expected_y = WarmupHMC.reparametrizer(native)(copy(tail))
    tail_y, tail_jac = invoke_kernel(basis.kernels.map, tail, control)
    @test tail_y ≈ expected_y rtol=1e-12
    @test tail_jac ≈ expected_jac rtol=1e-12
    @test all(isfinite, tail_y)
    @test last(invoke_kernel(basis.kernels.geometry, tail_y)) ≈ fill(-150.0, 4)
    check_hsgp_weight_scores(basis)
    # Plain rows can describe nonzero compiled targets, independently per basis.
    targets = [0.2, 1.0, 0.0, 0.6]
    custom_rows = merge(basis.rows, (; cells=[merge(c, (; target=t))
        for (c, t) in zip(basis.rows.cells, targets)]))
    custom = centering_kernels(custom_rows)
    loc, ls = invoke_kernel(custom.geometry, x)
    mapped, lj = invoke_kernel(custom.map, x, control)
    @test iszero(loc)
    @test mapped[custom.indices] ≈ x[custom.indices] .* exp.((targets .- control) .* ls)
    @test lj ≈ sum((targets .- control) .* ls)
    @test invoke_kernel(custom.from_model, mapped, control) ≈ x
    unknown = merge(basis.rows, (; cells=[merge(c, (; family=:future)) for c in basis.rows.cells]))
    @test_throws r"unsupported centering cell family future" centering_kernels(unknown)
    # A fixed map without walk paths must not be mistaken for a cdar frame.
    unsupported = merge(basis.rows, (; fixed=(; kind=:block_means)))
    @test_throws r"fixed centering map block_means.*block_means=false" centering_kernels(unsupported)
    check_brm_centering("hsgp_anisotropic", @brm data begin
        mu ~ 1 + hsgp(x, x2; k=(3, 2), iso=false)
        y .~ Normal.(mu, 0.2)
    end)
    check_brm_centering("hsgp_grouped", @brm data begin
        mu ~ 1 + hsgp(x; k=3, by=g)
        y .~ Normal.(mu, 0.2)
    end)
    periodic = check_brm_centering("hsgp_periodic", @brm data begin
        mu ~ 1 + hsgp(t; k=2, cov=:periodic, period=24.0)
        y .~ Normal.(mu, 0.2)
    end)
    @test all(c -> c.scale.spectrum === :periodic, periodic.rows.cells)
    check_float32(periodic)
    # Every HSGP scale is BayesianRegressionModels' `adaptive_centering_log_scale`,
    # so a spectrum that package adds is mapped here without a formula of this
    # package's own: a Matérn spectrum, and space by period, which has one length
    # scale for its two spatial axes and one for its period.
    matern = check_brm_centering("hsgp_matern", @brm data begin
        mu ~ 1 + hsgp(x, x2; k=(2, 2), cov=:matern32)
        y .~ Normal.(mu, 0.2)
    end)
    @test all(c -> c.scale.spectrum === :matern, matern.rows.cells)
    check_float32(matern)
    places = merge(data, (; east=[-0.8, 0.1, 0.9], north=[0.2, -0.6, 0.7],
        place=mod1.(eachindex(data.y), 3)))
    space_periodic = check_brm_centering("hsgp_space_periodic", @brm places begin
        mu ~ 1 + hsgp(east, north, t; periodic=:t, period=24.0, k=(2, 2, 2),
                      domain=((-2.0, 2.0), (-2.0, 2.0)), at=place)
        y .~ Normal.(mu, 0.2)
    end)
    @test length(space_periodic.rows.cells) == 16
    @test all(c -> c.scale.spectrum === :space_periodic && length(c.scale.omega2) == 2 &&
        length(c.scale.length_scales) == 2, space_periodic.rows.cells)
    check_float32(space_periodic)
    check_brm_centering("hsgp_known_bounded", @brm data begin
        mu ~ 1 + hsgp(x; k=4)
        length_scale(mu, hsgp(x)) = 0.8
        sd(mu, hsgp(x)) ~ Uniform(0.1, 2.0)
        y .~ Normal.(mu, 0.2)
    end)
    mixed = @brm data begin
        mu ~ 1 + hsgp(x; k=4) + (1 | g)
        y .~ Normal.(mu, 0.2)
    end
    enabled = check_brm_centering("hsgp_mixed", mixed)
    disabled = check_brm_centering("hsgp_disabled", mixed; hsgp=false)
    @test [c.family for c in enabled.rows.cells] == [fill(:ranef, 3); fill(:hsgp, 4)]
    @test all(c -> c.family === :ranef, disabled.rows.cells)
    check_brm_centering("r2d2", @brm data begin
        sigma ~ Exponential(1.0)
        mu ~ 1 + x + (1 + x | g)
        sd(:, g) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=sigma)
        y .~ Normal.(mu, sigma)
    end)
    levels = hsgp_predicted_levels_case(data)
    @test all(c -> c.family === :hsgp && levels.rows.blocks[c.block].kind === :levels,
              levels.rows.cells)
    check_hsgp_level_scores(levels)
    check_float32(levels; hsgp=false, hsgp_levels=true)
    check_brm_centering("hsgp_levels_known", @brm(data, begin
        mu ~ 1 + hsgp(x, x2; k=(2, 2), by=g, cor=C, iso=false)
        y .~ Normal.(mu, 0.3)
    end); hsgp_levels=true)
    check_brm_centering("hsgp_levels_independent", @brm(data, begin
        mu ~ 1 + hsgp(x; k=2, by=g)
        log(sd(hsgp(x))) ~ 1 + (1 | g)
        length_scale(mu, hsgp(x)) = 0.8
        y .~ Normal.(mu, 0.3)
    end); hsgp_levels=true)
    # A covariate of a level predictor, constant within a level: each level's
    # log SD and log length scale have a slope at the level's own value.
    dosed = merge(data, (; dose=[(-0.5, 0.4, 1.5)[level] for level in data.g]))
    slopes = check_brm_centering("hsgp_levels_slope", @brm(dosed, begin
        mu ~ 1 + hsgp(x; k=2, by=g)
        log(sd(hsgp(x))) ~ 1 + dose + (1 | g)
        log(length_scale(hsgp(x))) ~ 1 + dose
        y .~ Normal.(mu, 0.3)
    end); hsgp_levels=true)
    sloped = [c for c in slopes.rows.cells if c.family === :hsgp]
    @test length(sloped) == 6
    @test all(c -> c.scale.sigma.kind === :log_linear_predictor &&
        only(c.scale.length_scales).kind === :log_linear_predictor, sloped)
    @test sort(unique(only(c.scale.sigma.slopes).value for c in sloped)) == [-0.5, 0.4, 1.5]
    check_float32(slopes; hsgp_levels=true)
    # A per-innovation oracle alongside the level-frame tests.
    walk = check_brm_centering("cdar", @brm(data, begin
        mu ~ 1 + (1 | g) + cdar(step; by=g, cor=C)
        y .~ Normal.(mu, 0.3)
    end); fields=true, cdar_coordinates=:innovations)
    @test any(c -> c.family === :cdar, walk.rows.cells)
    check_float32(walk; fields=true, cdar_coordinates=:innovations)
    level = check_brm_centering("cdar_level", @brm(data, begin
        mu ~ 1 + x + (1 + x | g) + rw(step) + cdar(step; by=g, cor=C)
        y .~ Normal.(mu, 0.3)
    end); fields=true)
    @test length(level.rows.chains) == 24
    @test level.kernels.initial_control == [getproperty.(level.rows.cells, :c); ones(24)]
    @test level.kernels.indices == [getproperty.(level.rows.cells, :effect);
                                    getproperty.(level.rows.chains, :effect)]
    check_float32(level; fields=true)
    # A sampled persistence can round to one while its log complement
    # is still finite. Zero c must preserve the tiny innovations.
    fixed = level.rows.fixed
    walk_path = only(get(fixed, :inner, fixed).paths)
    high = zeros(length(coordinate_names(level.rk.model.layout)))
    high[walk_path.rho.coordinate] = 45
    high[walk_path.effects] .= 1e-20
    zero_c = zero(level.kernels.initial_control)
    y, lj = invoke_kernel(level.kernels.map, high, zero_c)
    @test all(isfinite, y) && isfinite(lj)
    @test y[walk_path.effects] == high[walk_path.effects]
    @test invoke_kernel(level.kernels.from_model, y, zero_c) ≈ high
    bare = check_brm_centering("cdar_only", @brm(data, begin
        mu ~ 0 + cdar(step; by=g)
        sd(mu, cdar(step)) = 0.5
        y .~ Normal.(mu, 0.3)
    end); fields=true)
    @test isempty(bare.rows.cells) && !isempty(bare.rows.chains)
    @test all(isone, bare.kernels.initial_control)
    check_brm_centering("cdar_mixture", @brm(data, begin
        mu ~ 1 + x + (1 + x | g) + cdar(step; by=g)
        ranef(:, g) ~ TDist(4.0)
        cor(:, g) = [1.0 0.3; 0.3 1.0]
        y .~ Normal.(mu, 0.3)
    end); fields=true)
    field_data = (; area=["a", "b", "c", "d", "e", "f", "g", "a", "e"],
        y=[0.3, -0.2, 0.5, 1.1, -0.7, 0.0, 0.4, -0.1, 0.9],
        from=["a", "b", "c", "a", "d", "e"], to=["b", "c", "d", "c", "h", "f"])
    bym2 = check_brm_centering("car_bym2", @brm(field_data, begin
        mu ~ 1 + car(area; edges=(from, to), type=:bym2)
        y .~ Normal.(mu, 1.0)
    end); fields=true)
    @test all(c -> c.family === :car, bym2.rows.cells)
    check_float32(bym2; fields=true)
    icar = check_brm_centering("car_icar", @brm(field_data, begin
        mu ~ 1 + car(area; edges=(from, to), type=:icar)
        y .~ Normal.(mu, 1.0)
    end); fields=true)
    @test all(c -> c.family === :car, icar.rows.cells)
    # A variance-scaled ICAR field's cells carry `scale.log_scale_shift`.
    scaled = check_brm_centering("car_icar_scaled", @brm(field_data, begin
        mu ~ 1 + car(area; edges=(from, to), type=:icar, scaled=true)
        y .~ Normal.(mu, 1.0)
    end); fields=true)
    @test any(c -> c.family === :car && c.scale.log_scale_shift != 0, scaled.rows.cells)
end

function check_brm_centering(name, brmi; gradient=false, check_wrapper_default=false,
                             emit=BRM_EMIT, kwargs...)
    println("BRM centering: ", name); flush(stdout)
    rk = RKBRMI(brmi)
    rows = adaptive_centering_frame(rk; block_means=true, kwargs...)
    split = !isnothing(rows.fixed) && get(rows.fixed, :kind, nothing) === :block_means
    # Without `block_means` the kernels take the wrapper's default.
    kernels = brm_centering_kernels(rk; kwargs...)
    d = length(coordinate_names(rk.model.layout))
    problem = rk_logdensity_problem(rk; ad_backend=BRM_AD)
    rng = Xoshiro(41)
    n = length(kernels.indices)
    @test_throws DimensionMismatch invoke_kernel(kernels.map, zeros(d), zeros(n - 1))
    dir = joinpath(BRM_OUTPUT, name)
    mkpath(dir)
    if check_wrapper_default
        # With the wrapper's defaults the controls equal the compiled targets,
        # yet the fixed map still moves the point.
        @test split
        default = adaptive_centering_problem(rk, problem, BRM_AD)
        control = [c.c for c in rows.cells]
        for _ in 1:2
            x = 0.3randn(rng, d)
            lj, model = WarmupHMC.reparametrizer(default)(copy(x))
            y, jac = invoke_kernel(kernels.map, x, control)
            @test !isapprox(model, x)
            @test y ≈ model
            @test jac ≈ lj atol=1e-12
            @test LogDensityProblems.logdensity(problem, y) + jac ≈ LogDensityProblems.logdensity(default, x)
        end
    end
    reflections = split ? sum(b -> length(b.levels) > 1 ? size(b.effects, 1) : 0, rows.fixed.means) : 0
    fixture_csv(joinpath(dir, "orientation.csv"), [(-1)^reflections])
    for trial in 1:2
        control = rand(rng, n)
        x = 0.3randn(rng, d)
        adaptive = adaptive_centering_problem(rk, problem, BRM_AD; centeredness=control, kwargs...)
        expected_jac, expected_y = WarmupHMC.reparametrizer(adaptive)(copy(x))
        y, jac = invoke_kernel(kernels.map, x, control)
        @test y ≈ expected_y rtol=1e-12 atol=1e-12
        @test jac ≈ expected_jac rtol=1e-12 atol=1e-12
        @test invoke_kernel(kernels.from_model, y, control) ≈ x rtol=1e-12 atol=1e-12
        @test invoke_kernel(kernels.to_model, x, control) == y
        @test invoke_kernel(kernels.log_jacobian, x, control) == jac
        loc, ls = invoke_kernel(kernels.geometry, y)
        if isempty(rows.chains)
            target = [hasproperty(c, :target) ? c.target : rows.blocks[c.block].target for c in rows.cells]
            paired = split ? invoke_kernel(kernels.from_model, y, target) : y
            @test paired[kernels.indices] ≈ target .* loc .+
                (x[kernels.indices] .- control .* loc) .* exp.((target .- control) .* ls) rtol=1e-12 atol=1e-12
        else
            @test length(loc) == length(ls) == n
            # A change in one state share can move later states.
            expanded = [control; rand(rng, length(rows.chains))]
            other, delta = invoke_kernel(kernels.map, x, expanded)
            fixture_csv(joinpath(dir, "expanded$trial.csv"), expanded)
            fixture_csv(joinpath(dir, "independent$trial.csv"), other)
            @test other != y
            @test delta ≈ jac
            @test invoke_kernel(kernels.from_model, other, expanded) ≈ x
        end
        fixture_csv(joinpath(dir, "x$trial.csv"), x)
        fixture_csv(joinpath(dir, "control$trial.csv"), control)
        fixture_csv(joinpath(dir, "model$trial.csv"), y)
        fixture_csv(joinpath(dir, "geometry$trial.csv"), hcat(loc, ls))
        fixture_csv(joinpath(dir, "jac$trial.csv"), [jac])
        # Independently differentiate a quadratic model composed with BRM's
        # wrapper. This exercises the emitted map's gradient without sharing
        # the RK implementation or a model's own AD implementation. The
        # weights keep the quadratic of order one where a cell's map is
        # large, so the central difference stays well conditioned.
        weight = 1 ./ max.(1, abs.(y))
        reference(v) = begin
            lj, u = WarmupHMC.reparametrizer(adaptive)(copy(v))
            lj - sum(abs2, weight .* u) / 2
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
            if check_wrapper_default
                density(v) = begin
                    u, lj = invoke_kernel(kernels.map, v, control)
                    LogDensityProblems.logdensity(problem, u) + lj
                end
                direction = randn(rng, d)
                slope = (density(x + h * direction) - density(x - h * direction)) / (2h)
                @test slope ≈ sum(grad .* direction) rtol=1e-6 atol=1e-6
            end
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

@testset "Unsplit nested cells preserve the order of addition" begin
    scale = (; constant=0.0, linear=[], unit=[], bounded=[], simplex=[])
    block = (; target=0.0, log_scales=[scale], correlation=(; free=[], cpc=[]), mixing=[])
    cells = NamedTuple[]
    # Three nested intercepts with 2, 4 and 8 levels. Each parent has two children.
    for b in 1:3, g in 1:2^b
        i = length(cells) + 1
        containers = [2^j - 2 + cld(g, 2^(b-j)) for j in 1:b-1]
        location = (; coefficient=1, terms=[], walks=[], containers)
        push!(cells, (; cell=i, block=b, level_index=g, term=1, family=:ranef,
            effect=i + 1, conditioning=Int[], location))
    end
    k = centering_kernels((; blocks=fill(block, 3), cells))
    x, c = zeros(15), zeros(14)
    x[1], x[2], x[4] = 1.0, -1.0, 2.0^-55
    c[7] = 1.0
    # (1 - 1) + 2^-55 survives. Computing 1 + (-1 + 2^-55) loses it.
    y = invoke_kernel(k.to_model, x, c)
    loc, _ = invoke_kernel(k.geometry, y)
    @test loc[7] == 2.0^-55
    @test y[8] == -2.0^-55
    @test invoke_kernel(k.from_model, y, c) == x

    # With no containing cells, leave even the sign of a zero offset alone.
    pop = (; family=:pop, cell=1, block=1, effect=1, scale, location=(; constant=-0.0))
    single = centering_kernels((; blocks=[block], cells=[pop]))
    offset, _ = invoke_kernel(single.geometry, [1.0])
    @test signbit(only(offset))
end

@testset "Choose grouping means to match the BRM wrapper" begin
    data = (; g=["a","b","a","b","c","a","b","c","b"],
        h=["r","r","s","s","s","r","r","r","s"],
        unit=["a1","b1","a2","b2","c1","a1","b1","c2","b2"],
        y=randn(Xoshiro(14), 9))
    single = @brm data begin
        mu ~ 1 + (1 | g)
        y .~ Normal.(mu, 1.0)
    end
    one_group = check_brm_centering("means", single; check_wrapper_default=true, gradient=true)
    check_float32(one_group)
    per_level = check_brm_centering("per_level", single; block_means=false)
    @test isnothing(per_level.rows.fixed)
    # Both settings have the same controls. At the model's own controls the
    # per-level map is the identity, and the default is another map already.
    @test per_level.kernels.indices == one_group.kernels.indices
    let x = 0.3randn(Xoshiro(23), length(coordinate_names(per_level.rk.model.layout))),
        control = [c.c for c in per_level.rows.cells]
        @test invoke_kernel(per_level.kernels.to_model, x, control) ≈ x
        @test !isapprox(invoke_kernel(one_group.kernels.to_model, x, control), x)
    end
    # No population intercept can absorb the group's mean.
    unpaired = check_brm_centering("no_mean", @brm(data, begin
        mu ~ 0 + (1 | g)
        y .~ Normal.(mu, 1.0)
    end))
    @test isnothing(unpaired.rows.fixed)
    crossed = check_brm_centering("means_crossed", @brm(data, begin
        mu ~ 1 + (1 | g) + (1 | h)
        y .~ Normal.(mu, 1.0)
    end); check_wrapper_default=true, gradient=true)
    @test length(crossed.rows.fixed.means) == 2
    nested = check_brm_centering("means_nested", @brm(data, begin
        mu ~ 1 + (1 | g) + (1 | unit)
        y .~ Normal.(mu, 1.0)
    end); check_wrapper_default=true, gradient=true)
    @test any(c -> c.family === :ranef && !isempty(c.location.sums), nested.rows.cells)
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
    check_block_scores(correlated_case(df))
    check_brm_centering("nested_student", @brm df begin
        mu ~ 1 + t + (1 | band) + (1 + t | g)
        effect(mu, Intercept) ~ Normal(50, 20)
        ranef(:, g) ~ TDist(4.0)
        sd(:, g) ~ Exponential(5)
        y .~ Normal.(mu, se)
    end)
    check_brm_centering("known", @brm df begin
        mu ~ 1 + t + (1 + t | g)
        effect(mu, Intercept) ~ Normal(50, 20)
        sd(mu, g, Intercept) = 5.0
        sd(mu, g, t) = 0.7
        cor(:, g) = [1.0 0.3; 0.3 1.0]
        y .~ Normal.(mu, se)
    end)
    check_brm_centering("bounded", @brm df begin
        mu ~ 1 + t + (1 + t || g)
        effect(mu, Intercept) ~ Normal(50, 20)
        sd(mu, g, Intercept) ~ Uniform(0.0, 10.0)
        sd(mu, g, t) ~ truncated(Normal(0.0, 5.0); lower=0.1)
        y .~ Normal.(mu, se)
    end)
    check_brm_centering("stratified_factor", @brm df begin
        mu ~ 1 + t + factor(f) + (1 + t | gr(g, by=band))
        effect(mu, Intercept) ~ Normal(50, 20)
        sd(:, g) ~ Exponential(5)
        y .~ Normal.(mu, se)
    end)
end

# BRM 0.2.387's public rows: a random-effect location reads weighted terms
# (a factor level, covariates projected on the level's own design, a
# sum-to-zero walk's path scaled by its SD) and the cells of a zero-start
# `rw` walk, whose innovations come first as `:rw` cells. The data follow
# BRM's own cross-backend case for these rows.
function projected_walk_data()
    rng = Xoshiro(11)
    NT, NR = 24, 5
    near = repeat(Float64.(rand(rng, 0:1, NT)); inner=NR)
    (; trip=repeat(["t$(lpad(i, 2, '0'))" for i in 1:NT]; inner=NR),
       year=repeat([2021 + mod(i, 3) for i in 1:NT]; inner=NR),
       dtype=repeat([isodd(i) ? "a" : "b" for i in 1:NT]; inner=NR),
       near, pos=repeat(collect(1.0:NR), NT),
       lprev=near .+ 0.1 .* randn(rng, NT * NR), y=randn(rng, NT * NR))
end

@testset "BRM projected locations and rw walk cells" begin
    data = projected_walk_data()
    walk = check_brm_centering("projected_walk", @brm(data, begin
        sigma ~ Exponential(1)
        mu ~ 0 + factor(dtype) + near + lprev + (1 + pos || trip) + rw(year)
        y .~ Normal.(mu, sigma)
    end); gradient=true)
    cells = walk.rows.cells
    @test [c.family for c in cells[1:3]] == [:rw, :rw, :ranef]
    @test any(c -> !isempty(c.location.walks), cells)
    @test any(c -> any(a -> !isone(a.weight), c.location.terms), cells)
    check_float32(walk)
    centred = check_brm_centering("projected_sum_to_zero", @brm(data, begin
        sigma ~ Exponential(1)
        mu ~ 0 + factor(dtype) + near + lprev + (1 + pos || trip) + rw(year; sum_to_zero=true)
        y .~ Normal.(mu, sigma)
    end); gradient=true)
    @test any(c -> any(a -> a.log_scale != 0, c.location.terms), centred.rows.cells)
    @test !any(c -> c.family === :rw, centred.rows.cells)
end

@testset "BRM HSGP and field centering cells" begin
    check_hsgp_and_field_cells()
end

@testset "BRM centering maps in JAX against the native values" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if !BRM_EMIT
        @test_skip "set RKM_BRM_EMIT=1 to write the centering maps for JAX"
    elseif isempty(python)
        @test_skip "set RK_JAX_PYTHON to evaluate the emitted centering maps"
    else
        script = joinpath(@__DIR__, "brm_centering.py")
        command = addenv(`$python -B $script`, "RKM_BRM_OUTPUT" => BRM_OUTPUT)
        seconds = @elapsed passed = success(pipeline(command; stdout, stderr))
        println("test/brm_centering.py took ", round(seconds; digits=1), " s")
        @test passed
    end
end
