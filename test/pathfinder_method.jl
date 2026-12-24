module TestPathfinderMethod

# `pathfinder_method` and `importance_resampling_method` (`src/pathfinder.jl`). Every check is a closed form or a
# property of the mathematics: where the Gaussian of an iterate is the target itself, what the ratios of draws
# from any Gaussian must average to, and what systematic resampling takes. Nothing here compares digits with
# another implementation.
using Test, LinearAlgebra, Random, ReactiveKernelMethods
import ReactiveKernels
using ReactiveKernels: @kernel

include("optimization_targets.jl")

average(x) = sum(x) / length(x)
deviation(x) = sqrt(sum(abs2, x .- average(x)) / (length(x) - 1))

const DRAWS = 2000
const ELBO_DRAWS = 5
# The method for N coordinates and DRAWS draws on the interpreter and as compiled Julia, built once at its
# first use, so that a set which does not need it runs whatever becomes of the build.
const BUILT = Ref{Any}(nothing)
function path_ways()
    if isnothing(BUILT[])
        BUILT[] = ways(pathfinder(gaussian; position=zeros(N), control=spherical(1.0, MODE),
            rng=random_stream(0), n_draws=DRAWS, n_draws_elbo=ELBO_DRAWS))
    end
    BUILT[]
end

# The cumulative sums of weights, added in their order.
function running_sums(weights)
    sums = similar(weights)
    total = zero(eltype(weights))
    for (k, weight) in enumerate(weights)
        total += weight
        sums[k] = total
    end
    sums
end

@testset "the Gaussian of a spherical Gaussian is the target, and its ELBO the log of the integral" begin
    # ℓ = -‖θ - m‖² / 2v: one pair gives the inverse Hessian v I, so from the first iterate on the Gaussian is
    # N(m, v I), which is the target. Every draw then has the same ratio, the integral (2πv)^(N/2) of exp ℓ.
    v = 0.25
    control = spherical(v, MODE)
    log_integral = N * log(2π * v) / 2
    for (way, run) in enumerate(path_ways())
        out = run((; position=START, control, rng=random_stream(way)))
        @test out.converged
        @test out.best_iteration >= 1
        @test out.mean ≈ MODE rtol = 1e-10
        @test out.spread ≈ fill(v, N) rtol = 1e-10
        @test out.elbo ≈ log_integral rtol = 1e-10
        @test out.log_ratios ≈ fill(log_integral, DRAWS) rtol = 1e-9
        @test out.effective_size ≈ DRAWS rtol = 1e-6
        # Every draw takes N normal numbers: ELBO_DRAWS at each iterate, then the draws, then one uniform.
        @test out.rng == (; key=way, counter=(out.iterations * ELBO_DRAWS + DRAWS) * N + 1)
        # (φ - m) / √v are standard normal numbers.
        z = (out.draws .- MODE) ./ sqrt(v)
        @test maximum(abs, sum(z; dims=2) ./ DRAWS) < 5 / sqrt(DRAWS)
        @test maximum(abs, z * z' ./ DRAWS - I) < 5 * sqrt(2 / DRAWS)
        @test issorted(out.resampled) && all(in(1:DRAWS), out.resampled)
    end
end

@testset "a path that cannot leave its first point" begin
    # A standard normal density around m, a start one unit away, a first trial of 8 units and one trial: the
    # search finds no step. The Gaussian is then N(θ + g, I), which is the target here, with the ELBO -∞.
    control = spherical(1.0, MODE)
    start = MODE .+ [1.0, 0.0, 0.0, 0.0, 0.0]
    for (way, run) in enumerate(path_ways())
        out = run((; position=start, control, rng=random_stream(way), first_step=8.0, max_trials=1))
        @test out.iterations == 0 && !out.converged
        @test out.position == start
        @test out.best_iteration == 0 && out.elbo == -Inf
        @test out.mean ≈ MODE rtol = 1e-14
        @test out.spread == ones(N)
        @test out.log_ratios ≈ fill(N * log(2π) / 2, DRAWS) rtol = 1e-9
        @test out.rng == (; key=way, counter=DRAWS * N + 1)
        @test out.finite
        # Two other paths have no iterate after their first point: one that starts at the maximum, where the
        # gradient test holds, and one that may take no iteration. Both keep the same kind of Gaussian.
        top = run((; position=MODE, control, rng=random_stream(way)))
        @test top.converged && top.finite && top.iterations == 0
        @test top.best_iteration == 0 && top.elbo == -Inf
        @test top.mean == MODE && top.spread == ones(N)
        none = run((; position=start, control, rng=random_stream(way), max_iterations=0))
        @test !none.converged && none.finite && none.iterations == 0
        @test none.best_iteration == 0 && none.elbo == -Inf
        @test none.mean ≈ MODE rtol = 1e-14
    end
end

@testset "a correlated Gaussian: the ratios of the draws give its integral, mean and covariance" begin
    # Whatever Gaussian q the path ends with, draws φ from it with the ratios r = ℓ(φ) - log q(φ) satisfy
    # E exp r = ∫ exp ℓ, and weighted by exp r they have the target's mean and covariance. The mean of r is the
    # ELBO, which is below the log of the integral by KL(q ‖ p).
    P = Matrix(correlated(N))
    covariance = inv(P)
    control = model(P, MODE)
    log_integral = (N * log(2π) - logdet(P)) / 2
    elbo_draws = 25
    for (way, run) in enumerate(path_ways())
        out = run((; position=START, control, rng=random_stream(10 + way), n_draws_elbo=elbo_draws,
            gradient_tolerance=1e-10, relative_tolerance=0.0))
        @test out.converged && out.best_iteration >= 1
        ratios = out.log_ratios
        noise = deviation(ratios)
        # The ELBO, estimated twice: at the best iterate, and by the draws.
        @test average(ratios) <= log_integral + 5 * noise / sqrt(DRAWS)
        @test out.elbo <= log_integral + 10 * noise / sqrt(elbo_draws)
        @test out.elbo >= average(ratios) - 10 * noise * sqrt(1 / DRAWS + 1 / elbo_draws)
        # The Gaussian that is kept is none of the first three of the path. A rule that kept the smallest ELBO would
        # return the first. The path has 26 iterates, and by the closed form KL(q ‖ p) is 7.7, 5.8 and 2.1 at the
        # first three and below 0.63 at every later one. The bound is no closer than that: 25 draws do not tell the
        # later Gaussians apart, and over 20,000 streams the difference was above 0.1 for one in four and below 0.71
        # for all.
        @test log_integral - average(ratios) < 1
        # The integral.
        weights = exp.(ratios .- log_integral)
        @test abs(average(weights) - 1) < 5 * deviation(weights) / sqrt(DRAWS)
        # The weighted draws, with the effective size of their weights as the size of the sample.
        effective = sum(weights)^2 / sum(abs2, weights)
        scale(i, j, n) = sqrt((covariance[i, i] * covariance[j, j] + covariance[i, j]^2) / n)
        centred = out.draws .- MODE
        weighted_mean = centred * weights ./ sum(weights)
        weighted_covariance = centred * Diagonal(weights) * centred' ./ sum(weights)
        @test all(abs(weighted_mean[i]) < 5 * sqrt(covariance[i, i] / effective) for i in 1:N)
        @test all(abs(weighted_covariance[i, j] - covariance[i, j]) < 5 * scale(i, j, effective) for i in 1:N, j in 1:N)
        # The method's own weights and its resampled draws.
        @test sum(exp, out.log_weights) ≈ 1
        @test out.effective_size ≈ 1 / sum(abs2, exp.(out.log_weights))
        resampled = centred[:, out.resampled]
        effective = out.effective_size
        @test all(abs(average(resampled[i, :])) < 6 * sqrt(covariance[i, i] / effective) for i in 1:N)
        @test all(abs(dot(resampled[i, :], resampled[j, :]) / DRAWS - covariance[i, j]) < 6 * scale(i, j, effective)
            for i in 1:N, j in 1:N)
        @info("Pathfinder on a correlated Gaussian in $N coordinates", out.iterations, out.evaluations,
            out.best_iteration, divergence = log_integral - average(ratios), out.pareto_shape, out.effective_size)
    end
    # The interpreter and compiled Julia compute the same draws from the same stream.
    interpreted, compiled = (run((; position=START, control, rng=random_stream(7), max_iterations=3)) for run in path_ways())
    @test interpreted.iterations == compiled.iterations == 3
    @test interpreted.rng == compiled.rng
    @test interpreted.draws ≈ compiled.draws rtol = 1e-8
    @test interpreted.log_ratios ≈ compiled.log_ratios rtol = 1e-8 atol = 1e-8
end

@testset "what the path takes as its first inverse Hessian, and what the Gaussians take" begin
    # `scalar_path` names the path's and `first_inverse_hessian` the Gaussians'. The path is then that of
    # `lbfgs_method` with the same rule, call for call, since no draw moves it. The scalar rule gives the Gaussians
    # one number in every coordinate, the diagonal rule gives them a diagonal. What holds of the ratios of draws
    # from any Gaussian holds in each setting: their mean is at most the log of the integral, and exp of them
    # averages to the integral.
    P = Matrix(correlated(N))
    control = model(P, MODE)
    log_integral = (N * log(2π) - logdet(P)) / 2
    draws = 1000
    tolerances = (; gradient_tolerance=1e-10, relative_tolerance=0.0)
    alone = Dict(rule => kept(run!(lbfgs(gaussian; position=zeros(N), control, first_inverse_hessian=rule);
        position=START, tolerances...)) for rule in (:scalar, :diagonal))
    # The paper's pair, which is the default, the diagonal for both, and the scalar for both.
    for (first_inverse_hessian, scalar_path) in ((:diagonal, true), (:diagonal, false), (:scalar, true))
        path = pathfinder(gaussian; position=zeros(N), control, rng=random_stream(0), n_draws=draws,
            first_inverse_hessian, scalar_path)
        out = kept(run!(path; position=START, rng=random_stream(30), n_draws_elbo=25, tolerances...))
        ascent = alone[scalar_path ? :scalar : first_inverse_hessian]
        @test out.converged && ascent.converged
        @test (out.iterations, out.evaluations) == (ascent.iterations, ascent.evaluations)
        @test out.position ≈ ascent.position rtol = 1e-12
        @test out.best_iteration >= 1
        @test all(==(out.spread[1]), out.spread) == (first_inverse_hessian === :scalar)
        ratios = out.log_ratios
        @test average(ratios) <= log_integral + 5 * deviation(ratios) / sqrt(draws)
        weights = exp.(ratios .- log_integral)
        @test abs(average(weights) - 1) < 5 * deviation(weights) / sqrt(draws)
        @info("Pathfinder's settings of the first inverse Hessian", first_inverse_hessian, scalar_path, out.iterations,
            out.evaluations, out.best_iteration, divergence = log_integral - average(ratios), out.pareto_shape)
    end
    @test_throws "first_inverse_hessian is :diagonal or :scalar" pathfinder(gaussian; position=zeros(N),
        rng=random_stream(0), first_inverse_hessian=:dense)
end

@testset "importance resampling takes each draw in proportion to its weight" begin
    draws = 4000
    # Draws from N(0, 4) for the target N(0, 1): the ratio is 2 exp(-3x² / 8).
    proposal = 2 .* randn(Xoshiro(20261223), draws)
    log_ratios = log(2) .- 3 .* proposal .^ 2 ./ 8
    again = importance_resampling_method(; log_ratios, rng=random_stream(0))
    prepared = prepare_julia(again)
    for (way, run) in enumerate(ways(again, prepared))
        out = run((; rng=random_stream(way)))
        # The weights are those of the package's own smoothing, and the size is Kish's of these weights.
        log_weights, shape = psis_log_weights(log_ratios, draws)
        @test out.log_weights ≈ log_weights rtol = 1e-12
        @test out.pareto_shape ≈ shape rtol = 1e-12
        @test out.effective_size ≈ kish_effective_size(log_weights, draws) rtol = 1e-12
        @test out.effective_size ≈ 1 / sum(abs2, exp.(out.log_weights))
        # E w² = 4 / √7 for these ratios, so the effective size is √7 / 4 of the draws.
        @test out.effective_size / draws ≈ sqrt(7) / 4 atol = 0.05
        # One uniform number u: resampled draw i is the first at which the cumulative weight reaches (u + i - 1) / M.
        @test out.rng == (; key=way, counter=1)
        weights = exp.(out.log_weights)
        u = ReactiveKernels.random_uniform(way, 0)
        cumulative = running_sums(weights)
        @test out.resampled == [min(draws, searchsortedfirst(cumulative, (u + i - 1) / draws)) for i in 1:draws]
        @test issorted(out.resampled)
        taken = [count(==(k), out.resampled) for k in 1:draws]
        @test all(floor.(draws .* weights .- 1e-9) .<= taken .<= ceil.(draws .* weights .+ 1e-9))
        # The resampled draws have the target's mean 0 and variance 1.
        resampled = proposal[out.resampled]
        @test abs(average(resampled)) < 5 / sqrt(out.effective_size)
        @test abs(average(abs2.(resampled)) - 1) < 5 * sqrt(2 / out.effective_size)
        # Equal ratios: every draw once.
        even = run((; log_ratios=zeros(draws), rng=random_stream(way)))
        @test even.resampled == 1:draws
        @test even.effective_size ≈ draws
    end
    # A Julia generator at the call gives the resampling one key, and the one uniform number is draw 0 of it.
    generator, reference = Xoshiro(13), Xoshiro(13)
    @test transition!(prepared, generator).rng == random_stream(rand(reference, Int64), 1)
    @test generator == reference
    # The smoothing, the weights and the resampling of the compiled method allocate nothing.
    allocated(prepared, rng) = @allocated transition!(prepared; rng)
    allocated(prepared, random_stream(3))
    @test allocated(prepared, random_stream(3)) == 0
    @test_throws "log_ratios needs at least one draw" importance_resampling_method(; log_ratios=Float64[], rng=random_stream(0))
    @test_throws "needs a stream" importance_resampling_method(; log_ratios=zeros(3), rng=nothing)
end

@testset "a call runs the smoothing once: one statement gives the weights and their Pareto shape" begin
    # Compiled Julia and JAX trace the smoothing into steps, so no call of it is left to count when a method runs.
    # What a method runs are the statements of its kernel, and these are counted.
    for kernel in (ReactiveKernelMethods._importance_weights, ReactiveKernelMethods._pathfinder_weights)
        results = [[value.name for value in entry.recipe.outputs] for entry in ReactiveKernels.recipe_inventory(kernel)]
        @test filter(names -> :log_weights in names || :pareto_shape in names, results) ==
            [[:log_weights, :pareto_shape]]
    end
end

# A density that is finite at the one point `control` and -∞ at every other, with the gradient of a standard normal
# density everywhere: a path from that point finds no step, and no draw of its Gaussian has a density.
point_mass(x, control) = (x == control ? -dot(x, x) / 2 : -Inf), -x

@testset "ratios that are no numbers, or that are all -Inf, have no weights" begin
    again = importance_resampling_method(; log_ratios=zeros(4), rng=random_stream(0))
    for run in ways(again)
        # A -Inf among finite ratios is a weight of zero, and its draw is never taken. Four draws are fewer than
        # the smoothing needs, so the three other weights are a third each.
        out = run((; log_ratios=[0.0, -Inf, 0.0, 0.0], rng=random_stream(1)))
        @test out.log_weights[2] == -Inf
        @test out.log_weights[[1, 3, 4]] ≈ fill(-log(3), 3) rtol = 1e-14
        @test out.effective_size ≈ 3 rtol = 1e-14
        @test !(2 in out.resampled) && issorted(out.resampled)
        # A NaN or +Inf is no ratio, and of ratios that are all -Inf no draw has a weight.
        @test_throws "log_ratios holds a NaN or +Inf" run((; log_ratios=[0.0, NaN, 1.0, 2.0], rng=random_stream(1)))
        @test_throws "log_ratios holds a NaN or +Inf" run((; log_ratios=[0.0, Inf, 1.0, 2.0], rng=random_stream(1)))
        @test_throws "log_ratios are all -Inf" run((; log_ratios=fill(-Inf, 4), rng=random_stream(1)))
        # The refused call leaves the method as it was.
        @test run((; log_ratios=zeros(4), rng=random_stream(1))).resampled == 1:4
        # The number of draws is that of the build. The interpreter runs on the `resampled` of the build, and with
        # two ratios for this method of four it returned `[1, 2, 0, 0]`. Both ways refuse the call at its entry
        # and name the input.
        short = (; log_ratios=zeros(2), rng=random_stream(1))
        @test_throws DimensionMismatch("`log_ratios` has the axes (Base.OneTo(2),), and the method is built for " *
            "the axes (Base.OneTo(4),); build a method for each size") run(short)
        @test_throws "`log_ratios` has the axes (Base.OneTo(5),)" run((; log_ratios=zeros(5), rng=random_stream(1)))
        @test run((; log_ratios=zeros(4), rng=random_stream(1))).resampled == 1:4
    end
    # From 25 draws on, the largest fifth of the ratios is smoothed. Where fewer ratios are finite than that tail
    # is long, the tail reaches draws with -Inf, and smoothing it gave each of them a quantile of the fit as its
    # weight: one such draw of 30 ratios with 5 finite, four of 100 with 16 finite. Such a tail is not smoothed,
    # so the weights are the finite ratios normalized. The function of the weights alone, which the method calls.
    for (n, finite) in ((30, 5), (100, 16))
        log_ratios = fill(-Inf, n)
        log_ratios[(1:finite) .* (n ÷ finite)] = -3 .* (1:finite) ./ finite
        inside = log_ratios .> -Inf
        log_weights, shape = psis_log_weights(log_ratios, n)
        @test all(==(-Inf), log_weights[.!inside])
        @test log_weights[inside] ≈ log_ratios[inside] .- log(sum(exp, log_ratios[inside])) rtol = 1e-14
        @test shape == Inf
    end
    # With fewer than 25 draws the tail would have fewer than five, and with 25 to 29 the first quartile of its
    # five is the smallest, of which the fit makes no shape. Neither is smoothed, and neither shape is one of a
    # bad sample. From 30 draws on the same ratios are smoothed.
    for (n, unfitted) in ((24, isinf), (25, isnan), (29, isnan))
        few = -abs2.(1:n) ./ 24
        log_weights, shape = psis_log_weights(few, n)
        @test unfitted(shape) && !(shape <= 0.7)
        @test log_weights ≈ few .- log(sum(exp, few)) rtol = 1e-14
    end
    @test isfinite(last(psis_log_weights(-abs2.(1:30) ./ 24, 30)))
    small = run!(pathfinder(gaussian; position=zeros(N), control=model(Matrix(correlated(N)), MODE),
        rng=random_stream(0), n_draws=24); rng=random_stream(1))
    @test small.pareto_shape == Inf
    @test small.log_weights ≈ small.log_ratios .- log(sum(exp, small.log_ratios)) rtol = 1e-12
    # A tail of finite ratios alone is smoothed as before, also where every ratio below it is -Inf.
    exact = fill(-Inf, 30)
    exact[5:5:30] = -3 .* (1:6) ./ 6
    smoothed, fitted = psis_log_weights(exact, 30)
    @test isfinite(fitted) && all(==(-Inf), smoothed[exact .== -Inf])
    @test !isapprox(smoothed[5:5:30], exact[5:5:30] .- log(sum(exp, exact[5:5:30])); rtol=1e-6)
    # Pathfinder comes to the last case by itself where no draw of its Gaussian has a finite density, and says so in
    # words of its own: its caller gave no `log_ratios`. On the interpreter alone: the refusal has the form of
    # the resampling's above, which ran both ways, and the other sets run Pathfinder's weights in compiled Julia.
    stuck = pathfinder(point_mass; position=[1.0, 0.0], control=[1.0, 0.0], rng=random_stream(0), n_draws=4,
        max_trials=1)
    @test_throws "no draw of the kept Gaussian has a finite log density" run!(stuck; rng=random_stream(1))
end

@testset "a start that is drawn, and what the constructor refuses" begin
    v = 4.0
    control = spherical(v, MODE)
    path = pathfinder(gaussian; position=zeros(N), control, rng=random_stream(0), n_draws=200, init_radius=2)
    for (way, run) in enumerate(ways(path))
        out = run((; rng=random_stream(20 + way)))
        @test out.finite && out.tries == 1
        @test out.converged
        @test out.elbo ≈ N * log(2π * v) / 2 rtol = 1e-10
        @test out.mean ≈ MODE rtol = 1e-10
        # N uniform numbers for the start come before the draws.
        @test out.rng.counter == N + (out.iterations * ELBO_DRAWS + 200) * N + 1
        # The path begins at the draw and not at the position of the build: without an iteration it ends there, and
        # its Gaussian is N(θ + g, I) at the draw θ.
        drawn = uniform_start(20 + way, 0)
        still = run((; rng=random_stream(20 + way), max_iterations=0))
        @test still.best_iteration == 0 && still.position == drawn
        @test still.mean ≈ drawn .+ last(gaussian(drawn, control)) rtol = 1e-14
        @test still.rng.counter == N + 200 * N + 1
    end
    # A Julia generator at the call gives the path one key for its start and its draws.
    generator, reference = Xoshiro(14), Xoshiro(14)
    given = run!(path, generator)
    @test given.rng == random_stream(rand(reference, Int64), N + (given.iterations * ELBO_DRAWS + 200) * N + 1)
    @test generator == reference
    @test_throws "n_draws must be at least one" pathfinder(gaussian; position=zeros(N), rng=random_stream(0), n_draws=0)
    @test_throws "n_draws_elbo must be at least one" pathfinder(gaussian; position=zeros(N), rng=random_stream(0),
        n_draws_elbo=0)
    # A call refuses what the constructor refuses, in the same words, on the interpreter and in compiled Julia.
    for run in path_ways()
        @test_throws "n_draws_elbo must be at least one" run((; rng=random_stream(1), n_draws_elbo=0))
        @test_throws "max_trials must be at least one" run((; rng=random_stream(1), max_trials=0))
        @test_throws "`n_draws_elbo` is 1.5, of type Float64" run((; rng=random_stream(1), n_draws_elbo=1.5))
        # The number of pairs is fixed where the method is built: a call that names it is refused by name.
        @test_throws "no input of this method: `history_length`" run((; rng=random_stream(1), history_length=20))
        # A position of another length than the build's is refused at the entry, by name.
        @test_throws "`position` has the axes (Base.OneTo($(N + 1)),)" run((; rng=random_stream(1),
            position=zeros(N + 1)))
    end
    @test_throws "Pathfinder needs a stream" pathfinder(gaussian; position=zeros(N), rng=nothing)
    @test_throws "a stream draws 64-bit numbers" pathfinder(gaussian; position=zeros(Float32, N), rng=random_stream(0))
end

# A value of a call as Python source: a number of NumPy's own type, an array in rows, and a stream, an entry or
# a result as a dictionary by name. An entry also holds the storage that the method declares, under names that
# are no Python identifiers, so every name is a string.
python_number(x::Bool) = x ? "True" : "False"
python_number(x::Integer) = string(x)
python_number(x::AbstractFloat) =
    isfinite(x) ? repr(Float64(x)) : "float('$(isnan(x) ? "nan" : x > 0 ? "inf" : "-inf")')"
python_type(::Type{Bool}) = "np.bool_"
python_type(::Type{<:Integer}) = "np.int64"
python_type(::Type{Float32}) = "np.float32"
python_type(::Type{Float64}) = "np.float64"
python(x::Number) = python_type(typeof(x)) * "(" * python_number(x) * ")"
python(x::AbstractArray{T}) where {T} = "np.array([" *
    join(python_number.(vec(permutedims(x, ndims(x):-1:1))), ", ") * "], dtype=$(python_type(T))).reshape($(size(x)))"
python(x::Tuple) = "(" * join((python(v) * "," for v in x), " ") * ")"
python(x::NamedTuple) = "{" * join(("\"$k\": $(python(v))" for (k, v) in pairs(x)), ", ") * "}"

# A case of a JAX module: the method, the inputs of one call and what Julia returned for them. A tuple of calls with
# the tuple of their results is one call of `jax.vmap` with a lane for each.
jax_case(method, inputs, result=run!(method; inputs...)) = (method, inputs, kept(result))
# Writes the module and the line of a case, and says whether both could be made. A module that cannot be emitted is
# logged and fails by itself, so the cases beside it run.
function wrote_jax_case(io, dir, name, make)
    line = try
        method, inputs, expected = make()
        write(joinpath(dir, name * ".py"), jax_source(method))
        entry(call) = merge(method.inputs, call)
        python(inputs isa Tuple ? map(entry, inputs) : entry(inputs)) * ", " * python(expected)
    catch err
        @error "the JAX case $name was not made" exception = (err, catch_backtrace())
        return false
    end
    println(io, "    (", repr(name), ", ", line, "),")
    true
end
# A text that is a `String` says nothing of its values. Each JAX module runs in one Python process and is held to
# what Julia returns for the same inputs, floats within the tolerance of `test/optimization_jax.py` and everything
# else exactly. `cases` are pairs of a module's name and a function that makes its case (`jax_case`), which is
# called only where `RK_JAX_PYTHON` names a Python.
function holds_jax_values(cases...)
    python_command = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python_command)
        @test_skip "set RK_JAX_PYTHON to run the emitted modules"
    else
        mktempdir() do dir
            open(joinpath(dir, "optimization_cases.py"), "w") do io
                println(io, "import numpy as np\nCASES = [")
                for (name, make) in cases
                    @test wrote_jax_case(io, dir, name, make)
                end
                println(io, "]")
            end
            script = joinpath(@__DIR__, "optimization_jax.py")
            @test success(pipeline(`$python_command $script $dir`; stdout, stderr))
        end
    end
end

# Before the set of Pathfinder, and with a Python process of its own: what these checks say of the resampling and
# of `lbfgs_method` then does not hang on Pathfinder.
@testset "the forms of importance resampling, and the values of the JAX modules beside Pathfinder's" begin
    again = importance_resampling_method(; log_ratios=zeros(50), rng=random_stream(0))
    holds_forms(:importance_resampling, again)
    # Each module against the interpreter. The target is a kernel, so a module holds it with the method. Three
    # iterations: no end of a path then hangs on a last digit.
    P = Matrix(correlated(3))
    climb = (; position=[1.0, -2.0, 0.5], max_iterations=3)
    single = (; climb..., position=Float32.(climb.position))
    # A stream whose first try is outside the target's support, so the loop of a start that is drawn runs.
    again_drawn = random_stream(findfirst(key -> uniform_start(key, 0; n=3)[1] < -1, 1:100))
    # Up to a constant, the ratios of draws from N(0, 4) for the target N(0, 1). The ten largest are smoothed.
    log_ratios = -3 .* randn(Xoshiro(20261224), 50) .^ 2 ./ 2
    holds_jax_values(
        "lbfgs" => () -> jax_case(lbfgs(quadratic; position=ones(3), control=P), climb),
        "lbfgs_single" => () -> jax_case(lbfgs(quadratic; position=ones(Float32, 3), control=Float32.(P)), single),
        "finite_start" => () -> jax_case(finite_start(cut_quadratic; position=ones(3), control=P,
            rng=random_stream(0)), (; rng=again_drawn)),
        "lbfgs_drawn" => () -> jax_case(lbfgs(cut_quadratic; position=ones(3), control=P, rng=random_stream(0),
            init_radius=2), (; rng=again_drawn, max_iterations=3)),
        "resampling" => () -> jax_case(again, (; log_ratios, rng=random_stream(3))))
end

@testset "the forms of Pathfinder, a compiled call that allocates nothing, and the values of its JAX module" begin
    # The target is a kernel here, so each form holds it with the method.
    P = Matrix(correlated(3))
    path = pathfinder(quadratic; position=ones(3), control=P, rng=random_stream(0), n_draws=50)
    prepared = prepare_julia(path)
    for run in ways(path, prepared)
        out = run((; rng=random_stream(5)))
        @test out.converged && out.best_iteration >= 1
        @test all(isfinite, out.draws) && all(isfinite, out.log_ratios)
        @test average(out.log_ratios) <= (3 * log(2π) - logdet(P)) / 2 + 5 * deviation(out.log_ratios) / sqrt(50) + 1e-12
    end
    holds_forms(:pathfinder, path)
    # One compiled call: the path, a Gaussian and its ELBO at every iterate, 50 draws, their smoothed weights and
    # the resampling. A target that is a Julia function allocates what that function allocates.
    allocated(prepared, rng) = @allocated transition!(prepared; rng)
    allocated(prepared, random_stream(3))
    @test allocated(prepared, random_stream(3)) == 0
    # Pathfinder with its mean, its draws from the stream and their resampling, against compiled Julia. Three
    # iterations: no end of a path then hangs on a last digit.
    approximate = (; position=[1.0, -2.0, 0.5], rng=random_stream(5), max_iterations=3)
    # Two paths as the lanes of one `jax.vmap`. The second starts at the maximum and ends before its first iteration.
    # JAX goes on computing for it while the first runs, with a direction of zero, and nothing of that may raise or
    # reach a result.
    lanes = (approximate, (; approximate..., position=zeros(3), rng=random_stream(6)))
    holds_jax_values(
        "pathfinder" => () -> jax_case(path, approximate, transition!(prepared; approximate...)),
        "pathfinder_lanes" => () -> (path, lanes, map(lane -> kept(transition!(prepared; lane...)), lanes)))
end

end
