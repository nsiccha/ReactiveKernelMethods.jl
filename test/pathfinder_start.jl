module TestPathfinderStart

# `pathfinder_start_method` (`src/pathfinder.jl`): a start for a chain from the best of several paths. Every check is
# a closed form or a property of the target. How its starts are distributed beside those of WarmupHMC is no matter of
# this file.
using Test, LinearAlgebra, Random, ReactiveKernelMethods
import ReactiveKernelsJAX
import ReactiveKernels
using ReactiveKernels: @kernel

include("optimization_targets.jl")

average(x) = sum(x) / length(x)

# The method for N coordinates on the interpreter and as compiled Julia, from drawn points and from a given one. Each
# is built once at its first use, so that a set which does not need it runs whatever becomes of the build.
const DRAWN = Ref{Any}(nothing)
const GIVEN = Ref{Any}(nothing)
function start_ways(built; settings...)
    if isnothing(built[])
        built[] = ways(chain_start(gaussian; position=zeros(N), control=spherical(1.0, MODE), rng=random_stream(0),
            settings...))
    end
    built[]
end
drawn_ways() = start_ways(DRAWN)
given_ways() = start_ways(GIVEN; init_radius=nothing)

@testset "the start from a spherical Gaussian is a draw from it, with its variances" begin
    # One pair gives the target itself, as test/pathfinder_method.jl says, so every Gaussian of a path is the target.
    v = 0.25
    control = spherical(v, MODE)
    for (way, run) in enumerate(drawn_ways())
        out = run((; control, rng=random_stream(way)))
        @test out.usable && out.batches == 1 && out.refused == 0
        @test out.inverse_mass ≈ fill(v, N) rtol = 1e-10
        @test out.elbo ≈ N * log(2π * v) / 2 rtol = 1e-10
        @test out.rng.key == way
    end
    # Of one path with one iterate, whose Gaussian is the only one: among equal ELBOs the last digit chooses, and it
    # prefers some draws to others.
    _, compiled = drawn_ways()
    z = reduce(hcat, [(compiled((; control, rng=random_stream(key), n_paths=1, max_iterations=1)).position .- MODE) ./
        sqrt(v) for key in 1:400])
    @test abs(average(z)) < 5 / sqrt(length(z))
    @test abs(average(z .^ 2) - 1) < 5 * sqrt(2 / length(z))
    # The calls of the model, counted: the first points, the searches and the draws of all paths.
    calls = Ref(0)
    counted(x, control) = (calls[] += 1; gaussian(x, control))
    method = chain_start(counted; position=zeros(N), control, rng=random_stream(0))
    calls[] = 0
    @test run!(method; rng=random_stream(3)).evaluations == calls[] > 4
end

# Two spherical Gaussians with the standard deviation 0.1 around ones and around minus ones, the second with e^-20 of
# the first one's mass. A path climbs to the nearer one, whose ELBO is the log of its integral.
function two_modes(x, control)
    a = -sum(abs2, x .- 1) / 0.02
    b = -sum(abs2, x .+ 1) / 0.02 - 20
    top = max(a, b)
    p, q = exp(a - top), exp(b - top)
    total = p + q
    top + log(total), .-(p .* (x .- 1) .+ q .* (x .+ 1)) ./ (0.01 * total)
end

@testset "the start is that of the path with the largest ELBO" begin
    method = chain_start(two_modes; position=zeros(N), rng=random_stream(0))
    heavy = N * log(2π * 0.01) / 2
    light = 0
    for key in 1:6
        # The four paths one at a time, each on the stream that the one before it left.
        rng = random_stream(key)
        paths = map(1:4) do _
            out = kept(run!(method; rng, n_paths=1, max_batches=1))
            rng = out.rng
            out
        end
        light += count(path -> abs(path.elbo - heavy + 20) < 0.1, paths)
        best = paths[argmax([path.usable ? path.elbo : -Inf for path in paths])]
        out = run!(method; rng=random_stream(key))
        @test out.position == best.position && out.inverse_mass == best.inverse_mass && out.elbo == best.elbo
        @test out.evaluations == sum(path -> path.evaluations, paths)
        @test out.rng == rng
        # A path that ended at the light mode does not win against one that found the heavy one.
        if any(path -> abs(path.elbo - heavy) < 0.1, paths)
            @test all(>(0), out.position)
        end
    end
    # Without a path at the light mode the check above would say nothing.
    @test light > 0
end

# The covariances of the Gaussians at the iterates `x[2], x[3], ...` of a path on ℓ = -xᵀPx / 2, each formed as a
# matrix: the diagonal rule of Gilbert and Lemaréchal from pair to pair, and the BFGS updates of that diagonal by all
# pairs so far.
function path_covariances(P, x)
    n = length(first(x))
    pairs = [(x[k + 1] .- x[k], P * (x[k + 1] .- x[k])) for k in 1:(length(x) - 1)]
    spread = ones(n)
    map(eachindex(pairs)) do k
        s, y = pairs[k]
        curve, a, c = dot(s, y), dot(y, spread .* y), dot(s, s ./ spread)
        spread = 1 ./ (a ./ (curve .* spread) .+ y .^ 2 ./ curve .- a .* s .^ 2 ./ (curve .* c .* spread .^ 2))
        foldl(pairs[1:k]; init=Matrix(Diagonal(spread))) do H, (s, y)
            left = I - s * y' / dot(s, y)
            left * H * left' + s * s' / dot(s, y)
        end
    end
end

@testset "the metric is the diagonal of the Gaussian's covariance" begin
    P = Matrix(correlated(N))
    start = [1.0, -2.0, 0.5, 1.0, 0.0]
    control = model(P, zeros(N))
    # The iterates of the path, each as the end of a path of so many iterations. The method that returns them takes
    # the same path from the same point.
    path = pathfinder(gaussian; position=start, control, rng=random_stream(0), n_draws=30)
    iterates = [start, (run!(path; max_iterations=k).position for k in 1:4)...]
    expected = map(diag, path_covariances(P, iterates))
    for run in given_ways()
        # The ELBO draws choose the iterate, so the metric is the diagonal at one of the four.
        chosen = map(1:20) do key
            out = run((; position=start, control, rng=random_stream(key), max_iterations=4))
            @test out.usable && out.batches == 1
            errors = [maximum(abs, out.inverse_mass ./ variances .- 1) for variances in expected]
            @test minimum(errors) < 1e-8
            argmin(errors)
        end
        # With one pair the product of the factors has one of them, and the terms between factors are not asked.
        @test count(>=(3), chosen) >= 3
    end
end

nowhere(x, control) = NaN, -x

@testset "a given point: at a maximum, near one, and outside of the support" begin
    # The point is `away` standard deviations from the maximum, and the scales are far apart.
    scales = [0.01, 1.0, 100.0, 1.0, 1.0]
    control = model(diagm(1 ./ scales .^ 2), zeros(N))
    _, compiled = given_ways()
    for away in (0.01, 0.1, 1.0)
        for key in 1:50
            direction = randn(Xoshiro(key), N)
            position = away .* scales .* direction .* sqrt(N) ./ norm(direction)
            out = compiled((; position, control, rng=random_stream(key)))
            @test out.usable && out.batches == 1
            @test maximum(abs, out.position ./ scales) < 7
        end
    end
    v = 0.25
    control = spherical(v, MODE)
    for (way, run) in enumerate(given_ways())
        # A path from the maximum has no second iterate. The next one starts 0.05 z away and finds the target.
        out = run((; position=MODE, control, rng=random_stream(way)))
        @test out.usable && out.batches == 2
        @test maximum(abs, out.position .- MODE) < 7 * sqrt(v)
        @test out.inverse_mass ≈ fill(v, N) rtol = 1e-6
        # No path has a second iterate: the chain starts at the point itself with a unit metric.
        out = run((; position=START, control, rng=random_stream(way), max_iterations=0))
        @test out.usable && out.batches == 3 && out.evaluations == 3
        @test out.position == START && out.inverse_mass == ones(N) && out.elbo == -Inf
        # A point that is not finite is no start, and no path runs from it.
        rng = random_stream(way, 7)
        out = run((; position=fill(NaN, N), control, rng))
        @test !out.usable && out.batches == 0 && out.evaluations == 0
        @test out.rng == rng
        @test out.inverse_mass == ones(N) && out.elbo == -Inf
    end
    # Nor is one without a finite density, and the result says so.
    out = run!(chain_start(nowhere; position=START, init_radius=nothing, rng=random_stream(0)); rng=random_stream(1))
    @test !out.usable && out.batches == 1 && out.evaluations == 1
    @test out.position == START && out.inverse_mass == ones(N) && out.elbo == -Inf
    # A target that does not read a coordinate has a finite density where that one is a NaN. That is no start either.
    first_alone(x, control) = -x[1]^2 / 2, [-x[1], 0.0]
    out = run!(chain_start(first_alone; position=[1.0, 0.0], init_radius=nothing, rng=random_stream(0));
        rng=random_stream(1), position=[1.0, NaN])
    @test !out.usable && isequal(out.position, [1.0, NaN]) && out.inverse_mass == ones(2)
end

# A core of the width `CORE` from which the density falls slowly: ℓ = -Σ log(1 + (x / CORE)²). The curvature at the
# core is 2 / CORE², and one unit away ℓ is only 32 a coordinate below its maximum.
const CORE = 1e-7
narrow_core(x, control) = -sum(log1p.((x ./ CORE) .^ 2)), -2 .* x ./ (CORE^2 .+ x .^ 2)

@testset "a Gaussian far wider than a curvature of its path is no start" begin
    # From three widths away the first steps stay in the core. Their pairs measure a curvature near 1e14 and are
    # dropped for it, so the Gaussian keeps the unit variance. Its draw lies 1e7 widths away, and the density there is
    # not low enough to refuse it by.
    method = chain_start(narrow_core; position=[3 * CORE], init_radius=nothing, rng=random_stream(0))
    for key in 1:20
        out = run!(method; rng=random_stream(key))
        @test out.usable
        @test abs(only(out.position)) < 1e4 * CORE
        @test sqrt(only(out.inverse_mass)) < 1e4 * CORE
    end
end

@testset "a draw far below its iterate is no start" begin
    # The narrow coordinate stands at its mode, where its gradient is zero: no pair measures its curvature, and the
    # Gaussian has a variance of order one there. A draw lies some 1e24 below the iterate.
    method = chain_start(gaussian; position=[0.0, 1.5], init_radius=nothing, rng=random_stream(0),
        control=model(diagm([1e24, 4.0]), zeros(2)))
    for key in 1:5
        out = run!(method; rng=random_stream(key))
        @test out.usable
        @test out.position[1] == 0
    end
end

# A standard normal density on the points whose coordinates after the first are less than 1e-3 from zero, and no
# density anywhere else.
needle(x, control) = maximum(abs, x[2:end]) < 1e-3 ? -sum(abs2, x) / 2 : -Inf, -x

@testset "no finite draw is a result, and no start is one too" begin
    # The path runs along the first axis, and every draw of its Gaussian leaves the support: the iterate is the start.
    for key in 1:5
        out = run!(chain_start(needle; position=[1.5, 0.0, 0.0], init_radius=nothing, rng=random_stream(0));
            rng=random_stream(key))
        @test out.usable && out.batches == 1 && out.elbo == -Inf
        @test out.position[2:3] == [0.0, 0.0] && abs(out.position[1]) < 1.5
        @test all(isfinite, out.inverse_mass) && all(>(0), out.inverse_mass)
    end
    # Three batches of two paths, each with two tries for its first point.
    out = run!(chain_start(nowhere; position=START, rng=random_stream(0)); rng=random_stream(1), n_paths=2,
        max_batches=3, max_tries=2)
    @test !out.usable && out.batches == 3 && out.evaluations == 12
    @test out.position == START && out.inverse_mass == ones(N) && out.elbo == -Inf
    # A support with an edge through the bulk: every start is inside of it.
    method = chain_start(cut_quadratic; position=zeros(3), control=Matrix(1.0I, 3, 3), rng=random_stream(0))
    @test all(key -> run!(method; rng=random_stream(key)).position[1] > -1, 1:30)
end

@testset "a narrow scale beside a wide one: a second path in the units that the first one measured" begin
    # The standard deviations 1e-12 and 0.5. The first step of a path measures a curvature of 1e24, whose pair is
    # dropped, and its Gaussian keeps the unit variance along that step: no draw from it is near the mass. In the
    # units of that path's iterates both scales are of order one.
    scales = [1e-12, 0.5]
    for mode in ([0.0, 0.0], [1.0, -1.0])
        method = chain_start(gaussian; position=zeros(2), control=model(diagm(1 ./ scales .^ 2), mode),
            rng=random_stream(0))
        for key in 1:5
            out = run!(method; rng=random_stream(key))
            @test out.usable && out.batches == 1 && out.refused == 4
            # The second path's Gaussian is the target, so its ELBO is the log of the target's integral. Without the
            # scale of the units, Σ log `unit`, it would be some 28 higher.
            @test abs(out.elbo - log(2π * prod(scales))) < 10
            @test maximum(abs, (out.position .- mode) ./ scales) < 8
            @test all(ratio -> 0.2 < ratio < 5, sqrt.(out.inverse_mass) ./ scales)
        end
    end
    # The narrow core with the slow fall: the second path finds its scale in three coordinates as well.
    method = chain_start(narrow_core; position=fill(3 * CORE, 3), init_radius=nothing, rng=random_stream(0))
    for key in 1:10
        out = run!(method; rng=random_stream(key))
        @test out.usable && out.batches == 1
        @test maximum(abs, out.position) < 100 * CORE
        @test maximum(sqrt, out.inverse_mass) < 30 * CORE
    end
end

@testset "a second path that gives no start leaves the iterate, with the measured units as its metric" begin
    # The narrow coordinate stands at its mode, where its gradient is zero, so no path moves it and none measures it.
    # Every draw lies far below the iterate, in either unit. The other coordinate is measured exactly: its unit is its
    # standard deviation, and the start is the iterate at which the search left it.
    method = chain_start(gaussian; position=[0.0, 1.5], init_radius=nothing, rng=random_stream(0),
        control=model(diagm([1e24, 4.0]), zeros(2)))
    for key in 1:5
        out = run!(method; rng=random_stream(key))
        @test out.usable && out.batches == 1
        @test out.position[1] == 0 && abs(out.position[2]) <= 1.5
        @test out.inverse_mass ≈ [1.0, 0.25] rtol = 1e-10
    end
end

@testset "what the constructor and a call refuse" begin
    build(; settings...) = chain_start(gaussian; position=zeros(N), control=spherical(1.0, MODE), settings...)
    @test_throws "n_paths must be at least one" build(; rng=random_stream(0), n_paths=0)
    @test_throws "max_batches must be at least one" build(; rng=random_stream(0), max_batches=0)
    @test_throws "a given `n_paths` belongs to points that are drawn" build(; rng=random_stream(0),
        init_radius=nothing, n_paths=4)
    @test_throws "a start from Pathfinder needs a stream" build(; rng=nothing)
    @test_throws "first_inverse_hessian is :diagonal or :scalar" build(; rng=random_stream(0),
        first_inverse_hessian=:dense)
    for run in drawn_ways()
        @test_throws "n_paths must be at least one" run((; rng=random_stream(1), n_paths=0))
        @test_throws "max_batches must be at least one" run((; rng=random_stream(1), max_batches=0))
        @test_throws "`position` has the axes (Base.OneTo($(N + 1)),)" run((; rng=random_stream(1),
            position=zeros(N + 1)))
    end
    # A Julia generator at the call gives the start one key.
    method = build(; rng=random_stream(0))
    generator, reference = Xoshiro(14), Xoshiro(14)
    @test run!(method, generator).rng.key == rand(reference, Int64)
    @test generator == reference
end

@testset "the forms of the start, a compiled call that allocates nothing, and the values of its JAX modules" begin
    # The target is a kernel here, so each form holds it with the method.
    P = Matrix(correlated(3))
    drawn = chain_start(cut_quadratic; position=ones(3), control=P, rng=random_stream(0))
    given = chain_start(cut_quadratic; position=ones(3), control=P, rng=random_stream(0), init_radius=nothing)
    holds_forms(:chain_start, drawn)
    holds_forms(:chain_start_at_point, given)
    prepared = prepare_julia(drawn)
    allocated(prepared, rng) = @allocated transition!(prepared; rng)
    allocated(prepared, random_stream(3))
    @test allocated(prepared, random_stream(3)) == 0
    # The element type of the position is the one of every float of the result.
    narrow = chain_start(cut_quadratic; position=ones(Float32, 3), control=Float32.(P), rng=random_stream(0))
    single = run!(narrow; rng=random_stream(5))
    @test single.usable
    @test single.position isa Vector{Float32} && single.inverse_mass isa Vector{Float32} && single.elbo isa Float32
    # Each module against the interpreter. Three iterations: no end of a path then hangs on a last digit. Two starts
    # as the lanes of one map, written with `runtime_checks = :checkify` as `holds_jax_values` does for several calls.
    # The second has no density at its point and gives no start: JAX goes on computing for it while the first runs,
    # and nothing of that may raise or reach a result.
    short = (; rng=random_stream(5), max_iterations=3)
    lanes = ((; short..., position=[1.0, -2.0, 0.5]), (; short..., position=[-2.0, 0.0, 0.0], rng=random_stream(6)))
    holds_jax_values(
        "start_drawn" => () -> jax_case(drawn, short),
        "start_lanes" => () -> (given, lanes, map(lane -> kept(run!(given; lane...)), lanes)),
        "start_single" => () -> jax_case(narrow, short))
end

@testset "the starts that a bundle of the JAX runner holds" begin
    # A `Float32` warm-up with two centring controls. The modules and the description of their inputs must name the
    # same ones: the runner gives the module every input by its name, and adds three of its own.
    prototype = warmuphmc_prototype(Float32, 3; n_cells=2)
    mktempdir() do dir
        described = write_pathfinder_starts(dir, prototype)
        @test sort(readdir(dir)) == sort(collect(keys(described))) == ["start.py", "start_at_point.py"]
        for (file, inputs) in described
            source = read(joinpath(dir, file), String)
            @test occursin("RUNTIME_CHECKS = \"checkify\"", source)
            @test occursin("bindings.get(\"value_and_gradient\"", source)
            # A tuple of strings reads the same in Python and in Julia.
            named = collect(Meta.parse(match(r"^ *INPUTS = (\(.*\))$"m, source).captures[1]).args)
            @test sort(named) == sort([[input.name for input in inputs]; "position"; "control"; "rng"])
            @test all(input -> input.kind in ("bool", "int", "float"), inputs)
        end
        # The setting that the runner's `pathfinder_paths` replaces.
        paths(file) = [input.value for input in described[file] if input.name == "n_paths"]
        @test paths("start.py") == [4] && isempty(paths("start_at_point.py"))
    end
end

end
