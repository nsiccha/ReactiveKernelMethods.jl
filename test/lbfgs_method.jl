module TestLBFGSMethod

# `lbfgs_method` and `finite_start_method` (`src/lbfgs.jl`). Every check is a closed form or a property of the
# mathematics: what one pair of a spherical Gaussian gives, where doubling and bisection must stop, what the end
# of a path means, and what a uniform start is. Nothing here compares digits with another implementation.
using Test, LinearAlgebra, Random, ReactiveKernelMethods
import ReactiveKernels
using ReactiveKernels: @kernel

include("optimization_targets.jl")

# The Gaussian target, finite only where θ₁ < 2.
walled(x, control) = x[1] < 2 ? gaussian(x, control) : (oftype(x[1], NaN), fill(oftype(x[1], NaN), length(x)))

# ℓ(x, y) = -(1 - x)² - 100 (y - x²)², with its maximum 0 at (1, 1).
rosenbrock(x, control) = (-(1 - x[1])^2 - 100 * (x[2] - x[1]^2)^2,
    [2 * (1 - x[1]) + 400 * x[1] * (x[2] - x[1]^2), -200 * (x[2] - x[1]^2)])

# A standard normal density: everywhere, only where θ₁ > 1, and nowhere finite.
everywhere(x, control) = (-dot(x, x) / 2, -x)
beyond_one(x, control) = x[1] > 1 ? everywhere(x, control) : (NaN, fill(NaN, length(x)))
nowhere(x, control) = (NaN, fill(NaN, length(x)))

@testset "one pair: the inverse Hessian of a spherical Gaussian, and either rule for the first inverse Hessian" begin
    P = Matrix(correlated(N))
    for rule in (:diagonal, :scalar)
        ascent = lbfgs(gaussian; position=zeros(N), control=spherical(1.0, MODE), first_inverse_hessian=rule)
        both = ways(ascent)
        # ℓ = -‖θ - m‖² / 2v has the inverse Hessian v I, and a step s along the gradient has y = s / v. The
        # gradient at the first iterate lies along that pair, so H g is v g and the quasi-Newton estimate is the
        # maximum. That holds the two loops alone: along its own pair H is the same for every first inverse Hessian.
        for run in both, v in (0.25, 9.0)
            control = spherical(v, MODE)
            one = run((; position=START, control, max_iterations=1))
            @test one.iterations == 1
            @test one.direction ≈ v .* one.gradient rtol = 1e-12
            @test one.position .+ one.direction ≈ MODE rtol = 1e-12
            two = run((; position=START, control, max_iterations=2))
            @test two.iterations == 2
            @test two.position ≈ MODE rtol = 1e-12
            @test two.converged
            # The second step is the trial 1 itself: one call more than the first iterate took.
            @test two.evaluations == one.evaluations + 1
        end
        # On a correlated Gaussian the gradient at the first iterate is not along the pair, and H g is that of the
        # rule. H is the BFGS update of the first inverse Hessian D by the pair (Nocedal and Wright, 6.17), written
        # as matrices: Vᵀ D V + s sᵀ / sᵀy with V = I - y sᵀ / sᵀy. The scalar rule is D = (sᵀy / yᵀy) I. The
        # diagonal rule inverts each diagonal entry of the BFGS update of the matrix B = (yᵀy / sᵀy) I.
        control = model(P, MODE)
        for run in both
            one = run((; position=START, control, max_iterations=1))
            s = one.position .- START
            y = last(gaussian(START, control)) .- one.gradient
            curve, bend = dot(s, y), dot(y, y)
            B = bend / curve * Matrix(I, N, N)
            D = rule === :scalar ? inv(B) :
                Diagonal(1 ./ diag(B - B * s * s' * B / dot(s, B * s) + y * y' / curve))
            V = I - y * s' / curve
            @test one.direction ≈ (V' * D * V + s * s' / curve) * one.gradient rtol = 1e-10
        end
    end
end

@testset "the search doubles and bisects to a step that meets both conditions" begin
    # A standard normal density around 0 and a start on the first axis at the distance r, so every trial is a
    # point of that axis and the two conditions are inequalities of one number. Without a pair the first trial
    # moves by `first_step`. A move by d leaves the slope (r - d) / r of the first one, and ℓ has risen by
    # d (2r - d) / 2.
    ascent = lbfgs(gaussian; position=zeros(N), control=spherical(1.0, zeros(N)))
    control = spherical(1.0, zeros(N))
    axis = [1.0, 0.0, 0.0, 0.0, 0.0]
    for run in ways(ascent)
        # r = 5: the move by 1 leaves 0.8 of the slope, below the 0.9 that the curvature condition asks for.
        first = run((; position=5 .* axis, control, max_iterations=1, first_step=1.0))
        @test first.position == 4 .* axis
        @test first.evaluations == 2
        # r = 100: the moves by 1, 2, 4 and 8 leave more than 0.9 of the slope, the move by 16 leaves 0.84.
        doubled = run((; position=100 .* axis, control, max_iterations=1, first_step=1.0))
        @test doubled.position == 84 .* axis
        @test doubled.evaluations == 1 + 5
        # r = 1: the moves by 8, 4 and 2 end no higher than the start, the move by 1 ends on the maximum.
        halved = run((; position=axis, control, max_iterations=1, first_step=8.0))
        @test halved.position == 0 .* axis
        @test halved.evaluations == 1 + 4
        @test halved.iterations == 1
        # The same search with three trials finds no step: the point stays, and the path ends without a pair.
        short = run((; position=axis, control, max_iterations=5, first_step=8.0, max_trials=3))
        @test short.position == axis
        @test short.iterations == 0
        @test !short.converged
        @test short.evaluations == 1 + 3
        @test short.direction == short.gradient == -axis
        # A position of another length than the method was built with is refused at the entry, by name. The
        # interpreter would otherwise run on the pairs of the build. The method runs as before afterwards.
        @test_throws DimensionMismatch("`position` has the axes (Base.OneTo($(N + 1)),), and the method is built " *
            "for the axes (Base.OneTo($N),); build a method for each size") run((; position=zeros(N + 1), control))
        @test_throws "`position` has the axes (Base.OneTo($(N - 1)),)" run((; position=zeros(N - 1), control))
        @test run((; position=axis, control, max_iterations=1, first_step=8.0)).position == 0 .* axis
        # The number of pairs is fixed where the method is built, and a call that names it is refused by name.
        # Until 0.1.95 the call was taken, and a path with more pairs than the build's rows indexed past them.
        @test_throws ArgumentError("no input of this method: `history_length`. Its inputs are " *
            join(("`$name`" for name in keys(ascent.inputs)), ", ") * "; what is not among them is fixed where " *
            "the method is built, or is no name of it") run((; position=axis, control, history_length=20))
    end
    @test :history_length ∉ keys(ascent.inputs)
end

@testset "a poor first trial still brackets a Gaussian with a large offset" begin
    # Variances from 0.01 to 100 and a maximum 1000 away in one coordinate. Whatever the first trial is, the
    # accepted step meets the two conditions, which are checked here from the target's own values.
    variances = [1.0, 100.0, 0.01, 4.0, 25.0]
    offset = [1000.0, -3.0, 0.5, 20.0, -7.0]
    control = model(Diagonal(1 ./ variances), offset)
    ascent = lbfgs(gaussian; position=zeros(N), control)
    value, gradient = gaussian(zeros(N), control)
    both = ways(ascent)
    for run in both, first_step in (1e-8, 1.0, 1e8)
        one = run((; position=zeros(N), control, max_iterations=1, first_step))
        @test one.iterations == 1
        @test one.evaluations <= 1 + 64
        moved = one.position
        slope = dot(gradient, moved)
        @test slope > 0
        @test moved ≈ (slope / dot(gradient, gradient)) .* gradient rtol = 1e-10
        @test one.logdensity >= value + 1e-4 * slope
        @test dot(one.gradient, moved) <= 0.9 * slope
        @test all(gaussian(one.position, control) .≈ (one.logdensity, one.gradient))
    end
    # A call converts its settings as the constructor does: `first_step = 1`, as the docstring writes the default,
    # is the step 1.0, which compiled Julia refused until 0.1.95. A number that the constructor does not take, and
    # a value that is no number, are refused by name; the interpreter took both.
    for run in both
        call = (; position=zeros(N), control, max_iterations=3)
        @test isequal(run((; call..., first_step=1, gradient_tolerance=0, max_trials=Int32(64))),
            run((; call..., first_step=1.0, gradient_tolerance=0.0, max_trials=64)))
        @test_throws ArgumentError("`max_trials` is 2.5, of type Float64, and the method takes an integer " *
            "there") run((; call..., max_trials=2.5))
        @test_throws ArgumentError("`first_step` is nothing, of type Nothing, and the method takes a real " *
            "number there") run((; call..., first_step=nothing))
    end
    # A trial where the density is not finite is too long a step: the search comes back from beyond the wall.
    # The first trial moves by 10⁶, and the moves by 10⁶ / 2ᵏ end at or beyond the wall at 2 up to k = 18. The
    # twentieth trial moves by 10⁶ / 2¹⁹ = 1.907 and meets both conditions. Its pair gives H = I, and the second
    # search starts at the quasi-Newton step 1 whatever `first_step` is: one trial, which ends on the maximum.
    behind = lbfgs(walled; position=zeros(N), control=spherical(1.0, zeros(N)))
    near_wall = spherical(1.0, [1.9, 0.0, 0.0, 0.0, 0.0])
    for run in ways(behind)
        first = run((; position=zeros(N), control=near_wall, first_step=1e6, max_iterations=1))
        @test first.position ≈ [1e6 / 2^19, 0.0, 0.0, 0.0, 0.0] rtol = 1e-12
        @test first.evaluations == 1 + 20
        out = run((; position=zeros(N), control=near_wall, first_step=1e6))
        @test out.converged
        @test all(isfinite, out.position) && isfinite(out.logdensity)
        @test out.position ≈ [1.9, 0.0, 0.0, 0.0, 0.0] atol = 1e-6
        @test out.iterations == 2
        @test out.evaluations == 1 + 20 + 1
        # A start beyond the wall ends the path at once, and `finite` tells it from a search without a step.
        @test first.finite && out.finite
        outside = run((; position=[3.0, 0.0, 0.0, 0.0, 0.0], control=near_wall))
        @test !outside.finite && !outside.converged
        @test outside.iterations == 0 && outside.evaluations == 1
    end
end

@testset "the end of a path on a correlated Gaussian" begin
    n = 8
    P = Matrix(correlated(n))
    m = collect(1.0:n) .- 4.5
    control = model(P, m)
    tolerance = 1e-10
    for history_length in (2, 6, 20)
        ascent = lbfgs(gaussian; position=zeros(n), control, history_length, max_iterations=2000,
            gradient_tolerance=tolerance, relative_tolerance=0)
        for run in ways(ascent)
            out = run((; position=zeros(n)))
            @test out.converged
            # What the gradient test promises. For these variances the maximum is then nearer than 6e-10 of its norm.
            @test norm(out.gradient) <= tolerance * max(1, norm(out.position))
            @test (out.logdensity, out.gradient) == gaussian(out.position, control)
            @test out.position ≈ m rtol = 1e-8
            # More iterations than pairs: the ring of pairs has gone around.
            history_length == 2 && @test out.iterations > 2
            @test out.evaluations >= out.iterations + 1
            @info("L-BFGS on a correlated Gaussian in $n coordinates", history_length, out.iterations, out.evaluations,
                per_iteration = (out.evaluations - 1) / out.iterations)
        end
    end
    # The interpreter and compiled Julia take the same path.
    ascent = lbfgs(gaussian; position=zeros(n), control)
    interpreted, compiled = (run((; position=zeros(n), max_iterations=3)) for run in ways(ascent))
    @test interpreted.iterations == compiled.iterations == 3
    @test interpreted.evaluations == compiled.evaluations
    @test interpreted.position ≈ compiled.position rtol = 1e-10
    @test interpreted.direction ≈ compiled.direction rtol = 1e-8
end

@testset "a density that is no Gaussian, and single precision" begin
    climb = lbfgs(rosenbrock; position=[-1.2, 1.0], max_iterations=500, gradient_tolerance=1e-9,
        relative_tolerance=0)
    for run in ways(climb)
        out = run((; position=[-1.2, 1.0]))
        @test out.converged
        @test out.position ≈ [1.0, 1.0] atol = 1e-6
        @test out.logdensity ≈ 0 atol = 1e-12
        @info("L-BFGS on the Rosenbrock function", out.iterations, out.evaluations,
            per_iteration = (out.evaluations - 1) / out.iterations)
    end
    mode = Float32[1, 2, -3, 0.25, 0]
    single = lbfgs(gaussian; position=zeros(Float32, N), control=spherical(2.0f0, mode))
    for run in ways(single)
        out = run((; position=Float32.(START)))
        @test out.position isa Vector{Float32} && out.logdensity isa Float32
        @test out.converged
        @test out.position ≈ mode rtol = 1.0f-4
        # Settings that a call writes in `Float64` are the build's `Float32`, so the path is the same.
        @test isequal(run((; position=Float32.(START), first_step=0.3, gradient_tolerance=1e-3)),
            run((; position=Float32.(START), first_step=0.3f0, gradient_tolerance=1.0f-3)))
    end
end

@testset "a control declared as data runs at another length" begin
    # ℓ(θ) = -Σᵢ |θ - yᵢ|² / 2 over the rows yᵢ of the control, whose maximum is the mean of the rows. The method
    # only hands its control to the target, so a call is not held to the rows of the build: the interpreter takes
    # any, and compiled Julia takes any where the control is declared as data.
    function around_rows(x, control)
        gradient = zero(x)
        value = zero(eltype(x))
        for i in axes(control, 1)
            residual = x .- view(control, i, :)
            gradient .-= residual
            value -= dot(residual, residual) / 2
        end
        value, gradient
    end
    three = [1.0 2.0; 3.0 4.0; 5.0 9.0]
    five = [three; 0.0 1.0; 1.0 -6.0]
    ascent = lbfgs(around_rows; position=zeros(2), control=three)
    for run in ways(ascent, prepare_julia(ascent; data=(:control,))), rows in (three, five, three)
        out = run((; control=rows))
        @test out.converged
        @test out.position ≈ vec(sum(rows; dims=1)) ./ size(rows, 1) rtol = 1e-7
    end
end

@testset "what the constructors refuse" begin
    @test_throws "history_length must be at least one pair" lbfgs(gaussian; position=zeros(N), history_length=0)
    @test_throws "0 < sufficient_increase < curvature < 1" lbfgs(gaussian; position=zeros(N), curvature=1e-5)
    @test_throws "first_inverse_hessian is :diagonal or :scalar" lbfgs(gaussian; position=zeros(N),
        first_inverse_hessian=:dense)
    @test_throws "give `init_radius` with it" lbfgs(gaussian; position=zeros(N), rng=random_stream(1))
    @test_throws "needs a stream" lbfgs(gaussian; position=zeros(N), init_radius=2)
    @test_throws "a stream draws 64-bit numbers" lbfgs(gaussian; position=zeros(Float32, N), init_radius=2,
        rng=random_stream(1))
    @test_throws "no maximum to find" lbfgs(gaussian; position=Float64[])
    @test_throws "needs a stream" finite_start(everywhere; position=zeros(N), rng=nothing)
end

@testset "a uniform start, drawn again until the density is finite" begin
    radius = 2.0
    start = finite_start(beyond_one; position=zeros(N), rng=random_stream(0), init_radius=radius)
    all_tries = Int[]
    for (way, run) in enumerate(ways(start)), seed in 1:(way == 1 ? 20 : 400)
        out = run((; rng=random_stream(seed)))
        @test out.finite
        @test out.position[1] > 1 && all(abs.(out.position) .<= radius)
        # Each try takes N uniform numbers of the stream, and the position is the last try.
        @test out.rng == (; key=seed, counter=out.tries * N)
        @test out.position == uniform_start(seed, (out.tries - 1) * N)
        @test all(uniform_start(seed, (k - 1) * N)[1] <= 1 for k in 1:(out.tries - 1))
        @test (out.logdensity, out.gradient) == beyond_one(out.position, ())
        way == 2 && push!(all_tries, out.tries)
    end
    # A try succeeds with the probability 1/4, so the number of tries has the mean 4 and the variance 12.
    @test abs(sum(all_tries) / length(all_tries) - 4) < 5 * sqrt(12 / length(all_tries))

    never = finite_start(nowhere; position=zeros(N), rng=random_stream(0), max_tries=7)
    always = finite_start(everywhere; position=zeros(N), rng=random_stream(0), init_radius=3)
    for run in ways(never)
        out = run((; rng=random_stream(11)))
        @test !out.finite && out.tries == 7 && out.rng.counter == 7 * N
        fewer = run((; rng=random_stream(11), max_tries=2))
        @test !fewer.finite && fewer.tries == 2 && fewer.rng.counter == 2 * N
        # The half width as an integer, as the constructor's default writes it.
        @test isequal(run((; rng=random_stream(11), init_radius=1)), run((; rng=random_stream(11), init_radius=1.0)))
    end
    values = Float64[]
    for run in ways(always)[2:2], seed in 1:400
        out = run((; rng=random_stream(seed)))
        @test out.finite && out.tries == 1
        append!(values, out.position)
    end
    # Uniform numbers on [-3, 3]: the mean 0 and the variance 3, whose estimate has the variance 0.8 · 9 / n.
    n = length(values)
    @test all(abs.(values) .<= 3)
    @test abs(sum(values) / n) < 5 * sqrt(3 / n)
    @test abs(sum(abs2, values) / n - 3) < 5 * sqrt(0.8 * 9 / n)
    # A Julia generator at the call gives the start one key, and a stream that begins at draw 0.
    generator, reference = Xoshiro(11), Xoshiro(11)
    given = run!(start, generator)
    @test given.rng == random_stream(rand(reference, Int64), given.tries * N)
    @test generator == reference
end

@testset "a path from a start that is drawn" begin
    control = spherical(4.0, MODE)
    ascent = lbfgs(gaussian; position=zeros(N), control, rng=random_stream(0), init_radius=2)
    prepared = prepare_julia(ascent)
    both = ways(ascent, prepared)
    for run in both, seed in (3, 4)
        out = run((; rng=random_stream(seed)))
        @test out.finite && out.tries == 1 && out.rng == (; key=seed, counter=N)
        @test out.converged
        @test out.position ≈ MODE rtol = 1e-10
        @test out.evaluations >= 1 + out.iterations
        # The path begins at the draw and not at the position of the build. Without an iteration it ends there. Its
        # first step goes along the gradient, which on a spherical Gaussian points from the draw to the maximum.
        drawn = uniform_start(seed, 0)
        still = run((; rng=random_stream(seed), max_iterations=0))
        @test still.iterations == 0 && still.position == drawn
        @test (still.logdensity, still.gradient) == gaussian(drawn, control)
        one = run((; rng=random_stream(seed), max_iterations=1))
        moved, way = one.position .- drawn, MODE .- drawn
        @test one.iterations == 1 && dot(moved, way) > 0
        @test moved ≈ dot(moved, way) / dot(way, way) .* way rtol = 1e-10
    end
    generator, reference = Xoshiro(12), Xoshiro(12)
    given = run!(ascent, generator)
    @test given.rng == random_stream(rand(reference, Int64), N) && given.converged
    @test generator == reference
    # A call refuses what the constructor refuses, in the same words, on the interpreter and in compiled Julia:
    # each setting of the path and of the start that a call can change.
    refused = (("max_trials must be at least one", (; max_trials=0)),
        ("first_step must be finite and positive", (; first_step=0.0)),
        ("0 < sufficient_increase < curvature < 1", (; curvature=1.5)),
        ("a tolerance must be nonnegative", (; gradient_tolerance=-1.0)),
        ("a tolerance must be nonnegative", (; relative_tolerance=-1.0)),
        ("max_iterations must be nonnegative", (; max_iterations=-1)),
        ("init_radius must be finite and positive", (; init_radius=0.0)),
        ("max_tries must be at least one", (; max_tries=0)))
    for run in both, (words, setting) in refused
        @test_throws words run((; rng=random_stream(3), setting...))
    end
    # A refused call takes no key from a generator and leaves the method as it was.
    @test_throws "max_trials must be at least one" run!(ascent, generator; max_trials=0)
    @test generator == reference
    # A generator and a stream in one call: the generator's key would replace the stream, and until 0.1.95 it
    # did, without a word. Both ways refuse the call and take no key.
    together = ArgumentError("a Julia generator and `rng = random_stream(key)` were both given, and the " *
        "generator's key would replace the stream; give one of the two")
    @test_throws together run!(ascent, generator; rng=random_stream(7))
    @test_throws together transition!(prepared, generator; rng=random_stream(7))
    @test generator == reference
    for run in both
        @test run((; rng=random_stream(3))).converged
    end
end

@testset "the forms of the two methods, and a compiled iteration that allocates nothing" begin
    # The target is a kernel here, so each form holds it with the method.
    P = Matrix(correlated(3))
    ascent = lbfgs(quadratic; position=ones(3), control=P)
    prepared = prepare_julia(ascent)
    for run in ways(ascent, prepared)
        out = run((; position=ones(3), gradient_tolerance=1e-10, relative_tolerance=0.0))
        @test out.converged
        # The gradient test at a maximum at 0, and what it means for the distance: ‖P⁻¹‖ is 4.3.
        @test norm(out.gradient) <= 1e-10
        @test norm(out.position) <= 5e-10
    end
    start = finite_start(quadratic; position=ones(3), control=P, rng=random_stream(0))
    holds_forms(:lbfgs, ascent)
    holds_forms(:finite_start, start)
    # The JAX module and the C++ entry take the inputs of the program, and the number of pairs is none of them.
    @test :history_length ∉ ascent.program.inputs
    # What compiled Julia holds to the build beside the settings, it refuses under the name of the input.
    @test_throws DimensionMismatch("`control`: an array has the axes (Base.OneTo(2), Base.OneTo(2)), and the " *
        "method is built for the axes (Base.OneTo(3), Base.OneTo(3)); build a method for each size, or name the " *
        "input in `data` of `prepare_julia` where the method only hands it on") transition!(prepared;
        control=ones(2, 2))
    @test_throws ArgumentError("`control`: expected an array with element type Float64, got a value of type " *
        "Matrix{Float32}") transition!(prepared; control=ones(Float32, 3, 3))
    # A path from a given start draws nothing. A generator at its call is refused in words that say what the
    # method lacks, on the interpreter and in compiled Julia, and no key is taken.
    generator, reference = Xoshiro(5), Xoshiro(5)
    @test_throws "built without `init_radius`, so it draws no start" run!(ascent, generator)
    @test_throws "built without `init_radius`, so it draws no start" transition!(prepared, generator)
    @test generator == reference
    # One iteration of the compiled path: the first point, a search, a pair and the two loops over it. A target
    # that is a Julia function allocates what that function allocates.
    allocated(prepared) = @allocated transition!(prepared; max_iterations=1)
    allocated(prepared)
    @test allocated(prepared) == 0
end

end
