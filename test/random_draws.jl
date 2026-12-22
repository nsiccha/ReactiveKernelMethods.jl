# PROTOTYPE (design decision pending): checks of draws written inside an update.
module TestRandomDraws

using Test, Random, LinearAlgebra, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel, random_stream, draws_from
using ReactiveKernels: prepare, random_normals, random_uniforms, random_normal, random_uniform, random_bool, random_fold

include(joinpath(@__DIR__, "..", "examples", "random_draws.jl"))
using .RandomDraws: RandomDraws, HMC_OUTPUTS, METROPOLIS_OUTPUTS

density(q, _) = -dot(q, q) / 2
joint(q, c) = (density(q, c), -q)

# The same target as equations, for the programs that hold no Julia function.
@kernel gaussian_target(x::Vector{Float64}, control) = begin
    value = -dot(x, x) / 2
    score = .-x
    return value, score
end

same(names, a, b) = all(n -> getproperty(a, n) == getproperty(b, n), names)
example(d) = (; position=collect(range(-.5, .75; length=d)), inverse_mass=collect(range(.5, 2.; length=d)))

# The draws a step takes from the stream `key`: d normals, then one uniform.
function stream_draws(key, d, inverse_mass)
    noise = random_normals(key, 0, d)
    (; noise, momentum=noise ./ sqrt.(inverse_mass), uniform=random_uniform(key, d))
end

@testset "HMC from a stream is today's step on the same draws" begin
    for d in (1, 2, 7), key in (7, 831), method in (RandomDraws.hmc!, RandomDraws.hmc_in_body!)
        position, inverse_mass = example(d)
        options = (; position, step_size=.125, n_steps=3, inverse_mass)
        draws = stream_draws(key, d, inverse_mass)
        today = hamiltonian_monte_carlo(joint; options..., momentum=draws.momentum, uniform=draws.uniform)
        new = RandomDraws.hmc(joint; options..., rng=random_stream(key), method, advanced=true)
        expected = run!(today)
        for (step, a, b) in ((run!, new, today), (transition!, prepare_julia(new), prepare_julia(today)))
            actual = step(a)
            @test same(HMC_OUTPUTS, actual, step(b))
            @test same(HMC_OUTPUTS, actual, expected)
            # The stream comes back after the step's d + 1 draws.
            @test actual.rng == random_stream(key, d + 1)
        end
        # Another stream at the call.
        prepared, reference = prepare_julia(new), prepare_julia(today)
        other = stream_draws(key + 1, d, inverse_mass)
        @test same(HMC_OUTPUTS, transition!(prepared; rng=random_stream(key + 1)),
            transition!(reference; momentum=other.momentum, uniform=other.uniform))
    end
end

@testset "Metropolis from a stream is today's step on the same draws" begin
    for d in (1, 2, 7), key in (7, 831), scale in (.25, 1.5)
        position, inverse_mass = example(d)
        draws = stream_draws(key, d, inverse_mass)
        today = metropolis_hastings(density; position, scale, noise=draws.noise, uniform=draws.uniform)
        new = RandomDraws.metropolis(density; position, scale, rng=random_stream(key), advanced=true)
        for (step, a, b) in ((run!, new, today), (transition!, prepare_julia(new), prepare_julia(today)))
            actual = step(a)
            @test same(METROPOLIS_OUTPUTS, actual, step(b))
            @test actual.rng == random_stream(key, d + 1)
        end
    end
end

@testset "a caller that supplies the draws needs no stream" begin
    d = 3
    position, inverse_mass = example(d)
    options = (; position, step_size=.125, n_steps=3, inverse_mass)
    momentum, uniform = [.5, -1., .25], .375
    today = hamiltonian_monte_carlo(joint; options..., momentum, uniform)
    replay = RandomDraws.hmc(joint; options..., momentum, uniform)
    @test :rng ∉ keys(replay.inputs)
    @test same(HMC_OUTPUTS, run!(replay), run!(today))
    a, b = prepare_julia(replay), prepare_julia(today)
    @test same(HMC_OUTPUTS, transition!(a), transition!(b))
    @test same(HMC_OUTPUTS, transition!(a; momentum=-momentum, uniform=.75), transition!(b; momentum=-momentum, uniform=.75))
    # A step that draws in its body has no such arguments.
    @test_throws ArgumentError RandomDraws.hmc(joint; options..., momentum, uniform, method=RandomDraws.hmc_in_body!)
    # Without a stream a draw has nothing to draw from.
    @test_throws ArgumentError RandomDraws.hmc(joint; options...)

    noise = [1., -.5, .25]
    walk = metropolis_hastings(density; position, scale=.5, noise, uniform)
    supplied = RandomDraws.metropolis(density; position, scale=.5, noise, uniform)
    @test same(METROPOLIS_OUTPUTS, run!(supplied), run!(walk))
    @test same(METROPOLIS_OUTPUTS, transition!(prepare_julia(supplied)), transition!(prepare_julia(walk)))
end

@testset "a Julia generator at the call gives the step its key" begin
    d = 4
    position, inverse_mass = example(d)
    keyed = RandomDraws.hmc(joint; position, step_size=.125, n_steps=3, inverse_mass, rng=random_stream(0), advanced=true)
    for (step, sampler) in ((run!, keyed), (transition!, prepare_julia(keyed)))
        rng, reference = Xoshiro(11), Xoshiro(11)
        key = rand(reference, Int64)
        out = step(sampler, rng)
        @test out.rng == random_stream(key, d + 1)
        @test same(HMC_OUTPUTS, out, step(sampler; rng=random_stream(key)))
        @test rng == reference                 # one number was taken
        # An entry error is found before the key is taken.
        @test_throws Union{ArgumentError,DimensionMismatch} step(sampler, rng; unexpected=1)
        step === transition! && @test_throws DimensionMismatch step(sampler, rng; position=zeros(d + 1))
        @test rng == reference
    end
end

# ---- Draws in loops and branches ------------------------------------------

function truncated_reference(key, counter, low, high, limit, start)
    tries, candidate = 0, start
    while tries < limit
        tries += 1
        candidate = random_normal(key, counter)
        counter += 1
        low <= candidate <= high && break
    end
    (; x=candidate, tries, rng=random_stream(key, counter))
end

function coin_reference(key, counter, n_moves, x)
    scale = one(x)
    heads = random_bool(key, counter)
    counter += 1
    if heads
        scale = -log(random_uniform(key, counter))
        counter += 1
    end
    for _ in 1:n_moves
        x += ifelse(random_bool(key, counter), scale, -scale)
        counter += 1
    end
    (; x, scale, rng=random_stream(key, counter))
end

truncated(rng) = compile_state_transition(RandomDraws.number, RandomDraws.truncated_normal!,
    (; x=0., rng, low=-.25, high=.5, limit=40); outputs=(:x, :tries, :rng))
coins(rng) = compile_state_transition(RandomDraws.number, RandomDraws.coin_walk!,
    (; x=0., rng, n_moves=5); outputs=(:x, :scale, :rng))

@testset "a draw in a loop or a branch advances the stream only when it runs" begin
    loop, walk = truncated(random_stream(0)), coins(random_stream(0))
    prepared_loop, prepared_walk = prepare_julia(loop), prepare_julia(walk)
    counts = Set{Int}()
    for key in 1:40
        rng = random_stream(key, 3)
        expected = truncated_reference(key, 3, -.25, .5, 40, 0.)
        push!(counts, expected.tries)
        @test run!(loop; rng) == expected
        @test transition!(prepared_loop; rng) == expected
        for n_moves in (0, 5)
            expected = coin_reference(key, 3, n_moves, 0.)
            @test run!(walk; rng, n_moves) == expected
            @test transition!(prepared_walk; rng, n_moves) == expected
        end
    end
    @test length(counts) > 3            # the keys cover loops of different lengths
    @test any(key -> coin_reference(key, 3, 0, 0.).rng.counter == 4, 1:40)
    @test any(key -> coin_reference(key, 3, 0, 0.).rng.counter == 5, 1:40)
end

# ---- Draws by address ----------------------------------------------------

# A draw that must not move when an earlier one is skipped names its place: a
# stream of its own for a label, and a counter in it. NUTS addresses its draws
# this way today, by doubling and by leaf. These are ReactiveKernels' functions
# on the stream's key, written as ordinary calls.
@kernel addressed!(s; rng, depth, leaf) = begin
    level = random_fold(rng.key, depth)
    forward = random_bool(level, 0)
    uniform = random_uniform(level, 1 + leaf)
    s.x = s.value + uniform
    return forward, uniform
end

@testset "a draw can name its place in the stream" begin
    step = compile_state_transition(RandomDraws.number, addressed!, (; x=0., rng=random_stream(0), depth=0, leaf=0);
        outputs=(:x, :forward, :uniform))
    prepared = prepare_julia(step)
    for key in (3, 99), depth in 0:2, leaf in (0, 5)
        level = random_fold(key, depth)
        expected = (; x=random_uniform(level, 1 + leaf), forward=random_bool(level, 0),
            uniform=random_uniform(level, 1 + leaf))
        rng = random_stream(key, 4)          # the stream's counter plays no part
        @test run!(step; rng, depth, leaf) == expected
        @test transition!(prepared; rng, depth, leaf) == expected
    end
end

# ---- One definition for every target -------------------------------------

# Every kind of draw, returned as it was drawn.
@kernel cloud(x) = begin
    total = sum(x)
end
@kernel sample!(s; rng) = begin
    uniform = rand(rng)
    coin = rand(rng, Bool)
    exponential = randexp(rng)
    normal = randn(rng)
    uniforms = rand(rng, length(s.x))
    normals = randn(rng, length(s.x))
    return uniform, coin, exponential, normal, uniforms, normals
end
const SAMPLE_OUTPUTS = (:uniform, :coin, :exponential, :normal, :uniforms, :normals, :rng)
sampled(d) = compile_state_transition(cloud, sample!, (; x=zeros(d), rng=random_stream(0)); outputs=SAMPLE_OUTPUTS)

function sample_reference(key, d)
    (; uniform=random_uniform(key, 0), coin=random_bool(key, 1), exponential=-log(random_uniform(key, 2)),
        normal=random_normal(key, 3), uniforms=random_uniforms(key, 4, d), normals=random_normals(key, 4 + d, d),
        rng=random_stream(key, 4 + 2d))
end

entry_arguments(s, updates) = (values = merge(s.inputs, updates); map(n -> values[n], s.program.inputs))

@testset "a draw is an equation of the scheduled program" begin
    d = 5
    draws = sampled(d)
    prepared = prepare_julia(draws)
    # The whole program as one ReactiveKernels kernel, run by ReactiveKernels.
    lowered = prepare(resolved_kernel(draws); want=:result)
    for key in (0, 7, -831, typemax(Int64))
        expected = sample_reference(key, d)
        @test run!(draws; rng=random_stream(key)) == expected
        @test transition!(prepared; rng=random_stream(key)) == expected
        got = lowered(entry_arguments(draws, (; rng=random_stream(key)))...)
        @test all(n -> got[n] == expected[n], SAMPLE_OUTPUTS)
    end
    @test (@allocated transition!(prepared; rng=random_stream(3))) == 0

    # HMC closed over a target written as equations: one kernel for the step with its draws.
    position, inverse_mass = example(d)
    step = RandomDraws.hmc(gaussian_target; position, step_size=.125, n_steps=3, inverse_mass,
        rng=random_stream(0), method=RandomDraws.hmc_in_body!, advanced=true)
    native, kernel = prepare_julia(step), prepare(resolved_kernel(step); want=:result)
    for key in (7, 831)
        want = transition!(native; rng=random_stream(key))
        got = kernel(entry_arguments(step, (; rng=random_stream(key)))...)
        @test all(n -> got[n] == want[n], (HMC_OUTPUTS..., :rng))
    end
    # The same programs as C++ source.
    for sampler in (draws, step)
        source = cpp_source(sampler; name=:drawn)
        @test occursin("drawn", source)
    end
end

@testset "emitted JAX modules draw the same numbers" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON for the JAX draw checks"
    else
        mktempdir() do dir
            cases = String[]
            for d in (1, 2, 7)
                position, inverse_mass = example(d)
                options = (; position, step_size=.125, n_steps=3, inverse_mass)
                today = hamiltonian_monte_carlo(joint; options..., momentum=zeros(d), uniform=.5)
                walk = metropolis_hastings(density; position, scale=.5, noise=zeros(d), uniform=.5)
                write(joinpath(dir, "hmc_today_$d.py"), jax_source(today))
                write(joinpath(dir, "mh_today_$d.py"), jax_source(walk))
                for (name, method) in (("hmc", RandomDraws.hmc!), ("hmc_body", RandomDraws.hmc_in_body!))
                    new = RandomDraws.hmc(joint; options..., rng=random_stream(0), method, advanced=true)
                    write(joinpath(dir, "$(name)_$d.py"), jax_source(new))
                end
                write(joinpath(dir, "mh_$d.py"),
                    jax_source(RandomDraws.metropolis(density; position, scale=.5, rng=random_stream(0), advanced=true)))
                # What compiled Julia returns for a few keys, for the Python side to compare.
                prepared = prepare_julia(RandomDraws.hmc(joint; options..., rng=random_stream(0), advanced=true))
                for key in (7, 831, -3)
                    out = transition!(prepared; rng=random_stream(key))
                    draws = stream_draws(key, d, inverse_mass)
                    push!(cases, join(("hmc", d, key, out.accepted, out.energy_error, draws.uniform,
                        out.position..., draws.momentum...), ' '))
                end
            end
            write(joinpath(dir, "loop.py"), jax_source(truncated(random_stream(0))))
            write(joinpath(dir, "coins.py"), jax_source(coins(random_stream(0))))
            for key in 1:12
                a, b = truncated_reference(key, 3, -.25, .5, 40, 0.), coin_reference(key, 3, 5, 0.)
                push!(cases, join(("loop", key, a.x, a.tries, a.rng.counter, b.x, b.scale, b.rng.counter), ' '))
            end
            write(joinpath(dir, "julia_results.txt"), join(cases, '\n'))
            # Every kind of draw from compiled Julia, bit for bit: per key 3 + 2d numbers and one coin.
            d, keys = 1000, 1:20
            write(joinpath(dir, "sample.py"), jax_source(sampled(d)))
            prepared = prepare_julia(sampled(d))
            open(joinpath(dir, "julia_draws.bin"), "w") do io
                for key in keys
                    out = transition!(prepared; rng=random_stream(key))
                    write(io, out.uniform, Float64(out.coin), out.exponential, out.normal, out.uniforms, out.normals)
                end
            end
            script = joinpath(@__DIR__, "random_draws.py")
            @test success(pipeline(`$python $script $dir $d $(length(keys))`; stdout, stderr))
        end
    end
end

end
