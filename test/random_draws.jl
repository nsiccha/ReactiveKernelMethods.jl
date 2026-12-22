# PROTOTYPE (design decision pending): checks of draws written inside an update.
#
# The smallest checks that show the design works: one dimension, Float64, each
# program built once. Set RK_JAX_PYTHON to add the emitted JAX modules.
module TestRandomDraws

using Test, Random, LinearAlgebra, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel, random_stream, draws_from
using ReactiveKernels: prepare, random_normals, random_uniforms, random_normal, random_uniform, random_bool, random_fold,
    random_index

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

const D = 3
const KEYS = (7, 831)
const POSITION = collect(range(-.5, .75; length=D))
const INVERSE_MASS = collect(range(.5, 2.; length=D))
const HMC_OPTIONS = (; position=POSITION, step_size=.125, n_steps=3, inverse_mass=INVERSE_MASS)

same(names, a, b) = all(n -> getproperty(a, n) == getproperty(b, n), names)

# The draws a step takes from the stream `key`: D normals, then one uniform.
function stream_draws(key)
    noise = random_normals(key, 0, D)
    (; noise, momentum=noise ./ sqrt.(INVERSE_MASS), uniform=random_uniform(key, D))
end

@testset "HMC from a stream is today's step on the same draws" begin
    today = hamiltonian_monte_carlo(joint; HMC_OPTIONS..., momentum=zeros(D), uniform=.5)
    reference = prepare_julia(today)
    for method in (RandomDraws.hmc!, RandomDraws.hmc_in_body!)
        new = RandomDraws.hmc(joint; HMC_OPTIONS..., rng=random_stream(0), method, advanced=true)
        prepared = prepare_julia(new)
        for key in KEYS
            draws = stream_draws(key)
            expected = transition!(reference; momentum=draws.momentum, uniform=draws.uniform)
            @test same(HMC_OUTPUTS, run!(today; momentum=draws.momentum, uniform=draws.uniform), expected)
            for actual in (run!(new; rng=random_stream(key)), transition!(prepared; rng=random_stream(key)))
                @test same(HMC_OUTPUTS, actual, expected)
                # The stream comes back after the step's D + 1 draws.
                @test actual.rng == random_stream(key, D + 1)
            end
        end
    end
end

@testset "Metropolis from a stream is today's step on the same draws" begin
    today = metropolis_hastings(density; position=POSITION, scale=.5, noise=zeros(D), uniform=.5)
    new = RandomDraws.metropolis(density; position=POSITION, scale=.5, rng=random_stream(0), advanced=true)
    reference, prepared = prepare_julia(today), prepare_julia(new)
    for key in KEYS
        draws = stream_draws(key)
        expected = transition!(reference; noise=draws.noise, uniform=draws.uniform)
        for actual in (run!(new; rng=random_stream(key)), transition!(prepared; rng=random_stream(key)))
            @test same(METROPOLIS_OUTPUTS, actual, expected)
            @test actual.rng == random_stream(key, D + 1)
        end
    end
end

@testset "a caller that supplies the draws needs no stream" begin
    momentum, uniform = [.5, -1., .25], .375
    today = prepare_julia(hamiltonian_monte_carlo(joint; HMC_OPTIONS..., momentum, uniform))
    replay = RandomDraws.hmc(joint; HMC_OPTIONS..., momentum, uniform)
    @test :rng ∉ keys(replay.inputs)
    prepared = prepare_julia(replay)
    @test same(HMC_OUTPUTS, transition!(prepared), transition!(today))
    @test same(HMC_OUTPUTS, transition!(prepared; momentum=-momentum, uniform=.75),
        transition!(today; momentum=-momentum, uniform=.75))
    # Without a stream a draw has nothing to draw from.
    @test_throws ArgumentError RandomDraws.hmc(joint; HMC_OPTIONS...)
end

@testset "a Julia generator at the call gives the step its key" begin
    keyed = prepare_julia(RandomDraws.hmc(joint; HMC_OPTIONS..., rng=random_stream(0), advanced=true))
    rng, reference = Xoshiro(11), Xoshiro(11)
    key = rand(reference, Int64)
    out = transition!(keyed, rng)
    @test out.rng == random_stream(key, D + 1)
    @test same(HMC_OUTPUTS, out, transition!(keyed; rng=random_stream(key)))
    @test rng == reference                 # one number was taken
    # An entry error is found before the key is taken.
    @test_throws DimensionMismatch transition!(keyed, rng; position=zeros(D + 1))
    @test rng == reference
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
const LOOP_KEYS = 1:12

@testset "a draw in a loop or a branch advances the stream only when it runs" begin
    loop, walk = truncated(random_stream(0)), coins(random_stream(0))
    prepared_loop, prepared_walk = prepare_julia(loop), prepare_julia(walk)
    counts, counters = Set{Int}(), Set{Int}()
    for key in LOOP_KEYS
        rng = random_stream(key, 3)
        expected = truncated_reference(key, 3, -.25, .5, 40, 0.)
        push!(counts, expected.tries)
        @test run!(loop; rng) == expected
        @test transition!(prepared_loop; rng) == expected
        expected = coin_reference(key, 3, 5, 0.)
        push!(counters, expected.rng.counter)
        @test run!(walk; rng) == expected
        @test transition!(prepared_walk; rng) == expected
    end
    @test length(counts) > 2            # the keys cover loops of different lengths
    @test counters == Set((9, 10))      # and both arms of the branch
end

# ---- Draws by purpose and position ---------------------------------------

# A draw that must not move when another draw is skipped or added names its
# place: a stream of its own for a purpose and an index, and a position in it.
# "Leaf choice, doubling 3, leaf 5" is draw 5 of the stream (2, 3), where 2 is
# the number this method gives the purpose "leaf choice". These are
# ReactiveKernels' functions on the stream's key, written as ordinary calls.
# NUTS derives its draws this way today (`src/nuts_segment.jl`).
@kernel addressed!(s; rng, doubling, leaf) = begin
    directions = random_fold(rng.key, 1)                        # purpose 1: the direction of each doubling
    choices = random_fold(random_fold(rng.key, 2), doubling)    # purpose 2: the leaf choices of this doubling
    forward = random_bool(directions, doubling)
    uniform = random_uniform(choices, leaf)
    s.x = s.value + uniform
    return forward, uniform
end

addressed(rng) = compile_state_transition(RandomDraws.number, addressed!,
    (; x=0., rng, doubling=0, leaf=0); outputs=(:x, :forward, :uniform))
function addressed_reference(key, doubling, leaf)
    uniform = random_uniform(random_fold(random_fold(key, 2), doubling), leaf)
    (; x=uniform, forward=random_bool(random_fold(key, 1), doubling), uniform)
end
const ADDRESSES = [(key, doubling, leaf) for key in KEYS for doubling in (0, 3) for leaf in (0, 5)]

@testset "a draw can name its purpose and its position" begin
    step = addressed(random_stream(0))
    prepared = prepare_julia(step)
    for (key, doubling, leaf) in ADDRESSES
        expected = addressed_reference(key, doubling, leaf)
        # The stream's counter plays no part.
        @test transition!(prepared; rng=random_stream(key, 4), doubling, leaf) == expected
        @test run!(step; rng=random_stream(key, 9), doubling, leaf) == expected
    end
end

# ---- A drawn index chooses what is written --------------------------------

# Reservoir sampling: item number `seen` of a sequence takes the place of a
# kept one with probability length(kept) / seen.
@kernel reservoir(kept) = begin
    total = sum(kept)
end
@kernel keep!(s; rng, item, seen) = begin
    slot = rand(rng, 1:seen)
    if slot <= length(s.kept)
        s.kept[slot] = item
    end
    return slot
end

kept(rng) = compile_state_transition(reservoir, keep!, (; kept=zeros(D), rng, item=1., seen=1);
    outputs=(:kept, :slot, :rng))
function kept_reference(key, items)
    values, slots = zeros(D), Int[]
    for (seen, item) in enumerate(items)
        slot = random_index(key, seen - 1, seen)
        slot <= D && (values[slot] = item)
        push!(slots, slot)
    end
    values, slots
end
const ITEMS = collect(1.:9.)

@testset "a drawn index chooses the entry that is written" begin
    step = kept(random_stream(0))
    prepared = prepare_julia(step)
    for key in KEYS
        expected, slots = kept_reference(key, ITEMS)
        for run in (updates -> run!(step; updates...), updates -> transition!(prepared; updates...))
            values, rng = zeros(D), random_stream(key)
            for (seen, item) in enumerate(ITEMS)
                out = run((; kept=values, rng, item, seen))
                @test out.slot == slots[seen]
                values, rng = copy(out.kept), out.rng
            end
            @test values == expected
            @test rng == random_stream(key, length(ITEMS))
        end
    end
end

# ---- One definition for every target -------------------------------------

# Every kind of draw, returned as it was drawn.
@kernel cloud(x) = begin
    total = sum(x)
end
@kernel sample!(s; rng, n_items) = begin
    uniform = rand(rng)
    coin = rand(rng, Bool)
    exponential = randexp(rng)
    normal = randn(rng)
    uniforms = rand(rng, length(s.x))
    normals = randn(rng, length(s.x))
    index = rand(rng, 1:n_items)
    return uniform, coin, exponential, normal, uniforms, normals, index
end
const SAMPLE_OUTPUTS = (:uniform, :coin, :exponential, :normal, :uniforms, :normals, :index, :rng)
const N_ITEMS = 7
sampled(d) = compile_state_transition(cloud, sample!, (; x=zeros(d), rng=random_stream(0), n_items=N_ITEMS);
    outputs=SAMPLE_OUTPUTS)

function sample_reference(key, d, n_items=N_ITEMS)
    (; uniform=random_uniform(key, 0), coin=random_bool(key, 1), exponential=-log(random_uniform(key, 2)),
        normal=random_normal(key, 3), uniforms=random_uniforms(key, 4, d), normals=random_normals(key, 4 + d, d),
        index=random_index(key, 4 + 2d, n_items), rng=random_stream(key, 5 + 2d))
end

entry_arguments(s, updates) = (values = merge(s.inputs, updates); map(n -> values[n], s.program.inputs))

@testset "a draw is an equation of the scheduled program" begin
    draws = sampled(D)
    prepared = prepare_julia(draws)
    # The whole program as one ReactiveKernels kernel, run by ReactiveKernels.
    lowered = prepare(resolved_kernel(draws); want=:result)
    for key in (KEYS..., -831, typemax(Int64))
        expected = sample_reference(key, D)
        @test run!(draws; rng=random_stream(key)) == expected
        @test transition!(prepared; rng=random_stream(key)) == expected
        got = lowered(entry_arguments(draws, (; rng=random_stream(key)))...)
        @test all(n -> got[n] == expected[n], SAMPLE_OUTPUTS)
        # The count of an index draw is a value of the call.
        @test transition!(prepared; rng=random_stream(key), n_items=3) == sample_reference(key, D, 3)
    end
    allocated(p, rng) = @allocated transition!(p; rng)
    allocated(prepared, random_stream(3))
    @test allocated(prepared, random_stream(3)) == 0
    @test occursin("drawn", cpp_source(draws; name=:drawn))

    # HMC closed over a target written as equations: one kernel for the step with its draws.
    step = RandomDraws.hmc(gaussian_target; HMC_OPTIONS..., rng=random_stream(0), method=RandomDraws.hmc_in_body!,
        advanced=true)
    native, kernel = prepare_julia(step), prepare(resolved_kernel(step); want=:result)
    for key in KEYS
        want = transition!(native; rng=random_stream(key))
        got = kernel(entry_arguments(step, (; rng=random_stream(key)))...)
        @test all(n -> got[n] == want[n], (HMC_OUTPUTS..., :rng))
    end
end

@testset "emitted JAX modules draw the same numbers" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON for the JAX draw checks"
    else
        mktempdir() do dir
            today = hamiltonian_monte_carlo(joint; HMC_OPTIONS..., momentum=zeros(D), uniform=.5)
            walk = metropolis_hastings(density; position=POSITION, scale=.5, noise=zeros(D), uniform=.5)
            new = RandomDraws.hmc(joint; HMC_OPTIONS..., rng=random_stream(0), advanced=true)
            body = RandomDraws.hmc(joint; HMC_OPTIONS..., rng=random_stream(0), method=RandomDraws.hmc_in_body!, advanced=true)
            sources = (; hmc_today=today, mh_today=walk, hmc=new, hmc_body=body,
                mh=RandomDraws.metropolis(density; position=POSITION, scale=.5, rng=random_stream(0), advanced=true),
                loop=truncated(random_stream(0)), coins=coins(random_stream(0)), addressed=addressed(random_stream(0)),
                kept=kept(random_stream(0)))
            for (name, sampler) in pairs(sources)
                write(joinpath(dir, "$name.py"), jax_source(sampler))
            end
            # What compiled Julia returns, for the Python side to compare.
            cases, prepared = String[], prepare_julia(new)
            for key in (KEYS..., -3)
                out, draws = transition!(prepared; rng=random_stream(key)), stream_draws(key)
                push!(cases, join(("hmc", key, out.accepted, out.energy_error, draws.uniform,
                    out.position..., draws.momentum...), ' '))
            end
            for key in LOOP_KEYS
                a, b = truncated_reference(key, 3, -.25, .5, 40, 0.), coin_reference(key, 3, 5, 0.)
                push!(cases, join(("loop", key, a.x, a.tries, a.rng.counter, b.x, b.scale, b.rng.counter), ' '))
            end
            for (key, doubling, leaf) in ADDRESSES
                out = addressed_reference(key, doubling, leaf)
                push!(cases, join(("address", key, doubling, leaf, out.forward, out.uniform), ' '))
            end
            for key in KEYS
                values, slots = kept_reference(key, ITEMS)
                push!(cases, join(("kept", key, values..., slots...), ' '))
            end
            write(joinpath(dir, "julia_results.txt"), join(cases, '\n'))
            # Every kind of draw from compiled Julia, for a count of the bits that differ:
            # per key 3 + 2d numbers, one coin and one index.
            d, keys = 250, 1:8
            write(joinpath(dir, "sample.py"), jax_source(sampled(d)))
            prepared = prepare_julia(sampled(d))
            open(joinpath(dir, "julia_draws.bin"), "w") do io
                for key in keys
                    out = transition!(prepared; rng=random_stream(key))
                    write(io, out.uniform, Float64(out.coin), out.exponential, out.normal, out.uniforms, out.normals,
                        Float64(out.index))
                end
            end
            script = joinpath(@__DIR__, "random_draws.py")
            @test success(pipeline(`$python $script $dir $D $d $(length(keys)) $N_ITEMS`; stdout, stderr))
        end
    end
end

end
