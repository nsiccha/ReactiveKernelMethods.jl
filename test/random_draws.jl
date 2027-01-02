# Draws written inside an update: one dimension, Float64, each program built
# once. Set RK_JAX_PYTHON to add the emitted JAX modules.
module TestRandomDraws

using Test, Random, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelsCpp
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable, prepare, random_normals, random_uniforms, random_normal, random_uniform, random_bool, random_fold,
    random_index, rk_cholesky_lower

include(joinpath(@__DIR__, "..", "examples", "random_draws.jl"))
using .RandomDraws: RandomDraws

include("portable_c_host.jl")

const HMC_OUTPUTS = (:position, :logdensity, :gradient, :accepted, :log_acceptance, :energy_error)
const METROPOLIS_OUTPUTS = (:position, :logdensity, :accepted, :log_acceptance)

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
# A matrix as inverse mass: symmetric, and positive definite because its diagonal dominates.
const DENSE_INVERSE_MASS = Matrix(SymTridiagonal(INVERSE_MASS, fill(.125, D - 1)))

same(names, a, b) = all(n -> getproperty(a, n) == getproperty(b, n), names)

# The draws a step takes from the stream `key`: D normals, then one uniform.
function stream_draws(key)
    noise = random_normals(key, 0, D)
    (; noise, momentum=noise ./ sqrt.(INVERSE_MASS), uniform=random_uniform(key, D))
end
# The momentum of standard normal numbers for the matrix M⁻¹ = L L': L'⁻¹ ξ.
dense_momentum(noise) = transpose(rk_cholesky_lower(DENSE_INVERSE_MASS)) \ noise

@testset "HMC from a stream is today's step on the same draws" begin
    today = hamiltonian_monte_carlo(joint; HMC_OPTIONS..., momentum=zeros(D), uniform=.5)
    reference = prepare_julia(today)
    # The package's step, and the example's step that draws in its body.
    for new in (hamiltonian_monte_carlo(joint; HMC_OPTIONS..., rng=random_stream(0)),
            RandomDraws.hmc_in_body(joint; HMC_OPTIONS..., rng=random_stream(0)))
        @test keys(run!(new)) == (HMC_OUTPUTS..., :rng)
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

@testset "HMC from a stream draws its momentum for a matrix as inverse mass" begin
    options = (; HMC_OPTIONS..., inverse_mass=DENSE_INVERSE_MASS)
    today = hamiltonian_monte_carlo(joint; options..., momentum=zeros(D), uniform=.5)
    new = hamiltonian_monte_carlo(joint; options..., rng=random_stream(0))
    @test keys(run!(new)) == (HMC_OUTPUTS..., :rng)
    reference, prepared = prepare_julia(today), prepare_julia(new)
    for key in KEYS
        draws = stream_draws(key)
        expected = transition!(reference; momentum=dense_momentum(draws.noise), uniform=draws.uniform)
        for actual in (run!(new; rng=random_stream(key)), transition!(prepared; rng=random_stream(key)))
            @test same(HMC_OUTPUTS, actual, expected)
            @test actual.rng == random_stream(key, D + 1)
        end
    end
    # L'⁻¹ ξ has the covariance L'⁻¹ L⁻¹ = (L L')⁻¹, the mass matrix.
    root = reduce(hcat, dense_momentum.(eachcol(Matrix(1.0I, D, D))))
    @test root * root' ≈ inv(DENSE_INVERSE_MASS)
    # A Julia generator at the call gives this step one key, as for a diagonal mass.
    a, b = transition!(prepared, Xoshiro(5)), transition!(prepared, Xoshiro(5))
    @test same((HMC_OUTPUTS..., :rng), a, b)
end

@testset "Metropolis from a stream is today's step on the same draws" begin
    today = metropolis_hastings(density; position=POSITION, scale=.5, noise=zeros(D), uniform=.5)
    new = metropolis_hastings(density; position=POSITION, scale=.5, rng=random_stream(0))
    @test keys(run!(new)) == (METROPOLIS_OUTPUTS..., :rng)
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

# The draws that a step with a `Float32` position takes from the stream `key`:
# the D normals rounded, then the uniform. The step compares the logarithm of
# the 64-bit uniform; a caller that supplies one gives a `Float32`.
float32_draws(key) = (; noise=Float32.(random_normals(key, 0, D)), uniform=Float32(random_uniform(key, D)))

@testset "a Float32 position takes the stream's normal numbers rounded" begin
    position, mass, dense = Float32.(POSITION), Float32.(INVERSE_MASS), Float32.(DENSE_INVERSE_MASS)
    # The factor of a matrix is a 64-bit one, and the momentum is rounded after the solve.
    momenta = (noise -> noise ./ sqrt.(mass), noise -> Float32.(transpose(rk_cholesky_lower(dense)) \ noise))
    for (inverse_mass, momentum) in zip((mass, dense), momenta)
        options = (; position, step_size=.125f0, n_steps=3, inverse_mass)
        reference = prepare_julia(hamiltonian_monte_carlo(joint; options..., momentum=zeros(Float32, D), uniform=.5f0))
        new = hamiltonian_monte_carlo(joint; options..., rng=random_stream(0))
        prepared = prepare_julia(new)
        for key in KEYS
            draws = float32_draws(key)
            expected = transition!(reference; momentum=momentum(draws.noise), uniform=draws.uniform)
            for actual in (run!(new; rng=random_stream(key)), transition!(prepared; rng=random_stream(key)))
                @test actual.position isa Vector{Float32} && actual.energy_error isa Float32
                @test same(HMC_OUTPUTS, actual, expected)
                @test actual.rng == random_stream(key, D + 1)
            end
        end
    end
    reference = prepare_julia(metropolis_hastings(density; position, scale=.5f0, noise=zeros(Float32, D), uniform=.5f0))
    new = metropolis_hastings(density; position, scale=.5f0, rng=random_stream(0))
    prepared = prepare_julia(new)
    for key in KEYS
        draws = float32_draws(key)
        expected = transition!(reference; draws...)
        for actual in (run!(new; rng=random_stream(key)), transition!(prepared; rng=random_stream(key)))
            @test actual.position isa Vector{Float32}
            @test same(METROPOLIS_OUTPUTS, actual, expected)
            @test actual.rng == random_stream(key, D + 1)
        end
    end
end

# ---- The caller's stream comes back drawn from --------------------------

# A draw moves the stream that the caller carries, wherever in the method it stands. The first way needs
# no state inside a state: a method that draws from what it is told, and has no `!`, as `randn` has none.
# No method here draws from `rng` under that name: the text would say then that the stream is written.
@kernel draws_plainly(x, rng) = begin
    noise(r) = randn(r)
    share(r) = rand(r)
    go!() = begin
        x += noise(rng)
    end
    twice!() = begin
        x = noise(rng) - 2 * noise(rng)
    end
    unread!() = begin
        noise(rng)
        unused = noise(rng)
        x = 0.0
    end
    in_order!() = begin
        first_draw = noise(rng)
        second_draw = share(rng)
        third_draw = noise(rng)
        x = first_draw + 10 * second_draw + 100 * third_draw
    end
    count_before!() = begin
        x = rng.counter + 10 * noise(rng)
    end
end
# A state that another state holds: it draws itself, or the draw is on its field.
@kernel noisy(rng, x) = begin
    jitter!() = begin
        x += randn(rng)
    end
end
@kernel jitter_of!(m) = begin
    m.x += randn(m.rng)
end
@kernel holds_noisy(x, rng) = begin
    noise = noisy(; rng, x)
    go!() = begin
        jitter!(noise)
    end
    of_field!() = begin
        x += randn(noise.rng)
    end
    handed!() = begin
        jitter_of!(noise)
    end
end
# A held state that was given its holder whole.
@kernel draws_of_holder(owner) = begin
    jitter!() = begin
        owner.x += randn(owner.rng)
    end
end
@kernel hands_itself(x, rng) = begin
    inner = draws_of_holder(__self__)
    go!() = begin
        jitter!(inner)
    end
end
# The stream is a part of an input.
@kernel holds_with_part(x, pack) = begin
    noise = noisy(; rng=pack.rng, x)
    go!() = begin
        jitter!(noise)
    end
end
# The caller carries it under the name that the held state gives it.
@kernel holds_ungiven(x) = begin
    noise = noisy(; x)
    go!() = begin
        jitter!(noise)
    end
end
# The draw is the default of an argument.
@kernel kicked(x, rng) = begin
    kick!(; u=randn(rng)) = begin
        x += u
    end
    go!() = begin
        kick!()
    end
end
# The stream stands below the whole state, and below a held state that the text also gives a value.
@kernel jitter_below!(state, by) = begin
    state.x += by * randn(state.pack.rng)
end
@kernel holds_pack(pack, x) = begin
    level = pack.scale * x
    lift!() = begin
        level += 1
    end
end
@kernel draws_below(x, pack) = begin
    noise = holds_pack(pack, x)
    spare = holds_pack(pack, x)
    go!() = begin
        jitter_below!(__self__, 1.0)
    end
    of_held!() = begin
        moved = x + randn(noise.pack.rng)
        noise = spare
        x = moved
    end
end
# The stream is a field of the phase point that a free update takes.
@kernel point_with_stream(x, rng) = begin
    doubled = 2 * x
end
@kernel jitter_point!(s) = begin
    s.x += randn(s.rng)
end

# Two steps in a row, each from what the one before it returned: the n-th step takes the n-th draw.
@testset "the stream comes back drawn from: $name" for (name, state, update, stream, carried) in (
        ("a method without `!`", draws_plainly, :go!, :rng, identity),
        ("a held state", holds_noisy, :go!, :rng, identity),
        ("the field of a held state", holds_noisy, :of_field!, :rng, identity),
        ("a free update on a held state", holds_noisy, :handed!, :rng, identity),
        ("a holder given whole", hands_itself, :go!, :rng, identity),
        ("a part of an input", holds_with_part, :go!, :pack, rng -> (; rng, scale=2.0)),
        ("a held state's own name", holds_ungiven, :go!, :noise_rng, identity),
        ("the default of an argument", kicked, :go!, :rng, identity),
        ("a part of the whole state", draws_below, :go!, :pack, rng -> (; rng, scale=2.0)),
        ("a part of a held state that is assigned", draws_below, :of_held!, :pack, rng -> (; rng, scale=2.0)),
        ("a field of a phase point", point_with_stream, jitter_point!, :rng, identity))
    entry = (; x=.5, NamedTuple{(stream,)}((carried(random_stream(7)),))...)
    step = compile_state_transition(state, update, entry; outputs=(:x, stream))
    prepared = prepare_julia(step)
    for once in (values -> run!(step; values...), values -> transition!(prepared; values...))
        given, x = entry, .5
        for n in 0:2
            out = once(given)
            x += random_normal(7, n)
            @test out.x ≈ x
            @test out[stream] == carried(random_stream(7, n + 1))
            # A prepared step returns its own arrays; these values are numbers, which it does not write again.
            given = NamedTuple{(:x, stream)}((out.x, out[stream]))
        end
    end
end

# A method that draws is no function of its arguments: each of its calls is made, once and in its place.
@testset "each call that draws is made: $update" for (update, draws, expected) in (
        (:twice!, 2, () -> random_normal(7, 0) - 2 * random_normal(7, 1)),
        (:unread!, 2, () -> 0.0),
        (:in_order!, 3, () -> random_normal(7, 0) + 10 * random_uniform(7, 1) + 100 * random_normal(7, 2)),
        (:count_before!, 1, () -> 10 * random_normal(7, 0)))
    step = compile_state_transition(draws_plainly, update, (; x=.5, rng=random_stream(7)); outputs=(:x, :rng))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ expected()
        @test out.rng == random_stream(7, draws)
    end
end
@kernel draws_in_loop(x, rng, n) = begin
    noise(r) = randn(r)
    go!() = begin
        for i in 1:n
            x += noise(rng)
        end
    end
end
@testset "a draw in a loop is made in each of its $n rounds" for n in (0, 3)
    step = compile_state_transition(draws_in_loop, :go!, (; x=.5, rng=random_stream(7), n); outputs=(:x, :rng))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + sum(i -> random_normal(7, i), 0:n-1; init=0.0)
        @test out.rng == random_stream(7, n)
    end
end

# What an update does with the caller's stream under a name of its own. Each text is built twice. Built from this
# state, the stream is a record, since the texts write its fields. Under `holds_restarts` it is one value, since the text
# that has it as an input writes none of them. The two give the same.
@kernel restarts(rng, spare, x) = begin
    noisy(; r=rng) = randn(r)
    restart!(r) = begin
        r.counter = 0
    end
    take_over!(r, q) = begin
        copy!(r, q)
    end
    skip!(r) = begin
        copy!(r, (; r..., counter=r.counter + 1))
    end
    # Refused: the name of the argument would stand for the other stream in Julia, and the caller's would stay.
    set_to!(r, q) = begin
        r = q
    end
    # Refused: a method without `!` writes the stream by its draws alone, also where an update that it calls does more.
    restarted(r) = begin
        restart!(r)
        coin = rand(r)
        return coin
    end
    restarted!(r) = begin
        restart!(r)
        coin = rand(r)
        return coin
    end
    by_field!() = begin
        restart!(rng)
        x = rand(rng)
    end
    by_copy!() = begin
        take_over!(rng, spare)
        x = rand(rng)
    end
    by_record!() = begin
        skip!(rng)
        x = rand(rng)
    end
    by_name!() = begin
        set_to!(rng, spare)
        x = rand(rng)
    end
    in_a_function!() = begin
        x = restarted(rng)
    end
    in_an_update!() = begin
        x = restarted!(rng)
    end
    by_default!() = begin
        x = noisy()
    end
    # The draw is after the copy.
    anew!(r) = begin
        copy!(r, (; r..., counter=0))
        x = rand(r)
    end
    by_draw!() = begin
        anew!(rng)
    end
    # A default that names the stream is the stream where the update writes it. Where it only reads it, and writes the
    # stream under the name of another argument, it is refused.
    restart_default!(; r=rng) = begin
        r.counter = 0
    end
    by_default_field!() = begin
        restart_default!()
        x = rand(rng)
    end
    read_default!(q; r=rng) = begin
        q.counter = 0
        x = 1.0 * r.counter
    end
    by_read_default!() = begin
        read_default!(rng)
    end
end
# Each update has the name of the one that it calls on the held state.
@kernel holds_restarts(rng, spare, x) = begin
    inner = restarts(rng, spare, x)
    by_field!() = begin
        by_field!(inner)
    end
    by_copy!() = begin
        by_copy!(inner)
    end
    by_record!() = begin
        by_record!(inner)
    end
    by_name!() = begin
        by_name!(inner)
    end
    in_a_function!() = begin
        in_a_function!(inner)
    end
    in_an_update!() = begin
        in_an_update!(inner)
    end
    by_default!() = begin
        by_default!(inner)
    end
    by_draw!() = begin
        by_draw!(inner)
    end
    by_default_field!() = begin
        by_default_field!(inner)
    end
    by_read_default!() = begin
        by_read_default!(inner)
    end
end
# Here `rng` is a record, since `restart_own!` writes its field, and `spare` is one value.
@kernel mixes_restarts(rng, spare, x) = begin
    inner = restarts(rng, spare, x)
    restart_own!() = begin
        rng.counter = 0
    end
    by_copy!() = begin
        by_copy!(inner)
    end
    by_name!() = begin
        by_name!(inner)
    end
end
@testset "$update writes the stream that it is told, held as $held" for (held, state) in (
            ("a record", restarts), ("one value", holds_restarts), ("a record beside one value", mixes_restarts)),
        (update, x, stream) in (
            (:by_field!, () -> random_uniform(7, 0), random_stream(7, 1)),
            (:by_copy!, () -> random_uniform(9, 5), random_stream(9, 6)),
            (:by_record!, () -> random_uniform(7, 3), random_stream(7, 4)),
            (:in_an_update!, () -> random_uniform(7, 0), random_stream(7, 1)),
            (:by_default!, () -> random_normal(7, 2), random_stream(7, 3)),
            (:by_draw!, () -> random_uniform(7, 0), random_stream(7, 1)),
            (:by_default_field!, () -> random_uniform(7, 0), random_stream(7, 1)))
    state === mixes_restarts && update !== :by_copy! && continue
    spare = random_stream(9, 5)
    step = compile_state_transition(state, update, (; rng=random_stream(7, 2), spare, x=0.0); outputs=(:x, :rng, :spare))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ x()
        @test out.rng == stream
        @test out.spare == spare
    end
end
# In Julia the line changes nothing outside the update, and nothing in it reads the name after that.
@testset "an update that gives its argument another stream and leaves it at that is refused, held as $held" for (held, state) in (
        ("a record", restarts), ("one value", holds_restarts), ("a record beside one value", mixes_restarts))
    @test_throws "`set_to!` assigns `r`, the name of one of its arguments, in `r = q`, and nothing else in it reads `r` after " *
        "that" compile_state_transition(
            state, :by_name!, (; rng=random_stream(7, 2), spare=random_stream(9, 5), x=0.0); outputs=(:x, :rng, :spare))
end
# Up to 0.1.98 `r` had the counter from before the write, where Julia reads 0.
@testset "a stream written under one argument and read under the default of another is refused, held as $held" for (held, state) in (
        ("a record", restarts), ("one value", holds_restarts))
    @test_throws r"^ArgumentError: `read_default!` gives the (named tuple|stream) `[^`]*` a second name, `r`" compile_state_transition(
        state, :by_read_default!, (; rng=random_stream(7, 2), spare=random_stream(9, 5), x=0.0); outputs=(:x, :rng, :spare))
end
# A method without `!` changes nothing but the stream that it draws from, also not through an update that it calls.
# Up to 0.1.96 `restarted` was built, and set the caller's counter through `restart!`. With a `!` of its own it does
# (`in_an_update!`).
@testset "a method without `!` that writes the stream through an update is refused, held as $held" for (held, state) in (
        ("a record", restarts), ("one value", holds_restarts))
    @test_throws r"the method `restarted` writes `[^`]*`.* It changes nothing else: it writes no field of the state, no part of one and no argument, also not through a routine that it calls\. .*`restarted!`" compile_state_transition(
        state, :in_a_function!, (; rng=random_stream(7, 2), spare=random_stream(9, 5), x=0.0); outputs=(:x, :rng, :spare))
end

# A default sees the arguments declared before it and no later one, as in Julia. `rng` is declared after `r`, so the
# default of `r` names the state's stream, also where the call gives the argument `rng` another stream: the draw comes
# from the state's stream and moves it on, and the given one stays. Up to 0.1.96 `r` was the stream that the call gives
# for `rng`: the draw came from `spare` and moved it on. A state of its own, so that a refusal costs this test alone.
@kernel later_default(rng, spare, x) = begin
    draw_before!(; r=rng, rng) = begin
        x = randn(r) + 100.0 * rng.counter
    end
    go!() = begin
        draw_before!(; rng=spare)
    end
end
@testset "a default that names a stream declared after it draws from the state's stream" begin
    spare = random_stream(9, 5)
    step = compile_state_transition(later_default, :go!, (; rng=random_stream(7, 2), spare, x=0.0); outputs=(:x, :rng, :spare))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ random_normal(7, 2) + 500.0
        @test out.rng == random_stream(7, 3)
        @test out.spare == spare
    end
end

# A copy of the stream in a free update that is the transition itself is a stream of its own, and so is one that is made
# from the copy.
@kernel draw_from_copies!(s) = begin
    mine = copy(s.rng)
    first_draw = rand(mine)
    spare = (; mine..., counter=0)
    second_draw = rand(spare)
    copy!(mine, s.rng)
    third_draw = rand(mine)
    copy!(mine, spare)
    fourth_draw = rand(mine)
    return first_draw, second_draw, third_draw, fourth_draw
end
# Without `copy`, `mine` is the stream itself in Julia (kernel_names.jl).
@kernel draw_from_second_name!(s) = begin
    mine = s.rng
    first_draw = rand(mine)
    return first_draw
end
@testset "a free update draws from copies of the stream" begin
    @test_throws "`draw_from_second_name!` gives the stream `s.rng` a second name, `mine`, and the method draws from `mine` and " *
        "uses `s.rng` as well" compile_state_transition(point_with_stream, draw_from_second_name!,
        (; x=.5, rng=random_stream(7, 2)); outputs=(:first_draw, :rng))
    step = compile_state_transition(point_with_stream, draw_from_copies!, (; x=.5, rng=random_stream(7, 2));
        outputs=(:first_draw, :second_draw, :third_draw, :fourth_draw, :rng))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.first_draw == out.third_draw == random_uniform(7, 2)
        @test out.second_draw == random_uniform(7, 0)
        @test out.fourth_draw == random_uniform(7, 1)
        @test out.rng == random_stream(7, 2)
    end
end
# The part of the input that is the stream, asked for by the build's name for it.
@testset "a part of an input comes back drawn from: $outputs" for outputs in ((:pack_rng,), (:pack, :pack_rng))
    step = compile_state_transition(holds_with_part, :go!, (; x=.5, pack=(; rng=random_stream(7), scale=2.0)); outputs)
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.pack_rng == random_stream(7, 1)
        :pack in outputs && @test out.pack == (; rng=random_stream(7, 1), scale=2.0)
    end
end

# What the build knows of a stream only where the draw stands: `pack.rng` is `nothing` here and the build cuts the arm,
# and `mine` of `start_own!` has a value by the line before the draw.
@kernel kicks_if_given(x, pack) = begin
    kick!(; p=pack) = begin
        if !isnothing(p.rng)
            x += randn(p.rng)
        end
        x += p.scale
    end
    shrink!(p) = begin
        if !isnothing(p.rng)
            x += randn(p.rng)
        end
        p.scale = p.scale / 2
        x += p.scale
    end
    by_default!() = begin
        kick!()
    end
    told!() = begin
        shrink!(pack)
    end
end
# `pack` is one value here.
@kernel holds_kicks(x, pack) = begin
    inner = kicks_if_given(x, pack)
    by_default!() = begin
        by_default!(inner)
    end
    told!() = begin
        told!(inner)
    end
end
# A free update that gives the stream a new counter under a name of its own, and one that assigns the name of its
# argument, whose default names the stream. `skip!` writes a field of `rng`, so the build holds `rng` as a record in
# `starts_anew`. In `starts_anew_whole` no method does, and `rng` is one value.
@kernel start_own!(z; r=z.rng) = begin
    mine = (; r..., counter=0)
    z.x += randn(mine)
end
@kernel start_anew!(z; r=z.rng) = begin
    r = (; r..., counter=0)
    z.x += randn(r)
end
@kernel starts_anew(x, rng) = begin
    skip!() = begin
        rng.counter += 1
    end
    own!() = begin
        start_own!(__self__)
    end
    go!() = begin
        start_anew!(__self__)
    end
end
@kernel starts_anew_whole(x, rng) = begin
    go!() = begin
        start_anew!(__self__)
    end
end
# The default names a stream two dots deep, in `pack`, which is one value. No line has read that field before.
@kernel start_deep!(z; r=z.pack.rng) = begin
    r = (; r..., counter=0)
    z.x += randn(r)
end
@kernel starts_deep(x, pack) = begin
    go!() = begin
        start_deep!(__self__)
    end
end
@testset "a draw that has no stream while the writes of a call are collected" begin
    pack = (; rng=nothing, scale=2.0)
    @testset "$update" for (update, x) in ((:by_default!, 2.5), (:told!, 1.5))
        step = compile_state_transition(holds_kicks, update, (; x=.5, pack); outputs=(:x,))
        @test run!(step).x == transition!(prepare_julia(step)).x == x
    end
    # The draw takes its number from the stream `mine`, and the state's stream stays where it is.
    step = compile_state_transition(starts_anew, :own!, (; x=.5, rng=random_stream(7, 2)); outputs=(:x, :rng))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(7, 0)
        @test out.rng == random_stream(7, 2)
    end
end
# `r = (; r..., counter=0)` gives the name of an argument another stream, and the one that its default names stays where it is,
# as in Julia. The values are the same however the build holds the stream.
@testset "an update gives the name of an argument another stream than its default names, held as $held" for (held, state) in
        (("a record", starts_anew), ("one value", starts_anew_whole))
    step = compile_state_transition(state, :go!, (; x=.5, rng=random_stream(7, 2)); outputs=(:x, :rng))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(7, 0)
        @test out.rng == random_stream(7, 2)
    end
end
@testset "and where the default names a stream in a part of the state" begin
    step = compile_state_transition(starts_deep, :go!, (; x=.5, pack=(; rng=random_stream(7, 2))); outputs=(:x, :pack))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(7, 0)
        @test out.pack.rng == random_stream(7, 2)
    end
end

# The build knows no fields of `made` where an update is called, and asks `stream_at` for them where the update draws from
# it. An argument stands for the caller's stream then, which the draw moves on, whether the call gives it or its default
# names it. What another argument was told of the stream is the stream before the draw.
@traceable stream_at(n) = (; key=n + 4, counter=n)
@kernel draws_when_found(kept, x, n, drawn) = begin
    kick!(; r=made) = begin
        copy!(kept, r)
        x += randn(r)
    end
    kick_told!(r) = begin
        copy!(kept, r)
        x += randn(r)
    end
    noise(; r=made) = begin
        mine = (; key=kept.key, counter=kept.counter)
        copy!(mine, r)
        z = randn(r)
        return mine.counter * z
    end
    kick_alone!(; r=made) = begin
        x += randn(r)
    end
    # The draw is from a field of `p`, which the build holds field by field.
    kick_part!(; p=pair) = begin
        x += randn(p.rng)
    end
    keeps!(a) = begin
        copy!(kept, a)
        kick_alone!()
        drawn = a.counter
    end
    keeps_by_name!(a) = begin
        copy!(kept, a)
        x += randn(made)
        drawn = a.counter
    end
    by_default!() = begin
        made = stream_at(n)
        kick!()
        drawn = made.counter
    end
    by_method!() = begin
        made = stream_at(n)
        x += noise()
        drawn = made.counter
    end
    told!() = begin
        made = stream_at(n)
        kick_told!(made)
        drawn = made.counter
    end
    alone!() = begin
        made = stream_at(n)
        kick_alone!()
        drawn = made.counter
    end
    by_part!() = begin
        made = stream_at(n)
        pair = (; rng=made, n)
        kick_part!()
        drawn = pair.rng.counter
    end
    kept!() = begin
        made = stream_at(n)
        keeps!(made)
    end
    kept_by_name!() = begin
        made = stream_at(n)
        keeps_by_name!(made)
    end
end
finding(update; kw...) = compile_state_transition(draws_when_found, update, (; kept=random_stream(3), x=.5, n=1, drawn=0);
    outputs=(:x, :drawn), kw...)
# The counter is 1 before the draw and 2 after it.
@testset "a draw from a stream of which the build knows no fields at the call: $update" for (update, drawn) in ((:told!, 2),
        (:by_default!, 2), (:by_method!, 2), (:alone!, 2), (:by_part!, 2)),
        kw in ((;), (; hints=(; made=random_stream(0))))
    step = finding(update; kw...)
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(5, 1)
        @test out.drawn == drawn
    end
end
# In Julia `a` and `made` are one stream, whose counter is 2 after the draw. The build has a copy under the name `a`.
@testset "a draw from the caller's stream before `$by` reads its argument" for (update, by) in ((:kept!, "keeps!"),
        (:kept_by_name!, "keeps_by_name!")), kw in ((;), (; hints=(; made=random_stream(0))))
    @test_throws "`$update` hands the named tuple `made` to `$by` under the name `a`, draws from `made` and reads " *
        "`a.counter` after that" finding(update; kw...)
end
# The text itself draws from a stream that it has made, or a method without `!` from one of its own, which `hints` name by
# the name that it has there. `stream_at` says that its result is a stream when the build asks once more. A function of
# `bindings` says nothing before the run.
@traceable pair_at(n) = (; rng=(; key=n + 4, counter=n), low=1.0)
@traceable number_at(n) = 2 * n
@kernel draws_from_made(x, xs, n, drawn) = begin
    held = stream_at(n)
    noise() = begin
        mine = stream_at(n)
        z = randn(mine)
        return z + randn(mine)
    end
    shared() = begin
        return randn(made)
    end
    fresh() = begin
        return stream_at(n)
    end
    noise_of(r) = begin
        return randn(r)
    end
    opaque_noise() = begin
        mine = opaque_stream(n)
        return randn(mine)
    end
    once!() = begin
        made = stream_at(n)
        x += randn(made)
        drawn = made.counter
    end
    uniform!() = begin
        made = stream_at(n)
        x += rand(made)
        drawn = made.counter
    end
    twice!() = begin
        made = stream_at(n)
        x += randn(made)
        x += randn(made)
        drawn = made.counter
    end
    vector!() = begin
        made = stream_at(n)
        xs .+= randn(made, length(xs))
        x = xs[2]
        drawn = made.counter
    end
    guarded!() = begin
        made = stream_at(n)
        if x > 0
            x += randn(made)
        end
        if x > 100
            x += randn(made)
        end
        drawn = made.counter
    end
    looped!() = begin
        made = stream_at(n)
        while made.counter < 3
            x += randn(made)
        end
        drawn = made.counter
    end
    second!() = begin
        made = stream_at(n)
        other = made
        x += randn(other)
        drawn = made.counter
    end
    by_equation!() = begin
        x += randn(held)
        drawn = held.counter
    end
    by_method!() = begin
        x += noise()
        x += noise()
    end
    by_shared!() = begin
        made = stream_at(n)
        x += shared()
        x += shared()
        drawn = made.counter
    end
    by_result!() = begin
        made = fresh()
        x += randn(made)
        drawn = made.counter
    end
    of_number!() = begin
        made = number_at(n)
        x += randn(made)
    end
    of_field!() = begin
        made = pair_at(n)
        x += randn(made.rng)
        drawn = made.rng.counter
    end
    opaque!() = begin
        made = opaque_stream(n)
        x += randn(made)
        drawn = made.counter
    end
    opaque_told!() = begin
        made = opaque_stream(n)
        x += noise_of(made)
        drawn = made.counter
    end
    opaque_own!() = begin
        x += opaque_noise()
    end
end
# A free update gets a pass that has no equations before the one that builds it.
@kernel holds_x(x) = begin
    twice = 2 * x
end
@kernel draws_free!(s; n) = begin
    made = stream_at(n)
    s.x += randn(made)
    left = made.counter
    return left
end
# The same with a stream that has a third field, which is read after the draw.
@traceable seeded_at(n) = (; key=n + 4, counter=n, seed=n + 10)
@kernel draws_seeded!(s; n) = begin
    made = seeded_at(n)
    s.x += randn(made)
    left = made.counter + made.seed
    return left
end
# This stream has no such field.
@kernel draws_unseeded!(s; n) = begin
    made = stream_at(n)
    s.x += randn(made)
    left = made.counter + made.seed
    return left
end
drawing(update; kw...) = compile_state_transition(draws_from_made, update, (; x=.5, xs=[1.0, 2.0], n=1, drawn=0);
    outputs=(:x, :drawn), bindings=(; opaque_stream=n -> (; key=n + 4, counter=n)), kw...)
# The same texts in Julia: `stream` moves on with each draw.
in_julia(f) = (stream = Ref(1); x = f(draw -> (value = draw(5, stream[]); stream[] += 1; value)); (x, stream[]))
@testset "a draw from a stream that the text has made: $update, with `hints` for $(keys(hints))" for (update, expected) in (
        (:once!, in_julia(next -> .5 + next(random_normal))), (:uniform!, in_julia(next -> .5 + next(random_uniform))),
        (:twice!, in_julia(next -> .5 + next(random_normal) + next(random_normal))),
        (:vector!, in_julia(next -> (next(random_normal); 2.0 + next(random_normal)))),
        (:guarded!, in_julia(next -> .5 + next(random_normal))),
        (:looped!, in_julia(next -> .5 + next(random_normal) + next(random_normal))),
        (:by_equation!, in_julia(next -> .5 + next(random_normal))),
        (:by_method!, (.5 + 2 * (random_normal(5, 1) + random_normal(5, 2)), 0)),
        (:by_shared!, in_julia(next -> .5 + next(random_normal) + next(random_normal))),
        (:by_result!, in_julia(next -> .5 + next(random_normal)))),
        hints in ((;), (; made=random_stream(0)), (; mine=random_stream(0)), (; held=random_stream(0)))
    step = drawing(update; hints)
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ first(expected)
        @test out.drawn == last(expected)
    end
end
# `second!` draws from `other` and reads the counter of `made`, which is the same stream in Julia (kernel_names.jl).
@testset "a draw from a second name of a stream that the text has made, with `hints` for $(keys(hints))" for hints in
        ((;), (; made=random_stream(0)))
    @test_throws "`second!` gives the stream `made` a second name, `other`, and the method draws from `other` and uses " *
        "`made` as well" drawing(:second!; hints)
end
@testset "a free update draws from a stream that it has made" for hints in ((;), (; made=random_stream(0)))
    step = compile_state_transition(holds_x, draws_free!, (; x=.5, n=1); outputs=(:x, :left), hints)
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(5, 1)
        @test out.left == 2
    end
end
# The counter is 2 after the draw, and the seed is 11.
@testset "a free update reads a third field of a stream after it has drawn from it" for hints in ((;),
        (; made=(; random_stream(0)..., seed=0)))
    step = compile_state_transition(holds_x, draws_seeded!, (; x=.5, n=1); outputs=(:x, :left), hints)
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(5, 1)
        @test out.left == 13
    end
end
@testset "a free update reads a field that the stream does not have" for hints in ((;), (; made=random_stream(0)))
    @test_throws "has no field seed; available fields: (:key, :counter)" compile_state_transition(holds_x, draws_unseeded!,
        (; x=.5, n=1); outputs=(:x, :left), hints)
end
# What is no stream is refused as before. Where nothing says what the value is, the words say which name takes `hints`, and
# with them the text is built.
@testset "a draw from a number" begin
    @test_throws "`randn(rng)` draws from a stream, and this step was given none" drawing(:of_number!)
end
@testset "a draw from a value of which the build knows nothing: $update" for (update, said, hints) in (
        (:opaque!, "does not know what `made` holds. Say that it is one with `hints`, as in " *
            "`hints=(; made=random_stream(0))`", (; made=random_stream(0))),
        (:of_field!, "does not know what `made_rng` holds. Say which fields `made` has with `hints`",
            (; made=(; rng=random_stream(0), low=0.0))),
        (:opaque_told!, "does not know what the argument `r` of `noise_of` holds. Give the value a name that no input has",
            (; made=random_stream(0))),
        (:opaque_own!, "does not know what `mine` holds. Give the value a name that no input has", (; mine=random_stream(0))))
    @test_throws "`randn(rng)` draws from a stream, and the build $said" drawing(update)
    step = drawing(update; hints)
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(5, 1)
        @test out.drawn == (update === :opaque_own! ? 0 : 2)
    end
end
# An update has a copy of a number, also where an arm that the build leaves out draws from the argument. The field `on` is
# fixed by a table of `constants`. The build leaves the arm out once it has `rule`, and it collects what the update writes
# before that, with the draw.
@kernel draws_in_no_arm(x, n, table, drawn) = begin
    halts!(r) = begin
        rule = (; on=table.on, left=n)
        if rule.on
            x += randn(r)
        end
        r = 2 * r
        x += r
    end
    halted!() = begin
        size_made = counted(n)
        halts!(size_made)
        drawn = size_made
    end
end
@testset "a draw in an arm that the build leaves out" for kw in ((;), (; hints=(; size_made=0)))
    step = compile_state_transition(draws_in_no_arm, :halted!, (; x=.5, n=1, drawn=0); outputs=(:x, :drawn),
        bindings=(; counted=n -> 3 * n), constants=(; table=(; on=false)), kw...)
    @test values(run!(step)) == values(transition!(prepare_julia(step))) == (6.5, 3)
end

# What the function of `bindings` returns the build cannot ask. `noted = r` says that the copy `r` is a stream, once the
# update has been called.
@kernel draws_when_alike(noted, x, n, drawn) = begin
    kick!(r) = begin
        noted = r
        x += randn(r)
    end
    kick_default!(; r=made) = begin
        noted = r
        x += randn(r)
    end
    told!() = begin
        made = opaque_stream(n)
        kick!(made)
        drawn = made.counter
    end
    left_out!() = begin
        made = opaque_stream(n)
        kick_default!()
        drawn = made.counter
    end
end
@testset "a draw from a copy that a line of the update has found to be a stream: $name" for (update, name) in
        ((:told!, "kick!"), (:left_out!, "kick_default!"))
    alike(; kw...) = compile_state_transition(draws_when_alike, update, (; noted=random_stream(3), x=.5, n=1, drawn=0);
        outputs=(:x, :drawn), bindings=(; opaque_stream=n -> (; key=n + 4, counter=n)), kw...)
    @test_throws "`randn(rng)` in `$name` draws from an argument that holds a copy of `made`. The build did not know the fields " *
        "of `made` where the update was called, so the caller's stream would stay where it is. Say which fields `made` has " *
        "with `hints`" alike()
    step = alike(; hints=(; made=random_stream(0)))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(5, 1)
        @test out.drawn == 2
    end
end

# A free update has the name of an argument that it assigns to itself, and starts it with a copy. With `hints` for the
# stream it is refused where it is called, so the words for a draw from the copy do not advise `hints`.
@kernel noise_free!(t, r) = begin
    mine = t.noted
    mine = r
    t.x += randn(r)
    r = mine
    t.drawn = r.counter
end
@kernel noise_free_left_out!(t; r=t.made) = begin
    mine = t.noted
    mine = r
    t.x += randn(r)
    r = mine
    t.drawn = r.counter
end
# The draw comes after the line that gives the name another value.
@kernel noise_free_after!(t, r) = begin
    mine = t.noted
    mine = r
    r = mine
    t.x += randn(r)
    t.drawn = r.counter
end
# The same for a field of a named tuple that a default names. The build holds `pair` field by field and knows nothing of
# `pair.rng`, and `p` has a copy of each field. `noted = made` says at the end what `made` holds, so nothing else stops the
# build: by reading its source, 0.1.96 draws from the copy, and `drawn` is 1. `kick_again!` draws from the argument `q` and
# from `r`, whose default names `q`. The call made the value of `q` itself, and the two names stand for one stream.
@kernel draws_part_alike(noted, x, n, drawn) = begin
    kick_part!(; p=pair) = begin
        noted = p.rng
        x += randn(p.rng)
    end
    kick_deep!(; p=nest) = begin
        noted = p.pair.rng
        x += randn(p.pair.rng)
    end
    kick_other!(; p=pair) = begin
        x += p.n
        noted = p.rng
    end
    kick_again!(q; r=q) = begin
        noted = r
        x += randn(r)
        x += randn(q)
    end
    # The call leaves out both arguments, and the default of the second names the first, or a field of it.
    kick_second!(; q=made, r=q) = begin
        noted = r
        x += randn(r)
        drawn = q.counter
    end
    kick_field!(; p=pair, r=p.rng) = begin
        noted = r
        x += randn(r)
        drawn = p.rng.counter
    end
    kick_whole!(; p=pair, r=p) = begin
        noted = r.rng
        x += randn(r.rng)
        drawn = p.rng.counter
    end
    # The default of `u` tells the build what `made` is, and by it `pair.rng`, before that of `p` is built.
    learn(a) = begin
        mine = noted
        mine = a
        return mine.counter
    end
    kick_learned!(; u=learn(made), p=pair) = begin
        x += u * randn(p.rng)
    end
    # A method without `!` has the name of an argument that it assigns to itself, and starts it with a copy.
    noise(r) = begin
        mine = noted
        mine = r
        z = randn(r)
        r = mine
        return r.counter * z
    end
    noise_left_out(; r=made) = begin
        mine = noted
        mine = r
        z = randn(r)
        r = mine
        return r.counter * z
    end
    noise_second(; q=made, r=q) = begin
        mine = noted
        mine = r
        z = randn(r)
        r = mine
        return r.counter * z
    end
    noise_by_update(r) = begin
        mine = noted
        mine = r
        z = noise_of(r)
        r = mine
        return r.counter * z
    end
    noise_of(r) = begin
        return randn(r)
    end
    part!() = begin
        made = opaque_stream(n)
        pair = (; rng=made, n)
        kick_part!()
        noted = made
        drawn = pair.rng.counter
    end
    deep!() = begin
        made = opaque_stream(n)
        pair = (; rng=made, n)
        nest = (; pair, n)
        kick_deep!()
        noted = made
        drawn = nest.pair.rng.counter
    end
    # No line draws from the copy.
    other!() = begin
        made = opaque_stream(n)
        pair = (; rng=made, n)
        kick_other!()
        noted = made
        drawn = pair.rng.counter
    end
    again!() = begin
        made = opaque_stream(n)
        kick_again!(copy(made))
        drawn = made.counter
    end
    second!() = begin
        made = opaque_stream(n)
        kick_second!()
    end
    second_field!() = begin
        made = opaque_stream(n)
        pair = (; rng=made, n)
        kick_field!()
        noted = made
    end
    second_whole!() = begin
        made = opaque_stream(n)
        pair = (; rng=made, n)
        kick_whole!()
        noted = made
    end
    learned!() = begin
        made = opaque_stream(n)
        pair = (; rng=made, n)
        kick_learned!()
        drawn = pair.rng.counter
    end
    own!() = begin
        made = opaque_stream(n)
        x += noise(made)
        drawn = made.counter
    end
    own_left_out!() = begin
        made = opaque_stream(n)
        x += noise_left_out()
        drawn = made.counter
    end
    own_second!() = begin
        made = opaque_stream(n)
        x += noise_second()
        drawn = made.counter
    end
    own_by_update!() = begin
        made = opaque_stream(n)
        x += noise_by_update(made)
        drawn = made.counter
    end
    free!() = begin
        made = opaque_stream(n)
        noise_free!(__self__, made)
        drawn += made.counter
    end
    free_left_out!() = begin
        made = opaque_stream(n)
        noise_free_left_out!(__self__)
        drawn += made.counter
    end
    free_after!() = begin
        made = opaque_stream(n)
        noise_free_after!(__self__, made)
        drawn += made.counter
    end
    # An update that is handed the name gives the method's copy another stream.
    restream!(a) = begin
        copy!(a, (; key=9, counter=4))
    end
    noise_restreamed(r) = begin
        kept = noted
        copy!(kept, r)
        restream!(r)
        z = randn(r)
        r = kept
        return z
    end
    own_restreamed!() = begin
        made = stream_at(n)
        x += noise_restreamed(made)
        drawn = made.counter
    end
    # The draw is from the stream that the line before it gives the name, and nobody else has that one.
    noise_anew(r) = begin
        low = r.counter
        r = noted
        z = randn(r)
        return low + r.counter * z
    end
    own_anew!() = begin
        made = stream_at(n)
        x = noise_anew(made)
        drawn = made.counter
    end
end
part_alike(update; kw...) = compile_state_transition(draws_part_alike, update, (; noted=random_stream(3), x=.5, n=1, drawn=0);
    outputs=(:x, :drawn), bindings=(; opaque_stream=n -> (; key=n + 4, counter=n)), kw...)
@testset "a draw from a copy of a field that a line of the update has found to be a stream: $update" for (update, name, field) in
        ((:part!, "kick_part!", :pair_rng), (:deep!, "kick_deep!", :nest_pair_rng), (:second!, "kick_second!", :made),
        (:second_field!, "kick_field!", :pair_rng), (:second_whole!, "kick_whole!", :pair_rng),
        (:learned!, "kick_learned!", :pair_rng))
    @test_throws "`randn(rng)` in `$name` draws from an argument that holds a copy of `$field`. The build did not know the fields " *
        "of `$field` where the update was called, so the caller's stream would stay where it is. Say which fields `$field` " *
        "has with `hints`" part_alike(update)
    # The words advise the field by the name that the build has for it. The value that it was made of does as well.
    for named in (field, :made)
        step = part_alike(update; hints=NamedTuple{(named,)}((random_stream(0),)))
        for out in (run!(step), transition!(prepare_julia(step)))
            @test out.x ≈ .5 + random_normal(5, 1)
            @test out.drawn == 2
        end
    end
end
@testset "a copy of a field from which nothing draws" for kw in ((;), (; hints=(; made=random_stream(0))))
    step = part_alike(:other!; kw...)
    @test values(run!(step)) == values(transition!(prepare_julia(step))) == (1.5, 1)
end
# With `hints` for `made` the build knows at the call that `r` holds a stream, and builds `r = mine`. A draw from `r` that can
# come before it is one from the caller's stream, and is refused with `hints` and without.
before_anew(name) = "`$name` gives its argument `r` another value in one line, and in another one it writes a field of `r`, copies " *
    "onto it or draws from it where `r` can still be what the call gave. In Julia that changes the caller's value"
@testset "a method without `!` draws from the name of an argument that it assigns: $update" for (update, name) in
        ((:own!, "noise"), (:own_left_out!, "noise_left_out"), (:own_second!, "noise_second"),
        (:own_by_update!, "noise_by_update"), (:own_restreamed!, "noise_restreamed")), kw in
        ((;), (; hints=(; made=random_stream(0))))
    @test_throws isempty(kw) ? "`r = ...` in `$name` gives another value to the name of an argument that holds a named tuple or a " *
        "stream. Give the new value a name of its own" : before_anew(name) part_alike(update; kw...)
end
@testset "a free update draws from the name of an argument that it assigns: $update" for (update, name, whose) in
        ((:free!, "noise_free!", "that was told"), (:free_left_out!, "noise_free_left_out!", "whose default names"),
        (:free_after!, "noise_free_after!", "that was told")), kw in ((;), (; hints=(; made=random_stream(0))))
    # In `noise_free_after!` the draw comes after `r = mine`, and `mine` is the caller's stream under a second name.
    known = update === :free_after! ? "`$name` gives the stream `mine` a second name, `r`, and the method draws from `r` and uses " *
        "another name of that stream as well" : before_anew(name)
    @test_throws isempty(kw) ? "`r = ...` in `$name` gives another value to `r`, an argument $whose a named tuple or a stream. A " *
        "free update has every name that it assigns to itself" : known part_alike(update; kw...)
end
@testset "a method without `!` draws from the name of an argument after it gave the name another stream" begin
    step = part_alike(:own_anew!)
    # `low` is the counter of `made`. The draw and the counter after it are those of the new stream.
    noted = random_stream(3, 7)
    for out in (run!(step; noted), transition!(prepare_julia(step); noted))
        @test out.x ≈ 1 + 8 * random_normal(3, 7)
        @test out.drawn == 1
    end
end
@testset "a draw from an argument whose default names another argument" begin
    @test_throws "`randn(rng)` in `kick_again!` draws from an argument that holds a copy of" part_alike(:again!)
    step = part_alike(:again!; hints=(; made=random_stream(0)))
    for out in (run!(step), transition!(prepare_julia(step)))
        @test out.x ≈ .5 + random_normal(5, 1) + random_normal(5, 2)
        @test out.drawn == 1
    end
end

# A vector of draws has the float type of the vector whose length it takes.
@kernel like32(x) = begin
    total = sum(x)
end
@kernel vectors32!(s; rng) = begin
    uniforms = rand(rng, length(s.x))
    normals = randn(rng, length(s.x))
    return uniforms, normals
end
# Keys enough that rounding to the nearest `Float32` goes up for some uniform numbers and not for others.
const VECTOR_KEYS = (KEYS..., -831, 1:8...)
# Chains and transitions whose streams the 32-bit JAX module is given.
const TRANSITION_STREAMS = ((7, 3), (831, 5))
# The step as a JAX module in `dir`, with what compiled Julia draws for it: per
# key the uniform numbers by their bits and the normal numbers.
function write_float32_vectors(dir)
    vectors = compile_state_transition(like32, vectors32!, (; x=zeros(Float32, D), rng=random_stream(0));
        outputs=(:uniforms, :normals, :rng))
    write(joinpath(dir, "vectors.py"), jax_source(vectors))
    prepared = prepare_julia(vectors)
    rows = map(VECTOR_KEYS) do key
        out = transition!(prepared; rng=random_stream(key))
        join((key, reinterpret(UInt32, out.uniforms)..., out.normals...), ' ')
    end
    write(joinpath(dir, "julia_vectors.txt"), join(rows, '\n'))
end

# The first place in the streams `keys` whose uniform number is 1 as the
# nearest `Float32`: one of the numbers from 1 - 2^-25, which come once in
# 2^25 draws.
function rounds_to_one(keys; chunk=2^16, limit=2^28)
    for key in keys, start in 0:chunk:limit-1
        i = findfirst(u -> Float32(u) == 1f0, random_uniforms(key, start, chunk))
        isnothing(i) || return (; key, counter=start + i - 1)
    end
    nothing
end

@testset "a vector of draws as long as a Float32 vector is Float32" begin
    step = compile_state_transition(like32, vectors32!, (; x=zeros(Float32, D), rng=random_stream(0));
        outputs=(:uniforms, :normals, :rng))
    prepared = prepare_julia(step)
    went_up = Bool[]
    for key in VECTOR_KEYS
        exact = random_uniforms(key, 0, D)
        append!(went_up, Float32.(exact) .> exact)
        expected = (; uniforms=Float32.(exact, RoundToZero), normals=Float32.(random_normals(key, D, D)),
            rng=random_stream(key, 2D))
        for actual in (run!(step; rng=random_stream(key)), transition!(prepared; rng=random_stream(key)))
            @test actual.uniforms isa Vector{Float32} && actual.normals isa Vector{Float32}
            # The step's uniform numbers are cut toward zero: above 0 and at most the 64-bit number.
            @test all(0 .< actual.uniforms .<= exact)
            @test actual == expected
        end
    end
    # The step took both sides of its rounding.
    @test any(went_up) && !all(went_up)
    # At the top of its range a uniform number is 1 as the nearest `Float32`,
    # which is what `oftype(x, rand(rng))` gives for a single draw. The
    # vector's number there is the `Float32` below 1.
    edge = rounds_to_one(KEYS)
    @test edge !== nothing
    if edge !== nothing
        exact = random_uniforms(edge.key, edge.counter, D)
        @test oftype(1f0, first(exact)) == 1f0
        stream = random_stream(edge.key, edge.counter)
        for actual in (run!(step; rng=stream), transition!(prepared; rng=stream))
            @test first(actual.uniforms) === prevfloat(1f0)
            @test actual.uniforms == Float32.(exact, RoundToZero)
        end
    end
end

# A written `Float64` is kept. The vector is then 64-bit numbers whatever the
# type of the vector whose length it takes, as every vector of draws was
# before a `Float32` vector had draws of its own.
@kernel vectors64!(s; rng) = begin
    uniforms = rand(rng, Float64, length(s.x))
    normals = randn(rng, Float64, length(s.x))
    return uniforms, normals
end

@testset "a vector of draws written with Float64 is 64-bit numbers for a Float32 vector" begin
    step = compile_state_transition(like32, vectors64!, (; x=zeros(Float32, D), rng=random_stream(0));
        outputs=(:uniforms, :normals, :rng))
    prepared = prepare_julia(step)
    for key in KEYS
        expected = (; uniforms=random_uniforms(key, 0, D), normals=random_normals(key, D, D),
            rng=random_stream(key, 2D))
        for actual in (run!(step; rng=random_stream(key)), transition!(prepared; rng=random_stream(key)))
            @test actual.uniforms isa Vector{Float64} && actual.normals isa Vector{Float64}
            @test actual == expected
        end
    end
end

# As long as a vector that the update computes. The draws have that vector's
# type, as they have for an input. The build chooses a draw's type where it
# builds the draw. It has recorded the type of an input by then, and for a
# computed vector it asks the lines before the draw. 0.1.96 did not ask, and
# drew 64-bit numbers as long as a computed `Float32` vector.
@kernel computed32!(s; rng) = begin
    doubled = 2f0 .* s.x
    uniforms = rand(rng, length(doubled))
    normals = randn(rng, length(doubled))
    return uniforms, normals
end
# The same lines for a `Float64` vector, whose draws are the 64-bit numbers as before.
@kernel computed64!(s; rng) = begin
    doubled = 2 .* s.x
    uniforms = rand(rng, length(doubled))
    normals = randn(rng, length(doubled))
    return uniforms, normals
end
# The updates that the build wrote into `step` for its draws, by name. A local
# of an update is a quantity of the method under the update's name and a
# number, as in `#counter_uniforms32!_12_exact`, and each update of uniform
# numbers that converts has locals. This reads how the build names its
# quantities, which no page states.
draw_updates(step) = sort!(unique!([String(m[1]) for name in keys(step.method.graph.index)
    for m in (match(r"^#(counter_\w+!)_\d+_", String(name)),) if !isnothing(m)]))
# What the step draws, interpreted and compiled: the type the numbers come
# in, whether they are the stream's numbers in that type for every key, and
# the updates that the build took.
function computed_draws(update, x)
    n = length(x)
    step = compile_state_transition(like32, update, (; x, rng=random_stream(0)); outputs=(:uniforms, :normals, :rng))
    prepared = prepare_julia(step)
    T = eltype(run!(step; rng=random_stream(first(VECTOR_KEYS))).normals)
    same = all(VECTOR_KEYS) do key
        exact = random_uniforms(key, 0, n)
        expected = (; uniforms=T === Float32 ? Float32.(exact, RoundToZero) : exact,
            normals=T.(random_normals(key, n, n)), rng=random_stream(key, 2n))
        all((run!(step; rng=random_stream(key)), transition!(prepared; rng=random_stream(key)))) do out
            out.uniforms isa Vector{T} && out.normals isa Vector{T} && out == expected
        end
    end
    (; T, same, updates=draw_updates(step))
end

# The vectors that the update computes, each with its update. The draws are
# `Float32` for a `Float32` vector and 64-bit numbers for every other. With an
# `Int` vector for `x`, `2 .* s.x` is a vector of integers.
const COMPUTED = (("Float32 vector", computed32!, ones(Float32, D)), ("Float64 vector", computed64!, ones(D)),
    ("Int vector", computed64!, ones(Int, D)))
@testset "a vector of draws as long as a $label that the update computes" for (label, update, x) in COMPUTED
    T = x isa Vector{Float32} ? Float32 : Float64
    # The answer is printed whatever it is, so that a build that fails is read in the log with its words.
    answer = try
        computed_draws(update, x)
    catch error
        sprint(showerror, error)
    end
    println("A vector of draws as long as a computed $label: ", answer)
    built = answer isa NamedTuple
    @test built
    # The numbers are the stream's, in the type they come in, and that type is the vector's float type.
    @test built && answer.same
    @test built && answer.T === T
    # The build found the vector's type in the lines before the draw. Where it finds none it takes the update
    # that converts when the method runs, which gives these vectors the same numbers.
    @test built && ("counter_uniforms32!" in answer.updates) == (T === Float32)
    @test built && "counter_uniforms_like!" ∉ answer.updates
end

# As long as a `Float32` matrix, given to the method or computed in it: a
# vector of 64-bit numbers, as for a `Float64` matrix. The `Float32` numbers
# are for a draw as long as a `Float32` vector, which alone can stand where
# the vector of draws stands. With a matrix for `x`, `2f0 .* s.x` is a matrix.
const MATRICES = (("one row", ones(Float32, 1, D)), ("several rows", ones(Float32, 2, D)))
@testset "a vector of draws as long as a Float32 matrix of $rows, $place" for (rows, x) in MATRICES,
        (place, update) in (("given", vectors32!), ("computed", computed32!))
    answer = try
        computed_draws(update, x)
    catch error
        sprint(showerror, error)
    end
    println("A vector of draws as long as a Float32 matrix of $rows, $place: ", answer)
    built = answer isa NamedTuple
    @test built
    # As many 64-bit numbers as the matrix has entries, in a vector.
    @test built && answer.same
    @test built && answer.T === Float64
    # The build took the update of the 64-bit numbers, and no update that converts.
    @test built && "counter_uniforms32!" ∉ answer.updates && "counter_uniforms_like!" ∉ answer.updates
end

# The draw of the place where the build has no type for the vector as it
# builds the draw. No method of the tests reaches that place, so its two
# updates are called by name. They convert when the method runs, to the float
# type of the vector's elements: `Float32` stays, and integers give 64-bit
# numbers.
using ReactiveKernelMethods: counter_uniforms_like!, counter_normals_like!
@kernel named_draws!(s; rng) = begin
    uniforms = counter_uniforms_like!(rng, s.x)
    normals = counter_normals_like!(rng, s.x)
    return uniforms, normals
end
@testset "the draw that converts when the method runs, as long as a $T vector" for T in (Float32, Float64, Int)
    answer = try
        computed_draws(named_draws!, ones(T, D))
    catch error
        sprint(showerror, error)
    end
    println("The draw that converts when the method runs, as long as a $T vector: ", answer)
    built = answer isa NamedTuple
    @test built
    @test built && answer.same
    @test built && answer.T === float(T)
    # The update is among the names of the step's quantities. So where the test above does not find it, the build
    # took another.
    @test built && "counter_uniforms_like!" in answer.updates
end

@testset "a refused draw lists the calls that the page on draws lists" begin
    # The calls in the first column of the page's table.
    page = read(joinpath(pkgdir(ReactiveKernelMethods), "docs", "src", "draws.md"), String)
    table = first(split(last(split(page, "\n## The calls\n"; limit=2)), "\n## "; limit=2))
    names_in(text) = [String(m[1]) for m in eachmatch(r"`([^`]+)`", text)]
    calls = reduce(vcat, names_in(split(row, '|')[2]) for row in split(table, '\n') if startswith(row, "| `"))
    @test length(calls) == 9 && allunique(calls)
    refusal = try
        macroexpand(@__MODULE__, :(@kernel three_numbers!(s; rng) = begin
            drawn = rand(rng, 3)
            return drawn
        end))
        "the text was taken"
    catch error
        sprint(showerror, error)
    end
    @test occursin("cannot use `rand(rng, 3)`; draw with ", refusal)
    listed = names_in(last(split(refusal, "; draw with "; limit=2)))
    @test sort(listed) == sort(calls)
end

@testset "a stream is given at construction, or the draws are" begin
    stream = random_stream(0)
    # Either a stream or the values its draws would give.
    @test_throws ArgumentError hamiltonian_monte_carlo(joint; HMC_OPTIONS..., rng=stream, momentum=zeros(D), uniform=.5)
    @test_throws ArgumentError metropolis_hastings(density; position=POSITION, rng=stream, noise=zeros(D), uniform=.5)
    # A Julia generator belongs to the call, not to the constructor.
    @test_throws ArgumentError hamiltonian_monte_carlo(joint; HMC_OPTIONS..., rng=Xoshiro(1))
    # A step built on a stream takes its stream at the call, and not the draws.
    keyed = prepare_julia(hamiltonian_monte_carlo(joint; HMC_OPTIONS..., rng=stream))
    @test_throws ArgumentError transition!(keyed, Xoshiro(1); rng=random_stream(3))
    # A step built without one is today's step: the same program, whichever way its draws arrive.
    @test :rng ∉ keys(hamiltonian_monte_carlo(joint; HMC_OPTIONS...).inputs)
    @test :rng ∉ keys(metropolis_hastings(density; position=POSITION).inputs)
end

@testset "a chain carries its stream from one step to the next" begin
    key = first(KEYS)
    reference = prepare_julia(hamiltonian_monte_carlo(joint; HMC_OPTIONS..., momentum=zeros(D), uniform=.5))
    prepared = prepare_julia(hamiltonian_monte_carlo(joint; HMC_OPTIONS..., rng=random_stream(0)))
    position, rng = copy(POSITION), random_stream(key)
    expected_position = copy(POSITION)
    for step in 0:2
        # Step `step` takes draws step * (D + 1) and the D that follow, then one uniform.
        first_draw = step * (D + 1)
        normals = [random_normal(key, first_draw + i) for i in 0:D - 1]
        expected = transition!(reference; position=expected_position, momentum=normals ./ sqrt.(INVERSE_MASS),
            uniform=random_uniform(key, first_draw + D))
        actual = transition!(prepared; position, rng)
        @test same(HMC_OUTPUTS, actual, expected)
        @test actual.rng == random_stream(key, first_draw + D + 1)
        position, rng, expected_position = copy(actual.position), actual.rng, copy(expected.position)
    end
end

@testset "each transition of a chain can have a stream of its own" begin
    seed, n = 5, 4
    reference = prepare_julia(hamiltonian_monte_carlo(joint; HMC_OPTIONS..., momentum=zeros(D), uniform=.5))
    position = copy(POSITION)
    for t in 1:n
        # Transition t draws from the key that the seed and t give.
        key = random_fold(seed, t)
        @test random_stream(seed, t, 0) == random_stream(key)
        draws = stream_draws(key)
        position = copy(transition!(reference; position, momentum=draws.momentum, uniform=draws.uniform).position)
    end
    @test position != POSITION
    @test RandomDraws.hmc_chain(joint, POSITION, seed, n; Base.tail(HMC_OPTIONS)...) == position
end

@testset "the example's step and the package's treat a start alike, also one that a chain cannot leave" begin
    # The log density is -Inf where the first coordinate is 3, NaN where it is 4, and the gradient has a NaN where it is 5.
    edge(x, c) = (x[1] == 3 ? -Inf : x[1] == 4 ? NaN : -sum(abs2, x) / 2, x[1] == 5 ? [NaN, -x[2], -x[3]] : -x)
    steps = map(make -> prepare_julia(make(edge; HMC_OPTIONS..., rng=random_stream(0))),
        (hamiltonian_monte_carlo, RandomDraws.hmc_in_body))
    from(first, key) = map(step -> transition!(step; position=[first, 0.5, -0.5], rng=random_stream(key)), steps)
    for key in KEYS
        ours, example = from(3.0, key)
        @test ours.accepted && ours.position[1] != 3 && isfinite(ours.logdensity)
        @test same(HMC_OUTPUTS, example, ours)
    end
    for step in steps
        @test_throws "the log density at `position` is NaN or Inf" transition!(step; position=[4.0, 0.5, -0.5])
        @test_throws "the gradient at `position` is not finite" transition!(step; position=[5.0, 0.5, -0.5])
    end
end

@testset "a Julia generator at the call gives the step its key" begin
    for step in (hamiltonian_monte_carlo(joint; HMC_OPTIONS..., rng=random_stream(0)),
            RandomDraws.hmc_in_body(joint; HMC_OPTIONS..., rng=random_stream(0)))
        keyed = prepare_julia(step)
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
end

# ---- An argument that the first statement stores ---------------------------

@kernel pair(a, b) = begin
    total = sum(a) + sum(b)
end
# Only the first statement reads `a`, before anything is written: no copy of it is held.
@kernel store_first!(s; a, shift) = begin
    s.a = a
    s.b = s.a .+ shift
end
# `a` is read after its field was written: the update sees the value of the call.
@kernel read_later!(s; a, shift) = begin
    s.a = s.a .+ shift
    s.b = a
end

@kernel tally(n) = begin
    twice = 2n
end
# The default draws before the first statement, so `before` is held here.
@kernel note!(s; rng, before, coin = rand(rng, Bool)) = begin
    s.n = before
    return coin
end
@kernel note_counter!(s; rng) = begin
    coin = note!(s; rng, before = rng.counter)
    return coin
end

@testset "an argument is held across a call only when it is read after a write" begin
    entry = (; a=[1., 2.], b=[0., 0.], shift=.5)
    stored = compile_state_transition(pair, store_first!, entry; outputs=(:a, :b))
    later = compile_state_transition(pair, read_later!, entry; outputs=(:a, :b))
    held(step) = occursin("arg_a", string(julia_expr(prepare_julia(step))))
    for (step, expected) in ((stored, (; a=[1., 2.], b=[1.5, 2.5])), (later, (; a=[1.5, 2.5], b=[1., 2.])))
        @test run!(step) == expected
        @test transition!(prepare_julia(step)) == expected
    end
    @test !held(stored)
    @test held(later)
    # The copy has a name of the build's in the two other texts too. What a refusal says of such a value, "the
    # argument `a` of `read_later!`", is asked by no emitter.
    for text in (jax_source(later), program_text(later.program))
        @test occursin("arg_a", text)
        @test !occursin("of `read_later!`", text)
    end
    # The stream's counter at the call, not after the default's draw.
    noted = compile_state_transition(tally, note_counter!, (; n=0, rng=random_stream(0)); outputs=(:n, :coin, :rng))
    @test occursin("arg_before", string(julia_expr(prepare_julia(noted))))
    for key in KEYS
        expected = (; n=4, coin=random_bool(key, 4), rng=random_stream(key, 5))
        @test run!(noted; rng=random_stream(key, 4)) == expected
        @test transition!(prepare_julia(noted); rng=random_stream(key, 4)) == expected
    end
end

# ---- The draws of one call -------------------------------------------------

# Julia computes the arguments of a call from left to right, and those after a
# `;` last. Each text stands here once, for an update and for Julia. In Julia
# its `rng` gives the numbers of the stream in the order in which it is asked.
@traceable weighed(a; k, l=0.0) = a + 10k + 100l
const CALLS = (
    semicolon=:(weighed(randn(rng); k=randn(rng))),
    comma=:(weighed(randn(rng), k=randn(rng))),
    keyword_first=:(weighed(k=randn(rng), randn(rng))),
    several=:(weighed(randn(rng); k=randn(rng), l=randn(rng))),
    both_kinds=:(weighed(k=randn(rng), randn(rng); l=randn(rng))),
    # The counter is read before the draw moves it on.
    counter_first=:(weighed(1.0 * rng.counter; k=randn(rng))),
)
mutable struct StreamNumbers
    key::Int64
    counter::Int64
end
Random.randn(g::StreamNumbers) = (g.counter += 1; random_normal(g.key, g.counter - 1))
const JULIA_CALLS = map(call -> eval(:(rng -> $call)), CALLS)
function call_numbers(rng, calls=JULIA_CALLS)
    g = StreamNumbers(rng.key, rng.counter)
    numbers = map(call -> call(g), calls)
    (; numbers..., rng=random_stream(g.key, g.counter))
end
const CALL_STREAMS = [random_stream(key, 3) for key in KEYS]
called(update, outputs=keys(CALLS)) = compile_state_transition(RandomDraws.number, update, (; x=0., rng=random_stream(0));
    outputs=(outputs..., :rng))
function same_as_julia(step, numbers, draws)
    prepared = prepare_julia(step)
    for rng in CALL_STREAMS
        expected = numbers(rng)
        @test expected.rng.counter == rng.counter + draws
        @test run!(step; rng) == expected
        @test transition!(prepared; rng) == expected
    end
end

# The same arguments, given to an update.
@kernel weigh!(s, a; k, l=0.0) = begin
    s.x = a + 10k + 100l
end
function told(call)
    at = Meta.isexpr(call.args[2], :parameters) ? 3 : 2
    Expr(:call, :weigh!, call.args[2:at-1]..., :s, call.args[at:end]...)
end
@eval @kernel by_update!(s; rng) = begin
    $((:($(told(call)); $name = s.x) for (name, call) in pairs(CALLS))...)
    return $(Expr(:tuple, keys(CALLS)...))
end
# The arguments are left out, and their defaults draw: one signature, for an update and for Julia.
const DEFAULTS = :(weigh_defaults!(s, rng, a=randn(rng); k=randn(rng), l=randn(rng)))
@eval @kernel $DEFAULTS = begin
    s.x = a + 10k + 100l
end
@kernel by_default!(s; rng) = begin
    weigh_defaults!(s, rng)
end
mutable struct Slot
    x::Float64
end
@eval $(Expr(:call, :julia_defaults!, DEFAULTS.args[2:end]...)) = (s.x = a + 10k + 100l)
function default_numbers(rng)
    s, g = Slot(0.), StreamNumbers(rng.key, rng.counter)
    julia_defaults!(s, g)
    (; x=s.x, rng=random_stream(g.key, g.counter))
end

@testset "the draws of one call of an update come in Julia's order" begin
    same_as_julia(called(by_update!), call_numbers, 13)
    same_as_julia(called(by_default!, (:x,)), default_numbers, 3)
end

# The same texts as calls of a Julia function. `both_kinds`, a keyword before the `;` and one after it, is among
# them since ReactiveKernels 0.2.330, which writes such a call as Julia reads it. Before that it wrote the call
# with two parts after a `;`, which Julia refuses where the text is defined, and this list left the case out.
@eval @kernel by_function!(s; rng) = begin
    $((:($name = $call) for (name, call) in pairs(CALLS))...)
    return $(Expr(:tuple, keys(CALLS)...))
end
function_step() = called(by_function!, keys(CALLS))
# Each step with what Julia gives for it, for the checks of C++ and JAX.
ordered_steps() = (; by_update=(called(by_update!), call_numbers), by_function=(function_step(), call_numbers),
    by_default=(called(by_default!, (:x,)), default_numbers))

@testset "the draws of one call of a Julia function come in Julia's order" begin
    same_as_julia(function_step(), call_numbers, 13)
    # A splat stands beside the named arguments in the order of the text, and its record is not copied.
    lowered(x) = first(ReactiveKernelMethods._lower_method(@__MODULE__, :text!, [:s, :rng, :extra], Expr(:block, x)))
    for (text, call) in (:(s.x = weighed(randn(rng); extra..., k=randn(rng))) => :(s.x = weighed(draw; extra..., k=draw_2)),
            :(s.x = weighed(randn(rng); k=randn(rng), extra...)) => :(s.x = weighed(draw; k=draw_2, extra...)))
        # The step before which a name stands goes to the build with a question (`_ask_beside`).
        statements = [Meta.isexpr(x, :kr_beside) ? first(x.args) : x for x in lowered(text).args]
        @test [first(x.args) for x in statements if Meta.isexpr(x, :kr_call)] == [(:draw,), (:draw_2,)]
        @test last(statements) == call
    end
    # A field one dot deep that stands alone is read when a call with a keyword is made, as Julia to 1.13 does.
    # After the `;`, and two dots deep, it is read in its turn.
    texts(call) = string.(filter(x -> x isa Expr, lowered(:(s.x = $call)).args)[[1, end]])
    @test last(texts(:(weighed(rng.counter, k=randn(rng))))) == string(:(s.x = weighed(rng.counter, k=draw)))
    @test last(texts(:(weighed(rng.counter; k=randn(rng))))) == string(:(s.x = weighed(rng.counter; k=draw)))
    @test texts(:(weighed(0.0; l=rng.counter, k=randn(rng)))) ==
        [string(:(value = rng.counter)), string(:(s.x = weighed(0.0; l=value, k=draw)))]
    @test texts(:(weighed(extra.rng.counter; k=randn(extra.rng)))) ==
        [string(:(value = extra.rng.counter)), string(:(s.x = weighed(value; k=draw)))]
    # A `;` with nothing after it changes neither: the first call has no keyword, and the second has one.
    @test texts(:(weighed(rng.counter, randn(rng);))) ==
        [string(:(value = rng.counter)), string(:(s.x = weighed(value, draw;)))]
    @test last(texts(:(weighed(k=rng.counter, randn(rng);)))) == string(:(s.x = weighed(k=rng.counter, draw;)))
    # This held before the arguments had Julia's order, and has to stay: a draw writes its generator alone, so
    # before a keyword that only draws nothing else is copied, such as a table of data.
    @test last(lowered(:(s.x = weighed(extra.a; l=extra.b, k=randn(rng)))).args) == :(s.x = weighed(extra.a; l=extra.b, k=draw))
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

# `tree_draws!` names each draw by its purpose and its position.
addressed(rng) = compile_state_transition(RandomDraws.number, RandomDraws.tree_draws!,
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

# `keep!` is one step of reservoir sampling.
kept(rng) = compile_state_transition(RandomDraws.reservoir, RandomDraws.keep!, (; kept=zeros(D), rng, item=1., seen=1);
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

    # HMC closed over a target written as equations: one kernel for the step with its draws.
    for step in (hamiltonian_monte_carlo(gaussian_target; HMC_OPTIONS..., rng=random_stream(0)),
            RandomDraws.hmc_in_body(gaussian_target; HMC_OPTIONS..., rng=random_stream(0)))
        native, kernel = prepare_julia(step), prepare(resolved_kernel(step); want=:result)
        for key in KEYS
            want = transition!(native; rng=random_stream(key))
            got = kernel(entry_arguments(step, (; rng=random_stream(key)))...)
            @test all(n -> got[n] == want[n], (HMC_OUTPUTS..., :rng))
        end
    end
end

# What the C++ of `step` prints for each stream, by the case's number. `wanted` has the results' shapes.
function cpp_lines(step, streams, wanted)
    decl, body = String[], IOBuffer()
    for (k, (rng, want)) in enumerate(zip(streams, wanted))
        println(body, "static void case_$k(void) {\n  drawn_inputs in = {0};\n  drawn_outputs out = {0};")
        assign!(body, decl, "in", NamedTuple{step.program.inputs}(entry_arguments(step, (; rng))))
        buffers!(body, decl, "out.rk_result", want)
        println(body, "  int status = drawn(&in, &out);\n  printf(\"case $k status %d\\n\", status);")
        emit_print(body, "$k out", "out.rk_result", want)
        println(body, "}")
    end
    host = host_program(decl, String(take!(body)), ["case_$k" for k in eachindex(streams)])
    output_lines(compile_and_run(cpp_source(step; name=:drawn), cpp_header(step; name=:drawn), host))
end

@testset "compiled C++ takes the draws of one call in Julia's order" begin
    for (step, numbers) in ordered_steps()
        wanted = numbers.(CALL_STREAMS)
        lines = cpp_lines(step, CALL_STREAMS, wanted)
        for (k, want) in enumerate(wanted)
            @test lines[("case", "$k")] == "status 0"
            @test all(n -> parity(lines, k, "out.$n", want[n]), Base.front(keys(want)))
            @test parity(lines, k, "out.rng.counter", want.rng.counter; exact=true)
        end
    end
end

@testset "compiled C++ draws the same numbers" begin
    draws, keys_ = sampled(D), [KEYS..., -831, typemax(Int64)]
    lines = cpp_lines(draws, random_stream.(keys_), [sample_reference(key, D) for key in keys_])
    for (k, key) in enumerate(keys_)
        want = sample_reference(key, D)
        @test lines[("case", "$k")] == "status 0"
        # Uniform numbers, coins and indices have the same bits. The logarithm
        # and the root of the other two are the C library's.
        for n in (:uniform, :coin, :uniforms, :index)
            @test parity(lines, k, "out.$n", want[n]; exact=true)
        end
        for n in (:exponential, :normal, :normals)
            @test parity(lines, k, "out.$n", want[n])
        end
        for n in keys(want.rng)
            @test parity(lines, k, "out.rng.$n", want.rng[n]; exact=true)
        end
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
            new = hamiltonian_monte_carlo(joint; HMC_OPTIONS..., rng=random_stream(0))
            body = RandomDraws.hmc_in_body(joint; HMC_OPTIONS..., rng=random_stream(0))
            dense = (; HMC_OPTIONS..., inverse_mass=DENSE_INVERSE_MASS)
            dense_new = hamiltonian_monte_carlo(joint; dense..., rng=random_stream(0))
            sources = (; hmc_today=today, mh_today=walk, hmc=new, hmc_body=body, hmc_dense=dense_new,
                hmc_dense_today=hamiltonian_monte_carlo(joint; dense..., momentum=zeros(D), uniform=.5),
                mh=metropolis_hastings(density; position=POSITION, scale=.5, rng=random_stream(0)),
                loop=truncated(random_stream(0)), coins=coins(random_stream(0)), addressed=addressed(random_stream(0)),
                kept=kept(random_stream(0)), map(first, ordered_steps())...)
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
            prepared = prepare_julia(dense_new)
            for key in (KEYS..., -3)
                out, draws = transition!(prepared; rng=random_stream(key)), stream_draws(key)
                push!(cases, join(("dense", key, out.accepted, out.energy_error, draws.uniform,
                    out.position..., dense_momentum(draws.noise)...), ' '))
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
            for (name, (_, numbers)) in pairs(ordered_steps()), rng in CALL_STREAMS
                want = numbers(rng)
                push!(cases, join(("calls", name, rng.key, rng.counter, want.rng.counter, Base.front(Tuple(want))...), ' '))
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
            # A vector of each kind of draw for a `Float32` vector, here in JAX's
            # 64-bit mode: the stream's uniform numbers are 64-bit there, and JAX
            # chooses the type of the product that rounds one toward zero.
            write_float32_vectors(dir)
            script = joinpath(@__DIR__, "random_draws.py")
            @test success(pipeline(`$python $script $dir $D $d $(length(keys)) $N_ITEMS`; stdout, stderr))
        end
    end
end


@testset "emitted JAX modules of a Float32 position draw the same numbers" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON for the JAX draw checks"
    else
        mktempdir() do dir
            position = Float32.(POSITION)
            options = (; position, step_size=.125f0, n_steps=3, rng=random_stream(0))
            samplers = (; hmc=hamiltonian_monte_carlo(joint; options..., inverse_mass=Float32.(INVERSE_MASS)),
                dense=hamiltonian_monte_carlo(joint; options..., inverse_mass=Float32.(DENSE_INVERSE_MASS)),
                mh=metropolis_hastings(density; position, scale=.5f0, rng=random_stream(0)))
            cases, typed = String[], String[]
            for (name, sampler) in pairs(samplers)
                write(joinpath(dir, "$name.py"), jax_source(sampler))
                # What compiled Julia returns, for the Python side to compare.
                prepared = prepare_julia(sampler)
                for key in (KEYS..., -3)
                    out = transition!(prepared; rng=random_stream(key))
                    push!(cases, join((name, key, out.accepted, out.log_acceptance, out.position...), ' '))
                end
                # The stream of a transition, which the page advises for a
                # chain. Its key is a fold and so beyond 32 bits. A row has
                # the counter of the stream that the step returns, too: the
                # module has to return the key it was given and that counter.
                name === :hmc || continue
                for (seed, transition) in TRANSITION_STREAMS
                    stream = random_stream(seed, transition, 0)
                    out = transition!(prepared; rng=stream)
                    @test out.rng == random_stream(stream.key, D + 1)
                    push!(typed, join((name, stream.key, out.rng.counter, out.accepted, out.log_acceptance,
                        out.position...), ' '))
                end
            end
            write(joinpath(dir, "julia_results.txt"), join(cases, '\n'))
            write(joinpath(dir, "julia_typed_keys.txt"), join(typed, '\n'))
            # A vector of each kind of draw for a `Float32` vector.
            write_float32_vectors(dir)
            # A 32-bit module runs without JAX's 64-bit mode: a process of its own.
            script = joinpath(@__DIR__, "random_draws_float32.py")
            @test success(pipeline(`$python $script $dir $D`; stdout, stderr))
            # A key beyond 32 bits enters a 32-bit module as a typed JAX key,
            # by the page. The script writes in words what the `hmc` module
            # gave for such streams against compiled Julia, and where JAX
            # refused the key, JAX's words with the statements of the module.
            # The answer is printed whatever it is, and the module has to
            # agree for every stream, in what the step computes and in the
            # stream that it returns. The step that reads the key out of the
            # stream draws nothing, and neither does the one that joins the
            # stream again. ReactiveKernels hands a typed key on in such a
            # step from 0.2.345.
            file = joinpath(dir, "typed_keys_answer.txt")
            answer = isfile(file) ? read(file, String) : "no answer"
            println("The stream of a transition in a 32-bit JAX module, its key as a typed JAX key: ", answer)
            @test startswith(answer, "agrees with compiled Julia for $(length(TRANSITION_STREAMS)) keys")
        end
    end
end

end
