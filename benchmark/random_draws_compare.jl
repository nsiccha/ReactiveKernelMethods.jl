# PROTOTYPE (design decision pending): old against new for draws written inside an update.
#
#     julia --project=ENV benchmark/random_draws_compare.jl PACKAGE OUT [D ...]
#
# ENV is an environment whose ReactiveKernelMethods is the checkout at PACKAGE.
# The script writes OUT. Run it once for the package before the change and
# once for the package with it, with the same dimensions D (default 3), and
# compare the two files:
#
# - `today ...` and `program ...` lines must be the same in both files. They
#   hold the shipped HMC and Metropolis steps on fixed draws, bit for bit, and
#   a hash of their emitted JAX modules.
# - `stream ...` lines exist only where the package can draw inside an update.
#   Each must repeat the `today` line of the same sampler, dimension and key.
#   The script checks this itself and fails otherwise.
# - `time ...` lines are nanoseconds and bytes for one transition (the fastest
#   of 7 runs, one thread), on a standard normal target whose gradient costs
#   about as little as a draw, so the draws weigh as much as they can:
#   `today` is the shipped constructor with Julia's own generator drawing
#   outside the step, `supplied` is that step fed the stream's numbers drawn
#   outside, `stream` draws inside the update.
#
# With RK_JAX_PYTHON set it also times the emitted JAX modules on the CPU
# (`time jax ...` lines, written by benchmark/random_draws.py).
using Random, LinearAlgebra, SHA, Printf, ReactiveKernelMethods

const RK = ReactiveKernelMethods.ReactiveKernels
const PACKAGE = realpath(ARGS[1])
const OUT = ARGS[2]
const DIMENSIONS = length(ARGS) > 2 ? parse.(Int, ARGS[3:end]) : [3]
realpath(pkgdir(ReactiveKernelMethods)) == PACKAGE ||
    error("ReactiveKernelMethods was loaded from $(pkgdir(ReactiveKernelMethods)), not from $PACKAGE")

const EXAMPLE = joinpath(PACKAGE, "examples", "random_draws.jl")
const DRAWS_INSIDE = isdefined(ReactiveKernelMethods, :random_stream) && isfile(EXAMPLE)
DRAWS_INSIDE && include(EXAMPLE)
const random_stream = DRAWS_INSIDE ? ReactiveKernelMethods.random_stream : nothing

density(q, _) = -dot(q, q) / 2
joint(q, c) = (density(q, c), -q)
const KEYS = (7, 831)
example(d) = (; position=collect(range(-.5, .75; length=d)), inverse_mass=collect(range(.5, 2.; length=d)))

bits(x::Float64) = string(reinterpret(UInt64, x); base=16, pad=16)
bits(x::AbstractArray) = join(map(bits, x), ',')
bits(x) = string(x)
record(out, names) = join((string(n, '=', bits(getproperty(out, n))) for n in names), ' ')
const HMC = (:position, :logdensity, :gradient, :accepted, :log_acceptance, :energy_error)
const METROPOLIS = (:position, :logdensity, :accepted, :log_acceptance)

function results(io, d)
    position, inverse_mass = example(d)
    options = (; position, step_size=.125, n_steps=3, inverse_mass)
    hmc = hamiltonian_monte_carlo(joint; options..., momentum=zeros(d), uniform=.5)
    walk = metropolis_hastings(density; position, scale=.5, noise=zeros(d), uniform=.5)
    println(io, "program hmc ", d, ' ', bytes2hex(sha256(jax_source(hmc))))
    println(io, "program metropolis ", d, ' ', bytes2hex(sha256(jax_source(walk))))
    hmc, walk = prepare_julia(hmc), prepare_julia(walk)
    inside = DRAWS_INSIDE ? (prepare_julia(Main.RandomDraws.hmc(joint; options..., rng=random_stream(0))),
        prepare_julia(Main.RandomDraws.metropolis(density; position, scale=.5, rng=random_stream(0)))) : nothing
    for key in KEYS
        noise, uniform = RK.random_normals(key, 0, d), RK.random_uniform(key, d)
        today = (record(transition!(hmc; momentum=noise ./ sqrt.(inverse_mass), uniform), HMC),
            record(transition!(walk; noise, uniform), METROPOLIS))
        println(io, "today hmc ", d, ' ', key, ' ', today[1])
        println(io, "today metropolis ", d, ' ', key, ' ', today[2])
        isnothing(inside) && continue
        stream = (record(transition!(inside[1]; rng=random_stream(key)), HMC),
            record(transition!(inside[2]; rng=random_stream(key)), METROPOLIS))
        println(io, "stream hmc ", d, ' ', key, ' ', stream[1])
        println(io, "stream metropolis ", d, ' ', key, ' ', stream[2])
        stream == today || error("the step that draws inside differs from today's on the same draws (d = $d, key = $key)")
    end
end

# A chain that carries only the position, so each kind does the same target work.
function chain_today!(prepared, rng, position, n)
    out = transition!(prepared, rng; position)
    for _ in 2:n
        out = transition!(prepared, rng; position=out.position)
    end
    out.position[1]
end
function chain_supplied!(prepared, name, position, n)
    d = length(position)
    out = transition!(prepared; position, name => RK.random_normals(1, 0, d), uniform=RK.random_uniform(1, d))
    for key in 2:n
        out = transition!(prepared; position=out.position, name => RK.random_normals(key, 0, d),
            uniform=RK.random_uniform(key, d))
    end
    out.position[1]
end
function chain_stream!(prepared, position, n)
    out = transition!(prepared; rng=random_stream(1), position)
    for key in 2:n
        out = transition!(prepared; rng=random_stream(key), position=out.position)
    end
    out.position[1]
end

# Nanoseconds and bytes for one transition: the fastest of `repeats` runs.
function per_transition(run, n; repeats=7)
    run(2)
    best = minimum(_ -> (@elapsed run(n)), 1:repeats)
    1e9 * best / n, (@allocated run(n)) / n
end
timed(io, sampler, d, kind, measured) = @printf(io, "time julia %s %d %s %.0f %.0f\n", sampler, d, kind, measured...)

function timings(io, d)
    position = collect(range(-.5, .75; length=d))
    n = max(200, 200_000 ÷ d)
    x, rng = zeros(d), Xoshiro(1)
    fills = max(10, 1_000_000 ÷ d)
    timed(io, "normal", d, "julia", per_transition(m -> (for _ in 1:m; randn!(rng, x); end; x[1]), fills) ./ (d, 1))
    timed(io, "normal", d, "stream", per_transition(m -> sum(key -> RK.random_normals(key, 0, d)[1], 1:m), fills) ./ (d, 1))
    for (sampler, variate, build, inside) in (
            ("metropolis", :noise, (; supplied...) -> metropolis_hastings(density; position, scale=.5, supplied...),
                () -> Main.RandomDraws.metropolis(density; position, scale=.5, rng=random_stream(0))),
            ("hmc1", :momentum, (; supplied...) -> hamiltonian_monte_carlo(joint; position, step_size=.125, n_steps=1, supplied...),
                () -> Main.RandomDraws.hmc(joint; position, step_size=.125, n_steps=1, rng=random_stream(0))),
            ("hmc10", :momentum, (; supplied...) -> hamiltonian_monte_carlo(joint; position, step_size=.125, n_steps=10, supplied...),
                () -> Main.RandomDraws.hmc(joint; position, step_size=.125, n_steps=10, rng=random_stream(0))))
        today = prepare_julia(build())
        supplied = prepare_julia(build(; variate => zero(position), uniform=.5))
        timed(io, sampler, d, "today", per_transition(m -> chain_today!(today, Xoshiro(1), position, m), n))
        timed(io, sampler, d, "supplied", per_transition(m -> chain_supplied!(supplied, variate, position, m), n))
        DRAWS_INSIDE || continue
        stream = prepare_julia(inside())
        timed(io, sampler, d, "stream", per_transition(m -> chain_stream!(stream, position, m), n))
    end
end

function jax_modules(dir, d)
    position = collect(range(-.5, .75; length=d))
    options = (; position, step_size=.125, n_steps=10)
    write(joinpath(dir, "hmc_today_$d.py"),
        jax_source(hamiltonian_monte_carlo(joint; options..., momentum=zeros(d), uniform=.5)))
    write(joinpath(dir, "mh_today_$d.py"),
        jax_source(metropolis_hastings(density; position, scale=.5, noise=zeros(d), uniform=.5)))
    DRAWS_INSIDE || return
    write(joinpath(dir, "hmc_stream_$d.py"), jax_source(Main.RandomDraws.hmc(joint; options..., rng=random_stream(0))))
    write(joinpath(dir, "mh_stream_$d.py"),
        jax_source(Main.RandomDraws.metropolis(density; position, scale=.5, rng=random_stream(0))))
end

open(OUT, "w") do io
    println(io, "package ", pkgversion(ReactiveKernelMethods), " draws-inside=", DRAWS_INSIDE, " julia=", VERSION,
        " cpu=", Sys.CPU_NAME)
    foreach(d -> results(io, d), DIMENSIONS)
    foreach(d -> timings(io, d), DIMENSIONS)
end
python = get(ENV, "RK_JAX_PYTHON", "")
if !isempty(python)
    mktempdir() do dir
        foreach(d -> jax_modules(dir, d), DIMENSIONS)
        run(`$python $(joinpath(@__DIR__, "random_draws.py")) $dir $OUT $DIMENSIONS`)
    end
end
println("wrote ", OUT)
