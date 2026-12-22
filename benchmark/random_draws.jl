# PROTOTYPE (design decision pending): what draws inside the method cost.
#
#     julia --project=<env> benchmark/random_draws.jl [emit-directory]
#
# Times one compiled Julia transition on a standard normal target, whose
# gradient costs about as little as a draw does, so the draws weigh as much as
# they can. "Today" is the shipped constructor: Julia draws the momentum and
# the uniform outside the step, with its own generator. The middle column
# feeds that same step the stream's numbers, drawn outside, which separates
# what the generator costs from what drawing inside the method costs. With an
# emit directory it also writes the JAX modules that benchmark/random_draws.py times.
using Random, LinearAlgebra, Printf, ReactiveKernelMethods
using ReactiveKernelMethods: random_stream
using ReactiveKernels: random_normals, random_uniform

include(joinpath(@__DIR__, "..", "examples", "random_draws.jl"))
using .RandomDraws

density(q, _) = -dot(q, q) / 2
joint(q, c) = (density(q, c), -q)

# A chain that carries only the position, so each kind does the same target work.
function chain_today!(prepared, rng, position, n)
    out = transition!(prepared, rng; position)
    for _ in 2:n
        out = transition!(prepared, rng; position=out.position)
    end
    out.position[1]
end
function chain_stream!(prepared, seed, position, n)
    out = transition!(prepared; rng=random_stream(seed, 1, 0), position)
    for t in 2:n
        out = transition!(prepared; rng=random_stream(seed, t, 0), position=out.position)
    end
    out.position[1]
end
# Today's step fed the stream's draws by its caller: the same numbers as in the method.
function chain_supplied!(prepared, name, seed, position, n)
    d = length(position)
    out = transition!(prepared; position, name => random_normals(seed, 0, d), uniform=random_uniform(seed, d))
    for t in 2:n
        key = seed + t
        out = transition!(prepared; position=out.position, name => random_normals(key, 0, d), uniform=random_uniform(key, d))
    end
    out.position[1]
end

# Nanoseconds and bytes for one transition: the fastest of `repeats` runs.
function per_transition(run, n; repeats=7)
    run(2)
    best = minimum(_ -> (@elapsed run(n)), 1:repeats)
    1e9 * best / n, (@allocated run(n)) / n
end

function report(name, variate, build, sizes, n_of)
    println("\n", name, "\n")
    println("| d | today: Julia draws outside (Xoshiro) | today's step, the stream's draws made outside | ",
        "draws in the method (stream) | in the method / today | bytes per step: today, in the method |")
    println("|---|---|---|---|---|---|")
    for d in sizes
        position = collect(range(-.5, .75; length=d))
        today, supplied, stream = map(prepare_julia, build(position))
        n = n_of(d)
        a, a_bytes = per_transition(n -> chain_today!(today, Xoshiro(1), position, n), n)
        b, _ = per_transition(n -> chain_supplied!(supplied, variate, 1, position, n), n)
        c, c_bytes = per_transition(n -> chain_stream!(stream, 1, position, n), n)
        @printf("| %d | %.0f ns | %.0f ns | %.0f ns | %.2f | %.0f, %.0f |\n", d, a, b, c, c / a, a_bytes, c_bytes)
    end
end

hmc_kinds(n_steps) = position -> begin
    options = (; position, step_size=.125, n_steps)
    (hamiltonian_monte_carlo(joint; options...),
        hamiltonian_monte_carlo(joint; options..., momentum=zero(position), uniform=.5),
        RandomDraws.hmc(joint; options..., rng=random_stream(0)))
end
metropolis_kinds(position) = (metropolis_hastings(density; position, scale=.5),
    metropolis_hastings(density; position, scale=.5, noise=zero(position), uniform=.5),
    RandomDraws.metropolis(density; position, scale=.5, rng=random_stream(0)))

function generators(sizes)
    println("\nOne standard normal, by generator\n")
    println("| d | Julia: `randn!(Xoshiro, x)` | stream: `random_normals(key, 0, d)` | ratio |")
    println("|---|---|---|---|")
    for d in sizes
        x, rng = zeros(d), Xoshiro(1)
        n = max(10, 2_000_000 ÷ d)
        fill_julia(n) = (for _ in 1:n; randn!(rng, x); end; x[1])
        fill_stream(n) = (s = 0.; for key in 1:n; s += random_normals(key, 0, d)[1]; end; s)
        a, _ = per_transition(fill_julia, n)
        b, _ = per_transition(fill_stream, n)
        @printf("| %d | %.1f ns | %.1f ns | %.1f |\n", d, a / d, b / d, b / a)
    end
end

function main()
    sizes = (2, 10, 100, 1000)
    steps(d) = max(200, 400_000 ÷ d)
    println("Julia ", VERSION, ", ", Sys.CPU_NAME, ", one thread; times are the fastest of 7 runs.")
    generators(sizes)
    report("Metropolis, one transition (one density evaluation)", :noise, metropolis_kinds, sizes, steps)
    report("HMC with 1 leapfrog step, one transition", :momentum, hmc_kinds(1), sizes, steps)
    report("HMC with 10 leapfrog steps, one transition", :momentum, hmc_kinds(10), sizes, d -> max(100, 100_000 ÷ d))
    isempty(ARGS) && return
    dir = only(ARGS)
    for d in (10, 1000)
        position = collect(range(-.5, .75; length=d))
        options = (; position, step_size=.125, n_steps=10)
        write(joinpath(dir, "hmc_today_$d.py"),
            jax_source(hamiltonian_monte_carlo(joint; options..., momentum=zeros(d), uniform=.5)))
        write(joinpath(dir, "hmc_stream_$d.py"), jax_source(RandomDraws.hmc(joint; options..., rng=random_stream(0))))
        write(joinpath(dir, "mh_today_$d.py"),
            jax_source(metropolis_hastings(density; position, scale=.5, noise=zeros(d), uniform=.5)))
        write(joinpath(dir, "mh_stream_$d.py"),
            jax_source(RandomDraws.metropolis(density; position, scale=.5, rng=random_stream(0))))
    end
    println("\nwrote the JAX modules to ", dir)
end

main()
