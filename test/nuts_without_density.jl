# NUTS where the log density is +Inf or NaN. Both say that the target has no value there, and every rule reads them as
# -Inf: no transition draws such a state, and a chain that stands at one leaves it. BlackJAX draws a state at +Inf, and
# then never moves again; that is the one place where `rule=:blackjax` departs from it.
#
# Each transition runs on the interpreter, in compiled Julia, in C++ and in JAX.
module NUTSWithoutDensity
using Test, Random
using ReactiveKernelMethods
using ReactiveKernelsCpp
import ReactiveKernelsJAX
using ReactiveKernels: @kernel
import JSON
const RKM = ReactiveKernelMethods
# The cases' form, and the C11 host that runs them.
include("nuts_cpp_fixtures.jl")

# A standard Gaussian up to the edge `control[1]` of the first coordinate. Beyond it the log density is `control[2]`,
# and the gradient stays the Gaussian's, so a trajectory can pass there and come back.
@kernel edged(position, control) = begin
    logdensity = ifelse(position[1] > control[1], control[2], -dot(position, position) / 2)
    gradient = -(1.0 .* position)
end
edged_value(q, c) = (q[1] > c[1] ? c[2] : -dot(q, q) / 2, -q)
const EDGED = (; target=PureKernel(edged; have=(:position, :control), want=(:logdensity, :gradient),
    types=(; position=Vector{Float64}, control=Vector{Float64})))
const EDGE, DEPTH = 1.2, 4

# `n` transitions of one chain on the interpreter: the arguments of each, and what it returned.
function played(program, m, value, position, n; seed=3)
    rng, control = Xoshiro(seed), [EDGE, value]
    map(1:n) do _
        logdensity, gradient = edged_value(position, control)
        key = (randn(rng, 2), rand(rng, Bool, DEPTH), rand(rng, (1 << DEPTH) - 1), rand(rng, DEPTH))
        args = (; key, position, logdensity, gradient, step_size=0.4, inverse_mass=[1.0, 0.8], control,
            max_depth=DEPTH, divergence_threshold=1000.0)
        values = reactive_nuts_prototypes(m; args...)
        out = NamedTuple{program.outputs}(run_resolved(program, map(n -> values[n], program.inputs)...))
        position = out.position
        (; args, out)
    end
end
# What a transition returns apart from the energy and the log densities, which are the target's own at a state that
# the chain did not leave.
moved(out) = Base.structdiff(out, NamedTuple{(:energy, :logdensity, :left_logdensity, :right_logdensity)})
# A compiled program against the interpreter. Both make the same trajectory, and a log density, with what is computed from
# it, can differ in its last digit: the program's `dot` rounds each product and its sum once, and that of BLAS does so on
# some processors only.
const FROM_DENSITY = (:energy, :logdensity, :left_logdensity, :right_logdensity, :acceptance_rate)
same(name, a, b) = name in FROM_DENSITY ? isapprox(a, b; rtol=1e-12, nans=true) : isequal(a, b)

place(x) = x isa AbstractArray ? similar(x) : nothing
rows(x::Tuple) = map(rows, x)
rows(x::NamedTuple) = map(rows, x)
rows(x) = x

const BEYOND, WITHIN, N = [1.3, 0.3], [0.9, -0.4], 12

@testset "a state without a density is never drawn, and is left: $rule" for rule in (:dynamichmc, :stan, :blackjax)
    m = method(rule, :diagonal, :injected_graph; model=EDGED)
    program = resolve_method(m; valid=nuts_inputs(m), outputs=nuts_outputs(m))
    chains = Dict((value, start) => played(program, m, value, start, N)
        for value in (Inf, NaN, -Inf) for start in (BEYOND, WITHIN))

    for ((value, start), chain) in chains
        draws = [step.out for step in chain]
        # From a state within, and after a state beyond is left, every draw has a density.
        left = something(findfirst(out -> out.position != start, draws), 0)
        @test 1 <= left <= N
        @test all(out -> isfinite(out.logdensity) && out.position[1] <= EDGE, draws[left:end])
        # Until a state beyond is left, each transition diverged at its first step and returned that state as it was.
        start === BEYOND && @test all(out -> out.diverged && out.n_states == 1 && isequal(out.logdensity, value), draws[1:left-1])
        # It goes on from there: the chain is not held at the place it came to.
        @test length(unique(out.position for out in draws)) > 3
    end
    # A chain within met the edge, and one beyond did not leave at once, or nothing above was asked.
    @test count(step -> step.out.diverged, chains[(Inf, WITHIN)]) > 1
    @test first(chains[(Inf, BEYOND)]).out.diverged
    # +Inf, NaN and -Inf are one and the same to the sampler.
    for start in (BEYOND, WITHIN), value in (Inf, NaN)
        @test all(((a, b),) -> isequal(moved(a.out), moved(b.out)), zip(chains[(value, start)], chains[(-Inf, start)]))
    end

    steps = reduce(vcat, [chains[(value, start)] for value in (Inf, NaN, -Inf) for start in (BEYOND, WITHIN)])
    all_cases, expected = [step.args for step in steps], [step.out for step in steps]
    values = map(args -> reactive_nuts_prototypes(m; args...), all_cases)
    prepared = prepare_julia(program, values[1])
    for (value, out) in zip(values, expected)
        compiled = transition!(prepared, map(n -> place(value[n]), program.outputs), nothing;
            inputs=map(n -> value[n], program.inputs))
        @test all(same(n, a, out[n]) for (n, a) in zip(program.outputs, compiled))
    end

    source, header = nuts_cpp_source(m; all_cases[1]...), nuts_cpp_header(m; all_cases[1]...)
    lines = output_lines(compile_and_run(source, header, host_source(:nuts_transition, all_cases, expected)))
    for (k, out) in enumerate(expected)
        @test lines[("case", "$k")] == "status 0"
        foreach(n -> (@test parity(lines, k, "$n", out[n])), keys(out))
    end

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run these transitions in JAX"
    else
        mktempdir() do directory
            # The same numbers through the functions of `python/rkm_nuts_replay.py`: the kernels of `:injected_graph`
            # do not say the type of their key, which a module in JAX needs.
            write(joinpath(directory, "emitted.py"), jax_nuts_source(method(rule, :diagonal, :injected; model=EDGED)))
            write(joinpath(directory, "cases.json"), JSON.json((; max_depth=DEPTH, inputs=map(rows, all_cases),
                expected=map(rows, expected)); allownan=true))
            @test success(pipeline(`$python -B $(joinpath(@__DIR__, "nuts_without_density.py")) $directory`; stdout, stderr))
        end
    end
end

# With `record_leaves`, the recorded probabilities are those of the draw: from a state without a density, all on the
# first state that has one.
@testset "recorded weights from a start without a density: $rule" for rule in (:dynamichmc, :stan, :blackjax)
    for value in (Inf, NaN, -Inf)
        target = BlackBoxKernel(:eval; native=NativeBinding((q, _) -> edged_value(q, [EDGE, value])))
        m = reactive_nuts_method(; value_and_gradient=target, rule, record_leaves=true)
        state = reactive_nuts_state(m; key=UInt64(1), position=BEYOND, control=(), step_size=0.4, inverse_mass=ones(2), max_depth=DEPTH)
        left = 0
        for key in 1:20
            RKM.assign!(state, :position, BEYOND)        # the C host has an `assign!` of its own
            RKM.assign!(state, :key, UInt64(key))
            run!(state, m)
            n = read!(state, :n_states)
            weights = read!(state, :leaf_weights)[1:n+1]
            leaves = read!(state, :position) != BEYOND
            @test weights == [k == (leaves ? 2 : 1) for k in 1:n+1]
            left += leaves && n > 1
        end
        # Some of these trees grew past the state that became the draw.
        @test left > 0
    end
end

# A gradient that is not finite there is another matter: it makes the momentum so at the first half step, and no
# trajectory leads away. Each transition counts as a divergence and returns the state, without an error.
@testset "a state whose gradient is not finite is kept, as a divergence: $rule" for rule in (:dynamichmc, :stan, :blackjax)
    target = BlackBoxKernel(:eval; native=NativeBinding((q, _) -> q[1] > EDGE ? (NaN, [NaN, NaN]) : edged_value(q, [EDGE, NaN])))
    m = reactive_nuts_method(; value_and_gradient=target, rule)
    state = reactive_nuts_state(m; key=UInt64(1), position=BEYOND, control=(), step_size=0.4, inverse_mass=ones(2), max_depth=DEPTH)
    for key in 1:5
        RKM.assign!(state, :key, UInt64(key))
        run!(state, m)
        @test read!(state, :position) == BEYOND && read!(state, :diverged) && read!(state, :n_states) == 1
    end
end

# The chain with a dense metric has BlackJAX's rule in a text of its own. The warm-up shortens the step after each
# transition that fails, so a chain has about three tries, and with the key 3 it never leaves, at -Inf neither.
@testset "a chain of `fixed_dense_method` takes +Inf and NaN as it takes -Inf" begin
    names = (:position, :transitions, :warmup_divergences, :step_size, :inverse_mass)
    ends = map((Inf, NaN, -Inf)) do value
        target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, _) -> edged_value(q, [EDGE, value])))
        prototype = fixed_dense_prototype(Float64, 2; warmup=40, n_draws=8, segment_evaluations=50, max_tree_depth=DEPTH)
        m = fixed_dense_method(; value_and_gradient=target, prototype)
        map(1:5) do key
            state = fixed_dense_state(m, prototype; key=UInt64(key), sampling_key=UInt64(4), position=BEYOND, step_size=0.4)
            for _ in 1:4
                RKM._run!(state, m.method.body)
            end
            @test read!(state, :transitions) > 4
            if key != 3
                @test read!(state, :position)[1] <= EDGE && isfinite(read!(state, :logdensity))
                @test read!(state, :warmup_divergences) < read!(state, :transitions)
            end
            map(n -> copy(read!(state, n)), names)
        end
    end
    @test isequal(ends[1], ends[3]) && isequal(ends[2], ends[3])
    @test ends[3][3][1] == BEYOND
end

end
