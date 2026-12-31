using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX

include(joinpath(@__DIR__, "..", "examples", "emit_samplers.jl"))

ReactiveKernelMethods.@kernel selected_record(low, high, seen) = begin
    take!(pair) = begin
        seen = pair.low
    end
    go!() = begin
        # A tuple in the state equations would only name a group of fields.
        # The update makes a record that the caller can request as a value.
        bounds = (; low, high)
        take!(bounds)
    end
end

@testset "a helper reads one field and the caller can still ask for the whole record" begin
    build(outputs) = compile_state_transition(selected_record, :go!, (; low=2.0, high=7.0, seen=0.0); outputs)
    field, both = build((:seen,)), build((:bounds, :seen))
    packed(t) = count(q -> startswith(String(q.name), "#record"), t.method.graph.quantities)
    @test packed(field) == 0
    @test packed(both) == 1
    @test run!(field) == (; seen=2.0)
    expected = (; bounds=(; low=2.0, high=7.0), seen=2.0)
    @test run!(both) == transition!(prepare_julia(both)) == expected
end

# The documentation displays `generated/samplers`. These checks keep those files
# equal to what the compiler emits and the recorded JAX outputs equal to a run.
@testset "documented sampler programs match the compiler" begin
    programs = sampler_programs()
    stale = stale_sampler_programs(programs)
    isempty(stale) || @info "Refresh with `julia --project=.local-env examples/emit_samplers.jl`" stale
    @test isempty(stale)
    # Check the method graph before direct JAX can omit anonymous equations.
    # A field copied by the method counts as read even when the schedule
    # proves that its cached value is never needed.
    @test isempty([p.name => p.unread for p in programs if !isempty(p.unread)])

    # A repeated computation computes a quantity where some path arrives with it
    # current. The scheduler makes one on purpose: of a pure field, after a
    # branch that stands in no loop, where another path arrives without the
    # field. That is one evaluation more at most for each later branch that
    # reads it in one arm, each time the program runs, in place of a copy of
    # all that follows the branch, and the strict check accepts it. `repeats`
    # holds the others, which the strict check reports. They come from two
    # rules of 0.1.91, and both are known defects. The Riemannian sampler has a
    # loop that no copy sets apart, so the pass with copies alone schedules
    # it, with the rule that marks a pure field for the whole method: it
    # computes `metric_jacobian` and `dH_dq`, and no path needs most of these
    # computations. NUTS, here by BlackJAX's rule, is a program of the first
    # pass. Its two come from the rule after a loop on a Boolean that may make
    # no round: each arm of `if forward` computes `velocity` once after a half
    # is built, where it is current if the half's loop ran, which it always
    # does and the scheduler cannot see. That is one product per doubling.
    # Inside a loop a repeated computation runs in every round. Whoever repairs
    # a rule lowers these numbers; a larger one is a new evaluation per round.
    by_place(found) = (in_loops=count(r -> r.in_loop, found), outside=count(r -> !r.in_loop, found))
    repeats = [program.name => by_place(program.repeats) for program in programs if !isempty(program.repeats)]
    @test repeats == ["riemannian" => (in_loops=10, outside=2), "nuts" => (in_loops=2, outside=0)]
    @test !any(r -> r.black_box, [r for program in programs for r in program.repeats])
    @test_broken all(p -> p.second.in_loops == 0, repeats)

    # 0.1.91 emits these loops with a test that computes nothing, and the JAX
    # emitter gives that form a loop that copies no shared data for each chain.
    # The scheduler moves a computation into a loop's test only where the test
    # computes something already.
    empty_tests = [program.name => count("test: (nothing)", program.program) for program in programs]
    @test filter(p -> p.second > 0, empty_tests) == ["riemannian" => 3, "nuts" => 1]
    # A black-box call in a loop's test runs once for every round and once
    # more. These are 0.1.91's numbers; a larger one is a new call per round.
    @test [program.name => program.test_calls for program in programs if program.test_calls > 0] == ["riemannian" => 4]

    agree(a, b) = isapprox(a, b; rtol=1e-9, atol=1e-12)
    results = Dict(program.name => program.result for program in programs)

    # NUTS draws its momentum from each backend's own generator. Every other
    # example receives its randomness as input, so the backends must agree.
    @testset "recorded JAX $name output equals the native transition" for name in JAX_EXAMPLES
        name == "nuts" && continue
        recorded = tracked_jax_output(name)
        @test Tuple(first.(recorded)) == keys(results[name])
        for (quantity, value) in recorded
            @test agree(getproperty(results[name], quantity), value)
        end
    end

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to rerun the JAX sampler examples"
    else
        @testset "JAX $name example reproduces its recorded output" for name in JAX_EXAMPLES
            fresh = example_output(jax_example_output(python, name))
            recorded = tracked_jax_output(name)
            @test first.(fresh) == first.(recorded)
            @test all(agree(a, b) for ((_, a), (_, b)) in zip(fresh, recorded))
        end
    end
end

# `generated/centering_kernels.py` is what `examples/emit.jl` writes. Nothing
# but `test/jax_parity.py` loads it, and that is run by hand, so this is the
# check that the stored file follows the centring kernels and the text
# ReactiveKernels emits for them.
@testset "the stored centring module matches the compiler" begin
    stored = read(joinpath(@__DIR__, "..", "generated", "centering_kernels.py"), String)
    fresh = jax_kernels(centering_primitives())
    fresh == stored || @info "Refresh with `julia --project=.local-env examples/emit.jl`"
    @test fresh == stored
end
