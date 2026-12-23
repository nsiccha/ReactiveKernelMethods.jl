using Test
using ReactiveKernelMethods

include(joinpath(@__DIR__, "..", "examples", "emit_samplers.jl"))

# The documentation displays `generated/samplers`. These checks keep those files
# equal to what the compiler emits and the recorded JAX outputs equal to a run.
@testset "documented sampler programs match the compiler" begin
    programs = sampler_programs()
    stale = stale_sampler_programs(programs)
    isempty(stale) || @info "Refresh with `julia --project examples/emit_samplers.jl`" stale
    @test isempty(stale)

    # Known defect: the scheduled program of the Riemannian sampler computes
    # `metric_jacobian` and `dH_dq` at twelve places where a path arrives with
    # the value already current. Eleven of them no path needs. Whoever repairs
    # the scheduler lowers the number; a larger one is a new repeated computation.
    # NUTS, here by BlackJAX's rule: after a half is built, each arm of
    # `if forward` computes `velocity` once. It is current there if the half's
    # loop ran, which it always does and the scheduler cannot see. That is one
    # product per doubling.
    repeats = [program.name => program.repeats for program in programs if program.repeats > 0]
    @test repeats == ["riemannian" => 12, "nuts" => 2]
    @test_broken isempty(repeats)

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
