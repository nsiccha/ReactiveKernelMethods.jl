module DHMCReplay

using LinearAlgebra: Diagonal
using Test
using TOML

const FIXTURES = joinpath(@__DIR__, "trajectories.toml")

function inputs(row, uniforms)
    # Diagonal entries or rows of a dense inverse mass matrix.
    mass = row["inverse_mass"]
    inverse_mass = first(mass) isa Real ? Diagonal(mass) : permutedims(hcat(mass...))
    return (; position=row["position"], momentum=row["momentum"], inverse_mass,
            directions=UInt32(row["directions"]), uniforms=copy(uniforms),
            step_size=row["step_size"], max_depth=row["max_depth"], min_delta=row["min_delta"])
end

# Copy both arrays at the callback boundary so the sampler can reuse its buffers.
function recording_target()
    positions, gradients = Vector{Float64}[], Vector{Float64}[]
    function value_gradient!(g, q)
        g .= .-q
        push!(positions, copy(q))
        push!(gradients, copy(g))
        return -sum(abs2, q) / 2
    end
    return (; value_gradient!, positions, gradients)
end

function check_result(actual, trace, expected)
    @test actual.steps == expected["steps"]
    @test actual.depth == expected["depth"]
    @test actual.termination == Symbol(expected["termination"])
    @test length(trace.positions) == actual.steps + 1
    @test isequal(trace.positions, expected["positions"])
    @test isequal(trace.gradients, expected["gradients"])
    @test actual.acceptance_rate ≈ expected["acceptance_rate"] rtol=32eps(Float64)

    # Different reduction orders can round aggregate statistics differently.
    # Check element by element, including the exact support of the proposal.
    for (values, key) in ((actual.energy_errors, "energy_errors"), (actual.weights, "weights"))
        reference = expected[key]
        @test size(values) == size(reference)
        if size(values) == size(reference)
            @test all(isapprox.(values, reference; atol=8eps(Float64), rtol=32eps(Float64)))
        end
    end
    @test iszero.(actual.weights) == iszero.(expected["weights"])
end

"""
    check_replay(run; name="DynamicHMC trajectory replay")

Run an injected Float64 NUTS transition for each stored case. The adapter
`run(input, value_gradient!)` gets fresh inputs and an in-place standard normal
target. It evaluates the initial state once, then once per leapfrog step.
Return a named tuple with `steps`, `depth` (successful doublings), `termination`
(:max_depth, :turning or :divergent), `acceptance_rate`, `energy_errors`
(initial energy minus leaf energy) and `weights` (marginal proposal probabilities).
Both vectors begin with the initial state and follow evaluation order. `name` is
the name of the test set.
"""
function check_replay(run; name="DynamicHMC trajectory replay")
    fixtures = TOML.parsefile(FIXTURES)
    @testset "$name" begin
        for row in fixtures["case"]
            @testset "$(row["name"])" begin
                trace = recording_target()
                result = run(inputs(row, fixtures["uniforms"]), trace.value_gradient!)
                check_result(result, trace, row["expected"])
            end
        end
    end
end

end
