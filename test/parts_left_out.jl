# An update takes a list of states or `nothing`, and calls a method of each state in a branch that asks which it was
# given. Before it builds such a call, the build collects what the call can write. It leaves out the same arms there, so
# that a line which this build never comes to is no reason to refuse the method. The expected values are those of the same
# lines in plain Julia.
module TestPartsLeftOut

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

@kernel part(field) = begin
    pull!(sums; x) = begin
        sums.total += sum(x) * field
        return
    end
end
@kernel swept!(parts; x) = begin
    sums = (; total=0.0)
    for (p,) in zip(parts)
        pull!(p, sums; x)
    end
    return sums.total
end
@kernel wrong!(parts; x) = begin
    sums = (; total=0.0)
    for (p,) in zip(parts)
        pul!(p, sums; x)
    end
    return sums.total
end
@kernel group(rate) = begin
    term(x; sweeps) = begin
        if !isnothing(sweeps)
            s = swept!(sweeps; x)
            return rate * s
        end
        return rate * sum(x)
    end
    through(x; sweeps) = term(x; sweeps)
    named(x) = begin
        none = nothing
        return term(x; sweeps=none)
    end
    mistaken(x; sweeps) = begin
        if !isnothing(sweeps)
            s = wrong!(sweeps; x)
            return rate * s
        end
        return rate * sum(x)
    end
end
@kernel holder(rate, fields, out) = begin
    g = group(rate)
    parts = map(part, fields)
    literal!(; x) = begin
        out = term(g, x; sweeps=nothing)
    end
    handed!(; x) = begin
        out = through(g, x; sweeps=nothing)
    end
    own_name!(; x) = begin
        out = named(g, x)
    end
    default!(; x, sweeps=nothing) = begin
        out = term(g, x; sweeps)
    end
    given!(; x) = begin
        out = term(g, x; sweeps=parts)
    end
    mistaken!(; x) = begin
        out = mistaken(g, x; sweeps=parts)
    end
end

const INPUTS = (; rate=2.0, fields=(1.0, 10.0), out=0.0, x=[1.0, 2.0])
# 2 * 3, and 2 * (3 * 1 + 3 * 10).
const CASES = [method => (compile_state_transition(holder, method, INPUTS; outputs=(:out,)), (expected,))
    for (method, expected) in ((:literal!, 6.0), (:handed!, 6.0), (:own_name!, 6.0), (:default!, 6.0), (:given!, 66.0))]

@testset "$method" for (method, (s, (expected,))) in CASES
    @test run!(s).out == expected
    @test transition!(prepare_julia(s)).out == expected
end

@testset "JAX" begin
    Main.JAXOfCases.test_jax((string(method)[1:end-1] => case for (method, case) in CASES)...)
end

@testset "refused: a name that no state has, in an arm that is built" begin
    @test_throws "`pul!`" compile_state_transition(holder, :mistaken!, INPUTS; outputs=(:out,))
end

end
