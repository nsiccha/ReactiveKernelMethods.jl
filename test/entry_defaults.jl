# An argument of the method that is built, with a default, where `inputs` gives it no value. It has its default, as in a
# call that leaves it out. Each value below is that of the same lines in plain Julia, written down by hand.
module TestEntryDefaults

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

@kernel adder(a) = begin
    by_number!(; by=2.0) = begin
        a += by
    end
    by_position!(x, by=2.0) = begin
        a += x * by
    end
    by_earlier!(x; by=2x) = begin
        a += by
    end
    by_absent!(; by=nothing) = begin
        a += isnothing(by) ? 1.0 : by
    end
    # The default is the value of a field.
    by_field!(; by=a) = begin
        a += by
    end
    # Another update assigns a field of the argument's name.
    sets_by!() = begin
        by = 7.0
        a += by
    end
end

# A loop over lists that are not there stands behind the question whether they are. The entry asks it itself, or hands its
# own defaults on to the method that asks it.
@kernel guarded(w) = begin
    placed(x, shifts, scales) = begin
        out = copy(x)
        for (shift, scale) in zip(shifts, scales)
            out = out .* scale .+ shift
        end
        return out
    end
    weighted(x; shifts=nothing, scales=nothing) = begin
        made = w .* x
        isnothing(scales) || (made = placed(made, shifts, scales))
        return made
    end
    handed_on(x; shifts=nothing, scales=nothing) = begin
        total = weighted(x; shifts, scales)
        return total
    end
end

both(s; kw...) = (only(run!(s; kw...)), only(transition!(prepare_julia(s); kw...)))
build(state, method, inputs, output=:a; kw...) = compile_state_transition(state, method, inputs; outputs=(output,), kw...)

@testset "an argument with a default that is given no value" begin
    for (method, inputs, value) in ((:by_number!, (; a=1.0), 3.0), (:by_position!, (; a=1.0, x=3.0), 7.0),
            (:by_earlier!, (; a=1.0, x=3.0), 7.0), (:by_absent!, (; a=1.0), 2.0), (:by_field!, (; a=1.5), 3.0))
        @testset "$method" begin
            s = build(adder, method, inputs)
            @test both(s) == (value, value)
            @test :by ∉ keys(s.inputs)
        end
    end
    # The default follows the values of the call, not those that the method was built with.
    @test both(build(adder, :by_earlier!, (; a=1.0, x=3.0)); x=5.0) == (11.0, 11.0)
    @test both(build(adder, :by_field!, (; a=1.5)); a=4.0) == (8.0, 8.0)
end

@testset "an argument with a default that is given a value" begin
    for (method, inputs, value) in ((:by_number!, (; a=1.0, by=5.0), 6.0), (:by_position!, (; a=1.0, x=3.0, by=5.0), 16.0),
            (:by_earlier!, (; a=1.0, x=3.0, by=5.0), 6.0), (:by_absent!, (; a=1.0, by=5.0), 6.0))
        @test both(build(adder, method, inputs)) == (value, value)
    end
    @test both(build(adder, :by_absent!, (; a=1.0); constants=(; by=nothing))) == (2.0, 2.0)
end

@testset "a part of the text that the default leaves out: $method" for method in (:weighted, :handed_on)
    output, x = method === :weighted ? :made : :total, [1.0, 2.0]
    @test both(build(guarded, method, (; w=2.0, x), output)) == ([2.0, 4.0], [2.0, 4.0])
    given = (; shifts=(1.0, 0.5), scales=(3.0, 2.0))
    @test both(build(guarded, method, (; w=2.0, x, given...), output)) == ([14.5, 26.5], [14.5, 26.5])
end

end
