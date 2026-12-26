using Test, ReactiveKernelMethods

# A state and one that it holds can each have a method `peek`. The first argument says which of them a call runs. Here the
# state's own changes nothing and the held state's draws, so `peek(gate)` is a step for what stands before it in the line.
module HeldMethodNames
using ReactiveKernelMethods: @kernel

counter_of(r) = r.counter
total(a, b) = a + b
counted(r, c) = r.counter + c

@kernel peeking(rng) = begin
    peek() = begin
        rand(rng)
    end
end
@kernel holder(rng, n, x) = begin
    gate = peeking(rng)
    peek(p) = begin
        2.0
    end
    look(p) = begin
        2.0
    end
    same(p) = begin
        p
    end
    own() = begin
        rng
    end
    # The draw by itself.
    draws!() = begin
        x = peek(gate)
    end
    # What a call computes from the stream is that of before the draw.
    computed_before!() = begin
        x = total(counter_of(rng), peek(gate))
    end
    # What a method hands on is the stream itself, which the draw moves.
    handed_on!() = begin
        x = counted(same(rng), peek(gate))
    end
    given_by_name!() = begin
        x = counted(own(), peek(gate))
    end
    # The held state comes as an argument.
    through!(g) = begin
        x = total(counter_of(rng), peek(g))
    end
    through_argument!() = begin
        through!(gate)
    end
    # No held state is given, or the held state has no such method: the state's own runs, and nothing is drawn.
    of_a_number!() = begin
        x = total(counter_of(rng), peek(n))
    end
    of_its_own!() = begin
        x = total(counter_of(rng), look(gate))
    end
end
end

@testset "a held state's method that draws is a step under the name of the state's own" begin
    both_values(update) = begin
        inputs = (; rng=random_stream(3, 2), n=1.0, x=0.0)
        method = compile_state_transition(HeldMethodNames.holder, update, inputs; outputs=(:x,))
        only(values(run!(method))), only(values(transition!(prepare_julia(method))))
    end
    draw = first(both_values(:draws!))
    @test draw != 2.0
    @testset "$update" for (update, value) in (
            (:draws!, draw), (:computed_before!, 2 + draw), (:handed_on!, 3 + draw), (:given_by_name!, 3 + draw),
            (:through_argument!, 2 + draw), (:of_a_number!, 4.0), (:of_its_own!, 4.0))
        @test both_values(update) == (value, value)
    end
end
