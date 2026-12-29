using Test, ReactiveKernelMethods

# A state and one that it holds can each have a method `peek`. The first argument says which of them a call runs. Here the
# state's own changes nothing and the held state's draws. The order of the statements is that for the state's own, so a
# line in which something before `peek(gate)` would see the draw is refused where the method is built.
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
# The same names, and a method that draws nothing.
@kernel looking(rng) = begin
    peek() = begin
        4.0
    end
end
for (name, held) in ((:holder, :peeking), (:quiet_holder, :looking))
    @eval @kernel $name(rng, other, n, w, x) = begin
        gate = $held(rng)
        peek(p) = begin
            2.0
        end
        look(p) = begin
            2.0
        end
        # A method of this state that reaches the held state's.
        behind() = begin
            peek(gate)
        end
        same(p) = begin
            p
        end
        own() = begin
            rng
        end
        take!(r, c) = begin
            x = r.counter + c
        end
        # The draw by itself, and with something before it that the draw does not reach.
        alone!() = begin
            x = peek(gate)
        end
        beside_a_number!() = begin
            x = total(n, peek(gate))
        end
        beside_a_sum!() = begin
            x = total(sum(w) + n, peek(gate))
        end
        beside_another!() = begin
            x = total(counter_of(other), peek(gate))
        end
        beside_a_let!() = begin
            x = let a = 2.0
                a * peek(gate)
            end
        end
        after_it!() = begin
            x = total(peek(gate), counter_of(rng))
        end
        in_two_statements!() = begin
            before = 0
            before = counter_of(rng)
            x = total(before, peek(gate))
        end
        # What a call computes from the stream is that of before the draw.
        computed_before!() = begin
            x = total(counter_of(rng), peek(gate))
        end
        by_field!() = begin
            x = total(rng.counter + 1, peek(gate))
        end
        by_name!() = begin
            x = total(rng.counter, peek(gate))
        end
        # The build takes the arm that does not read the stream.
        beside_a_choice!() = begin
            x = total(isnothing(n) ? counter_of(rng) : 2.0 * n, peek(gate))
        end
        in_a_choice!() = begin
            x = total(isnothing(n) ? 2.0 * n : rng.counter + 1, peek(gate))
        end
        in_a_sum!() = begin
            x = counter_of(rng) + 2.0 * peek(gate)
        end
        through_a_method!() = begin
            x = total(counter_of(rng), behind())
        end
        pair() = begin
            return rng.counter + 1, peek(gate)
        end
        in_a_return!() = begin
            a, b = pair()
            x = a + b
        end
        # What a method hands on is the stream itself, which the draw moves.
        handed_on!() = begin
            x = counted(same(rng), peek(gate))
        end
        given_by_name!() = begin
            x = counted(own(), peek(gate))
        end
        given_to_an_update!() = begin
            take!(same(rng), peek(gate))
        end
        # The held state comes as an argument.
        through!(g) = begin
            x = total(counter_of(rng), peek(g))
        end
        through_argument!() = begin
            through!(gate)
        end
        in_a_let!() = begin
            x = let a = 2.0
                a * counter_of(rng) + peek(gate)
            end
        end
        # Julia draws each time that the function is called, and only where the comparison before it holds.
        in_a_function!() = begin
            x = begin
                scaled(a) = a * peek(gate)
                scaled(n) + scaled(2.0)
            end
        end
        in_a_chain!() = begin
            x = (n < 0.0 < peek(gate)) + n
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
# The build chooses which of two states the equation makes, or whether it makes one.
for (name, made) in ((:holds_one_of_two, :(isnothing(other) ? looking(rng) : peeking(rng))),
        (:holds_the_other, :(isnothing(other) ? begin peeking(rng) end : looking(rng))),
        (:can_hold_one, :(isnothing(other) ? nothing : peeking(rng))))
    @eval @kernel $name(rng, other, x) = begin
        gate = $made
        peek(p) = begin
            2.0
        end
        computed_before!() = begin
            x = total(counter_of(rng), peek(gate))
        end
    end
end
end

@testset "a held state's method that draws, under the name of the state's own" begin
    H = HeldMethodNames
    built(state, update) = compile_state_transition(state, update,
        (; rng=random_stream(3, 2), other=random_stream(5, 6), n=1.0, w=[1.0, 2.0], x=0.0); outputs=(:x,))
    both_values(state, update) = begin
        method = built(state, update)
        only(values(run!(method))), only(values(transition!(prepare_julia(method))))
    end
    draw = first(both_values(H.holder, :alone!))
    @test 0.0 <= draw < 1.0
    @testset "$update" for (update, value) in (
            (:alone!, draw), (:beside_a_number!, 1 + draw), (:beside_a_sum!, 4 + draw), (:beside_another!, 6 + draw),
            (:beside_a_let!, 2 * draw), (:beside_a_choice!, 2 + draw), (:after_it!, draw + 3), (:in_two_statements!, 2 + draw),
            (:of_a_number!, 4.0), (:of_its_own!, 4.0))
        @test all(isapprox(value), both_values(H.holder, update))
    end
    words(update) = try
        built(H.holder, update)
        "built"
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    @testset "$update is refused where the method is built" for (update, called, name) in (
            (:computed_before!, "peek", "rng"), (:by_field!, "peek", "rng.counter"), (:in_a_sum!, "peek", "rng"),
            (:through_a_method!, "behind", "rng"), (:in_a_return!, "peek", "rng.counter"), (:through_argument!, "peek", "rng"),
            (:in_a_let!, "peek", "rng"), (:in_a_choice!, "peek", "rng.counter"))
        @test occursin("`$called(...)` runs a method of a state that this one holds, which draws or writes. `$name` can be " *
            "read before it in the same expression", words(update))
    end
    @test occursin("`rng.counter` is read before the later step `peek(...)` of the same statement", words(:by_name!))
    @test occursin("`same(rng)` is computed before the later step `peek(...)` of the same statement",
        words(:given_to_an_update!))
    # Here the method uses the stream under its second name, and that is said first.
    @testset "$update is refused where the method is built" for (update, call) in (
            (:handed_on!, "same(rng)"), (:given_by_name!, "own()"))
        @test occursin("`$update` gives the stream `rng` a second name, the value of `$call` in `$update`, and the method " *
            "draws from `rng`", words(update))
    end
    @testset "$update is refused where the method is built" for update in (:in_a_function!, :in_a_chain!)
        @test occursin("`peek(...)` runs a method of a state that this one holds, which draws or writes. It stands in a loop, " *
            "a function or a chained comparison", words(update))
    end
    # The same lines, where the held state's method changes nothing.
    @testset "$update with a held method that draws nothing" for (update, value) in (
            (:alone!, 4.0), (:beside_a_sum!, 8.0), (:computed_before!, 6.0), (:by_field!, 7.0), (:by_name!, 6.0),
            (:in_a_sum!, 10.0), (:through_a_method!, 6.0), (:in_a_return!, 7.0), (:handed_on!, 6.0), (:given_by_name!, 6.0),
            (:given_to_an_update!, 6.0), (:through_argument!, 6.0), (:in_a_let!, 8.0), (:in_a_choice!, 7.0),
            (:in_a_function!, 12.0))
        @test both_values(H.quiet_holder, update) == (value, value)
    end
    # `:refused` where the state that the build takes has the method that draws.
    @testset "$name with other=$other" for (name, other, value) in (
            (:holds_one_of_two, nothing, 6.0), (:holds_one_of_two, 1.0, :refused), (:holds_the_other, nothing, :refused),
            (:holds_the_other, 1.0, 6.0), (:can_hold_one, nothing, 4.0), (:can_hold_one, 1.0, :refused))
        chosen() = compile_state_transition(getfield(H, name), :computed_before!,
            (; rng=random_stream(3, 2), other, x=0.0); outputs=(:x,))
        if value === :refused
            @test_throws "`peek(...)` runs a method of a state that this one holds, which draws or writes. `rng` " chosen()
        else
            @test only(values(run!(chosen()))) == value
            @test only(values(transition!(prepare_julia(chosen())))) == value
        end
    end
end
