module TestStatesTogether

# `compile_state_transition` builds an entry among the methods of several states: the states are one scope, so a text
# that several methods use is written once, as a state of its own (`src/kernel_transition.jl`). Every case states its
# value in closed form and runs on the interpreter and as compiled Julia.
using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

# A running mean, written once.
@kernel tally(amount, seen) = begin
    mean = amount / seen
    add!(x) = begin
        amount += x
        seen += 1
    end
end
# Two entries that use it. Each calls its method, writes its fields and reads its equation.
@kernel doubled(xs) = begin
    add_doubled!() = begin
        for i in eachindex(xs)
            add!(2 * xs[i])
        end
        centre = mean
    end
end
@kernel restarted(xs, start) = begin
    add_from_start!() = begin
        amount = start
        seen = 1
        for i in eachindex(xs)
            add!(xs[i])
        end
        centre = mean
    end
end
# A bank that one state declares and fills, and another reads.
@kernel filled(a, n) = begin
    store!() = begin
        kept = Vector{typeof(a)}(undef, n)
        for i in 1:n
            kept[i] = i * a
        end
    end
end
@kernel read_back(n) = begin
    weigh!() = begin
        store!()
        weighed = zero(a)
        for i in 1:n
            entry = kept[n + 1 - i]
            weighed += entry / i
        end
    end
end
# A second method named as one of `tally`.
@kernel other_add(amount) = begin
    add!(x) = begin
        amount -= x
    end
end

both(run) = (values(run!(run)), values(transition!(prepare_julia(run))))

@testset "an entry of one state calls the method of another and reads its fields" begin
    xs = [1.0, 2.0, 4.0]
    inputs = (; amount=3.0, seen=1, xs)
    # (3 + 2 (1 + 2 + 4)) / 4
    for states in ((tally, doubled), (doubled, tally))
        run = compile_state_transition(states, :add_doubled!, inputs; outputs=(:centre, :amount, :seen))
        for result in both(run)
            @test result == (4.25, 17.0, 4)
        end
        @test check_program(run) === run
    end
    # The same state under a second entry: (10 + 1 + 2 + 4) / 4, whatever `amount` and `seen` were.
    run = compile_state_transition((tally, restarted), :add_from_start!, (; inputs..., start=10.0);
        outputs=(:centre, :seen))
    for result in both(run)
        @test result == (4.25, 4)
    end
end

@testset "a bank that one state declares is the other's too" begin
    # kept[i] = i a, read from the last entry: a (3 / 1 + 2 / 2 + 1 / 3)
    run = compile_state_transition((filled, read_back), :weigh!, (; a=0.5, n=3); outputs=(:weighed,))
    for result in both(run)
        @test only(result) ≈ 0.5 * (3 + 1 + 1 / 3)
    end
end

@testset "one state alone is the call it was" begin
    inputs = (; amount=3.0, seen=1, x=5.0)
    alone = compile_state_transition(tally, :add!, inputs; outputs=(:mean, :seen))
    as_tuple = compile_state_transition((tally,), :add!, inputs; outputs=(:mean, :seen))
    @test both(alone) == both(as_tuple) == ((4.0, 2), (4.0, 2))
end

@testset "what a tuple of states refuses" begin
    inputs = (; amount=3.0, seen=1, xs=[1.0])
    # Every state needs its inputs.
    @test_throws "missing state input start" compile_state_transition((tally, restarted), :add_from_start!, inputs;
        outputs=(:centre,))
    @test_throws "missing state input seen" compile_state_transition((doubled, tally), :add_doubled!,
        (; amount=3.0, xs=[1.0]); outputs=(:centre,))
    @test_throws "duplicate reactive methods (:add!,)" compile_state_transition((tally, other_add), :add!,
        (; inputs..., x=1.0); outputs=(:amount,))
    @test_throws "unknown reactive method add_doubled!" compile_state_transition((tally, restarted), :add_doubled!,
        (; inputs..., start=1.0); outputs=(:centre,))
end

end
