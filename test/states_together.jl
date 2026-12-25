module TestStatesTogether

# `compile_state_transition` builds an entry among the methods of several states: the states are one scope, so a text
# that several methods use is written once, as a state of its own (`src/kernel_transition.jl`). Every case states its
# value in closed form and runs on the interpreter and as compiled Julia.
using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable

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
# `position`, `count` and `rows` are quantities of the first state, and each has the name of something that the module of
# the second has: `position` and `count` are functions of Base, and `rows` is a number here. The second state's texts
# read them and do not say that they are quantities.
const rows = 100.0
@traceable total_with(v, c) = sum(v) + c
@kernel moved(position, count, rows) = begin
    move!() = begin
        position = position .+ 1
        rows += 1
        return 1.0
    end
    move_by!(r) = begin
        r.a = 2 * r.a
        position = position .+ r.a
        return 1.0
    end
    tick!() = begin
        count += 1
        return 1.0
    end
end
@kernel totalled(x) = begin
    by_name!() = begin
        x = total_with(position, move!())
    end
    other_step!() = begin
        x = total_with(position, tick!())
    end
    in_expression!() = begin
        x = sum(position) + move!()
    end
    by_function!() = begin
        x = sum(y -> y * rows, 1:3) + move!()
    end
    named_before!() = begin
        before = position
        x = total_with(before, move!())
    end
    in_head!() = begin
        x = (y -> y * rows)(2.0) + move!()
    end
    # The step hands on a named tuple that it has just made, and the update writes a field of it.
    by_made!() = begin
        x = total_with(position, move_by!((; a=1.0)))
    end
    in_arm!() = begin
        if whole
            x = total_with(position, move!())
        else
            x = 7.0
        end
    end
end
# A second method named as one of `tally`.
@kernel other_add(amount) = begin
    add!(x) = begin
        amount -= x
    end
end

# ---- A call of a name that nothing defines ---------------------------------
# A function without `!` that a state's text defines is a name of that text alone.
@kernel ring(newest, history) = begin
    place(j) = ifelse(newest < j, newest - j + 1 + history, newest - j + 1)
    turn!(j) = begin
        at = place(j)
    end
end
# The same call in the text of another state. `at` has its layout from `ring`, so nothing asks for a hint.
@kernel reader(rank) = begin
    read!() = begin
        turn!(rank)
        at = place(rank - 1)
    end
end
# A state that holds `ring`, and hands it to its function as the first argument.
@kernel keeper(newest, history, rank) = begin
    held = ring(newest, history)
    keep!() = begin
        at = place(held, rank)
    end
end
halved(x) = x / 2
module Shelf
taken(x) = 2x
end
# The forms of a call. `halvd` is one letter from `halved`, and nothing defines `nowhere`.
@kernel asks(x, xs, y, ys) = begin
    misspelt!() = begin
        y = halvd(x)
    end
    inside!() = begin
        y = 2 * nowhere(x)
    end
    dotted!() = begin
        ys = nowhere.(xs)
    end
    condition!() = begin
        if nowhere(x) > 0
            y = x
        end
    end
    # The default of an argument is of the text of its update, and not of the one that calls it.
    rated!(; rate=nowhere(x)) = begin
        y = rate
    end
    leaves_out!() = begin
        rated!()
    end
    # The name is an argument, and the call gives a value for it.
    applied!(g) = begin
        y = g(x)
    end
    hands_a_value!() = begin
        applied!(x)
    end
    shelved!() = begin
        y = Shelf.takn(x)
    end
end
@kernel asks_in_equation(x) = begin
    y = nowhere(x) + 1
    read_it!() = begin
        z = y
    end
end
# An equation that calls a function of the state's own text, which only the statements of its updates call.
@kernel own_in_equation(x) = begin
    raised(v) = v + 1
    y = raised(x)
    read_it!() = begin
        z = y
    end
end
# An equation that the method does not read is built with the state all the same.
@kernel unread_equation(x) = begin
    y = nowhere(x) + 1
    go!() = begin
        z = 2x
    end
end
# What must keep building. A function that the module defines below the text and above the build.
@kernel forward(x) = begin
    lift!() = begin
        y = defined_below(x) + 1
    end
end
defined_below(x) = 3x
# A call in an arm that the build cuts: with `plain` nothing asks for `never_bound`.
@kernel armed(x) = begin
    go!() = begin
        if plain
            y = x + 1
        else
            y = never_bound(x) + 1
        end
    end
end
# A free update that assigns a name and calls the function of `bindings` with that name.
@kernel doubles_as!(state) = begin
    double = double(state.x)
    state.y = double
end
@kernel gives_double(x, y) = begin
    go!() = begin
        doubles_as!(__self__)
    end
end
# A helper of the enclosing block, which is no name of the module.
enclosed = let helper = x -> 2x
    @kernel wrapped(x) = begin
        lift!() = begin
            y = helper(x) + 1
        end
    end
    wrapped
end

both(run) = (values(run!(run)), values(transition!(prepare_julia(run))))
# The words of a refusal, or nothing where the call returns.
refused(build) = try
    build()
    nothing
catch err
    sprint(showerror, err)
end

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

@testset "another state's quantity with a function's name, before a step" begin
    inputs = (; position=[1.0, 2.0], count=1.0, rows=2.0, x=0.0)
    built(update; more...) = compile_state_transition((moved, totalled), update, inputs; outputs=(:x, :position), more...)
    # Julia reads each before the step: 3 + 1, where the step leaves `position` alone, in an expression, and by a name of
    # its own, and 2 (1 + 2 + 3) + 1 in a function.
    for (update, expected) in (:other_step! => (4.0, [1.0, 2.0]), :in_expression! => (4.0, [2.0, 3.0]),
            :by_function! => (13.0, [2.0, 3.0]), :named_before! => (4.0, [2.0, 3.0]))
        for result in both(built(update))
            @test result == expected
        end
    end
    # Read after the step, each of the first two would be 6 for 4. The head of a call would read the module's `rows`.
    for (update, name, instead) in ((:by_name!, "position", "`before = position`"), (:by_made!, "position", "`before = position`"),
            (:in_head!, "rows", "takes `rows` as an argument"))
        text = something(refused(() -> built(update)), "")
        @test occursin("`$name` is read before a later step of the same statement", text)
        @test occursin(instead, text)
    end
    # The arm that is not built asks nothing.
    @test both(built(:in_arm!; constants=(; whole=false))) == ((7.0, [1.0, 2.0]), (7.0, [1.0, 2.0]))
    @test_throws "`position` is read before a later step" built(:in_arm!; constants=(; whole=true))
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

@testset "a called name that nothing defines is refused where the method is built" begin
    first_line(text) = first(split(text, '\n'))
    said(update, name, statement) = "ArgumentError: `$update` calls `$name` in `$statement`, and nothing in its reach defines `$name`"

    @testset "the helper of another state's text" begin
        # `place` is a function of `ring` alone. Before this refusal the method was built, and its first run
        # threw `UndefVarError`.
        text = refused(() -> compile_state_transition((ring, reader), :read!, (; newest=2, history=5, rank=3);
            outputs=(:at,)))
        @test !isnothing(text)
        text = something(text, "")
        @test first_line(text) == said("read!", "place", "at = place(rank - 1)")
        @test occursin("states_together.jl:", text)
        @test occursin("`place` is a function of the state `ring`. A function without `!` that a state's text " *
            "defines is a name of that text alone.", text)
    end

    @testset "a function of a state that the method holds, called with that state" begin
        text = something(refused(() -> compile_state_transition(keeper, :keep!, (; newest=2, history=5, rank=3);
            outputs=(:at,))), "")
        @test first_line(text) == said("keep!", "place", "at = place(held, rank)")
        @test occursin("`place` is a function of the state `held`, and the call hands it that state as its first " *
            "argument. A call of a function without `!` of a state that a method holds is not built in this version. " *
            "Until it is, make it a function of the module that takes the values it reads, as in " *
            "`place(held.newest, held.history, rank)`, and call that from both.", text)
    end

    inputs = (; x=1.0, xs=[1.0, 2.0], y=0.0, ys=[0.0, 0.0])
    asked(update, outputs=(:y,)) = something(refused(() -> compile_state_transition(asks, update, inputs; outputs)), "")
    @testset "a misspelt name, with the nearest" begin
        text = asked(:misspelt!)
        @test first_line(text) == said("misspelt!", "halvd", "y = halvd(x)")
        # The place and the nearest name stand below the first line.
        @test occursin("\n", text) && occursin("The nearest name in reach is `halved`.", text)
        @test occursin("give one as `bindings=(; halvd=...)`", text)
    end
    @testset "inside an expression" begin
        text = asked(:inside!)
        @test first_line(text) == said("inside!", "nowhere", "y = 2 * nowhere(x)")
        @test !occursin("The nearest name in reach", text)
    end
    @testset "a dotted call" begin
        @test first_line(asked(:dotted!, (:ys,))) == said("dotted!", "nowhere", "ys = nowhere.(xs)")
    end
    @testset "in the condition of a branch" begin
        # The condition has a name of the build's making, so the statement is said without a left side.
        text = first_line(asked(:condition!))
        @test startswith(text, "ArgumentError: `condition!` calls `nowhere` in `")
        @test endswith(text, ", and nothing in its reach defines `nowhere`")
    end
    @testset "the default of an argument" begin
        @test first_line(asked(:leaves_out!)) == said("rated!", "nowhere", "rate = nowhere(x)")
    end
    @testset "an argument that was given a value" begin
        text = asked(:hands_a_value!)
        @test first_line(text) == said("applied!", "g", "y = g(x)")
        @test occursin("`g` is an argument of `applied!`, and what the call gave it is no function of `bindings`.", text)
    end
    @testset "a name of a module" begin
        text = asked(:shelved!)
        @test first_line(text) == said("shelved!", "Shelf.takn", "y = Shelf.takn(x)")
        @test occursin("Define `takn` in `", text) && occursin("The nearest name in reach is `taken`.", text)
    end
    @testset "among the equations of a state" begin
        text = something(refused(() -> compile_state_transition(asks_in_equation, :read_it!, (; x=1.0); outputs=(:z,))), "")
        @test first_line(text) == "ArgumentError: an equation calls `nowhere` in `y = nowhere(x) + 1`, " *
            "and nothing in its reach defines `nowhere`"
        text = something(refused(() -> compile_state_transition(own_in_equation, :read_it!, (; x=1.0); outputs=(:z,))), "")
        @test first_line(text) == "ArgumentError: an equation calls `raised` in `y = raised(x)`, " *
            "and nothing in its reach defines `raised`"
        @test occursin("`raised` is a function of the state `own_in_equation`. The statements of that state's updates " *
            "call it, and an equation or an anonymous function does not.", text)
        # The method does not read `y`, and the hint gives its layout, so nothing else refuses it.
        text = something(refused(() -> compile_state_transition(unread_equation, :go!, (; x=1.0); hints=(; y=0.0),
            outputs=(:z,))), "")
        @test startswith(text, "ArgumentError: an equation calls `nowhere` in `y = nowhere(x) + 1`")
    end
end

@testset "a name that is defined when the method is built is not refused" begin
    @testset "a function defined below the text and above the build" begin
        run = compile_state_transition(forward, :lift!, (; x=2.0); outputs=(:y,))
        @test both(run) == ((7.0,), (7.0,))
    end
    @testset "a call in an arm that the build cuts" begin
        run = compile_state_transition(armed, :go!, (; x=1.0); constants=(; plain=true), outputs=(:y,))
        @test both(run) == ((2.0,), (2.0,))
        # The arm that is built is asked.
        text = something(refused(() -> compile_state_transition(armed, :go!, (; x=1.0); constants=(; plain=false),
            outputs=(:y,))), "")
        @test startswith(text, "ArgumentError: `go!` calls `never_bound` in `y = never_bound(x) + 1`")
    end
    @testset "a function of `bindings` under a name that the update assigns" begin
        run = compile_state_transition(gives_double, :go!, (; x=1.5, y=0.0); bindings=(; double=v -> 2v),
            hints=(; double=0.0), outputs=(:y,))
        @test both(run) == ((3.0,), (3.0,))
    end
    @testset "a helper of the enclosing block" begin
        # No rule gives the result of a function that the module does not have its layout, so the hint does.
        run = compile_state_transition(enclosed, :lift!, (; x=2.0); hints=(; y=0.0), outputs=(:y,))
        @test both(run) == ((5.0,), (5.0,))
    end
end

end
