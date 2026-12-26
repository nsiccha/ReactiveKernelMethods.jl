using Test, ReactiveKernelMethods

# A text can stand in a block, as in `let` or in a function that returns it. A name that the block binds goes before one of
# the module, as in Julia. Every text below stands in three places: in a block that binds nothing of its own, in one that
# binds the names again, and in a function that takes the update as its argument. The definitions of the module give other
# values than those of the block, so that a value says which of the two was called.
module BlockNames
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable

@kernel shift!(p) = begin
    p.x += 1.0
end
@kernel moments(v) = begin
    mean = sum(v) / length(v)
    top = maximum(v)
end
@kernel mean_of(v) = begin
    value = sum(v) / length(v)
end
@kernel part(w) = begin
    amount = sum(w)
end
@kernel counter(w) = begin
    amount = sum(w)
    bump!() = begin
        w = w .+ 1.0
    end
end
@kernel phase(f, x) = begin
    amount = f(x)
end
scaled(x) = 2x
widen(x) = x
# `doubled` and `made!` give a new array, and `itself` gives what it is given. In the block it is the other way round.
@kernel doubled(v) = begin
    out = 2 .* v
end
@kernel itself(v) = begin
    out = v
end
@kernel made!(v) = begin
    out = 2 .* v
    return out
end
@traceable total_with(v, c) = sum(v) + c

# The definitions that a block has under the same names.
const DEFINITIONS = quote
    @kernel shift!(p) = begin
        p.x += 10.0
    end
    @kernel moments(v) = begin
        mean = 10 * sum(v) / length(v)
        top = 10 * maximum(v)
    end
    @kernel mean_of(v) = begin
        value = 10 * sum(v) / length(v)
    end
    @kernel part(w) = begin
        amount = 10 * sum(w)
    end
    @kernel counter(w) = begin
        amount = sum(w)
        bump!() = begin
            w = w .+ 10.0
        end
    end
    scaled(x) = 10x
    widen(x) = [x, 2x]
    @kernel doubled(v) = begin
        out = v
    end
    @kernel itself(v) = begin
        out = 2 .* v
    end
    @kernel made!(v) = begin
        return v
    end
    # Under the names of three functions of Julia.
    @kernel vec(v) = begin
        out = 2 .* v
    end
    @kernel copy(v) = begin
        out = 2 .* v
    end
    @kernel cumsum(v) = begin
        out = v
    end
end
const TEXTS = quote
    # An update that is called, and one that is handed to another update.
    @kernel calls(x) = begin
        go!() = begin
            shift!(__self__)
        end
        apply!(f!) = begin
            f!(__self__)
        end
        hand_on!() = begin
            apply!(shift!)
        end
    end
    # A kernel with several results, and one with a single result.
    @kernel reads(w, x) = begin
        several!() = begin
            r = moments(w)
            x = r.mean + r.top
        end
        by_name!() = begin
            (; top) = moments(w)
            x = top
        end
        single!() = begin
            x = mean_of(w)
        end
    end
    # A kernel in the cell of a comprehension.
    @kernel maps(X, x) = begin
        go!() = begin
            terms = [moments(X[:, j]) for j in axes(X, 2)]
            means = [t.mean for t in terms]
            x = sum(means)
        end
    end
    # A phase point and a state that an equation holds, and a phase point that is given a function.
    @kernel holds_phase(w, x) = begin
        inner = part(w)
        go!() = begin
            x = inner.amount
        end
    end
    @kernel holds_state(w, x) = begin
        inner = counter(w)
        go!() = begin
            bump!(inner)
            x = inner.amount
        end
    end
    @kernel gives_function(u, x) = begin
        inner = phase(scaled, u)
        go!() = begin
            x = inner.amount
        end
    end
    # A function whose result has another shape in the block.
    @kernel shapes(u, x) = begin
        go!() = begin
            y = widen(u)
            x = sum(y)
        end
    end
    # A call before a later step of its statement, which writes into the array that the call is given. Whether the call stands
    # before the step or after it is decided by what its function returns.
    @kernel through!(v) = begin
        out = doubled(v)
        return out
    end
    @kernel orders(w, x) = begin
        poke!() = begin
            w[1] = 5.0
            return 1.0
        end
        doubled_before!() = begin
            x = total_with(doubled(w), poke!())
        end
        itself_before!() = begin
            x = total_with(itself(w), poke!())
        end
        made_before!() = begin
            x = total_with(made!(w), poke!())
        end
        through_before!() = begin
            x = total_with(through!(w), poke!())
        end
        view_before!() = begin
            x = total_with(vec(w), poke!())
        end
        copy_before!() = begin
            x = total_with(copy(w), poke!())
        end
        sums_before!() = begin
            x = total_with(cumsum(w), poke!())
        end
    end
    (; calls, reads, maps, holds_phase, holds_state, gives_function, shapes, orders)
end
@eval const of_module = let
    $(TEXTS.args...)
end
@eval const of_block = let
    $(DEFINITIONS.args...)
    $(TEXTS.args...)
end
# The block gives the names their values below the texts. The update is called when the method is built, and by then the
# block has ended.
@eval const of_block_below = let
    texts = begin
        $(TEXTS.args...)
    end
    $(DEFINITIONS.args...)
    texts
end
# The update is an argument of the function around the text.
function given_update(shift!)
    @kernel calls(x) = begin
        go!() = begin
            shift!(__self__)
        end
    end
    calls
end
@kernel shift_by_hundred!(p) = begin
    p.x += 100.0
end
# The block has a function where the module has a phase point, and a phase point where the module has a function.
const other_kinds = let
    part(w) = (; amount=10 * sum(w))
    @kernel function_there(w, x) = begin
        inner = part(w)
        go!() = begin
            x = inner.amount
        end
    end
    @kernel scaled(w) = begin
        amount = 10 * sum(w)
    end
    @kernel phase_there(w, x) = begin
        inner = scaled(w)
        go!() = begin
            x = inner.amount
        end
    end
    (; function_there, phase_there)
end
# A name that the module does not have.
const only_there = let
    @kernel shift_there!(p) = begin
        p.x += 10.0
    end
    @kernel calls(x) = begin
        go!() = begin
            shift_there!(__self__)
        end
    end
    calls
end
end

@testset "a name that the block around a text binds goes before one of the module" begin
    B = BlockNames
    both_values(state, update, inputs; more...) = begin
        method = compile_state_transition(state, update, inputs; outputs=(:x,), more...)
        only(values(run!(method))), only(values(transition!(prepare_julia(method))))
    end
    w, X = [1.0, 3.0], [1.0 2.0; 3.0 4.0]
    @testset "$name $update" for (name, update, inputs, there, here) in (
            (:calls, :go!, (; x=1.0), 2.0, 11.0),
            (:calls, :hand_on!, (; x=1.0), 2.0, 11.0),
            (:reads, :several!, (; w, x=0.0), 5.0, 50.0),
            (:reads, :by_name!, (; w, x=0.0), 3.0, 30.0),
            (:reads, :single!, (; w, x=0.0), 2.0, 20.0),
            (:maps, :go!, (; X, x=0.0), 5.0, 50.0),
            (:holds_phase, :go!, (; w, x=0.0), 4.0, 40.0),
            (:holds_state, :go!, (; w, x=0.0), 6.0, 24.0),
            (:gives_function, :go!, (; u=2.0, x=0.0), 4.0, 20.0),
            (:shapes, :go!, (; u=2.0, x=0.0), 2.0, 6.0))
        @test both_values(getfield(B.of_module, name), update, deepcopy(inputs)) == (there, there)
        @test both_values(getfield(B.of_block, name), update, deepcopy(inputs)) == (here, here)
        @test both_values(getfield(B.of_block_below, name), update, deepcopy(inputs)) == (here, here)
    end
    @test both_values(B.given_update(B.shift_by_hundred!), :go!, (; x=1.0)) == (101.0, 101.0)
    @test both_values(B.given_update(B.shift!), :go!, (; x=1.0)) == (2.0, 2.0)
    @test both_values(B.only_there, :go!, (; x=1.0)) == (11.0, 11.0)
    @test both_values(B.other_kinds.phase_there, :go!, (; w, x=0.0)) == (40.0, 40.0)
    @test_throws "`part` is a state or a kernel of the module, and the block around this text gives the name another value" (
        both_values(B.other_kinds.function_there, :go!, (; w, x=0.0)))

    before_poke(state, update; more...) = both_values(state, update, (; w=[1.0, 2.0], x=0.0); more...)
    itself(call) = "`$call` is computed before the later step `poke!(...)` of the same statement, which can write into `w`, " *
        "and what `$call` gives can be the value of `w` itself"
    placed(f) = "The two are ordered for the `$f` of Julia, and here the name has another function"
    # `there` and `here` are the value, or the words of the refusal.
    @testset "orders $update" for (update, there, here) in (
            (:doubled_before!, 7.0, itself("doubled(w)")),
            (:itself_before!, itself("itself(w)"), 7.0),
            (:made_before!, 7.0, itself("made!(w)")),
            (:through_before!, 7.0, itself("through!(w)")),
            (:view_before!, 8.0, placed("vec")),
            (:copy_before!, 4.0, placed("copy")),
            (:sums_before!, 5.0, itself("cumsum(w)")))
        for (states, expected) in ((B.of_module, there), (B.of_block, here), (B.of_block_below, here))
            if expected isa String
                @test_throws expected before_poke(states.orders, update)
            else
                @test before_poke(states.orders, update) == (expected, expected)
            end
        end
    end
    # A function of `bindings` with the name of one of Julia's.
    @test_throws placed("vec") before_poke(B.of_module.orders, :view_before!; bindings=(; vec=B.doubled))
    @test_throws placed("copy") before_poke(B.of_module.orders, :copy_before!; bindings=(; copy=B.doubled))
end
