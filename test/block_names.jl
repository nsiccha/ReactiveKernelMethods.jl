using Test, ReactiveKernelMethods

# A text can stand in a block, as in `let` or in a function that returns it. A name that the block binds goes before one of
# the module, as in Julia. Every text below stands in three places: in a block that binds nothing of its own, in one that
# binds the names again, and in a function that takes the update as its argument. The definitions of the module give other
# values than those of the block, so that a value says which of the two was called.
module BlockNames
using ReactiveKernelMethods: @kernel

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
    (; calls, reads, maps, holds_phase, holds_state, gives_function, shapes)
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
    both_values(state, update, inputs) = begin
        method = compile_state_transition(state, update, inputs; outputs=(:x,))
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
end
