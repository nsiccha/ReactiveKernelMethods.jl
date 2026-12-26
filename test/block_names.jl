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
    @kernel minimum(v) = begin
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
        in_a_product!() = begin
            x = 2 * mean_of(w)
        end
    end
    @kernel reads_in_an_equation(w, x) = begin
        twice = 2 * mean_of(w)
        go!() = begin
            x = 1.0 * twice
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
        least_before!() = begin
            x = total_with(minimum(w), poke!())
        end
    end
    (; calls, reads, reads_in_an_equation, maps, holds_phase, holds_state, gives_function, shapes, orders)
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
# Lines with a call that the package reads itself as one of Julia's functions, by the name of the function: what it is given
# in `bindings`, in a block or in the module is another one. Each stands in an update, and those that a state can have as an
# equation stand in one too. `w` is `[1.0, 2.0]`, `n` is `2.0` and `part` is `nothing`.
const READ_AS_JULIAS = (
    vec=(:(y = vec(w)), 3.0), copy=(:(y = copy(w)), 3.0), deepcopy=(:(y = deepcopy(w)), 3.0),
    identity=(:(y = identity(w)), 3.0),
    isnothing=(:(y = isnothing(part) ? 2 .* w : w), 6.0), length=(:(y = length(w) > 1 ? 2 .* w : w), 6.0),
    size=(:(y = size(w, 1) == 2 ? 2 .* w : w), 6.0))
const READ_IN_AN_UPDATE = (
    copy_in_a_field=(:copy, :(r = (; a=copy(w)); y = r.a), 3.0),
    copy_over_a_tuple=(:copy, :((a, b) = map(copy, (w, v)); y = a .+ b), 3.0),
    map=(:map, :((a, b) = map(abs2, (n, 3.0)); y = [a, b]), 13.0),
    copyto=(:copyto!, :(copyto!(v, w); y = 1.0 .* v), 3.0),
    eachindex=(:eachindex, :(for i in eachindex(w); v[i] = 2 * w[i]; end; y = 1.0 .* v), 6.0),
    axes=(:axes, :(for i in axes(w, 1); v[i] = 2 * w[i]; end; y = 1.0 .* v), 6.0),
    enumerate=(:enumerate, :(for (i, a) in enumerate(w); v[i] = 2 * a; end; y = 1.0 .* v), 6.0))
# These decide what an update that is given the call can write into. The test asks for the refusal alone.
const READ_FOR_A_WRITE = (
    zip=:(y = [a * b for (a, b) in zip(w, v)]),
    pairs=:(y = [i * a for (i, a) in pairs(w)]),
    reinterpret=:(y = reinterpret(Float64, w)),
    parent=:(y = parent(w)))
for (f, (line, _)) in pairs(READ_AS_JULIAS)
    @eval @kernel $(Symbol(:update_, f))(w, v, n, part, x) = begin
        go!() = begin
            $line
            x = sum(y)
        end
    end
    @eval @kernel $(Symbol(:equation_, f))(w, v, n, part, x) = begin
        $line
        go!() = begin
            x = sum(y)
        end
    end
end
for (name, (_, lines, _)) in pairs(READ_IN_AN_UPDATE)
    @eval @kernel $(Symbol(:update_, name))(w, v, n, part, x) = begin
        go!() = begin
            $(lines.args...)
            x = sum(y)
        end
    end
end
for (f, line) in pairs(READ_FOR_A_WRITE)
    @eval @kernel $(Symbol(:update_, f))(w, v, x) = begin
        go!() = begin
            $line
            x = sum(y)
        end
    end
end
# `row` is `w` itself where `vec` is the function of Julia.
@kernel row_before(w, x) = begin
    row = vec(w)
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    go!() = begin
        x = total_with(row, poke!())
    end
end
# A module's own `copy` is the one that is called.
module OwnCopy
using ReactiveKernelMethods: @kernel
copy(v) = 2 .* v
@kernel copies(w, n, x) = begin
    held = copy(w)
    by_an_equation!() = begin
        x = sum(held)
    end
    by_an_update!() = begin
        y = copy(w)
        x = sum(y)
    end
    in_a_field!() = begin
        r = (; a=copy(n))
        x = 1.0 * r.a
    end
end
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
    # ReactiveKernels puts the equations of the module's kernel in the place of a call in a larger expression.
    hidden(f) = "`$f` is a state or a kernel of the module, and the block around this text gives the name another value"
    @testset "$name $update" for (name, update, inputs, there, here) in (
            (:calls, :go!, (; x=1.0), 2.0, 11.0),
            (:calls, :hand_on!, (; x=1.0), 2.0, 11.0),
            (:reads, :several!, (; w, x=0.0), 5.0, 50.0),
            (:reads, :by_name!, (; w, x=0.0), 3.0, 30.0),
            (:reads, :single!, (; w, x=0.0), 2.0, 20.0),
            (:reads, :in_a_product!, (; w, x=0.0), 4.0, hidden("mean_of")),
            (:reads_in_an_equation, :go!, (; w, x=0.0), 4.0, hidden("mean_of")),
            (:maps, :go!, (; X, x=0.0), 5.0, 50.0),
            (:holds_phase, :go!, (; w, x=0.0), 4.0, 40.0),
            (:holds_state, :go!, (; w, x=0.0), 6.0, 24.0),
            (:gives_function, :go!, (; u=2.0, x=0.0), 4.0, 20.0),
            (:shapes, :go!, (; u=2.0, x=0.0), 2.0, 6.0))
        @test both_values(getfield(B.of_module, name), update, deepcopy(inputs)) == (there, there)
        for states in (B.of_block, B.of_block_below)
            if here isa String
                @test_throws here both_values(getfield(states, name), update, deepcopy(inputs))
            else
                # The build does not know what the block's `widen` returns, so it is told by an example.
                hints = name === :shapes ? (; y=[0.0, 0.0]) : (;)
                @test both_values(getfield(states, name), update, deepcopy(inputs); hints) == (here, here)
            end
        end
    end
    @test both_values(B.given_update(B.shift_by_hundred!), :go!, (; x=1.0)) == (101.0, 101.0)
    @test both_values(B.given_update(B.shift!), :go!, (; x=1.0)) == (2.0, 2.0)
    @test both_values(B.only_there, :go!, (; x=1.0)) == (11.0, 11.0)
    @test both_values(B.other_kinds.phase_there, :go!, (; w, x=0.0)) == (40.0, 40.0)
    @test_throws hidden("part") both_values(B.other_kinds.function_there, :go!, (; w, x=0.0))

    before_poke(state, update; more...) = both_values(state, update, (; w=[1.0, 2.0], x=0.0); more...)
    itself(call) = "`$call` is computed before the later step `poke!(...)` of the same statement, which can write into `w`, " *
        "and what `$call` gives can be the value of `w` itself"
    read_as_julias(f, text) =
        "$text calls `$f`, and this package reads that call as one of the function that Julia has under the name"
    # `there` and `here` are the value, or the words of the refusal.
    @testset "orders $update" for (update, there, here) in (
            (:doubled_before!, 7.0, itself("doubled(w)")),
            (:itself_before!, itself("itself(w)"), 7.0),
            (:made_before!, 7.0, itself("made!(w)")),
            (:through_before!, 7.0, itself("through!(w)")),
            (:view_before!, 8.0, read_as_julias("vec", "`view_before!`")),
            (:copy_before!, 4.0, read_as_julias("copy", "`copy_before!`")),
            (:least_before!, 2.0, itself("minimum(w)")))
        for (states, expected) in ((B.of_module, there), (B.of_block, here), (B.of_block_below, here))
            if expected isa String
                @test_throws expected before_poke(states.orders, update)
            else
                @test before_poke(states.orders, update) == (expected, expected)
            end
        end
    end
    # A function of `bindings` with the name of one of Julia's, in every place where the package reads the call itself.
    @test_throws read_as_julias("vec", "`view_before!`") before_poke(B.of_module.orders, :view_before!; bindings=(; vec=B.doubled))
    @test_throws read_as_julias("copy", "`copy_before!`") before_poke(B.of_module.orders, :copy_before!; bindings=(; copy=B.doubled))
    @test before_poke(B.row_before, :go!) == (8.0, 8.0)
    @test_throws read_as_julias("vec", "the state `row_before`") before_poke(B.row_before, :go!; bindings=(; vec=B.doubled))
    inputs() = (; w=[1.0, 2.0], v=[0.0, 0.0], n=2.0, part=nothing, x=0.0)
    given(f, g) = NamedTuple{(f,)}((g,))
    # An example of what the line gives, which the build does not know for `identity(w)` and `[a, b]`.
    hints = (; y=[0.0, 0.0])
    texts = [[(Symbol(place, f), f, value) for (f, (_, value)) in pairs(B.READ_AS_JULIAS)
            for place in (:update_, :equation_)];
        [(Symbol(:update_, name), f, value) for (name, (f, _, value)) in pairs(B.READ_IN_AN_UPDATE)]]
    @testset "$name with another `$f`" for (name, f, value) in texts
        state = getfield(B, name)
        @test both_values(state, :go!, inputs(); hints) == (value, value)
        said = startswith(String(name), "equation_") ? "the state `$name`" : "`go!`"
        @test_throws read_as_julias(f, said) both_values(state, :go!, inputs(); hints, bindings=given(f, B.doubled))
    end
    @testset "another `$f`, which a write asks about" for f in keys(B.READ_FOR_A_WRITE)
        @test_throws read_as_julias(f, "`go!`") both_values(getfield(B, Symbol(:update_, f)), :go!,
            (; w=[1.0, 2.0], v=[0.0, 0.0], x=0.0); bindings=given(f, B.doubled))
    end
    @testset "a module's own `copy`, $update" for (update, hints) in (
            (:by_an_equation!, (; held=[0.0, 0.0])), (:by_an_update!, (; held=[0.0, 0.0], y=[0.0, 0.0])),
            (:in_a_field!, (; held=[0.0, 0.0])))
        @test both_values(B.OwnCopy.copies, update, (; w=[1.0, 2.0], n=3.0, x=0.0); hints) == (6.0, 6.0)
    end
    # `opts...` in an equation that calls a function, a state and a kernel of the module.
    splatted(call) = :(@kernel holder(w, opts, x) = begin
        y = $call
        go!() = begin
            x = 1.0 * y
        end
    end)
    @test macroexpand(B, splatted(:(scaled(w; opts...)))) isa Expr
    for call in (:(counter(; opts...)), :(part(opts...)))
        @test_throws "a state and a phase point are given each input by itself" macroexpand(B, splatted(call))
    end
end
