module TestSharedNames

# The build keeps `total` of a state held as `inner` under the name `inner_total`, and callers use that name in `outputs`
# and for a carried value. A text can also assign a value of its own by that name. The two were one value then, and a write
# of one changed the other without a word. The build refuses such a name. Each text below is built twice: `OWN` stands for
# a name that is spelt as a value the text holds, and then for a name that is not. The second gives the numbers of Julia.
using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

@kernel part(n) = begin
    add!() = begin
        n += 1
        total = 2 * n
    end
end
@kernel middle(n) = begin
    inner = part(n)
    go!() = begin
        add!(inner)
        kept = inner.total
    end
end
@kernel point(position) = begin
    half = sum(position) / 2
end
@kernel two(x) = begin
    slope = 2 * x
    rise = 3 * x
end
const HELD = (; part, middle, point, two)

# Each text is defined while a test set runs, so what builds and runs it is called in the newest world.
compiled(states, inputs; options...) = Base.invokelatest(compile_state_transition, states, :step!, inputs; options...)
spelt(x, name) = x === :OWN ? name : x isa Expr ? Expr(x.head, Any[spelt(a, name) for a in x.args]...) : x
# The text in a module of its own, where the states above have their names, compiled for its update `step!`.
# Further states come by keyword, under their names in the text.
function built(text::Expr, name::Symbol, inputs::NamedTuple, outputs::Tuple; constants=(;), states...)
    home = Module(:Text)
    Core.eval(home, :(using ReactiveKernelMethods: @kernel))
    foreach(((n, state),) -> Core.eval(home, :(const $n = $state)), pairs((; HELD..., states...)))
    # One definition after the other: `@kernel` looks for what it calls among those before it.
    foreach(x -> Core.eval(home, spelt(x, name)), Meta.isexpr(text, :block) ? text.args : (text,))
    given = NamedTuple{map(k -> spelt(k, name), keys(inputs))}(values(inputs))
    compiled(Base.invokelatest(getglobal, home, :t), given; outputs=map(n -> spelt(n, name), outputs), constants)
end
function results(method)
    interpreted = Base.invokelatest(run!, method)
    @test isequal(interpreted, Base.invokelatest(transition!, Base.invokelatest(prepare_julia, method)))
    interpreted
end
# With a name that is no value of what the text holds, the text gives `expected`.
gives(text, inputs, expected; name=:unrelated, states...) =
    @test Tuple(results(built(text, name, inputs, keys(expected); states...))) == Tuple(expected)
# With the name `name` it is refused in words that have both names and what to write.
refused(text, name, inputs, outputs, words...; states...) =
    @test_throws ["`$name` is also the build's name for", words...] built(text, name, inputs, outputs; states...)

const Z = (; position=[1.0, 2.0])

@testset "a name of the text that is spelt as a value of a state it holds" begin
    held = "Write `inner.total = ...` to change what `inner` holds, or give the value of the text another name"
    update = :(@kernel t(n) = begin
        inner = part(n)
        step!() = begin
            add!(inner)
            OWN = 10 * inner.total
            again = inner.total
        end
    end)
    gives(update, (; n=1), (; again=4, OWN=40))
    refused(update, :inner_total, (; n=1), (:again,), "`inner.total`", held)
    # An equation is refused before the line that holds the state and after it.
    after = :(@kernel t(n) = begin
        inner = part(n)
        OWN = 100 * n
        step!() = begin
            add!(inner)
            again = inner.total
            own = OWN
        end
    end)
    before = :(@kernel t(n) = begin
        OWN = 100 * n
        inner = part(n)
        step!() = begin
            add!(inner)
            again = inner.total
            own = OWN
        end
    end)
    for text in (after, before)
        gives(text, (; n=1), (; again=4, own=200))
        refused(text, :inner_total, (; n=1), (:again,), held)
    end
    # A name in the header is refused where an update assigns it.
    header = :(@kernel t(n, OWN) = begin
        inner = part(n)
        step!() = begin
            add!(inner)
            OWN = 10 * inner.total
            again = inner.total
        end
    end)
    gives(header, (; n=1, OWN=0), (; again=4, OWN=40))
    refused(header, :inner_total, (; n=1, OWN=0), (:again,), held)
    # The states of one call are one scope: one of them holds `inner`, and another assigns the name.
    holds = @eval @kernel holds(n) = begin
        inner = part(n)
        step!() = begin
            add!(inner)
            assign!()
            again = inner.total
        end
    end
    assigns(name) = @eval @kernel assigns() = begin
        assign!() = begin
            $name = 7
        end
    end
    @test results(compiled((holds, assigns(:unrelated)), (; n=1); outputs=(:again, :unrelated))) == (; again=4, unrelated=7)
    for states in ((holds, assigns(:inner_total)), (assigns(:inner_total), holds))
        @test_throws ["`inner_total` is also the build's name for `inner.total`", held] compiled(states, (; n=1); outputs=(:again,))
    end
    # An update can give a name `nothing`, which the build alone knows. The name is refused all the same.
    absent = :(@kernel t(n) = begin
        inner = part(n)
        step!() = begin
            OWN = nothing
            add!(inner)
            again = isnothing(OWN) ? inner.total : 0
        end
    end)
    gives(absent, (; n=1), (; again=4))
    refused(absent, :inner_total, (; n=1), (:again,), "Write `inner.total = ...` to change what `inner` holds")
end

@testset "a state that is held by a state that is held" begin
    outer = :(@kernel t(n) = begin
        outer = middle(n)
        step!() = begin
            go!(outer)
            OWN = 10 * outer.kept
            again = outer.inner.total
        end
    end)
    gives(outer, (; n=1), (; again=4, OWN=40))
    refused(outer, :outer_inner_total, (; n=1), (:again,), "Write `outer.inner.total = ...` to change what `outer` holds")
    # The text of the held state is refused as a text of its own is, with the names that it has.
    within = Expr(:block, :(@kernel between(n) = begin
        inner = part(n)
        go!() = begin
            add!(inner)
            OWN = 10 * inner.total
            kept = inner.total
        end
    end), :(@kernel t(n) = begin
        outer = between(n)
        step!() = begin
            go!(outer)
            again = outer.kept
        end
    end))
    gives(within, (; n=1), (; again=4))
    refused(within, :inner_total, (; n=1), (:again,), "Write `inner.total = ...` to change what `inner` holds")
end

# The call gives a value under the name that the inner state has in the method, and a line above that state reads its field.
# The text of `outer` has the name `inner` for the state, and the value is `outer_inner`, for the text that reads it too.
@testset "a given value with the name of a state that a held state holds" begin
    words = "`outer_inner` names two things here: a value that the method is given, of which `outer_inner.total` is read " *
        "above the line `inner = ...`, and the state that this line makes. Give one of the two another name"
    text = :(@kernel t(n, OWN) = begin
        before = 1 * OWN.total
        outer = middle(n)
        step!() = begin
            go!(outer)
            again = outer.kept
            old = before
        end
    end)
    inputs = (; n=1, OWN=(; total=50))
    gives(text, inputs, (; again=4, old=50))
    @test_throws words built(text, :outer_inner, inputs, (:again, :old))
end

@testset "a field of a named tuple, of a phase point and of a copy" begin
    dotted(path) = "Write `$path = ...` to change"
    tuple = :(@kernel t(z) = begin
        step!() = begin
            OWN = 10 .* z.position
            again = sum(z.position)
        end
    end)
    gives(tuple, (; z=Z), (; again=3.0, OWN=[10.0, 20.0], z=Z))
    refused(tuple, :z_position, (; z=Z), (:again,), dotted("z.position"))
    several = :(@kernel t(z) = begin
        step!() = begin
            before = sum(z.position)
            OWN, one = (0 .* z.position, 1.0)
            again = sum(z.position)
        end
    end)
    gives(several, (; z=Z), (; before=3.0, again=3.0, z=Z))
    refused(several, :z_position, (; z=Z), (:again,), dotted("z.position"))
    written = :(@kernel t(z) = begin
        step!() = begin
            z.position = 2 .* z.position
            OWN = 0 .* z.position
            again = sum(z.position)
        end
    end)
    gives(written, (; z=Z), (; again=6.0, z=(; position=[2.0, 4.0])))
    refused(written, :z_position, (; z=Z), (:again,), dotted("z.position"))
    # A phase point has its inputs and what its kernel computes.
    port = :(@kernel t(q) = begin
        p = point(q)
        step!() = begin
            OWN = 10 .* p.position
            again = sum(p.position)
        end
    end)
    computed = :(@kernel t(q) = begin
        p = point(q)
        step!() = begin
            OWN = 10 * p.half
            again = p.half
        end
    end)
    equation = :(@kernel t(q) = begin
        p = point(q)
        OWN = 10 .* q
        step!() = begin
            again = sum(p.position)
        end
    end)
    q = [1.0, 2.0]
    gives(port, (; q), (; again=3.0, OWN=[10.0, 20.0]))
    refused(port, :p_position, (; q), (:again,), dotted("p.position"))
    gives(computed, (; q), (; again=1.5, OWN=15.0))
    refused(computed, :p_half, (; q), (:again,), dotted("p.half"))
    gives(equation, (; q), (; again=3.0, OWN=[10.0, 20.0]))
    refused(equation, :p_position, (; q), (:again,), dotted("p.position"))
    # A copy of each.
    copied = :(@kernel t(z) = begin
        step!() = begin
            y = copy(z)
            OWN = 10 .* y.position
            again = sum(y.position)
        end
    end)
    gives(copied, (; z=Z), (; again=3.0, OWN=[10.0, 20.0], z=Z))
    refused(copied, :y_position, (; z=Z), (:again,), dotted("y.position"))
    copied_point = :(@kernel t(q) = begin
        p = point(q)
        step!() = begin
            y = copy(p)
            OWN = 10 .* y.position
            again = sum(y.position)
        end
    end)
    gives(copied_point, (; q), (; again=3.0, OWN=[10.0, 20.0]))
    refused(copied_point, :y_position, (; q), (:again,), dotted("y.position"))
    copied_state = :(@kernel t(n) = begin
        inner = part(n)
        step!() = begin
            add!(inner)
            y = copy(inner)
            OWN = 10 * y.total
            again = y.total
        end
    end)
    gives(copied_state, (; n=1), (; again=4, OWN=40))
    refused(copied_state, :y_total, (; n=1), (:again,), dotted("y.total"))
    # A value two dots deep, and one so deep that its name does not say where the dots are.
    deep = :(@kernel t(z) = begin
        step!() = begin
            y = copy(z)
            before = y.a.b.c + y.a.d
            OWN = 10 * y.a.b.c
            again = y.a.b.c + y.a.d
        end
    end)
    z = (; a=(; b=(; c=1.0), d=2.0))
    gives(deep, (; z), (; before=3.0, again=3.0, OWN=10.0))
    refused(deep, :y_a_d, (; z), (:again,), dotted("y.a.d"))
    refused(deep, :y_a_b_c, (; z), (:again,), "the `c` that `y` holds", "Give the value of the text another name")
end

@testset "what one line of an update makes" begin
    results_of = :(@kernel t(x) = begin
        step!() = begin
            r = two(x)
            OWN = 10 * r.slope
            again = r.slope
        end
    end)
    tuple = :(@kernel t(x) = begin
        step!() = begin
            r = (; slope=2 * x, rise=3 * x)
            OWN = 10 * r.slope
            again = r.slope
        end
    end)
    for text in (results_of, tuple)
        gives(text, (; x=1.0), (; again=2.0, OWN=20.0))
        refused(text, :r_slope, (; x=1.0), (:again,), "Write `r.slope = ...` to change what `r` holds")
    end
    # In an update that is written outside a state, whose names are its own.
    of_copy = Expr(:block, :(@kernel moves!(s, z) = begin
        y = copy(z)
        y.position = 3 .* y.position
        OWN = 10 .* y.position
        s.seen = sum(y.position) + 0 * sum(OWN)
    end), :(@kernel t(z) = begin
        seen = 0.0
        step!() = begin
            moves!(__self__, z)
            again = seen
        end
    end))
    gives(of_copy, (; z=Z), (; again=9.0, z=Z))
    refused(of_copy, :y_position, (; z=Z), (:again,), "Write `y.position = ...`")
    of_tuple = Expr(:block, :(@kernel moves!(s, x) = begin
        r = (; slope=2 * x, rise=3 * x)
        OWN = 10 * r.slope
        s.seen = r.slope + 0 * OWN
    end), :(@kernel t(x) = begin
        seen = 0.0
        step!() = begin
            moves!(__self__, x)
            again = seen
        end
    end))
    gives(of_tuple, (; x=1.0), (; again=2.0))
    refused(of_tuple, :r_slope, (; x=1.0), (:again,), "Write `r.slope = ...`")
    # A part of a tuple has a number and no name, so the only way out is another name.
    parts = :(@kernel t(xs, ys) = begin
        step!() = begin
            acc = 0.0
            for (x, y) in zip(xs, ys)
                acc += x * y
            end
            OWN = 100.0
            for (x, y) in zip(xs, ys)
                acc += x * y
            end
        end
    end)
    pairs = (; xs=(2.0, 3.0), ys=(10.0, 20.0))
    gives(parts, pairs, (; acc=160.0, OWN=100.0))
    refused(parts, :xs_1, pairs, (:acc,), "part 1 of `xs`", "Give the value of the text another name")
    entry = :(@kernel t(q) = begin
        step!() = begin
            e = (; a=q)
            kept = Vector{typeof(e)}(undef, 2)
            kept[1] = (; a=2 .* q)
            OWN = 10 .* q
            again = sum(kept[1].a)
        end
    end)
    gives(entry, (; q=[1.0, 2.0]), (; again=6.0, OWN=[10.0, 20.0]))
    refused(entry, :kept_a, (; q=[1.0, 2.0]), (:again,), "the `a` of the entries of `kept`")
end

@testset "names that stay as they are" begin
    # An input of the held state that its line does not give is the holder's value of that name: as an equation, and as a
    # name in the header, which an update may assign.
    equation = :(@kernel t(m) = begin
        inner_n = 5 * m
        inner = part()
        step!() = begin
            again = inner.n
        end
    end)
    @test results(built(equation, :none, (; m=1), (:again, :inner_n))) == (; again=5, inner_n=5)
    assigned = :(@kernel t(inner_n) = begin
        inner = part()
        step!() = begin
            add!(inner)
            inner_n = 10 * inner_n
            add!(inner)
            again = inner.total
        end
    end)
    @test results(built(assigned, :none, (; inner_n=1), (:again, :inner_n))) == (; again=42, inner_n=21)
    # A value of the held state is asked for, and carried, by the name.
    plain = :(@kernel t(n) = begin
        inner = part(n)
        step!() = begin
            add!(inner)
            again = inner.total
        end
    end)
    @test results(built(plain, :none, (; n=1), (:inner_total,))) == (; inner_total=4)
    carried = :(@kernel t(n, inner_total) = begin
        inner = part(n)
        step!() = begin
            before = inner.total
            add!(inner)
            again = inner.total
        end
    end)
    @test results(built(carried, :none, (; n=1, inner_total=9), (:before, :again))) == (; before=9, again=4)
    # A name of `constants` stays the text's own, and the held state keeps its value elsewhere.
    constant = :(@kernel t(n) = begin
        inner = part(n)
        step!() = begin
            add!(inner)
            again = inner.total + inner_total
        end
    end)
    @test results(built(constant, :none, (; n=1), (:again,); constants=(; inner_total=100))) == (; again=104)
    # The name stands beside something that holds no value of that name.
    beside = :(@kernel t(z, n) = begin
        inner = part(n)
        step!() = begin
            z_velocity = 10 .* z.position
            inner_mean = 3.0
            add!(inner)
            again = inner.total
        end
    end)
    @test results(built(beside, :none, (; z=Z, n=1), (:again, :z_velocity, :inner_mean, :z))) ==
        (; again=4, z_velocity=[10.0, 20.0], inner_mean=3.0, z=Z)
    # Where the text gives its own value before anything reads the field, the two were always apart.
    first_own = :(@kernel t(z, q) = begin
        step!() = begin
            OWN = 10 .* q
            again = sum(z.position)
        end
    end)
    given = (; z=Z, q=[5.0, 6.0])
    gives(first_own, given, (; again=3.0, OWN=[50.0, 60.0], z=Z))
    gives(first_own, given, (; again=3.0, OWN=[50.0, 60.0], z=Z); name=:z_position)
    deep = :(@kernel t(z) = begin
        step!() = begin
            y = copy(z)
            OWN = 10 * y.a.b
            again = y.a.b + y.a.d
        end
    end)
    for name in (:unrelated, :y_a_d)
        gives(deep, (; z=(; a=(; b=1.0, d=2.0))), (; again=3.0, OWN=10.0); name)
    end
    # `outer.inner` is a state and `outer.p` a point: no value has the name `outer_inner` or `outer_p`, which is only how
    # the names of their values begin. `outer_kept` and `outer_inner_total` are values, and refused beside them. The point
    # stands in another text than the name `outer_p_half`, so its value takes another one.
    pointed = @eval @kernel pointed(q) = begin
        p = point(q)
        pack = (; a=q, b=p.half)
        go!() = begin
            q = 2 .* q
            kept = p.half + pack.b
        end
    end
    around = :(@kernel t(n) = begin
        outer = middle(n)
        step!() = begin
            go!(outer)
            OWN = 5
            go!(outer)
            again = outer.kept
            total = outer.inner.total
        end
    end)
    around_point = :(@kernel t(q) = begin
        outer = pointed(q)
        step!() = begin
            go!(outer)
            OWN = 5.0
            go!(outer)
            again = outer.kept
            half = outer.p.half
        end
    end)
    for name in (:unrelated, :outer_inner)
        gives(around, (; n=1), (; again=6, total=6, OWN=5); name)
    end
    # The text's own value can have a field that is spelt as one of the held state.
    around_fields = :(@kernel t(n) = begin
        outer = middle(n)
        step!() = begin
            OWN = (; total=70, other=1)
            go!(outer)
            again = outer.kept
            total = outer.inner.total
            own = OWN.total
        end
    end)
    for name in (:unrelated, :outer_inner)
        gives(around_fields, (; n=1), (; again=4, total=4, own=70); name)
    end
    # An equation of the text can stand before the line that holds the state or after it.
    for lines in ((:(OWN = 5 * n), :(outer = middle(n))), (:(outer = middle(n)), :(OWN = 5 * n)))
        equation = :(@kernel t(n) = begin
            $(lines...)
            step!() = begin
                go!(outer)
                again = outer.kept
                total = outer.inner.total
                own = OWN
            end
        end)
        for name in (:unrelated, :outer_inner)
            gives(equation, (; n=1), (; again=4, total=4, own=10); name)
        end
        refused(equation, :outer_kept, (; n=1), (:again,), "`outer.kept`")
        refused(equation, :outer_inner_total, (; n=1), (:again,), "`outer.inner.total`")
    end
    refused(around, :outer_kept, (; n=1), (:again,), "`outer.kept`")
    refused(around, :outer_inner_total, (; n=1), (:again,), "`outer.inner.total`")
    for name in (:unrelated, :outer_p, :outer_pack, :outer_p_half)
        gives(around_point, (; q=[1.0, 2.0]), (; again=12.0, half=6.0, OWN=5.0); name, pointed)
    end
    refused(around_point, :outer_kept, (; q=[1.0, 2.0]), (:again,); pointed)
    # `outputs` can ask for the point by that name where the text has no value of it.
    held_point = built(around_point, :unrelated, (; q=[1.0, 2.0]), (:outer_p,); pointed)
    @test results(held_point) == (; outer_p=(; position=[4.0, 8.0], half=6.0))
    # A named tuple in a named tuple is a value of the method, with a name of its own as its fields have.
    nested = :(@kernel t(z) = begin
        step!() = begin
            y = copy(z)
            before = y.a.b
            OWN = (; b=7.0, c=8.0)
            again = y.a.b + OWN.b
        end
    end)
    z = (; a=(; b=1.0, c=2.0), d=3.0)
    gives(nested, (; z), (; before=1.0, again=8.0))
    refused(nested, :y_a, (; z), (:again,), "Write `y.a = ...` to change what `y` holds")
    # The kernel of a point can compute values that are no field of the point, as `slope` and `rise` are here. The plan of
    # the kernel has another name for such a value where `r` reads it, so the build has to go by the value. The text cannot
    # say it, and a name that is spelt so is the text's own. `r` and `half` are fields.
    layered = @eval @kernel layered(position) = begin
        r = two(position)
        half = sum(r.slope) / 2
    end
    within = :(@kernel t(q) = begin
        p = layered(q)
        step!() = begin
            before = p.half
            OWN = 100 .* q
            q = 2 .* q
            again = p.half
        end
    end)
    for name in (:unrelated, :p_slope, :p_rise)
        gives(within, (; q=[1.0, 2.0]), (; before=3.0, again=6.0, OWN=[100.0, 200.0]); name, layered)
    end
    for (name, field) in (:p_half => "`p.half`", :p_r => "`p.r`")
        refused(within, name, (; q=[1.0, 2.0]), (:again,), field; layered)
    end
    # Two calls of one kernel give two values each of these names.
    twice = @eval @kernel twice(position) = begin
        half = sum(two(position).slope) + 10 * sum(two(3 .* position).slope)
    end
    within_twice = :(@kernel t(q) = begin
        p = twice(q)
        step!() = begin
            before = p.half
            OWN = 100 .* q
            q = 2 .* q
            again = p.half
        end
    end)
    for name in (:unrelated, :p_slope, :p_slope_, :p_rise)
        gives(within_twice, (; q=[1.0, 2.0]), (; before=186.0, again=372.0, OWN=[100.0, 200.0]); name, twice)
    end
    # A `local` name and the variable of a loop are no values of the state.
    private = :(@kernel t(n) = begin
        inner = part(n)
        step!() = begin
            add!(inner)
            local OWN = 10 * inner.total
            again = inner.total + 0 * OWN
        end
    end)
    looped = :(@kernel t(n) = begin
        inner = part(n)
        step!() = begin
            add!(inner)
            again = inner.total
            for OWN in 1:3
                again += OWN
            end
        end
    end)
    for (text, expected) in ((private, 4), (looped, 10)), name in (:unrelated, :inner_total)
        gives(text, (; n=1), (; again=expected); name)
    end
    # An update that is written outside the state has names of its own, and so has a method without `!`.
    apart = Expr(:block, :(@kernel reads!(s, w) = begin
        OWN = 10 .* w.position
        s.seen = sum(w.position) + 0 * sum(OWN)
    end), :(@kernel t(z) = begin
        seen = 0.0
        own() = begin
            OWN = 10 .* z.position
            sum(z.position) + 0 * sum(OWN)
        end
        step!() = begin
            reads!(__self__, z)
            again = seen
            other = own()
        end
    end))
    for name in (:unrelated, :w_position, :z_position)
        gives(apart, (; z=Z), (; again=3.0, other=3.0, z=Z); name)
    end
end

# An observer is a text of its own beside the method's: it is refused a name of what it holds itself, and the name of what
# another observer holds is its own.
@testset "names of observers" begin
    holds_and_names(name) = @eval @kernel holds_and_names() = begin
        observe_leaf!(; z) = begin
            held = copy(z)
            $name = 2 .* held.position
        end
    end
    holds = @eval @kernel holds() = begin
        observe_leaf!(; z) = begin
            held = copy(z)
            seen = sum(held.position)
        end
    end
    names(name) = @eval @kernel names() = begin
        observe_initial!(; z) = begin
            $name = 0 .* z.position
        end
        observe_leaf!() = begin
            $name = $name .+ 1
        end
    end
    target(q, _) = (-sum(abs2, q) / 2, -q)
    watched(observers...) = Base.invokelatest(reactive_nuts_method; value_and_gradient=target, observers)
    @test_throws ["`held_position` is also the build's name for `held.position`", "Write `held.position = ...`"] watched(
        holds_and_names(:held_position))
    values(method, asked) = Base.invokelatest() do
        state = reactive_nuts_state(method; position=[0.3, -0.4], control=(), inverse_mass=ones(2), step_size=0.25,
            key=UInt64(3), max_depth=4)
        run!(state, method)
        map(n -> read!(state, n), asked)
    end
    expected = values(watched(holds, names(:unrelated)), (:seen, :unrelated))
    @test last(expected)[1] > 1
    @test values(watched(holds, names(:held_position)), (:seen, :held_position)) == expected
    @test values(watched(names(:held_position), holds), (:seen, :held_position)) == expected
end

end # module
