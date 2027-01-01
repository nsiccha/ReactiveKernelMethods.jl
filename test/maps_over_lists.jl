# `map(part -> method(part, ...), parts)` in an update, where `parts` is a tuple whose length the build knows: the method
# runs once for each part, and the result is a tuple of what it returned. The parts can differ in size and in the fields
# that `constants` fixes. Each value below is that of the same lines in plain Julia, written down by hand.
module TestMapsOverLists

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

@kernel listed(parts, a) = begin
    # One of two formulas, as `constants` says for the part.
    scaled(x, part) = begin
        out = part.wide ? 2 .* x : x .+ 1
        return out
    end
    halves(part; by) = begin
        low = by .* part.x
        high = part.x .- low
        return (; low, high)
    end
    go!() = begin
        made = map(part -> scaled(part.x, part), parts)
        for (m,) in zip(made)
            a += sum(m)
        end
    end
    # The cells are records, and a loop goes over them beside the parts.
    records!() = begin
        made = map(part -> halves(part; by=0.25), parts)
        for (m, part) in zip(made, parts)
            a += sum(m.low) + 10 * sum(m.high) + part.x[1]
        end
    end
    # Two lists, and a value of the update around them.
    two!(weights) = begin
        b = a + 1
        made = map((part, w) -> scaled(part.x .* (w * b), part), parts, weights)
        for (m,) in zip(made)
            a += sum(m)
        end
    end
    # In the record that a method returns, and read there by the caller.
    frame(x) = (; x, made=map(part -> scaled(part.x, part), parts))
    framed!() = begin
        held = frame(a)
        for (m,) in zip(held.made)
            a += sum(m) * held.x
        end
    end
    # The cells keep their values where the parts change afterwards.
    kept!() = begin
        made = map(part -> scaled(part.x, part), parts)
        for (part,) in zip(parts)
            part.x = 100 .* part.x
        end
        for (m, part) in zip(made, parts)
            a += sum(m) + part.x[1]
        end
    end
    # The call stands in an expression, and a name of the list is one of the update's own too.
    inside!() = begin
        part = 5.0
        made = map(part -> 1 .+ 2 .* scaled(part.x, part), parts)
        for (m,) in zip(made)
            a += sum(m) + part
        end
    end
    # The cells are the arrays of the parts, and no copies.
    same(x) = begin
        return x
    end
    aliased!() = begin
        made = map(part -> same(part.x), parts)
        for (part,) in zip(parts)
            part.x[1] = 100.0
        end
        for (m,) in zip(made)
            a += sum(m)
        end
    end
    unwritten!() = begin
        made = map(part -> same(part.x), parts)
        for (m,) in zip(made)
            a += sum(m)
        end
    end
    # Once for each round of a loop of the run.
    rounds!(n) = begin
        for k in 1:n
            made = map(part -> scaled(part.x .* k, part), parts)
            for (m,) in zip(made)
                a += sum(m)
            end
        end
    end
end

const PARTS = ((; wide=true, x=[1.0, 2.0]), (; wide=false, x=[5.0, 7.0, 8.0]))
const FIXED = map(p -> (; p.wide), PARTS)
build(method; inputs=(;)) =
    compile_state_transition(listed, method, (; parts=PARTS, a=1.0, inputs...); outputs=(:a,), constants=(; parts=FIXED))
both(s; kw...) = (only(run!(s; kw...)), only(transition!(prepare_julia(s); kw...)))

@testset "$method" for (method, inputs, value) in (
        (:go!, (;), 30.0),                       # 1 + (2 + 4) + (6 + 8 + 9)
        (:records!, (;), 185.25),                # 1 + 0.25 * 23 + 10 * 0.75 * 23 + (1 + 5)
        (:two!, (; weights=(0.5, 2.0)), 90.0),   # 1 + (2 + 4) + (21 + 29 + 33)
        (:framed!, (;), 30.0),
        (:kept!, (;), 630.0),                    # 30 + 100 + 500
        (:unwritten!, (;), 24.0),                # 1 + 3 + 20
        (:inside!, (;), 74.0),                   # 1 + (5 + 9 + 5) + (13 + 17 + 19 + 5)
        (:rounds!, (; n=3), 166.0))              # 1 + 29 + (12 + 43) + (18 + 63)
    @test both(build(method; inputs)) == (value, value)
end

@testset "refused: $(first(words))" for (line, words) in (
        ("map(v -> raised(v), x)", ("entry of x", "comprehension")),
        ("map(v -> shift!(v), (; x).x)", ("map",)),
        ("map(part -> shift!(part.x), parts)", ("zip",)),
        ("map((part, w) -> raised(part.x), parts)", ("one name for each list",)))
    said = try
        m = Module(:Refused)
        Core.eval(m, :(using ReactiveKernelMethods: @kernel))
        st = Core.eval(m, Meta.parse("""
            @kernel st(parts, x, a) = begin
                raised(v) = begin
                    out = v .+ 1
                    return out
                end
                shift!(v) = begin
                    a += sum(v)
                    return a
                end
                go!() = begin
                    made = $line
                    a += 1
                end
            end"""))
        Base.invokelatest(compile_state_transition, st, :go!, (; parts=PARTS, x=[1.0, 2.0], a=1.0); outputs=(:a,))
        ""
    catch e
        sprint(showerror, e)
    end
    @test !isempty(said) && all(w -> occursin(w, said), words)
end

# Julia gives 1 + (100 + 2) + (100 + 7 + 8) = 218. The build has copies, so it refuses the write that they would miss.
@test_throws "writes into `" build(:aliased!)

# The parts of the run are those of the call.
@test both(build(:go!); parts=((; wide=true, x=[10.0, 20.0]), PARTS[2])) == (84.0, 84.0)

end
