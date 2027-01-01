# A state that an update makes, `c = counter(0, 0.0)`, steps by its own updates and reads: each time the line runs, a state
# with the values that the line gives. The expected values are those of the same work in plain Julia, at the end of each case.
module TestStatesMadeInUpdates

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

include("jax_of_cases.jl")
using .JAXOfCases: test_jax

@kernel counter(count, sum) = begin
    mean = sum / max(count, 1)
    add!(; x) = begin
        count += 1
        sum += x
        return count
    end
end

@kernel tied(loading, doubled) = begin
    pull!(; gradient, rate) = begin
        rate > 0 || return
        if doubled
            direction = 2 .* gradient
        else
            direction = gradient
        end
        loading = loading .- rate .* direction
    end
end

@kernel part(y) = begin
    target() = 2 .* y
    # In a method of a part, one for each slot, with a flag that `constants` gives each part.
    visit!(; slots, plan) = begin
        done = 0.0 .* slots
        for k in eachindex(slots)
            i = slots[k]
            link = tied(y .* i, plan.doubled)
            pull!(link; gradient=y, rate=0.5)
            done[k] = sum(link.loading)
        end
        return done
    end
end

@kernel walker(x) = begin
    shift!(by) = begin
        x = x .+ by
    end
    # Steps from what a part of another state has.
    follow!(; part, rate) = begin
        x = x .+ rate .* target(part)
        return sum(x)
    end
end

# One for each column, and one read after the loop that steps it.
@kernel table(means, total) = begin
    fold!(; rows) = begin
        for k in axes(rows, 2)
            c = counter(0, 0.0)
            n = 0
            for x in rows[:, k]
                n = add!(c; x)
            end
            means[k] = c.sum / n
        end
    end
    # An equation of the made state is read, and the state starts from a value of the run.
    from!(; rows) = begin
        start = total
        c = counter(2, start)
        for x in rows[:, 1]
            x > 1.5 || continue
            add!(c; x)
        end
        total = c.mean
    end
    # What the line copies is the made state's own.
    own!(; rows) = begin
        column = rows[:, 1]
        w = walker(column)
        shift!(w, 1.0)
        shift!(w, 2.0)
        total = sum(w.x) - sum(column)
    end
end
# In a loop over parts of several sizes, one for each part. The part is an argument of the made state's update.
@kernel whole(ys, plans, total, seen) = begin
    parts = map(part, ys)
    each!(; starts) = begin
        for (p, start) in zip(parts, starts)
            w = walker(start)
            reached = follow!(w; part=p, rate=0.5)
            reached = follow!(w; part=p, rate=1.0)
            total += reached + w.x[1]
        end
    end
    visits!(; slots) = begin
        for (p, plan) in zip(parts, plans)
            done = visit!(p; slots, plan)
            seen = seen .+ done
        end
    end
end

const ROWS = [1.0 2.0; 3.0 6.0]
const YS = ([1.0, 2.0], [4.0])
const PLANS = ((; doubled=true), (; doubled=false))

fold() = ([sum(c) / length(c) for c in eachcol(ROWS)], 1.0)
from() = ([0.0, 0.0], (1.0 + 3.0) / 3)
own() = ([0.0, 0.0], sum(ROWS[:, 1] .+ 3.0) - sum(ROWS[:, 1]))
function each_part(starts)
    total = 0.0
    for (y, start) in zip(YS, starts)
        x = start .+ 0.5 .* (2 .* y)
        x = x .+ 1.0 .* (2 .* y)
        total += sum(x) + x[1]
    end
    (total,)
end
visits(slots) = (sum(((y, plan),) -> [sum(y .* i .- 0.5 .* (plan.doubled ? 2 .* y : y)) for i in slots], zip(YS, PLANS)),)

columns(method) = compile_state_transition(table, method, (; means=[0.0, 0.0], total=1.0, rows=ROWS); outputs=(:means, :total))
parts(method, outputs; kw...) = compile_state_transition(whole, method, (; ys=YS, plans=PLANS, total=0.0, seen=zeros(3), kw...);
    outputs, constants=(; plans=PLANS))
const STARTS = ([0.5, 1.5], [3.0])
const SLOTS = [3, 1, 2]
const CASES = (
    "fold" => (() -> columns(:fold!), fold()),
    "from" => (() -> columns(:from!), from()),
    "own" => (() -> columns(:own!), own()),
    "each" => (() -> parts(:each!, (:total,); starts=STARTS), each_part(STARTS)),
    "visits" => (() -> parts(:visits!, (:seen,); slots=SLOTS), visits(SLOTS)))

@testset "$name" for (name, (build, expected)) in CASES
    s = build()
    @test all(map(isapprox, Tuple(run!(s)), expected))
    @test all(map(isapprox, Tuple(transition!(prepare_julia(s))), expected))
end
@testset "JAX" begin
    test_jax((name => (build(), expected) for (name, (build, expected)) in CASES)...)
end

# A method of the text goes before a state of the module that has its name, here `counter`. So these lines make no state, and
# a name that gets the value can be an input and can get another one.
@kernel own_counter(total, parts) = begin
    counter(x) = begin
        return 2 * x
    end
    line!(; x) = begin
        total = counter(x)
        more = counter(total)
        total = more + 1
    end
    loop!(; x) = begin
        for (p,) in zip(parts)
            once = counter(p[1])
            total += once * x
        end
    end
end
@testset "a method with the name of a state, $method" for (method, expected) in ((:line!, 13.0), (:loop!, 31.0))
    s = compile_state_transition(own_counter, method, (; total=1.0, parts=([1.0], [4.0, 9.0]), x=3.0); outputs=(:total,))
    @test only(values(run!(s))) == only(values(transition!(prepare_julia(s)))) == expected
end

# What the line has to give, and what is refused.
@testset "refused: $line" for (line, words) in (
        ("c = counter(0)\n add!(c; x=1.0)", "gives each input of `counter` a value, also one with a default: count, sum"),
        ("c = counter(c.count, 1.0)", "reads `c`, which this line makes"),
        ("c = 1.0\n c = counter(0, 0.0)\n add!(c; x=1.0)", "`c` is the name of a state that an update makes"),
        ("c = counter(nothing, 0.0)\n add!(c; x=1.0)", "the state assigns `count`"),
        ("held = counter(0, 0.0)\n add!(held; x=1.0)", "`held` is the name of a state that an update makes"),
        ("total = counter(0, 0.0)\n add!(total; x=1.0)", "`total` is the name of a state that an update makes"))
    said = try
        m = Module(:Refused)
        Core.eval(m, :(using ReactiveKernelMethods: @kernel))
        Core.eval(m, Meta.parse("@kernel counter(count, sum=0.0) = begin\n add!(; x) = begin\n count += 1\n sum += x\n end\n end"))
        st = Core.eval(m, Meta.parse("@kernel one(total, n) = begin\n held = counter(n, total)\n go!() = begin\n $line\n end\n end"))
        Base.invokelatest(compile_state_transition, st, :go!, (; total=0.0, n=0); outputs=(:total,))
        ""
    catch e
        sprint(showerror, e)
    end
    occursin(words, said) || println(line, "\n   ", first(said, 400))
    @test occursin(words, said)
end

end
