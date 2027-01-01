# `parts = map(member, xs)` among the equations of a state: it holds one state `member` for each entry of the tuple `xs`.
# A loop over `zip(parts, ...)` and `map(part -> ..., parts)` run their body once for each of them, and `part` is the state
# itself: its updates write its values, which are the entries of `xs`. The parts can differ in size.
# Each value below is that of the same lines in plain Julia, where `member` is a mutable struct.
module TestListsOfStates

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

include("jax_of_cases.jl")
using .JAXOfCases: test_jax

@kernel member(x) = begin
    final() = x[end]
    shift!(; step) = begin
        x = x .+ step
        return sum(x)
    end
end
@kernel ensemble(xs, total) = begin
    parts = map(member, xs)
    # A part is skipped on a value of the run.
    grow!(; steps, on) = begin
        for (part, step, moves) in zip(parts, steps, on)
            moves || continue
            moved = shift!(part; step)
            total += moved
        end
    end
    # The same part in two loops, and a field of it that is read after its update.
    twice!(; steps) = begin
        for (part, step) in zip(parts, steps)
            shift!(part; step)
        end
        for (part, step) in zip(parts, steps)
            shift!(part; step)
            total += part.x[1]
        end
    end
    # One value for each part.
    last!() = begin
        ends = map(part -> final(part), parts)
        for (e,) in zip(ends)
            total += e
        end
    end
    # A field of each part, which an update changes afterwards.
    fields!(; steps) = begin
        before = map(part -> part.x, parts)
        for (part, step) in zip(parts, steps)
            shift!(part; step)
        end
        for (b, part) in zip(before, parts)
            total += sum(b) + 10 * sum(part.x)
        end
    end
    # A name that the body assigns first belongs to one pass.
    spread!(; steps) = begin
        total = 0.0
        for (part, step) in zip(parts, steps)
            raised = part.x .+ step
            total += sum(raised)
        end
    end
    # In a loop of the run.
    rounds!(; n) = begin
        for k in 1:n
            for (part,) in zip(parts)
                total += k * shift!(part; step=1.0)
            end
        end
    end
end

# Several lists, one input that all parts share, a part that holds a state in turn, and values of its own.
@kernel meter(rate) = begin
    weighed(x) = rate .* x
end
@kernel station(table, x, scale) = begin
    gauge = meter(table.rate)
    top = scale * sum(x)
    visit!(seen) = begin
        x = table.wide ? x .+ weighed(gauge, x) : x .- seen
        return top
    end
end
@kernel network(tables, xs, scale, total) = begin
    stations = map(station, tables, xs, (scale, scale))
    sweep!(; seen) = begin
        for (s, table) in zip(stations, tables)
            total += visit!(s, seen) + table.rate + s.top
        end
    end
end

# A part that its holder hands to a method of another part, and that one to a free update. One part by its place.
@kernel scale(factor) = begin
    scaled(x) = factor .* x
    grow!(by) = begin
        factor *= by
    end
end
@kernel shelf(items) = begin
    weighed(; unit) = sum(scaled(unit, items))
    grown!(; unit) = begin
        grow!(unit, items[1])
        return sum(scaled(unit, items))
    end
end
@kernel store(factors, stock, worth, total) = begin
    units = map(scale, factors)
    shelves = map(shelf, stock)
    price!() = begin
        worth = map((part, unit) -> weighed(part; unit), shelves, units)
    end
    by_place!() = begin
        worth = map(part -> weighed(part; unit=units[2]), shelves)
        total = weighed(shelves[2]; unit=units[1]) + units[2].factor
    end
    raise!() = begin
        for (part,) in zip(shelves)
            total += grown!(part; unit=units[1])
        end
    end
end
@kernel pair(x, y) = begin
    product() = x * y
end
@kernel paired(xs, ys, total) = begin
    pairs = map(pair, xs, ys)
    go!() = begin
        for (p,) in zip(pairs)
            total += product(p)
        end
    end
end
# A state that holds a list is itself an entry of one.
@kernel shop(stock, factor) = begin
    unit = scale(factor)
    shelves = map(shelf, stock)
    sell!() = begin
        sold = 0.0
        for (part,) in zip(shelves)
            sold += weighed(part; unit)
            part.items = part.items .- 1
        end
        return sold
    end
end
@kernel street(stocks, factors, total) = begin
    stores = map(shop, stocks, factors)
    visit!() = begin
        for (s,) in zip(stores)
            total += sell!(s)
        end
    end
end

# A list that a text is given as an argument. The call of a method without `!` on one of its entries runs the method of that
# entry's state, as a statement and inside an expression. `scale` above has a method `scaled` too.
@kernel sample(x) = begin
    scaled(; by) = begin
        return (; value=by .* x, ok=by > 0)
    end
    move!(; by) = begin
        x = x .+ by
        return sum(x)
    end
end
@kernel in_a_loop!(parts; steps) = begin
    sums = 0.0
    for (part, step) in zip(parts, steps)
        at = scaled(part; by=step)
        sums += at.ok ? sum(at.value) : 100.0
    end
    return sums
end
@kernel in_an_expression!(parts; steps) = begin
    sums = 0.0
    for (part, step) in zip(parts, steps)
        sums += sum(scaled(part; by=step).value) + part.x[1]
    end
    return sums
end
@kernel in_a_map!(parts; steps) = begin
    made = map((part, step) -> scaled(part; by=step), parts, steps)
    sums = 0.0
    for (m, part, step) in zip(made, parts, steps)
        sums += move!(part; by=step) + 10 * sum(m.value)
    end
    return sums
end
# The entries are arrays, and `bindings` has a function of that name.
@kernel of_arrays!(xs; steps) = begin
    sums = 0.0
    for (x, step) in zip(xs, steps)
        z = scaled(x, step)
        sums += sum(z)
    end
    return sums
end
@kernel samples(xs, total) = begin
    parts = map(sample, xs)
    # The state's own method is handed the list.
    each!(list; steps) = begin
        for (part, step) in zip(list, steps)
            total += sum(scaled(part; by=step).value)
            total += move!(part; by=step)
        end
    end
    set_in_a_loop!(; steps) = (total = in_a_loop!(parts; steps))
    set_in_an_expression!(; steps) = (total = in_an_expression!(parts; steps))
    set_in_a_map!(; steps) = (total = in_a_map!(parts; steps))
    set_in_a_method!(; steps) = each!(parts; steps)
    set_of_arrays!(; steps) = (total = of_arrays!(xs; steps))
end
# A tuple that `map` made is one argument of a function of `bindings`, beside a `nothing` too. A list of states is none.
@kernel handed(xs, out) = begin
    parts = map(sample, xs)
    whole!(; by) = begin
        made = map(part -> scaled(part; by).value, parts)
        out = joined(made, by, 1.0)
    end
    beside_nothing!(; by) = begin
        made = map(part -> scaled(part; by).value, parts)
        out = joined(made, by, nothing)
    end
    states!(; by) = begin
        out = joined(parts, by, nothing)
    end
end
module Bound
using ReactiveKernelMethods: @kernel
@kernel scaled_and_raised(x, by) = begin
    y = by .* x .+ 1
end
@kernel joined(parts, by, extra) = begin
    y = by .* parts[1] .+ sum(parts[2])
end
end

const XS = ([1.0, 2.0], [3.0], [4.0, 5.0, 6.0])
const TABLES = ((; wide=true, rate=2.0), (; wide=false, rate=0.5))
build(method, inputs; outputs=(:xs, :total)) = compile_state_transition(ensemble, method, (; xs=XS, total=0.0, inputs...); outputs)
both(s; kw...) = (Tuple(run!(s; kw...)), Tuple(transition!(prepare_julia(s); kw...)))

const STEPS = (0.5, 1.0, -1.0)
const CASES = (
    (:grow!, (; steps=STEPS, on=(true, false, true)), ([1.5, 2.5], [3.0], [3.0, 4.0, 5.0]), 16.0),
    (:twice!, (; steps=STEPS), ([2.0, 3.0], [5.0], [2.0, 3.0, 4.0]), 9.0),
    (:last!, (;), XS, 11.0),
    (:fields!, (; steps=STEPS), ([1.5, 2.5], [4.0], [3.0, 4.0, 5.0]), 221.0),
    (:spread!, (; steps=STEPS), XS, 20.0),
    (:rounds!, (; n=2), ([3.0, 4.0], [5.0], [6.0, 7.0, 8.0]), 93.0))
@testset "$method" for (method, inputs, xs, total) in CASES
    @test both(build(method, inputs)) == ((xs, total), (xs, total))
end

given(method) = compile_state_transition(samples, method, (; xs=XS, total=0.0, steps=STEPS); outputs=(:xs, :total),
    bindings=(; scaled=Bound.scaled_and_raised))
const MOVED = ([1.5, 2.5], [4.0], [3.0, 4.0, 5.0])
const GIVEN = (
    (:set_in_a_loop!, (XS, 104.5)),          # 0.5 * 3 + 1 * 3 + 100
    (:set_in_an_expression!, (XS, -2.5)),    # 1.5 + 3 - 15 + (1 + 3 + 4)
    (:set_in_a_map!, (MOVED, -85.0)),        # (4 + 4 + 12) + 10 * (1.5 + 3 - 15)
    (:set_in_a_method!, (MOVED, 9.5)),       # (1.5 + 3 - 15) + (4 + 4 + 12)
    (:set_of_arrays!, (XS, -4.5)))           # 1.5 + 3 - 15 + 6
@testset "a list as an argument: $method" for (method, expected) in GIVEN
    @test both(given(method)) == (expected, expected)
end

to_bound(method) = compile_state_transition(handed, method, (; xs=XS[1:2], out=zeros(2), by=2.0); outputs=(:out,),
    bindings=(; Bound.joined), hints=(; joined=zeros(2)))
const JOINED = ([10.0, 14.0],)    # 2 * (2 * [1, 2]) + 2 * 3
@testset "a mapped tuple for a bound function: $method" for method in (:whole!, :beside_nothing!)
    @test both(to_bound(method)) == (JOINED, JOINED)
end
@testset "refused: a list of states for a bound function" begin
    @test_throws "entry 1 of the tuple argument holds a state" to_bound(:states!)
end

several() = compile_state_transition(network, :sweep!, (; tables=TABLES, xs=XS[1:2], scale=10.0, total=0.0, seen=1.0);
    outputs=(:xs, :total), constants=(; tables=map(t -> (; t.wide), TABLES)))
const SEVERAL = (([3.0, 6.0], [2.0]), 222.5)
@testset "several lists" begin
    @test both(several()) == (SEVERAL, SEVERAL)
end

stores(method) = compile_state_transition(store, method, (; factors=(2.0, 3.0), stock=([1.0, 2.0], [4.0]),
    worth=(0.0, 0.0), total=0.0); outputs=(:factors, :worth, :total))
const STORES = (
    (:price!, ((2.0, 3.0), (6.0, 12.0), 0.0)),
    (:by_place!, ((2.0, 3.0), (9.0, 12.0), 11.0)),
    (:raise!, ((8.0, 3.0), (0.0, 0.0), 38.0)))
@testset "a part handed on: $method" for (method, expected) in STORES
    @test both(stores(method)) == (expected, expected)
end

streets() = compile_state_transition(street, :visit!, (; stocks=(([1.0, 2.0], [4.0]), ([5.0],)), factors=(2.0, 10.0),
    total=0.0); outputs=(:stocks, :total))
const STREET = ((([0.0, 1.0], [3.0]), ([4.0],)), 64.0)
@testset "a list in a list" begin
    @test both(streets()) == (STREET, STREET)
end

@testset "JAX" begin
    test_jax((string("ensemble_", chop(string(m))) => (build(m, inputs), (xs, total)) for (m, inputs, xs, total) in CASES)...,
        "several" => (several(), SEVERAL), "street" => (streets(), STREET),
        (string("store_", chop(string(m))) => (stores(m), expected) for (m, expected) in STORES)...,
        (string("given_", chop(string(m))) => (given(m), expected) for (m, expected) in GIVEN)...,
        (string("bound_", chop(string(m))) => (to_bound(m), JOINED) for m in (:whole!, :beside_nothing!))...)
end

# A part is called by a name that stands for it. What else a text may write in its place is refused, with the ways there are.
const BY_NAME = "To call it on a state that is held here, give the state first"
@testset "refused: $line" for (line, words) in (
        ("kept = parts[1]; total = final(kept)", BY_NAME),
        ("held = (; part=parts[1]); total = final(held.part)", BY_NAME),
        ("total = final(parts[which])", BY_NAME),
        ("total = final(parts[7])", BY_NAME),
        ("parts_1 = 2.0; total = final(parts[1])", "`parts_1` is the name of entry 1 of the list of states `parts`"))
    said = try
        m = Module(:Refused)
        Core.eval(m, :(using ReactiveKernelMethods: @kernel))
        Core.eval(m, Meta.parse("@kernel member(x) = begin\n final() = x[end]\n end"))
        st = Core.eval(m, Meta.parse("@kernel listed(xs, which, total) = begin\n parts = map(member, xs)\n " *
            "go!() = begin\n $line\n end\n end"))
        Base.invokelatest(compile_state_transition, st, :go!, (; xs=XS, which=2, total=0.0); outputs=(:total,))
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin(words, said)
end
# An update of a part gives a record of its holder's list whole. Another field is refused there, as in a single held state.
@kernel planned(weights, section) = begin
    gain = 2 .* weights
    prepare!(x) = begin
        section = (; at=x .* gain, sum=sum(x))
    end
    wider!(x) = begin
        section = (; at=x .* gain, sum=sum(x), more=1.0)
    end
end
@kernel plans(weights, sections, v) = begin
    fields = map(planned, weights, sections)
    all!() = begin
        for (f,) in zip(fields)
            prepare!(f, v)
        end
    end
    second!() = begin
        prepare!(fields[2], v)
        fields[1].section.at .= v
    end
    wider_all!() = begin
        for (f,) in zip(fields)
            wider!(f, v)
        end
    end
end
@testset "a record of a part: $method" for (method, sections) in (
        (:all!, ((; at=[2.0, 40.0], sum=11.0), (; at=[6.0, 80.0], sum=11.0))),
        (:second!, ((; at=[1.0, 10.0], sum=0.0), (; at=[6.0, 80.0], sum=11.0))))
    s = compile_state_transition(plans, method, (; weights=([1.0, 2.0], [3.0, 4.0]), v=[1.0, 10.0],
        sections=((; at=[0.0, 0.0], sum=0.0), (; at=[0.0, 0.0], sum=0.0))); outputs=(:sections,))
    @test both(s) == ((sections,), (sections,))
end
@testset "refused: another field" begin
    @test_throws "gives a named tuple with the fields (:at, :sum, :more) to `section`" compile_state_transition(plans,
        :wider_all!, (; weights=([1.0, 2.0],), v=[1.0, 10.0], sections=((; at=[0.0, 0.0], sum=0.0),)); outputs=(:sections,))
end

# Lists of two lengths.
@testset "refused: two lengths" begin
    @test_throws "needs lists of the same length, got 2, 1" compile_state_transition(paired, :go!,
        (; xs=(1.0, 2.0), ys=(1.0,), total=0.0); outputs=(:total,))
end

end
