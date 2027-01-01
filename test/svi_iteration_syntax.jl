# The constructs that the text of src/svi_iteration.jl needs of an update, each in a small text of its own, by the
# interpreter, as compiled Julia and as JAX on the CPU. The end of that file lists them by number.
module TestSVIIterationSyntax

using Test, ReactiveKernelMethods
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

module SVIIterationSyntax
using ReactiveKernelMethods: @kernel

# A state with a method that changes it and one that changes nothing.
@kernel member(x) = begin
    final() = x[end]
    shift!(; step) = begin
        x = x .+ step
        return sum(x)
    end
end

# Constructs 1 and 2. A list of parts that is fixed when the method is built:
# an equation declares one part for each entry of `xs`, and the parts have
# different lengths, so the build writes the body of a loop once per part. A
# part is skipped on a value that the update is given. The values of part n
# are entry n of `xs`.
@kernel ensemble(xs, total) = begin
    parts = map(member, xs)
    grow!(; steps, on) = begin
        for (part, step, moves) in zip(parts, steps, on)
            moves || continue
            moved = shift!(part; step)
            total += moved
        end
    end
    # One value per part, collected by a map over the list and read afterwards.
    last!() = begin
        ends = map(part -> final(part), parts)
        total = 0.0
        for (entry,) in zip(ends)
            total += entry
        end
    end
    # Beyond the nine. A name that the body of the loop assigns first belongs
    # to one pass of the body: `raised` has the length of its part. `total` is
    # assigned before the loop and is the update's.
    spread!(; steps) = begin
        total = 0.0
        for (part, step) in zip(parts, steps)
            raised = part.x .+ step
            total += sum(raised)
        end
    end
end

# A state with an update that returns a value. Its input is not called
# `count`: the build of RKM 0.1.91 calls the rounds of a counted loop `count`
# and `index`, and an input of that name breaks a method with such a loop.
@kernel counter(seen, sum) = begin
    add!(; x) = begin
        seen += 1
        sum += x
        return seen
    end
end

# Construct 2. A state that is built inside an update, stepped by its own
# update and read afterwards. It lives for one pass of the loop.
@kernel single(means) = begin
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
end

# Construct 2. An update that steps a part of its own state.
@kernel tally(up_count, up_sum, down_count, down_sum) = begin
    positive = counter(up_count, up_sum)
    negative = counter(down_count, down_sum)
    feed!(; xs) = begin
        for x in xs
            if x > 0
                add!(positive; x)
            else
                add!(negative; x)
            end
        end
    end
end

# Construct 4. Branches that the build decides: a constant of a table, a
# size, and a table that is not there. The size stands in the condition: a
# name such as `d` of it is a number of the run. The arms have different shapes, so only
# the chosen arm can be built.
@kernel chooser(kind, extra, x, out) = begin
    choose!() = begin
        if kind.doubled
            out = vcat(x, x)
        elseif length(x) == 0
            out = zeros(1)
        else
            out = x .+ 1
        end
        if !isnothing(extra)
            out = out .+ extra.shift
        end
    end
end

# Construct 8. A write into an array that a record holds.
@kernel journal(pages) = begin
    note!(; t, entry) = begin
        pages.text[:, t] = entry
        pages.count[t] += 1
    end
end

# Beyond the nine. A part that its holder hands to a method of another part,
# which calls a method of it.
@kernel scale(factor) = begin
    scaled(x) = factor .* x
    grow!(; by) = begin
        factor *= by
    end
end
@kernel shelf(items) = begin
    weighed(; unit) = sum(scaled(unit, items))
    clear!() = begin
        items = zero(items)
    end
end
@kernel store(factor, stock, worth) = begin
    unit = scale(factor)
    shelves = map(shelf, stock)
    price!() = begin
        worth = map(part -> weighed(part; unit), shelves)
    end
end

# Beyond the nine. A method that changes nothing and calls an update on a
# record that it built, in the cell of a comprehension.
@kernel meter(rate) = begin
    # Adds this meter's share to the sums that the caller holds.
    add!(sums; x) = begin
        sums.total += rate * x
        sums.count += 1
        return rate * x
    end
end
@kernel panel(rate, readings, totals) = begin
    gauge = meter(rate)
    reading(x) = begin
        sums = (; total=0.0, count=0)
        share = add!(gauge, sums; x)
        return (; share, total=sums.total, count=sums.count)
    end
    read!() = begin
        cells = [reading(x) for x in readings]
        totals = [cell.total for cell in cells]
    end
end

# Beyond the nine. An entry of a list of parts is that part at a literal index.
# A part is no value: any other index is refused, and so is a part that an
# update assigns to another name or stores in a record.
@kernel listed(xs, which, total) = begin
    parts = map(member, xs)
    literal!() = begin
        total = final(parts[1])
    end
    given!() = begin
        total = final(parts[which])
    end
    renamed!() = begin
        kept = parts[1]
        total = final(kept)
    end
    kept_in_record!() = begin
        held = (; part=parts[1])
        total = final(held.part)
    end
end

# Beyond the nine. A part that is there or not by a choice of the build, with
# a field of a record of its holder as its input.
@kernel optional(tables, x) = begin
    unit = isnothing(tables) ? nothing : scale(tables.factor)
    apply!() = begin
        if !isnothing(unit)
            x = scaled(unit, x)
        end
    end
end
end


same(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(same, a, b))
same(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && same(values(a), values(b))
same(a, b) = a ≈ b

const S = SVIIterationSyntax
const XS = ([1.0, 2.0], [3.0], [4.0, 5.0, 6.0])

# name => (kernel, method, inputs, outputs, constants, the expected values, written down by hand).
const CASES = (
    # Part 1 becomes [1.5, 2.5], part 2 is skipped, part 3 becomes [3, 4, 5]: 4 + 12.
    "list_of_parts" => (S.ensemble, :grow!, (; xs=XS, total=0.0, steps=(0.5, 1.0, -1.0), on=(true, false, true)), (:xs, :total),
        (;), (([1.5, 2.5], [3.0], [3.0, 4.0, 5.0]), 16.0)),
    # The last entries: 2 + 3 + 6.
    "map_over_parts" => (S.ensemble, :last!, (; xs=XS, total=0.0), (:total,), (;), (11.0,)),
    # The columns [1, 3] and [2, 6].
    "state_in_update" => (S.single, :fold!, (; means=[0.0, 0.0], rows=[1.0 2.0; 3.0 6.0]), (:means,), (;), ([2.0, 4.0],)),
    # 1 + 3 + 5 on one side, -2 - 4 on the other.
    "update_of_part" => (S.tally, :feed!, (; up_count=0, up_sum=0.0, down_count=0, down_sum=0.0, xs=[1.0, -2.0, 3.0, -4.0, 5.0]),
        (:up_count, :up_sum, :down_count, :down_sum), (;), (3, 9.0, 2, -6.0)),
    # A constant of a table chooses the first arm; the table that is there is added.
    "branch_on_constant" => (S.chooser, :choose!, (; kind=(; doubled=true), extra=(; shift=0.5), x=[1.0, 2.0], out=zeros(4)),
        (:out,), (; kind=(; doubled=true)), ([1.5, 2.5, 1.5, 2.5],)),
    # A size chooses the second arm, and no table is there.
    "branch_on_size" => (S.chooser, :choose!, (; kind=(; doubled=false), extra=nothing, x=zeros(0), out=zeros(1)),
        (:out,), (; kind=(; doubled=false)), ([0.0],)),
    # The third arm.
    "branch_else" => (S.chooser, :choose!, (; kind=(; doubled=false), extra=nothing, x=[1.0, 2.0], out=zeros(2)),
        (:out,), (; kind=(; doubled=false)), ([2.0, 3.0],)),
    "array_of_record" => (S.journal, :note!, (; pages=(; text=zeros(2, 3), count=[0, 0, 0]), t=2, entry=[7.0, 8.0]), (:pages,),
        (;), ((; text=[0.0 7.0 0.0; 0.0 8.0 0.0], count=[0, 1, 0]),)),
    # 2 (1 + 2) and 2 * 3.
    "part_handed_on" => (S.store, :price!, (; factor=2.0, stock=([1.0, 2.0], [3.0]), worth=(0.0, 0.0)), (:worth,), (;),
        ((6.0, 6.0),)),
    "own_record_in_cell" => (S.panel, :read!, (; rate=2.0, readings=[1.0, 2.5], totals=[0.0, 0.0]), (:totals,), (;), ([2.0, 5.0],)),
    # 4 + 4 + 12, from vectors of two, one and three entries.
    "name_of_one_pass" => (S.ensemble, :spread!, (; xs=XS, total=1.0, steps=(0.5, 1.0, -1.0)), (:total,), (;), (20.0,)),
    # The last entry of part 1.
    "part_at_literal_index" => (S.listed, :literal!, (; xs=XS, which=3, total=0.0), (:total,), (;), (2.0,)),
    # The part is there, and it is not.
    "part_by_choice" => (S.optional, :apply!, (; tables=(; factor=2.0), x=[1.0, 2.0]), (:x,), (;), ([2.0, 4.0],)),
    "part_left_out" => (S.optional, :apply!, (; tables=nothing, x=[1.0, 2.0]), (:x,), (;), ([1.0, 2.0],)),
)

const BUILT = [name => (compile_state_transition(kernel, method, inputs; outputs, constants), expected)
    for (name, (kernel, method, inputs, outputs, constants, expected)) in CASES]

@testset "$name" for (name, (s, expected)) in BUILT
    @test same(values(run!(s)), expected)
    @test same(values(transition!(prepare_julia(s))), expected)
end

@testset "JAX" begin
    Main.JAXOfCases.test_jax(BUILT...)
end

# `which` is a value of the run, and a part has no second name. Each refusal quotes the line.
@testset "refused: $method" for (method, name) in ((:given!, "total = final(parts[which])"),
        (:renamed!, "total = final(kept)"), (:kept_in_record!, "total = final(held.part)"))
    @test_throws "`$name`" compile_state_transition(S.listed, method, (; xs=XS, which=3, total=0.0); outputs=(:total,))
end

end
