# Cases for src/svi_iteration.jl. Not included by test/runtests.jl, and never
# run: they state what the text is meant to do, and need parts of the front end
# that do not exist yet (the end of src/svi_iteration.jl lists them).
#
# The check of the text's numbers is not here. It is test/brm_svi_iteration.jl,
# which compares the device program with BRM's native iteration within the
# tolerances it states. Equal digits with the program before this text are no
# condition of a landing (the user, 23 December).
#
# Part 1 goes into test/update_syntax.jl, one construct per commit: the
# module's kernels into `UpdateSyntax`, the cases into `cases`. Part 2 goes
# into test/brm_svi_iteration.jl, whose fixtures it uses.

# ---- Part 1: what the text needs of an update ------------------------------
#
# The numbers are those of the note of ReactiveKernelMethods:math-authoring of
# 23 December on the port's constructs. The kernels from `scale` on state what
# the text needs beyond them, as that lane decided it on 23 December (10:35).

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
        total = sum(entry for entry in ends)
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
# size, and a table that is not there. The arms have different shapes, so only
# the chosen arm can be built.
@kernel chooser(kind, extra, x, out) = begin
    choose!() = begin
        d = length(x)
        if kind.doubled
            out = vcat(x, x)
        elseif d == 0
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

# Beyond the nine. An entry of a list of parts is that part at a literal index
# and at an integer that the build is given in `constants`. A part is no
# value: an index of the run is refused, and so is a part that an update
# assigns to another name or stores in a record.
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

# A list compares part by part (`isapprox_record` of test/update_syntax.jl),
# and is written to Python part by part.
isapprox_record(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(isapprox_record, a, b))
_python(x::Tuple) = "($(join(map(_python, x), ",")),)"
_python_output(x::Tuple) = "($(join(map(_python_output, x), ", ")),)"

# name => (compiled transition, expected outputs, target calls), for `cases`.
function svi_iteration_syntax_cases(owned)
    S = SVIIterationSyntax
    xs = ([1.0, 2.0], [3.0], [4.0, 5.0, 6.0])
    built(kernel, update, inputs, outputs, constants) = compile_state_transition(kernel, update, inputs; outputs, constants)
    chosen(inputs, constants) = built(S.chooser, :choose!, inputs, (:out,), constants)
    [
        # Part 1 becomes [1.5, 2.5], part 2 is skipped, part 3 becomes [3, 4, 5]: 4 + 12.
        "list_of_parts" => (owned(S.ensemble, :grow!, (; xs, total=0.0, steps=(0.5, 1.0, -1.0), on=(true, false, true)),
            (:xs, :total)), (([1.5, 2.5], [3.0], [3.0, 4.0, 5.0]), 16.0), 0),
        # The last entries: 2 + 3 + 6.
        "map_over_parts" => (owned(S.ensemble, :last!, (; xs, total=0.0), (:total,)), (11.0,), 0),
        # The columns [1, 3] and [2, 6].
        "state_in_update" => (owned(S.single, :fold!, (; means=[0.0, 0.0], rows=[1.0 2.0; 3.0 6.0]), (:means,)),
            ([2.0, 4.0],), 0),
        # 1 + 3 + 5 on one side, -2 - 4 on the other.
        "update_of_part" => (owned(S.tally, :feed!, (; up_count=0, up_sum=0.0, down_count=0, down_sum=0.0,
            xs=[1.0, -2.0, 3.0, -4.0, 5.0]), (:up_count, :up_sum, :down_count, :down_sum)), (3, 9.0, 2, -6.0), 0),
        # A constant of a table chooses the first arm; the table that is there is added.
        "branch_on_constant" => (chosen((; kind=(; doubled=true), extra=(; shift=0.5), x=[1.0, 2.0], out=zeros(4)),
            (; kind=(; doubled=true))), ([1.5, 2.5, 1.5, 2.5],), 0),
        # A size chooses the second arm, and no table is there.
        "branch_on_size" => (chosen((; kind=(; doubled=false), extra=nothing, x=zeros(0), out=zeros(1)),
            (; kind=(; doubled=false))), ([0.0],), 0),
        # The third arm.
        "branch_else" => (chosen((; kind=(; doubled=false), extra=nothing, x=[1.0, 2.0], out=zeros(2)),
            (; kind=(; doubled=false))), ([2.0, 3.0],), 0),
        "array_of_record" => (owned(S.journal, :note!, (; pages=(; text=zeros(2, 3), count=[0, 0, 0]), t=2,
            entry=[7.0, 8.0]), (:pages,)), ((; text=[0.0 7.0 0.0; 0.0 8.0 0.0], count=[0, 1, 0]),), 0),
        # 2 (1 + 2) and 2 * 3.
        "part_handed_on" => (owned(S.store, :price!, (; factor=2.0, stock=([1.0, 2.0], [3.0]), worth=(0.0, 0.0)),
            (:worth,)), ((6.0, 6.0),), 0),
        "own_record_in_cell" => (owned(S.panel, :read!, (; rate=2.0, readings=[1.0, 2.5], totals=[0.0, 0.0]),
            (:totals,)), ([2.0, 5.0],), 0),
        # 4 + 4 + 12, from vectors of two, one and three entries.
        "name_of_one_pass" => (owned(S.ensemble, :spread!, (; xs, total=1.0, steps=(0.5, 1.0, -1.0)), (:total,)),
            (20.0,), 0),
        # The last entry of part 1, and with `which = 3` of part 3.
        "part_at_literal_index" => (built(S.listed, :literal!, (; xs, which=3, total=0.0), (:total,), (;)), (2.0,), 0),
        "part_at_given_index" => (built(S.listed, :given!, (; xs, which=3, total=0.0), (:total,), (; which=3)),
            (6.0,), 0),
        # The part is there, and it is not.
        "part_by_choice" => (owned(S.optional, :apply!, (; tables=(; factor=2.0), x=[1.0, 2.0]), (:x,)),
            ([2.0, 4.0],), 0),
        "part_left_out" => (owned(S.optional, :apply!, (; tables=nothing, x=[1.0, 2.0]), (:x,)), ([1.0, 2.0],), 0),
    ]
end

# What the build refuses, each with the name that its message must hold:
# (kernel, update, inputs, outputs, constants, name).
function svi_iteration_syntax_refusals()
    S = SVIIterationSyntax
    xs = ([1.0, 2.0], [3.0], [4.0, 5.0, 6.0])
    inputs = (; xs, which=3, total=0.0)
    [
        # `which` is a value of the run here.
        (S.listed, :given!, inputs, (:total,), (;), "which"),
        (S.listed, :renamed!, inputs, (:total,), (;), "kept"),
        (S.listed, :kept_in_record!, inputs, (:total,), (;), "held"),
    ]
end

# ---- Part 2: a term that is not finite refuses the iteration ----------------
#
# BRM's native iteration throws `BRMSVINonfiniteError` before it changes a
# factor or an optimizer, and names the term. The device program does the same
# (design/svi-source.md, design point 14): the iterations of a block before the
# refused one stand, the refused one and the ones after it change nothing, and
# the host throws BRM's error with the same iteration and the same terms.
#
# A mean of Inf makes the terms of one station not finite, and a mean of NaN in
# the global factor those of the global term and of every station drawn with it.
function check_refusal()
    first_visit(f, unit) = findfirst(d -> unit in d.batch.indices,
        f.p.iteration_draws(f.run, f.c, :exploring, 8; rng=copy(f.run.rng)))
    named(e) = sort!([(p.term, p.unit, sort(collect(p.quantities))) for p in e.terms])
    caught(body) = try
        body()
        nothing
    catch e
        e isa BRM.BRMSVINonfiniteError || rethrow()
        e
    end
    digest(run) = map(name -> bits(getproperty(run, name), zero(UInt)), (; q=:q, adam=:adam,
        unit_entropy=:unit_entropy, entropy_sum=:entropy_sum))

    # The mixed buckets of the fixture, and one bucket of structured stations.
    for layout in ((;), (; dimensions=[2, 2, 2, 2, 2], unit_dense_limit=0))
        f = station_fixture(; layout...)
        # The station with coordinates whose first visit comes latest in the block.
        visits = [(something(first_visit(f, i), 0), i) for i in 1:f.N if !isempty(f.run.q.M[i])]
        update, unit = maximum(visits)
        # Iterations run before the refused one, and the block goes on after it.
        @test 1 < update < 8
        poison = (; unit=run -> (run.q.M[unit][1] = Inf), global_factor=run -> (run.q.μ[1] = NaN))

        with_station_program(f) do program, ext, py
            for (term, expected) in ((:unit, update), (:global_factor, 1))
                g = station_fixture(; layout...)
                (; t, c, p, ref, run) = g
                foreach(poison[term], (ref, run))
                started = run.iteration

                # The reference: BRM's native iteration.
                native = caught() do
                    for _ in 1:8
                        BRM._brm_svi_numerical_step!(ref, t, c, :exploring)
                    end
                end
                @test native isa BRM.BRMSVINonfiniteError

                refused = caught() do
                    ext._svi_advance(program, py, p, run, c) do step!, _
                        step!(8, :exploring)
                    end
                end
                @test refused isa BRM.BRMSVINonfiniteError
                # The number of an update of a block, as the stop at a narrow factor counts it.
                @test refused.iteration == started + expected - 1
                @test named(refused) == named(native)
                term === :unit && @test named(refused) == [(:unit, unit, named(native)[1][3])]
                term === :global_factor && @test (:global, 0) in [(n[1], n[2]) for n in named(refused)]

                # The iterations before it stand, as in the native run.
                @test run.iteration == started + expected - 1
                @test run.adam.t == ref.adam.t == expected - 1
                @test run.trace ≈ ref.trace
                @test run.q.μ ≈ ref.q.μ nans=true
                @test run.q.ρ ≈ ref.q.ρ
                @test run.adam.m ≈ ref.adam.m
                @test run.unit_entropy ≈ ref.unit_entropy
                for i in 1:g.N
                    @test run.q.M[i] ≈ ref.q.M[i]
                end

                # The refused iteration and the ones after it changed nothing: a
                # run of the iterations before it alone has the same bits.
                h = station_fixture(; layout...)
                poison[term](h.run)
                if expected > 1
                    ext._svi_advance(program, py, h.p, h.run, h.c) do step!, sync!
                        step!(expected - 1, :exploring)
                        sync!(:state)
                    end
                end
                before, after = digest(h.run), digest(run)
                for name in keys(before)
                    @test before[name] == after[name]
                end
            end
        end
    end
end

# @testset "a term that is not finite refuses the iteration" begin
#     check_refusal()
# end
