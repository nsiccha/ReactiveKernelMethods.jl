# Cases for src/svi_iteration.jl. Not included by test/runtests.jl, and never
# run: they state what the text is meant to do, and need parts of the front end
# that do not exist yet (the end of src/svi_iteration.jl lists them).
#
# The check that the text computes what the hand-written Python computed is
# not here. It is test/brm_svi_iteration.jl as it stands, which compares the
# device program with BRM's native iteration, together with the digests it
# writes under RKM_SVI_STATE_BITS: the program generated from the text has to
# write the file that the Python wrote.
#
# Part 1 goes into test/update_syntax.jl: the module's kernels into
# `UpdateSyntax`, the cases into `cases`. Part 2 goes into
# test/brm_svi_iteration.jl, whose fixtures it uses.

# ---- Part 1: what the text needs of an update ------------------------------

module SVIIterationSyntax
using ReactiveKernelMethods: @kernel

# A list of parts that is fixed when the method is built. The parts have
# different lengths, so the build unrolls the loop. A part can be skipped on a
# value that the update is given.
@kernel ensemble(parts, total) = begin
    grow!(; steps, on) = begin
        for (n, part) in enumerate(parts)
            on[n] || continue
            part.x = part.x .+ steps[n]
            total += sum(part.x)
        end
    end
    # One value per part, collected by a map over the list and read afterwards.
    last!() = begin
        sizes = map(part -> length(part.x), parts)
        total = sum(part.x[size] for (part, size) in zip(parts, sizes))
    end
end

# A state with an update that returns a value.
@kernel counter(count, sum) = begin
    add!(; x) = begin
        count += 1
        sum += x
        return count
    end
end

# A state that is built inside an update, stepped by its own update and read
# afterwards. It lives for one pass of the loop.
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

# An update that steps a part of its own state.
@kernel tally(positive, negative) = begin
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
end

# A list of records compares part by part (`isapprox_record` of
# test/update_syntax.jl), and is written to Python part by part.
isapprox_record(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(isapprox_record, a, b))
_python(x::Tuple) = "($(join(map(_python, x), ",")),)"
_python_output(x::Tuple) = "($(join(map(_python_output, x), ", ")),)"

# name => (compiled transition, expected outputs, target calls), for `cases`.
function svi_iteration_syntax_cases(owned)
    S = SVIIterationSyntax
    parts = ((; x=[1.0, 2.0]), (; x=[3.0]), (; x=[4.0, 5.0, 6.0]))
    empty = (; count=0, sum=0.0)
    [
        # Part 1 becomes [1.5, 2.5], part 2 is skipped, part 3 becomes [3, 4, 5]: 4 + 12.
        "list_of_parts" => (owned(S.ensemble, :grow!, (; parts, total=0.0, steps=[0.5, 1.0, -1.0],
            on=[true, false, true]), (:parts, :total)),
            (((; x=[1.5, 2.5]), (; x=[3.0]), (; x=[3.0, 4.0, 5.0])), 16.0), 0),
        # The last entries: 2 + 3 + 6.
        "map_over_parts" => (owned(S.ensemble, :last!, (; parts, total=0.0), (:total,)), (11.0,), 0),
        # The columns [1, 3] and [2, 6].
        "state_in_update" => (owned(S.single, :fold!, (; means=[0.0, 0.0], rows=[1.0 2.0; 3.0 6.0]), (:means,)),
            ([2.0, 4.0],), 0),
        # 1 + 3 + 5 on one side, -2 - 4 on the other.
        "update_of_part" => (owned(S.tally, :feed!, (; positive=empty, negative=empty,
            xs=[1.0, -2.0, 3.0, -4.0, 5.0]), (:positive, :negative)),
            ((; count=3, sum=9.0), (; count=2, sum=-6.0)), 0),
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
