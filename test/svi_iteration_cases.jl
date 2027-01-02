# The check that a term that is not finite refuses the iteration of
# src/svi_iteration.jl. Not included by test/runtests.jl, and never run: it
# goes into test/brm_svi_iteration.jl, whose fixtures it uses, when the text
# builds. That file compares the device program with BRM's native iteration
# within the tolerances it states. Equal digits with the program before this
# text are no condition of a landing (decided on 23 December).
#
# What the text needs of an update is in test/svi_iteration_syntax.jl.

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
