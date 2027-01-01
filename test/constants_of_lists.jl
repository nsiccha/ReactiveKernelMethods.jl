# `constants` can fix fields of the named tuples in a tuple, one table for each: `constants=(; parts=((; wide=true), (; wide=false)))`
# fixes `wide` of each part, and the other fields of the input `parts` stay values of the run. Each value below is that of
# the same lines in plain Julia, written down by hand.
module TestConstantsOfLists

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

@kernel listed(parts, values, a) = begin
    # A branch, and a name of a value, that differ from part to part.
    add!() = begin
        for (part,) in zip(parts)
            if part.wide
                a += sum(part.x)
            else
                a += values[part.of]
            end
        end
    end
    # An entry by its place, and a loop over two lists.
    first_of!() = begin
        part = parts[1]
        a += part.wide ? 100.0 : sum(part.x)
    end
    weighed!(weights) = begin
        for (part, weight) in zip(parts, weights)
            a += part.wide ? weight * sum(part.x) : weight
        end
    end
    # The run writes a field that is not fixed.
    double!() = begin
        for (part,) in zip(parts)
            part.x = 2 .* part.x
        end
    end
end
# A list in a table, with a list of integers in each entry: `plan.blocks[b].families`.
@kernel nested(plan, a) = begin
    count!() = begin
        for (block,) in zip(plan.blocks)
            a += length(block.families) == 2 ? sum(block.w) : 0.0
        end
    end
end

const PARTS = ((; wide=true, x=[1.0, 2.0]), (; wide=false, x=[5.0]), (; wide=true, x=[7.0]))
# The name `of` is a field of the tables alone: no value of the run is a `Symbol`.
const FIXED = ((; wide=true, of=:low), (; wide=false, of=:high), (; wide=true, of=:low))
const INPUTS = (; parts=PARTS, values=(; low=0.5, high=30.0), a=1.0)
build(method, inputs=INPUTS; outputs=(:a,), constants=(; parts=FIXED)) =
    compile_state_transition(listed, method, inputs; outputs, constants)
both(s; kw...) = (only(run!(s; kw...)), only(transition!(prepare_julia(s); kw...)))

@testset "fields of each entry of a tuple" begin
    @test both(build(:add!)) == (41.0, 41.0)
    @test both(build(:first_of!)) == (101.0, 101.0)
    @test both(build(:weighed!, (; INPUTS..., weights=(2.0, 3.0, 4.0)))) == (38.0, 38.0)
    # The fields that are not fixed are values of the run.
    moved = ((; PARTS[1]..., x=[10.0, 20.0]), PARTS[2], PARTS[3])
    @test both(build(:add!); parts=moved) == (68.0, 68.0)
end

@testset "a write to a field that is not fixed" begin
    for parts in both(build(:double!; outputs=(:parts,), constants=(; parts=map(p -> (; p.wide), PARTS))))
        @test map(p -> p.wide, parts) == (true, false, true)
        @test map(p -> p.x, parts) == ([2.0, 4.0], [10.0], [14.0])
    end
end

@testset "a list in a table" begin
    plan = (; blocks=((; families=(1, 2), w=[1.0, 2.0]), (; families=(2,), w=[4.0])))
    s = compile_state_transition(nested, :count!, (; plan, a=1.0); outputs=(:a,),
        constants=(; plan=(; blocks=map(b -> (; b.families), plan.blocks))))
    @test both(s) == (4.0, 4.0)
end

@testset "refused: $words" for (constants, words) in (
        ((; parts=FIXED[1:2]), ("parts", "2", "3")),
        ((; parts=((; wide=false), FIXED[2], FIXED[3])), ("parts[1].wide", "false", "true")))
    said = try
        build(:add!; constants)
        ""
    catch e
        e isa ArgumentError || rethrow()
        sprint(showerror, e)
    end
    @test all(w -> occursin(w, said), words)
end

end
