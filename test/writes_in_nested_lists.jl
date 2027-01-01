# A tuple in a tuple, or in a named tuple, whose entries a loop over `zip` writes. Whoever reads the whole after that, the
# caller or a later line, has to find what was written. Up to 0.1.104 the whole came back as it was given.
module TestWritesInNestedLists

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

include("jax_of_cases.jl")
using .JAXOfCases: test_jax

@kernel nested(rows, total) = begin
    entries!() = begin
        for (row,) in zip(rows)
            for (x,) in zip(row)
                total += sum(x)
                x .= x .- 1
            end
        end
    end
    fields!() = begin
        for (row,) in zip(rows)
            for (x, by) in zip(row.items, row.steps)
                x .= x .+ by
            end
        end
    end
    one!() = begin
        for (x,) in zip(rows.items)
            x .= 2 .* x
        end
        total = rows.scale
    end
    # A later line of the same method reads what an earlier one wrote.
    again!() = begin
        for pass in 1:2
            for (row,) in zip(rows)
                for (x,) in zip(row)
                    x .= x .+ 1
                    total += sum(x)
                end
            end
        end
    end
    # Entries that are records, two levels down.
    deep!() = begin
        for (row,) in zip(rows)
            for (x,) in zip(row)
                x.a = x.a .* x.b
                total += sum(x.a)
            end
        end
    end
end

# The same in plain Julia on copies: the expected values.
entries(rows) = (map(row -> map(x -> x .- 1, row), rows), sum(row -> sum(sum, row), rows))
fields(rows) = (map(row -> (; items=map((x, by) -> x .+ by, row.items, row.steps), row.steps), rows), 0.0)
one(rows) = ((; items=map(x -> 2 .* x, rows.items), rows.scale), rows.scale)
function again(rows)
    once = map(row -> map(x -> x .+ 1, row), rows)
    twice = map(row -> map(x -> x .+ 1, row), once)
    twice, sum(row -> sum(sum, row), once) + sum(row -> sum(sum, row), twice)
end
function deep(rows)
    new = map(row -> map(x -> (; a=x.a .* x.b, x.b), row), rows)
    new, sum(row -> sum(x -> sum(x.a), row), new)
end

const ROWS = (([1.0, 2.0], [4.0]), ([5.0],))
const CASES = (
    (:entries!, ROWS, entries),
    (:fields!, ((; items=([1.0, 2.0], [4.0]), steps=(0.5, 1.0)), (; items=([5.0],), steps=(3.0,))), fields),
    (:one!, (; items=([1.0, 2.0], [4.0], [5.0]), scale=3.0), one),
    (:again!, ROWS, again),
    (:deep!, (((; a=[1.0, 2.0], b=3.0), (; a=[4.0], b=0.5)), ((; a=[5.0], b=2.0),)), deep))
built(method, rows) = compile_state_transition(nested, method, (; rows, total=0.0); outputs=(:rows, :total))

@testset "$method" for (method, rows, plain) in CASES
    s, expected = built(method, rows), plain(rows)
    @test Tuple(run!(s)) == expected
    @test Tuple(transition!(prepare_julia(s))) == expected
    # The values that the caller gave are as they were.
    @test built(method, rows).inputs.rows == rows
end
@testset "JAX" begin
    test_jax((chop(string(method)) => (built(method, rows), plain(rows)) for (method, rows, plain) in CASES)...)
end

end
