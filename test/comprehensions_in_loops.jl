# A comprehension over the calls of a method, in a loop over columns, where each call reads the column of the round. The
# build needs the shape of one result to stack them, and has it from the array that the round reads. The expected values
# are those of the same lines in plain Julia.
module TestComprehensionsInLoops

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

@kernel folds(data, sums, rows) = begin
    cell(x, shift) = begin
        moved = x .+ shift
        return (; total=sum(moved), moved)
    end
    each_column!(; shifts) = begin
        for k in axes(data, 2)
            cells = [cell(data[:, k], shifts[j]) for j in eachindex(shifts)]
            sums[:, k] = [c.total for c in cells]
            rows[:, :, k] = stack(c.moved for c in cells)
        end
    end
    chosen!(; shifts, order) = begin
        for k in eachindex(order)
            i = order[k]
            x = data[:, i]
            cells = [cell(x, shifts[j]) for j in eachindex(shifts)]
            sums[:, k] = [c.total for c in cells]
            rows[:, :, k] = stack(c.moved for c in cells)
        end
    end
end

const DATA = [1.0 10.0; 2.0 20.0; 3.0 30.0]
const SHIFTS = [0.5, 1.5, 2.5, 3.5]
given(data, shifts) = (; data, sums=zeros(length(shifts), size(data, 2)), rows=zeros(size(data, 1), length(shifts), size(data, 2)), shifts)
expected(data, shifts) = (; sums=[sum(data[:, k] .+ s) for s in shifts, k in axes(data, 2)],
    rows=[data[i, k] + s for i in axes(data, 1), s in shifts, k in axes(data, 2)])
const CASES = ["each_column" => (compile_state_transition(folds, :each_column!, given(DATA, SHIFTS); outputs=(:sums, :rows)),
        Tuple(expected(DATA, SHIFTS))),
    "chosen" => (compile_state_transition(folds, :chosen!, (; given(DATA, SHIFTS)..., order=[2, 1]); outputs=(:sums, :rows)),
        Tuple(expected(DATA[:, [2, 1]], SHIFTS)))]

@testset "$name" for (name, (s, want)) in CASES
    @test Tuple(run!(s)) == want
    @test Tuple(transition!(prepare_julia(s))) == want
end
@testset "JAX" begin
    Main.JAXOfCases.test_jax(CASES...)
end
@testset "built at another size" begin
    data, shifts = [1.0 2.0 3.0; 4.0 5.0 6.0], [0.25, 0.75]
    s = compile_state_transition(folds, :each_column!, given(data, shifts); outputs=(:sums, :rows))
    @test Tuple(run!(s)) == Tuple(transition!(prepare_julia(s))) == Tuple(expected(data, shifts))
end

end
