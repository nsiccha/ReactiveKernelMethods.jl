# A read and a write at a list of indices, `x[rows]` and `x[rows] = y`, in a loop whose round decides which list it is:
# `rows` is a column of a table, at the number of the round or at an entry of another list. Such a line takes entries one
# after another, and the build has to see that `rows` is a list and no single index. The expected values are those of the
# same lines in plain Julia.
module TestIndicesInLoops

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))

@kernel double(a) = begin
    value = 2 .* a
end
@kernel picks(table, order, out) = begin
    read!(; x) = begin
        for k in eachindex(order)
            rows = table[:, order[k]]
            out[:, k] = x[rows]
        end
    end
    # The same read as an argument of a kernel, and a write at the list.
    moved!(; x) = begin
        for k in eachindex(order)
            around = x .+ 1
            rows = table[:, order[k]]
            around[rows] = double(around[rows])
            out[:, k] = around
        end
    end
    # The rows of a matrix, by the number of the round itself.
    of_matrix!(; A) = begin
        for k in axes(table, 2)
            rows = table[:, k]
            part = A[rows, :]
            part[rows, :] = A[rows, :]
            out[:, k] = vec(sum(part; dims=2))
        end
    end
end

const TABLE, ORDER, X = [1 3 2; 4 2 1], [3, 1], [1.0, 2.0, 3.0, 4.0]
const SMALL, A = [1 2 1; 2 1 1], [1.0 2.0; 10.0 20.0]
function moved(x, table, order)
    stack(order) do i
        around = x .+ 1
        around[table[:, i]] = 2 .* around[table[:, i]]
        around
    end
end
function of_matrix(a, table)
    stack(axes(table, 2)) do k
        part = a[table[:, k], :]
        part[table[:, k], :] = a[table[:, k], :]
        vec(sum(part; dims=2))
    end
end
const GIVEN = (; table=TABLE, order=ORDER, x=X)
const CASES = Pair{String,Any}[
    "read" => (() -> compile_state_transition(picks, :read!, (; GIVEN..., out=zeros(2, 2)); outputs=(:out,)),
        stack(i -> X[TABLE[:, i]], ORDER)),
    "moved" => (() -> compile_state_transition(picks, :moved!, (; GIVEN..., out=zeros(4, 2)); outputs=(:out,)),
        moved(X, TABLE, ORDER)),
    "of_matrix" => (() -> compile_state_transition(picks, :of_matrix!, (; table=SMALL, order=ORDER, A, out=zeros(2, 3));
        outputs=(:out,)), of_matrix(A, SMALL))]

@testset "$name" for (name, (build, want)) in CASES
    s = build()
    @test only(Tuple(run!(s))) == want
    @test only(Tuple(transition!(prepare_julia(s)))) == want
end
@testset "JAX" begin
    Main.JAXOfCases.test_jax((name => (build(), (want,)) for (name, (build, want)) in CASES)...)
end

end
