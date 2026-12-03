module DenseArithmeticTests

using Test, ReactiveKernelMethods
using ReactiveKernels: @kernel
import ReactiveKernelMethods as R

# Multiple outputs retain the real RK prepared-call path in RKM's driver.
@kernel dense_results(a, b, c, d) = begin
    sum2 = a + b
    sum3 = a + b + c
    sum4 = a + b + c + d
    difference = a - b
end

@testset "Dense arithmetic retains owned state and caller destinations" begin
    names = (:a, :b, :c, :d)
    results = (:sum2, :sum3, :sum4, :difference)
    graph = MethodGraph(Quantity[Quantity(n) for n in (names..., results..., :saved)])
    kernel = PureKernel(dense_results; have=names, want=results)
    body = R.ResolvedSequence(
        R.ResolvedCall(results, kernel, names),
        R.ResolvedPublish((:saved,), (:sum2,)),
        R.ResolvedCall(results, kernel, (:sum2, :b, :c, :d)))
    method = R.ResolvedMethod(graph, names, (results..., :saved), body)

    for T in (Float32, Float64), dims in ((3,), (2, 3), (2, 1, 2), (0, 2))
        args = ntuple(i -> fill(T(i), dims), 4)
        original = deepcopy(args)
        examples = merge(NamedTuple{names}(args),
            NamedTuple{(results..., :saved)}(ntuple(_ -> first(args), 5)))
        workspace = prepare_julia(method, examples)
        @test !isempty(workspace.kernels)
        destinations = ntuple(_ -> similar(first(args)), 5)
        a, b, c, d = args
        first_sum = a + b
        expected = (first_sum + b, first_sum + b + c,
            first_sum + b + c + d, first_sum - b, first_sum)
        result = transition!(workspace, destinations, nothing, args...)
        @test result == run_resolved(method, args...) == expected
        @test all(result[i] === destinations[i] for i in eachindex(result))
        @test args == original

        # A second call uses fresh output storage; the previous published
        # values must survive reuse of every prepared kernel and state bank.
        retained = deepcopy(result)
        changed = ntuple(i -> args[i] .+ T(2), 4)
        second_destinations = map(similar, destinations)
        second = transition!(workspace, second_destinations, nothing, changed...)
        @test second == run_resolved(method, changed...)
        @test all(second[i] === second_destinations[i] for i in eachindex(second))
        @test result == retained
        @test args == original
        @test changed == ntuple(i -> original[i] .+ T(2), 4)

        if !isempty(a)
            @test_throws ArgumentError transition!(workspace,
                (a, Base.tail(destinations)...), nothing, args...)
        end
    end
end

end
