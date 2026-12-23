module ResolverMethodSignatures

using Test, LinearAlgebra, ReactiveKernelMethods
const R = ReactiveKernelMethods

@testset "fixed-metric NUTS entry signatures" begin
    for (rule, metric, T) in ((:blackjax, :dense, Float32), (:dynamichmc, :diagonal, Float64))
        calls = Ref(0)
        target = BlackBoxKernel(:eval; native=NativeBinding((q, c) -> begin
            calls[] += 1
            (-dot(q, q) / 2, -q)
        end), jax=JAXBinding("fixture", "value_and_gradient"))
        for record in (false, true), cached in (false, true)
            method = reactive_nuts_method(; rule, metric, float_type=T, value_and_gradient=target,
                record_leaves=record, randomness=nuts_randomness(:injected))
            program = resolve_method(method; valid=nuts_inputs(method; cached), outputs=nuts_outputs(method))
            sites = [s.regions for s in resolved_kernel_sites(program) if s.kernel === :eval]
            # The target is evaluated at one place, in the body of the loop over the
            # states of a half in the body of the loop over doublings, under no
            # condition, and before both loops without a cache.
            @test length(sites) == 2 - cached
            @test cached || first(sites) == ()
            @test map(first, last(sites)) == (:while_body, :while_body)
            @test first(last(sites)) == (:while_body => :expanding)
            for depth in (0, 1, 3)
                q = zeros(T, 2)
                key = (T[1, 0.5], Bool[true, false, true], zeros(T, 7), zeros(T, 3))
                mass = metric === :dense ? Matrix{T}(I, 2, 2) : ones(T, 2)
                cache = cached ? (; logdensity=zero(T), gradient=-q) : (;)
                state = reactive_nuts_state(method; position=q, key, control=(), step_size=T(0.125),
                    inverse_mass=mass, max_depth=depth, cache...)
                calls[] = 0
                result = run_resolved(program, resolved_inputs(program, state)...)
                resolved_calls = calls[]
                calls[] = 0
                run!(state, method)
                @test isequal(result, map(n -> read!(state, n), program.outputs))
                @test resolved_calls == calls[] == 2^depth - 1 + !cached
            end
        end
    end
end

end
