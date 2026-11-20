module ResolverMethodSignatures

using Test, LinearAlgebra, ReactiveKernelMethods
const R = ReactiveKernelMethods

include("quorum_fixture.jl")
include("../examples/centering_definition.jl")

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
            leaf = (:while_body => :expanding, :while_body => :integrating)
            @test sites == (cached ? [leaf] : [(), leaf])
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

# Some loop predicates are first observed inside an ordered warm-up step.
# On these entry signatures, accept exact resolution or the documented
# quantity-and-site diagnostic. Refuse partial or speculative schedules.
function compare_or_locate(method, state, quantity)
    outputs = (:phase, :draw_index, :key)
    program = try
        resolve_method(method, state; outputs)
    catch err
        err isa ArgumentError || rethrow()
        @test occursin("validity of $quantity depends on the incoming path at method/", err.msg)
        @test occursin("Repeat", err.msg)
        return
    end
    result = run_resolved(program, resolved_inputs(program, state)...)
    run!(state, method)
    @test isequal(result, map(n -> read!(state, n), outputs))
end

@testset "cold warm-up loop diagnostics" begin
    b = fixture_bindings()
    q = [0.1, 0.2, 0.3]
    fixed = fixed_shared_method(; sampler_init=b.init, sampler_step=b.step, sampler_tuning=b.tuning)
    s = fixed_state(fixed; key=1, sampling_key=2, model_position=q, warmup=5, segment_draws=2, n_draws=3)
    compare_or_locate(fixed.method, s, :window_end)

    adaptive = example_method(b)
    s = centering_state(adaptive; key=1, model_position=q, control=[0.4], indices=[1],
        window_length=5, n_draws=3)
    compare_or_locate(adaptive.method, s, :current_model)
end

end
