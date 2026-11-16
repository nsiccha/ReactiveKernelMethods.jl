include("../examples/centering_definition.jl")

function fixture_bindings()
    init = BlackBoxKernel(:sampler_init;
        native=NativeBinding((key, q, c, n) -> (copy(q), 0)),
        jax=JAXBinding("rkm_blackjax", "sampler_init"))
    step = BlackBoxKernel(:sampler_step;
        native=NativeBinding(function (key, state, control, adapting, at_end)
            q = state[1] + [0.1sin(key), 0.03cos(key), 0.05sin(key/2)]
            g = [-q[1] + 0.1q[2]^2, -q[2], -q[3]]
            (key + 1, (q, state[2] + 1), q, g, key % 3 == 0)
        end), jax=JAXBinding("rkm_blackjax", "sampler_step"))
    (; init, step)
end

@testset "adaptive window method" begin
    method = example_method(fixture_bindings())
    initial = [0.3, 1.2, -0.5]
    state = centering_state(method; key=1, model_position=initial, control=[0.4],
        indices=[1], n_windows=2, window_length=5, n_draws=4)
    run!(state, method)
    @test initial == [0.3, 1.2, -0.5]
    @test read!(state, :key) == 20
    @test read!(state, :sampler_state)[2] == 9 # Reset at both frame changes.
    @test !read!(state, :adapting)
    @test read!(state, :warmup_divergences) == 5 # All three windows, keys 1:15.
    @test read!(state, :sampling_divergences) == 1 # Keys 16:19.
    @test all(isfinite, read!(state, :draws))
    @test all(c -> c in 0:0.1:1, read!(state, :control_history))
    draws = copy(read!(state, :draws))
    final_control = copy(read!(state, :control))
    assign!(state, :control, [0.3])
    @test !isvalid(state, :sampler_state)
    @test !isvalid(state, :accumulator)
    @test isvalid(state, :draws)
    @test read!(state, :draws) == draws

    for (windows, retained) in ((0, 4), (2, 0), (0, 0))
        empty_state = centering_state(method; key=1, model_position=initial,
            control=[0.4], indices=[1], n_windows=windows, window_length=5,
            n_draws=retained)
        run!(empty_state, method)
        @test read!(empty_state, :key) == 1 + 5(windows + 1) + retained
        @test size(read!(empty_state, :draws)) == (3, retained)
        @test size(read!(empty_state, :control_history)) == (1, windows)
        windows == 0 && @test read!(empty_state, :control) == [0.4]
    end

    write(joinpath(@__DIR__, "..", "generated", "adaptive_centering.py"), jax_source(method))
    for (name, value) in (("draws", draws), ("controls", read!(state, :control_history)))
        open(joinpath(@__DIR__, "generated", name * ".csv"), "w") do io
            for row in eachrow(value)
                println(io, join(row, ','))
            end
        end
    end
end
