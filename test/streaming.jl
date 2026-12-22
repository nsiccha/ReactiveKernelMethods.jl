@testset "streaming epochs and unchanged quorum outcomes" begin
    method = example_method(fixture_bindings(); streaming=true)
    full = example_method(fixture_bindings())
    for case in QUORUM_CASES
        expected = [fixture_state(full, k) for k in case.keys]
        run!(expected, full; min_completed=case.min_completed)
        carry = quorum_state([fixture_state(method, k) for k in case.keys], method;
            min_completed=case.min_completed)
        prefixes = [Dict{Int,Vector{Float64}}() for _ in case.keys]
        traces = [Dict{Int,Matrix{Float64}}() for _ in case.keys]
        while !carry.finished
            for (i, state) in enumerate(carry.states)
                run!(state, method.method)
                n, epoch = read!(state, :trace_count), read!(state, :trace_epoch)
                if n > 0
                    prefix = get!(prefixes[i], epoch, [0.0])
                    @test length(prefix) - 1 == read!(state, :trace_start)
                    append!(prefix, read!(state, :trace_prefix)[1:n])
                    trace = get(traces[i], epoch, zeros(3, 0))
                    traces[i][epoch] = hcat(trace, read!(state, :draws)[:, 1:n])
                end
                count = read!(state, :draw_index)
                endpoints = zeros(21)
                if count > 0
                    prefix = prefixes[i][read!(state, :restarts)]
                    size_of_batch = max(1, count ÷ 20)
                    for b in 0:min(20, count ÷ size_of_batch)
                        endpoints[b + 1] = prefix[b * size_of_batch + 1]
                    end
                end
                assign!(state, :mass_prefix, endpoints)
                assign!(state, :mass_prefix_count, count)
            end
            carry.rounds += 1
            ReactiveKernelMethods._settle!(ReactiveKernelMethods._judge!(carry, false))
        end
        @test status.(carry.states) == status.(expected)
        for (i, (actual, wanted)) in enumerate(zip(carry.states, expected))
            for name in (:key, :phase, :restarts, :draw_index, :sampling_divergences, :control)
                @test read!(actual, name) == read!(wanted, name)
            end
            count = read!(actual, :draw_index)
            if count > 0
                @test traces[i][read!(actual, :restarts)] == read!(wanted, :draws)[:, 1:count]
                @test all(isapprox.(read!(actual, :mass), read!(wanted, :mass); rtol=1e-11, nans=true))
            end
        end
        if case.name == "restart"
            @test size(traces[2][0], 2) == 10
            @test size(traces[2][1], 2) == 20
        end
    end
    small = centering_state(method; key=1, model_position=START, control=[0.4], indices=[1], n_draws=20)
    large = centering_state(method; key=1, model_position=START, control=[0.4], indices=[1], n_draws=20000)
    for name in (:draws, :log_densities, :trace_prefix, :sample_moments)
        @test size(read!(small, name)) == size(read!(large, name))
    end
    write(joinpath(@__DIR__, "generated", "streaming_centering.py"), jax_source(method))
end

@testset "streaming mass preserves variable batch boundaries" begin
    for T in (Float32, Float64)
        draws = T[sin(i * 0.4 + j) + j for j in 1:3, i in 1:1001]
        density = T[cos(i * 0.17) - i / 10000 for i in 1:1001]
        for count in (0, 10, 11, 19, 20, 21, 39, 40, 41, 100, 101, 113, 1001)
            moments = zeros(T, 3, ReactiveKernelMethods._STREAM_MOMENTS)
            total = zero(T)
            prefix = T[0]
            # Exercise the authored update on a one-column output buffer.
            for i in 1:count
                result = ReactiveKernelMethods._stream_retained(zeros(T, 3, 1), zeros(T, 1),
                    zeros(T, 1), falses(1), 0, i - 1, count, 0, moments, total,
                    draws[:, i], density[i], false)
                moments, total = result[8:9]
                push!(prefix, total)
            end
            size_of_batch = max(1, count ÷ 20)
            endpoints = zeros(T, 21)
            for b in 0:min(20, count ÷ size_of_batch)
                endpoints[b + 1] = prefix[b * size_of_batch + 1]
            end
            actual = ReactiveKernelMethods._stream_log_mass(moments, total, count, count, endpoints, count)
            expected = ReactiveKernelMethods._log_mass(draws[:, 1:count], density[1:count], count)
            # A chain that still samples is not corrected: its last half is incomplete.
            partial = ReactiveKernelMethods._stream_log_mass(moments, total, count, count + 1, endpoints, count)
            uncorrected = ReactiveKernelMethods._log_mass(hcat(draws, draws), vcat(density, density), count)
            @test all(isapprox.(partial, uncorrected; atol=T === Float32 ? 2e-5 : 1e-12, nans=true))
            @test count <= 10 || actual[1] != partial[1]
            @test all(isapprox.(actual, expected; atol=T === Float32 ? 2e-5 : 1e-12, nans=true))
            if count > 10
                @test_throws ArgumentError ReactiveKernelMethods._stream_log_mass(moments, total, count, count, endpoints, count - 1)
                # Check both sides of each admission boundary, outside the
                # rounding band of the online versus two-pass summaries.
                margin = T === Float32 ? T(2e-4) : T(1e-11)
                for boundary in (:gap, :uncertainty), sign in (-1, 1)
                    gap = (boundary === :gap ? T(25) : 4sqrt(T(2)) * expected[2]) + sign * margin
                    reference = expected[1] + gap
                    verdict = T[0 NaN NaN NaN; 0 NaN NaN NaN]
                    thresholds = T[Inf, 1, boundary === :gap ? 25 : 0]
                    judge(m) = ReactiveKernelMethods._admit(
                        T[4 1 0 m[1] m[2] 1; 4 1 0 reference expected[2] 1],
                        verdict, true, thresholds)[1][:, 1]
                    @test judge(actual) == judge(expected)
                    @test judge(actual)[1] == (sign < 0 ? 2 : 5)
                end
            end
        end
    end
end
