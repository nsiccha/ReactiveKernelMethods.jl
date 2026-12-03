module StreamingHostTests

using Test
using ReactiveKernelMethods
using ReactiveKernels: @kernel
const RKM = ReactiveKernelMethods

include("../examples/centering_definition.jl")
include("quorum_fixture.jl")

fixture_state(method, key; kwargs...) = centering_state(method; key,
    model_position=[0.3, 1.2, -0.5], control=[0.4], indices=[1],
    window_length=10, n_draws=20, max_windows=6, kwargs...)

@testset "native streaming driver preserves quorum and snapshots" begin
    streamed = example_method(fixture_bindings(); streaming=true)
    full = example_method(fixture_bindings())
    for case in QUORUM_CASES
        expected = [fixture_state(full, k) for k in case.keys]
        run!(expected, full; min_completed=case.min_completed)
        carry = quorum_state([fixture_state(streamed, k) for k in case.keys], streamed;
            min_completed=case.min_completed)
        snapshots = [Dict{Int,Vector{Matrix{Float64}}}() for _ in case.keys]
        callbacks = Int[]
        traces = advance_streaming!(carry; stop=c -> begin
            push!(callbacks, c.rounds)
            for (i, state) in enumerate(c.states)
                n = read!(state, :trace_count)
                if n > 0
                    blocks = get!(Vector{Matrix{Float64}}, snapshots[i], read!(state, :trace_epoch))
                    push!(blocks, read!(state, :draws)[:, 1:n])
                end
                @test read!(state, :mass_prefix_count) == read!(state, :draw_index)
            end
            false
        end)
        @test carry.finished
        @test callbacks == collect(1:carry.rounds)
        @test traces isa Vector{Dict{Int,Matrix{Float64}}}
        for (i, (actual, wanted)) in enumerate(zip(carry.states, expected))
            @test Set(keys(traces[i])) == Set(keys(snapshots[i]))
            for (epoch, blocks) in snapshots[i]
                @test traces[i][epoch] == reduce(hcat, blocks)
            end
            for name in (:key, :phase, :restarts, :draw_index, :sampling_divergences, :control)
                @test isequal(read!(actual, name), read!(wanted, name))
            end
            @test first(read!(actual, :verdict)) == first(read!(wanted, :verdict))
            count = read!(actual, :draw_index)
            if count > 0
                @test traces[i][read!(actual, :restarts)] == read!(wanted, :draws)[:, 1:count]
            end
            retained = deepcopy(traces[i])
            fill!(read!(actual, :draws), -999.0)
            @test traces[i] == retained
        end
        if case.name == "restart"
            @test size(traces[2][0], 2) == 10
            @test size(traces[2][1], 2) == 20
        end
        # A finished carry returns the same typed empty result without a callback.
        @test advance_streaming!(carry; stop=_ -> error("finished callback")) ==
            [Dict{Int,Matrix{Float64}}() for _ in case.keys]
    end

    stopped = quorum_state([fixture_state(streamed, 1)], streamed)
    traces = advance_streaming!(stopped; stop=c -> any(read!(s, :trace_count) > 0 for s in c.states))
    @test !stopped.finished
    @test size(traces[1][0], 2) == 10
    @test traces[1][0] == read!(stopped.states[1], :draws)[:, 1:10]
    # Prefix history is local to one invocation: preserve the existing refusal
    # when continuing a partially retained epoch without its prior prefix.
    @test_throws ArgumentError advance_streaming!(stopped)
end

end # module
