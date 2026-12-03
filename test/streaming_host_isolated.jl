# Run with Julia's standard library only. This loads the exact host driver,
# substituting deterministic producers/judging for the RK compiler and sampler.
# Package integration remains covered separately by streaming_host.jl.
module IsolatedStreamingHostTests
using Test
import Base: read!

struct HostMethod
    method::Function
end
mutable struct QuorumState
    states::Vector{Dict{Symbol,Any}}
    method::HostMethod
    rounds::Int
    finished::Bool
    admitted::Bool
    limit::Int
    events::Vector{Symbol}
end
read!(state::Dict, key) = state[key]
assign!(state, key, value) = (state[key] = value)
run!(state, method) = method(state)
_between!(state, method) = (state[:between] += 1)
function _judge!(carry, settle)
    push!(carry.events, :judge)
    carry.admitted = carry.rounds >= carry.limit
    carry
end
function _settle!(carry)
    push!(carry.events, :settle)
    carry.finished = carry.admitted
    carry
end

const source_path = joinpath(@__DIR__, "..", "src", "streaming.jl")
source = read(source_path, String)
firstline = findfirst("function advance_streaming!(carry::QuorumState;", source)
isnothing(firstline) && error("native streaming entry point missing")
include_string(@__MODULE__, source[first(firstline):end], source_path)

function host_carry(::Type{T}=Float64; rounds=7, dimension=3, chains=2,
        widths=(2, 0, 1), epoch_rounds=3, malformed=false, resize=false) where {T}
    capacity = maximum(widths)
    states = [Dict{Symbol,Any}(:round => 0, :between => 0, :chain => i,
        :trace_prefix => zeros(T, capacity), :draws => zeros(T, dimension, capacity),
        :draw_index => 0, :trace_epoch => 0) for i in 1:chains]
    produce = function (state)
        round = state[:round] + 1
        epoch = (round - 1) ÷ epoch_rounds
        start = state[:trace_epoch] == epoch ? state[:draw_index] : 0
        n = widths[mod1(round, length(widths))]
        if resize && round == 2
            state[:draws] = zeros(T, dimension + 1, capacity)
        end
        for j in 1:capacity, i in axes(state[:draws], 1)
            state[:draws][i, j] = T(1000epoch + 100state[:chain] + start + j + i / 100)
        end
        for j in 1:capacity
            state[:trace_prefix][j] = T(start + j)
        end
        state[:round], state[:trace_count] = round, n
        state[:trace_start] = malformed && round == 2 ? start + 1 : start
        state[:trace_epoch] = state[:restarts] = epoch
        state[:draw_index] = start + n
    end
    QuorumState(states, HostMethod(produce), 0, false, false, rounds, Symbol[])
end

function observed_run(driver, carry; stop_round=typemax(Int))
    callbacks = Int[]
    expected = [Dict{Int,Matrix{eltype(s[:draws])}}() for s in carry.states]
    result = driver(carry; stop=c -> begin
        @test last(c.events) == :settle
        push!(callbacks, c.rounds)
        for (i, state) in enumerate(c.states)
            n, epoch, count = state[:trace_count], state[:trace_epoch], state[:draw_index]
            @test state[:between] == c.rounds
            @test state[:mass_prefix_count] == count
            endpoints = zeros(eltype(state[:trace_prefix]), 21)
            batch = max(1, count ÷ 20)
            for b in 0:min(20, count ÷ batch)
                endpoints[b + 1] = b * batch
            end
            @test state[:mass_prefix] == endpoints
            if n > 0
                columns = [1000epoch + 100i + j + k / 100
                    for k in axes(state[:draws], 1), j in 1:count]
                expected[i][epoch] = columns
            end
            # Overwrite the producer buffer after the round was accepted.
            fill!(state[:draws], NaN)
        end
        c.rounds == stop_round
    end)
    @test result == expected
    @test result isa Vector{Dict{Int,Matrix{eltype(carry.states[1][:trace_prefix])}}}
    @test callbacks == collect(1:carry.rounds)
    result
end

@testset "exact host source: epochs, snapshots, endpoints and stop" begin
    for T in (Float32, Float64), dimension in (0, 1, 3)
        observed_run(advance_streaming!, host_carry(T; dimension))
        carry = host_carry(T; dimension)
        observed_run(advance_streaming!, carry; stop_round=2)
        @test !carry.finished
        @test_throws ArgumentError advance_streaming!(carry)
    end
    observed_run(advance_streaming!, host_carry(rounds=15, widths=(3, 2), epoch_rounds=20))
    carry = host_carry(widths=(0,))
    @test all(isempty, advance_streaming!(carry))
    @test carry.finished
    @test all(isempty, advance_streaming!(carry; stop=_ -> error("finished callback")))
    @test_throws ArgumentError advance_streaming!(host_carry(widths=(2,), malformed=true))
    mismatched = host_carry(widths=(2,), resize=true)
    callbacks = Int[]
    error = try
        advance_streaming!(mismatched; stop=c -> (push!(callbacks, c.rounds); false))
    catch e
        e
    end
    @test error isa DimensionMismatch
    @test sprint(showerror, error) ==
        "DimensionMismatch: number of rows of each array must match (got (3, 4))"
    @test callbacks == [1]
end

function allocated_trace(driver, rounds)
    carry = host_carry(; rounds, dimension=64, chains=1, widths=(64,), epoch_rounds=rounds)
    @allocated driver(carry)
end

@testset "host allocations grow with output size" begin
    allocated_trace(advance_streaming!, 2)
    small = allocated_trace(advance_streaming!, 32)
    large = allocated_trace(advance_streaming!, 128)
    @info "native trace allocated bytes" rounds=(32, 128) bytes=(small, large)
    @test large < 6small
end

end # module
