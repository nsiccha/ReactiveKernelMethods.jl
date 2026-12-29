# Deterministic public-API capability checks. No chains, fits or RNG calls.
using ReactiveKernels: @kernel, cpp_source
# ReactiveKernels' C++ back end is a package of its own since ReactiveKernels
# 0.2.346, and `cpp_source` stops with an error until it is loaded.
import ReactiveKernelMethods
using ReactiveKernelsCpp
using Test

@kernel vector_control(x::Vector{Float64}, scale::Float64) = begin
    result = sum(x) * scale
end
@kernel joint_result(x::Vector{Float64}) = begin
    value = sum(x)
    gradient = copy(x)
end
@kernel tuple_input(pair::Tuple{Float64,Vector{Float64}}) = begin
    result = pair[1] + sum(pair[2])
end
@kernel matrix_input(bank::Matrix{Float64}, row::Int64) = begin
    result = bank[row, 1]
end
@kernel tuple_carry(x::Vector{Float64}, count::Int64) = begin
    result = begin
        pair = (0.0, x)
        for i in 1:count
            pair = (pair[1] + 1, pair[2])
        end
        sum(pair[2]) + pair[1]
    end
end

@kernel broadcast_control(x::Vector{Float64}, delta::Float64) = begin
    result = x .+ delta
end

@kernel aggregate_result(x::Vector{Float64}) = begin
    result = (sum(x), copy(x))
end

@kernel checked_repeat(x::Float64, count::Int64) = begin
    result = begin
        if count < 0
            throw(ArgumentError("repeat count must be nonnegative"))
        end
        for i in 1:count
            x += 1
        end
        x
    end
end

function capability(label, spec, want)
    try
        source = cpp_source(spec;want,name=Symbol(label),runtime=:portable)
        println(label, ": emitted ", sizeof(source), " bytes")
        return source
    catch error
        println(label, ": ", sprint(showerror,error))
        return nothing
    end
end

@test !isnothing(capability("vector_control",vector_control,:result))
capability("joint_result",joint_result,(:value,:gradient))
capability("tuple_input",tuple_input,:result)
capability("matrix_input",matrix_input,:result)
capability("tuple_carry",tuple_carry,:result)
capability("broadcast_control",broadcast_control,:result)
capability("aggregate_result",aggregate_result,:result)
capability("checked_repeat",checked_repeat,:result)
