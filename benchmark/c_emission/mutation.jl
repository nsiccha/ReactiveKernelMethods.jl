# Minimal RK composition correctness reproduction. No RKM implementation or
# sampler execution is involved. Keep this separate from accepted tests.
using ReactiveKernels: @kernel, prepare

@kernel child_pair(x, y) = begin
    result = 10x + y
end

@kernel inline_swap(x::Float64, y::Float64, count::Int64) = begin
    result = begin
        for i in 1:count
            first = y
            second = x
            x = first
            y = second
        end
        10x + y
    end
end

@kernel child_swap(x::Float64, y::Float64, count::Int64) = begin
    result = begin
        for i in 1:count
            first = y
            second = x
            x = first
            y = second
        end
        child_pair(x, y)
    end
end

direct = prepare(inline_swap; want=:result)
composed = prepare(child_swap; want=:result)
for count in 0:4
    expected, actual = direct(1.0,2.0,count), composed(1.0,2.0,count)
    println((; count, expected, actual, agrees=expected==actual))
end
