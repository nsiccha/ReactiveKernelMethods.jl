module TestJAXMixedRanges

using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable
import ReactiveKernels as RK

@traceable frame(control, data) = (; control, data)
@traceable wrap(fc) = (; frame=fc)
@traceable function range_sum(x, r)
    total = 0.0
    for i in r
        total += x[i]^2
    end
    total
end
RK.@kernel target(x, data) = begin
    modes = data.modes
    r = 1:prod(modes)
    value = range_sum(x, r)
end
@traceable framed_sum(x, fc) = target(x, fc.data) + fc.control
@traceable wrapped_sum(x, wrapped) = framed_sum(x, wrapped.frame)
@traceable basis(fc) = (fc.data.modes, fc.control)
RK.@kernel unpacked_target(x, fc) = begin
    prepared = basis(fc)
    (modes, offset) = prepared
    r = 1:prod(modes)
    value = range_sum(x, r) + offset
end
@traceable unpacked_sum(x, fc) = unpacked_target(x, fc)

@kernel phase(x) = begin
    n = length(x)
end
@kernel mixed!(s, data, control) = begin
    fc = frame(control, data)
    value = framed_sum(s.x, fc)
    return value
end
@kernel nested!(s, data, control) = begin
    fc = frame(control, data)
    wrapped = wrap(fc)
    value = wrapped_sum(s.x, wrapped)
    return value
end
@kernel unpacked!(s, data, control) = begin
    fc = frame(control, data)
    value = unpacked_sum(s.x, fc)
    return value
end
@kernel repeated!(s, data, control) = begin
    total = 0.0
    i = 0
    while i < 2
        fc = frame(control, data)
        value = framed_sum(s.x, fc)
        total += value
        control += 1.0
        i += 1
    end
    return total, control
end

@testset "Prepared integer-array ranges through mixed records" begin
    x = collect(1.0:8.0)
    data = (; modes=[2, 3])
    inputs = (; x, data, control=1.5)
    hints = (; fc=frame(inputs.control, data), wrapped=wrap(frame(inputs.control, data)), value=0.0)
    mktempdir() do dir
        for (name, update, outputs) in (("mixed", mixed!, (:value,)),
                                      ("nested", nested!, (:value,)),
                                      ("unpacked", unpacked!, (:value,)),
                                      ("repeated", repeated!, (:total, :control)))
            sampler = compile_state_transition(phase, update, inputs; hints, outputs)
            source = jax_source(sampler; data=(:data,))
            write(joinpath(dir, name * ".py"), source)
            native = prepare_julia(sampler; data=(:data,))
            # Same shape with different values, a different length, an empty
            # range and an empty modes array (whose product is one).
            for modes in ([2, 3], [2, 2], [2, 2, 2], [0, 3], Int[]), control in (1.5, -2.0)
                dataset = (; modes)
                expected = sum(abs2, x[1:prod(modes)]) + control
                want = name == "repeated" ? (; total=2expected + 1, control=control + 2) : (; value=expected)
                @test run!(sampler; data=dataset, control) == want
                @test transition!(native; data=dataset, control) == want
                @test x == collect(1.0:8.0)
                @test data.modes == [2, 3]
            end
        end
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to check mixed-record ranges under JAX"
        else
            @test success(pipeline(`$python -B $(joinpath(@__DIR__, "jax_mixed_ranges.py")) $dir`; stdout, stderr))
        end
    end
end
end
