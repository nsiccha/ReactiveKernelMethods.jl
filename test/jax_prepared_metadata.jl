module TestJAXPreparedMetadata
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable

@traceable weights(data) = data.weights
@kernel phase(x) = begin
    n = length(x)
end
@kernel direct!(s, data, control) = begin
    w = weights(data)
    value = sum(abs2, s.x) + control + sum(w)
    return value
end
@kernel branched!(s, data, control, flag) = begin
    w = weights(data)
    value = sum(abs2, s.x) + sum(w)
    if flag
        value += control
    else
        value -= control
    end
    return value
end
# Two different pure kernels in the arms of an `if` on a changing flag each
# return a record holding the run-fixed data, labels included; their results
# join in `jax.lax.cond`, which needs one static-value class per Python
# process (RK 0.1.667, snag jax-source-of-a-5085ed0b).
@traceable framed(control, data) = (; control, data)
@traceable defaulted(data) = (; control=0.0, data)
@traceable from_frame(x, fc) = sum(abs2, x) + fc.control + sum(fc.data.weights)
@kernel joined!(s, data, control, flag) = begin
    if flag
        fc = framed(control, data)
    else
        fc = defaulted(data)
    end
    value = from_frame(s.x, fc)
    return value
end
@kernel counted!(s, data, control, count) = begin
    w = weights(data)
    value = sum(abs2, s.x) + sum(w)
    for i in 1:count
        value += control
    end
    return value
end

@testset "Unused string metadata in run-fixed data" begin
    inputs = (; x=[1.0,2.0], data=(; weights=[3.0,4.0], labels=["a","b"]),
        control=1.5, flag=true, count=3)
    mktempdir() do dir
        for (name, update, fixed) in (("direct", direct!, (:data,)),
                ("branched", branched!, (:data,:flag)),
                ("counted", counted!, (:data,:count)),
                ("joined", joined!, (:data,)))
            hints = name == "joined" ? (; fc=(; control=inputs.control, data=inputs.data), value=0.0) :
                (; w=inputs.data.weights, value=0.0)
            sampler = compile_state_transition(phase, update, inputs; outputs=(:value,), hints)
            write(joinpath(dir, name * ".py"), jax_source(sampler; data=fixed))
            for w in ([3.0,4.0], [1.0,2.0,3.0]), control in (1.5,-2.0), flag in (true,false)
                data = (; weights=w, labels=fill("changed", length(w)))
                coefficient = name == "counted" ? 3 : name == "branched" && !flag ? -1 :
                    name == "joined" && !flag ? 0 : 1
                expected = 5.0 + sum(w) + coefficient * control
                @test run!(sampler; data, control, flag) == (; value=expected)
            end
        end
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to check unused string metadata"
        else
            @test success(pipeline(`$python -B $(joinpath(@__DIR__, "jax_prepared_metadata.py")) $dir`; stdout, stderr))
        end
    end
end
end
