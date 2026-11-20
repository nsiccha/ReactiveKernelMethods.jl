module CapturedFieldMethods
using Test
import ReactiveKernelMethods as RKM
using ReactiveKernelMethods: @kernel

# Each inlined call owns its Julia locals, even when its caller also uses the
# name "saved". The dot updates are the ones in the original RK fixture.
@kernel kick!(point; dt) = begin
    saved = point.velocity
    @. point.position += dt * saved
end

@kernel phase(position, momentum, dt, steps) = begin
    velocity = two_momenta(momentum)
    move!(point, n) = begin
        for _ in 1:n
            kick!(point; dt)
        end
    end
    step!() = begin
        saved = position
        move!(point, steps)
        if retain
            before = saved
        else
            before = position
        end
    end
end

@testset "Original field updates compose through captured nested and free methods" begin
    calls = Ref(0)
    model = RKM.BlackBoxKernel(:two_momenta; native=RKM.NativeBinding(p -> (calls[] += 1; 2p)))
    inputs = (position=[1.0], momentum=[2.0], dt=0.25, steps=3)
    for keep in (true,false)
        ctx = RKM.MethodSource(; inputs, hints=(velocity=inputs.momentum,))
        method = RKM.kernel_method(ctx, phase, :step!;
            groups=(point=:self,), bindings=(two_momenta=model,), constants=(retain=keep,))
        result = RKM._sampler_transition(method,RKM.method_prototypes(ctx),keys(inputs),(:position,:before))
        native = RKM.prepare_julia(result)
        source = RKM.jax_source(result)
        @test occursin("two_momenta", source)
        @test occursin("fori_loop", source)
        @test calls[] == 0
        expected = (position=[4.0], before=keep ? [1.0] : [4.0])
        @test RKM.run!(result) == expected
        @test RKM.transition!(native) == expected
        @test calls[] == 2
        @test inputs.position == [1.0]
        calls[] = 0
    end
end
end
