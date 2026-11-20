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

@kernel remember!(point, original) = begin
    point.x += 1
    point.answer = original
end

@kernel keep_value(x) = begin
    square = x * x
    call!(point) = begin
        remember!(point, point.square)
    end
    step!() = begin
        call!(__self__)
    end
end

@testset "A reactive field passed by value survives a callee write" begin
    entry = (; x=3)
    ctx = RKM.MethodSource(; inputs=entry)
    method = RKM.kernel_method(ctx, keep_value, :step!)
    sampler = RKM._sampler_transition(method,RKM.method_prototypes(ctx),keys(entry),(:x,:answer,:square))
    @test RKM.run!(sampler) == RKM.transition!(RKM.prepare_julia(sampler)) == (x=4,answer=9,square=16)
    @test !isempty(RKM.jax_source(sampler))
end

@kernel joint_fields(x; target) = begin
    value, slope = target(x)
    step!() = begin
        y = value + slope
    end
end

@testset "Destructured equations share a single joint model evaluation" begin
    calls = Ref(0)
    target = RKM.BlackBoxKernel(:target; native=RKM.NativeBinding(x -> (calls[] += 1; (x*x, 2x))))
    inputs = (;x=3.0)
    ctx = RKM.MethodSource(; inputs, hints=(value=0.0, slope=0.0))
    method = RKM.kernel_method(ctx, joint_fields, :step!; bindings=(;target))
    sampler = RKM._sampler_transition(method,RKM.method_prototypes(ctx),keys(inputs),(:y,))
    @test !isempty(RKM.jax_source(sampler))
    @test calls[] == 0
    @test RKM.run!(sampler) == RKM.transition!(RKM.prepare_julia(sampler)) == (y=15.0,)
    @test calls[] == 2
end
end
