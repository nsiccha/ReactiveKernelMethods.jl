module CapturedFieldMethods
using Test
import ReactiveKernelMethods as RKM
import ReactiveKernelsJAX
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

@kernel moving(position, momentum) = begin
    speed = sum(abs2, momentum)
end

# The keyword `sum` is an input; `sum(...)` still calls Julia's function.
@kernel drift_and_total!(point; dt, sum) = begin
    point.position = point.position .+ dt .* point.momentum
    total = sum(point.position) + sum
    return total
end

@testset "RK expression ports preserve the authored operands without shadowing Julia calls" begin
    s = RKM.compile_state_transition(moving, drift_and_total!,
        (position=[2.0, 3.0], momentum=[4.0, 0.0], dt=0.25, sum=1.0); outputs=(:position, :total))
    expected = (position=[3.0, 3.0], total=7.0)
    @test RKM.run!(s) == RKM.transition!(RKM.prepare_julia(s)) == expected
    @test occursin("OUTPUTS = (\"position\", \"total\",)", RKM.jax_source(s))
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
    # The joint result is a quantity with a name that the lowering gives it, and the build keeps that name.
    @test [String(first(split(String(n), '#'; keepempty=false))) for n in keys(ctx.build.scratch)] == ["joint"]
    sampler = RKM._sampler_transition(method,RKM.method_prototypes(ctx),keys(inputs),(:y,))
    @test !isempty(RKM.jax_source(sampler))
    @test calls[] == 0
    @test RKM.run!(sampler) == RKM.transition!(RKM.prepare_julia(sampler)) == (y=15.0,)
    @test calls[] == 2
end

@kernel copier(x,y,a,b) = begin
    step!() = copy!!(dest,src)
end

@testset "Nested group copies match names at every depth" begin
    entry = (;x=2,y=7,a=0,b=0)
    ctx = RKM.MethodSource(;inputs=entry)
    groups = (dest=(p=(x=:a,y=:b),),src=(p=(y=:y,x=:x),))
    method = RKM.kernel_method(ctx,copier,:step!;groups)
    s = RKM._sampler_transition(method,RKM.method_prototypes(ctx),keys(entry),(:a,:b))
    @test RKM.run!(s) == RKM.transition!(RKM.prepare_julia(s)) == (;a=2,b=7)
    mismatch = merge(groups,(src=(p=(z=:x,y=:y),),))
    @test_throws ArgumentError RKM.kernel_method(ctx,copier,:step!;groups=mismatch)
end

@kernel callback_math(x;abs) = begin
    y = 1 + abs(x + x)
    step!() = begin
        if abs(x) == 91
            x += 1
        end
    end
end

@kernel callback_map(x;abs) = begin
    y = sum(abs,x)
    step!() = x
end

@kernel apply!(point,operation) = begin
    point.y = 1 + operation(point.x)
end

@kernel forward_callback(x;abs) = begin
    step!() = apply!(__self__,abs)
end

@testset "Bound callables keep their lexical meaning in arithmetic and predicates" begin
    calls = Int[]
    bindings = (;abs=x -> (push!(calls,x); 91))
    s = RKM.compile_state_transition(callback_math,:step!,(x=-2,);outputs=(:x,:y),bindings)
    prepared = RKM.prepare_julia(s)
    @test occursin("\"abs\"",RKM.jax_source(s))
    @test isempty(calls)
    @test RKM.run!(s) == RKM.transition!(prepared) == (x=-1,y=92)
    @test calls == [-2,-2,-2,-2]
    @test callback_math.inputs == (:x,:abs)
    forwarded = RKM.compile_state_transition(forward_callback,:step!,(x=-2,);outputs=:y,bindings)
    @test RKM.run!(forwarded) == RKM.transition!(RKM.prepare_julia(forwarded)) == (y=92,)
    @test_throws ArgumentError RKM.compile_state_transition(callback_map,:step!,(x=[-2],);
        outputs=:y, bindings, hints=(y=0,))
end

@kernel update_if!(point,use) = begin
    if use
        point.q += 1
    else
        point.q -= 1
    end
end

@kernel enabled(q,other) = begin
    step!() = update_if!(__self__,other)
end

@testset "A free method's actual argument shadows an outer policy" begin
    s = RKM.compile_state_transition(enabled,:step!,(q=1,other=true,);
        outputs=:q,constants=(use=false,))
    @test RKM.run!(s) == RKM.transition!(RKM.prepare_julia(s)) == (q=2,)
    constant = RKM.compile_state_transition(enabled,:step!,(q=1,);
        outputs=:q,constants=(other=false,))
    @test RKM.run!(constant) == (q=0,)
end
end
