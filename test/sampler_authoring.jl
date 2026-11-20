using Test, ReactiveKernelMethods, LinearAlgebra
include(joinpath(@__DIR__, "..", "examples", "authored_leapfrog.jl"))

@sampler (force=x,) function forced_step(target_force, x, v; dt)
    @derived force = target_force(x)
    v = @. v + (dt / 2) * force
    x = @. x + dt * v
    v = @. v + (dt / 2) * force
    return x, v
end

@testset "Mathematical Julia defines a reusable sampler" begin
    for T in (Float32, Float64)
        q, p = T[0.25,-0.5], T[1,0]
        dt = T(0.125)
        m = harmonic_trajectory(q,p,dt,3)
        @test keys(m.inputs) == (:q,:p,:dt,:steps)
        qp, pp = copy(q), copy(p)
        for _ in 1:3
            pp .-= (dt / 2) .* qp
            qp .+= dt .* pp
            pp .-= (dt / 2) .* qp
        end
        expected = (;q=qp,p=pp,energy=(dot(qp,qp) + dot(pp,pp)) / 2)
        native = prepare_julia(m)
        @test transition!(native) == run!(m) == expected
        @test transition!(native; steps=0) == (;q,p,energy=(dot(q,q)+dot(p,p))/2)
        @test q == T[0.25,-0.5] && p == T[1,0]
        @test julia_expr(native) isa Expr
        calls = Ref(0)
        f(x) = (calls[] += 1; -x)
        u = forced_step(f,q,p;dt)
        src = jax_source(u)
        ub = prepare_julia(u)
        @test calls[] == 0
        @test occursin("target_force", src)
        result = run!(u)
        @test calls[] == 2
        @test transition!(ub) == result
        @test calls[] == 4
        # The model binding is a function, so it has no position in the input tuple.
        @test keys(u.inputs) == (:x,:v,:dt)
    end
end

@testset "JIT the function-shaped public sampler" begin
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the sampler source against JAX"
    else
        mktempdir() do dir
            for T in (Float32,Float64)
                m = harmonic_trajectory(T[0.25,-0.5],T[1,0],T(0.125),3)
                write(joinpath(dir,"trajectory_$T.py"),jax_source(m))
                bound = forced_step(q -> error("target evaluated during emission"), T[0.25,-0.5], T[1,0]; dt=T(0.125))
                write(joinpath(dir,"forced_$T.py"),jax_source(bound))
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__,"sampler_authoring.py")) $dir`;stdout,stderr))
        end
    end
end

@sampler function pair_and_norm(q, p)
    pair = q, p
    x, v = pair
    squared = sum(abs2, x)
    inner = LinearAlgebra.dot(x, v)
    return x, v, squared, inner
end

@sampler function missing_callback_shape(x, model)
    y = model(x)
    return y
end

@testset "Layout inference inspects shapes without evaluating user code" begin
    q, p = Float32[1,2], Float32[2,3]
    s = pair_and_norm(q, p)
    expected = (;x=q, v=p, squared=5f0, inner=8f0)
    @test run!(s) == transition!(prepare_julia(s)) == expected
    @test s.prototypes.pair == (q,p)
    @test !isempty(jax_source(s))
    @test_throws ArgumentError missing_callback_shape(q, x -> error("callback was evaluated"))

    ctx = MethodSource(;inputs=(;q,p=zeros(Float32,3),guard=true))
    @steps ctx if guard
        retained = q
    else
        retained = p
    end
    @test_throws ArgumentError method_prototypes(ctx)
end
