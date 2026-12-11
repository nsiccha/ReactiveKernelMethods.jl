using Test, ReactiveKernelMethods, LinearAlgebra
module HarmonicExample
include(joinpath(@__DIR__, "..", "examples", "authored_leapfrog.jl"))

@kernel phase_with_target(q, p, potential, joint) = begin
    energy = potential(q)
    @recipe (energy, force) = joint(q)
    position = q
end

@kernel quadratic_target(x) = begin
    energy = dot(x,x) / 2
    force = -x
end

@kernel translate!(point; dx) = begin
    point.position = point.position .+ dx
end

@kernel advance!(point; dt) = begin
    point.p = point.p .+ dt .* point.force
    point.position = point.position .+ dt .* point.p
    point.p = point.p .+ dt .* point.force
end

@kernel walk(position, increment) = begin
    twice = position + position
    advance!() = begin
        position += increment
    end
end
end
using .HarmonicExample: harmonic_trajectory

module LocalOutputExample
using ReactiveKernelMethods: @kernel

@kernel point(step, target) = begin
    value = target(step)
end
@kernel point_with_counter(step, tries, target) = begin
    value = target(step)
end
@kernel halve_keyword!(s; tries, limit) = begin
    tries = 0
    while tries < limit
        s.step /= 2
        tries += 1
    end
    return tries
end
@kernel private_keyword!(s; tries) = begin
    tries = 0
    while tries < 3
        s.step /= 2
        tries += 1
    end
end
@kernel half!(s) = begin
    tries = 100
    s.step /= 2
    return tries
end
@kernel halve_local!(s; limit) = begin
    tries = 0
    while tries < limit
        half!(s)
        tries += 1
    end
    accepted = tries == limit
    return tries, accepted
end
@kernel local_array!(s, offsets) = begin
    shifted = offsets .+ s.step
    return shifted
end
@kernel read_argument!(s; limit) = begin
    return limit
end
@kernel state_counter!(s) = begin
    s.tries = 0
    while s.tries < 3
        s.step /= 2
        s.tries += 1
    end
end
@kernel private_local!(s) = begin
    tries = 3
end
end

@testset "Free updates explicitly return final local values" begin
    A = LocalOutputExample
    calls = Ref(0)
    target(x) = (calls[] += 1; x*x)
    bindings = (; target)
    for T in (Float32,Float64)
        inputs = (; step=one(T), tries=9, limit=3)
        s = compile_state_transition(A.point,A.halve_keyword!,inputs;
            bindings,hints=(value=zero(T),),outputs=(:step,:tries))
        native = prepare_julia(s)
        source = jax_source(s)
        @test calls[] == 0
        @test occursin("OUTPUTS = (\"step\", \"tries\",)",source)
        @test run!(s) == transition!(native) == (; step=T(0.125),tries=3)
        @test transition!(native;limit=0,tries=17) == (;step=one(T),tries=0)
        @test run!(s;limit=2) == transition!(native;limit=2) == (;step=T(0.25),tries=2)
        @test inputs.tries == 9
        # An explicit local result also wins a collision with a state field.
        shadow = compile_state_transition(A.point_with_counter,A.halve_keyword!,inputs;
            bindings,hints=(value=zero(T),),outputs=(:tries,:step))
        @test run!(shadow) == transition!(prepare_julia(shadow)) == (;tries=3,step=T(0.125))
        local_inputs = (;step=one(T),limit=3)
        local_result = compile_state_transition(A.point,A.halve_local!,local_inputs;
            bindings,hints=(value=zero(T),),outputs=(:accepted,:tries,:step))
        @test keys(local_result.inputs) == (:step,:limit)
        @test run!(local_result) == transition!(prepare_julia(local_result)) == (;accepted=true,tries=3,step=T(0.125))
        # Helpers may have returned locals of the same name without exporting them to their caller.
        @test run!(local_result;limit=0) == (;accepted=true,tries=0,step=one(T))
        array = compile_state_transition(A.point,A.local_array!, (;step=one(T),offsets=T[2,4]);
            bindings,outputs=:shifted)
        @test run!(array) == transition!(prepare_julia(array)) == (;shifted=T[3,5])
        @test array.inputs.offsets == T[2,4]
        read_only = compile_state_transition(A.point,A.read_argument!,local_inputs;bindings,outputs=:limit)
        @test run!(read_only) == transition!(prepare_julia(read_only)) == (;limit=3)
        state = compile_state_transition(A.point_with_counter,A.state_counter!,inputs;
            bindings,outputs=(:step,:tries))
        @test run!(state) == transition!(prepare_julia(state)) == (;step=T(0.125),tries=3)
        @test calls[] == 0
        # Returning a local does not change the default output list or force unused state equations.
        default = compile_state_transition(A.point,A.halve_local!,local_inputs;bindings,hints=(value=zero(T),))
        @test calls[] == 0
        @test run!(default) == (;value=T(0.125)^2)
        @test calls[] == 1
        calls[] = 0
    end
    # Refusals implement the explicit named-return contract chosen in design
    # 1xp66a3: locals need an export; fields must be declared; returns are final
    # and name distinct values rather than expressions or receiver fields.
    @test_throws r"private.*terminal `return tries`" compile_state_transition(A.point,A.private_keyword!,
        (;step=1.0,tries=0);bindings,outputs=(:step,:tries))
    # Private bookkeeping is still valid when it is not selected.
    private = compile_state_transition(A.point,A.private_keyword!, (;step=1.0,tries=0);bindings,outputs=:step)
    @test run!(private) == (;step=0.125)
    @test_throws r"private.*terminal `return tries`" compile_state_transition(A.point,A.private_local!,
        (;step=1.0);bindings,outputs=:tries)
    @test_throws r"unknown output missing.*terminal return" compile_state_transition(A.point,A.halve_local!,
        (;step=1.0,limit=3);bindings,outputs=:missing)
    @test_throws r"no reactive field tries declared by the state kernel" compile_state_transition(A.point,A.state_counter!,
        (;step=1.0,tries=0);bindings,outputs=:step)
    @test_throws r"distinct names" compile_state_transition(A.point,A.halve_local!,
        (;step=1.0,limit=3);bindings,outputs=(:tries,:tries))
    for code in (:(@kernel bad!(s) = begin x=1; return x,x end),
                 :(@kernel bad!(s) = begin x=1; return x+1 end),
                 :(@kernel bad!(s) = begin x=1; return s.step end))
        @test_throws r"distinct named" macroexpand(LocalOutputExample,code)
    end
    @test_throws r"returned names must be local" macroexpand(LocalOutputExample,
        :(@kernel bad!(s) = begin x=1; return typo end))
    @test_throws r"only a terminal return" macroexpand(LocalOutputExample,
        :(@kernel bad!(s) = begin x=1; if x>0; return x; end; return x end))
end

@testset "The selected joint RK producer supplies both fields across writes" begin
    position = [0.5]
    inputs = (; q=position, p=[1.0], dt=0.5)
    calls = Ref(0)
    joint(q) = (calls[] += 1; (sum(abs2,q)/2, -q))
    bindings = (; potential=q -> error("unused alternative producer"), joint)
    step = compile_state_transition(HarmonicExample.phase_with_target, HarmonicExample.advance!,
        inputs; bindings, hints=(energy=0.0, force=position), outputs=(:q,:p,:energy))
    native = prepare_julia(step)
    @test calls[] == 0
    @test occursin("joint", jax_source(step))
    @test !occursin("\"potential\"", jax_source(step))
    expected = (; q=[0.875], p=[0.3125], energy=0.875^2/2)
    @test run!(step) == expected
    @test calls[] == 2
    @test transition!(native) == expected
    @test calls[] == 4
    @test inputs.q == [0.5]
    captured = compile_state_transition(HarmonicExample.phase_with_target, HarmonicExample.advance!,
        inputs; bindings=(potential=error, joint=HarmonicExample.quadratic_target), outputs=(:q,:p,:energy))
    @test run!(captured) == transition!(prepare_julia(captured)) == expected
    @test !occursin("\"joint\"", jax_source(captured))
    # Only the potential is required when no update or output reads force.
    potential_calls = Ref(0)
    potential(x) = (potential_calls[] += 1; dot(x,x)/2)
    density_only = compile_state_transition(HarmonicExample.phase_with_target, HarmonicExample.translate!,
        (; q=position, p=[1.0], dx=0.5); bindings=(; potential, joint=error),
        hints=(energy=0.0,), outputs=(:position,:energy))
    @test run!(density_only) == transition!(prepare_julia(density_only)) == (; position=[1.0], energy=0.5)
    @test potential_calls[] == 2
    @test !occursin("\"joint\"", jax_source(density_only))
    owned = compile_state_transition(HarmonicExample.walk, :advance!,
        (; position=2, increment=3); outputs=:twice)
    @test run!(owned) == transition!(prepare_julia(owned)) == (; twice=10)
    @test_throws ArgumentError compile_state_transition(HarmonicExample.walk, :advance!,
        (; position=2); outputs=:twice)
end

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
                q = T[0.5]
                inputs = (; q, p=T[1], dt=T(0.5))
                joint = compile_state_transition(HarmonicExample.phase_with_target, HarmonicExample.advance!,
                    inputs; bindings=(potential=error, joint=error), hints=(energy=zero(T), force=q),
                    outputs=(:q,:p,:energy))
                write(joinpath(dir,"joint_$T.py"),jax_source(joint))
                A = LocalOutputExample
                for (name,update,inputs,outputs) in (
                    ("keyword",A.halve_keyword!,(;step=one(T),tries=9,limit=3),(:tries,:step)),
                    ("local",A.halve_local!,(;step=one(T),limit=3),(:accepted,:tries,:step)),
                    ("array",A.local_array!,(;step=one(T),offsets=T[2,4]),(:shifted,)))
                    exported = compile_state_transition(A.point,update,inputs;bindings=(target=error,),outputs)
                    write(joinpath(dir,"$(name)_$T.py"),jax_source(exported))
                end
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

import LogExpFunctions

@sampler short_inv_step(x) = begin
    y = inv(x)
    return y
end

@sampler function general_layout_step(a, b, q)
    y = LogExpFunctions.logaddexp(a, b)
    z = zero(q) .+ y
    return y, z
end

@testset "Layout inference inspects shapes without evaluating user code" begin
    q, p = Float32[1,2], Float32[2,3]
    s = pair_and_norm(q, p)
    expected = (;x=q, v=p, squared=5f0, inner=8f0)
    @test run!(s) == transition!(prepare_julia(s)) == expected
    @test s.prototypes.pair == (q,p)
    @test !isempty(jax_source(s))
    @test_throws ArgumentError missing_callback_shape(q, x -> error("callback was evaluated"))

    s_short = short_inv_step(2.0)
    @test run!(s_short) == transition!(prepare_julia(s_short)) == (; y=0.5)
    s_gen = general_layout_step(1.0, 2.0, [3.0, 4.0])
    lae = LogExpFunctions.logaddexp(1.0, 2.0)
    @test run!(s_gen).y ≈ lae && run!(s_gen).z ≈ [lae, lae]

    ctx = MethodSource(;inputs=(;q,p=zeros(Float32,3),guard=true))
    @steps ctx if guard
        retained = q
    else
        retained = p
    end
    @test_throws ArgumentError method_prototypes(ctx)
end
