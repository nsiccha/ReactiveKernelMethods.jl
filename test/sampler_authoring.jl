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

# The force follows the position: a kick after the drift sees the new force.
@kernel forced_point(x, v, target_force) = begin
    force = target_force(x)
end

@kernel kick_drift_kick!(point; dt) = begin
    point.v = point.v .+ (dt / 2) .* point.force
    point.x = point.x .+ dt .* point.v
    point.v = point.v .+ (dt / 2) .* point.force
end

forced_step(target_force, x, v; dt) = compile_state_transition(forced_point, kick_drift_kick!,
    (; x, v, dt); bindings=(; target_force), hints=(force=x,), outputs=(:x, :v))
end
using .HarmonicExample: harmonic_trajectory, forced_step

module SecondProducerExample
using ReactiveKernelMethods: @kernel

const CALLS = Dict(:joint => 0, :alone => 0)
joint(q) = (CALLS[:joint] += 1; (sum(abs2, q) / 2, -q))
energy_alone(q) = (CALLS[:alone] += 1; sum(abs2, q) / 2)

# A caller binds `both` to `joint`. The second producer is a function of this module.
@kernel unmarked(q, both) = begin
    energy, force = both(q)
    @recipe energy = energy_alone(q)
end
@kernel marked(q, both) = begin
    energy, force = both(q)
    @recipe (effectful = true) energy = energy_alone(q)
end
# Reads the energy alone, then writes what both producers read, before the force is read.
@kernel use_energy!(s; dt) = begin
    s.q = s.q .- dt .* s.energy
end

# A value of the state that an update keeps under a name of its own, then computes again.
@kernel doubled_point(x, model) = begin
    y = model(x)
end
@kernel keep_and_move!(s; dx) = begin
    before = s.y
    s.x = s.x .+ dx
    after = s.y
    return before, after
end

# A bound function that is given another bound function, `curve`, and fills and returns one array.
import ReactiveKernels
ReactiveKernels.@kernel exponential(x, rate) = begin
    value = exp(rate * x)
    slope = rate * value
end
const TANGENT = zeros(2)
tangent(x, rate, curve) = (r = curve(x, rate); TANGENT[1] = r.value; TANGENT[2] = r.slope; TANGENT)
@kernel tangents(x, rate, near, far) = begin
    both!() = begin
        near = tangent(x, rate, curve)
        far = tangent(rate, x, curve)
    end
end

@kernel sort_statement!(s) = begin
    sort!(s.x)
end
# The two forms that the refusal of that statement names.
sorted(x) = sort!(copy(x))
@kernel sort_by_julia_function!(s) = begin
    s.x = sort(s.x)
end
@kernel sort_by_own_function!(s) = begin
    s.x = sorted(s.x)
end
end

@testset "A recipe marked `effectful = true` is no second producer" begin
    A = SecondProducerExample
    function calls(state)
        q = [1.0, 2.0]
        step = compile_state_transition(state, A.use_energy!, (; q, dt=0.1); outputs=(:q, :force),
            bindings=(; both=A.joint), hints=(; energy=0.0, force=q))
        native = prepare_julia(step)
        foreach(n -> A.CALLS[n] = 0, (:joint, :alone))
        compiled = map(copy, transition!(native))
        by_native = copy(A.CALLS)
        foreach(n -> A.CALLS[n] = 0, (:joint, :alone))
        interpreted = run!(step)
        @test compiled.q ≈ [0.75, 1.75] && compiled.force ≈ [-0.75, -1.75]
        @test interpreted.q ≈ compiled.q && interpreted.force ≈ compiled.force
        @test q == [1.0, 2.0]
        (; native=by_native, interpreted=copy(A.CALLS))
    end
    # The control: a second producer without the mark computes the energy that is read alone.
    control = calls(A.unmarked)
    @test control.native[:alone] == 1 && control.interpreted[:alone] == 1
    # ReactiveKernels' planner never chooses a recipe marked `effectful = true`, and a method does not either.
    marked = calls(A.marked)
    @test marked.native == Dict(:joint => 2, :alone => 0)
    @test marked.interpreted == Dict(:joint => 2, :alone => 0)
end

@testset "A bound function may fill and return the same array at every call" begin
    A = SecondProducerExample
    buffer = zeros(2)
    model(x) = (buffer .= 2 .* x; buffer)
    step = compile_state_transition(A.doubled_point, A.keep_and_move!, (; x=[1.0, 2.0], dx=1.0);
        bindings=(; model), hints=(; y=zeros(2)), outputs=(:before, :after))
    expected = (; before=[2.0, 4.0], after=[4.0, 6.0])
    @test run!(step) == expected
    @test transition!(prepare_julia(step)) == expected
end

@testset "A bound function that is given a bound function may return the same array at every call too" begin
    A = SecondProducerExample
    curve = PureKernel(A.exponential; have=(:x, :rate), want=(; value=:value, slope=:slope))
    step = compile_state_transition(A.tangents, :both!, (; x=0.5, rate=1.5, near=zeros(2), far=zeros(2));
        bindings=(; curve, tangent=A.tangent), outputs=(:near, :far))
    # The value and the slope of exp(rate * x) at x = 0.5 with rate 1.5, and with the two exchanged.
    expected = (; near=[exp(0.75), 1.5exp(0.75)], far=[exp(0.75), 0.5exp(0.75)])
    scheduled() = NamedTuple{Tuple(step.program.outputs)}(
        run_resolved(step.program, (deepcopy(step.inputs[n]) for n in step.program.inputs)...))
    @testset "$name" for (name, evaluate) in (("run!", () -> run!(step)),
            ("transition!", () -> transition!(prepare_julia(step))), ("run_resolved", scheduled))
        result = evaluate()
        @test result.near ≈ expected.near && result.far ≈ expected.far
        @test result.near !== A.TANGENT && result.far !== A.TANGENT
    end
end

@testset "The refusal of an ordinary function's statement names forms that leave the argument alone" begin
    A = SecondProducerExample
    err = try
        compile_state_transition(A.doubled_point, A.sort_statement!, (; x=[3.0, 1.0, 2.0]);
            bindings=(; model=identity), hints=(; y=zeros(3)), outputs=(:x,))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    text = sprint(showerror, err)
    @test occursin("`sort!` is an ordinary Julia function, which cannot write a field", text)
    @test occursin("a function of your own that calls `sort!` on a copy, as in `g(x) = sort!(copy(x))` with `x = g(x)`", text)
    @test occursin("a function of Julia that does the same work on a copy, as `sort` does for `sort!`", text)
    # The name without `!` is no advice by itself: `fill(x)` is an array that holds `x`.
    @test occursin("`fill(x)` and `rand(x)` do other work than `fill!` and `rand!`", text)
    @test !occursin("where Julia has a function of that name", text)
    @test occursin("`x = sort!(x)` is no such form: it writes the array that the method was given", text)
    @test !occursin("assign the value it returns", text)
    # Both forms that the text names build, give the sorted array and leave the caller's array as it was.
    for update in (A.sort_by_julia_function!, A.sort_by_own_function!), evaluate in (run!, transition!)
        x = [3.0, 1.0, 2.0]
        step = compile_state_transition(A.doubled_point, update, (; x); bindings=(; model=identity),
            hints=(; y=zeros(3)), outputs=(:x,))
        @test evaluate(evaluate === run! ? step : prepare_julia(step)).x == [1.0, 2.0, 3.0]
        @test x == [3.0, 1.0, 2.0]
    end
end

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
@kernel early_return!(s; limit) = begin
    doubled, large = s.step, s.step > limit
    large && return doubled, large
    doubled = 2 * s.step
    return doubled, large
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
        # A dictionary of bindings builds the same transition.
        from_dict = compile_state_transition(A.point,A.read_argument!,local_inputs;
            bindings=Dict(pairs(bindings)),outputs=:limit)
        @test run!(from_dict) == (;limit=3)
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
    # 1xp66a3: a local is an output only if the update returns it by name, and
    # fields must be declared.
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
    @test_throws r"returns typo, which is not one of its local values" macroexpand(LocalOutputExample,
        :(@kernel bad!(s) = begin x=1; return typo end))
    # A return can come early and give an expression; both arms return the same names.
    for (step,limit,expected) in ((8.0,3,(8.0,true)), (1.0,3,(2.0,false)))
        early = compile_state_transition(A.point,A.early_return!, (;step,limit);bindings,outputs=(:doubled,:large))
        @test values(run!(early)) == values(transition!(prepare_julia(early))) == expected
    end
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

@testset "A @kernel state and update define a reusable sampler" begin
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

module LayoutExample
using ReactiveKernelMethods: @kernel
import LinearAlgebra, LogExpFunctions

@kernel pair_point(q, p) = begin
    squared = sum(abs2, q)
end
@kernel inner!(s) = begin
    x = s.q
    v = s.p
    inner = LinearAlgebra.dot(x, v)
    return x, v, inner
end
@kernel general_layout!(s; a, b) = begin
    y = LogExpFunctions.logaddexp(a, b)
    z = zero(s.q) .+ y
    return y, z
end
@kernel pick!(s; guard) = begin
    if guard
        retained = s.q
    else
        retained = s.p
    end
    return retained
end

@kernel callback_point(x, model) = begin
    y = model(x)
end
@kernel shift!(s; dx) = begin
    s.x = s.x .+ dx
end
end
import LogExpFunctions

@testset "Layout inference inspects shapes without evaluating user code" begin
    A = LayoutExample
    q, p = Float32[1,2], Float32[2,3]
    s = compile_state_transition(A.pair_point, A.inner!, (; q, p); outputs=(:x,:v,:squared,:inner))
    expected = (;x=q, v=p, squared=5f0, inner=8f0)
    @test run!(s) == transition!(prepare_julia(s)) == expected
    @test !isempty(jax_source(s))
    @test q == Float32[1,2] && p == Float32[2,3]
    # An opaque callback result needs a shape example; the callback is never called to find one.
    @test_throws ArgumentError compile_state_transition(A.callback_point, A.shift!, (; x=q, dx=1f0);
        bindings=(; model=x -> error("callback was evaluated")), outputs=:y)

    general = compile_state_transition(A.pair_point, A.general_layout!, (; q=[3.0, 4.0], p=[0.0, 0.0], a=1.0, b=2.0);
        outputs=(:y,:z))
    lae = LogExpFunctions.logaddexp(1.0, 2.0)
    @test run!(general).y ≈ lae && run!(general).z ≈ [lae, lae]
    @test transition!(prepare_julia(general)) == run!(general)
    # Branches that give one name two layouts are refused.
    @test_throws ArgumentError compile_state_transition(A.pair_point, A.pick!,
        (; q, p=zeros(Float32,3), guard=true); outputs=:retained)
end
