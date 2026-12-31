module RuntimeCacheTests

using Test, Random, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelMethods: @kernel
const R = ReactiveKernelMethods

@kernel point(x, d, step, tries, best, f) = begin
    trial = x .+ step .* d
    value = f(trial)
end
@kernel a!(s) = begin
    s.tries = 0
    while s.tries < 4
        s.tries = s.tries + 1
        s.step = s.step / 2
        if s.tries > 2
            s.best = 0.0
        else
            s.best = s.value
        end
    end
end
@kernel b!(s) = begin
    a!(s)
    s.best = s.best + s.value
end
@kernel c!(s) = begin
    s.tries = 0
    s.best = 0.0
    while (s.tries < 6) & (s.best < 0.5)
        if s.value <= 1.0
            s.best = 1.0
        else
            s.step = s.step / 2
            s.tries = s.tries + 1
        end
    end
end
@kernel c_local!(s) = begin
    attempts = 0
    s.best = 0.0
    while (attempts < 6) & (s.best < 0.5)
        if s.value <= 1.0
            s.best = 1.0
        else
            s.step = s.step / 2
            attempts = attempts + 1
        end
    end
    return attempts
end
@kernel own_point(x, d, step, tries, best, f) = begin
    trial = x .+ step .* d
    value = f(trial)
    search!() = begin
        tries = 0
        best = 0.0
        while (tries < 6) & (best < 0.5)
            if value <= 1.0
                best = 1.0
            else
                step = step / 2
                tries = tries + 1
            end
        end
    end
end
@kernel look!(s) = begin
    if s.tries > 1
        s.best = s.best - 1.0
    else
        s.best = s.value
    end
end
@kernel d!(s) = begin
    s.tries = 0
    s.best = 0.0
    while (s.tries < 6) & (s.best < 0.5)
        look!(s)
        if s.best <= 1.0
            s.best = 1.0
        else
            s.step = s.step / 2
            s.tries = s.tries + 1
        end
    end
end
@kernel conditional!(s) = begin
    s.tries = 0
    while s.tries < 4
        s.tries = s.tries + 1
        if s.tries > 2
            s.step = s.step / 2
        end
        s.best = s.value
    end
end
@kernel rewritten!(s) = begin
    s.best = s.value
    s.tries = 0
    while s.tries < 4
        s.tries = s.tries + 1
        if s.tries > 2
            s.step = s.step / 2
            s.best = s.value
        end
    end
end

# The reporter's workaround shape: save the derived read in an extra source
# immediately after invalidation, only when another iteration will read it.
@kernel saved_point(x, d, step, tries, best, saved, f) = begin
    trial = x .+ step .* d
    value = f(trial)
end
@kernel c_rewritten!(s) = begin
    s.tries = 0
    s.best = 0.0
    s.saved = s.value
    while (s.tries < 6) & (s.best < 0.5)
        if s.saved <= 1.0
            s.best = 1.0
        else
            s.step = s.step / 2
            s.tries = s.tries + 1
            if s.tries < 6
                s.saved = s.value
            end
        end
    end
end

# The calls of a run with their arguments, without their order: a scheduled
# program makes the calls of the method in an order of its own.
unordered(log) = sort!(map(repr, log))

function compare(s, log; updates...)
    empty!(log)
    expected = run!(s; updates...)
    calls = copy(log)
    args = values(merge(s.inputs, (; updates...)))
    empty!(log)
    @test R._sampler_result(s,run_resolved(s.program, args...)) == expected
    @test unordered(log) == unordered(calls)
    empty!(log)
    prepared = prepare_julia(s)
    @test isempty(log)
    @test transition!(prepared; updates...) == expected
    @test unordered(log) == unordered(calls)
    empty!(log)
    @test transition!(prepared; updates...) == expected
    @test unordered(log) == unordered(calls)
    expected, calls
end

@testset "reported authored loops and accepted rewrites" begin
    log = []
    f = BlackBoxKernel(:f; native=NativeBinding(x -> (push!(log, copy(x)); sum(abs2, x))))
    inputs = (; x=[1.0,2.0], d=[-1.0,-1.0], step=1.0, tries=0, best=0.0)
    kwargs = (; bindings=(; f), hints=(; value=0.0), outputs=(:step,:tries,:best))
    mktempdir() do dir
        for (name, update, count) in ((:a, a!, 2), (:b, b!, 3), (:c, c!, 1), (:d, d!, 1),
                (:conditional, conditional!, 3), (:rewritten, rewritten!, 3), (:c_rewritten,c_rewritten!,1),
                (:c_local,c_local!,1), (:own,:search!,1))
            state = name === :c_rewritten ? saved_point : name === :own ? own_point : point
            entry = name === :c_rewritten ? (; inputs...,saved=0.0) : inputs
            options = name === :c_local ? merge(kwargs,(outputs=(:step,:attempts,:best),)) : kwargs
            empty!(log)
            s = compile_state_transition(state, update, entry; options...)
            @test isempty(log)
            expected, calls = compare(s, log)
            @test length(calls) == count
            if name in (:b,:c,:d,:c_local,:own)
                @test !isempty(s.program.cache_flags)
                @test_throws r"the binding `f` is current depends on the incoming path at method/.*(While|Choose)" compile_state_transition(
                    state, update, entry; options..., cache_mode=:static)
            else
                static = compile_state_transition(state, update, entry; kwargs..., cache_mode=:static)
                @test isempty(s.program.cache_flags)
                @test jax_source(s) == jax_source(static)
                @test julia_expr(prepare_julia(s)) == julia_expr(prepare_julia(static))
            end
            # The search reaches its iteration bound instead of its stop arm.
            name in (:c,:d,:c_rewritten,:c_local,:own) && compare(s, log; x=[4.0,5.0])
            before = copy(log)
            source = jax_source(s)
            @test log == before
            write(joinpath(dir, "$name.py"), source)
        end
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to run emitted runtime-cache programs"
        else
            @test success(pipeline(`$python $(joinpath(@__DIR__, "runtime_cache.py")) $dir`; stdout, stderr))
        end
    end
    @test_throws ArgumentError compile_state_transition(point, c!, inputs; kwargs..., cache_mode=:unknown)
end

@kernel positive(n::Int) = begin
    result = n > 0
end
@kernel decrement(n::Int) = begin
    result = n - 1
end

function differential(m, inputs, outputs, log; native=false)
    empty!(log)
    p = resolve_method(m; valid=keys(inputs), outputs, cache_mode=:auto)
    @test isempty(log)
    state = MethodState(m.graph, Any[nothing for _ in m.graph.quantities], falses(length(m.graph.quantities)))
    assign!(state, keys(inputs), values(inputs))
    run!(state, m)
    expected = map(n -> read!(state,n), outputs)
    calls = copy(log)
    empty!(log)
    @test isequal(run_resolved(p, values(inputs)...), expected)
    @test unordered(log) == unordered(calls)
    if native
        prototypes = merge((a=0.0, b=0.0, go=true), inputs)
        empty!(log)
        ws = prepare_julia(p, prototypes)
        @test isempty(log)
        @test transition!(ws, map(_ -> nothing, outputs), nothing, values(inputs)...) == expected
        @test unordered(log) == unordered(calls)
    end
    p
end

@testset "cache overrides, nested loops, index writes and calls" begin
    log = []
    traced(name, f) = BlackBoxKernel(name; native=NativeBinding((args...) -> begin
        push!(log, (name,args)); f(args...)
    end))
    g = MethodGraph([Quantity(:x), Quantity(:n), Quantity(:i), Quantity(:change), Quantity(:saved),
        Quantity(:a, (:x,), traced(:a, x -> x+1)),
        Quantity(:b, (:a,), traced(:b, x -> 2x)),
        Quantity(:go, (:n,), PureKernel(positive; have=(:n,), want=:result))])
    dec = Transition(:n, PureKernel(decrement; have=(:n,), want=:result), (:n,))
    loop = While(:go, Sequence(Choose(:change, SetValue(:x,3.0), Sequence()), Materialize(:b), dec))
    for n in (0,1,4), change in (false,true), prefix in (Sequence(), Assign(:b,:saved))
        m = MethodSpec(g, Sequence(prefix, loop))
        differential(m, (; x=1.0,n,i=0,change,saved=91.0,b=77.0), (:b,:a), log; native=true)
    end
    # A cached child need not have a current parent, and a read never
    # invalidates an already authoritative child.
    m = MethodSpec(g, loop)
    p = differential(m, (; x=1.0,n=4,i=0,change=false,saved=91.0,b=77.0), (:b,), log; native=true)
    @test isempty(log)
    @test p.graph === g
    state = MethodState(g; x=1.0,n=4,i=0,change=false,saved=91.0,b=77.0)
    from_state = resolve_method(m, state; outputs=(:b,), cache_mode=:auto)
    @test run_resolved(from_state, resolved_inputs(from_state,state)...) == (77.0,)

    mktempdir() do dir
        override_inputs = (; x=1.0,n=4,i=0,change=false,saved=91.0,b=77.0)
        override = resolve_method(m; valid=keys(override_inputs), outputs=(:b,:a), cache_mode=:auto)
        write(joinpath(dir,"override.py"), jax_source(override;
            prototypes=merge((a=0.0,b=0.0,go=false),override_inputs)))
        joint = traced(:joint, x -> (x+1, [x,2x]))
        joint_graph = MethodGraph([Quantity(:x),Quantity(:n),Quantity(:change),
            Quantity(:pair,(:x,),joint),
            Quantity(:go,(:n,),PureKernel(positive; have=(:n,),want=:result))])
        # Read first in every body and after the loop, the joint result needs
        # no flag: it is computed before the loop, and where a body changes `x`.
        ahead = MethodSpec(joint_graph, While(:go, Sequence(
            Materialize(:pair),Choose(:change,SetValue(:x,3.0),Sequence()),dec)))
        @test isempty(resolve_method(ahead; valid=(:x,:n,:change), outputs=(:pair,), cache_mode=:auto).cache_flags)
        for n in (0,1,4), change in (false,true)
            differential(ahead,(; x=1.0,n,change),(:pair,),log)
        end
        # Read in one arm of the body only, it is current after some bodies.
        joint_method = MethodSpec(joint_graph, While(:go, Sequence(
            Choose(:change,SetValue(:x,3.0),Materialize(:pair)),dec)))
        prototypes = (x=1.0,n=4,change=false,pair=(0.0,zeros(2)),go=false)
        pair_program = resolve_method(joint_method; valid=(:x,:n,:change), outputs=(:pair,), cache_mode=:auto)
        @test !isempty(pair_program.cache_flags)
        @test_throws ArgumentError jax_source(pair_program)
        write(joinpath(dir,"joint.py"), jax_source(pair_program; prototypes))
        for n in (0,1,4), change in (false,true)
            inputs = (; x=1.0,n,change)
            differential(joint_method,inputs,(:pair,),log)
            empty!(log)
            ws = prepare_julia(pair_program,prototypes)
            @test isempty(log)
            expected = change && n > 0 ? (4.0,[3.0,6.0]) : (2.0,[1.0,2.0])
            @test transition!(ws,((nothing,zeros(2)),),nothing,values(inputs)...) == (expected,)
        end
        python = get(ENV,"RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to run override and joint-cache checks"
        else
            @test success(pipeline(`$python $(joinpath(@__DIR__,"runtime_cache.py")) $dir overrides`;stdout,stderr))
        end
    end

    # Index publication invalidates its caches on every iteration, including
    # when that loop is nested in an independently changing cache state.
    indexed = MethodGraph([g.quantities; Quantity(:index_value, (:i,), traced(:index, identity))])
    inner = Repeat(:n, Sequence(Materialize(:index_value), Choose(:change,
        SetValue(:x,3.0), Materialize(:b))); index=:i)
    for n in (0,1,3), change in (false,true)
        m = MethodSpec(indexed, Sequence(inner, Materialize(:b), inner))
        differential(m, (; x=1.0,n,i=-1,change,saved=91.0,b=77.0,index_value=-99), (:b,:index_value), log)
    end

    rng = Xoshiro(0x6361636865)
    names = (:x,:a,:b)
    function instruction(depth)
        kind = rand(rng, 1:(depth > 0 ? 6 : 3))
        kind == 1 && return SetValue(rand(rng,names), Float64(rand(rng,-4:4)))
        kind == 2 && return Materialize(rand(rng,names))
        kind == 3 && return Assign(rand(rng,names),rand(rng,names))
        kind == 4 && return Choose(:change,instruction(depth-1),instruction(depth-1))
        kind == 5 && return Repeat(:n,instruction(depth-1); index=:i)
        Sequence(instruction(depth-1),instruction(depth-1))
    end
    for _ in 1:40
        m = MethodSpec(g, Repeat(:n, Sequence(instruction(2),instruction(2)); index=:i))
        for n in (0,1,3), change in (false,true)
            differential(m, (; x=1.0,n,i=0,change,saved=91.0,b=77.0), (:a,:b), log)
        end
    end

    local_graph = MethodGraph([Quantity(:guard), Quantity(:local)])
    local_method = MethodSpec(local_graph, Choose(:guard, SetValue(:local,1), Sequence()))
    @test_throws ArgumentError resolve_method(local_method; valid=(:guard,), locals=(:local,),
        outputs=(:local,), cache_mode=:auto)
end

end
