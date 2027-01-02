module TestJuliaEmission

using Test, Random
using LinearAlgebra: Diagonal, dot
using OffsetArrays: OffsetArray
using ReactiveKernelMethods
using ReactiveKernels: @kernel, @traceable, prepare, prepare_into, writes_directly
import ReactiveKernelMethods as R
using ReactiveKernelMethods: _julia_apart

box(name, f; kwargs...) = BlackBoxKernel(name; native=NativeBinding(f; kwargs...),
    jax=JAXBinding("fixture", String(name)))
sequence(xs...) = R.ResolvedSequence(xs...)
sources(names...) = MethodGraph(Quantity[Quantity(s) for s in names])
function warmbytes(ws, out, oracle::F, args::T) where {F,T}
    transition!(ws, out, oracle, args...)
    @allocated transition!(ws, out, oracle, args...)
end
function ordered_bytes(ws, out, oracle::F, args::T) where {F,T}
    @allocated transition!(ws, out, oracle; inputs=args)
end
# The bytes of a transition with `next` after one with `last`, both warm.
function change_bytes(ws, out, last::A, next::B, args::T) where {A,B,T}
    transition!(ws, out, next; inputs=args)
    transition!(ws, out, last; inputs=args)
    @allocated transition!(ws, out, next; inputs=args)
end
# An immutable callable of two numbers, which Julia holds without a box.
struct ScaledTarget
    scale::Float64
    shift::Float64
end
(t::ScaledTarget)(g, q, c) = (g .= t.scale .* c .* q; t.shift + sum(g))

@kernel momentum_step(p, dt, g) = begin
    updated = p .+ dt .* g
end
@kernel scalar_sum(a,b) = begin
    total = a + b
end
@kernel eager_root(x, choose) = begin
    root = sqrt(x)
    result = if choose
        root
    else
        x
    end
end
@kernel pointwise_root(x) = begin
    result = sqrt.(x)
end
select_control(selected,control,keep) = keep ? control : selected
@kernel selected_control(selected,control,keep) = begin
    result = select_control(selected,control,keep)
end

@testset "The native driver executes named state arithmetic" begin
    kick = PureKernel(momentum_step;have=(:p,:dt,:g),want=:updated)
    names = (:momentum,:dt,:gradient,:momentum_buffer)
    graph = sources(names...)
    method = R.ResolvedMethod(graph,names,(:momentum,:momentum_buffer),
        sequence(R.ResolvedCall((:momentum,),kick,(:momentum,:dt,:gradient))))
    p,g = [1.0,2.0],[4.0,8.0]
    ws = prepare_julia(method,(momentum=p,dt=0.25,gradient=g,momentum_buffer=11))
    source = string(julia_expr(ws))
    @test occursin("momentum .+ dt .* gradient",source)
    @test isempty(ws.kernels)
    @test !occursin("quantity_",source)
    out,args = (similar(p),nothing),(p,0.25,g,11)
    @test transition!(ws,out,nothing;inputs=args) == ([2.0,4.0],11)
    @test p == [1.0,2.0]
    @test ordered_bytes(ws,out,nothing,args) == 0

    # A user quantity can shadow a compiler argument and two distinct field
    # names can have the same spelling after conversion to Julia identifiers.
    keys = (:ws,Symbol("a-b"),:a_b)
    scalar = PureKernel(scalar_sum;have=(:a,:b),want=:total)
    method = R.ResolvedMethod(sources(keys...),keys,keys,
        sequence(R.ResolvedCall((:ws,),scalar,(Symbol("a-b"),:a_b))))
    ws = prepare_julia(method,NamedTuple{keys}((0,2,5)))
    @test transition!(ws,(nothing,nothing,nothing),nothing,0,2,5) == (7,2,5)

    choose = PureKernel(selected_control;have=(:selected,:control,:keep),want=:result)
    inputs = (:selected,:control,:keep)
    method = R.ResolvedMethod(sources(inputs...,:result),inputs,(:result,),
        sequence(R.ResolvedCall((:result,),choose,inputs)))
    ws = prepare_julia(method,(selected=g,control=p,keep=true,result=p))
    @test occursin("select_control",string(julia_expr(ws)))
    @test isempty(ws.kernels)
    @test only(transition!(ws,(similar(p),),nothing,g,p,true)) == p
end

@testset "native arithmetic preserves exceptions and publishes only completed updates" begin
    cut = PureKernel(eager_root;have=(:x,:choose),want=:result)
    inputs = (:x,:choose)
    method = R.ResolvedMethod(sources(:x,:choose,:result),inputs,(:result,),
        sequence(R.ResolvedCall((:result,),cut,inputs)))
    ws = prepare_julia(method,(x=4.0,choose=true,result=0.0))
    @test_throws DomainError transition!(ws,(nothing,),nothing,-1.0,false)
    @test transition!(ws,(nothing,),nothing,4.0,false) == (4.0,)

    # The observer retains the current value of a workspace-owned array so
    # a partial assignment would be visible even though the transition threw.
    observed = Ref(Float64[])
    observe = box(:observe,x -> (observed[] = x; true))
    root = PureKernel(pointwise_root;have=(:x,),want=:result)
    method = R.ResolvedMethod(sources(:input,:x,:seen),(:input,),(:x,),
        sequence(R.ResolvedPublish((:x,),(:input,)),R.ResolvedCall((:seen,),observe,(:x,)),
                 R.ResolvedCall((:x,),root,(:x,))))
    bad,good = [4.0,-1.0],[4.0,9.0]
    ws = prepare_julia(method,(input=good,x=good,seen=true))
    out = (fill(-10.0,2),)
    @test_throws DomainError transition!(ws,out,nothing,bad)
    @test observed[] == bad == [4.0,-1.0]
    @test out == ([-10.0,-10.0],)
    @test transition!(ws,out,nothing,good) == ([2.0,3.0],)
    @test warmbytes(ws, out, nothing, (good,)) == 0
end

@testset "peeled repeat captures count and publishes the correct exit" begin
    graph = sources(:n,:i,:x,:mark)
    record = R.ResolvedCall((:x,), box(:visit, (x,i) -> 10x+i), (:x,:i))
    loop = R.ResolvedPeelRepeat(:n, :i, sequence(record,R.ResolvedConst(:n,0)), sequence(record),
        (:x,:i), sequence(R.ResolvedConst(:mark,-1)), sequence(R.ResolvedConst(:mark,1)), (:x,:i,:mark))
    method = R.ResolvedMethod(graph, (:n,:i,:x), (:x,:i,:mark), sequence(loop))
    ws = prepare_julia(method, (n=0,i=0,x=0,mark=0))
    out = (nothing,nothing,nothing)
    for (n,want) in ((0,(0,-1,-1)), (1,(1,1,1)), (4,(1234,4,1)))
        args = (n,-1,0)
        @test transition!(ws, out, nothing, args...) == run_resolved(method, args...) == want
        @test warmbytes(ws, out, nothing, args) == 0
    end
    @test_throws ArgumentError transition!(ws, out, nothing, -1,-1,0)
end

@testset "a peeled repeat whose first round is the code of the later ones is one loop" begin
    graph = sources(:n,:i,:x,:mark)
    record = R.ResolvedCall((:x,), box(:visit, (x,i) -> 10x+i), (:x,:i))
    # Two sequences of equal code, as the scheduler makes them. A round writes
    # the count, which is read once.
    round() = sequence(record,R.ResolvedConst(:n,0))
    function prepared(opening)
        loop = R.ResolvedPeelRepeat(:n, :i, opening, round(), (:x,:i),
            sequence(R.ResolvedConst(:mark,-1)), sequence(R.ResolvedConst(:mark,1)), (:x,:i,:mark))
        method = R.ResolvedMethod(graph, (:n,:i,:x), (:x,:i,:mark), sequence(loop))
        method, prepare_julia(method, (n=0,i=0,x=0,mark=0))
    end
    places(ws) = count("ws.kernels.visit(", string(julia_expr(ws)))
    out = (nothing,nothing,nothing)
    # The second has one instruction more in its first round, which changes no value.
    for (opening, expected) in ((round(),1), (sequence(R.ResolvedConst(:n,0),round().instructions...),2))
        method, ws = prepared(opening)
        @test places(ws) == expected
        for (n,want) in ((0,(0,-1,-1)), (1,(1,1,1)), (4,(1234,4,1)))
            args = (n,-1,0)
            @test transition!(ws, out, nothing, args...) == run_resolved(method, args...) == want
            @test warmbytes(ws, out, nothing, args) == 0
        end
        @test_throws ArgumentError transition!(ws, out, nothing, -1,-1,0)
    end
end

@testset "parallel branch and loop carries" begin
    graph = sources(:p, :q, :flag, :n, :i)
    swap = R.ResolvedPublish((:p,:q), (:q,:p))
    body = sequence(R.ResolvedIf(:flag, sequence(swap), sequence(), (:p,:q)),
        R.ResolvedRepeat(:n, :i, sequence(swap, R.ResolvedConst(:n, 0)), (:p,:q,:i,:n)))
    method = R.ResolvedMethod(graph, (:p,:q,:flag,:n,:i), (:p,:q,:i), body)
    p, q = [1.,2.], [3.,4.]
    ws = prepare_julia(method, (;p,q,flag=true,n=1,i=0))
    out = (similar(p), similar(q), nothing)
    for n in 0:3, flag in (false,true)
        args = (p,q,flag,n,0)
        result = transition!(ws, out, nothing, args...)
        @test result == (isodd(n + flag) ? (q,p,n) : (p,q,n))
        @test result[1] === out[1] && result[2] === out[2]
        @test warmbytes(ws, out, nothing, args) == 0
    end
    @test p == [1,2] && q == [3,4]
    @test_throws ArgumentError transition!(ws, (p,out[2],nothing), nothing, p,q,true,1,0)
    @test_throws ArgumentError transition!(ws, (out[1],out[1],nothing), nothing, p,q,true,1,0)
    shared = zeros(3)
    @test_throws ArgumentError transition!(ws, (view(shared,1:2),view(shared,2:3),nothing),
        nothing, p,q,true,1,0)
    @test_throws DimensionMismatch transition!(ws, (ones(3),out[2],nothing), nothing, p,q,true,1,0)
    @test_throws ArgumentError transition!(ws, out, nothing, p,q,false,-1,0)
end

# RK's prepared result may be overwritten by its very next invocation.
@kernel shifted(x::Vector{Float64}) = begin
    y::Vector{Float64} = x .+ 1
    return y
end
@testset "prepared scratch, fan-out and independent workspaces" begin
    step = PureKernel(shifted; have=(:x,), want=:y)
    graph = sources(:q,:a,:b,:c)
    body = sequence(R.ResolvedPublish((:a,:b,:c), (:q,:q,:q)),
        R.ResolvedCall((:q,), step, (:q,)), R.ResolvedCall((:b,), step, (:q,)))
    method = R.ResolvedMethod(graph, (:q,), (:q,:a,:b,:c), body)
    q = [1.,2.,5.]
    examples = (;q,a=q,b=q,c=q)
    ws1, ws2 = prepare_julia(method, examples), prepare_julia(method, examples)
    @test !isempty(ws1.banks) && all(a !== b for (a,b) in zip(ws1.banks,ws2.banks))
    outs() = ntuple(_ -> similar(q), 4)
    out1, out2 = outs(), outs()
    @test transition!(ws1, out1, nothing, q) == (q .+ 1,q,q .+ 2,q)
    @test transition!(ws2, out2, nothing, -q) == (-q .+ 1,-q,-q .+ 2,-q)
    @test warmbytes(ws1, out2, nothing, (-q,)) == 0
    @test out1 == (q .+ 1,q,q .+ 2,q)
    @test q == [1.,2.,5.]
    reversed = view(q, lastindex(q):-1:firstindex(q))
    @test transition!(ws1, out2, nothing, reversed) ==
        (reversed .+ 1,reversed,reversed .+ 2,reversed)
    @test warmbytes(ws1, out2, nothing, (reversed,)) == 0
    @test_throws ArgumentError transition!(ws1, (q,out2[2:end]...), nothing, reversed)
end

@testset "borrowed multi-output calls and nested caller destinations" begin
    g = sources(:a,:b,:state)
    swap = box(:swap, (a,b) -> (b,a))
    pack = box(:pack, (a,b) -> (position=a, info=(sum(a),b)))
    m = R.ResolvedMethod(g, (:a,:b), (:state,), sequence(
        R.ResolvedCall((:a,:b), swap, (:a,:b)), R.ResolvedCall((:a,:b), swap, (:a,:b)),
        R.ResolvedCall((:state,), pack, (:a,:b))))
    a, b = Float32[1,3], Float32[5,8]
    ws = prepare_julia(m, (;a,b,state=(position=a,info=(0f0,b))))
    out = ((position=similar(a),info=(nothing,similar(b))),)
    @test transition!(ws, out, nothing, a,b) == run_resolved(m,a,b)
    @test warmbytes(ws, out, nothing, (a,b)) == 0
    @test_throws ArgumentError transition!(ws, ((position=similar(a),info=(nothing,a)),), nothing, a,b)
    @test_throws ArgumentError transition!(ws, ((info=(nothing,b),position=a),), nothing, a,b)
end

function replace_row!(dest, source, row, rhs)
    dest === source || copyto!(dest, source)
    copyto!(view(dest, row, :), rhs)
    dest
end
@testset "overlapping checkpoint row and snapshot" begin
    graph = sources(:bank,:old,:row,:rhs,:n)
    full_copies = Ref(0)
    function update!(dest, source, i, rhs)
        full_copies[] += dest !== source
        replace_row!(dest, source, i, rhs)
    end
    replace_row = box(:replace_row, (a,i,v) -> replace_row!(similar(a), a, i, v);
        into! = update!, reuse_first=true)
    update = R.ResolvedCall((:bank,), replace_row, (:bank,:row,:rhs))
    program = R.ResolvedMethod(graph, (:bank,:row,:rhs,:n), (:bank,:old),
        sequence(R.ResolvedPublish((:old,), (:bank,)),
                 R.ResolvedRepeat(:n, nothing, sequence(update), (:bank,))))
    bank = [1 3 5 7; 2 5 8 11]
    rhs = view(bank, 2, 4:-1:1)
    ws = prepare_julia(program, (;bank,old=bank,row=2,rhs,n=4))
    out = (similar(bank), similar(bank))
    @test transition!(ws, out, nothing, bank,2,rhs,4) == run_resolved(program,bank,2,rhs,4) ==
        ([1 3 5 7; 11 8 5 2],bank)
    @test full_copies[] == 1
    @test rhs == [11,8,5,2] && bank == [1 3 5 7; 2 5 8 11]
    @test warmbytes(ws, out, nothing, (bank,2,rhs,4)) == 0
end

struct GaussianOracle
    calls::Base.RefValue{Int}
    scale::Float64
end
function (f::GaussianOracle)(g, q, control)
    f.calls[] += 1
    value = 0.0
    for i in eachindex(q,g)
        g[i] = -q[i] * (control * f.scale)
        value += q[i] * g[i] / 2
    end
    value
end

@testset "joint oracle, test region, early exit and changed target" begin
    # A workspace contains neither this fallback model nor its type.
    fallback = (q,c) -> error("the emitted path invoked the interpreter oracle")
    grad = box(:evaluate, fallback)
    graph = MethodGraph([Quantity(:q), Quantity(:control), Quantity(:i), Quantity(:limit),
        Quantity(:ok), Quantity(:threshold), Quantity(:value), Quantity(:g), Quantity(:key),
        Quantity(:pair, (:q,:control), grad)])
    body = sequence(
        R.ResolvedCompute(:pair),
        R.ResolvedCall((:value,:g), box(:unpack, identity), (:pair,)),
        R.ResolvedWhile(sequence(R.ResolvedCall((:ok,), box(:keep, (i,n,v,t) -> i < n && v >= t),
            (:i,:limit,:value,:threshold))), :ok,
            sequence(R.ResolvedCall((:q,), PureKernel(shifted;have=(:x,),want=:y), (:q,)),
                R.ResolvedCall((:value,:g), grad, (:q,:control)),
                R.ResolvedCall((:key,), box(:uniform, rand), ()),
                R.ResolvedCall((:i,), box(:inc, i -> i+1), (:i,))),
            (:q,:value,:g,:i,:ok,:key)))
    method = R.ResolvedMethod(graph, (:q,:control,:i,:limit,:threshold,:key), (:q,:value,:g,:i,:ok,:key), body)
    q = [1.,2.]
    ws = prepare_julia(method, (;q,control=1.,i=0,limit=2,ok=false,threshold=0.,
        value=0.,g=q,pair=(0.,q),key=0.), gradient=:evaluate)
    out = (similar(q),nothing,similar(q),nothing,nothing,nothing)
    # Both preparations can use the same compiled driver, irrespective of fallback model type.
    alternate_calls = Ref(0)
    alternate = let f = GaussianOracle(alternate_calls, 2.)
        (g,x,c) -> f(g,x,c)
    end
    default_calls = Ref(0)
    for (oracle,scale,calls) in ((GaussianOracle(default_calls,1.),1.,default_calls),
                                 (alternate,2.,alternate_calls))
        for (limit,threshold,steps) in ((0,-Inf,0),(1,-Inf,1),(4,-9.0,scale == 1 ? 2 : 1))
            args = (q,1.,0,limit,threshold,0.)
            calls[] = 0
            x, ell, g, i, ok, key = transition!(ws, out, oracle, args...)
            @test x == q .+ steps && g == -scale .* x && ell == sum(x .* g) / 2
            @test i == steps && !ok && 0 <= key < 1
            @test calls[] == 1 + steps
            @test warmbytes(ws, out, oracle, args) == 0
        end
    end
    original = copy(out[1])
    throwing = (dest, q, control) -> (fill!(dest, NaN); error("oracle failed"))
    @test_throws ErrorException transition!(ws, out, throwing, q,1.,0,1,-Inf,0.)
    @test original == out[1] && q == [1.,2.]
end

@testset "sampler identity is independent of the fallback model" begin
    function setup(f)
        kernel = box(:value_gradient, f)
        g = sources(:q,:c,:v,:g)
        m = R.ResolvedMethod(g, (:q,:c), (:v,:g),
            sequence(R.ResolvedCall((:v,:g),kernel,(:q,:c))))
        prepare_julia(m, (q=zeros(2),c=1.,v=0.,g=zeros(2)); gradient=:value_gradient)
    end
    w1 = setup((q,c) -> error("fallback A"))
    w2 = setup((q,c) -> error("fallback B"))
    @test typeof(w1) === typeof(w2)
    @test w1.driver === w2.driver && isempty(w1.kernels) && isempty(w2.kernels)
    x = [2.,3.]
    out = (nothing, similar(x))
    good!(g,q,c) = (g .= c .* q; sum(g))
    bad!(g,q,c) = (fill!(g, NaN); error("target failed"))
    bound = bind_julia_oracle(w1, good!)
    @test typeof(bound) === typeof(bind_julia_oracle(w2,bad!))
    @test transition!(w1,out,bound,x,2.) == (10., [4.,6.])
    @test warmbytes(w1,out,bound,(x,2.)) == 0
    @test_throws ErrorException transition!(w1,out,bind_julia_oracle(w1,bad!),x,2.)
    @test out[2] == [4.,6.]
    for target in ((args...) -> 1f0, bind_julia_oracle(w1, (args...) -> 1f0))
        @test_throws "returned a `Float32` for" transition!(w1,out,target,x,2.)
    end
    @test transition!(w1,out,bound,view(x,2:-1:1),3.) == (15.,[9.,6.])
    @test w1.oracle_frames[1].args === w1.oracle_frames[1].scratch
    @test w1.oracle_frames[1] !== w2.oracle_frames[1]
end

@testset "a target is refused where no call of the method would run it" begin
    calls = Ref(0)
    own(q, c) = (c * sum(q), c .* q)                 # the kernel's own binding
    target!(g, q, c) = (calls[] += 1; copyto!(g, q); 7.)
    method = R.ResolvedMethod(sources(:q,:c,:v,:g), (:q,:c), (:v,:g),
        sequence(R.ResolvedCall((:v,:g), box(:value_gradient, own), (:q,:c))))
    proto = (q=zeros(2), c=1., v=0., g=zeros(2))
    q = [1., 2.]
    # A name that no call of the method has is refused at preparation, by the name.
    @test_throws ArgumentError prepare_julia(method, proto; gradient=:value_gradien)
    @test_throws "gradient = :value_gradien" prepare_julia(method, proto; gradient=:value_gradien)
    # A workspace without a gradient call is handed `nothing` and runs the kernel's own binding.
    without = prepare_julia(method, proto)
    out = (nothing, [-1., -1.])
    @test transition!(without, out, nothing, q, 3.) == (9., [3., 6.])
    @test transition!(without, out, nothing; inputs=(q, 3.)) == (9., [3., 6.])
    # A function would never be called there. Both forms of the call refuse it, in the words of the bind.
    refusal = "no reachable gradient call in this workspace"
    out[2] .= -1
    @test_throws ArgumentError transition!(without, out, target!, q, 3.)
    @test_throws refusal transition!(without, out, target!, q, 3.)
    @test_throws refusal transition!(without, out, target!; inputs=(q, 3.))
    @test_throws refusal bind_julia_oracle(without, target!)
    # A handle of another workspace is no more called than a function.
    with = prepare_julia(method, proto; gradient=:value_gradient)
    @test_throws refusal transition!(without, out, bind_julia_oracle(with, target!), q, 3.)
    @test calls[] == 0 && out[2] == [-1., -1.]
    # With the name, the same function is called.
    @test transition!(with, out, target!, q, 3.) == (7., q) && calls[] == 1
end

@testset "a function handed over as itself is bound by the workspace, and a warm call allocates nothing" begin
    method = R.ResolvedMethod(sources(:q,:c,:v,:g), (:q,:c), (:v,:g),
        sequence(R.ResolvedCall((:v,:g), box(:value_gradient, (q, c) -> error("the kernel's own binding")), (:q,:c))))
    ws = prepare_julia(method, (q=zeros(2), c=1., v=0., g=zeros(2)); gradient=:value_gradient)
    q = [1., 2.]
    args = (q, 3.)
    out = (nothing, zeros(2))
    offsets = [10.]
    closure = let offsets = offsets
        (g, q, c) -> (g .= c .* q; offsets[1] + sum(g))         # a closure that captures an array
    end
    callable = ScaledTarget(2., 1.)
    # Each is called, in both forms of the call.
    @test transition!(ws, out, closure, args...) == (19., [3., 6.])
    @test transition!(ws, out, closure; inputs=args) == (19., [3., 6.])
    @test transition!(ws, out, callable, args...) == (19., [6., 12.])
    @test transition!(ws, out, callable; inputs=args) == (19., [6., 12.])
    # A warm call allocates nothing, in a caller compiled for the callable's type: inputs as arguments,
    # and the keyword. The package's other tests on bytes hand over top-level functions and mutable
    # structs, which Julia holds in a box anyway; these two it does not.
    @test warmbytes(ws, out, closure, args) == 0
    @test (ordered_bytes(ws, out, closure, args); ordered_bytes(ws, out, closure, args)) == 0
    @test warmbytes(ws, out, callable, args) == 0
    @test (ordered_bytes(ws, out, callable, args); ordered_bytes(ws, out, callable, args)) == 0
    # A call with another function than the last binds it, and that allocates once where Julia holds the
    # callable without a box: 16 bytes for this closure, 32 for the struct. An upper bound, so that a
    # change which boxes more, or at every call, is seen.
    @test change_bytes(ws, out, callable, closure, args) <= 16
    @test change_bytes(ws, out, closure, callable, args) <= 32
    # The workspace keeps the function it was last handed as itself. A handle that the caller keeps is
    # taken as it is, and a change of target through handles allocates nothing.
    transition!(ws, out, closure, args...)
    @test ws.bound.model === closure
    kept = (bind_julia_oracle(ws, closure), bind_julia_oracle(ws, callable))
    @test change_bytes(ws, out, kept[1], kept[2], args) == 0
    @test ws.bound.model === closure
    # The three forms run the same function: itself, behind the handle of the bind, and specialized.
    calls = Ref(0)
    counted!(g, q, c) = (calls[] += 1; g .= c .* q; sum(g))
    @test typeof(bind_julia_oracle(ws, counted!)) === typeof(bind_julia_oracle(ws, closure))
    @test specialize_julia_oracle(counted!) isa R._OwnJuliaOracle{typeof(counted!)}
    for target in (counted!, bind_julia_oracle(ws, counted!), specialize_julia_oracle(counted!))
        @test transition!(ws, out, target, args...) == (9., [3., 6.])
        @test transition!(ws, out, target; inputs=args) == (9., [3., 6.])
    end
    @test calls[] == 6
    # Either handle of the other kind is made from a handle, by the function behind it.
    @test specialize_julia_oracle(bind_julia_oracle(ws, counted!)) === specialize_julia_oracle(counted!)
    @test bind_julia_oracle(ws, specialize_julia_oracle(counted!)) === bind_julia_oracle(ws, counted!)
    # An array of another type than the prepared one reaches a function as a dense copy, and the
    # specialized form hands on the caller's array.
    seen = Any[]
    spy!(g, q, c) = (push!(seen, q); g .= c .* q; sum(g))
    reversed = view(q, 2:-1:1)
    @test transition!(ws, out, spy!, reversed, 3.) == (9., [6., 3.])
    @test only(seen) isa Vector{Float64} && only(seen) == [2., 1.]
    @test transition!(ws, out, specialize_julia_oracle(spy!), reversed, 3.) == (9., [6., 3.])
    @test seen[2] isa SubArray && seen[2] == [2., 1.]
end

@testset "a handle bound again is the handle" begin
    calls = Ref(0)
    target!(g, q, c) = (calls[] += 1; copyto!(g, q); 7.)
    method = R.ResolvedMethod(sources(:q,:c,:v,:g), (:q,:c), (:v,:g),
        sequence(R.ResolvedCall((:v,:g), box(:value_gradient, (q, c) -> (c * sum(q), c .* q)), (:q,:c))))
    proto = (q=zeros(2), c=1., v=0., g=zeros(2))
    ws = prepare_julia(method, proto; gradient=:value_gradient)
    q = [1., 2.]
    out = (nothing, zeros(2))
    bound = bind_julia_oracle(ws, target!)
    # A helper that binds whatever it is handed gets the handle back, and the transition calls the function.
    @test bind_julia_oracle(ws, bound) === bound
    @test transition!(ws, out, bind_julia_oracle(ws, bind_julia_oracle(ws, target!)), q, 3.) == (7., q)
    @test calls[] == 1
    # The second bind makes the check of the first.
    @test_throws "no reachable gradient call in this workspace" bind_julia_oracle(prepare_julia(method, proto), bound)
end

# Its fields can have another order than the names on the left, so neither run takes them by their places. One result of
# a kernel is taken so: `left, right = f(x)` in update_syntax.jl.
@testset "a named tuple that a binding returns for two names is refused" begin
    swapped = box(:swapped, x -> (; gradient=-x, value=sum(x)))
    proto = (; x=[1., 2.], value=0., gradient=zeros(2))
    spec = MethodSpec(sources(keys(proto)...), Transition((:value, :gradient), swapped, (:x,)))
    @test_throws MethodError run!(MethodState(spec.graph; proto...), spec)
    method = resolve_method(spec; valid=keys(proto), outputs=(:value, :gradient))
    @test_throws MethodError run_resolved(method, (proto[n] for n in method.inputs)...)
    @test_throws DimensionMismatch transition!(prepare_julia(method, proto), (nothing, zeros(2)), nothing;
        inputs=Tuple(proto[n] for n in method.inputs))
end

# A scalar that the method makes has the type of its prototype (number_types.jl), so the target is handed each one in
# that type. Up to 0.1.98 the driver converted one of another type for the target alone.
@testset "a constant of another type than its prototype's is refused before the target is called" begin
    kernel = box(:eval, identity)
    function prepared(c, constant)
        proto = (; q=[3.], c, v=0., g=zeros(1))
        method = MethodSpec(sources(keys(proto)...), Sequence(SetValue(:c, constant),
            Transition((:v, :g), kernel, (:q, :c))))
        prepare_julia(resolve_method(method; valid=keys(proto), outputs=(:v, :g)), proto; gradient=:eval), values(proto)
    end
    @test_throws "sets `c` to the constant `2`" prepared(0., 2)
    @test_throws "sets `c` to the constant `0.5`" prepared(0, .5)
    seen = Any[]
    oracle!(g, x, c) = (push!(seen, c); copyto!(g, x); 7.)
    ws, args = prepared(0., 2.)
    for target in (oracle!, bind_julia_oracle(ws, oracle!))
        @test transition!(ws, (nothing, [-1.]), target, args...) == (7., [3.])
    end
    @test seen == [2., 2.]
end

@testset "a scalar of another type inside a tuple control is refused before the target is called" begin
    # The control is a tuple that a binding makes, with a `Float64` in its prototype.
    target = box(:eval, identity)
    q = [2., 3.]
    proto = (; q, c=(0., q), v=0., g=q)
    function prepared(make)
        graph = MethodGraph([Quantity(:q), Quantity(:v), Quantity(:g), Quantity(:c, (:q,), box(:make, make))])
        method = MethodSpec(graph, Sequence(Materialize(:c), Transition((:v, :g), target, (:q, :c))))
        program = resolve_method(method; valid=(:q, :v, :g), outputs=(:v, :g))
        prepare_julia(program, proto; gradient=:eval), map(n -> proto[n], program.inputs)
    end
    calls = Ref(0)
    oracle!(g, x, c) = (calls[] += 1; g .= x .* c[1]; sum(c[2]))
    dest = (nothing, similar(q))
    ws, args = prepared(q -> (2, q))
    for form in (oracle!, bind_julia_oracle(ws, oracle!))
        @test_throws "`make` returned an `Int64` for `c[1]`" transition!(ws, dest, form, args...)
    end
    @test iszero(calls[])
    ws, args = prepared(q -> (2., q))
    for form in (oracle!, bind_julia_oracle(ws, oracle!))
        @test transition!(ws, dest, form, args...) == (5., [4., 6.])
    end
    quiet!(g, x, c) = (g .= x .* c[1]; sum(c[2]))
    @test warmbytes(ws, dest, bind_julia_oracle(ws, quiet!), args) == 0
end

@testset "bound control retains its declared axes" begin
    target = box(:eval, identity)
    c = OffsetArray([2., 3., 4.], -1:1)
    q = [2.]
    program = R.ResolvedMethod(sources(:q, :c, :v, :g), (:q, :c), (:v, :g),
        sequence(R.ResolvedCall((:v, :g), target, (:q, :c))))
    ws = prepare_julia(program, (; q, c, v=0., g=q); gradient=:eval)
    oracle!(g, x, c) = (g .= x .* c[-1]; sum(g))
    out = (nothing, similar(q))
    @test transition!(ws, out, oracle!, q, c) == (4., [4.])
    bound = bind_julia_oracle(ws, oracle!)
    @test transition!(ws, out, bound, q, c) == (4., [4.])
    @test warmbytes(ws, out, bound, (q, c)) == 0
end

@testset "bound array controls allocate copy storage on first incompatible layout" begin
    target = box(:eval, identity)
    graph = MethodGraph([Quantity(:q), Quantity(:c), Quantity(:v), Quantity(:g),
        Quantity(:pair, (:q, :c), target)])
    method = MethodSpec(graph, Sequence(Materialize(:pair), Transition((:v, :g), target, (:q, :c))))
    program = resolve_method(method; valid=(:q, :c, :v, :g), outputs=(:pair, :v, :g))
    q = [2., 3.]
    control = reshape(collect(1.:256^2), 256, 256)
    proto = (; q, c=(; mass=control), v=0., g=q, pair=(0., q))
    ws = prepare_julia(program, proto; gradient=:eval)
    inputs(c) = map(n -> n === :c ? (; mass=c) : proto[n], program.inputs)
    dest = ((nothing, similar(q)), nothing, similar(q))
    oracle!(g, x, c) = (g .= x .* c.mass[1,1]; sum(g))
    @test length(ws.oracle_frames) == 2
    @test Base.summarysize(ws) < sizeof(control)
    args = inputs(control)
    @test transition!(ws, dest, oracle!, args...)[2] == 5.
    bound = bind_julia_oracle(ws, oracle!)
    @test transition!(ws, dest, bound, args...)[2] == 5.
    @test warmbytes(ws, dest, bound, args) == 0
    @test Base.summarysize(ws) < sizeof(control)

    rev = view(control, size(control, 1):-1:1, :)
    args = inputs(rev)
    @test transition!(ws, dest, bound, args...)[2] == 5 * rev[1,1]
    buffers = map(f -> f.scratch[end].mass, ws.oracle_frames)
    @test all(b -> b == rev && !Base.mightalias(b, control), buffers)
    @test warmbytes(ws, dest, bound, args) == 0
    @test map(f -> f.scratch[end].mass, ws.oracle_frames) === buffers
end

@testset "keyed momentum fills caller storage for diagonal and dense metrics" begin
    draw = nuts_randomness().momentum_and_tree
    g = sources(:key,:x,:mass,:p,:tree)
    m = R.ResolvedMethod(g, (:key,:x,:mass), (:p,:tree),
        sequence(R.ResolvedCall((:p,:tree),draw,(:key,:x,:mass))))
    x = ones(8)
    diagonal = collect(range(1.,2.,length=8))
    dense = Matrix(Diagonal(diagonal))
    dense[1,2] = dense[2,1] = 0.25
    for mass in (diagonal,dense)
        snapshot = copy(mass)
        ws = prepare_julia(m,(key=UInt64(1),x=x,mass=mass,p=x,tree=UInt64(1)))
        out = (similar(x),nothing)
        for key in UInt64[1,99,1]
            args = (key,x,mass)
            @test transition!(ws,out,nothing;inputs=args) == run_resolved(m,args...)
            @test warmbytes(ws,out,nothing,args) == 0
        end
        @test mass == snapshot && x == ones(8)
    end
end

@testset "indexed method storage preserves overlapping reads and checks bounds" begin
    graph = sources(:bank,:row,:i,:old)
    program = R.ResolvedMethod(graph, (:bank,:i,:row), (:bank,:old), sequence(
        R.ResolvedCall((:old,),R._ReadSlice{1}(0),(:bank,:i)),
        R.ResolvedCall((:bank,),R._ReplaceSlice{1}(0),(:bank,:i,:row))))
    bank = [1 3 5 7; 2 5 8 11]
    row = view(bank,2,4:-1:1)
    ws = prepare_julia(program,(;bank,i=1,row,old=row))
    out = (similar(bank),similar(row))
    args = (bank,1,row)
    expected = ([1 3 5 7; 11 8 5 2],[2,5,8,11])
    @test transition!(ws,out,nothing;inputs=args) == run_resolved(program,args...) == expected
    @test warmbytes(ws,out,nothing,args) == 0
    @test bank == [1 3 5 7; 2 5 8 11]
    for i in (-1,2)
        @test_throws BoundsError transition!(ws,out,nothing,bank,i,row)
        @test_throws BoundsError run_resolved(program,bank,i,row)
        @test_throws BoundsError invoke_kernel(R._ReplaceSlice{1}(0),bank,i,row)
    end
    @test_throws DimensionMismatch invoke_kernel(R._ReplaceSlice{1}(1),bank,1,[9])
    @test invoke_kernel(R._ReplaceSlice{1}(1),[1,2],1,9) == [9,2]
    @test_throws BoundsError invoke_kernel(R._ReadSlice{1}(0),zeros(0,4),0)
end

@testset "short and ordinary vector publications retain parallel RHS values" begin
    method = R.ResolvedMethod(sources(:x, :y), (:x, :y), (:x, :y),
        sequence(R.ResolvedPublish((:x, :y), (:y, :x))))
    wide = [ntuple(i -> offset + i, 33) for offset in 1:5]
    ws = prepare_julia(method, (x=wide, y=wide))
    @test transition!(ws, (similar(wide), similar(wide)), nothing, wide, reverse(wide)) ==
        (reverse(wide), wide)
    driver_type = typeof(prepare_julia(method, (x=zeros(1), y=zeros(1))).driver)
    for T in (Float32, Float64), n in (0:17..., 32, 33)
        x = T.(1:n)
        y = T.(n+1:2n)
        reversed = @view x[end:-1:1]
        ws = prepare_julia(method, (; x, y))
        out = (similar(y), similar(x))
        @test typeof(ws.driver) === driver_type
        @test transition!(ws, out, nothing, reversed, y) == (y, reverse(x))
        @test warmbytes(ws, out, nothing, (reversed, y)) == 0
        @test x == T.(1:n) && y == T.(n+1:2n)
    end
end

@testset "short indexed writes snapshot overlapping strided lanes" begin
    k = R._ReplaceSlice{1}(1)
    matrix = zeros(Float64, 2, 5)
    integers = collect(1:5)
    update! = R._julia_binding(k).into!
    @test update!(matrix, matrix, 1, integers)[1, :] == integers
    axis = Base.IdentityUnitRange(2:5)
    target = fill(-1, 3, 7)
    selected = view(target, :, axis)
    values = collect(11:17)
    update!(selected, selected, 2, view(values, axis))
    @test target[2, :] == [-1, 12, 13, 14, 15, -1, -1]
    @test all(==(-1), target[[1, 3], :])
    row = R._ReadSlice{1}(1)(selected, 2)
    @test axes(row, 1) == axis && all(j -> row[j] == values[j], axis)
    for T in (Float32, Float64), n in (1:17..., 31, 32, 33)
        matrix = reshape(T.(1:2n), 2, n)
        original = copy(matrix)
        # The runtime RHS may be a reversed row of the same destination.
        update!(matrix, matrix, 2, view(matrix, 2, n:-1:1))
        @test matrix[1, :] == original[1, :]
        @test matrix[2, :] == reverse(original[2, :])
        retained = copy(matrix)
        @test_throws DimensionMismatch update!(matrix, matrix, 2, ones(T, n+1))
        @test_throws BoundsError update!(matrix, matrix, 3, ones(T, n))
        @test isequal(matrix, retained)
    end
end

@testset "compiled NUTS agrees with resolved execution for a complete transition" begin
    q = [0.1,0.2]
    target = box(:eval, (x,c) -> (-dot(x,x)/2, -x))
    method = reactive_nuts_method(;value_and_gradient=target, rule=:dynamichmc)
    valid, outputs = nuts_inputs(method), nuts_outputs(method)
    program = resolve_method(method;valid,outputs)
    p = reactive_nuts_prototypes(method; key=UInt64(97),position=q,control=1.,step_size=0.25,
        inverse_mass=ones(2),max_depth=3,logdensity=-dot(q,q)/2,gradient=-q)
    ws = prepare_julia(program,p;gradient=:eval)
    for d in (5, 8, 33)
        x = zeros(d)
        other = reactive_nuts_prototypes(method; key=UInt64(97), position=x,
            control=1., step_size=0.25, inverse_mass=ones(d), max_depth=3,
            logdensity=0., gradient=-x)
        @test typeof(prepare_julia(program, other; gradient=:eval)) === typeof(ws)
    end
    calls = Ref(0)
    function oracle!(g, x, control)
        calls[] += 1
        g .= .-x
        -dot(x,x)/2
    end
    args = map(n -> p[n], valid)
    out = map(n -> p[n] isa AbstractArray ? similar(p[n]) : nothing, outputs)
    actual = transition!(ws,out,oracle!;inputs=args)
    @test actual == run_resolved(program,args...)
    @test calls[] == actual[findfirst(==(:n_states),outputs)] > 0
    @test ordered_bytes(ws,out,oracle!,args) == 0
end

import LogExpFunctions

@kernel inline_logaddexp_neg(a, b) = begin
    r = LogExpFunctions.logaddexp(a, -b)
end
@kernel inline_prob_inv(a, b) = begin
    r = inv(one(a) + exp(a - b))
end
@kernel inline_multi_local(initial, energy) = begin
    delta = initial - energy
    r = ifelse(isnan(delta), oftype(delta, -Inf), delta)
end
@kernel inline_tuple_second(pair) = begin
    r = pair[2]
end
@kernel inline_undotted_step(q, dt, p) = begin
    q2 = q + dt * p
end
@kernel inline_undotted_chain(q, dt, p) = begin
    q2 = (q + p - dt * p) / dt
end
@kernel inline_undotted_shared(q, dt, p) = begin
    move = dt * p
    q2 = (q + move) - move / dt
end
@kernel inline_undotted_dense(q, M, p) = begin
    q2 = q + M * p
end
@kernel inline_dense_vel(M, p) = begin
    v = M * p
end

# Whether the one kernel that the driver passes on fills the result's slot itself: ReactiveKernels
# answers for its writer, the text hands it the slot, and the store is given that slot and no copy.
function fills_slot(ws)
    kernel = only(ws.kernels)
    applicable(writes_directly, kernel) && writes_directly(kernel) || return false
    stores = Expr[]
    walk(x) = if x isa Expr
        Meta.isexpr(x, :call) && first(x.args) === :_julia_store! && push!(stores, x)
        foreach(walk, x.args)
    end
    walk(julia_expr(ws))
    any(stores) do store
        slot, value = store.args[2:3]
        Meta.isexpr(value, :block, 2) && last(value.args) === slot &&
            Meta.isexpr(first(value.args), :call) && first(value.args).args[2] === slot
    end
end

@testset "scalar, tuple and matmul inlining and direct undotted array writes" begin
    single_method(k, ins, outs) = R.ResolvedMethod(
        sources(unique((ins..., outs...))...), ins, outs,
        sequence(R.ResolvedCall(outs, k, ins)))

    ws_lae = prepare_julia(single_method(PureKernel(inline_logaddexp_neg; have=(:a,:b), want=:r), (:a,:b), (:r,)), (a=0.3,b=0.7,r=0.0))
    @test isempty(ws_lae.kernels)
    @test transition!(ws_lae, (nothing,), nothing, 0.3, 0.7) == (LogExpFunctions.logaddexp(0.3, -0.7),)

    ws_inv = prepare_julia(single_method(PureKernel(inline_prob_inv; have=(:a,:b), want=:r), (:a,:b), (:r,)), (a=-1.2,b=-0.5,r=0.0))
    @test isempty(ws_inv.kernels)
    @test transition!(ws_inv, (nothing,), nothing, -1.2, -0.5) == (inv(1.0 + exp(-0.7)),)

    ws_loc = prepare_julia(single_method(PureKernel(inline_multi_local; have=(:initial,:energy), want=:r), (:i,:e), (:r,)), (i=-2.0,e=-1.5,r=0.0))
    @test isempty(ws_loc.kernels)
    @test transition!(ws_loc, (nothing,), nothing, -2.0, -1.5) == (-0.5,)
    @test transition!(ws_loc, (nothing,), nothing, -2.0, NaN) == (-Inf,)

    arr3 = reshape(collect(1.0:8.0), 2, 2, 2)
    ws_prj = prepare_julia(single_method(PureKernel(inline_tuple_second; have=(:pair,), want=:r), (:pair,), (:out3,)), (pair=(0.5, arr3), out3=arr3))
    @test isempty(ws_prj.kernels) && length(ws_prj.banks) == 1
    out3 = similar(arr3)
    @test transition!(ws_prj, (out3,), nothing, (0.5, arr3)) == (arr3,)
    @test warmbytes(ws_prj, (out3,), nothing, ((0.5, arr3),)) == 0

    q, p = [1.0, 2.0, 3.0], [4.0, -1.0, 2.0]
    ws_undot = prepare_julia(single_method(PureKernel(inline_undotted_step; have=(:q,:dt,:p), want=:q2), (:q,:dt,:p), (:q2,)), (q=q,dt=0.25,p=p,q2=q))
    @test fills_slot(ws_undot)
    qdest = similar(q)
    @test transition!(ws_undot, (qdest,), nothing, q, 0.25, p) == (q .+ 0.25 .* p,)
    @test warmbytes(ws_undot, (qdest,), nothing, (q, 0.25, p)) == 0

    ws_chain = prepare_julia(single_method(PureKernel(inline_undotted_chain; have=(:q,:dt,:p), want=:q2), (:q,:dt,:p), (:q2,)), (q=q,dt=0.25,p=p,q2=q))
    @test fills_slot(ws_chain)
    @test transition!(ws_chain, (qdest,), nothing, q, 0.25, p) == ((q + p - 0.25 * p) / 0.25,)
    @test warmbytes(ws_chain, (qdest,), nothing, (q, 0.25, p)) == 0
    # ReactiveKernels joins each expression into one loop. Only the result
    # needs storage. The two conversion banks stay empty for dense inputs.
    for ws in (ws_undot, ws_chain)
        @test only(b for b in ws.banks if b isa AbstractArray) === ws.banks.q2_buffer
        @test ws.banks.q_buffer.value === ws.banks.p_buffer.value === nothing
    end
    # The driver also leaves a shared intermediate or a matrix product to ReactiveKernels.
    ws_shared = prepare_julia(single_method(PureKernel(inline_undotted_shared; have=(:q,:dt,:p), want=:q2), (:q,:dt,:p), (:q2,)), (q=q,dt=0.25,p=p,q2=q))
    @test length(ws_shared.kernels) == 1
    @test transition!(ws_shared, (qdest,), nothing, q, 0.25, p) == ((q + 0.25 * p) - 0.25 * p / 0.25,)

    M = [2.0 0.5 0.0; 0.5 1.5 -0.25; 0.0 -0.25 3.0]
    ws_dense = prepare_julia(single_method(PureKernel(inline_undotted_dense; have=(:q,:M,:p), want=:q2), (:q,:M,:p), (:q2,)), (q=q,M=M,p=p,q2=q))
    @test length(ws_dense.kernels) == 1
    @test transition!(ws_dense, (qdest,), nothing, q, M, p) == (q + M * p,)
    ws_mul = prepare_julia(single_method(PureKernel(inline_dense_vel; have=(:M,:p), want=:v), (:M,:p), (:v,)), (M=M,p=p,v=p))
    @test isempty(ws_mul.kernels)
    vdest = similar(p)
    @test transition!(ws_mul, (vdest,), nothing, M, p) == (M * p,)
    @test warmbytes(ws_mul, (vdest,), nothing, (M, p)) == 0
    # Self-overwriting `p = M * p` stages through spare without aliasing corruption.
    ws_self = prepare_julia(single_method(PureKernel(inline_dense_vel; have=(:M,:p), want=:v), (:M,:p), (:p,)), (M=M,p=p))
    @test isempty(ws_self.kernels)
    @test transition!(ws_self, (vdest,), nothing, M, p) == (M * p,)
    @test p == [4.0, -1.0, 2.0]
end

@kernel inline_zero_fill(total) = begin
    cleared = zero(total)
end
@kernel inline_zero_kept(total) = begin
    same = total .+ zero(total)
end
@kernel inline_zero_operand(x, shift, adds) = begin
    added = ifelse.(adds, x .- shift, zero(shift))
end
@kernel inline_zero_product(M, p) = begin
    v = M * zero(p)
end
@kernel inline_zero_field(sums) = begin
    cleared = zero(sums.total)
end
@kernel inline_zero_undotted(total, scale) = begin
    same = total - zero(total) + scale * zero(total)
end
@kernel inline_sum_two(a, b) = begin
    both = a .+ b
end

# `zero(total)` is the author's text for an emptied array. The driver writes it
# as a fill of the result's bank, which the store of a passed-on result wrote
# at the same instruction. No other name's value lies in that bank.
@testset "an undotted zero of a held array fills the result's bank" begin
    single_method(k, ins, outs) = R.ResolvedMethod(
        sources(unique((ins..., outs...))...), ins, outs,
        sequence(R.ResolvedCall(outs, k, ins)))
    clear = PureKernel(inline_zero_fill; have=(:total,), want=:cleared)
    # Ones, so that every cell must change and `Bool` and `UInt8` can hold the values.
    for T in (Float64, Float32, Float16, Int, Int8, UInt8, Bool)
        total = ones(T, 3)
        dest = similar(total)
        ws = prepare_julia(single_method(clear, (:total,), (:cleared,)), (total=total, cleared=total))
        @test isempty(ws.kernels)
        @test transition!(ws, (dest,), nothing, total) == (zero(total),)
        @test total == ones(T, 3)
        @test warmbytes(ws, (dest,), nothing, (total,)) == 0
        # The name's own next value, `total = zero(total)`, leaves the caller's array as it was.
        ws_self = prepare_julia(single_method(clear, (:total,), (:total,)), (total=total,))
        @test isempty(ws_self.kernels)
        @test transition!(ws_self, (dest,), nothing, total) == (zero(total),)
        @test total == ones(T, 3)
        @test warmbytes(ws_self, (dest,), nothing, (total,)) == 0
        # A view as the caller's argument is read cell by cell, and its parent keeps its values.
        @test transition!(ws_self, (dest,), nothing, view(total, 3:-1:1)) == (zero(total),)
        @test total == ones(T, 3)
    end
    # A sum that holds Inf or NaN is emptied too, which a sum less itself would not be.
    broken = [Inf, NaN, -Inf, 1.0]
    ws = prepare_julia(single_method(clear, (:total,), (:total,)), (total=broken,))
    emptied = similar(broken)
    @test transition!(ws, (emptied,), nothing, broken) == (zeros(4),)
    matrix = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    ws = prepare_julia(single_method(clear, (:total,), (:total,)), (total=matrix,))
    @test isempty(ws.kernels)
    @test transition!(ws, (similar(matrix),), nothing, matrix) == (zeros(3, 2),)

    # The old values are still read, by the instruction that writes the same name.
    # ReactiveKernels gives the zeros a step of their own (since 0.2.289) and joins
    # neighbouring steps over the same vectors into one call of its own (since
    # 0.2.343), which `_julia_math` does not read. So the kernel is passed on, and its
    # writer fills the slot in one pass.
    total = [3.0, -1.0, 2.0]
    dest = similar(total)
    keep = PureKernel(inline_zero_kept; have=(:total,), want=:same)
    ws = prepare_julia(single_method(keep, (:total,), (:total,)), (total=total,))
    @test fills_slot(ws)
    @test transition!(ws, (dest,), nothing, total) == (total,)
    @test warmbytes(ws, (dest,), nothing, (total,)) == 0

    # The old values are still read, by another name: `kept` takes them before
    # `total` is emptied, and `both` reads `kept` and the emptied `total` after.
    add = PureKernel(inline_sum_two; have=(:a, :b), want=:both)
    body = sequence(R.ResolvedPublish((:kept,), (:total,)), R.ResolvedCall((:total,), clear, (:total,)),
        R.ResolvedCall((:both,), add, (:kept, :total)))
    prototypes = (total=total, kept=total, both=total)
    ws = prepare_julia(R.ResolvedMethod(sources(:total, :kept, :both), (:total,), (:kept, :total, :both), body),
        prototypes)
    @test isempty(ws.kernels)
    out = (similar(total), similar(total), similar(total))
    @test transition!(ws, out, nothing, total) == (total, zero(total), total)
    @test warmbytes(ws, out, nothing, (total,)) == 0
    # With `kept` and `total` in banks of the driver's own, and run twice.
    ws = prepare_julia(R.ResolvedMethod(sources(:total, :kept, :both), (:total,), (:both,), body), prototypes)
    @test isempty(ws.kernels)
    @test transition!(ws, (dest,), nothing, total) == (total,)
    @test transition!(ws, (dest,), nothing, 2 .* total) == (2 .* total,)
    @test total == [3.0, -1.0, 2.0]
    @test warmbytes(ws, (dest,), nothing, (total,)) == 0

    # A name that borrows declared data and is then emptied: the fill writes the
    # name's own bank, and the data keep their values.
    body = sequence(R.ResolvedPublish((:total,), (:given,)), R.ResolvedCall((:total,), clear, (:total,)))
    ws = prepare_julia(R.ResolvedMethod(sources(:given, :total), (:given,), (:total,), body),
        (given=total, total=total); data=(:given,))
    @test isempty(ws.kernels)
    @test transition!(ws, (dest,), nothing, total) == (zero(total),)
    @test total == [3.0, -1.0, 2.0]

    # An array that is a field of a record is held under the record's name. The
    # fill reads the field and writes the result's bank, never the record.
    sums = (total=total, count=3)
    field = PureKernel(inline_zero_field; have=(:sums,), want=:cleared)
    ws = prepare_julia(single_method(field, (:sums,), (:cleared,)), (sums=sums, cleared=total))
    @test isempty(ws.kernels)
    @test transition!(ws, (dest,), nothing, sums) == (zero(total),)
    @test total == [3.0, -1.0, 2.0]
    @test warmbytes(ws, (dest,), nothing, (sums,)) == 0

    # The zeros among a broadcast's operands: the kernel is passed on for the same
    # reason. With the dot, `zero.(shift)` is a part of the broadcast and no step.
    # ReactiveKernels writes it straight into the slot.
    x, shift, adds = [1.0, 2.0, 3.0], [0.5, 0.5, 0.5], [true, false, true]
    operand = PureKernel(inline_zero_operand; have=(:x, :shift, :adds), want=:added)
    ws = prepare_julia(single_method(operand, (:x, :shift, :adds), (:added,)), (x=x, shift=shift, adds=adds, added=x))
    @test fills_slot(ws)
    @test transition!(ws, (dest,), nothing, x, shift, adds) == ([0.5, 0.0, 2.5],)
    @test warmbytes(ws, (dest,), nothing, (x, shift, adds)) == 0

    # Zeros under an undotted minus and in a product with a scalar: passed on too,
    # because the zeros and the product come as one such call.
    undotted = PureKernel(inline_zero_undotted; have=(:total, :scale), want=:same)
    ws = prepare_julia(single_method(undotted, (:total, :scale), (:same,)), (total=total, scale=2.0, same=total))
    @test fills_slot(ws)
    @test transition!(ws, (dest,), nothing, total, 2.0) == (total,)
    @test warmbytes(ws, (dest,), nothing, (total, 2.0)) == 0

    # A matrix product reads an array and not a loop's cells: its zeros stay
    # ReactiveKernels' own array, and the kernel is passed on whole.
    M = [2.0 0.5 0.0; 0.5 1.5 -0.25; 0.0 -0.25 3.0]
    product = PureKernel(inline_zero_product; have=(:M, :p), want=:v)
    ws = prepare_julia(single_method(product, (:M, :p), (:v,)), (M=M, p=total, v=total))
    @test length(ws.kernels) == 1
    @test transition!(ws, (dest,), nothing, M, total) == (zeros(3),)
end

@kernel linked_two(y, w) = begin
    z = y .* w
    g = z .+ y
end
@kernel linked_three(y, w) = begin
    z = y .* w
    u = z .+ y
    g = u .* z
end
@kernel linked_share(y, w) = begin
    z = y ./ sum(y)
    g = z .+ w
end

# Several elementwise lines come from ReactiveKernels as one loop that the driver does not read.
# The driver passes the kernel on, and where ReactiveKernels answers that its writer fills an array
# of the caller in one pass, the writer is given the result's slot. Any other kernel fills an array
# of its own, which is copied into the slot as before.
@testset "linked elementwise lines fill the result's slot in one pass" begin
    single_method(k, ins, outs) = R.ResolvedMethod(
        sources(unique((ins..., outs...))...), ins, outs,
        sequence(R.ResolvedCall(outs, k, ins)))
    two, three = (PureKernel(k; have=(:y, :w), want=:g) for k in (linked_two, linked_three))
    plain_two(y, w) = y .* w .+ y
    plain_three(y, w) = (y .* w .+ y) .* (y .* w)
    for T in (Float64, Float32), (kernel, plain) in ((two, plain_two), (three, plain_three))
        y, w = T[1, -0.0, -3.5, NaN], T[0.5, 2, -1, 3]
        saved = copy(y), copy(w)
        dest = similar(y)
        ws = prepare_julia(single_method(kernel, (:y, :w), (:g,)), (; y, w, g=y))
        @test fills_slot(ws)
        @test isequal(transition!(ws, (dest,), nothing, y, w), (plain(y, w),))
        # The next call reads its own inputs.
        @test isequal(transition!(ws, (dest,), nothing, w, y), (plain(w, y),))
        @test warmbytes(ws, (dest,), nothing, (y, w)) == 0
        # A view is read through the bank of its input.
        @test isequal(transition!(ws, (dest,), nothing, view(y, 4:-1:1), w), (plain(y[4:-1:1], w),))
        @test isequal((y, w), saved)
        # The driver's type names no array's length, so another length compiles nothing again.
        long = prepare_julia(single_method(kernel, (:y, :w), (:g,)), (y=zeros(T, 9), w=zeros(T, 9), g=zeros(T, 9)))
        @test typeof(long) === typeof(ws)
        # Computed in the destination itself, as a prepared sampler asks.
        into_dest = prepare_julia(single_method(kernel, (:y, :w), (:g,)), (; y, w, g=y); _destinations=(dest,))
        @test fills_slot(into_dest) && !haskey(into_dest.banks, :g_buffer) && haskey(ws.banks, :g_buffer)
        @test isequal(transition!(into_dest, (dest,), nothing, y, w), (plain(y, w),))
    end

    # The name's own next value. From the second pass on the call reads the array it filled last,
    # so it fills the spare.
    y, w = [1.0, -2.0, 0.5], [0.25, 0.5, -1.0]
    dest = similar(y)
    steps = R.ResolvedMethod(sources(:y, :w, :n), (:y, :w, :n), (:y,),
        sequence(R.ResolvedRepeat(:n, nothing, sequence(R.ResolvedCall((:y,), two, (:y, :w))), (:y,))))
    ws = prepare_julia(steps, (; y, w, n=3))
    @test fills_slot(ws)
    for n in 0:4
        expected = foldl((v, _) -> plain_two(v, w), 1:n; init=y)
        @test transition!(ws, (dest,), nothing, y, w, n) == (expected,)
    end
    @test y == [1.0, -2.0, 0.5] && w == [0.25, 0.5, -1.0]
    @test warmbytes(ws, (dest,), nothing, (y, w, 3)) == 0

    # A quantity that holds the caller's own array is read where it is: the pass writes no argument.
    held = R.ResolvedMethod(sources(:y, :w, :held, :g), (:y, :w), (:held, :g),
        sequence(R.ResolvedPublish((:held,), (:y,)), R.ResolvedCall((:g,), two, (:held, :w))))
    ws = prepare_julia(held, (; y, w, held=y, g=y))
    @test fills_slot(ws)
    @test !occursin("_julia_own!", string(julia_expr(ws)))
    out = (similar(y), similar(y))
    @test transition!(ws, out, nothing, y, w) == (y, plain_two(y, w))
    @test y == [1.0, -2.0, 0.5] && out[1] !== y
    @test warmbytes(ws, out, nothing, (y, w)) == 0

    # Declared data are read as the caller's array. An array type of their own takes the kernel's
    # own array and the copy, since the kernel is then prepared for more than one type.
    ws = prepare_julia(single_method(two, (:y, :w), (:g,)), (; y, w, g=y); data=(:w,))
    @test fills_slot(ws)
    @test transition!(ws, (dest,), nothing, y, w) == (plain_two(y, w),)
    @test_throws DimensionMismatch transition!(ws, (dest,), nothing, y, [1.0, 2.0])
    ws = prepare_julia(single_method(two, (:y, :w), (:g,)), (; y, w=view(w, 3:-1:1), g=y); data=(:w,))
    @test !fills_slot(ws)
    @test transition!(ws, (dest,), nothing, y, view(w, 3:-1:1)) == (plain_two(y, w[3:-1:1]),)

    # A result of other axes is refused before the destination is written, and one of another
    # element type is not converted.
    ws = prepare_julia(single_method(two, (:y, :w), (:g,)), (; y, w, g=zeros(2)); _destinations=(zeros(2),))
    short = [7.0, 7.0]
    @test_throws DimensionMismatch transition!(ws, (short,), nothing, y, w)
    @test short == [7.0, 7.0]
    ws = prepare_julia(single_method(two, (:y, :w), (:g,)), (; y, w, g=Float32.(y)))
    @test !fills_slot(ws)
    @test_throws MethodError transition!(ws, (similar(y, Float32),), nothing, y, w)

    # The writer of a kernel that calls a reduction makes arrays of its own, so it is not taken.
    share = PureKernel(linked_share; have=(:y, :w), want=:g)
    ws = prepare_julia(single_method(share, (:y, :w), (:g,)), (; y=abs.(y), w, g=y))
    @test !fills_slot(ws)
    @test transition!(ws, (dest,), nothing, abs.(y), w) == (abs.(y) ./ sum(abs.(y)) .+ w,)
    @test warmbytes(ws, (dest,), nothing, (abs.(y), w)) == 0

    # A kernel of a bound template shares its program with the template's other bindings. A writer
    # would be a program for one of them, so the driver does not ask, although the answer is yes.
    for bound in ([0.25, 0.5, -1.0], [2.0, -3.0, 4.0])
        prepared = prepare(linked_two; have=(:y, :w), want=:g, bound=(; w=bound))
        @test !isnothing(prepared.rebinding) && writes_directly(prepare_into(prepared, y))
        ws = prepare_julia(single_method(PureKernel(linked_two, prepared, (:y,), :g, nothing), (:y,), (:g,)), (; y, g=y))
        @test !fills_slot(ws)
        @test transition!(ws, (dest,), nothing, y) == (plain_two(y, bound),)
    end

    # Lines over matrices of one size are one loop too, written straight into the slot.
    A, B = [1.0 2.0; 3.0 4.0; 5.0 6.0], [0.5 1.0; -2.0 0.25; 0.0 1.0]
    ws = prepare_julia(single_method(two, (:y, :w), (:g,)), (y=A, w=B, g=A))
    @test fills_slot(ws)
    @test transition!(ws, (similar(A),), nothing, A, B) == (plain_two(A, B),)
    @test warmbytes(ws, (similar(A),), nothing, (A, B)) == 0
end

@kernel inline_length_rise(first_mean, second_mean, position) = begin
    rise = (second_mean - first_mean) / sqrt(oftype(first_mean, length(position)) / 2)
end
@kernel inline_entry_is(verdict) = begin
    stopped = verdict[1] == 4
end
@kernel inline_entry_shift(x) = begin
    shifted = x .- x[1]
end
@kernel inline_entry_field(sums) = begin
    mean = sums.total[2] / length(sums.total)
end
@kernel inline_entry_corner(M) = begin
    corner = M[2, 3] - M[1, 1]
end
@kernel inline_entry_at(x, i) = begin
    r = x[i] + 1.0
end
@kernel inline_entry_last(x) = begin
    r = x[end] + 1.0
end
@kernel inline_part_at(pair, i) = begin
    r = pair[i] + 1.0
end
@kernel inline_side_at(sides, left) = begin
    r = sides[left] + 1.0
end

# The driver gives each broadcast to a small function of its own. It is Julia's broadcast there as well.
@testset "a broadcast of the driver has a function of its own" begin
    kick = PureKernel(momentum_step; have=(:p, :dt, :g), want=:updated)
    names = (:momentum, :dt, :gradient)
    method = R.ResolvedMethod(sources(names...), names, (:momentum,),
        sequence(R.ResolvedCall((:momentum,), kick, (:momentum, :dt, :gradient))))
    p, g = randn(Xoshiro(3), 100), randn(Xoshiro(4), 100)
    ws = prepare_julia(method, (momentum=p, dt=0.25, gradient=g))
    @test occursin(r"_julia_apart\(\w+\) \.= momentum \.\+ dt \.\* gradient", string(julia_expr(ws)))
    @test transition!(ws, (similar(p),), nothing, p, 0.25, g) == (p .+ 0.25 .* g,)
    @test warmbytes(ws, (similar(p),), nothing, (p, 0.25, g)) == 0

    apart!(z, x, s, y) = (_julia_apart(z) .= x .+ s .* y)
    plain!(z, x, s, y) = (z .= x .+ s .* y)
    z = zeros(100)
    @test apart!(z, p, 0.25, g) === z && z == plain!(zeros(100), p, 0.25, g)
    # Lengths that do not fit stop, and one number in the place of an array is taken, as Julia does.
    outcome(f, lengths) = try f(zeros(lengths[1]), ones(lengths[2]), 0.25, ones(lengths[3])) catch e; typeof(e) end
    for lengths in ((9, 10, 10), (10, 9, 10), (10, 10, 9), (10, 1, 10))
        @test outcome(apart!, lengths) == outcome(plain!, lengths)
    end
    @test outcome(apart!, (9, 10, 10)) === outcome(apart!, (10, 10, 9)) === DimensionMismatch
    # A destination that overlaps its operands in part: they are read as they were before the call.
    shifted(f) = (v = collect(1.0:6.0); f(view(v, 2:6), view(v, 1:5), 2.0, view(v, 1:5)); v)
    @test shifted(apart!) == shifted(plain!) == [1.0, 3.0, 6.0, 9.0, 12.0, 15.0]
end

# `length(position)` and `verdict[1]` are the author's texts for the number of
# an array's cells and for one of them. The driver writes both as they stand.
@testset "the length of a held array, and its entry at a place written as an integer" begin
    single_method(k, ins, outs) = R.ResolvedMethod(
        sources(unique((ins..., outs...))...), ins, outs,
        sequence(R.ResolvedCall(outs, k, ins)))

    # The warm-up's rise of the log density divides by a root of the dimension (`_whmc_rise`).
    position = zeros(8)
    rise = PureKernel(inline_length_rise; have=(:first_mean, :second_mean, :position), want=:rise)
    ws = prepare_julia(single_method(rise, (:first_mean, :second_mean, :position), (:rise,)),
        (first_mean=1.0, second_mean=3.0, position=position, rise=0.0))
    @test isempty(ws.kernels) && occursin("length(position)", string(julia_expr(ws)))
    @test transition!(ws, (nothing,), nothing, 1.0, 3.0, position) == (1.0,)
    @test transition!(ws, (nothing,), nothing, -2.0, 4.0, position) == (3.0,)
    @test warmbytes(ws, (nothing,), nothing, (1.0, 3.0, position)) == 0

    # Its test of the quorum's verdict reads the first of four numbers (`_whmc_left_out`).
    verdict = [0.0, NaN, NaN, NaN]
    left_out = PureKernel(inline_entry_is; have=(:verdict,), want=:stopped)
    ws = prepare_julia(single_method(left_out, (:verdict,), (:stopped,)), (verdict=verdict, stopped=false))
    @test isempty(ws.kernels) && occursin("verdict[1]", string(julia_expr(ws)))
    @test transition!(ws, (nothing,), nothing, verdict) == (false,)
    @test transition!(ws, (nothing,), nothing, [4.0, NaN, NaN, NaN]) == (true,)
    @test transition!(ws, (nothing,), nothing, [3.0, 4.0, 4.0, 4.0]) == (false,)
    @test warmbytes(ws, (nothing,), nothing, (verdict,)) == 0

    # An entry among a broadcast's operands is read once, before the loop writes a cell.
    x = [3.0, -1.0, 2.0]
    dest = similar(x)
    shift = PureKernel(inline_entry_shift; have=(:x,), want=:shifted)
    ws = prepare_julia(single_method(shift, (:x,), (:shifted,)), (x=x, shifted=x))
    @test isempty(ws.kernels)
    @test transition!(ws, (dest,), nothing, x) == ([0.0, -4.0, -1.0],)
    @test warmbytes(ws, (dest,), nothing, (x,)) == 0
    # As the name's own next value, with the name in a bank of the driver's own:
    # `x = x .- x[1]` takes the old first cell for every cell.
    body = sequence(R.ResolvedPublish((:x,), (:given,)), R.ResolvedCall((:x,), shift, (:x,)))
    ws = prepare_julia(R.ResolvedMethod(sources(:given, :x), (:given,), (:x,), body), (given=x, x=x))
    @test isempty(ws.kernels)
    @test transition!(ws, (dest,), nothing, x) == ([0.0, -4.0, -1.0],)
    @test x == [3.0, -1.0, 2.0]
    @test warmbytes(ws, (dest,), nothing, (x,)) == 0

    # Of an array that is a field of a record, and of a matrix with a place for each axis.
    sums = (total=x, count=3)
    field = PureKernel(inline_entry_field; have=(:sums,), want=:mean)
    ws = prepare_julia(single_method(field, (:sums,), (:mean,)), (sums=sums, mean=0.0))
    @test isempty(ws.kernels)
    @test transition!(ws, (nothing,), nothing, sums) == (-1.0 / 3,)
    # The matrix differs across its diagonal, so the two places keep their order.
    M = [2.0 0.5 0.0; 0.25 1.5 -0.75; 0.0 -0.25 3.0]
    corner = PureKernel(inline_entry_corner; have=(:M,), want=:corner)
    ws = prepare_julia(single_method(corner, (:M,), (:corner,)), (M=M, corner=0.0))
    @test isempty(ws.kernels)
    @test transition!(ws, (nothing,), nothing, M) == (-2.75,)

    # A place that is a value of the run is not written out: the kernel is passed on whole.
    at = PureKernel(inline_entry_at; have=(:x, :i), want=:r)
    ws = prepare_julia(single_method(at, (:x, :i), (:r,)), (x=x, i=1, r=0.0))
    @test length(ws.kernels) == 1
    @test transition!(ws, (nothing,), nothing, x, 2) == (0.0,)
    # So is the last place, which the array's length gives at the call.
    last_entry = PureKernel(inline_entry_last; have=(:x,), want=:r)
    ws = prepare_julia(single_method(last_entry, (:x,), (:r,)), (x=x, r=0.0))
    @test length(ws.kernels) == 1
    @test transition!(ws, (nothing,), nothing, x) == (3.0,)
    @test transition!(ws, (nothing,), nothing, [3.0, 2.0, 7.0]) == (8.0,)

    @testset "a place in a tuple or record that is an input is not read from the example" begin
        # The two parts differ in type, so ReactiveKernels keeps `pair[i]` as it is
        # written. The driver took the place from the example the method was
        # prepared with, here 1, and wrote `pair[1]` for every call.
        pair = (1.5, 4)
        part = PureKernel(inline_part_at; have=(:pair, :i), want=:r)
        ws = prepare_julia(single_method(part, (:pair, :i), (:r,)), (pair=pair, i=1, r=0.0))
        @test length(ws.kernels) == 1
        @test transition!(ws, (nothing,), nothing, pair, 2) == (5.0,)
        @test transition!(ws, (nothing,), nothing, pair, 1) == (2.5,)
        # The record has a field with the name of the number that gives the place.
        # The driver read `sides[left]` as the field `left`.
        sides = (left=2.0, right=5.0)
        side = PureKernel(inline_side_at; have=(:sides, :left), want=:r)
        ws = prepare_julia(single_method(side, (:sides, :left), (:r,)), (sides=sides, left=2, r=0.0))
        @test length(ws.kernels) == 1
        @test transition!(ws, (nothing,), nothing, sides, 2) == (6.0,)
        @test transition!(ws, (nothing,), nothing, sides, 1) == (3.0,)
    end
end

# A helper's locals reach the driver as locals ReactiveKernels generated.
@traceable function inline_blend(a, b, c)
    rate = min(1.0, a / (2.0 * b))
    gap = c - a
    rate * gap + (1 - rate) * a + gap * gap
end
@kernel inline_two_blends(a, b, c) = begin
    r = inline_blend(a, b, c) + inline_blend(c, b, a)
end
@traceable inline_bigger(a, b) = max(a, 2 * b)
@kernel inline_local_named_max(a, b) = begin
    max = a + b
    r = max * inline_bigger(max, b) + max
end
@kernel inline_local_named_bank(a, x) = begin
    y_buffer = a * 2 + 1
    y = x .* y_buffer .+ y_buffer
end

@testset "one method has one driver type, whose inlined locals hide nothing" begin
    prepare(k, have, want, prototypes) = prepare_julia(R.ResolvedMethod(
        sources(have..., want), have, (want,),
        sequence(R.ResolvedCall((want,), PureKernel(k; have, want), have))), prototypes)

    # `gensym` numbers the helper's locals afresh at each preparation.
    prototypes = (a=0.3, b=0.7, c=2.0, r=0.0)
    ws, again = (prepare(inline_two_blends, (:a,:b,:c), :r, prototypes) for _ in 1:2)
    source = string(julia_expr(ws))
    @test isempty(ws.kernels) && occursin("traced_value = ", source)
    @test string(julia_expr(again)) == source
    @test typeof(again) === typeof(ws)
    blends = inline_blend(0.3, 0.7, 2.0) + inline_blend(2.0, 0.7, 0.3)
    @test transition!(ws, (nothing,), nothing, 0.3, 0.7, 2.0) == (blends,)
    # The second preparation runs the first one's compiled driver.
    @test transition!(again, (nothing,), nothing, 0.3, 0.7, 2.0) == (blends,)

    ws_max = prepare(inline_local_named_max, (:a,:b), :r, (a=0.3, b=0.7, r=0.0))
    @test isempty(ws_max.kernels)
    @test transition!(ws_max, (nothing,), nothing, 0.3, 0.7) == (1.0 * max(1.0, 1.4) + 1.0,)

    x = [1.0, 2.0]
    ws_bank = prepare(inline_local_named_bank, (:a,:x), :y, (a=0.3, x=x, y=x))
    @test isempty(ws_bank.kernels)
    @test transition!(ws_bank, (similar(x),), nothing, 0.3, x) == (x .* 1.6 .+ 1.6,)
end

end
