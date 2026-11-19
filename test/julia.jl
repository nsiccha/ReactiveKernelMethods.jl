module TestJuliaEmission

using Test, Random
using ReactiveKernelMethods
using ReactiveKernels: @kernel
import ReactiveKernelMethods as R

box(name, f; into! = nothing) = BlackBoxKernel(name; native=NativeBinding(f; into!),
    jax=JAXBinding("fixture", String(name)))
sequence(xs...) = R.ResolvedSequence(xs...)
sources(names...) = MethodGraph(Quantity[Quantity(s) for s in names])
function warmbytes(ws, out, oracle::F, args::T) where {F,T}
    transition!(ws, out, oracle, args...)
    @allocated transition!(ws, out, oracle, args...)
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
    @test ws1.kernels[1] !== ws2.kernels[1]
    outs() = ntuple(_ -> similar(q), 4)
    out1, out2 = outs(), outs()
    @test transition!(ws1, out1, nothing, q) == (q .+ 1,q,q .+ 2,q)
    @test transition!(ws2, out2, nothing, -q) == (-q .+ 1,-q,-q .+ 2,-q)
    @test warmbytes(ws1, out2, nothing, (-q,)) == 0
    @test out1 == (q .+ 1,q,q .+ 2,q)
    @test q == [1.,2.,5.]
end

function replace_row!(dest, source, row, rhs)
    copyto!(dest, source)
    copyto!(view(dest, row, :), rhs)
    dest
end
@testset "overlapping checkpoint row and snapshot" begin
    graph = sources(:bank,:old,:row,:rhs)
    replace_row = box(:replace_row, (a,i,v) -> replace_row!(similar(a), a, i, v);
        into! = replace_row!)
    program = R.ResolvedMethod(graph, (:bank,:row,:rhs), (:bank,:old),
        sequence(R.ResolvedPublish((:old,), (:bank,)),
                 R.ResolvedCall((:bank,), replace_row, (:bank,:row,:rhs))))
    bank = [1 3 5 7; 2 5 8 11]
    rhs = view(bank, 2, 4:-1:1)
    ws = prepare_julia(program, (;bank,old=bank,row=2,rhs))
    out = (similar(bank), similar(bank))
    @test transition!(ws, out, nothing, bank,2,rhs) == ([1 3 5 7; 11 8 5 2],bank)
    @test rhs == [11,8,5,2] && bank == [1 3 5 7; 2 5 8 11]
    @test warmbytes(ws, out, nothing, (bank,2,rhs)) == 0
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
    alternate = let f = GaussianOracle(Ref(0), 2.)
        (g,x,c) -> f(g,x,c)
    end
    for (oracle,scale) in ((GaussianOracle(Ref(0),1.),1.), (alternate,2.))
        for (limit,threshold,steps) in ((0,-Inf,0),(1,-Inf,1),(4,-9.0,scale == 1 ? 2 : 1))
            args = (q,1.,0,limit,threshold,0.)
            oracle isa GaussianOracle && (oracle.calls[] = 0)
            x, ell, g, i, ok, key = transition!(ws, out, oracle, args...)
            @test x == q .+ steps && g == -scale .* x && ell == sum(x .* g) / 2
            @test i == steps && !ok && 0 <= key < 1
            oracle isa GaussianOracle && @test oracle.calls[] == 1 + steps
            @test warmbytes(ws, out, oracle, args) == 0
        end
    end
    original = copy(out[1])
    throwing = (dest, q, control) -> (fill!(dest, NaN); error("oracle failed"))
    @test_throws ErrorException transition!(ws, out, throwing, q,1.,0,1,-Inf,0.)
    @test original == out[1] && q == [1.,2.]
    @test !hasfield(typeof(ws), :oracle)
end

end
