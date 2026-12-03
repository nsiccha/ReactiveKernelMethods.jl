using Test
using Libdl
using ReactiveKernelMethods
using ReactiveKernels: @kernel, prepare

const RKM = ReactiveKernelMethods

@kernel cpp_add(x, delta) = begin
    result = x + delta
end
@kernel cpp_under(x, limit) = begin
    result = x < limit
end
@kernel cpp_pair(x, y) = begin
    result = 10 * x + y
end
@kernel cpp_shift(x, delta) = begin
    result = x .+ delta
end
pure(spec, inputs) = PureKernel(spec; have=inputs, want=:result)
seq(xs...) = RKM.ResolvedSequence(xs...)
call(outputs, k, inputs) = RKM.ResolvedCall(outputs, k, inputs)

function native_closed(p, proto, args...; kwargs...)
    k = resolved_kernel(p, proto; kwargs...)
    prepare(k; want=:result)(args...)
end

function compiled(f, p, proto; kwargs...)
    compiler = Sys.which("clang++-21")
    isnothing(compiler) && (compiler = Sys.which("c++"))
    isnothing(compiler) && error("portable emission acceptance needs a C++17 compiler")
    source = cpp_source(p, proto; name=:rkm_fixture, kwargs...)
    mktempdir() do dir
        file = joinpath(dir,"method.cpp")
        lib = joinpath(dir,"method." * Libdl.dlext)
        write(file,source)
        run(`$compiler -std=c++17 -shared -fPIC -O1 $file -o $lib`)
        handle = Libdl.dlopen(lib)
        try
            f(Libdl.dlsym(handle,:rkm_fixture), source)
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "closed resolved control flow" begin
    add = pure(cpp_add,(:x,:delta))
    under = pure(cpp_under,(:x,:limit))
    pair = pure(cpp_pair,(:x,:y))
    graph = MethodGraph(Quantity[Quantity(n) for n in (:x,:y,:delta,:count,:i,:take,:limit,:running,:result)])
    swap = RKM.ResolvedPublish((:x,:y),(:y,:x))
    branch = RKM.ResolvedIf(:take,seq(swap),seq(),(:x,:y))
    body = seq(branch, RKM.ResolvedConst(:count,0))
    loop = RKM.ResolvedRepeat(:count,:i,body,(:x,:y,:i,:count))
    pack = call((:result,),pair,(:x,:y))
    p = RKM.ResolvedMethod(graph,(:x,:y,:count,:take),(:result,),seq(loop,pack))
    proto = (; x=1.0,y=2.0,count=3,take=true,i=0,result=0.0)
    for count in 0:4, take in (false,true)
        args = (1.0,2.0,count,take)
        @test native_closed(p,proto,args...) == only(run_resolved(p,args...))
    end
    compiled(p,proto) do f, _
        for count in 0:4, take in (false,true)
            out = Ref(-999.0)
            status = ccall(f,Cint,(Cdouble,Cdouble,Int64,Bool,Ref{Cdouble}),1,2,count,take,out)
            @test status == 0
            @test out[] == only(run_resolved(p,1.0,2.0,count,take))
        end
        out = Ref(-999.0)
        @test ccall(f,Cint,(Cdouble,Cdouble,Int64,Bool,Ref{Cdouble}),1,2,-1,true,out) != 0
        @test out[] == -999.0
    end

    # Test writes are visible even when the while body never executes.
    test = seq(call((:running,),under,(:x,:limit)))
    step = seq(call((:x,),add,(:x,:delta)))
    loop = RKM.ResolvedWhile(test,:running,step,(:x,:running))
    p = RKM.ResolvedMethod(graph,(:x,:delta,:limit),(:x,),seq(loop))
    proto = (; x=0.0,delta=0.5,limit=2.0,running=false)
    for x in (0.0,2.0,3.0)
        @test native_closed(p,proto,x,0.5,2.0) == only(run_resolved(p,x,0.5,2.0))
    end
    compiled(p,proto) do f, _
        for x in (0.0,2.0,3.0)
            out = Ref(-1.0)
            @test ccall(f,Cint,(Cdouble,Cdouble,Cdouble,Ref{Cdouble}),x,0.5,2,out) == 0
            @test out[] == only(run_resolved(p,x,0.5,2.0))
        end
    end

    # First/steady/finish/empty regions and captured count.
    first = seq(RKM.ResolvedConst(:count,0),call((:x,),add,(:x,:delta)))
    peeled = RKM.ResolvedPeelRepeat(:count,:i,first,step,(:x,:i),
        seq(RKM.ResolvedConst(:x,-1.0)),step,(:x,:count))
    p = RKM.ResolvedMethod(graph,(:x,:delta,:count),(:x,),seq(peeled))
    proto = (; x=0.0,delta=0.5,count=3,i=0)
    for count in 0:4
        @test native_closed(p,proto,0.0,0.5,count) == only(run_resolved(p,0.0,0.5,count))
    end
    compiled(p,proto) do f, _
        for count in 0:4
            out = Ref(-999.0)
            @test ccall(f,Cint,(Cdouble,Cdouble,Int64,Ref{Cdouble}),0,0.5,count,out) == 0
            @test out[] == only(run_resolved(p,0.0,0.5,count))
        end
    end
end

@testset "closed bindings and runtime vector sizes" begin
    # Emission must not execute a native oracle, even to infer its layout.
    calls = Ref(0)
    oracle = BlackBoxKernel(:shift; native=NativeBinding((x,d) -> (calls[]+=1; x .+ d)))
    graph = MethodGraph(Quantity[Quantity(n) for n in (:x,:delta,:count)])
    body = seq(call((:x,),oracle,(:x,:delta)))
    loop = RKM.ResolvedRepeat(:count,nothing,body,(:x,))
    p = RKM.ResolvedMethod(graph,(:x,:delta,:count),(:x,),seq(loop))
    proto = (; x=zeros(2),delta=1.0,count=2)
    binding = (; shift=pure(cpp_shift,(:x,:delta)))
    @test_throws ArgumentError resolved_kernel(p,proto)
    @test_throws ArgumentError resolved_kernel(p,proto;bindings=(;shift=identity))
    k = resolved_kernel(p,proto;bindings=binding)
    @test calls[] == 0
    f = prepare(k;want=:result)
    @test f([1.0,2.0,3.0],0.5,3) == [2.5,3.5,4.5]
    @test calls[] == 0
    compiled(p,proto;bindings=binding) do c, source
        # Changing exemplar values and lengths cannot change emitted bytes.
        @test source == cpp_source(p,(;x=ones(7),delta=42.0,count=9);name=:rkm_fixture,bindings=binding)
        for n in (0,1,5), count in (0,3)
            input = collect(1.0:n)
            before = copy(input)
            out = fill(-999.0,n)
            len = Ref{Int64}(-1)
            @test ccall(c,Cint,(Ptr{Cdouble},Int64,Cdouble,Int64,Ptr{Cdouble},Int64,Ref{Int64}),
                input,n,0.5,count,out,n,len) == 0
            @test len[] == n
            @test out == input .+ 0.5count
            @test input == before
        end
        input = [1.0,2.0]
        out = [-999.0]
        len = Ref{Int64}(-1)
        @test ccall(c,Cint,(Ptr{Cdouble},Int64,Cdouble,Int64,Ptr{Cdouble},Int64,Ref{Int64}),
            input,2,0.5,1,out,1,len) == 6
        @test out == [-999.0]
        @test len[] == -1
    end
    @test calls[] == 0
end

module AuthoredPortableMethod
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using ReactiveKernels: prepare

@kernel accumulator(x, increment, count) = begin
    doubled = 2x
    advance!() = begin
        for i in 1:count
            x += increment
        end
    end
end

@testset "authored equations use the same resolved schedule" begin
    s = compile_state_transition(accumulator,:advance!,
        (;x=1.0,increment=0.25,count=4);outputs=(:doubled,))
    spec = resolved_kernel(s)
    @test prepare(spec;want=:result)(1.0,0.25,4) == 4.0
    @test cpp_source(s;name=:authored_accumulator) isa String
end
end
