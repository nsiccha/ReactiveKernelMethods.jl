using Test
using Libdl
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelsCpp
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

function compiled(f, args...; kwargs...)
    compiler = Sys.which("clang++-21")
    isnothing(compiler) && (compiler = Sys.which("c++"))
    isnothing(compiler) && error("portable emission acceptance needs a C++17 compiler")
    source = cpp_source(args...; name=:rkm_fixture, kwargs...)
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

# A part of a tuple or record at a place that is an input of the kernel: the
# two kernels of the Julia driver's set in test/julia.jl. The place is a number
# of the run, also where an example gives one.
@kernel cpp_part_at(pair, i) = begin
    r = pair[i] + 1.0
end
@kernel cpp_side_at(sides, left) = begin
    r = sides[left] + 1.0
end
# The tuple and the record are made inside the method, so that the compiled
# entry takes numbers alone.
@kernel cpp_pair_of(a, n) = begin
    result = (a, n)
end
@kernel cpp_sides_of(a, b) = begin
    result = (left=a, right=b)
end

@testset "a part of a tuple or record at a place that is an input" begin
    # What a failure shows of an emitted source: the lines that read a part.
    part_lines(source) = filter(l -> occursin("std::get", l) || occursin("tuple_index", l), split(source, '\n'))

    # The parts of `sides` have one type. The record has a field named like the
    # number that gives the place, and the example's place is 2. The part read
    # is the one at the place of the call.
    side = PureKernel(cpp_side_at; have=(:sides, :left), want=:r)
    graph = MethodGraph(Quantity[Quantity(n) for n in (:a, :b, :left, :sides, :r)])
    p = RKM.ResolvedMethod(graph, (:a, :b, :left), (:r,),
        seq(call((:sides,), pure(cpp_sides_of, (:a, :b)), (:a, :b)), call((:r,), side, (:sides, :left))))
    proto = (; a=2.0, b=5.0, left=2, sides=(left=2.0, right=5.0), r=0.0)
    @test [only(run_resolved(p, 2.0, 5.0, left)) for left in (2, 1)] == [6.0, 3.0]
    @test [native_closed(p, proto, 2.0, 5.0, left) for left in (2, 1)] == [6.0, 3.0]
    compiled(p, proto) do f, source
        results = map((2, 1)) do left
            out = Ref(-999.0)
            status = ccall(f, Cint, (Cdouble, Cdouble, Int64, Ref{Cdouble}), 2.0, 5.0, left, out)
            (Int(status), out[])
        end
        results == ((0, 6.0), (0, 3.0)) || foreach(println, part_lines(source))
        @test results == ((0, 6.0), (0, 3.0))
        # A place outside the record is Julia's bounds error: the entry
        # returns its status, 3, and does not write the output.
        outside = map((0, 3)) do left
            out = Ref(-999.0)
            status = ccall(f, Cint, (Cdouble, Cdouble, Int64, Ref{Cdouble}), 2.0, 5.0, left, out)
            (Int(status), out[])
        end
        outside == ((3, -999.0), (3, -999.0)) || foreach(println, part_lines(source))
        @test outside == ((3, -999.0), (3, -999.0))
    end

    # The parts of `pair` have two types, so the part has no one type in C++.
    # ReactiveKernels refuses the kernel in its own words.
    part = PureKernel(cpp_part_at; have=(:pair, :i), want=:r)
    graph = MethodGraph(Quantity[Quantity(n) for n in (:a, :n, :i, :pair, :r)])
    p = RKM.ResolvedMethod(graph, (:a, :n, :i), (:r,),
        seq(call((:pair,), pure(cpp_pair_of, (:a, :n)), (:a, :n)), call((:r,), part, (:pair, :i))))
    proto = (; a=1.5, n=4, i=1, pair=(1.5, 4), r=0.0)
    refusal = try
        emitted = cpp_source(p, proto; name=:rkm_fixture)
        # Reached only if the kernel is emitted.
        foreach(println, part_lines(emitted))
        ""
    catch e
        e isa InterruptException && rethrow()
        sprint(showerror, e)
    end
    refused = "a runtime tuple index needs homogeneous scalar fields"
    occursin(refused, refusal) ||
        println("cpp_source of `pair[i]`: ", isempty(refusal) ? "emitted, its lines above" : refusal)
    @test occursin(refused, refusal)
end

# ReactiveKernels 0.2.242 wrote a called kernel's values into its caller
# where the names were equal, if the call sat in a loop or a branch and the
# called kernel declared a type. The one kernel built here calls every child
# inside the program's loops and branches, and keeps the method's names. So a
# child's untyped value could replace any value of the method that has its
# name and that the call does not pass; in both cases below that value is an
# entry port. The interpreter does not go through that source.
@kernel port_moved(x::Vector{Float64}, h::Float64) = begin
    w = x .+ h
end
@kernel port_total(z, w) = begin
    result = sum(z) + w
end
@kernel port_refit(a::Vector{Float64}) = begin
    values = 2 .* a
    result = sum(values)
end
@kernel port_slot(values, j, scale, total) = begin
    result = total + scale * values[j]
end

@testset "a child's value does not replace an entry port of the same name" begin
    # The port `w` is a number, the child's `w` a vector.
    @testset "a number beside a vector" begin
        moved = PureKernel(port_moved; have=(:x,:h), want=:w)
        graph = MethodGraph(Quantity[Quantity(n) for n in (:z,:h,:w,:count,:result)])
        loop = RKM.ResolvedRepeat(:count,nothing,seq(call((:z,),moved,(:z,:h))),(:z,))
        p = RKM.ResolvedMethod(graph,(:z,:h,:w,:count),(:result,),
            seq(loop,call((:result,),pure(port_total,(:z,:w)),(:z,:w))))
        proto = (; z=zeros(2),h=0.0,w=0.0,count=0,result=0.0)
        args = ([1.5,3.0],1.0,150.0,2)
        @test only(run_resolved(p,args...)) == 158.5
        @test native_closed(p,proto,args...) == 158.5
        compiled(p,proto) do f, _
            out = Ref(-999.0)
            @test ccall(f,Cint,(Ptr{Cdouble},Int64,Cdouble,Cdouble,Int64,Ref{Cdouble}),
                args[1],2,args[2],args[3],args[4],out) == 0
            @test out[] == 158.5
        end
    end

    # The port and the child's value are both vectors, of other lengths, and the
    # next pass reads the port again. With the port replaced the result is 36.
    @testset "two vectors of other lengths" begin
        refit = pure(port_refit,(:a,))
        slot = pure(port_slot,(:values,:j,:scale,:total))
        graph = MethodGraph(Quantity[Quantity(n) for n in (:values,:a,:total,:count,:j,:scale)])
        body = seq(call((:scale,),refit,(:a,)),call((:total,),slot,(:values,:j,:scale,:total)))
        loop = RKM.ResolvedRepeat(:count,:j,body,(:j,:scale,:total))
        p = RKM.ResolvedMethod(graph,(:values,:a,:total,:count),(:total,),seq(loop))
        proto = (; values=zeros(3),a=zeros(2),total=0.0,count=0,j=0,scale=0.0)
        args = ([10.0,20.0,30.0],[1.0,2.0],0.0,2)
        @test only(run_resolved(p,args...)) == 180.0
        @test native_closed(p,proto,args...) == 180.0
        compiled(p,proto) do f, _
            out = Ref(-999.0)
            @test ccall(f,Cint,(Ptr{Cdouble},Int64,Ptr{Cdouble},Int64,Cdouble,Int64,Ref{Cdouble}),
                args[1],3,args[2],2,args[3],args[4],out) == 0
            @test out[] == 180.0
        end
    end
end

module AuthoredPortableMethod
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using ReactiveKernels: prepare
import ..compiled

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

@kernel samples(x) = begin
    total = sum(x)
end
@kernel copied!(s, y) = begin
    values = s.x
    if length(values) == length(y)
        result = values[length(y)]
    else
        result = -1.0
    end
    return result
end
@kernel direct!(s, y) = begin
    if size(s.x, 1) != length(y)
        result = -1.0
    else
        result = s.x[length(y)]
    end
    return result
end

@testset "one entry for equal and unequal lengths, $name" for (name, update) in ((:copied, copied!), (:direct, direct!))
    inputs(m, n) = (; x=collect(1.0:m), y=zeros(n))
    build(m, n; kw...) = compile_state_transition(samples, update, inputs(m, n); outputs=(:result,), kw...)
    s = build(2, 2)
    @test s.program.inputs == (:x, :y)
    ordinary = prepare_julia(s)
    data = prepare_julia(s; data=(:x, :y))
    fixed = build(2, 2; size_comparisons=:static)
    @test only(run!(fixed)) == 2.0
    @test_throws DimensionMismatch run!(fixed; y=zeros(3))
    @test_throws "size_comparisons" build(2, 2; size_comparisons="runtime")
    compiled(s) do f, source
        for (m, n) in ((3, 3), (2, 3))
            other = build(m, n; size_comparisons=:runtime)
            @test cpp_source(other; name=:rkm_fixture) == source
            ws = prepare_julia(other)
            @test julia_expr(ws) == julia_expr(ordinary)
            @test typeof(ws.workspace.driver) === typeof(ordinary.workspace.driver)
            @test typeof(ws.workspace.validate) === typeof(ordinary.workspace.validate)
            @test typeof(ws.workspace) === typeof(ordinary.workspace)
        end
        for (m, n) in ((2, 2), (3, 3), (2, 3), (3, 2), (0, 3))
            args = inputs(m, n)
            expected = m == n ? Float64(n) : -1.0
            @test only(run!(s; args...)) == expected
            @test only(run_resolved(s.program, args.x, args.y)) == expected
            @test only(transition!(data; args...)) == expected
            if (m, n) == (2, 2)
                @test only(transition!(ordinary; args...)) == expected
            else
                @test_throws DimensionMismatch transition!(ordinary; args...)
            end
            out = Ref(-999.0)
            @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                args.x, m, args.y, n, out) == 0
            @test out[] == expected
        end
    end
end
end

module LiteralChildren
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable, prepare
import ..compiled

# A helper called only on literals becomes a child kernel with no inputs.
@traceable literal_nan(x) = NaN + 0.0 * x
@traceable literal_fill(n, x) = fill(x, n)
@kernel point(step) = begin
    value = step * step
end
@kernel start!(s; limit) = begin
    phase = 0
    pending = literal_nan(0.0)
    warming = literal_fill(3, 1.5)
    tries = 0
    while tries < limit
        s.step /= 2
        tries += 1
    end
    return phase, pending, warming, tries
end

@testset "children with no inputs are values" begin
    s = compile_state_transition(point, start!, (; step=1.0, limit=3);
        hints=(; pending=0.0, warming=zeros(3)), outputs=(:step, :phase, :pending, :warming, :tries))
    expected = run!(s)
    @test isequal(expected, (; step=0.125, phase=0, pending=NaN, warming=[1.5, 1.5, 1.5], tries=3))
    # The closed kernel computes each child's value, not its graph view.
    closed = prepare(resolved_kernel(s); want=:result)(1.0, 3)
    @test isequal(Tuple(closed), Tuple(expected))
    # `warming` is an array that a helper makes from numbers alone, so the build
    # has its layout from the hint and from nothing else. The form holds the
    # value to that example: with a hint of another type, the step that assigns
    # it is refused under the name the value has in the form.
    other = compile_state_transition(point, start!, (; step=1.0, limit=3);
        hints=(; pending=0.0, warming=zeros(Float32, 3)), outputs=(:step, :phase, :pending, :warming, :tries))
    refusal = "`$(resolved_procedure(s).names[s.program.outputs[4]])` is declared Vector{Float32}"
    @test_throws refusal resolved_procedure(other)
    @test_throws refusal resolved_kernel(other)
    # Emitted C++: a scalar and a vector output, each from a child with no inputs.
    outputs = s.program.outputs
    compiled(s.program, s.prototypes; outputs=outputs[3]) do f, _
        out = Ref(-999.0)
        @test ccall(f, Cint, (Cdouble, Int64, Ref{Cdouble}), 1.0, 3, out) == 0
        @test isnan(out[])
    end
    compiled(s.program, s.prototypes; outputs=outputs[4]) do f, _
        out, len = fill(-9.0, 4), Ref{Int64}(-1)
        @test ccall(f, Cint, (Cdouble, Int64, Ptr{Cdouble}, Int64, Ref{Int64}), 1.0, 3, out, 4, len) == 0
        @test len[] == 3
        @test out[1:3] == [1.5, 1.5, 1.5]
    end
end
end

module PortableRecordStorage
using Test
using ReactiveKernelMethods
import ReactiveKernels
using ReactiveKernels: @kernel, prepare
const RKM = ReactiveKernelMethods

@kernel record_scale(row, scale) = begin
    result = row .* scale
end
@kernel record_sum(row) = begin
    total = sum(row)
end

# A C11 caller of the generated header: named input fields, named state in
# rk_result, a bank output reusing the input buffer, and failed calls that
# leave every output unchanged.
const HOST = raw"""
#include "storage.h"
#include <stdio.h>
#include <string.h>
static int call(int64_t level, int64_t row_capacity) {
  double bank[6] = {1, 4, 2, 5, 3, 6}; /* column-major 2x3 */
  double row[4] = {-9, -9, -9, -9};
  storage_inputs in = {{bank, 2, 3}, level, 2.0};
  storage_outputs out;
  memset(&out, 0, sizeof(out));
  out.rk_result.rk_bank.data = bank;
  out.rk_result.rk_bank.capacity = 6;
  out.rk_result.rk_row.data = row;
  out.rk_result.rk_row.capacity = row_capacity;
  out.rk_result.rk_total = -1;
  storage_outputs before = out;
  double saved[6];
  memcpy(saved, bank, sizeof(bank));
  int status = storage(&in, &out);
  if (status != 0) {
    int same = memcmp(&out, &before, sizeof(out)) == 0 && memcmp(bank, saved, sizeof(bank)) == 0 &&
      row[0] == -9 && row[1] == -9 && row[2] == -9;
    printf("%lld %d %d\n", (long long)level, status, same);
    return 0;
  }
  printf("%lld %d %g %lld %lld %lld", (long long)level, status, out.rk_result.rk_total,
    (long long)out.rk_result.rk_bank.rows, (long long)out.rk_result.rk_bank.cols,
    (long long)out.rk_result.rk_row.length);
  for (int i = 0; i < 6; ++i) printf(" %g", bank[i]);
  for (int i = 0; i < 3; ++i) printf(" %g", row[i]);
  printf("\n");
  return 0;
}
int main(void) {
  call(0, 4); call(1, 4); call(2, 4); call(-1, 4); call(0, 2);
  return 0;
}
"""

@testset "record ABI and indexed storage" begin
    scale = PureKernel(record_scale; have=(:row, :scale), want=:result)
    total = PureKernel(record_sum; have=(:row,), want=:total)
    graph = MethodGraph(Quantity[Quantity(n) for n in (:bank, :level, :scale, :row, :total)])
    # Zero-based row read, scaled, written back to the same row.
    body = RKM.ResolvedSequence(
        RKM.ResolvedCall((:row,), RKM._ReadSlice{1}(0), (:bank, :level)),
        RKM.ResolvedCall((:row,), scale, (:row, :scale)),
        RKM.ResolvedCall((:bank,), RKM._ReplaceSlice{1}(0), (:bank, :level, :row)),
        RKM.ResolvedCall((:total,), total, (:row,)))
    p = RKM.ResolvedMethod(graph, (:bank, :level, :scale), (:bank, :total, :row), body)
    proto = (; bank=zeros(2, 3), level=0, scale=1.0, row=zeros(3), total=0.0)
    f = prepare(resolved_kernel(p, proto); want=:result)
    bank = [1.0 2 3; 4 5 6]
    for level in (0, 1)
        result = f(bank, level, 2.0)
        @test keys(result) == (:bank, :total, :row)
        @test Tuple(result) == run_resolved(p, bank, level, 2.0)
    end
    @test bank == [1.0 2 3; 4 5 6]
    @test_throws ArgumentError f(bank, 2, 2.0)
    @test_throws BoundsError run_resolved(p, bank, 2, 2.0)
    # A device runs one step per pass of a loop, so a row is read and written
    # as one slice: the JAX module of this kernel has no loop.
    @test !occursin("_loop", string(ReactiveKernels.jax_source(resolved_kernel(p, proto); want=:result)))
    source = cpp_source(p, proto; name=:storage)
    @test source == cpp_source(p, (; bank=ones(7, 4), level=3, scale=9.0, row=ones(4), total=1.0); name=:storage)
    cc, cxx = Sys.which("cc"), something(Sys.which("clang++-21"), Sys.which("c++"))
    output = mktempdir() do dir
        write(joinpath(dir, "storage.cpp"), source)
        write(joinpath(dir, "storage.h"), cpp_header(p, proto; name=:storage))
        write(joinpath(dir, "host.c"), HOST)
        run(`$cc -std=c11 -Wall -Werror -I$dir -c $dir/host.c -o $dir/host.o`)
        run(`$cxx -std=c++17 -O1 -fno-exceptions -c $dir/storage.cpp -o $dir/storage.o`)
        run(`$cxx $dir/host.o $dir/storage.o -o $dir/check`)
        split(read(`$dir/check`, String), '\n'; keepempty=false)
    end
    # Rows 0 and 1 succeed; the bank output reuses (and updates) the input buffer.
    @test output[1] == "0 0 12 2 3 3 2 4 4 5 6 6 2 4 6"
    @test output[2] == "1 0 30 2 3 3 1 8 2 10 3 12 8 10 12"
    # Out-of-range rows are status 1 and a short row buffer is status 6;
    # every output scalar, dimension and buffer is unchanged.
    @test output[3:5] == ["2 1 1", "-1 1 1", "0 6 1"]

    # Locally initialized arrays filled via _ReplaceSlice also mutate in place in O(d * n).
    @kernel zero_cols(col, n) = begin
        m = zeros(eltype(col), length(col), n)
    end
    init_mat = PureKernel(zero_cols; have=(:col, :n), want=:m)
    local_graph = MethodGraph(Quantity[Quantity(n) for n in (:buf, :col, :n, :i, :tmp)])
    loop = RKM.ResolvedRepeat(:n, :i, RKM.ResolvedSequence(
        RKM.ResolvedCall((:tmp,), scale, (:col, :i)),
        RKM.ResolvedCall((:buf,), RKM._ReplaceSlice{2}(1), (:buf, :i, :tmp))), (:buf, :i))
    p_local = RKM.ResolvedMethod(local_graph, (:col, :n), (:buf,),
        RKM.ResolvedSequence(RKM.ResolvedCall((:buf,), init_mat, (:col, :n)), loop))
    col = [1.0, 2.0, 3.0, 4.0]
    proto_local = (; buf=zeros(4, 2), col, n=2, i=1, tmp=col)
    f_local = prepare(resolved_kernel(p_local, proto_local); want=:result)
    @test f_local(col, 64) == col * transpose(collect(1.0:64.0))
    b64 = @allocated f_local(col, 64)
    b256 = @allocated f_local(col, 256)
    @test b256 < 8 * b64
    @test cpp_source(p_local, proto_local; name=:local_storage) isa String
end
end

module InPlaceStorage
using Test
import ..compiled
using ReactiveKernelMethods
using ReactiveKernelMethods: PureKernel, MethodGraph, Quantity, resolved_kernel, resolved_procedure, run_resolved,
    cpp_source
using ReactiveKernels: @kernel, prepare, Procedures
const RKM = ReactiveKernelMethods

@kernel scaled(col, s) = begin
    tmp = col .* s
end
@kernel zero_cols(col, n) = begin
    m = zeros(eltype(col), length(col), n)
end
@kernel zeros_and_count(col, n) = begin
    m = zeros(eltype(col), length(col), n)
    k = length(col)
end
@kernel total_of(buf) = begin
    total = sum(buf)
end
@kernel flat(buf) = begin
    v = vec(buf)
end
@kernel record(buf, total) = begin
    rec = (; buf, total)
end
@kernel record_sum(rec) = begin
    total = sum(rec.buf) + rec.total
end
@kernel plus(a, b) = begin
    c = a + b
end

const SCALED = PureKernel(scaled; have=(:col, :s), want=:tmp)
const ZEROS = PureKernel(zero_cols; have=(:col, :n), want=:m)
const ZEROS_COUNT = PureKernel(zeros_and_count; have=(:col, :n), want=(:m, :k))
const TOTAL = PureKernel(total_of; have=(:buf,), want=:total)
const FLAT = PureKernel(flat; have=(:buf,), want=:v)
const RECORD = PureKernel(record; have=(:buf, :total), want=:rec)
const RECORD_SUM = PureKernel(record_sum; have=(:rec,), want=:total)
const PLUS = PureKernel(plus; have=(:a, :b), want=:c)

call(outputs, kernel, inputs) = RKM.ResolvedCall(outputs, kernel, inputs)
write_column(array, index, value) = call((array,), RKM._ReplaceSlice{2}(1), (array, index, value))
block(xs...) = RKM.ResolvedSequence(xs...)
repeat_i(xs...) = RKM.ResolvedRepeat(:n, :i, block(xs...), ())
const COL = [1.0, 2.0, 3.0, 4.0]
const PROTO = (; col=COL, n=2, i=1, buf=zeros(4, 2), other=zeros(4, 2), tmp=COL, total=0.0, sum=0.0,
    flat=zeros(8), late=zeros(8), rec=(; buf=zeros(4, 2), total=0.0), k=1)
program(outputs, body...) = RKM.ResolvedMethod(MethodGraph(Quantity[Quantity(n) for n in keys(PROTO)]),
    (:col, :n), outputs, block(body...))
# What ReactiveKernels decides for the method's structured form, which the
# kernel is built from: the arrays whose slice updates it writes in place, the
# other values it copies so that no later read sees such a write, and the
# arrays it leaves with a copy per write.
function each_step!(steps, block)
    for s in block
        push!(steps, s)
        foreach(inner -> each_step!(steps, inner), Procedures.blocks(s))
    end
    steps
end
function storage(p)
    form = resolved_procedure(p, PROTO).procedure
    steps = each_step!(Procedures.Step[], Procedures.update_in_place(form).body)
    inplace = Set{Symbol}(s.array for s in steps if s isa Procedures.ReplaceSlice && s.in_place)
    copied = sort!(unique!(Symbol[s.destination for s in steps if s isa Procedures.Copy && !(s.destination in inplace)]))
    (; inplace, copied, kept=Symbol[first(c) for c in Procedures.slice_copies(form)])
end
decided(; inplace=(), copied=(), kept=()) =
    (; inplace=Set{Symbol}(inplace), copied=collect(Symbol, copied), kept=collect(Symbol, kept))
plain(x) = x isa NamedTuple ? map(plain, x) : x
# The recipe's results, which must be the reference interpreter's, and what
# filling `n` columns allocates at two sizes.
function check(p; n=3)
    f = prepare(resolved_kernel(p, PROTO); want=:result)
    results(n) = (r = f(COL, n); length(p.outputs) == 1 ? (r,) : Tuple(r))
    @test results(n) == run_resolved(p, COL, n)
    @test COL == [1.0, 2.0, 3.0, 4.0]
    @test cpp_source(p, PROTO; name=:storage) isa String
    f(COL, 64)
    (@allocated f(COL, 64)), (@allocated f(COL, 256))
end
linear((small, large)) = large < 8 * small

const START = call((:buf,), ZEROS, (:col, :n))
const FILL = (call((:tmp,), SCALED, (:col, :i)), write_column(:buf, :i, :tmp))
const SUM = call((:total,), TOTAL, (:buf,))

@testset "an array read by other calls is still written in place" begin
    # A read after the loop made each write copy.
    after = program((:buf, :total), START, repeat_i(FILL...), SUM)
    @test storage(after) == decided(inplace=(:buf,))
    @test linear(check(after))
    # Read between the writes: every pass must see the columns written so far.
    between = program((:buf, :total), START, SUM, repeat_i(SUM, call((:sum,), PLUS, (:total, :i)),
        call((:tmp,), SCALED, (:col, :sum)), write_column(:buf, :i, :tmp)))
    @test storage(between) == decided(inplace=(:buf,))
    @test linear(check(between))
    # One call that gives several outputs starts the array.
    several = program((:buf, :k), call((:buf, :k), ZEROS_COUNT, (:col, :n)), repeat_i(FILL...))
    @test storage(several).inplace == Set([:buf])
    @test linear(check(several))
end

@testset "a value that may share the array is copied once, where it is read after a write" begin
    # `flat` is the array's own storage. Read after more writes, it keeps its value.
    kept = program((:buf, :flat), START, repeat_i(FILL...), call((:flat,), FLAT, (:buf,)),
        repeat_i(call((:tmp,), SCALED, (:col, :n)), write_column(:buf, :i, :tmp)))
    @test storage(kept) == decided(inplace=(:buf,), copied=(:flat,))
    @test linear(check(kept))
    # Read only before the next write, it needs no copy.
    unread = program((:buf, :total), START, repeat_i(FILL...), call((:flat,), FLAT, (:buf,)),
        call((:total,), TOTAL, (:flat,)), write_column(:buf, :n, :col))
    @test storage(unread) == decided(inplace=(:buf,))
    check(unread)
    # Held by a record, and by a value taken from one that shares it.
    held = program((:buf, :total), START, call((:total,), TOTAL, (:buf,)), repeat_i(FILL...),
        call((:rec,), RECORD, (:buf, :total)), write_column(:buf, :n, :col), call((:total,), RECORD_SUM, (:rec,)))
    @test storage(held) == decided(inplace=(:buf,), copied=(:rec,))
    @test linear(check(held))
    chained = program((:buf, :late), START, repeat_i(FILL...), call((:flat,), FLAT, (:buf,)),
        call((:late,), FLAT, (:flat,)), write_column(:buf, :n, :col))
    @test storage(chained).copied == [:flat]
    check(chained)
    # Borrowed in one pass of a loop and read in the next, after the write.
    carried = program((:buf, :total), START, call((:flat,), FLAT, (:buf,)), call((:total,), TOTAL, (:buf,)),
        repeat_i(call((:sum,), TOTAL, (:flat,)), call((:total,), PLUS, (:total, :sum)),
            call((:flat,), FLAT, (:buf,)), FILL...))
    @test storage(carried) == decided(inplace=(:buf,), copied=(:flat,))
    check(carried)
end

@testset "a second name preserves the array it was given" begin
    # One assignment before the loop saves the old columns once. Each
    # iteration can then fill its column in place.
    save = RKM.ResolvedPublish((:other,), (:buf,))
    renamed = program((:buf, :other), START, save, repeat_i(FILL...))
    @test storage(renamed) == decided(inplace=(:buf,), copied=(:other,))
    @test linear(check(renamed))
    # When the assignment repeats and only one write follows, it is the
    # write that copies. Copying at every assignment would be quadratic.
    repeated = program((:buf, :other), START, save, repeat_i(save), write_column(:buf, :n, :col))
    @test storage(repeated) == decided(kept=(:buf,))
    @test linear(check(repeated))
    # Read before the next write, the second name changes nothing.
    passing = program((:buf, :total), START, repeat_i(FILL...), save,
        call((:total,), TOTAL, (:other,)))
    @test storage(passing).inplace == Set([:buf])
    @test linear(check(passing))
    # An updated copy under another name leaves the array it came from alone.
    branched = program((:buf, :other), START, repeat_i(FILL...), call((:tmp,), SCALED, (:col, :n)),
        call((:other,), RKM._ReplaceSlice{2}(1), (:buf, :n, :col)), write_column(:other, :n, :tmp),
        write_column(:buf, :n, :tmp))
    @test storage(branched) == decided(inplace=(:buf, :other))
    check(branched)
end

@testset "the emitted C++ reads the same values" begin
    # A value kept from before a write, and one carried into the next pass.
    n, d = 5, length(COL)
    kept = program((:flat,), START, repeat_i(FILL...), call((:flat,), FLAT, (:buf,)),
        write_column(:buf, :n, :col), call((:total,), TOTAL, (:buf,)))
    @test storage(kept).copied == [:flat]
    compiled(kept, PROTO) do f, _
        out, len = fill(-9.0, d * n), Ref{Int64}(-1)
        @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
            COL, d, n, out, d * n, len) == 0
        @test len[] == d * n && out == only(run_resolved(kept, COL, n))
    end
    carried = program((:total,), START, call((:flat,), FLAT, (:buf,)), call((:total,), TOTAL, (:buf,)),
        repeat_i(FILL..., call((:sum,), TOTAL, (:flat,)), call((:total,), PLUS, (:total, :sum)),
            call((:flat,), FLAT, (:buf,))))
    @test storage(carried).copied == [:flat]
    compiled(carried, PROTO) do f, _
        out = Ref(-9.0)
        @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}), COL, d, n, out) == 0
        @test out[] == only(run_resolved(carried, COL, n))
    end
end
end

module PublicOutputNames
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernels

include("portable_output_fixture.jl")

# A C11 caller that names the result fields by the transition's outputs. It
# compiles only if the record says rk_accepted and rk_tries, not the free
# update's internal locals.
const HOST = raw"""
#include "names.h"
#include <stdio.h>
int main(void) {
  for (int64_t limit = 0; limit < 5; ++limit) {
    names_inputs in = {1.0, limit};
    names_outputs out;
    int status = names(&in, &out);
    printf("%d %d %lld %.17g\n", status, (int)out.rk_result.rk_accepted,
      (long long)out.rk_result.rk_tries, out.rk_result.rk_step);
  }
  return 0;
}
"""

@testset "a transition's C++ result is named by its outputs" begin
    s = halving_transition()
    # The exported locals are internal slots of the resolved program.
    @test s.program.outputs[3] == :step && !(:tries in s.program.outputs)
    native = prepare_julia(s)
    closed = ReactiveKernels.prepare(resolved_kernel(s); want=:result)
    @test closed(1.0, 3) == transition!(native) == (; accepted=true, tries=3, step=0.125)
    header = cpp_header(s; name=:names)
    @test occursin("bool rk_accepted;", header) && occursin("int64_t rk_tries;", header)
    # No field of either record is named by an internal slot of the resolved
    # program. Before 9cb4167 the exported local `tries` was the field
    # `rk__halve_local__3_tries_6`. The header holds the two records and the
    # entry points' declarations and no function body, so it must not say the
    # name at all. The source also holds the C++ function, whose locals keep
    # the names the method's text gives them (`rk__v__halve_local__3_tries`).
    # There the name is looked for only where a field stands: in a record's
    # declaration, and behind `.` or `->`.
    @test !occursin("halve_local", header)
    source = cpp_source(s; name=:names)
    declared(name) = Regex("typedef struct \\w+ \\{[^}]*\\brk_\\w*$(name)\\w*;[^}]*\\}")
    accessed(name) = Regex("(?:\\.|->)rk_\\w*$(name)")
    @test !occursin(declared("halve_local"), source) && !occursin(accessed("halve_local"), source)
    # The two patterns find such a field where there is one: the same source
    # with `rk_tries` named as it was before 9cb4167. If records are ever
    # written another way, this fails, and the line above is not left passing
    # unasked.
    renamed = replace(source, "rk_tries" => "rk__halve_local__3_tries_6")
    @test occursin(declared("halve_local"), renamed) && occursin(accessed("halve_local"), renamed)
    # Outputs are selected by the same public names; internal slots are not names.
    subset = cpp_header(s; outputs=(:tries, :step), name=:names)
    @test occursin("rk_tries;", subset) && !occursin("rk_accepted", subset)
    @test_throws ArgumentError cpp_header(s; outputs=:unknown)
    @test_throws ArgumentError cpp_header(s; outputs=(s.program.outputs[1],))
    @test_throws ArgumentError resolved_kernel(s.program, s.prototypes; output_names=(:a, :b))
    @test_throws ArgumentError resolved_kernel(s.program, s.prototypes; output_names=(:a, :a, :b))
    cc, cxx = Sys.which("cc"), something(Sys.which("clang++-21"), Sys.which("c++"))
    output = mktempdir() do dir
        write(joinpath(dir, "names.cpp"), cpp_source(s; name=:names))
        write(joinpath(dir, "names.h"), header)
        write(joinpath(dir, "host.c"), HOST)
        run(`$cc -std=c11 -Wall -Werror -I$dir -c $dir/host.c -o $dir/host.o`)
        run(`$cxx -std=c++17 -O1 -fno-exceptions -c $dir/names.cpp -o $dir/names.o`)
        run(`$cxx $dir/host.o $dir/names.o -o $dir/check`)
        split(read(`$dir/check`, String), '\n'; keepempty=false)
    end
    @test length(output) == 5
    for (limit, line) in zip(0:4, output)
        status, accepted, tries, step = split(line)
        r = transition!(native; step=1.0, limit)
        @test (parse(Int, status), parse(Int, accepted) == 1, parse(Int, tries), parse(Float64, step)) ==
            (0, r.accepted, r.tries, r.step)
    end
end
end
