# Only straight-line, closed scalar calls. This does not accept the full
# lowering or the full sampler; broader control-flow checks live in
# test/resolved_kernel.jl.
module PortableMethodSmoke
using Test, Libdl
using ReactiveKernelMethods
using ReactiveKernelsCpp
using ReactiveKernels: @kernel, prepare
const RKM = ReactiveKernelMethods

@kernel scalar_log(x) = begin
    result = log(x)
end

function main()
    graph = MethodGraph([Quantity(:x),Quantity(:result)])
    child = PureKernel(scalar_log;have=(:x,),want=:result)
    call = RKM.ResolvedCall((:result,),child,(:x,))
    program = RKM.ResolvedMethod(graph,(:x,),(:result,),RKM.ResolvedSequence(call))
    kernel = resolved_kernel(program,(;x=1.0,result=0.0))
    f = prepare(kernel;want=:result)
    source = cpp_source(program,(;x=1.0,result=0.0);name=:rkm_scalar_log)
    compiler = something(Sys.which("clang++-21"),Sys.which("c++"))
    mktempdir() do directory
        file, library = joinpath(directory,"method.cpp"),joinpath(directory,"method."*Libdl.dlext)
        write(file,source)
        run(`$compiler -std=c++17 -fno-exceptions -shared -fPIC -O1 $file -o $library`)
        handle=Libdl.dlopen(library)
        try
            c=Libdl.dlsym(handle,:rkm_scalar_log)
            @testset "straight-line prototype only" begin
                for x in (0.25,1.0,2.0,4.0)
                    result=Ref(-999.0)
                    @test ccall(c,Cint,(Cdouble,Ref{Cdouble}),x,result) == 0
                    @test result[] == f(x) == only(run_resolved(program,x))
                end
                result=Ref(-999.0)
                @test ccall(c,Cint,(Cdouble,Ref{Cdouble}),-1.0,result) == 4
                @test result[] == -999.0
                @test source == cpp_source(program,(;x=99.0,result=42.0);name=:rkm_scalar_log)
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end
main()
end
