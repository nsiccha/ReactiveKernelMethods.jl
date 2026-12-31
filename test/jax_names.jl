module JAXNameTests
using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel

@kernel name_increment(x::Float64) = begin
    y = x + 1
end
@kernel name_decrement(x::Float64) = begin
    y = x - 1
end
increment = PureKernel(name_increment; have=(:x,), want=:y)
decrement = PureKernel(name_decrement; have=(:x,), want=:y)

@testset "Python callback and export names" begin
    for name in (ReactiveKernelMethods._JAX_KEYWORDS..., "__debug__", "x-y", "1x", "")
        @test_throws ArgumentError jax_kernels(NamedTuple{(Symbol(name),)}((increment,)))
    end
    mktempdir() do dir
        for (name, module_name, function_name) in (
                ("ordinary", "rkm_name_fixture", "negate"),
                ("keyword_function", "rkm_name_fixture", "class"),
                ("keyword_module", "class.from", "negate"),
                ("keyword_both", "class.from", "def"))
            callback = BlackBoxKernel(:negate; native=NativeBinding(-),
                jax=JAXBinding(module_name, function_name))
            graph = MethodGraph(Quantity.([:x, :y]))
            method = MethodSpec(graph, Transition(:y, callback, (:x,)))
            source = jax_source(method)
            # The module says which names its `bind` takes, and `bind` asks before it builds anything.
            @test occursin("\nBINDINGS = (\"negate\",)\n", source)
            @test occursin("def bind(**bindings):\n    _check_bindings(bindings)\n", source)
            write(joinpath(dir, "$name.py"), source)
        end
        # A module that calls no black box takes no name.
        closed = jax_source(MethodSpec(MethodGraph(Quantity.([:x, :y])), Transition(:y, increment, (:x,))))
        @test occursin("\nBINDINGS = ()\n", closed)
        write(joinpath(dir, "closed.py"), closed)
        write(joinpath(dir, "exports.py"), jax_kernels((;
            _kernel_2=increment, ordinary=decrement, _build_kernel_3=increment,
            match=decrement, case=increment, type=decrement)))
        write(joinpath(dir, "empty.py"), jax_kernels(NamedTuple()))
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to execute emitted name fixtures"
        else
            @test success(pipeline(`$python $(joinpath(@__DIR__, "jax_names.py")) $dir`; stdout, stderr))
        end
    end
end
end # module
