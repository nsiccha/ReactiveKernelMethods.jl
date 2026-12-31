using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel

# ReactiveKernels checks the index when the program runs.
@kernel checked_pick(x, i) = begin
    y = x[i]
end

# Nothing to check here.
@kernel checked_double(s) = begin
    y = 2 * s
end

@testset "runtime checks of emitted JAX programs" begin
    pick = PureKernel(checked_pick; have=(:x, :i), want=:y, types=(x=Vector{Float64}, i=Int))
    graph = MethodGraph([Quantity(:x), Quantity(:i), Quantity(:use), Quantity(:y)])
    # The check sits in a branch that only some chains take.
    method = MethodSpec(graph, Choose(:use, Transition(:y, pick, (:x, :i)), Sequence()))
    program = resolve_method(method; valid=(:x, :i, :use, :y), outputs=(:y,))
    prototypes = (; x=zeros(3), i=1, use=true, y=0.0)

    default = jax_source(program; prototypes)
    checked = jax_source(program; prototypes, runtime_checks=:checkify)
    # `:raise` is the default, and its text does not know the helper.
    @test jax_source(program; prototypes, runtime_checks=:raise) == default
    @test !occursin("rkm_checks", default) && !occursin("RUNTIME_CHECKS", default)
    @test occursin("BoundsError", default)
    @test occursin("RUNTIME_CHECKS = \"checkify\"", checked)
    @test occursin("transition=rkm_checks.collected(transition)", checked)
    @test_throws ArgumentError jax_source(program; prototypes, runtime_checks=:nan)

    double = PureKernel(checked_double; have=(:s,), want=:y, types=(s=Float64,))
    kernels = (; pick, double)
    @test jax_kernels(kernels; runtime_checks=:raise) == jax_kernels(kernels)
    @test !occursin("rkm_checks", jax_kernels(kernels))
    @test occursin("pick = rkm_checks.collected(_kernel_1)", jax_kernels(kernels; runtime_checks=:checkify))
    @test occursin("double = rkm_checks.collected(_kernel_2)", jax_kernels(kernels; runtime_checks=:checkify))
    @test_throws ArgumentError jax_kernels(kernels; runtime_checks=:nan)
    # A caller in Python takes the results as `want` has them: a tuple of one for one name in a tuple, which a method
    # takes as the result itself.
    alone(want) = jax_kernels((; double=PureKernel(checked_double; have=(:s,), want, types=(s=Float64,))))
    @test occursin(r"def kernel\(.*\) -> tuple:"m, alone((:y,)))
    @test !occursin(r"def kernel\(.*\) -> tuple:"m, alone(:y))

    # A mapped kernel's map functionalizes the slices' checks inside the map.
    slices = MappedKernel(pick; mapped=(true, true))
    mapped_graph = MethodGraph([Quantity(:xs), Quantity(:is), Quantity(:ys)])
    mapped = resolve_method(MethodSpec(mapped_graph, Transition(:ys, slices, (:xs, :is)));
        valid=(:xs, :is), outputs=(:ys,), locals=(:ys,))
    @test occursin("= jax.vmap(", jax_source(mapped))
    @test jax_source(mapped; runtime_checks=:raise) == jax_source(mapped)
    @test occursin("= rkm_checks.lanes(", jax_source(mapped; runtime_checks=:checkify))

    mktempdir() do dir
        write(joinpath(dir, "raising.py"), default)
        write(joinpath(dir, "checked.py"), checked)
        write(joinpath(dir, "checked_kernels.py"), jax_kernels(kernels; runtime_checks=:checkify))
        write(joinpath(dir, "checked_slices.py"), jax_source(mapped; runtime_checks=:checkify))
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to run the emitted modules"
        else
            command = `$python $(joinpath(@__DIR__, "jax_checks.py")) $dir`
            @test success(pipeline(command; stdout, stderr))
        end
    end
end
