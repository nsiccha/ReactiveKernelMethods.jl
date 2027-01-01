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

@kernel guarded_move(q, gradient, noise) = begin
    moved = @. q + gradient / 8 + noise
end
@kernel guarded_count(count) = begin
    more = count + 1
end

# A chain that some rounds leave as it is: a step draws with its own key, moves the point, reads the target there and
# counts. The second branch evaluates no target.
function guarded_steps()
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding(q -> (-sum(abs2, q) / 2, -q)))
    draw = BlackBoxKernel(:draw; native=NativeBinding((key, q) -> (key + 1, zero(q))))
    part(i) = PureKernel(ReactiveKernelMethods._TUPLE_PARTS[i]; have=(:x,), want=:result,
        types=(x=Tuple{Float64,Vector{Float64}},))
    move = PureKernel(guarded_move; have=(:q, :gradient, :noise), want=:moved,
        types=(q=Vector{Float64}, gradient=Vector{Float64}, noise=Vector{Float64}))
    count = PureKernel(guarded_count; have=(:count,), want=:more, types=(count=Int,))
    graph = MethodGraph([Quantity(:q), Quantity(:joint, (:q,), target), Quantity(:logdensity, (:joint,), part(1)),
        Quantity(:gradient, (:joint,), part(2)), Quantity(:key), Quantity(:noise), Quantity(:active), Quantity(:late),
        Quantity(:evaluations), Quantity(:rounds), Quantity(:steps)])
    step = Sequence(Transition((:key, :noise), draw, (:key, :q)), Transition(:q, move, (:q, :gradient, :noise)),
        Materialize(:logdensity), Materialize(:gradient), Transition(:evaluations, count, (:evaluations,)))
    MethodSpec(graph, Repeat(:steps, Sequence(Choose(:active, step, Sequence()),
        Choose(:late, Transition(:rounds, count, (:rounds,)), Sequence()))))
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
    # Checks on request: the functions of the default, no call of the host and no import of the helper.
    on_request = jax_source(program; prototypes, runtime_checks=:debug_check)
    @test occursin("RUNTIME_CHECKS = \"debug_check\"", on_request) && occursin("checkify.debug_check(", on_request)
    @test !occursin("rkm_checks", on_request) && !occursin("callback(", on_request)

    double = PureKernel(checked_double; have=(:s,), want=:y, types=(s=Float64,))
    kernels = (; pick, double)
    @test jax_kernels(kernels; runtime_checks=:raise) == jax_kernels(kernels)
    @test !occursin("rkm_checks", jax_kernels(kernels))
    @test occursin("pick = rkm_checks.collected(_kernel_1)", jax_kernels(kernels; runtime_checks=:checkify))
    @test occursin("double = rkm_checks.collected(_kernel_2)", jax_kernels(kernels; runtime_checks=:checkify))
    @test_throws ArgumentError jax_kernels(kernels; runtime_checks=:nan)
    @test !occursin("rkm_checks", jax_kernels(kernels; runtime_checks=:debug_check))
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
    @test occursin("= jax.vmap(", jax_source(mapped; runtime_checks=:debug_check))

    # A branch that evaluates the target goes through the helper, which copies no data that chains share. Every other
    # branch, and every module of `:raise`, keeps JAX's own.
    carried = (:q, :logdensity, :gradient, :key, :evaluations, :rounds)
    guarded = resolve_method(guarded_steps(); valid=(carried..., :active, :late, :steps), outputs=carried,
        locals=(:noise,))
    guarded_prototypes = (; q=zeros(4), logdensity=0.0, gradient=zeros(4), key=UInt64(0), noise=zeros(4),
        active=true, late=true, evaluations=0, rounds=0, steps=3)
    guarded_source = jax_source(guarded; prototypes=guarded_prototypes, runtime_checks=:checkify)
    @test count(r"rkm_checks\.guarded\(_boolean\(active\), when_active\w*, unless_active\w*\)", guarded_source) == 1
    @test count("rkm_checks.guarded(", guarded_source) == 1
    @test count(r"jax\.lax\.cond\(_boolean\(late\), when_late\w*, unless_late\w*\)", guarded_source) == 1
    unguarded_source = jax_source(guarded; prototypes=guarded_prototypes)
    @test !occursin("rkm_checks", unguarded_source) && count("jax.lax.cond(_boolean(", unguarded_source) == 2
    @test !occursin("rkm_checks.guarded", checked)

    mktempdir() do dir
        write(joinpath(dir, "guarded_steps.py"), guarded_source)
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
