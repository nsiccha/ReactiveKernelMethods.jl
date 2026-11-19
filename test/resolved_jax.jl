using Test
using ReactiveKernelMethods
using ReactiveKernels: @kernel
import ReactiveKernelMethods as RKM

@testset "resolved JAX transitions" begin
    @kernel resolved_add(a, b) = begin
        sum = a + b
    end
    add = PureKernel(resolved_add; have=(:a, :b), want=:sum,
        types=(a=Int64, b=Int64))
    foreign(name, f, target) = BlackBoxKernel(name; native=NativeBinding(f),
        jax=JAXBinding("jax.numpy", target))
    less = foreign(:less, <, "less")
    negative = foreign(:negative, -, "negative")
    gradient = foreign(:gradient, -, "negative")
    seq = RKM.ResolvedSequence
    call = RKM.ResolvedCall
    publish = RKM.ResolvedPublish
    graph = MethodGraph([
        Quantity(:position), Quantity(:cached, (:position,), gradient),
        Quantity(:k), Quantity(:limit), Quantity(:one), Quantity(:previous),
        Quantity(:running, (:k, :limit), less), Quantity(:seen),
        Quantity(:marker, (:k,), negative), Quantity(:pair), Quantity(:saved),
        Quantity(:choose), Quantity(:flag), Quantity(:count), Quantity(:i),
        Quantity(:total), Quantity(:scale), Quantity(:initial),
    ])
    # The entry override is deliberately different from gradient(position).
    # The test computes marker before the first body and again on false exit.
    loop = RKM.ResolvedWhile(
        seq(RKM.ResolvedCompute(:marker), RKM.ResolvedCompute(:running)), :running,
        seq(publish((:seen, :previous), (:marker, :position)),
            call((:position,), foreign(:add_position, +, "add"), (:position, :cached)),
            RKM.ResolvedCompute(:cached), call((:k,), add, (:k, :one))),
        (:position, :cached, :previous, :k, :seen, :marker))
    while_program = RKM.ResolvedMethod(graph,
        (:limit, :position, :cached, :one, :k, :previous, :seen),
        (:position, :cached, :k, :previous, :marker, :running, :seen), seq(loop))

    # Keep a single-output pytree intact; swap it through an aliased branch
    # and exercise simultaneous multi-output publication in the other branch.
    parts = BlackBoxKernel(:parts; native=NativeBinding((x,y) -> (x,y)),
        jax=JAXBinding("resolved_jax", "parts"))
    choice = RKM.ResolvedIf(:choose,
        seq(publish((:pair, :saved), (:saved, :pair))),
        seq(call((:pair, :saved), parts, (:pair, :saved))), (:pair, :saved))
    branch_program = RKM.ResolvedMethod(graph, (:pair, :choose, :saved),
        (:saved, :pair), seq(choice))

    # Change the count inside the loop to check that the bound is captured.
    # A zero-trip run preserves the entry index and all unrelated scalar types.
    repeat = RKM.ResolvedRepeat(:count, :i, seq(
        call((:total,), foreign(:total, +, "add"), (:total, :i)),
        RKM.ResolvedConst(:count, 0), RKM.ResolvedConst(:flag, true),
        RKM.ResolvedConst(:scale, 0.25)), (:total, :count, :i, :flag, :scale))
    repeat_program = RKM.ResolvedMethod(graph, (:i, :count, :total, :flag, :scale),
        (:total, :i, :count, :flag, :scale), seq(repeat))

    # A joint recipe named as one output retains its pytree structure.
    joint = BlackBoxKernel(:joint; native=NativeBinding(x -> (x,-x)),
        jax=JAXBinding("resolved_jax", "joint"))
    single = RKM.ResolvedMethod(graph, (:position,), (:pair,),
        seq(call((:pair,), joint, (:position,))))
    empty_program = RKM.ResolvedMethod(graph, (), (), seq())
    mktempdir() do dir
        programs = (; while_program, branch_program, repeat_program, single, empty_program)
        for (name, program) in pairs(programs)
            source = jax_source(program)
            @test !occursin("_read_", source)
            @test !occursin("debug.callback", source)
            write(joinpath(dir, "$name.py"), source)
        end
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to run the emitted modules"
        else
            command = `$python $(joinpath(@__DIR__, "resolved_jax.py")) $dir`
            @test success(pipeline(command; stdout, stderr))
        end
    end
end
