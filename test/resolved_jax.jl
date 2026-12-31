using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel
import SpecialFunctions
import ReactiveKernelMethods as RKM

@testset "resolved JAX transitions" begin
    @kernel resolved_add(a, b) = begin
        sum = a + b
    end
    add = PureKernel(resolved_add; have=(:a, :b), want=:sum,
        types=(a=Int32, b=Int32))
    @test invoke_kernel(add, Int32(1), Int32(2)) === Int32(3)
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
        Quantity(:total), Quantity(:scale), Quantity(:rounds), Quantity(:schedule),
        Quantity(:active, (:i, :rounds), less),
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

    lookup = BlackBoxKernel(:lookup; native=NativeBinding((a,i) -> a[i+1]),
        jax=JAXBinding("operator", "getitem"))
    outer = RKM.ResolvedWhile(seq(RKM.ResolvedCompute(:active)), :active,
        seq(call((:limit,), lookup, (:schedule, :i)), RKM.ResolvedConst(:k, 0), loop,
            call((:i,), add, (:i, :one))), (:position, :cached, :i))
    nested = RKM.ResolvedMethod(graph,
        (:schedule, :rounds, :position, :cached, :one, :k, :i, :previous, :seen),
        (:position,), seq(outer))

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

    accumulate = foreign(:accumulate, +, "add")
    peel = RKM.ResolvedPeelRepeat(:count, :i,
        seq(RKM.ResolvedCompute(:cached), publish((:total,), (:cached,)),
            RKM.ResolvedConst(:count, 0)),  # keep the captured trip count
        seq(call((:total,), accumulate, (:total, :i))), (:total, :i),
        seq(publish((:total,), (:position,))),
        seq(call((:total,), accumulate, (:total, :i))), (:total, :i, :count))
    peeled = RKM.ResolvedMethod(graph, (:i, :count, :position), (:total, :i, :count), seq(peel))
    @test [run_resolved(peeled, -1, n, 10) for n in (0, 1, 3)] ==
        [(10, -1, 0), (-9, 1, 0), (-2, 3, 0)]

    # The same code on every trip, and two exits that differ. Everything the
    # loop carries has a value before it, so the loop makes every trip.
    count_and_add() = seq(call((:total,), accumulate, (:total, :i)), RKM.ResolvedConst(:count, 0))
    rounds_alike = RKM.ResolvedMethod(graph, (:i, :count, :total, :position), (:total, :i, :count),
        seq(RKM.ResolvedPeelRepeat(:count, :i, count_and_add(), count_and_add(), (:total, :i, :count),
            seq(publish((:total,), (:position,))), seq(call((:total,), accumulate, (:total, :position))),
            (:total, :i, :count))))
    @test [run_resolved(rounds_alike, -1, n, 5, 10) for n in (0, 1, 3)] == [(10, -1, 0), (16, 1, 0), (21, 3, 0)]
    @test occursin("fori_loop(jnp.zeros_like(", jax_source(rounds_alike))
    # A trip makes `saved`, which the code after the last trip reads and which
    # has no value before the loop. The first trip stands ahead of the loop.
    save_and_add() = seq(publish((:saved,), (:total,)), call((:total,), accumulate, (:total, :i)))
    round_makes = RKM.ResolvedMethod(graph, (:i, :count, :total, :position), (:total, :i),
        seq(RKM.ResolvedPeelRepeat(:count, :i, save_and_add(), save_and_add(), (:total, :i, :saved),
            seq(publish((:total,), (:position,))), seq(publish((:total,), (:saved,))), (:total, :i))))
    @test [run_resolved(round_makes, -1, n, 5, 10) for n in (0, 1, 3)] == [(10, -1), (5, 1), (8, 3)]
    @test occursin("fori_loop(jnp.ones_like(", jax_source(round_makes))

    # A joint recipe named as one output retains its pytree structure.
    joint = BlackBoxKernel(:joint; native=NativeBinding(x -> (x,-x)),
        jax=JAXBinding("resolved_jax", "joint"))
    single = RKM.ResolvedMethod(graph, (:position,), (:pair,),
        seq(call((:pair,), joint, (:position,))))
    # The method can rebind a name outside a loop, including a typed PRNG key.
    replace_slot = RKM.ResolvedMethod(graph, (:saved,), (:previous, :saved),
        seq(publish((:previous,), (:saved,)), RKM.ResolvedConst(:saved, 1)))
    bool_count = RKM.ResolvedMethod(graph, (:count, :total, :one), (:count, :total),
        seq(RKM.ResolvedRepeat(:count, nothing,
            seq(call((:total,), accumulate, (:total, :one))), (:total,))))
    empty_program = RKM.ResolvedMethod(graph, (), (), seq())
    indexed = RKM.ResolvedMethod(graph, (:position,:i,:cached), (:position,:previous),
        seq(call((:previous,), RKM._ReadSlice{2}(0), (:position,:i)),
            call((:position,), RKM._ReplaceSlice{2}(0), (:position,:i,:cached))))
    # Arbitrary graph names survive the public ABI. Python locals must
    # also leave imported modules and the float literal constructor in scope.
    odd_names = (:class, Symbol("x-y"), :x_y, :x_y_2, :jnp, Symbol("line\nbreak"), :__debug__, :float)
    odd_graph = MethodGraph(Quantity.(collect(odd_names)))
    collision = RKM.ResolvedMethod(odd_graph, odd_names, odd_names,
        seq(call((:x_y,), add, (Symbol("x-y"), :x_y)),
            publish((:jnp, Symbol("line\nbreak")), (Symbol("line\nbreak"), :jnp)),
            RKM.ResolvedConst(:float, -Inf)))
    simple = RKM.ResolvedMethod(graph, (:position, :one), (:total,),
        seq(call((:total,), add, (:position, :one))))
    simple_source = jax_source(simple)
    @test occursin("def transition(position, one):", simple_source)
    @test occursin("total = jnp.asarray(position + one, dtype=jnp.int32)", simple_source)
    add64 = PureKernel(resolved_add; have=(:a, :b), want=:sum, types=(a=Float64, b=Float64))
    precision = RKM.ResolvedMethod(graph, (:position, :one), (:total,),
        seq(call((:total,), add64, (:position, :one))))
    keyword_callback = BlackBoxKernel(:class; native=NativeBinding(-), jax=JAXBinding("resolved_jax", "class"))
    foreign_keyword = RKM.ResolvedMethod(graph, (:position,), (:total,),
        seq(call((:total,), keyword_callback, (:position,))))
    @kernel resolved_div2(a) = begin
        q = div(a, 2)
    end
    @kernel resolved_erf_err(initial, energy) = begin
        delta = initial - energy
        val = ifelse(isnan(delta), oftype(delta, -Inf), SpecialFunctions.erf(delta))
    end
    k_div2 = PureKernel(resolved_div2; have=(:a,), want=:q, types=(a=Int64,))
    k_erf_err = PureKernel(resolved_erf_err; have=(:initial, :energy), want=:val,
        types=(initial=Float64, energy=Float64))
    inline_special = RKM.ResolvedMethod(graph, (:count, :position, :scale), (:k, :total),
        seq(call((:k,), k_div2, (:count,)), call((:total,), k_erf_err, (:position, :scale))))
    @test !occursin("_build_kernel_", jax_source(inline_special))
    @test occursin("import jax.scipy.special as jsp", jax_source(inline_special))

    # A part of a tuple or record at a place that is an input of the kernel:
    # the two kernels of the Julia driver's set in test/julia.jl. The place is
    # a number of the run, also where an example gives one.
    @kernel resolved_part_at(pair, i) = begin
        r = pair[i] + 1.0
    end
    @kernel resolved_side_at(sides, left) = begin
        r = sides[left] + 1.0
    end
    place_graph = MethodGraph(Quantity.([:pair, :i, :sides, :left, :r]))
    part_at = RKM.ResolvedMethod(place_graph, (:pair, :i), (:r,), seq(call((:r,),
        PureKernel(resolved_part_at; have=(:pair, :i), want=:r, types=(pair=Tuple{Float64,Int}, i=Int)),
        (:pair, :i))))
    side_at = RKM.ResolvedMethod(place_graph, (:sides, :left), (:r,), seq(call((:r,),
        PureKernel(resolved_side_at; have=(:sides, :left), want=:r,
            types=(sides=NamedTuple{(:left, :right),Tuple{Float64,Float64}}, left=Int)),
        (:sides, :left))))
    # The parts of `pair` have two types, so the part has no one type in JAX.
    # ReactiveKernels refuses the kernel, and its words reach the caller.
    refusal = try
        emitted = jax_source(part_at; prototypes=(; pair=(1.5, 4), i=1, r=0.0))
        # Reached only if the kernel is emitted: the lines that read the part.
        foreach(println, filter(contains("pair"), split(emitted, '\n')))
        ""
    catch e
        e isa InterruptException && rethrow()
        sprint(showerror, e)
    end
    refused = "a computed tuple index needs homogeneous numerical fields and an integer index"
    occursin(refused, refusal) ||
        println("jax_source of `pair[i]`: ", isempty(refusal) ? "emitted, its lines above" : refusal)
    @test occursin(refused, refusal)
    # The parts of `sides` have one type. The example's place is 2, and
    # resolved_jax.py calls the module at 1 and at 2, and at 0 and at 3,
    # outside the record.
    side_source = jax_source(side_at; prototypes=(; sides=(left=2.0, right=5.0), left=2, r=0.0))

    # Float32 resolved QuorumMethod keeps Float32 kernels and never forces x64.
    @kernel q32_step(x) = begin
        y = x .+ 0.5f0
    end
    @kernel q32_sum(x) = begin
        s = x
    end
    pk_step32 = PureKernel(q32_step; have=(:x,), want=:y, types=(x=Vector{Float32},))
    pk_sum32 = PureKernel(q32_sum; have=(:x,), want=:s, types=(x=Vector{Float32},))
    qg32 = MethodGraph([Quantity(:x), Quantity(:verdict), Quantity(:summary, (:x,), pk_sum32)])
    qm32 = QuorumMethod(MethodSpec(qg32, Transition((:x,), pk_step32, (:x,))),
        RKM._centering_admission(Float32); summary=:summary, verdict=:verdict,
        phases=["run"], statuses=["running", "done"],
        prototypes=(x=zeros(Float32, 9), verdict=zeros(Float32, 4), summary=zeros(Float32, 9)))
    qsrc32 = jax_source(qm32, (:x, :verdict))
    @test !occursin("jax_enable_x64", qsrc32)
    @test !occursin("float64", qsrc32)
    @test !occursin("jax_enable_x64", jax_kernels((; step=pk_step32)))
    # So does a method with run-time validity, whose kernels declare Float32,
    # and an Int placeholder of a Float32 program.
    dynamic32 = MethodSpec(MethodGraph([Quantity(:x), Quantity(:s, (:x,), pk_sum32)]), Materialize(:s))
    @test !occursin("jax_enable_x64", jax_source(dynamic32))
    @test occursin("jax_enable_x64", jax_source(dynamic32; float_type=Float64))
    slot = RKM.ResolvedMethod(MethodGraph(Quantity.([:x, :n])), (:x,), (:x, :n),
        seq(RKM.ResolvedPlaceholder(:n)))
    placeholder32 = jax_source(slot; float_type=Float32, prototypes=(; x=1f0, n=0))
    @test occursin("dtype=int)", placeholder32) && !occursin("jax_enable_x64", placeholder32)
    placeholder64 = jax_source(slot; prototypes=(; x=1.0, n=0))
    @test occursin("dtype=jnp.int64)", placeholder64) && occursin("jax_enable_x64", placeholder64)

    mktempdir() do dir
        write(joinpath(dir, "carried_quorum.py"), qsrc32)
        write(joinpath(dir, "cached_quorum.py"), jax_source(qm32))
        write(joinpath(dir, "side_at.py"), side_source)
        programs = (; precision, foreign_keyword, inline_special, while_program, nested, branch_program, repeat_program, peeled, rounds_alike, round_makes, single,
            replace_slot, bool_count, empty_program, indexed, collision)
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
