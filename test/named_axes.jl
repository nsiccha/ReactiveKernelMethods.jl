module NamedAxesTests

using Test, LinearAlgebra, Random, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernels
import ReactiveKernelsJAX
const R = ReactiveKernelMethods
const P = ReactiveKernels.Procedures

# The score is read in only one arm. Both it and the intermediate array
# may be current at the head of the next trip, so both need storage.
@kernel search(info, step, f) = begin
    trial = step .* info.start.x
    score = f(trial)
end
@kernel together(info, step, f) = begin
    trial = step .* (info.x .+ info.y)
    score = f(trial)
end
@kernel by_depth(depth, step, f) = begin
    trial = step .* depth
    score = f(trial)
end
@kernel supplied(info, step, make) = begin
    trial = make(info, step)
end

@kernel fill_from(w, v) = begin
    supplied!(make) = begin
        u = make(v)
        w .= u
        return u
    end
    known!() = begin
        u = 2 .* v
        w .= u
        return u
    end
end
@kernel add_pair(x, y) = begin
    total = x + y
end
@kernel paired(x, y) = begin
    step!() = begin
        pairs = [add_pair(x[j], y[j]) for j in axes(x, 1)]
        sums = [t.total for t in pairs]
        return sums
    end
end

@testset "A fill can broadcast a singleton" begin
    inputs = (; w=zeros(2), v=ones(2))
    opaque = compile_state_transition(fill_from, :supplied!, inputs; outputs=(:w,:u),
        bindings=(; make=v -> 2 .* v), hints=(; u=ones(2)))
    known = compile_state_transition(fill_from, :known!, inputs; outputs=(:w,:u))
    @test opaque.program.graph.declared[:u].axes == (nothing,)
    @test known.program.graph.declared[:u].axes == known.program.graph.declared[:v].axes
    for s in (opaque, known)
        @test run!(s; w=zeros(3), v=ones(1)) == (; w=fill(2.,3), u=[2.])
    end
end

@testset "Mapped inputs must still agree after the build" begin
    build(m,n) = compile_state_transition(paired, :step!, (; x=ones(m), y=ones(n)); outputs=(:sums,))
    @test_throws DimensionMismatch build(2,3)
    s = build(2,2)
    p = resolved_procedure(s).procedure
    layouts = s.program.graph.declared
    @test layouts[:sums].axes in (layouts[:x].axes, layouts[:y].axes)
    @test only(run_resolved(s.program, ones(3), ones(3))) == P.interpret(p, ones(3), ones(3)) == fill(2.,3)
    for (m,n) in ((1,3),(3,1),(3,2))
        @test_throws DimensionMismatch run_resolved(s.program, ones(m), ones(n))
        @test_throws DimensionMismatch P.interpret(p, ones(m), ones(n))
    end
end

score(x) = sum(abs2,x)
target = BlackBoxKernel(:score; native=NativeBinding(score))
entry(info) = (; info, step=1., n=2, i=0, read=true, change=false, depth=ones(2))
function cached(ctx, state, bindings, result)
    R._attach_kernel!(ctx, state, bindings)
    body = Repeat(:n, Sequence(Choose(:read, Materialize(result), Sequence()),
        Choose(:change, SetValue(:step, 2.), Sequence())); index=:i)
    m = MethodSpec(R.method_graph(ctx, body), body)
    outputs = result === :trial ? (:trial,) : (:score,:trial)
    s = R._sampler_transition(m, R.method_prototypes(ctx), keys(entry(nothing)), outputs; cache_mode=:auto)
    @test check_program(s.program) === s.program
    @test !isempty(s.program.cache_flags)
    @test all(n -> R._program_graph(s.program).declared[n] === Bool, s.program.cache_flags)
    s
end
slot(s) = only(x for x in s.program.body.instructions if x isa R.ResolvedPlaceholder && x.destination === :trial)
function scored(info, state)
    ctx = R.MethodSource(; inputs=entry(info), hints=(; score=0.))
    cached(ctx, state, (; f=target), :score)
end

@kernel storage(info, taken) = begin
    by_count!() = begin
        x = info.x
        rows = Vector{typeof(x)}(undef, 2^info.count)
        rows[1] = x
        taken = rows[1]
    end
    fixed!() = begin
        x = info.x
        rows = Vector{typeof(x)}(undef, 4)
        rows[1] = x
        taken = rows[1]
    end
end
const info = (; count=2, x=ones(2))
function bank(method)
    ctx = R.MethodSource(; inputs=(; info, taken=zeros(2)))
    R.kernel_method(ctx, storage, method).graph.declared[:rows]
end
function opaque(origin, make)
    ctx = R.MethodSource(; inputs=entry(info), hints=(; trial=make(info, 1.)))
    R._declare_axes!(origin, ctx, :trial)
    cached(ctx, supplied, (; make=BlackBoxKernel(:make; native=NativeBinding(make))), :trial)
end
matrix(i,t) = repeat(reshape(t .* i.x,1,:), 2^i.count)
nested(i,t) = (; first=t, rest=(; v=t .* i.x))
partial(i,t) = (; v=t .* i.x, rest=(; unknown=ones(1)))
# A part that is `nothing` in every run, as the plans of a group of stations without fields: JAX has `None` there.
absent(i,t) = (; v=t .* i.x, rest=(; n=i.count, plan=nothing))
factor(i,t) = cholesky(Matrix{Float64}(I,length(i.x),length(i.x)))
coordinate = R._EntrySize(R._EntryPath(:info, (:x,), (2,)),1,2)

@kernel reads_shapes(table, levels) = begin
    observe_initial!() = begin
        by_level = zero(levels)
    end
    observe_leaf!(; z) = begin
        scores = table * z.position
    end
end

@testset "NUTS and extension axes" begin
    joint = BlackBoxKernel(:eval; native=NativeBinding((q,c) -> (-score(q)/2, -q)))
    m = reactive_nuts_method(; value_and_gradient=joint, record_leaves=true, observers=(reads_shapes,),
        inputs=(; table=zeros(1,2), levels=ones(2)), axes=(; table=(:own,:dimension), levels=(:max_depth,)))
    layouts = m.graph.declared
    own = only(layouts[:scores].axes)
    @test own isa R._EntrySize && own.array == R._root_path(:table) && own.axis == 1
    @test layouts[:table].axes[2] == only(layouts[:position].axes)
    @test layouts[:by_level].axes == (R._root_path(:max_depth),)
    @test layouts[:leaf_positions].axes[1] == R._axis_calculation(:^, 2, R._root_path(:max_depth))
    leaf = nuts_advance_method(; value_and_gradient=joint)
    for program in (resolve_method(m; valid=nuts_inputs(m), outputs=nuts_outputs(m)),
                    resolve_method(leaf; valid=nuts_advance_inputs(leaf), outputs=nuts_advance_outputs(leaf)))
        graph = R._resolved_storage_graph(program)
        @test all(q -> R._proven_layout(graph.declared[q.name]), graph.quantities)
        @test check_program(program) === program
    end
end

@testset "replay keys and fixed groups" begin
    groups = 2
    for d in (2, 5)
        tapes = warmuphmc_replay_tapes(Xoshiro(4), Float64, d, 4; max_tree_depth=2)
        key = R._whmc_replay_key(tapes, 0)
        prototype = (; position=zeros(d), control=zeros(6), key)
        hints = (; R._whmc_key_hints(key)..., gradient=zeros(d), leaf_location=zeros(4),
            chain_regression=zeros(groups,8), chain_scores=zeros(11groups,8),
            trial_terms=zeros(d,4), trial_moments=zeros(d,5))
        ctx = R.MethodSource(; inputs=prototype, hints)
        R._whmc_axes!(ctx, prototype, hints, groups)
        layout(name) = R._declaration(hints[name], ctx.layouts.named[name])
        @test layout(:tree_key)[3] === layout(:subtree_key)[1]
        @test R._layout_text(layout(:subtree_key)[1]) == "Vector{Float64}[size(key[3], 1)]"
        @test layout(:chain_regression).axes == (groups,8)
        @test layout(:chain_scores).axes == (11groups,8)
        @test layout(:trial_terms).axes == (R._EntrySize(R._root_path(:position),1,d),4)
        @test layout(:trial_moments).axes == (only(layout(:gradient).axes),5)
        @test R._entry_text(only(layout(:leaf_location).axes)) == "(size(control, 1) - 2)"
    end
end

function factor_entry(item, fields, places)
    graph = R.method_graph(R.MethodSource(; inputs=(; item)), Sequence())
    program = resolve_method(MethodSpec(graph, Sequence()); valid=(:item,), outputs=(:item,))
    @test check_program(program) === program
    @test isempty(program.body.instructions)
    @test only(run_resolved(program, item)) == item
    procedure = resolved_procedure(program, (; item)).procedure
    @test P.interpret(procedure, item) == item
    # A Cholesky has exactly the two axes of its matrix.
    path = R._EntryPath(:item, fields, places)
    invalid = R._AxesLayout{Float64,1}((R._EntrySize(path, 3, 2),))
    bad = MethodGraph([Quantity(:item), Quantity(:result)];
        declared=Dict{Symbol,Any}(:item => graph.declared[:item], :result => invalid))
    malformed = resolve_method(MethodSpec(bad, Sequence()); valid=(:item,:result), outputs=(:result,))
    @test_throws "size($(R._entry_text(path)), 3)" check_program(malformed)
    jax_source(program; prototypes=(; item))
end

@testset "one schedule at independent sizes" begin
    s = scored((; start=(; x=ones(2))), search)
    @test isnothing(slot(s).like) # depth also has two entries in the example
    @test slot(scored(info, by_depth)).like === :depth
    @test !occursin("size(info.start.x, 1)", program_text(s))
    @test occursin("size(info.start.x, 1)", program_text(s; layouts=true))
    @test all(R._proven_layout, values(s.program.graph.declared))
    form = resolved_procedure(s; hints=true).procedure
    sized = only(x for x in form.body if x isa P.Reserve && !isnothing(x.size))
    @test last(only(sized.size)) == 1
    @test first(only(sized.size)) != :depth
    for (d,n) in ((1,3),(3,1),(4,2)), read in (true,false), change in (true,false)
        x = Float64.(1:d)
        args = ((; start=(; x)),1.,n,0,read,change,zeros(n))
        expected = change ? 2x : x
        @test Tuple(P.interpret(form,args...; externals=(; score))) ==
            run_resolved(s.program,args...) == (score(expected), expected)
    end
    # The checker cannot use the coincident example lengths as a proof.
    wrong = R.ResolvedMethod(s.program.graph, s.program.inputs, (:n,),
        R.ResolvedSequence(R.ResolvedPlaceholder(:trial,:depth)))
    @test any(p -> p.rule === :reserve_layout, R._program_problems(wrong))
    empty = R.ResolvedSequence()
    for (rule, step) in ((:condition_layout, R.ResolvedIf(:n,empty,empty,())),
                         (:count_layout, R.ResolvedRepeat(:step,nothing,empty,())),
                         (:copy_layout, R.ResolvedPublish((:step,),(:depth,))))
        bad = R.ResolvedMethod(s.program.graph, s.program.inputs, (:n,), R.ResolvedSequence(step))
        @test any(p -> p.rule === rule, R._program_problems(bad))
    end

    both = scored((; x=ones(2), y=ones(2)), together)
    # No arithmetic at all. The reserve must still reject mismatched axes.
    alone = R.ResolvedMethod(both.program.graph, (:info,), (:score,),
        R.ResolvedSequence(slot(both),R.ResolvedConst(:score,0.)))
    p = resolved_procedure(check_program(alone),both.prototypes).procedure
    for (a,b) in ((1,3),(3,1),(2,2))
        @test P.interpret(p,(;x=ones(a),y=ones(b))) == 0.
    end
    @test_throws DimensionMismatch P.interpret(p,(;x=ones(2),y=ones(3)))

    rows = bank(:by_count!)
    @test rows.axes[1] isa R._AxisCalculation
    @test rows.axes[2] == coordinate
    @test bank(:fixed!).axes == (4, coordinate)
    mixed = opaque((_,i,n) -> rows.axes[i], matrix)
    @test occursin("inside the wrapper", jax_source(mixed))
    for (field, axis, phrase) in ((:missing,1,"info.missing"), (:x,2,"size(info.x, 2)"))
        path = R._EntryPath(:info, (field,), (2,))
        invalid = R._AxesLayout{Float64,1}((R._EntrySize(path, axis, 2),))
        graph = MethodGraph([Quantity(:info), Quantity(:result)];
            declared=Dict{Symbol,Any}(:info => mixed.program.graph.declared[:info], :result => invalid))
        m = MethodSpec(graph, Sequence())
        program = resolve_method(m; valid=(:info,:result), outputs=(:result,))
        @test any(p -> p.rule === :size_path, R._program_problems(program))
        @test_throws phrase check_program(program)
    end
    p = resolved_procedure(mixed; hints=true).procedure
    for (n,d) in ((1,3),(3,1),(3,4))
        a = (;count=n,x=Float64.(1:d))
        @test P.interpret(p,a,1.,2,0,true,true,ones(2); externals=(;make=matrix)) == matrix(a,2.)
    end
    fixed = opaque((_,i,n) -> i == 1 ? 4 : coordinate, matrix)
    @test occursin("[4, size(info.x, 1)]", program_text(fixed; layouts=true))
    @test_logs min_level=Base.CoreLogging.Warn jax_source(fixed)
    undecided = opaque((_,i,n) -> nothing, matrix)
    @test isnothing(slot(undecided).like)
    @test_logs (:warn,r"size\(trial, 1\) = 4, size\(trial, 2\) = 2") jax_source(undecided)
    @test_logs (:warn,r"array trial without sizes") resolved_procedure(undecided; hints=true)

    record = opaque((_,i,n) -> coordinate, nested)
    # RK 0.2.538 interprets a whole record without sizes. ReactiveKernelsJAX
    # 0.1.73 refuses the loop carry without like.
    proc = @test_logs (:warn,r"record trial without sizes") resolved_procedure(record; hints=true)
    @test isnothing(only(x for x in proc.procedure.body if x isa P.Reserve).size)
    for d in (1,3)
        a = (;count=2,x=ones(d))
        @test P.interpret(proc.procedure,a,1.,2,0,false,false,ones(2); externals=(;make=nested)) == nested(a,1.)
    end
    @test_throws "has no sizes" R.jax_source(proc.procedure)
    same(i,t) = (; count=i.count, x=t .* i.x)
    matched = opaque((_,i,n) -> coordinate, same)
    @test slot(matched).like === :info
    @test !isempty(R.jax_source(resolved_procedure(matched; hints=true).procedure).text)
    chol = opaque((_,i,n) -> coordinate, factor)
    @test_throws "cannot reserve a value of type" resolved_procedure(chol)
    f = factor(info, 1.)
    bare = factor_entry(f, (), ())
    wrapped = factor_entry((; outer=(; factor=f)), (:outer,:factor), (1,1))
    part = opaque((path,i,n) -> path.fields == (:v,) ? coordinate : nothing, partial)
    @test occursin("unresolved", program_text(part; layouts=true))
    @test_logs (:warn,r"record trial without sizes") resolved_procedure(part; hints=true)
    text = @test_logs (:warn,r"size\(trial.rest.unknown, 1\) = 1") jax_source(part)
    @test occursin("jnp.shape(",text)
    without = opaque((path,i,n) -> path.fields == (:v,) ? coordinate : nothing, absent)
    @test occursin("\"rest\": {\"n\": jnp.zeros((), dtype=jnp.int64), \"plan\": None}", jax_source(without))

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON for the reserve checks"
    else
        mktempdir() do dir
            for (file, t) in pairs((; search=s, both, mixed, record, chol, without))
                write(joinpath(dir, "$file.py"), jax_source(t))
            end
            write(joinpath(dir, "part.py"), text)
            write(joinpath(dir, "bare.py"), bare)
            write(joinpath(dir, "wrapped.py"), wrapped)
            write(joinpath(dir, "alone.py"), jax_source(alone; prototypes=both.prototypes))
            script = joinpath(@__DIR__, "named_axes.py")
            @test success(pipeline(`$python $script $dir`; stdout, stderr))
        end
    end
end
end
