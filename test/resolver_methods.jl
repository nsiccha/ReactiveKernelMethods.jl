module ResolverMethodSignatures

using Test, LinearAlgebra, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using Random: Xoshiro
const R = ReactiveKernelMethods

@testset "fixed-metric NUTS entry signatures" begin
    for (rule, metric, T) in ((:blackjax, :dense, Float32), (:dynamichmc, :diagonal, Float64))
        calls = Ref(0)
        target = BlackBoxKernel(:eval; native=NativeBinding((q, c) -> begin
            calls[] += 1
            (-dot(q, q) / 2, -q)
        end), jax=JAXBinding("fixture", "value_and_gradient"))
        for record in (false, true), cached in (false, true)
            method = reactive_nuts_method(; rule, metric, float_type=T, value_and_gradient=target,
                record_leaves=record, randomness=nuts_randomness(:injected))
            program = resolve_method(method; valid=nuts_inputs(method; cached), outputs=nuts_outputs(method))
            sites = [s.regions for s in resolved_kernel_sites(program) if s.kernel === :eval]
            # The target is evaluated at one place, in the body of the loop over the
            # states of a half in the body of the loop over doublings, under no
            # condition, and before both loops without a cache.
            @test length(sites) == 2 - cached
            @test cached || first(sites) == ()
            @test map(first, last(sites)) == (:while_body, :while_body)
            @test first(last(sites)) == (:while_body => :expanding)
            for depth in (1, 3)
                q = zeros(T, 2)
                key = (T[1, 0.5], Bool[true, false, true], zeros(T, 7), zeros(T, 3))
                mass = metric === :dense ? Matrix{T}(I, 2, 2) : ones(T, 2)
                cache = cached ? (; logdensity=zero(T), gradient=-q) : (;)
                state = reactive_nuts_state(method; position=q, key, control=(), step_size=T(0.125),
                    inverse_mass=mass, max_depth=depth, cache...)
                calls[] = 0
                # The state holds a value for every source, and the program
                # takes those it reads at entry.
                @test_throws ArgumentError resolved_inputs(program, state)
                result = run_resolved(program, map(name -> read!(state, name), program.inputs)...)
                resolved_calls = calls[]
                calls[] = 0
                run!(state, method)
                @test isequal(result, map(n -> read!(state, n), program.outputs))
                @test resolved_calls == calls[] == 2^depth - 1 + !cached
            end
        end
    end
end

# A state whose one method asks `isnothing(part)`. The build decides that
# branch for the example, and no step of the program reads `part`.
@kernel decided(a, part) = begin
    absent!() = begin
        if isnothing(part)
            a += 2
        else
            a += sum(part.values)
        end
    end
end

# A method that is asked for its lists and then dropped: a reference to its
# quantities that does not keep them alive.
@noinline function dropped_method(joint)
    gone = nuts_segment_method(; value_and_gradient=BlackBoxKernel(:eval; native=NativeBinding(joint)), rule=:blackjax)
    nuts_segment_inputs(gone)
    WeakRef(gone.graph.quantities)
end

# An observer whose input only an equation reads: no routine of the method
# reads `limit`, so it is read at entry only where `doubled` is asked for.
@kernel doubles_its_limit(limit) = begin
    doubled = 2 * limit
    observe_leaf!() = begin
        seen = 1
    end
end

# The entry of each NUTS form is what its scheduled program reads before it
# writes it. Every other source of the method is scratch: it has no entry
# value, and `resolve_method` works it out, so no call lists it.
@testset "NUTS entry: what a program reads before it writes it" begin
    joint(q, c) = (-dot(q, q) / 2, -q)
    target = BlackBoxKernel(:eval; native=NativeBinding(joint))
    d, depth, n = 3, 3, 2
    rng = Xoshiro(20261223)
    q = [0.3, -0.2, 0.5]
    variates = (randn(rng, d, n), rand(rng, Bool, depth, n), rand(rng, (1 << depth) - 1, n), rand(rng, depth, n))
    lowrank = (; metric_directions=Matrix(qr(randn(rng, d, 2)).Q)[:, 1:2], metric_variances=[1.6, 0.7])
    at(metric) = (; position=q, control=(), step_size=0.3, inverse_mass=[0.7, 1.0, 1.4], max_depth=depth,
        logdensity=joint(q, ())[1], gradient=joint(q, ())[2], (metric === :lowrank ? lowrank : (;))...)
    sources(m) = Tuple(x.name for x in m.graph.quantities if x.kernel === nothing)
    forms = (
        (name="transition", metrics=(:diagonal, :dense), inputs=nuts_inputs, outputs=nuts_outputs,
            method=(rule, metric) -> reactive_nuts_method(; value_and_gradient=target, rule, metric),
            values=(m, metric) -> reactive_nuts_prototypes(m; at(:diagonal)..., key=UInt64(97),
                inverse_mass=metric === :dense ? [0.7 0.1 0.0; 0.1 1.0 0.2; 0.0 0.2 1.4] : [0.7, 1.0, 1.4])),
        (name="one step", metrics=(:diagonal, :lowrank), inputs=nuts_advance_inputs, outputs=nuts_advance_outputs,
            method=(rule, metric) -> nuts_advance_method(; value_and_gradient=target, rule, metric),
            values=(m, metric) -> nuts_advance_prototypes(m; at(metric)..., variates)),
        (name="segment", metrics=(:diagonal, :lowrank), inputs=nuts_segment_inputs, outputs=nuts_segment_outputs,
            method=(rule, metric) -> nuts_segment_method(; value_and_gradient=target, rule, metric),
            values=(m, metric) -> nuts_segment_prototypes(m; at(metric)..., variates, n_transitions=n,
                adaptation=dual_averaging_state(0.3), divergence_threshold=1000.0)))
    @testset "$(form.name), $rule, $metric" for form in forms, rule in (:dynamichmc, :blackjax), metric in form.metrics
        m = form.method(rule, metric)
        inputs, outputs = form.inputs(m), form.outputs(m)
        every = (sources(m)..., :logdensity, :gradient)
        scratch = filter(!in(inputs), sources(m))
        # The entry is part of the sources and the two cached values, in the
        # method's order, and no value the compiler names is an entry.
        @test inputs == filter(in(inputs), every) && !isempty(scratch)
        @test !any(name -> startswith(String(name), "#"), inputs)
        # The list is kept for the method: asking again makes no schedule.
        @test (@allocated form.inputs(m)) < 50_000
        # The resolve as a caller writes it: the list and the outputs, and no
        # word about the scratch. Naming the scratch as `locals` changes
        # nothing in the program.
        short = resolve_method(m; valid=inputs, outputs)
        @test program_text(resolve_method(m; valid=inputs, outputs, locals=scratch)) == program_text(short)
        # The list is no longer than it has to be: without any one of its
        # sources the resolve refuses, and names that source. The pattern
        # takes each of the three refusals: at the read, where paths meet, and
        # `missing source quantity x:` for an entry that a condition names.
        for name in filter(in(sources(m)), inputs)
            @test_throws Regex("source (quantity )?\\Q$name\\E[ :]") resolve_method(m;
                valid=filter(!=(name), inputs), outputs)
        end
        # A caller that lists every source as `valid`, as the lists did
        # before, gets a program of the same results: an entry value that the
        # method does not read is not used.
        long = resolve_method(m; valid=every, outputs)
        first_values, second_values = form.values(m, metric), form.values(m, metric)
        got = run_resolved(short, map(name -> first_values[name], inputs)...)
        want = run_resolved(long, map(name -> second_values[name], every)...)
        @test isequal(got, want)
    end
    # DynamicHMC's rule with a diagonal metric: the chain state, the controls,
    # and the arrays of the runs that wait, which a slice write fills. The
    # docstring of `nuts_inputs` and the changelog name this list. The two
    # sums of a half were on it up to 0.1.96: a loop writes them and the text
    # reads them after it. The text that seeds a tree assigns both now.
    m = reactive_nuts_method(; value_and_gradient=target, rule=:dynamichmc)
    cold = (:key, :position, :inverse_mass, :control, :step_size, :max_depth, :divergence_threshold,
        :pending_first, :pending_last, :pending_rho)
    @test nuts_inputs(m) == (cold..., :logdensity, :gradient)
    @test nuts_inputs(m; cached=false) == cold
    # A caller who still lists the two as `valid` has them taken: they are sources of the method, and the
    # program reads neither (the loop over every source above holds that for each of them).
    @test (:half_weight, :half_accept) ⊆ sources(m)
    # A dense metric keeps the velocities at the ends of the runs that wait.
    dense = reactive_nuts_method(; value_and_gradient=target, rule=:dynamichmc, metric=:dense)
    @test Tuple(setdiff(nuts_inputs(dense), nuts_inputs(m))) == (:pending_v_first, :pending_v_last)
    # The one-step form: the kernel's arguments, the fields of the tree, and
    # three values that a caller takes from the prototypes at every call.
    for (rule, metric) in ((:dynamichmc, :lowrank), (:blackjax, :diagonal))
        step = nuts_advance_method(; value_and_gradient=target, rule, metric)
        arguments = (:variates, :transition, :position, :logdensity, :gradient, :step_size, :inverse_mass,
            :metric_directions, :metric_variances, :control, :max_depth, :divergence_threshold)
        tree = keys(nuts_advance_state(step, q, depth))
        @test issubset(tree, nuts_advance_inputs(step))
        @test Tuple(setdiff(nuts_advance_inputs(step), tree, arguments)) == (:turning, :depth, :acceptance_rate)
        @test nuts_advance_prototypes(step; at(metric)..., variates).turning === false
    end
    # The segment: its arguments and the arrays of its trace.
    segment = nuts_segment_method(; value_and_gradient=target, rule=:dynamichmc, metric=:diagonal)
    @test issubset((:variates, :position, :step_size, :inverse_mass, :adaptation, :control, :n_transitions, :max_depth,
        :divergence_threshold, :positions, :gradients, :logdensities, :acceptance_rates, :depths, :gradient_counts,
        :divergences), nuts_segment_inputs(segment))
    # The segment without cached values. Its list lacks the log density and
    # the gradient. A transition reads both before it writes the position, and
    # the outputs read both after the loop of transitions, so the program
    # computes them once before the first transition, or after a loop of no
    # transition. The list is kept with its schedule as the default list is,
    # and the kept schedule gives the program of a schedule made for the list.
    # Against the program that takes both values at entry, the target is
    # called once more and the outputs are the same, at 0, 1 and 3 transitions.
    #
    # The shape. With both values at entry the transitions are one loop, and
    # the target stands at one place, in the tree. Without them the
    # scheduler's pass that avoids copies computes both before that loop, at
    # one place more, and the loop stays one loop. Only that pass has this
    # answer for a counted loop (`_compute_earlier!`). It makes the program
    # under BlackJAX's rule. Under DynamicHMC's and Stan's rule the method is
    # scheduled by the pass with copies alone, which sets the first transition
    # apart from the later ones, as in 0.1.95. The target then stands at four
    # places: where the first transition starts, in its tree, in the tree of
    # the later transitions, and after a loop of no transition, where the
    # outputs read both values.
    target_calls = Ref(0)
    counting_target = BlackBoxKernel(:eval; native=NativeBinding((q, c) -> (target_calls[] += 1; joint(q, c))))
    places(program) = [s.regions for s in resolved_kernel_sites(program) if s.kernel === :eval]
    three_columns = (randn(Xoshiro(20261224), d, 3), rand(Xoshiro(1), Bool, depth, 3), rand(Xoshiro(2), (1 << depth) - 1, 3),
        rand(Xoshiro(3), depth, 3))
    for (rule, copies_alone) in ((:dynamichmc, true), (:stan, true), (:blackjax, false))
        uncached = nuts_segment_method(; value_and_gradient=counting_target, rule, metric=:diagonal)
        segment_outputs = nuts_segment_outputs(uncached)
        with_cached, without_cached = nuts_segment_inputs(uncached), nuts_segment_inputs(uncached; cached=false)
        @test Tuple(setdiff(with_cached, without_cached)) == (:logdensity, :gradient)
        kept = R._kept_schedule(uncached, without_cached, segment_outputs)
        @test kept isa R._KeptSchedule
        @test (rule, kept.copies_alone) == (rule, copies_alone)
        lean_program = resolve_method(uncached; valid=without_cached, outputs=segment_outputs)
        full_program = resolve_method(uncached; valid=with_cached, outputs=segment_outputs)
        @test program_text(lean_program) ==
            program_text(R._resolve_program(uncached, without_cached, segment_outputs, :static, (), R._Scheduling()))
        one_loop = only(places(full_program))
        @test map(first, one_loop) == (:repeat, :while_body, :while_body)
        in_tree(kind) = (kind => :n_transitions, one_loop[2:end]...)
        @test places(lean_program) == (copies_alone ?
            [(:first => :n_transitions,), in_tree(:first), in_tree(:body), (:empty => :n_transitions,)] : [(), one_loop])
        for transitions in (0, 1, 3)
            segment_examples() = nuts_segment_prototypes(uncached; at(:diagonal)..., variates=three_columns,
                n_transitions=transitions, adaptation=dual_averaging_state(0.3), divergence_threshold=1000.0)
            lean_values, full_values = segment_examples(), segment_examples()
            target_calls[] = 0
            lean_result = run_resolved(lean_program, map(name -> lean_values[name], without_cached)...)
            lean_calls = target_calls[]
            target_calls[] = 0
            full_result = run_resolved(full_program, map(name -> full_values[name], with_cached)...)
            @test isequal(lean_result, full_result)
            @test (rule, transitions, lean_calls) == (rule, transitions, target_calls[] + 1)
        end
    end
    # The entry and its prototypes take one list. Of the values that a
    # prototypes function has not made, which are the inputs that an extension
    # added (test/extensions.jl), it asks for those that the entry takes. A
    # value of the standard method is taken away by hand here to stand for
    # one: first one of the list, then one of the scratch.
    made = Dict{Symbol,Any}(pairs(reactive_nuts_prototypes(m; at(:diagonal)..., key=UInt64(97))))
    lacking(name) = delete!(copy(made), name)
    @test_throws "this method has the input `step_size`" R._all_values(m, lacking(:step_size), (;), nuts_outputs(m))
    @test R._all_values(m, lacking(:step_size), (; step_size=0.5), nuts_outputs(m)).step_size === 0.5
    # One that this entry does not take is not asked for. An entry made for
    # other outputs may take it, so a value given for it is kept, and the
    # refusal of a name that is no such input names it among them.
    unread = first(filter(!in(nuts_inputs(m)), sources(m)))
    @test !haskey(R._all_values(m, lacking(unread), (;), nuts_outputs(m)), unread)
    @test haskey(R._all_values(m, lacking(unread), NamedTuple{(unread,)}((made[unread],)), nuts_outputs(m)), unread)
    @test_throws "the inputs that an extension added to this method are ($(repr(unread)),)" R._all_values(m,
        lacking(unread), (; position=made[:position]), nuts_outputs(m))
    # A method that has such an input: the entry of its own outputs does not
    # take `limit`, and the prototypes do not ask for it. The interpreter's
    # state holds every source, and an entry made for `doubled` takes
    # `limit`: each asks for the value by name where it was not given.
    observed = reactive_nuts_method(; value_and_gradient=target, observers=(doubles_its_limit,), inputs=(; limit=0.5))
    given = (; at(:diagonal)..., key=UInt64(97))
    wanted = (nuts_outputs(observed)..., :doubled)
    @test :limit ∉ nuts_inputs(observed) && :limit in R._nuts_entry(observed, wanted, true)
    @test !haskey(reactive_nuts_prototypes(observed; given...), :limit)
    @test reactive_nuts_prototypes(observed; given..., inputs=(; limit=0.25)).limit === 0.25
    @test_throws "this method has the input `limit`, which an extension added" reactive_nuts_state(observed; given...)
    @test read!(reactive_nuts_state(observed; given..., inputs=(; limit=0.25)), :doubled) == 0.5
    @test_throws "this method has the input `limit`, which an extension added" R._with_added(
        reactive_nuts_prototypes(observed; given...), R._nuts_entry(observed, wanted, true))
    # A list of one form is not asked of a method of another.
    @test_throws "method names unknown quantity positions" nuts_segment_inputs(m)
    @test_throws "expected a method from nuts_advance_method" nuts_advance_inputs(m)
    # An entry whose type or size decided a branch when the method was built
    # stays in the list though no step reads it: every way of running the
    # program asks it at entry. No shipped NUTS text has such a branch: its
    # methods ask the range of the depth limit alone, which their steps read
    # too. So the list is read here for a small state that has one.
    held = compile_state_transition(decided, :absent!, (; a=1.0, part=nothing); outputs=(:a,))
    @test !isempty(held.method.graph.conditions)
    # The depth limit in its range, and in the arrays of the waiting subtrees.
    @test all(map(R._entry_text, x.graph.conditions) ==
        ["max_depth in 1:62"; ["size($n, 1) >= max_depth" for k in x.graph.lengths for n in k.slots]] for x in (m, dense))
    @test R._nuts_entry_list(held.method, (:a,), false) == (:a, :part) == held.program.inputs
    # The lists asked last are kept, and no more: a method that is asked
    # again after many others gets the same list.
    small = reactive_nuts_method(; value_and_gradient=target, rule=:blackjax)
    before = nuts_inputs(small)
    for name in nuts_outputs(small), cached in (false, true)
        @test issubset(R._nuts_entry(small, (name,), cached), before)
    end
    @test length(R._NUTS_ENTRIES) == R._NUTS_ENTRIES_KEPT
    @test nuts_inputs(small) == before
    # A kept list holds no method and no target: a method that its caller
    # drops is collected, and its lists go at the next call.
    ref = dropped_method(joint)
    GC.gc(); GC.gc()
    @test ref.value === nothing
    nuts_inputs(small)
    @test all(e -> e.quantities.value !== nothing && e.instructions.value !== nothing, R._NUTS_ENTRIES)
end

@testset "the Riemannian sampler calls its target and its metric as often as its method" begin
    # The scheduled program, run natively, against the method's own interpreter:
    # the same result, and each black box called the same number of times.
    calls = Dict(:target => 0, :metric => 0)
    function target(q, _)
        calls[:target] += 1
        (-dot(q, q) / 2, -q)
    end
    function geometry(q, _)
        calls[:metric] += 1
        d = length(q)
        G = Matrix{eltype(q)}(I, d, d) + q * q'
        dG = [(i == k) * q[j] + (j == k) * q[i] for i in 1:d, j in 1:d, k in 1:d]
        G, dG
    end
    counted(run) = (foreach(k -> calls[k] = 0, collect(keys(calls))); result = run(); (result, copy(calls)))
    q = [0.25, -0.5]
    for n_steps in (0, 1, 3), cached in (false, true)
        cache = cached ? (; cached=(-dot(q, q) / 2, -q)) : (;)
        sampler = riemannian_hmc(target, geometry; position=q, noise=[0.5, 0.375], uniform=0.2,
            step_size=0.125, n_steps, cache...)
        native = prepare_julia(sampler)
        interpreted, by_method = counted(() -> run!(sampler))
        scheduled, by_program = counted(() -> transition!(native))
        @test by_program == by_method
        @test by_method[:metric] > 0
        @test scheduled.accepted == interpreted.accepted
        @test scheduled.position ≈ interpreted.position rtol=1e-12
        @test scheduled.momentum ≈ interpreted.momentum rtol=1e-12
    end
end

end
