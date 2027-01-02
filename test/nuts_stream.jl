module NUTSStream

# The NUTS methods with their random draws as kernels of the package
# (`nuts_randomness(:stream)`). A chain has one integer for a key, and the
# method folds the key of each transition itself.
#
# The reference is a method that reads supplied variates. `tapes` below builds
# them with ReactiveKernels' own draws, each at the place that the table in
# `docs/src/samplers/nuts.md` gives it, and shares no code with the kernels
# under test. A method with a stream must then make the same transitions, bit
# for bit.
include("nuts_stream_cases.jl")
using ReactiveKernelMethods: _cross_threshold!
import ReactiveKernelsJAX

transition_method(mode; more...) =
    reactive_nuts_method(; value_and_gradient=TARGET, randomness=nuts_randomness(mode), more...)
# A scheduled program on the entry values `values`: interpreted, or as compiled Julia.
function scheduled(program, values; compiled=false)
    given = map(name -> values[name], program.inputs)
    compiled || return NamedTuple{program.outputs}(run_resolved(program, given...))
    into = map(name -> destination(values[name]), program.outputs)
    NamedTuple{program.outputs}(transition!(prepare_julia(program, values), into, nothing; inputs=given))
end
# What a chain has at the end of a transition, by name.
results(state, names) = NamedTuple{names}(map(n -> deepcopy(read!(state, n)), names))
# `n` transitions of a method that reads tapes, each with the tapes that `variates(t)` gives.
function played(method, options, n; variates=t -> tapes(KEY, t))
    names, now = nuts_outputs(method), (; options.position)
    map(1:n) do t
        state = reactive_nuts_state(method; options..., now..., key=injected(variates(t), options.inverse_mass))
        run!(state, method)
        out = results(state, names)
        now = (; out.position, out.logdensity, out.gradient)
        out
    end
end

@testset "the momentum of each metric" begin
    for T in (Float32, Float64), metric in (:diagonal, :dense, :lowrank)
        draws = RKM._nuts_draws(nuts_randomness(:stream), T, metric)
        @test all(draw -> draw isa PureKernel, draws)
        key = random_fold(KEY, 3)
        z = T.(random_normals(random_fold(key, 0), 0, DIMENSION))
        M = metric === :lowrank ? (T.(DIAGONAL), T.(DIRECTIONS), T.(VARIANCES)) : mass(metric, T)
        expected = metric === :lowrank ? z : momentum(z, M)
        drawn, tree_key = invoke_kernel(draws.momentum_and_tree, key, zeros(T, DIMENSION), M)
        @test drawn isa Vector{T} && drawn == expected
        @test tree_key === key
        # The normal numbers of another transition are other numbers.
        @test drawn != first(invoke_kernel(draws.momentum_and_tree, random_fold(KEY, 4), zeros(T, DIMENSION), M))
    end
    @test_throws "unknown NUTS randomness mode" nuts_randomness(:streams)
end

@testset "transitions from a stream are those of the table's variates, $rule, $metric, $T" for
        (rule, metric, T) in cases(:diagonal, :dense)
    n, options = PLAYED, entry(T, metric)
    tape = transition_method(:injected_graph; rule, metric, float_type=T)
    stream = transition_method(:stream; rule, metric, float_type=T)
    @test nuts_outputs(stream) == (nuts_outputs(tape)..., :transition)
    expected = played(tape, options, n)
    # One state makes them all: no caller folds a key or counts a transition.
    state = reactive_nuts_state(stream; options..., chain_key=KEY)
    @test read!(state, :transition) === 1
    for t in 1:n
        run!(state, stream)
        @test isequal(results(state, nuts_outputs(tape)), expected[t])
        @test read!(state, :transition) === t + 1 && read!(state, :chain_key) === Int64(KEY)
    end
    # Its program gives the third transition from where the second ended.
    from = expected[2]
    third(method; compiled=false, draws...) = scheduled(
        resolve_method(method; valid=nuts_inputs(method), outputs=nuts_outputs(method)),
        reactive_nuts_prototypes(method; options..., from.position, from.logdensity, from.gradient, draws...); compiled)
    @test issubset((:chain_key, :transition), nuts_inputs(stream)) && :key ∉ nuts_inputs(stream)
    key = injected(tapes(KEY, 3), options.inverse_mass)
    # Compiled code is held to the compiled code of the method with tapes.
    for compiled in (T === Float64 && rule !== :stan ? (false, true) : (false,))
        got = third(stream; compiled, chain_key=KEY, transition=3)
        @test isequal(NamedTuple{nuts_outputs(tape)}(got), compiled ? third(tape; compiled, key) : expected[3])
        @test got.transition === 4
    end
end

@testset "each kind of draw decides something in these transitions" begin
    # The comparison above holds a draw only where the draw matters. Each of
    # the four tapes, changed alone, gives other transitions.
    method, options, n = transition_method(:injected_graph), entry(Float64, :diagonal), PLAYED
    expected = played(method, options, n)
    # A uniform next to 1 takes a leaf or a doubling only where it is certain.
    refusing(x) = fill(prevfloat(1.0), length(x))
    for (name, other) in pairs((; normals=z -> -z, directions=x -> .!x, leaves=refusing, doublings=refusing))
        changed(t) = (v = tapes(KEY, t); merge(v, NamedTuple{(name,)}((other(v[name]),))))
        @test !isequal(played(method, options, n; variates=changed), expected)
    end
    # Another chain's variates and those of another transition do so too.
    @test !isequal(played(method, options, n; variates=t -> tapes(KEY + 1, t)), expected)
    @test !isequal(played(method, options, n; variates=t -> tapes(KEY, t + 1)), expected)
end

@testset "a stream leaves the target as the only function of the host" begin
    host = BlackBoxKernel(:value_and_gradient; native=NativeBinding(gaussian))
    functions(mode) = begin
        method = reactive_nuts_method(; value_and_gradient=host, randomness=nuts_randomness(mode))
        program = resolve_method(method; valid=nuts_inputs(method), outputs=nuts_outputs(method))
        unique!([site.kernel for site in resolved_kernel_sites(program)])
    end
    @test functions(:stream) == [:value_and_gradient]
    # The same list finds the functions of the default mode.
    @test issetequal(functions(:native),
        [:value_and_gradient, :momentum_and_tree, :doubling, :choose_leaf, :choose_doubling])
end

@testset "a chain's key and number, and the key of one transition, do not mix" begin
    options = entry(Float64, :diagonal)
    stream, tape, native = transition_method.((:stream, :injected_graph, :native))
    start(method; more...) = reactive_nuts_prototypes(method; options..., more...)
    @test_throws "it takes no `key`" start(stream; key=UInt64(1))
    @test_throws "it takes no `key`" start(stream; key=injected(tapes(KEY, 1), DIAGONAL), chain_key=KEY)
    @test_throws "give the chain's key" start(stream)
    @test_throws "takes an integer for `chain_key`" start(stream; chain_key=1.5)
    @test_throws "counts a chain's transitions from 1" start(stream; chain_key=KEY, transition=0)
    @test_throws "counts a chain's transitions from 1" start(stream; chain_key=KEY, transition=-3)
    @test_throws "an integer from 1" start(stream; chain_key=KEY, transition=1.0)
    for method in (tape, native), given in ((; chain_key=KEY), (; transition=2))
        @test_throws "takes the `key` of one transition" start(method; key=UInt64(1), given...)
    end
    @test_throws UndefKeywordError start(native)
    # A key is taken by its 64 bits, as everywhere in the package.
    @test start(stream; chain_key=typemax(UInt64)).chain_key === Int64(-1)
    @test start(stream; chain_key=KEY).transition === 1
end

# ---- The segment and the one-step entry ----------------------------------

# The table's variates of the transitions `numbers`, as the tapes of a segment:
# one column for each transition.
function columns(::Type{T}, root, numbers) where {T}
    each = [tapes(root, t) for t in numbers]
    side(name) = reduce(hcat, (reshape(v[name], :, 1) for v in each))
    (T.(side(:normals)), side(:directions), side(:leaves), side(:doublings))
end
segment_method(randomness; more...) = nuts_segment_method(; value_and_gradient=TARGET, randomness, more...)
segment(method, options; compiled=false) = scheduled(
    resolve_method(method; valid=nuts_segment_inputs(method), outputs=nuts_segment_outputs(method)),
    nuts_segment_prototypes(method; options...); compiled)
# The state that a segment returns, as the start of the next one.
const CONTINUED = (:position, :logdensity, :gradient, :step_size, :adaptation)
const TRACE = (:positions, :gradients, :logdensities, :acceptance_rates, :depths, :gradient_counts, :divergences)

@testset "a segment from a stream is that of the table's variates, $rule, $metric, $T" for
        (rule, metric, T) in cases(:diagonal, :lowrank)
    tape, stream = segment_method(nothing; rule, metric, float_type=T),
        segment_method(nuts_randomness(:stream); rule, metric, float_type=T)
    @test nuts_segment_outputs(tape) == (TRACE..., CONTINUED...)
    @test nuts_segment_outputs(stream) == (TRACE..., CONTINUED..., :first_transition)
    @test issubset((:chain_key, :first_transition), nuts_segment_inputs(stream))
    @test isdisjoint((:variates, :key), nuts_segment_inputs(stream))
    options = (; start(T, metric)..., adapting(T)...)
    names, n = nuts_segment_outputs(tape), PLAYED
    expected = segment(tape, (; options..., n_transitions=n, variates=columns(T, KEY, 1:n)))
    whole = segment(stream, (; options..., n_transitions=n, chain_key=KEY))
    @test isequal(whole[names], expected) && whole.first_transition === n + 1
    # Two calls make the same transitions. The second goes on from what the first returned.
    first_part = segment(stream, (; options..., n_transitions=3, chain_key=KEY))
    @test first_part.first_transition === 4
    second_part = segment(stream, (; options..., first_part[(CONTINUED..., :first_transition)]..., n_transitions=n - 3,
        chain_key=KEY))
    @test all(k -> isequal(cat(first_part[k], second_part[k]; dims=ndims(whole[k])), whole[k]), TRACE)
    @test isequal(second_part[(CONTINUED..., :first_transition)], whole[(CONTINUED..., :first_transition)])
    # A call without a transition leaves the count where it is.
    none = segment(stream, (; options..., n_transitions=0, chain_key=KEY, first_transition=6))
    @test none.first_transition === 6 && none.position == options.position
    # The entry that makes its workspace itself, from the sixth transition on.
    late = (; options..., n_transitions=2, first_transition=6)
    kernel = nuts_segment_kernel(stream; late..., chain_key=KEY)
    @test kernel.have[1:3] == (:chain_key, :first_transition, :position)
    given = merge((; divergence_threshold=T(1000), chain_key=Int64(KEY)), late)
    entered(values) = invoke_kernel(kernel, map(name -> values[name], kernel.have)...)
    out = entered(given)
    @test isequal(out[names], segment(tape, (; options..., n_transitions=2, variates=columns(T, KEY, 6:7))))
    @test out.first_transition === 8
    @test_throws "counts a chain's transitions from 1" entered(merge(given, (; first_transition=0)))
    if T === Float64 && rule !== :stan
        compiled = segment(stream, (; options..., n_transitions=n, chain_key=KEY); compiled=true)
        @test isequal(compiled[names],
            segment(tape, (; options..., n_transitions=n, variates=columns(T, KEY, 1:n)); compiled=true))
        @test compiled.first_transition === n + 1
    end
end

@testset "a segment and single transitions are one chain" begin
    # With a step size that stays, the segment makes the transitions that one state makes by itself.
    options, n = start(Float64, :diagonal), 5
    whole = segment(segment_method(nuts_randomness(:stream)),
        (; options..., adapting(Float64, false)..., n_transitions=n, chain_key=KEY))
    method = transition_method(:stream)
    state = reactive_nuts_state(method; options..., chain_key=KEY)
    for t in 1:n
        run!(state, method)
        @test isequal(read!(state, :position), whole.positions[:, t]) && read!(state, :depth) == whole.depths[t]
    end
    @test read!(state, :transition) === whole.first_transition
    # A warm-up draws with the same kernels, each under the same number.
    draws = nuts_randomness(:stream)
    @test warmuphmc_randomness(:stream)[keys(draws)] === draws
end

# One leapfrog step at a time, from a new tree, until `n` transitions are done.
# `step` takes the entry values by name and gives the step's record.
function stepped(step, values, n)
    done, now = NamedTuple[], values
    # A tree has at most 2^DEPTH - 1 leaves, so a step that never says `done` ends here.
    for _ in 1:n * ((1 << DEPTH) - 1)
        out = step(now)
        # The count stays while a tree grows and moves on by one with it.
        @test out.transition === now.transition + (out.done ? 1 : 0)
        out.done && push!(done, out)
        now = merge(now, out)
        length(done) == n && break
    end
    @test length(done) == n
    done
end
@testset "the one-step entry from a stream makes the segment's transitions, $rule, $metric, $T" for
        (rule, metric, T) in cases(:diagonal, :lowrank)
    n, options, randomness = 5, start(T, metric), nuts_randomness(:stream)
    whole = segment(segment_method(randomness; rule, metric, float_type=T),
        (; options..., adapting(T, false)..., n_transitions=n, chain_key=KEY))
    tree = nuts_advance_state(options.position, DEPTH; rule, metric)
    values = (; options..., divergence_threshold=T(1000), tree, chain_key=Int64(KEY), transition=1)
    agrees(done) = for (t, out) in enumerate(done)
        @test isequal(out.position, whole.positions[:, t]) && isequal(out.gradient, whole.gradients[:, t])
        @test isequal(out.logdensity, whole.logdensities[t]) && isequal(out.acceptance_rate, whole.acceptance_rates[t])
        @test (out.n_states, out.depth, out.diverged) ==
            (whole.gradient_counts[t], whole.depths[t], whole.divergences[t])
    end
    kernel = nuts_advance_kernel(; value_and_gradient=TARGET, rule, metric, float_type=T, randomness, options...,
        chain_key=KEY)
    @test kernel.have[1:4] == (:tree, :chain_key, :transition, :position)
    entered(now) = invoke_kernel(kernel, map(name -> now[name], kernel.have)...)
    agrees(stepped(entered, values, n))
    @test last(keys(entered(values))) === :transition
    @test_throws "counts a chain's transitions from 1" entered(merge(values, (; transition=0)))
    @test_throws "max_depth must be in 1:62" entered(merge(values, (; max_depth=0)))
    # The same step as a method, scheduled.
    method = nuts_advance_method(; value_and_gradient=TARGET, rule, metric, float_type=T, randomness)
    @test nuts_advance_outputs(method) ==
        (:position, :logdensity, :gradient, :depth, :diverged, :acceptance_rate, keys(tree)..., :transition)
    prototypes = nuts_advance_prototypes(method; options..., chain_key=KEY)
    @test prototypes.transition === 1 && prototypes.chain_key === Int64(KEY)
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs=nuts_advance_outputs(method))
    moving = filter(name -> name in program.inputs, keys(values))
    function scheduled_step(now)
        named = merge(prototypes, now.tree, now[moving])
        nuts_advance_result(method, run_resolved(program, map(name -> named[name], program.inputs)...))
    end
    agrees(stepped(scheduled_step, values, n))
end

@testset "the count moves on after a transition that diverged" begin
    # With a threshold of 0 every leaf of a higher energy than the start's is a divergence.
    options, n = (; start(Float64, :diagonal)..., divergence_threshold=0.0), PLAYED
    expected = played(transition_method(:injected_graph), options, n)
    diverged = [out.diverged for out in expected]
    # Some diverge, and one of them has a transition behind it.
    @test any(diverged[1:n-1])
    method = transition_method(:stream)
    state = reactive_nuts_state(method; options..., chain_key=KEY)
    for t in 1:n
        run!(state, method)
        @test isequal(results(state, keys(expected[t])), expected[t]) && read!(state, :transition) === t + 1
    end
    whole = segment(segment_method(nuts_randomness(:stream)),
        (; options..., adapting(Float64, false)..., n_transitions=n, chain_key=KEY))
    @test whole.divergences == diverged && whole.first_transition === n + 1
    @test whole.positions == reduce(hcat, [out.position for out in expected])
    kernel = nuts_advance_kernel(; value_and_gradient=TARGET, randomness=nuts_randomness(:stream), options...,
        chain_key=KEY)
    values = (; options..., tree=nuts_advance_state(options.position, DEPTH), chain_key=Int64(KEY), transition=1)
    # `stepped` holds the count at every step.
    done = stepped(now -> invoke_kernel(kernel, map(name -> now[name], kernel.have)...), values, n)
    @test [out.diverged for out in done] == diverged
    @test all(((out, want),) -> isequal(out.position, want.position), zip(done, expected))
end

@testset "the program checks the first and next numbers, interpreted and compiled" begin
    # The prototypes refuse it by name. A program that is prepared already takes
    # its numbers from the caller as they are.
    options, randomness = start(Float64, :diagonal), nuts_randomness(:stream)
    single, whole = transition_method(:stream), segment_method(randomness)
    step = nuts_advance_method(; value_and_gradient=TARGET, randomness)
    for (method, inputs, outputs, values, number) in (
            (single, nuts_inputs, nuts_outputs,
                reactive_nuts_prototypes(single; entry(Float64, :diagonal)..., options.logdensity, options.gradient,
                    chain_key=KEY), :transition),
            (whole, nuts_segment_inputs, nuts_segment_outputs,
                nuts_segment_prototypes(whole; options..., adapting(Float64)..., n_transitions=2, chain_key=KEY),
                :first_transition),
            (step, nuts_advance_inputs, nuts_advance_outputs,
                nuts_advance_prototypes(step; options..., chain_key=KEY), :transition))
        program = resolve_method(method; valid=inputs(method), outputs=outputs(method))
        given(n) = map(name -> name === number ? n : values[name], program.inputs)
        into, prepared = map(name -> destination(values[name]), program.outputs), prepare_julia(program, values)
        for call in (n -> run_resolved(program, given(n)...), n -> transition!(prepared, into, nothing; inputs=given(n)))
            for n in (0, -3)
                @test_throws "counts a chain's transitions from 1" call(n)
            end
            # Also for one leapfrog step, which can leave the number as it is: the check comes before the work.
            @test_throws "Leave room for the next number" call(typemax(Int))
            # The same call runs with a number that a chain has.
            @test call(1) isa Tuple
        end
    end
end

@testset "the draws of a segment and of the one-step entry are named in one way" begin
    options, stream = start(Float64, :diagonal), nuts_randomness(:stream)
    variates = columns(Float64, KEY, 1:2)
    run = (; options..., adapting(Float64)..., n_transitions=2)
    segments = (tape=segment_method(nothing), stream=segment_method(stream))
    steps = map(randomness -> nuts_advance_method(; value_and_gradient=TARGET, randomness),
        (tape=nothing, stream=stream))
    for (forms, prototypes, values, number) in ((segments, nuts_segment_prototypes, run, :first_transition),
            (steps, nuts_advance_prototypes, options, :transition))
        named(number_given) = NamedTuple{(number,)}((number_given,))
        @test_throws "it takes no `variates`" prototypes(forms.stream; values..., variates)
        @test_throws "it takes no `variates`" prototypes(forms.stream; values..., variates, chain_key=KEY)
        @test_throws "give the chain's key" prototypes(forms.stream; values...)
        @test_throws "takes an integer for `chain_key`" prototypes(forms.stream; values..., chain_key="17")
        @test_throws "`$number` counts a chain's transitions from 1" prototypes(forms.stream; values..., chain_key=KEY,
            named(0)...)
        @test_throws "takes the caller's `variates`" prototypes(forms.tape; values..., variates, chain_key=KEY)
        @test_throws "takes the caller's `variates`" prototypes(forms.tape; values..., variates, named(1)...)
        @test_throws UndefKeywordError prototypes(forms.tape; values...)
    end
    # A mode that reads one transition's key is none of a segment's or a step's.
    for mode in (:native, :injected, :injected_graph)
        @test_throws "`randomness=nuts_randomness(:stream)`" segment_method(nuts_randomness(mode))
        @test_throws "`randomness=nuts_randomness(:stream)`" nuts_advance_method(; value_and_gradient=TARGET,
            randomness=nuts_randomness(mode))
    end
end

# The driver of a segment as one text, with the tapes read where a segment
# calls what names its draws. A segment with tapes is held to the method and the
# program of this text. `generated/samplers` holds those of the one-step entry.
@kernel segment_with_tapes(point, variates, step_size, adaptation, n_transitions) = begin
    segment!() = begin
        for transition in 1:n_transitions
            key = segment_key(variates, transition)
            step!()
            positions[:, transition] = point.position
            gradients[:, transition] = point.gradient
            logdensities[transition] = point.logdensity
            acceptance_rates[transition] = acceptance_rate
            depths[transition] = depth
            gradient_counts[transition] = n_states
            divergences[transition] = diverged
            step_size, adaptation = adapt_step_size(adaptation, step_size, acceptance_rate,
                transition, n_transitions)
        end
    end
end
@testset "a segment with tapes keeps its program, $rule, $metric" for metric in (:diagonal, :lowrank),
        rule in (:dynamichmc, :blackjax)
    function entries(example)
        d, n = example.dimension, example.transitions
        (; adaptation=nothing, n_transitions=n, positions=zeros(d, n), gradients=zeros(d, n), logdensities=zeros(n),
            acceptance_rates=zeros(n), depths=zeros(Int, n), gradient_counts=zeros(Int, n), divergences=zeros(Bool, n))
    end
    step_size_rule = dual_averaging_rule(Float64)
    alone = RKM._replay_method(Float64, rule, metric, TARGET, (segment_with_tapes,), :segment!,
        entries, (; adaptation=step_size_rule.types.adaptation); adapt_step_size=step_size_rule)
    program(m) = program_text(resolve_method(m; valid=nuts_segment_inputs(m), outputs=nuts_segment_outputs(m)))
    method = segment_method(nothing; rule, metric)
    @test nuts_segment_inputs(method) == nuts_segment_inputs(alone)
    @test method_text(method) == method_text(alone)
    @test program(method) == program(alone)
    # The texts of a segment that draws from a stream are others.
    @test method_text(segment_method(nuts_randomness(:stream); rule, metric)) != method_text(alone)
end

# An observer of a caller may name an input as a stream names its own.
@kernel numbered(transition) = begin
    observe_initial!() = begin
        seen = transition
    end
end
@testset "a method without a stream has no name of the stream's own" begin
    method = transition_method(:injected_graph; observers=(numbered,), inputs=(; transition=5))
    @test RKM._nuts_added(method.graph, nuts_inputs(method)) == (:transition,)
    values = reactive_nuts_prototypes(method; entry(Float64, :diagonal)..., key=injected(tapes(KEY, 1), DIAGONAL),
        inputs=(; transition=5))
    @test values.transition === 5
    # On a method with a stream the name is the method's.
    @test_throws ArgumentError transition_method(:stream; observers=(numbered,), inputs=(; transition=5))
end

# An observer of a caller with an array of its own: a table with a column for each coordinate and rows of its
# own. Its field has a number for each row, the table times the position at which the transition began.
@kernel scores_start(table) = begin
    observe_initial!(; z) = begin
        scores = table * z.position
    end
end

@testset "with a stream an observer's field has the size of the array that the caller gives" begin
    # A builder asks the shapes at two examples, of 5 and of 18 coordinates, and the example of the table has 4
    # rows. The chain here has 3 coordinates and its table 6 rows, so the field has a size that no example had.
    # `axes` says that the table's columns follow the position. An observer draws nothing, so the chain is the
    # one without it.
    @test DIMENSION ∉ (RKM._NUTS_EXAMPLE.dimension, RKM._NUTS_SECOND.dimension)
    randomness, options, rows = nuts_randomness(:stream), start(Float64, :diagonal), 6
    more = (; observers=(scores_start,), inputs=(; table=zeros(4, 9)), axes=(; table=(:own, :dimension)))
    table = [i - j / 4 for i in 1:rows, j in 1:DIMENSION]
    @testset "a transition" begin
        plain, watched = transition_method(:stream), transition_method(:stream; more...)
        alone = reactive_nuts_state(plain; options..., chain_key=KEY)
        state = reactive_nuts_state(watched; options..., chain_key=KEY, inputs=(; table))
        began = copy(options.position)
        for _ in 1:3
            run!(alone, plain)
            run!(state, watched)
            # The field is that of the position at which this transition began.
            @test size(read!(state, :scores)) == (rows,) && read!(state, :scores) ≈ table * began
            @test isequal(results(state, nuts_outputs(plain)), results(alone, nuts_outputs(plain)))
            began = copy(read!(state, :position))
        end
    end
    @testset "a segment" begin
        # Two transitions, where the examples have 3 and 20. The second began where the first ended.
        n = 2
        call = (; options..., adapting(Float64, false)..., n_transitions=n, chain_key=KEY)
        plain, watched = segment_method(randomness), segment_method(randomness; more...)
        outputs = (nuts_segment_outputs(watched)..., :scores)
        program = resolve_method(watched; valid=nuts_segment_inputs(watched; outputs), outputs)
        whole = scheduled(program, nuts_segment_prototypes(watched; call..., inputs=(; table)))
        @test size(whole.scores) == (rows,) && whole.scores ≈ table * whole.positions[:, n - 1]
        @test isequal(whole[nuts_segment_outputs(plain)], segment(plain, call))
    end
    @testset "one leapfrog step" begin
        watched = nuts_advance_method(; value_and_gradient=TARGET, randomness, more...)
        outputs = (nuts_advance_outputs(watched)..., :scores)
        program = resolve_method(watched; valid=nuts_advance_inputs(watched; outputs), outputs)
        prototypes = nuts_advance_prototypes(watched; options..., chain_key=KEY, inputs=(; table))
        # The call that begins a transition gives the field.
        first_step = scheduled(program, prototypes)
        @test size(first_step.scores) == (rows,) && first_step.scores ≈ table * options.position
        # One leaf does not end this tree: the count stays, and the next call goes on with the same transition.
        @test first_step.transition === 1
        # The caller carries the field with the tree, and the call of the next leaf leaves it as it is. That call
        # is handed the array of the first one, so its field is held against the value of Julia and not against
        # that array, which a call that wrote into it would have changed too.
        carried = merge(prototypes, NamedTuple{filter(in(keys(prototypes)), outputs)}(first_step))
        @test scheduled(program, carried).scores ≈ table * options.position
    end
end

# ---- The step-size search -------------------------------------------------

search_method(randomness; more...) = nuts_step_size_search_method(; value_and_gradient=TARGET, randomness, more...)
search_start(::Type{T}, metric) where {T} = (s = start(T, metric); s[filter(∉((:step_size, :max_depth)), keys(s))])
# A search with the momentum that it began with, to which it returns the point.
searched(method, options; compiled=false) = scheduled(
    resolve_method(method; valid=nuts_step_size_search_inputs(method),
        outputs=(nuts_step_size_search_outputs(method)..., :momentum)),
    nuts_step_size_search_prototypes(method; options...); compiled)

@testset "a search from a stream begins with the momentum of number 0, $rule, $metric, $T" for (rule, metric, T) in
        ((:dynamichmc, :diagonal, Float64), (:dynamichmc, :lowrank, Float64), (:prewarmuphmc, :diagonal, Float64),
         (:prewarmuphmc, :lowrank, Float64), (:dynamichmc, :diagonal, Float32), (:dynamichmc, :lowrank, Float32),
         (:prewarmuphmc, :diagonal, Float32))
    options = search_start(T, metric)
    tape, stream = search_method.((nothing, nuts_randomness(:stream)); rule, metric, float_type=T)
    normals(t) = T.(tapes(KEY, t).normals)
    got = searched(stream, (; options..., chain_key=KEY))
    @test isequal(got, searched(tape, (; options..., normals=normals(0))))
    @test got.momentum == (metric === :lowrank ?
        normals(0) :
        momentum(normals(0), mass(:diagonal, T)))
    # The chain's first transition has other numbers.
    @test got.momentum != searched(tape, (; options..., normals=normals(1))).momentum
    if T === Float64
        @test isequal(searched(stream, (; options..., chain_key=KEY); compiled=true),
            searched(tape, (; options..., normals=normals(0)); compiled=true))
    end
    # The entry takes the chain's key where the other takes the numbers.
    inputs = nuts_step_size_search_inputs(stream)
    @test inputs == (:chain_key, nuts_step_size_search_inputs(tape)[2:end]...)
    kernel = nuts_step_size_search_kernel(stream; options..., chain_key=KEY)
    @test kernel.have == inputs
    values = nuts_step_size_search_prototypes(stream; options..., chain_key=KEY)
    entered(values) = invoke_kernel(kernel, map(name -> values[name], inputs)...)
    @test isequal(entered(values), got[nuts_step_size_search_outputs(stream)])
    @test_throws DimensionMismatch entered(merge(values, (; inverse_mass=values.inverse_mass[1:end-1])))
end

@testset "PreWarmupHMC stops halving at the bounds of $T" for T in (Float32, Float64)
    tape, stream = search_method.((nothing, nuts_randomness(:stream)); rule=:prewarmuphmc, float_type=T)
    # Raise only the cached starting log density. Every Gaussian trial fails,
    # even where the displacement is too small to change the position.
    start = (; search_start(T, :diagonal)..., logdensity=T(1000))
    from_key = (; start..., chain_key=KEY)
    normals = T.(tapes(KEY, 0).normals)
    inputs, outputs = nuts_step_size_search_inputs(stream), nuts_step_size_search_outputs(stream)
    kernel = nuts_step_size_search_kernel(stream; from_key...)
    given(; settings...) = nuts_step_size_search_prototypes(stream; from_key..., settings...)
    function halved(; settings...)
        values = given(; settings...)
        got = searched(stream, (; from_key..., settings...))
        @test isequal(got, searched(tape, (; start..., normals, settings...)))
        @test isequal(got[outputs], invoke_kernel(kernel, map(name -> values[name], inputs)...))
        got
    end
    bounds(v) = (v.min_step_size, v.step_size_floor)
    result = halved()
    if T === Float32
        @test bounds(given()) === (floatmin(T), floatmin(T))
        @test ldexp(0.1f0, -123) < floatmin(T) < ldexp(0.1f0, -122)
        @test result.crossed && result.search_iterations == 123 && result.step_size === floatmin(T)
        @test bounds(given(; min_step_size=0.03)) === (0.03f0, floatmin(T))
        @test bounds(given(; step_size_floor=0.05)) === (floatmin(T), 0.05f0)
        @test_throws "min_step_size" given(; min_step_size=1e-250)
        @test_throws "step_size_floor" given(; step_size_floor=1e-290)
        @test_throws "step_size_floor" given(; step_size_floor=1e100)
        @test_throws "min_step_size must be less than max_step_size" given(; min_step_size=1.0,
            max_step_size=nextfloat(1.0))
        @test_throws "acceptance_threshold" given(; acceptance_threshold=prevfloat(1.0))
        @test_throws "acceptance_threshold" given(; acceptance_threshold=1e-100)
        @test_throws "initial_step_size" given(; initial_step_size=1e-100)
        @test_throws "initial_step_size" given(; initial_step_size=1e100)
    else
        @test bounds(given()) === (1e-250, 1e-290)
        @test !result.crossed && result.search_iterations == 220 && result.step_size === ldexp(0.1, -220)
    end
    # The minimum ends the search. Only the floor raises the returned step.
    @test halved(; min_step_size=0.03).step_size === T(0.025)
    @test halved(; step_size_floor=0.05).step_size === T(0.05)
    both = halved(; min_step_size=0.03, step_size_floor=0.04)
    @test both.crossed && both.search_iterations == 2 && both.step_size === T(0.04)
end

@testset "a search takes a chain's key or its normal numbers" begin
    options, normals = search_start(Float64, :diagonal), tapes(KEY, 0).normals
    tape, stream = search_method.((nothing, nuts_randomness(:stream)))
    given(method; more...) = nuts_step_size_search_prototypes(method; options..., more...)
    @test_throws "it takes no `normals`" given(stream; normals)
    @test_throws "it takes no `normals`" given(stream; normals, chain_key=KEY)
    @test_throws "give the chain's key" given(stream)
    @test_throws "takes an integer for `chain_key`" given(stream; chain_key=1.5)
    @test_throws "takes the caller's `normals`" given(tape; normals, chain_key=KEY)
    @test_throws UndefKeywordError given(tape)
    # A search has a place of its own in the chain, and no number to give.
    @test_throws "takes no setting transition" given(stream; chain_key=KEY, transition=1)
    for mode in (:native, :injected, :injected_graph)
        @test_throws "`randomness=nuts_randomness(:stream)`" search_method(nuts_randomness(mode))
    end
end

# The search as one text, with the caller's numbers mapped where a search calls
# what gives it its momentum. A search with `normals` is held to its program.
@kernel search_with_normals(point, left, normals, inverse_mass, settings, initial_step_size,
        log_threshold, max_iterations) = begin
    search!() = begin
        point.momentum = metric_momentum(inverse_mass, normals)
        step_size, doubled, crossed, search_iterations = _cross_threshold!(point, left;
            step_size=initial_step_size, log_threshold, max_iterations)
        adaptation = start_step_size(step_size, settings)
    end
end
@testset "a search with normal numbers keeps its program, $metric" for metric in (:diagonal, :lowrank)
    q, k = zeros(RKM._NUTS_EXAMPLE.dimension), RKM._nuts_kernels(Float64, metric, :dynamichmc)
    start_step_size = dual_averaging_start(Float64)
    source = RKM._phase_source(Float64, metric; inputs=(; normals=q, settings=nothing, initial_step_size=1.0,
            log_threshold=1.0, max_iterations=0, left_position=q, left_momentum=q, left_logdensity=0.0,
            left_gradient=q), hints=(; acceptance_ratio=0.0, adaptation=nothing))
    source.types[:settings], source.types[:adaptation] = start_step_size.types.settings, Any
    alone = RKM.kernel_method(source, (search_with_normals,), :search!;
        bindings=(; target=TARGET, kinetic_velocity=k.velocity, start_step_size,
            metric_momentum=k.momentum, RKM._factor_bindings(Float64, metric)...), phases=(; z=RKM._nuts_phase(metric)),
        groups=(; point=RKM._search_point(metric), left=RKM._SEARCH_START, RKM._metric_groups(metric)...))
    program(m) = program_text(resolve_method(m; valid=nuts_step_size_search_inputs(m),
        outputs=nuts_step_size_search_outputs(m)))
    # A name of the shared search carries the number of its call, which the call of `draw_momentum!` moves.
    unnumbered(text) = replace(text, r"(?<=!_)\d+(?=_)" => "")
    method = search_method(nothing; metric)
    @test unnumbered(method_text(method)) == unnumbered(method_text(alone))
    @test unnumbered(program(method)) == unnumbered(program(alone))
end

# ---- The emitted entries -------------------------------------------------

@testset "the portable entry of one transition, $rule, $metric, $T" for (rule, metric, T) in cases(:diagonal, :dense)
    options = entry(T, metric)
    tape, stream = transition_method.((:injected_graph, :stream); rule, metric, float_type=T)
    expected = played(tape, options, 3)
    now = (; options..., expected[2].position, expected[2].logdensity, expected[2].gradient)
    kernel = nuts_transition_kernel(stream; now..., chain_key=KEY)
    @test kernel.have == (:chain_key, :transition, :position, :logdensity, :gradient, :step_size, :inverse_mass,
        :control, :max_depth, :divergence_threshold)
    @test nuts_transition_kernel(stream; cached=false, options..., chain_key=KEY).have ==
        filter(name -> name ∉ (:logdensity, :gradient), kernel.have)
    given = (; now..., divergence_threshold=T(1000), chain_key=Int64(KEY), transition=3)
    entered(values) = invoke_kernel(kernel, map(name -> values[name], kernel.have)...)
    out = entered(given)
    @test keys(out) == nuts_outputs(stream)
    @test isequal(out[nuts_outputs(tape)], expected[3]) && out.transition === 4
    @test_throws "counts a chain's transitions from 1" entered(merge(given, (; transition=0)))
    @test_throws DimensionMismatch entered(merge(given, (; gradient=now.gradient[1:end-1])))
end

@testset "a portable entry draws from a stream or reads tapes" begin
    # The default mode calls Julia's own generator, which no other target has.
    @test_throws "nuts_randomness(:stream)" nuts_transition_kernel(transition_method(:native);
        entry(Float64, :diagonal)..., key=UInt64(1))
end

@testset "the module of one transition names the chain and imports nothing of the package" begin
    stream, tape = jax_nuts_source.(jax_method.(nuts_randomness.((:stream, :injected))))
    @test occursin("\nDRAWS_FROM_STREAM = True\n", stream) && !occursin("DRAWS_FROM_STREAM", tape)
    @test occursin("\ndef pack_inputs(chain_key, transition, position,", stream)
    @test occursin("\ndef pack_inputs(key, position,", tape)
    @test !occursin("rkm_", stream)
end

# What both entries return of a transition.
const COMPARED = (:position, :logdensity, :gradient, :depth, :n_states, :diverged, :acceptance_rate)

# The module of one transition, and a chain from its first transition on.
function write_transitions(directory, name, metric, ::Type{T}, n) where {T}
    options = entry(T, metric)
    method = jax_method(nuts_randomness(:stream), T; metric)
    write(joinpath(directory, "$name.py"), jax_nuts_source(method))
    write(joinpath(directory, "$(name)_checked.py"), jax_nuts_source(method; runtime_checks=:checkify))
    logdensity, gradient = gaussian(options.position, options.control)
    expected = played(transition_method(:injected_graph; metric, float_type=T), options, n)
    first_state = (; options.position, logdensity, gradient, options.step_size, options.inverse_mass, options.control)
    Dict("name" => name, "chain_key" => KEY, "max_depth" => DEPTH, "start" => by_name(first_state),
        "expected" => [by_name(out[COMPARED]) for out in expected])
end

# One leapfrog step of a caller that maps over chains. `draws` is a chain's key
# or its tapes: the two entries take the same arguments in the same order.
module Caller
using ReactiveKernelMethods: @kernel
@kernel chain(position0) = begin
    position = position0
end
@kernel step!(s; tree, draws, number, logdensity, gradient, step_size, inverse_mass, control, max_depth,
        divergence_threshold) = begin
    result = advance(tree, draws, number, s.position, logdensity, gradient, step_size, inverse_mass, control,
        max_depth, divergence_threshold)
    s.position = result[2]
    return result
end
# A segment of transitions, whose arguments are those of `nuts_segment_kernel` in its order.
@kernel play!(s; chain_key, number, logdensity, gradient, step_size, inverse_mass, adaptation, control, n_transitions,
        max_depth, divergence_threshold) = begin
    result = segment(chain_key, number, s.position, logdensity, gradient, step_size, inverse_mass, adaptation,
        control, n_transitions, max_depth, divergence_threshold)
    s.position = result[8]
    return result
end
end
# That caller around the one-step entry `kernel`, from an example of its inputs, and the names of what the entry gives.
function caller_step(kernel, example)
    result = invoke_kernel(kernel, example.tree, example.draws, example.number, example.position0,
        map(field -> example[field], kernel.have[5:end])...)
    compile_state_transition(Caller.chain, Caller.step!, example; bindings=(; advance=kernel), hints=(; result),
        outputs=(:result,)), keys(result)
end

# The one-step entry for a batch of chains, each with a key of its own and at
# a transition of its own. The same chains read their variates in a second
# module, whose time Python reports beside the first one's.
function write_batch(directory, n)
    options, chains = start(Float64, :diagonal), [(KEY + lane, 1 + 2lane) for lane in 0:3]
    same = (; tree=nuts_advance_state(options.position, DEPTH), options.logdensity, options.gradient,
        options.step_size, options.inverse_mass, options.control, options.max_depth, divergence_threshold=1000.0)
    function emitted(name, kernel, lanes)
        example = (; position0=options.position, first(lanes)..., same...)
        step, fields = caller_step(kernel, example)
        # A check that fails is one of its chain alone, as the README has it for a map over chains.
        # The other two modes are for the count of a compiled step's calls of the host.
        for (suffix, runtime_checks) in (("", :checkify), ("_raising", :raise), ("_on_request", :debug_check))
            write(joinpath(directory, "$name$suffix.py"), jax_source(step; data=(:max_depth,), runtime_checks))
        end
        Dict("name" => name, "fields" => collect(String.(fields)),
            "lanes" => [by_name(merge(example, lane)) for lane in lanes])
    end
    kernel(; draws...) = nuts_advance_kernel(; value_and_gradient=TARGET, options..., draws...)
    stream = [(; draws=root, number) for (root, number) in chains]
    tape = [(; draws=columns(Float64, root, number:number+n-1), number=1) for (root, number) in chains]
    expected = map(chains) do (root, number)
        done = played(transition_method(:injected_graph), entry(Float64, :diagonal), n;
            variates=t -> tapes(root, number + t - 1))
        [by_name(out[COMPARED]) for out in done]
    end
    Dict("max_depth" => DEPTH, "first" => last.(chains), "expected" => expected,
        "stream" => emitted("step_stream", kernel(; randomness=nuts_randomness(:stream), chain_key=KEY), stream),
        "tapes" => emitted("step_tapes", kernel(; variates=first(tape).draws), tape))
end

# Two segments of `n` transitions in a caller's method. The second goes on from
# what the first returned, its step size and the state of its rule included.
function write_segment(directory, n)
    options = (; start(Float64, :diagonal)..., adapting(Float64)..., n_transitions=n)
    kernel = nuts_segment_kernel(segment_method(nuts_randomness(:stream)); options..., chain_key=KEY)
    example = (; position0=options.position, chain_key=Int64(KEY), number=1,
        options[filter(!=(:position), keys(options))]..., divergence_threshold=1000.0)
    result = invoke_kernel(kernel, example.chain_key, example.number, example.position0,
        map(field -> example[field], kernel.have[4:end])...)
    step = compile_state_transition(Caller.chain, Caller.play!, example; bindings=(; segment=kernel),
        hints=(; result), outputs=(:result,))
    write(joinpath(directory, "segment.py"), jax_source(step; data=(:n_transitions, :max_depth)))
    tape, now, expected = segment_method(nothing), options, []
    for numbers in (1:n, n+1:2n)
        out = segment(tape, (; now..., variates=columns(Float64, KEY, numbers)))
        push!(expected, by_name(out))
        now = (; now..., out[CONTINUED]...)
    end
    Dict("name" => "segment", "fields" => collect(String.(keys(result))), "inputs" => by_name(example),
        "expected" => expected)
end

# The search, as the module of a scheduled program. Its state for the step-size
# rule is a record, which the segment's case holds, so it is left out here.
function write_search(directory)
    method = nuts_step_size_search_method(; value_and_gradient=typed_target(Float64),
        randomness=nuts_randomness(:stream))
    names = (:step_size, :crossed, :search_iterations, :momentum)
    program = resolve_method(method; valid=nuts_step_size_search_inputs(method), outputs=names)
    prototypes = nuts_step_size_search_prototypes(method; search_start(Float64, :diagonal)..., chain_key=KEY)
    write(joinpath(directory, "search.py"), jax_source(program; prototypes))
    tape = searched(search_method(nothing), (; search_start(Float64, :diagonal)..., tapes(KEY, 0).normals))
    Dict("name" => "search", "expected" => by_name(tape[names]),
        "inputs" => by_name(NamedTuple{program.inputs}(map(name -> prototypes[name], program.inputs))))
end

@testset "the entries of a stream emit to JAX, $T" for T in (Float32, Float64)
    options, randomness = start(T, :diagonal), nuts_randomness(:stream)
    single = jax_method(randomness, T)
    search = nuts_step_size_search_method(; value_and_gradient=typed_target(T), float_type=T, randomness)
    for (method, inputs, outputs, prototypes) in (
            (single, nuts_inputs, nuts_outputs(single),
                reactive_nuts_prototypes(single; options..., chain_key=KEY)),
            (search, nuts_step_size_search_inputs, (:step_size, :momentum),
                nuts_step_size_search_prototypes(search; search_start(T, :diagonal)..., chain_key=KEY)))
        program = resolve_method(method; valid=inputs(method), outputs)
        text = jax_source(program; prototypes, float_type=T)
        @test occursin("def transition(", text)
        # The number is checked once per call, and the search has none: by default each check is a call of the host.
        @test count("counts a chain's transitions from 1", text) == (method === single)
    end
    if T === Float32
        @test occursin("def pack_inputs(chain_key,", jax_nuts_source(single))
        # The one-step entry as a kernel that a method of the caller's calls.
        kernel = nuts_advance_kernel(; value_and_gradient=TARGET, float_type=T, randomness, options...,
            chain_key=KEY)
        called, _ = caller_step(kernel, (; position0=options.position, draws=Int64(KEY), number=1,
            tree=nuts_advance_state(options.position, DEPTH), options.logdensity, options.gradient,
            options.step_size, options.inverse_mass, options.control, options.max_depth,
            divergence_threshold=T(1000)))
        text = jax_source(called; data=(:max_depth,), float_type=T)
        @test occursin("def transition(", text) && count("counts a chain's transitions from 1", text) == 1
    end
end

@testset "the entries in JAX" begin
    if haskey(ENV, "RK_JAX_PYTHON")
        mktempdir() do directory
            cases = Dict("transitions" => [write_transitions(directory, String(metric), metric, Float64, 4)
                    for metric in (:diagonal, :dense)],
                "segment" => write_segment(directory, 4), "batch" => write_batch(directory, 4),
                "search" => write_search(directory))
            write(joinpath(directory, "cases.json"), JSON.json(cases))
            environment = merge(ENV, Dict("JAX_PLATFORMS" => "cpu",
                "PYTHONPATH" => joinpath(pkgdir(ReactiveKernelMethods), "python")))
            write_float32_cases(directory)
            for name in ("nuts_stream.py", "nuts_stream_float32.py")
                script = joinpath(@__DIR__, name)
                @test success(pipeline(setenv(`$(ENV["RK_JAX_PYTHON"]) $script $directory`, environment); stdout, stderr))
            end
        end
    else
        @test_skip "set RK_JAX_PYTHON to run the entries that draw from a stream in JAX"
    end
end

end
