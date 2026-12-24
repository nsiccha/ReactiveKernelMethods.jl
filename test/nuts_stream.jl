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
using Test, LinearAlgebra, ReactiveKernelMethods
using ReactiveKernels: @kernel, random_fold, random_uniform, random_bool, random_normals, rk_cholesky_lower
import ReactiveKernelMethods as RKM

include("portable_gaussian.jl")

const DIMENSION, DEPTH, KEY = 3, 4, 17
# Every rule with every metric of an entry, and `Float32` under one rule: the
# number type changes how a draw is rounded and no text of a rule.
cases(metrics...) = [(rule, metric, T) for T in (Float64, Float32) for metric in metrics
    for rule in (:dynamichmc, :stan, :blackjax) if T === Float64 || rule === :dynamichmc]
const DIAGONAL = [0.5, 1.0, 1.5]
const DENSE = [1.5 0.3 0.0; 0.3 1.0 -0.2; 0.0 -0.2 0.8]
# Orthonormal directions and a variance along each.
const DIRECTIONS, VARIANCES = [0.6 0.0; 0.8 0.0; 0.0 1.0], [1.6, 0.7]
const CONTROL, START = [0.5, 1.0, 1.5], [0.2, -0.5, 0.7]
mass(metric, ::Type{T}=Float64) where {T} = T.(metric === :dense ? DENSE : DIAGONAL)

# The variates of transition `t` of the chain `root`, read off the table. A tape
# holds the uniform of leaf l of doubling s at 2^s + l. Leaf 0 needs none, and
# its place holds a number that no draw gives it.
function tapes(root, t; depth=DEPTH)
    key = random_fold(root, t)
    doubling(purpose, s) = random_fold(random_fold(key, purpose), s)
    leaves = fill(0.5, (1 << depth) - 1)
    for s in 0:depth-1, l in 1:(1 << s) - 1
        leaves[(1 << s) + l] = random_uniform(doubling(2, s), l)
    end
    (; normals=random_normals(random_fold(key, 0), 0, DIMENSION),
        directions=[random_bool(random_fold(key, 1), s) for s in 0:depth-1], leaves,
        doublings=[random_uniform(doubling(3, s), 0) for s in 0:depth-1])
end
# The momentum of standard normal numbers of the chain's type, for each metric.
momentum(z, M::AbstractVector) = z ./ sqrt.(M)
momentum(z, M::AbstractMatrix) = oftype.(z, transpose(rk_cholesky_lower(M)) \ z)
injected(v, M) = (momentum(eltype(M).(v.normals), M), v.directions, v.leaves, v.doublings)

destination(x::AbstractArray) = similar(x)
destination(_) = nothing

entry(::Type{T}, metric) where {T} = (; position=T.(START), control=T.(CONTROL), step_size=T(0.35),
    inverse_mass=mass(metric, T), max_depth=DEPTH)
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
        expected = metric === :lowrank ? RKM._lowrank_momentum(M..., z) : momentum(z, M)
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
    n, options = 4, entry(T, metric)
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
    method, options, n = transition_method(:injected_graph), entry(Float64, :diagonal), 8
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
function start(::Type{T}, metric) where {T}
    logdensity, gradient = gaussian(T.(START), T.(CONTROL))
    directions = metric === :lowrank ? (; metric_directions=T.(DIRECTIONS), metric_variances=T.(VARIANCES)) : (;)
    (; entry(T, :diagonal)..., directions..., logdensity, gradient)
end
adapting(::Type{T}, on=true) where {T} = (; adaptation=(; dual_averaging_state(T(0.35))..., adapting=on))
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
    names, n = nuts_segment_outputs(tape), 8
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
    while length(done) < n
        out = step(now)
        # The count stays while a tree grows and moves on by one with it.
        @test out.transition === now.transition + (out.done ? 1 : 0)
        out.done && push!(done, out)
        now = merge(now, out)
    end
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
    @test_throws "must be positive" entered(merge(values, (; transition=0)))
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

@testset "the draws of a segment and of the one-step entry are named in one way" begin
    options, stream = start(Float64, :diagonal), nuts_randomness(:stream)
    variates = columns(Float64, KEY, 1:2)
    run = (; options..., adapting(Float64)..., n_transitions=2)
    segments = (tape=segment_method(nothing), stream=segment_method(stream))
    steps = map(randomness -> nuts_advance_method(; value_and_gradient=TARGET, randomness), (tape=nothing, stream=stream))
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

end
