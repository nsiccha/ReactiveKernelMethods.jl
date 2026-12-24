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
const RULES = (:dynamichmc, :stan, :blackjax)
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

@testset "transitions from a stream are those of the table's variates, $rule, $metric, $T" for rule in RULES,
        metric in (:diagonal, :dense), T in (Float32, Float64)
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
    values = reactive_nuts_prototypes(stream; options..., from.position, from.logdensity, from.gradient,
        chain_key=KEY, transition=3)
    program = resolve_method(stream; valid=nuts_inputs(stream), outputs=nuts_outputs(stream))
    @test issubset((:chain_key, :transition), program.inputs) && :key ∉ program.inputs
    third = NamedTuple{program.outputs}(transition!(prepare_julia(program, values),
        map(name -> destination(values[name]), program.outputs), nothing;
        inputs=map(name -> values[name], program.inputs)))
    @test isequal(NamedTuple{nuts_outputs(tape)}(third), expected[3])
    @test third.transition === 4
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
