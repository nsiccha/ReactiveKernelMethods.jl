# Inputs shared by the stream tests. To prepare just the Float32 comparison
# for another device, include this file and call write_float32_cases(directory).
using Test, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
# `leapfrog!` for the search that is written out below.
using ReactiveKernelMethods: @kernel, leapfrog!
using ReactiveKernels: random_fold, random_uniform, random_bool, random_normals, rk_cholesky_lower
import ReactiveKernelMethods as RKM
import JSON

include("portable_gaussian.jl")

const DIMENSION, DEPTH, KEY = 3, 4, 17
# The transitions that a comparison plays. A draw that decides nothing in them is not held by it, so the
# set that shows what each kind of draw decides plays the same ones.
const PLAYED = 8
# For the Julia replay tests. The JAX comparison below takes all three rules
# in Float32, too.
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
destination(x::Union{Tuple,NamedTuple}) = map(destination, x)
destination(_) = nothing

entry(::Type{T}, metric) where {T} = (; position=T.(START), control=T.(CONTROL), step_size=T(0.35),
    inverse_mass=mass(metric, T), max_depth=DEPTH)
function start(::Type{T}, metric) where {T}
    logdensity, gradient = gaussian(T.(START), T.(CONTROL))
    directions = metric === :lowrank ? (; metric_directions=T.(DIRECTIONS), metric_variances=T.(VARIANCES)) : (;)
    (; entry(T, :diagonal)..., directions..., logdensity, gradient)
end
adapting(::Type{T}, on=true) where {T} = (; adaptation=(; dual_averaging_state(T(0.35))..., adapting=on))
# Emission to JAX needs the types of the target's arguments.
typed_target(::Type{T}) where {T} = PureKernel(portable_gaussian; have=(:position, :control),
    want=(:logdensity, :gradient), types=(; position=Vector{T}, control=Vector{T}))
jax_method(randomness, ::Type{T}=Float64; more...) where {T} = reactive_nuts_method(;
    value_and_gradient=typed_target(T), float_type=T, randomness, more...)

# A value for Python: its type, its size and its numbers by row. JSON has no
# number for an infinite one.
stored(x::Tuple) = Dict{String,Any}("tuple" => [stored(v) for v in x])
stored(x::NamedTuple) = merge!(stored(values(x)), Dict("fields" => collect(String.(keys(x)))))
stored(x::AbstractArray) = Dict("dtype" => string(eltype(x)), "shape" => collect(size(x)),
    "values" => written.(vec(permutedims(x, ndims(x):-1:1))))
stored(x::Number) = Dict("dtype" => string(typeof(x)), "values" => written(x))
written(x::AbstractFloat) = isfinite(x) ? x : string(x)
written(x) = x
by_name(x::NamedTuple) = Dict(String(name) => stored(value) for (name, value) in pairs(x))

# Four chains per rule and metric. The last starts at a key that has already
# been folded, and takes long steps so that proposals are rejected. The third
# has nonzero bits in both words. Nothing folds the transition key for JAX.
const CHAINS32 = ((KEY, 0.35f0), (Int(typemax(Int32)), 0.7f0),
    (Int(0x1234567834567890), 1.15f0), (random_fold(KEY, 91), 8f0))
const STEPS32 = 12

# Use the actual kernels of the stream to see even the random choices that
# leave no trace in the result. A comparison with u and with nextfloat(u)
# fixes every bit of a Float32 uniform, since the decision is a strict <.
function write_choices(directory)
    draws = RKM._nuts_draws(nuts_randomness(:stream), Float32, :diagonal)
    write(joinpath(directory, "choices.py"), jax_kernels((; draws.transition_key, draws.doubling,
        draws.choose_leaf, draws.choose_doubling); float_type=Float32))
    words(x) = [Int(unsigned(x) >> 32), Int(x % UInt32)]
    unit(x) = Float32(x, RoundToZero)
    rows = []
    for (lane, (seed, _)) in enumerate(CHAINS32), t in 1:STEPS32
        key = random_fold(seed, t)
        tape = tapes(seed, t)
        for depth in 0:DEPTH-1
            subtree = random_fold(random_fold(key, 2), depth)
            choice = random_fold(random_fold(key, 3), depth)
            # At depth zero there is no leaf choice. Check its unused counter too.
            for leaf in 0:(1 << depth) - 1
                push!(rows, (; lane=lane - 1, t, depth, leaf, key=words(key), subtree=words(subtree),
                    choice=words(choice), forward=tape.directions[depth+1],
                    u=unit(random_uniform(subtree, leaf)), v=unit(tape.doublings[depth+1])))
            end
        end
    end
    rows
end

# Reuse one compiled Julia program per rule and metric. Both callers continue
# from their own retained point, density, gradient and transition number.
function compiled_step(program, example)
    prepared = prepare_julia(program, example)
    function step(values)
        given = map(name -> values[name], program.inputs)
        into = map(name -> destination(values[name]), program.outputs)
        NamedTuple{program.outputs}(transition!(prepared, into, nothing; inputs=given))
    end
    step
end

function write_chains(directory, rule, metric)
    name = "single_$(rule)_$metric"
    method = jax_method(nuts_randomness(:stream), Float32; rule, metric)
    program = resolve_method(method; valid=nuts_inputs(method), outputs=nuts_outputs(method))
    write(joinpath(directory, "$name.py"), jax_nuts_source(method))
    inputs = (; start(Float32, metric)..., inverse_mass=mass(metric, Float32))
    step = compiled_step(program, reactive_nuts_prototypes(method; inputs..., chain_key=KEY))
    # Unit mass uses the same vector entry as a diagonal metric.
    metrics = metric === :diagonal ? (:unit, :diagonal) : (:dense,)
    map(metrics) do kind
        M = kind === :unit ? ones(Float32, DIMENSION) : inputs.inverse_mass
        chains = map(CHAINS32) do (seed, dt)
            initial = (; inputs..., inverse_mass=M, step_size=dt)
            values = reactive_nuts_prototypes(method; initial..., chain_key=seed)
            expected = map(1:STEPS32) do t
                out = step(values)
                values = merge(values, out[(:position, :logdensity, :gradient, :transition)])
                by_name(out[(:position, :logdensity, :gradient, :momentum0, :n_states, :depth,
                    :num_doublings, :diverged, :turning, :acceptance_rate, :transition)])
            end
            (; start=by_name(initial), expected)
        end
        (; name, metric=kind, chains)
    end
end

# Low rank reaches JAX through the portable segment entry. As in the
# diagonal segment test, the caller keeps the final position for its next call.
module LowRankCaller
using ReactiveKernelMethods: @kernel
@kernel chain(position0) = begin
    position = position0
end
@kernel play!(s; chain_key, first_transition, logdensity, gradient, step_size, inverse_mass,
        metric_directions, metric_variances, adaptation, control, n_transitions, max_depth,
        divergence_threshold) = begin
    result = segment(chain_key, first_transition, s.position, logdensity, gradient, step_size,
        inverse_mass, metric_directions, metric_variances, adaptation, control, n_transitions,
        max_depth, divergence_threshold)
    s.position = result[8]
    return result
end
end

function write_lowrank(directory, rule)
    name = "single_$(rule)_lowrank"
    method = nuts_segment_method(; rule, metric=:lowrank, value_and_gradient=typed_target(Float32),
        float_type=Float32, randomness=nuts_randomness(:stream))
    program = resolve_method(method; valid=nuts_segment_inputs(method), outputs=nuts_segment_outputs(method))
    inputs = (; start(Float32, :lowrank)..., adapting(Float32, false)..., n_transitions=STEPS32)
    prototypes = nuts_segment_prototypes(method; inputs..., chain_key=KEY)
    kernel = nuts_segment_kernel(method; inputs..., chain_key=KEY)
    function caller(values)
        names = filter(!=(:position), kernel.have)
        (; position0=values.position, NamedTuple{names}(map(field -> values[field], names))...)
    end
    result = invoke_kernel(kernel, map(field -> prototypes[field], kernel.have)...)
    bound = compile_state_transition(LowRankCaller.chain, LowRankCaller.play!, caller(prototypes);
        bindings=(; segment=kernel), hints=(; result), outputs=(:result,))
    write(joinpath(directory, "$name.py"), jax_source(bound; data=(:n_transitions, :max_depth), float_type=Float32))
    step = compiled_step(program, prototypes)
    chains = map(CHAINS32) do (seed, dt)
        values = nuts_segment_prototypes(method; inputs..., step_size=dt, chain_key=seed)
        initial = by_name(caller(values))
        out = step(values)
        (; start=initial, expected=by_name(out))
    end
    (; name, metric=:lowrank, chains)
end

function write_float32_cases(directory)
    cases = []
    for rule in (:dynamichmc, :stan, :blackjax)
        for metric in (:diagonal, :dense)
            append!(cases, write_chains(directory, rule, metric))
        end
        push!(cases, write_lowrank(directory, rule))
    end
    write(joinpath(directory, "float32.json"), JSON.json((; cases, seeds=first.(CHAINS32),
        steps=STEPS32, depth=DEPTH, choices=write_choices(directory))))
end
