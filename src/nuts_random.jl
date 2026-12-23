import Random

# A native key names a single transition. SplitMix64 splits it into stable
# counters so a skipped leaf choice cannot perturb another doubling.
function _nuts_mix(x::UInt64)
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    z ⊻ (z >> 31)
end

struct _NUTSMomentum{M}
    rng::Random.Xoshiro
    factor::M
end
function _nuts_prepare_momentum(key, position, inverse_mass)
    factor = inverse_mass isa AbstractVector ? nothing : similar(inverse_mass)
    _NUTSMomentum(Random.Xoshiro(1, 2, 3, 4), factor)
end
function (draw::_NUTSMomentum)(out, key::UInt64, position, inverse_mass)
    momentum = first(out)
    # Seed from four mixed words. Xoshiro's integer-seed convenience API
    # materializes a SHA digest and allocates even with an existing RNG.
    seed = _nuts_mix(key)
    copy!(draw.rng, Random.Xoshiro(ntuple(i -> _nuts_mix(seed + UInt64(i)), 4)...))
    Random.randn!(draw.rng, momentum)
    if inverse_mass isa AbstractVector
        momentum ./= sqrt.(inverse_mass)
    else
        copyto!(draw.factor, inverse_mass)
        factor = LinearAlgebra.cholesky!(LinearAlgebra.Symmetric(draw.factor))
        LinearAlgebra.ldiv!(factor.U, momentum)
    end
    momentum, _nuts_mix(key + 1)
end
function _nuts_momentum(key::UInt64, position, inverse_mass)
    draw = _nuts_prepare_momentum(key, position, inverse_mass)
    draw((similar(position), nothing), key, position, inverse_mass)
end

function _nuts_doubling(tree_key::UInt64, depth)
    k = tree_key + 3 * UInt64(depth)
    isodd(_nuts_mix(k)), _nuts_mix(k + 1), _nuts_mix(k + 2)
end
_nuts_uniform(k) = Float64(_nuts_mix(k) >> 11) * 0x1.0p-53
_nuts_leaf(key::UInt64, leaf, probability) = _nuts_uniform(key + UInt64(leaf)) < probability
_nuts_choice(key::UInt64, probability) = _nuts_uniform(key) < probability

_nuts_injected_momentum(key, position, inverse_mass) = (key[1], key)
function _nuts_injected_doubling(key, depth)
    key[2][depth + 1], (key[3], 1 << depth), key[4][depth + 1]
end
_nuts_injected_leaf(key, leaf, probability) = key[1][key[2] + leaf] < probability
_nuts_injected_choice(uniform, probability) = uniform < probability

# The injected contract as RK graphs. Each reads the supplied variates exactly
# as its native counterpart above; nothing is drawn.
@kernel _nuts_graph_momentum(key, position, inverse_mass) = begin
    momentum = key[1]
    tree_key = key
end
@kernel _nuts_graph_doubling(key, depth) = begin
    forward = key[2][depth + 1]
    subtree_key = (key[3], 1 << depth)
    choice_key = key[4][depth + 1]
end
@kernel _nuts_graph_leaf(key, leaf, probability) = begin
    take = key[1][key[2] + leaf] < probability
end
@kernel _nuts_graph_choice(uniform, probability) = begin
    take = uniform < probability
end

# ---- The draws as kernels of a stream --------------------------------------
#
# The same four draws as equations over ReactiveKernels' counter-based draws,
# so that a method which binds them calls no function of the host for its
# random numbers. A key is an `Int64` on every target. Each draw is named by
# its purpose and its position under the transition's key, as the page on
# draws writes `tree_draws!`, so a leaf that takes no draw moves no other:
#
#     purpose 0   the momentum's standard normal numbers, one counter each
#     purpose 1   the direction of each doubling, at the doubling's counter
#     purpose 2   the leaf choices: a stream for each doubling, one counter per leaf
#     purpose 3   the acceptance of each doubling: draw 0 of a stream for the doubling
#
# The warm-ups add the transition's key and purpose 4, the halo (warmuphmc.jl).
using ReactiveKernels: random_normals

# The normal numbers are 64-bit. A chain of another float type rounds each to
# its own type first, as a JAX module of that type draws them.
@kernel _stream_momentum(key, position, inverse_mass) = begin
    normals = random_normals(random_fold(key, 0), 0, length(position))
    momentum = oftype.(inverse_mass, normals) ./ sqrt.(inverse_mass)
    tree_key = key
end
@kernel _stream_doubling(key, depth) = begin
    forward = random_bool(random_fold(key, 1), depth)
    subtree_key = random_fold(random_fold(key, 2), depth)
    choice_key = random_fold(random_fold(key, 3), depth)
end
@kernel _stream_leaf(key, leaf, probability) = begin
    take = random_uniform(key, leaf) < probability
end
@kernel _stream_choice(key, probability) = begin
    take = random_uniform(key, 0) < probability
end

# A draw of a stream before the float type of its chain is known: the kernel's
# text, its results, and the types of its inputs for a float type. The
# constructor of a method knows the type and binds the typed kernel.
struct _StreamDraw{S,F}
    spec::S
    want::Union{Symbol,Tuple}
    types::F
end
_typed_draw(@nospecialize(binding), ::Type) = binding
_typed_draw(draw::_StreamDraw, ::Type{T}) where {T} = _typed_kernel(draw.spec, draw.want, draw.types(T))
_typed_randomness(randomness::NamedTuple, ::Type{T}) where {T} = map(binding -> _typed_draw(binding, T), randomness)
_draws_from_stream(randomness::NamedTuple) = any(binding -> binding isa _StreamDraw, randomness)

const _NUTS_STREAM_DRAWS = (;
    momentum_and_tree=_StreamDraw(_stream_momentum, (:momentum, :tree_key),
        T -> (; key=Int64, position=Vector{T}, inverse_mass=Vector{T})),
    doubling=_StreamDraw(_stream_doubling, (:forward, :subtree_key, :choice_key), T -> (; key=Int64, depth=Int)),
    choose_leaf=_StreamDraw(_stream_leaf, :take, T -> (; key=Int64, leaf=Int, probability=T)),
    choose_doubling=_StreamDraw(_stream_choice, :take, T -> (; key=Int64, probability=T)))

"""
    nuts_randomness(mode=:native)

Four one-transition random bindings. In native mode Julia accepts a UInt64
transition seed and JAX accepts a raw PRNG key. For `:injected`, pass a tuple
of momentum, Boolean directions, leaf uniforms, and doubling uniforms.
For zero-based doubling s and leaf i, the Julia uniform indices are
`2^s + i` and `s + 1`. The first leaf of each doubling needs no uniform.
`:injected_graph` takes the same tuple through `PureKernel`s, so the method
contains no black box for randomness and [`cpp_source`](@ref) can emit it.
"""
function nuts_randomness(mode=:native)
    if mode === :injected_graph
        return (; momentum_and_tree=PureKernel(_nuts_graph_momentum;
                    have=(:key, :position, :inverse_mass), want=(:momentum, :tree_key)),
                doubling=PureKernel(_nuts_graph_doubling;
                    have=(:key, :depth), want=(:forward, :subtree_key, :choice_key)),
                choose_leaf=PureKernel(_nuts_graph_leaf; have=(:key, :leaf, :probability), want=:take),
                choose_doubling=PureKernel(_nuts_graph_choice; have=(:uniform, :probability), want=:take))
    elseif mode === :native
        mod = "rkm_nuts_random"
        functions = (_nuts_momentum, _nuts_doubling, _nuts_leaf, _nuts_choice)
    elseif mode === :injected
        mod = "rkm_nuts_replay"
        functions = (_nuts_injected_momentum, _nuts_injected_doubling,
            _nuts_injected_leaf, _nuts_injected_choice)
    else
        throw(ArgumentError("unknown NUTS randomness mode $mode"))
    end
    names = (:momentum_and_tree, :doubling, :choose_leaf, :choose_doubling)
    NamedTuple{names}(map(names, functions) do name, f
        native = f === _nuts_momentum ? NativeBinding(f; prepare_into=_nuts_prepare_momentum) : NativeBinding(f)
        BlackBoxKernel(name; native, jax=JAXBinding(mod, String(name)))
    end)
end
