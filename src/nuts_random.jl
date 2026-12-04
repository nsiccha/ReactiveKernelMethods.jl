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
