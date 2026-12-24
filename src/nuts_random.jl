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
# The transition's key is the chain's key with the transition's number folded
# in. The warm-ups add purpose 4, the halo (warmuphmc.jl).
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
# The transitions of a chain count from 1, and its step-size search draws under
# number 0, so that no two parts of a chain share a key.
@kernel _stream_transition_key(chain_key, transition) = begin
    key = random_fold(chain_key, transition)
end
# The number of a transition as the caller of a call gives it. Under number 0 a
# transition would repeat the momentum of the search, and nothing would show it,
# so the program itself refuses it: compiled code of every target does too.
@kernel _nuts_counted(transition) = begin
    counted = transition >= 1 ? transition : throw(ArgumentError(
        "the number given counts a chain's transitions from 1. Number 0 is the place of the chain's step-size search"))
end

# The key of a transition in a NUTS method, refused where a `Float32` module is
# emitted for JAX. Such a module holds the key that a fold gives as one of JAX's
# typed keys, and no run has shown yet that a chain then draws Julia's numbers.
# The refusal stands in this draw because every entry takes it, whichever
# function emits the module. The first kernel is that of a `Float32` chain, which
# JAX does not get at all, and the second that of any other chain, which JAX does
# not get in a `Float32` module. Julia and C++ read the key as it is. The refusal
# goes when `test/nuts_stream.jl` reports that the numbers agree. A caller's own
# draw in the place of `transition_key` is not refused.
@traceable _key_of_single(key) = key
@traceable _key_of_double(key) = key
@kernel _nuts_single_key(chain_key, transition) = begin
    key = random_fold(_key_of_single(chain_key), transition)
end
@kernel _nuts_double_key(chain_key, transition) = begin
    key = random_fold(_key_of_double(chain_key), transition)
end
# ReactiveKernels' rule for the call of a package's own function in a module.
# Its page "JAX translations" documents this form, and with it the private names
# `_jax_function_call`, `_JaxContext` and `_PyVal`. It does not document
# `_jax_float_type`, the float type of the module that is being emitted, so a
# newer ReactiveKernels may have it under another name. An `ArgumentError`
# reaches the caller in these words alone. The emitter adds advice on data to an
# error of its own type, which would mislead here.
function ReactiveKernels._jax_function_call(::ReactiveKernels._JaxContext,
        f::Union{typeof(_key_of_single),typeof(_key_of_double)}, args::Vector{ReactiveKernels._PyVal})
    f === _key_of_single || ReactiveKernels._jax_float_type() === Float32 || return only(args)
    throw(ArgumentError(
        "a NUTS method that draws from a stream (`nuts_randomness(:stream)`) has no `Float32` module in JAX yet: no " *
        "run has shown that one draws Julia's numbers. Take `Float64` for the method and for its module, or run " *
        "the `Float32` chain in Julia"))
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

# The momentum's draw stands here for a diagonal metric. A builder that has
# another metric takes the draw of that one (`_nuts_draws`).
const _NUTS_STREAM_DRAWS = (;
    momentum_and_tree=_StreamDraw(_stream_momentum, (:momentum, :tree_key),
        T -> (; key=Int64, position=Vector{T}, inverse_mass=Vector{T})),
    doubling=_StreamDraw(_stream_doubling, (:forward, :subtree_key, :choice_key), T -> (; key=Int64, depth=Int)),
    choose_leaf=_StreamDraw(_stream_leaf, :take, T -> (; key=Int64, leaf=Int, probability=T)),
    choose_doubling=_StreamDraw(_stream_choice, :take, T -> (; key=Int64, probability=T)),
    transition_key=_StreamDraw(_stream_transition_key, :key, T -> (; chain_key=Int64, transition=Int)))

# The random bindings of a NUTS method for its float type and its metric: the
# draws of a stream typed for them, with the check of the number that the caller
# gives and the key that JAX does not get in `Float32`, and any other randomness
# as it is.
function _nuts_draws(randomness::NamedTuple, ::Type{T}, metric::Symbol) where {T}
    _draws_from_stream(randomness) || return randomness
    # A caller who put a draw of their own in the momentum's place keeps it.
    if metric !== :diagonal && randomness.momentum_and_tree === _NUTS_STREAM_DRAWS.momentum_and_tree
        draw = _StreamDraw(_STREAM_MOMENTA[metric], (:momentum, :tree_key),
            T -> (; key=Int64, position=Vector{T}, inverse_mass=_nuts_metric_type(T, metric)))
        randomness = merge(randomness, (; momentum_and_tree=draw))
    end
    shared = _NUTS_STREAM_DRAWS.transition_key
    if randomness.transition_key === shared
        draw = _StreamDraw(T === Float32 ? _nuts_single_key : _nuts_double_key, shared.want, shared.types)
        randomness = merge(randomness, (; transition_key=draw))
    end
    merge(_typed_randomness(randomness, T)::NamedTuple,
        (; counted_from_one=_typed_kernel(_nuts_counted, :counted; transition=Int)))
end

# A chain's key as a method with a stream holds it, the `Int64` with the bits
# of the integer given, as `random_stream` reads it, and the number of one of
# its transitions. `name` is the argument that the caller gave.
_stream_root(::Symbol, key::Integer) = key % Int64
_stream_root(name::Symbol, @nospecialize(key)) = throw(ArgumentError(
    "a method that draws from a stream (`nuts_randomness(:stream)`) takes an integer for `$name`, and the one " *
    "given is a $(typeof(key)): pass an integer, as in `$name=17`"))
function _stream_number(name::Symbol, @nospecialize(number))
    number isa Integer && !(number isa Bool) || throw(ArgumentError(
        "`$name` is the number of a transition, an integer from 1, and the one given is a $(typeof(number))"))
    1 <= number <= typemax(Int) || throw(ArgumentError(
        "`$name` counts a chain's transitions from 1, and the one given is $number. Number 0 is the place of the " *
        "chain's step-size search"))
    Int(number)
end

"""
    nuts_randomness(mode=:native)

The random bindings of a NUTS method. In native mode Julia accepts a UInt64
transition seed and JAX accepts a raw PRNG key. For `:injected`, pass a tuple
of momentum, Boolean directions, leaf uniforms, and doubling uniforms.
For zero-based doubling s and leaf i, the Julia uniform indices are
`2^s + i` and `s + 1`. The first leaf of each doubling needs no uniform.
`:injected_graph` takes the same tuple through `PureKernel`s, so the method
contains no black box for randomness and [`cpp_source`](@ref) can emit it.

With `:stream` the method draws its numbers itself, with ReactiveKernels'
counter-based draws, and calls no function of the host for them. It takes the
key of the chain, one integer, and the number of the transition, in place of a
key for each transition: `chain_key=17, transition=1`. One integer belongs to
one chain. The same key gives the same transitions in the interpreter, in
compiled Julia, in an emitted module and in C++, up to the rounding of each
target's arithmetic. The draws are those of `warmuphmc_randomness(:stream)`,
each at the same place, and not those of `:native`. A `Float32` module for JAX
is refused where it is emitted, because no run has shown yet that it draws
Julia's numbers.
"""
function nuts_randomness(mode=:native)
    mode === :stream && return _NUTS_STREAM_DRAWS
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
