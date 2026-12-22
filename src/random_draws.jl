# PROTOTYPE (design decision pending): random draws written inside an update.
#
# An update draws with ordinary Julia calls on a generator it receives:
#
#     z.momentum = randn(rng, length(z.position)) ./ sqrt.(z.inverse_mass)
#     accepted = log(rand(rng)) < log_acceptance
#
# The pass in kernel_syntax.jl turns each such call into a call of an update on
# `rng` (`_DRAW_METHODS`). This file holds those updates. Each draw has this one
# definition, an equation over ReactiveKernels' counter-based draws, so it is
# part of the scheduled program like any other arithmetic and every target
# that ReactiveKernels generates computes it from the same graph.

using ReactiveKernels: random_normals, random_uniforms, random_index

# ---- The stream ----------------------------------------------------------

# `(; key, counter)`: draw number `counter` of the stream `key`, with
# ReactiveKernels' counter-based draws (Threefry2x32-20, JAX's default). A draw
# is a pure function of the two integers, and the update that takes it adds the
# number of values to `counter`. Compiled Julia, the interpreter, JAX and C++
# compute the same numbers.

"""
    random_stream(key, counter=0)
    random_stream(seed, transition, counter)

The generator `(; key, counter)` whose next draw is number `counter` of the
stream `key`. The three-argument form gives transition `transition` of the
chain `seed` a stream of its own (`random_fold(seed, transition)`), so a run
is the same whatever calls it is split into.
"""
random_stream(key::Integer, counter::Integer=0) = (; key=key % Int64, counter=Int64(counter))
random_stream(seed::Integer, transition::Integer, counter::Integer) =
    random_stream(random_fold(seed, transition), counter)

@kernel counter_uniform!(rng) = begin
    drawn = random_uniform(rng.key, rng.counter)
    rng.counter += 1
    return drawn
end
@kernel counter_bool!(rng) = begin
    drawn = random_bool(rng.key, rng.counter)
    rng.counter += 1
    return drawn
end
@kernel counter_normal!(rng) = begin
    drawn = random_normal(rng.key, rng.counter)
    rng.counter += 1
    return drawn
end
@kernel counter_exponential!(rng) = begin
    drawn = -log(random_uniform(rng.key, rng.counter))
    rng.counter += 1
    return drawn
end
# A uniform index in 1:n. It takes one counter whatever the count is: ReactiveKernels
# retries inside a stream of the draw's own.
@kernel counter_index!(rng, n) = begin
    drawn = random_index(rng.key, rng.counter, n)
    rng.counter += 1
    return drawn
end
@kernel counter_uniforms!(rng, like) = begin
    drawn = random_uniforms(rng.key, rng.counter, length(like))
    rng.counter += length(like)
    return drawn
end
@kernel counter_normals!(rng, like) = begin
    drawn = random_normals(rng.key, rng.counter, length(like))
    rng.counter += length(like)
    return drawn
end

const _COUNTER_DRAWS = (; uniform=counter_uniform!, bool=counter_bool!, uniforms=counter_uniforms!,
    normal=counter_normal!, normals=counter_normals!, exponential=counter_exponential!, index=counter_index!)

# ---- The update a draw calls ---------------------------------------------

_draw_kind(name::Symbol) = keys(_DRAW_METHODS)[findfirst(==(name), values(_DRAW_METHODS))]

"""The update that the draw `name` calls on `generator`."""
Base.@nospecializeinfer function _kernel_draw(s, name::Symbol, @nospecialize(generator))
    if generator isa Symbol
        # A stream that reaches the draw as one value is held as a record from here on.
        T = get(s.source.types, generator, Any)
        T <: NamedTuple && isconcretetype(T) && (generator = _unpack!(s.source, generator))
    end
    generator isa NamedTuple && isdefined(generator, :key) && isdefined(generator, :counter) ||
        throw(ArgumentError("`$name` draws from a stream, and this step was given none: pass the update " *
            "`random_stream(key)` as that argument"))
    getfield(_COUNTER_DRAWS, _draw_kind(name))
end

# ---- A Julia generator at the call ---------------------------------------

# The transition whose entry input `name` holds its stream. `transition!(prepared, rng)`
# and `run!(transition, rng)` then take one key from the Julia generator `rng`
# for the step and start that stream at draw 0. The entry is checked before the
# key is taken, so an entry error leaves `rng` as it was.
function draws_from(s::SamplerTransition{Names}, name::Symbol) where Names
    haskey(s.inputs, name) || throw(ArgumentError("the transition has no entry input $name"))
    draw = (rng, entry) -> NamedTuple{(name,)}((random_stream(rand(rng, Int64)),))
    exemplars = getfield(s, :exemplars)
    SamplerTransition{Names,typeof(exemplars),typeof(s.inputs),typeof(s.outputs),typeof(draw),Nothing}(
        s.method, s.program, exemplars, s.inputs, s.outputs, s.gradient, draw, nothing)
end
