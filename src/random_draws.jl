# Random draws written inside an update (decisions `0ms3c0j` and `1ybe6sh`).
#
# An update draws with ordinary Julia calls on a stream it receives:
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

The stream `(; key, counter)` from which an update draws: its next draw is
number `counter` of the stream `key`. The three-argument form gives transition
`transition` of the chain `seed` a stream of its own
(`random_fold(seed, transition)`), so a run is the same whatever calls it is
split into and wherever the chain stands in a batch.

An update takes the stream as an argument and draws with `rand(rng)`,
`rand(rng, Bool)`, `rand(rng, 1:n)`, `rand(rng, length(x))`, `randn(rng)`,
`randn(rng, length(x))` or `randexp(rng)`. Each draw is ReactiveKernels'
counter-based draw at the stream's counter and advances the counter, so
compiled Julia, the interpreter, JAX and C++ compute it from the same
definition. Uniforms, coins and indices have the same bits on every target;
normals and exponentials can differ in the last places where a target rounds
differently. The draws are 64-bit numbers. A vector of draws as long as an
input of the method that is a `Float32` vector is `Float32`: the same normal
numbers rounded, and the same uniform numbers rounded toward zero. Written
with the type, `rand(rng, Float64, length(x))` or
`randn(rng, Float64, length(x))`, the vector is 64-bit numbers for every `x`.

A draw that must not move when another draw is skipped names its place
instead of using the counter: `random_uniform(random_fold(rng.key, purpose), position)`,
with ReactiveKernels' functions.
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
    normal=counter_normal!, normals=counter_normals!, exponential=counter_exponential!, index=counter_index!,
    uniforms64=counter_uniforms!, normals64=counter_normals!)

# A vector of draws as long as a `Float32` vector is the same draws in
# `Float32`, so that it can stand where the vector stands. The build takes
# these where it knows the vector's type as it builds the draw
# (`_kernel_draw`), which it does for an input of the method, and not where
# the draw is written with `Float64`. A normal number is
# rounded to the nearest one. A uniform number is rounded toward zero, which
# keeps it inside (0, 1) and is the number that a 32-bit JAX module draws.
# Where rounding to the nearest went up, the number is the next `Float32`
# below. A uniform number is at least 2^-53, and for a `Float32` above the
# smallest normal one the next below is one product with `prevfloat(1f0)`,
# written as a literal because the targets translate a product and not
# `prevfloat`.
@kernel counter_uniforms32!(rng, like) = begin
    exact = random_uniforms(rng.key, rng.counter, length(like))
    nearest = oftype.(like, exact)
    drawn = ifelse.(nearest .> exact, nearest .* 0.99999994f0, nearest)
    rng.counter += length(like)
    return drawn
end
@kernel counter_normals32!(rng, like) = begin
    drawn = oftype.(like, random_normals(rng.key, rng.counter, length(like)))
    rng.counter += length(like)
    return drawn
end
const _COUNTER_DRAWS32 = (; uniforms=counter_uniforms32!, normals=counter_normals32!)
# Whether the routine `f` is what a draw calls. All of its writes move a stream on.
const _DRAW_ROUTINES = Any[_COUNTER_DRAWS..., _COUNTER_DRAWS32...]
function _is_draw(@nospecialize(f))
    for draw in _DRAW_ROUTINES      # a closure over `f` would be of a type of its own for each routine
        draw === f && return true
    end
    false
end

# ---- The update a draw calls ---------------------------------------------

_draw_kind(name::Symbol) = keys(_DRAW_METHODS)[findfirst(==(name), values(_DRAW_METHODS))]

_has_stream_fields(@nospecialize(T)) = !isnothing(T) && hasfield(T, :key) && hasfield(T, :counter)
# Whether a draw can take its number from `generator`, as far as the build knows it.
Base.@nospecializeinfer function _is_stream(s, @nospecialize(generator))
    if generator isa Symbol
        # A stream that reaches the draw as one value is held as a record from here on, also a copy of one, as `mine` of
        # `mine = rng`, whose type is known by what it copies. The example of an input that has only the name in common
        # with it says that it can be a stream, and not which fields it has. So it stays one value then.
        record = _parts!(s.source, generator)
        record isa Symbol && return _has_stream_fields(_whole_type(s.source, generator; spare=true))
        generator = record
    elseif generator isa _Part
        # While what a call can write is collected, a stream that no quantity holds by itself: its fields are asked for.
        return _has_stream_fields(_whole_type(s.source, generator; spare=true))
    end
    generator isa NamedTuple && isdefined(generator, :key) && isdefined(generator, :counter)
end
"""The update that the draw `name` calls on `generator`, for a vector draw as long as `like`."""
Base.@nospecializeinfer function _kernel_draw(s, name::Symbol, @nospecialize(generator), @nospecialize(like=nothing))
    routine = _draw_routine(s, name, generator, like)
    _check_unsure_draw(s, name, generator)
    routine
end
# A draw moves its stream on. An argument is a copy of what the call gave, or of what its default names, where the equations
# did not say at the call that this is a stream (`_hands_unknown!`). A line of the update can have found it since, as
# `noted = r` does where `noted` is one, and the draw would move the copy. Asked where the draw is built, since the build
# can cut the arm that it stands in.
Base.@nospecializeinfer function _check_unsure_draw(s, name::Symbol, @nospecialize(generator))
    ctx = s.source
    generator isa Symbol && !isnothing(ctx.layouts) || return
    _check_owned_draw(ctx, generator)
    for (held, caller) in ctx.layouts.unsure
        _is_part_of(ctx, generator, held) || continue
        # An update that such a method hands the name to has a copy of its copy.
        _check_owned_draw(ctx, caller)
        update = _kernel_update(s)
        throw(ArgumentError("`$name`$(isnothing(update) ? "" : " in `$(update.name)`") draws from an argument that " *
            "$(_unsure_said(caller)), so the caller's stream would stay where it is. $(_hints_said(caller))"))
    end
end
# The copy that a method without `!` has under the name of an argument that it assigns. With `hints` the build refuses that
# line (`_check_own_argument`), so a draw from the copy is refused in the same words.
function _check_owned_draw(ctx, drawn::Symbol)
    for (held, (method, name)) in ctx.layouts.owned
        _is_part_of(ctx, drawn, held) && throw(ArgumentError(_own_argument_said(method, name)))
    end
end
Base.@nospecializeinfer function _draw_routine(s, name::Symbol, @nospecialize(generator), @nospecialize(like))
    _is_stream(s, generator) ||
        throw(ArgumentError("`$name` draws from a stream, and this step was given none: pass the update " *
            "`random_stream(key)` as that argument"))
    kind = _draw_kind(name)
    single = like isa Symbol && haskey(_COUNTER_DRAWS32, kind) &&
        _type_so_far(s.source, like) <: AbstractArray{Float32}
    getfield(single ? _COUNTER_DRAWS32 : _COUNTER_DRAWS, kind)
end
# What the draw `name` can write, while what a call can write is collected (`_kernel_writes!`). No statement of the update
# has run by then, and an arm that the build cuts can be among those collected. So a draw from what is no stream here
# writes nothing: `mine` of `mine = (; r..., counter=0)` has no value yet, and `p.rng` can be `nothing` under
# `if !isnothing(p.rng)`. Whether a stream is there is asked where the draw is built (`_kernel_draw`). A value of which
# the build knows nothing can be one: the draw may write it (`_may_draw!`).
Base.@nospecializeinfer function _kernel_draw_writes!(writes, s, name::Symbol, @nospecialize(args::Tuple))
    generator, like = getfield(args, 1), nfields(args) > 1 ? getfield(args, 2) : nothing
    if _is_stream(s, generator)
        _kernel_writes!(writes, s, _draw_routine(s, name, generator, like), args, (;))
    elseif generator isa _Part
        isconcretetype(generator.type) || _may_draw!(writes, generator.of)
    elseif generator isa Symbol && _unknown_value(s.source, generator)
        _may_draw!(writes, generator)
    end
    nothing
end

# ---- The built-in samplers ----------------------------------------------

# The entry and the random-input contract of a built-in step that draws inside
# from the stream `rng`. `name` and `uniform` are the variates a caller would
# supply instead.
function _stream_variates(position::AbstractVector{T}, rng, name, value, uniform) where T
    isnothing(value) && isnothing(uniform) ||
        throw(ArgumentError("supply either a stream `rng` or $name and uniform"))
    rng isa NamedTuple{(:key, :counter),Tuple{Int64,Int64}} || throw(ArgumentError("`rng` is a stream made with " *
        "`random_stream(key)`; a Julia generator goes to `transition!(prepared, rng)`"))
    (; rng), _RandomInputs{(:rng,),false,()}()
end

# One key from the caller's Julia generator for the step's stream.
_stream_key(rng, entry) = (; rng=random_stream(rand(rng, Int64)))

# ---- A Julia generator at the call ---------------------------------------

# The draw of a transition of `draws_from`: one key from the caller's generator for the stream in the entry input
# `name`. It knows the name it writes, so the entry of a call refuses a generator beside a stream of that name:
# the key would replace the stream, and the call would run on the generator without a word.
struct _StreamKey{name} end
(::_StreamKey{name})(rng, entry) where name = NamedTuple{(name,)}((random_stream(rand(rng, Int64)),))
@inline function _one_stream(::_StreamKey{name}, updates, rng) where name
    isnothing(rng) || !haskey(updates, name) || _two_streams(name)
    rng
end
@noinline _two_streams(name) = throw(ArgumentError("a Julia generator and `$name = random_stream(key)` were both " *
    "given, and the generator's key would replace the stream; give one of the two"))

# The draw of a transition that takes no generator, with the words that say what the method lacks. A call with a
# generator is refused in these words after its entry is checked, and takes no key; a call without one runs.
struct _NoGenerator
    words::String
end
(draw::_NoGenerator)(rng, entry) = throw(ArgumentError(draw.words))
function _refuses_generator(s::SamplerTransition{Names}, words) where Names
    draw = _NoGenerator(words)
    exemplars = getfield(s, :exemplars)
    SamplerTransition{Names,typeof(exemplars),typeof(s.inputs),typeof(s.outputs),typeof(draw),Nothing,
        typeof(s.check)}(s.method, s.program, exemplars, s.inputs, s.outputs, s.gradient, draw, nothing, s.check)
end

"""
    draws_from(transition, name)

The transition that takes the stream in its entry input `name` from a Julia
generator: `transition!(prepared, rng)` and `run!(transition, rng)` take one
key from `rng` for the step and start that stream at draw 0. The entry is
checked before the key is taken, so an entry error leaves `rng` as it was.
A call that gives a generator and the stream `name` together is refused: the
key would replace the stream.
Use it for a transition made with `compile_state_transition` whose update
draws; the built-in samplers do this themselves when given a stream.
"""
function draws_from(s::SamplerTransition{Names}, name::Symbol) where Names
    haskey(s.inputs, name) || throw(ArgumentError("the transition has no entry input $name"))
    draw = _StreamKey{name}()
    exemplars = getfield(s, :exemplars)
    SamplerTransition{Names,typeof(exemplars),typeof(s.inputs),typeof(s.outputs),typeof(draw),Nothing,
        typeof(s.check)}(s.method, s.program, exemplars, s.inputs, s.outputs, s.gradient, draw, nothing, s.check)
end
