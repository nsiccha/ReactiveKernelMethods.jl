# The values of a NUTS transition, taken from the text of the sampler.
#
# A NUTS method is built once, at an example whose sizes tell each other
# apart: positions of length 5 and trees of at most 7 doublings. Its graph
# keeps the layout of every value of that example (`method_layouts`). Each
# array that the sampler keeps has the size of an entry, so an axis of 5
# follows the position and an axis of 7 the depth. The prototypes, the JAX
# packing and the portable entries size the same values for other entries.
# A low-rank metric has 2 directions at the example and a segment 3 transitions.
const _NUTS_EXAMPLE = (; dimension=5, max_depth=7, directions=2, transitions=3)

# The shapes of a method with a text of an extension are asked at a second
# example too (`_nuts_from`). Such a text can write a size of its own, and an
# array of 5 entries is then no position. Each axis is read by its two numbers:
# 5 and 18 are the dimension, and 5 and 5 a fixed size of 5.
#
# The step from the first number to the second tells the sizes apart. No two
# have the same step: 1 for the depth, 11 for the directions, 13 for the
# dimension, 17 for the transitions and 128 for the `2^depth` states of a
# trajectory. One size plus or minus a number keeps that size's step, so it is
# never read as another size. These steps also keep the sum of two sizes, their
# product, and up to three times one of them, moved by up to 3, from being read
# as a third. Steps of 1, 2, 3 and 4 do not. The depth has the least step,
# since a trajectory's states double with it. An axis of an array that the
# caller adds has a step of its own (`_own_step`).
const _NUTS_SECOND = (; dimension=18, max_depth=8, directions=13, transitions=20)
_with_tape(example) = (; example..., tape=1 << example.max_depth)

# The steps for what a caller adds, one for each axis of an array and one for
# each integer: the primes 2, 3, 5, 7, 19 and so on, without the three above.
function _own_step(k::Int)
    taken = map(-, values(_NUTS_SECOND), values(_NUTS_EXAMPLE))
    step = 1
    while k > 0
        step += 1
        step in taken || any(p -> iszero(step % p), 2:isqrt(step)) || (k -= 1)
    end
    step
end

# What an axis of an array that a NUTS method keeps follows in a state. It is
#   - an integer: the axis always has that many entries;
#   - `:dimension`, `:max_depth`, `:tape` (the `2^max_depth` states of the
#     longest trajectory), `:transitions` or `:directions`: a size of the method;
#   - an `_ArgumentAxis`: the axis of an array that is given for an added input.
#     Axes that had one number in the caller's example are one size, so `of` can
#     have several, `name => axis` each;
#   - an `_OtherAxis`: none of these. `name` is the added integer that the axis
#     has as many entries as, if there is one.
struct _ArgumentAxis
    of::Vector{Pair{Symbol,Int}}
end
struct _OtherAxis
    first::Int
    second::Int
    name::Union{Nothing,Symbol}
end
# The layout of an array with what each axis follows, in place of its size at the example.
struct _AxesLayout{T,N}
    axes::NTuple{N,Any}
end

# A kept layout with what its axes follow. `read` tells it from the numbers of
# one axis at the two examples, which `a` and `b` are the layouts of.
function _with_axes(@nospecialize(a), @nospecialize(b), read)
    a isa Tuple && return Tuple(Any[_with_axes(a[i], b[i], read) for i in 1:nfields(a)])
    a isa NamedTuple && return NamedTuple{fieldnames(typeof(a))}(_with_axes(Tuple(a), Tuple(b), read))
    a isa _ArrayLayout || return a
    T, n = first(typeof(a).parameters), length(a.dims)
    _AxesLayout{T,n}(Tuple(Any[read(a.dims[i], b.dims[i]) for i in 1:n]))
end
# Of a method without a text of an extension: its axes have the numbers of the
# first example, and 1 is a fixed size.
function _single_axis(n::Int, ::Int)
    sizes = _with_tape(_NUTS_EXAMPLE)
    at = n == 1 ? nothing : findfirst(==(n), values(sizes))
    n == 1 ? 1 : isnothing(at) ? _OtherAxis(n, n, nothing) : keys(sizes)[at]
end

# What a caller says of the axes of an added array, as in
# `axes=(; eye=(:dimension, :dimension))`: one word for each axis. The first two
# are sizes of the method, and `:own` is a size of this array's own.
const _AXIS_WORDS = (:dimension, :max_depth, :own)
function _declared_axes(added::NamedTuple, @nospecialize(declared))
    form = "`axes` says what each axis of an array of `inputs` follows, by name, as in " *
        "`axes=(; eye=(:dimension, :dimension))`"
    declared isa NamedTuple || throw(ArgumentError("$form; it is a `$(typeof(declared))`"))
    for name in keys(declared)
        haskey(added, name) || throw(ArgumentError("`axes` names `$name`, and `inputs` gives no example of it. $form"))
        example, words = added[name], declared[name]
        example isa AbstractArray || throw(ArgumentError(
            "`axes` names `$name`, whose example in `inputs` is a `$(typeof(example))` and no array. $form"))
        n = ndims(example)
        words isa Tuple && length(words) == n && all(in(_AXIS_WORDS), words) || throw(ArgumentError(
            "`axes` gives `$(repr(words))` for `$name`, whose example in `inputs` has $n $(n == 1 ? "axis" : "axes"). It " *
            "takes a tuple with one word for each axis: `:dimension` for the length of the position, `:max_depth` for " *
            "the depth limit, or `:own` for a size of the array's own"))
    end
    declared
end
# An array like `x` with other sizes.
function _at_sizes(@nospecialize(x::AbstractArray), sizes::Vector{Int})
    made = similar(x, sizes...)
    eltype(typeof(x)) <: Number ? fill!(made, zero(eltype(typeof(x)))) : made
end
# What the build makes of an axis: the caller's word, or `:example` for one that has the size of the caller's example
# and counts as one size with every other axis of that number.
_axis_word(declared::NamedTuple, name::Symbol, i::Int) = haskey(declared, name) ? declared[name][i]::Symbol : :example
# The examples that a method is built at first. They are the caller's own, but
# an array that `axes` names has the sizes that the caller says it follows, and
# on an axis of its own a number that no other axis has. Of the caller's example
# the type and the number of axes count there, and no size.
function _first_example(added::NamedTuple, declared::NamedTuple)
    isempty(declared) && return added
    taken, last_own = Set{Int}(values(_with_tape(_NUTS_EXAMPLE))), Ref(10)
    for name in keys(added)
        added[name] isa AbstractArray && !haskey(declared, name) && union!(taken, size(added[name]))
    end
    function own()
        last_own[] += 1
        last_own[] in taken ? own() : last_own[]
    end
    NamedTuple{keys(added)}(Tuple(Any[haskey(declared, name) ?
        _at_sizes(added[name], Int[word === :own ? own() : word === :example ? size(added[name], i) : _NUTS_EXAMPLE[word]
            for (i, word) in enumerate(declared[name])]) : added[name]
        for name in keys(added)]))
end

# The second examples of a caller's inputs, and what each pair of numbers
# stands for. `added` are the first ones (`_first_example`). An array
# or an integer inside a tuple is moved too, and nothing follows it: its steps
# are its own, also where a named array has as many entries.
#
# Axes of the caller's arrays that have one number in the first example have one
# in the second: a text may multiply a 3 x 3 matrix by a vector of 3. An axis of
# one entry stays one, since Julia repeats it beside any other. An array that
# `axes` names (`declared`) follows what it says there. With `held` the others
# keep the sizes that the caller's examples have.
function _second_example(added::NamedTuple, declared::NamedTuple=(;), held::Bool=false)
    here, there = _with_tape(_NUTS_EXAMPLE), _with_tape(_NUTS_SECOND)
    pairs = Dict{Pair{Int,Int},Any}((here[n] => there[n]) => n for n in keys(here))
    taken, steps = Ref(0), Dict{Tuple{Bool,Int},Int}()
    step() = _own_step(taken[] += 1)
    function axis(n::Int, name, i::Int)
        word = isnothing(name) ? :example : _axis_word(declared, name, i)
        word in (:dimension, :max_depth) && return there[word]
        word === :example && (n == 1 || held && !isnothing(name)) && return n
        m = n + (word === :own ? step() : get!(step, steps, (isnothing(name), n)))
        isnothing(name) || push!(get!(() -> _ArgumentAxis(Pair{Symbol,Int}[]), pairs, n => m).of, name => i)
        m
    end
    function moved(@nospecialize(x), name)
        if x isa AbstractArray
            return _at_sizes(x, Int[axis(size(x, i), name, i) for i in 1:ndims(x)])
        elseif x isa Base.BitInteger
            y = (x + step()) % typeof(x)
            isnothing(name) || !(0 <= x < y <= typemax(Int)) || (pairs[Int(x) => Int(y)] = _OtherAxis(Int(x), Int(y), name))
            return y
        elseif x isa Tuple
            return Tuple(Any[moved(v, nothing) for v in x])
        elseif x isa NamedTuple
            return NamedTuple{fieldnames(typeof(x))}(moved(Tuple(x), nothing))
        end
        x
    end
    NamedTuple{keys(added)}(Tuple(Any[moved(added[n], n) for n in keys(added)])), pairs
end

# What a NUTS method is built from. `source` makes the source of the method at
# an example, with the inputs that the caller adds. The fields have no
# parameters, so Julia compiles the functions that take this once and not for
# each target (`test/builder_new_target.jl`).
struct _NUTSBuild
    source::Any
    pieces::_KernelPieces
    entry::Symbol
    bindings::NamedTuple
    constants::NamedTuple
    groups::NamedTuple
    kept::Tuple
end
# The source of the method at an example, and the method built from it.
Base.@nospecializeinfer function _nuts_built(b::_NUTSBuild, example::NamedTuple, @nospecialize(added::NamedTuple))
    source = b.source(example, added)::MethodSource
    source, _nuts_built(b, source)
end
# The first of them, `here`, and what the build makes of the axes there, `words`. A text can combine two axes that
# `axes` calls `:own`, as `y .- X * z.position` does for `X` given as `(:own, :dimension)`. It does not fit numbers that
# no other axis has, so these axes then have the numbers of the caller's example, as an array without `axes` has them.
Base.@nospecializeinfer function _first_built(b::_NUTSBuild, @nospecialize(added::NamedTuple),
        @nospecialize(declared::NamedTuple))
    tied = map(words -> map(word -> word === :own ? :example : word, words), declared)
    for words in (tied == declared ? (declared,) : (declared, tied))
        here = _first_example(added, words)
        source = b.source(_NUTS_EXAMPLE, here)::MethodSource
        try
            return source, _nuts_built(b, source), here, words
        catch err
            err isa Union{ArgumentError,DimensionMismatch} && words != tied && continue
            err isa DimensionMismatch && any(x -> x isa AbstractArray, values(added)) || rethrow()
            unfit = _unfit_said(source, source.layouts.rules, source.layouts.values, err.msg)
            throw(ArgumentError(_sizes_apart(unfit, added, declared)))
        end
    end
end
_nuts_built(b::_NUTSBuild, source::MethodSource) = only(_pieces_method(source, b.pieces, (b.entry,), b.bindings; b.constants,
    b.groups, phases=(; z=euclidean_phasepoint), b.kept))::MethodSpec

# Whether a method has a text that this package did not write.
_nuts_extended(rule, @nospecialize(pieces), @nospecialize(layers), @nospecialize(observers), @nospecialize(added)) =
    !isnothing(pieces) || layers !== () || observers !== () || added !== (;) || _rule_of_another_package(rule)

# The method of a NUTS builder. It asks its depth limit at entry, so a limit
# out of range is refused also where a call gives it or a state holds it.
# The package's own texts keep arrays of the method's sizes alone, and one
# number says which. With another text the build's shapes are asked a second
# time, at the second example (`_layouts_at`), and the graph keeps what each
# axis follows. `declared` is what the caller says of the axes of the added
# arrays (`_declared_axes`), and the graph keeps it for the values that are
# given later (`_said_sizes`).
Base.@nospecializeinfer function _nuts_from(b::_NUTSBuild, @nospecialize(added::NamedTuple), extended::Bool,
        @nospecialize(declared::NamedTuple))
    source, method, here, words = _first_built(b, added, declared)
    push!(method.graph.conditions, _EntryRange(_EntryPath(:max_depth, (), ()), _NUTS_DEPTHS))
    extended || return method
    others, pairs, held = _second_layouts(b, source, here, words)
    foreach(name -> method.graph.entry_axes[name] = declared[name], keys(declared))
    append!(method.graph.entry_held, _held_sizes(source, here, words, held))
    read(m::Int, n::Int) = m == n ? m : get(() -> _OtherAxis(m, n, nothing), pairs, m => n)
    layouts = method.graph.layouts
    for name in collect(keys(layouts))
        layouts[name] = _with_axes(layouts[name], others[name], read)
    end
    method
end
# The layouts of the source at the second example, what the pairs of numbers stand for there, and whether the
# caller's arrays kept their sizes (`held`). `declared` says what the build makes of each axis (`_axis_word`). They do where a text ties two of them other than by one number, as
# `vec(table) .+ offsets` does: no second example made here fits it, and the caller's own sizes do.
function _second_layouts(b::_NUTSBuild, source::MethodSource, here::NamedTuple, declared::NamedTuple)
    refused = nothing
    for held in (false, true)
        larger, pairs = _second_example(here, declared, held)
        other = b.source(_NUTS_SECOND, larger)::MethodSource
        try
            return _layouts_at(source, other), pairs, held
        catch err
            err isa Union{ArgumentError,DimensionMismatch} || rethrow()
            isnothing(refused) && (refused = _unfit_said(source, source.layouts.asked, other.layouts.values, err.msg))
        end
    end
    throw(ArgumentError(_one_size_only(refused, here, declared)))
end
# The fields that keep a size of the caller's examples: for each axis of an added array with one entry there, and with
# `held` for every axis, those that have another size where the array has one entry more. Arrays with one number of
# entries are also moved together, as `edges + weights` needs it. A field whose equation fits neither way is told too:
# it can be right for a size that the field has in a state. The values that a helper has to itself keep a size as fields
# do. They come last, so a refusal names a field where one keeps the size.
function _held_sizes(source, here::NamedTuple, declared::NamedTuple, held::Bool)
    found = _HeldSize[]
    axes_kept = Tuple{Symbol,Int,Int}[(name, i, size(here[name], i)) for name in keys(here)
        if here[name] isa AbstractArray
        for i in 1:ndims(here[name]) if _axis_word(declared, name, i) === :example && (held || size(here[name], i) == 1)]
    one_more(these) = Dict{Symbol,Any}(name => _at_sizes(here[name],
        Int[n + ((name, i, n) in these) for (i, n) in enumerate(size(here[name]))]) for name in unique(map(first, these)))
    kept = [q.name => _own_value_said(source, q.name) for q in source.quantities
        if q.name ∉ source.entries && _has_array(source.layouts.values[q.name])]
    fields = [filter(isnothing ∘ last, kept); filter(!isnothing ∘ last, kept)]
    for number in unique(map(last, axes_kept))
        these = filter(a -> last(a) == number, axes_kept)
        alone = [_moved_layouts(source, one_more([a])) for a in these]
        together, apart = _moved_layouts(source, one_more(these))
        for ((name, i, _), (from, unfit)) in zip(these, alone), (field, said) in fields
            follows = haskey(from, field) || haskey(together, field) && name in together[field] &&
                !any(other -> haskey(first(other), field), alone)
            follows || field in unfit && field in apart || continue
            push!(found, _HeldSize(field, said::Union{Nothing,String}, name, i, number, follows, held))
        end
    end
    found
end
# The words for the value `n` of the source where it is no field of a state, or `nothing` for a field. It is what a
# called routine has to itself: a name of its text, or a value that has none there (`_said_name`).
function _own_value_said(source, n::Symbol)
    update = _said_update(source, n)
    isnothing(update) && return occursin('#', String(n)) ? "a value that an update computes" : nothing
    said = _said_words(source, n)
    get(source.build.said, n, nothing) === :_ ? "a result that `$update` drops" :
        isnothing(said) ? "$(_said_name(source, n)) of `$update`" : said
end
_has_array(@nospecialize(x)) = x isa AbstractArray || x isa Union{Tuple,NamedTuple} && any(_has_array, Tuple(x))

# The equation of `source` that does not fit the examples `values`, for a refusal. Where none shows its text, `said` is
# what stopped the build.
function _unfit_said(source, rules, values, said)
    text = _unfit_equation(source, rules, values)
    isnothing(text) ? "a text of an extension ($said)" : "`$text`"
end
# The example that a NUTS method is built at, with the numbers that the caller gave and what `axes` says. Where the
# `:own` axes of an array went by the caller's numbers (`_first_built`), `declared` has the build's word `:example`
# for them. The caller wrote `:own`, so that is shown, with the numbers.
function _example_said(here::NamedTuple, declared::NamedTuple)
    counted(sizes) = join(sizes, " x ") * (sizes == (1,) ? " entry" : " entries")
    function said(name)
        haskey(declared, name) || return "has $(counted(size(here[name])))"
        words = map(word -> word === :example ? :own : word, declared[name])
        "is given as `$(repr(words))`" * (words == declared[name] ? "" : " with $(counted(size(here[name])))")
    end
    arrays = ["`$name` " * said(name) for name in keys(here) if here[name] isa AbstractArray && ndims(here[name]) > 0]
    "It has $(_NUTS_EXAMPLE.dimension) coordinates and a depth of $(_NUTS_EXAMPLE.max_depth)" *
        (isempty(arrays) ? "" : ", and " * join(arrays, ", ", " and ") * " in `inputs`")
end
# `axes=(; ...)` as a caller writes it.
_axes_text(said) = "`axes=(; " * join(("$name=$(repr(words))" for (name, words) in said), ", ") * ")`"
# A text that fits the first example and not the second. An array of 5 or 7 entries is most likely meant to
# follow the position or the depth, so the refusal says how to write that.
function _one_size_only(equation, here::NamedTuple, declared::NamedTuple)
    word(n) = n == _NUTS_EXAMPLE.dimension ? :dimension : n == _NUTS_EXAMPLE.max_depth ? :max_depth : :own
    meant = Pair{Symbol,Tuple}[name => map(word, size(here[name])) for name in keys(here) if here[name] isa AbstractArray &&
        all(i -> _axis_word(declared, name, i) === :example, 1:ndims(here[name])) && any(n -> word(n) !== :own, size(here[name]))]
    "$equation fits the sizes of the example this NUTS method was built at, and no other. " *
        "$(_example_said(here, declared)). An array given in `inputs` has a size of its own, which " *
        "a state takes from the value that is given there. Where an axis of it has the size of the position or of the " *
        "depth, say so when the method is built" * (isempty(meant) ? ", with `axes`" : ", as $(_axes_text(meant))") *
        ". A fixed number of entries cannot stand for one of these"
end
# A text that does not fit the first example.
_sizes_apart(equation, here::NamedTuple, declared::NamedTuple) = "$equation does not fit the sizes of the example this " *
    "NUTS method is built at. $(_example_said(here, declared)). Where an axis of an array has the size of the position " *
    "or of the depth, say so with `axes`, as in `axes=(; eye=(:dimension, :dimension))`. Two other axes that a text " *
    "combines have one number of entries in the examples"

# Values that only the bound functions read: the key and what the randomness
# makes of it, and the target's control. They have no layout of their own. The
# keys of a stream do: they are integers that the method itself computes.
const _NUTS_OPAQUE = (:key, :tree_key, :subtree_key, :choice_key, :control)

# The tape of a recording method: one row per state, the initial one first.
const _NUTS_TAPES = (:leaf_positions, :leaf_gradients, :energy_errors, :leaf_weights)
_nuts_tape(::Type{T}, rows, d) where {T} = (; leaf_positions=zeros(T, rows, d), leaf_gradients=zeros(T, rows, d),
    energy_errors=zeros(T, rows), leaf_weights=zeros(T, rows))

# The source of a NUTS method: the entry of one transition at the example, and
# examples for the results of the bound functions. A caller adds its own entry
# values as `inputs` and its own examples as `hints`. The example for
# `kinetic_velocity` is given for the function, not for one result: every
# velocity in a sampler's text has the shape of a momentum, for every metric.
# `added` are the examples of the inputs that the builder's caller adds for an
# extension. They join the source behind the method's own inputs, and none has
# a name that the source has by then (`_add_inputs!`, kernel_extensions.jl).
# `chain` are the entry values that name the draws where they come from a
# stream (`_NUTS_CHAIN`), and empty for any other randomness.
function _nuts_source(::Type{T}, metric, record; example=_NUTS_EXAMPLE, chain=(;), inputs=(;), added=(;),
        hints=(;)) where {T}
    d, depth = example.dimension, example.max_depth
    q = zeros(T, d)
    key = isempty(chain) ? nothing : zero(Int64)
    tape = record ? _nuts_tape(T, 1 << depth, d) : (;)
    entry = (; step_size=one(T), max_depth=depth, divergence_threshold=one(T), tape...)
    results = (; kinetic_velocity=q, drift_velocity=q, momentum0=q, tree_key=key, subtree_key=key,
        choice_key=key, forward=false, take=false)
    source = _phase_source(T, metric; example, before=(; key, chain...), inputs=merge(entry, inputs),
        hints=merge(results, hints))
    for name in _NUTS_OPAQUE
        (isempty(chain) || name === :control) && (source.types[name] = Any)
    end
    _add_inputs!(source, added)
end

# Whether the draws of a NUTS method come from a stream, by the layout of a key
# that the method makes: an integer with a stream, and nothing with any other
# randomness. The name of an input would not tell, since an extension's input
# may have it on another method.
_nuts_from_stream(graph::MethodGraph) =
    !isnothing(graph.layouts) && get(graph.layouts, :tree_key, nothing) isa Int64

# What a transition with a stream takes in place of a key: the chain's key and
# the number of the transition.
const _NUTS_CHAIN = (; chain_key=zero(Int64), transition=1)

# The source of a method on the Euclidean phase point of a metric: its entry
# at the example and examples for what the target and the metric return. The
# low-rank metric's value is derived from its three entry arguments, and the
# phase point reads it where the other metrics read `inverse_mass`
# (`_metric_groups`).
function _phase_source(::Type{T}, metric; example=_NUTS_EXAMPLE, before=(;), inputs=(;), hints=(;)) where {T}
    d, k = example.dimension, example.directions
    q = zeros(T, d)
    mass = metric === :dense ? Matrix{T}(LinearAlgebra.I, d, d) : ones(T, d)
    lowrank = metric === :lowrank ? (; metric_directions=zeros(T, d, k), metric_variances=ones(T, k)) : (;)
    entry = (; position=q, inverse_mass=mass, lowrank..., control=nothing)
    results = (; momentum=q, logdensity=zero(T), gradient=q, velocity=q)
    source = MethodSource(; inputs=merge(before, entry, inputs), hints=merge(results, hints))
    source.types[:control] = Any
    if metric === :lowrank
        parts = _nuts_metric_entry(metric)
        _source_recipe(source, true, _LOWRANK_METRIC, PureKernel(_nuts_lowrank_metric; have=parts, want=:metric), parts)
        _layout_rule!(_layout_tuple, source, (_LOWRANK_METRIC,), parts)
    end
    source
end
_metric_groups(metric) = metric === :lowrank ? (; inverse_mass=_LOWRANK_METRIC) : (;)

# The bindings are
# `(; target=value_and_gradient, kinetic_velocity=k.velocity, k.logaddexp, drift..., randomness...)`.
# The target holds the type of the user's function, so it is put in front of
# the rest by names and values: Julia would compile `merge` for each target.
Base.@nospecializeinfer function _nuts_bindings(::Type{T}, rule, metric, @nospecialize(value_and_gradient),
        @nospecialize(randomness)) where {T}
    k = _nuts_kernels(T, metric, rule)
    drift = rule === :blackjax ? (; drift=k.drift_velocity) : (;)
    rest = (; kinetic_velocity=k.velocity, k.logaddexp, drift..., randomness...)
    # A `randomness` that has the name `target` gives its value, as it did.
    isdefined(rest, :target) && return (; target=value_and_gradient, rest...)
    NamedTuple{(:target, keys(rest)...)}((value_and_gradient, values(rest)...))
end

# A kept layout as a value for other sizes. `size_of` gives the number of
# entries of an axis here, and all values of one layout share one array of
# `made`. Numbers start at zero and flags at false.
function _nuts_sized(@nospecialize(x), size_of, made)
    x isa Number && return zero(x)
    x isa Union{Tuple,NamedTuple} && return map(v -> _nuts_sized(v, size_of, made), x)
    x isa _AxesLayout || return x
    T, dims = first(typeof(x).parameters), Tuple(Int[size_of(a) for a in x.axes])
    get!(() -> zeros(T, dims), made, (T, dims))
end

# The refusal of an axis that a state or an entry has no size for.
function _no_size(@nospecialize(axis))
    held = "a value that this NUTS method keeps has an axis "
    chain = "hold the field in a chain (`warmuphmc_method`, `fixed_dense_method`), which is built at its prototype"
    axis isa Symbol && return ArgumentError(held * "with one entry for each of the $axis, which this state does not have")
    axis isa _ArgumentAxis && return ArgumentError(held * "that follows the input `$(first(first(axis.of)))`, which an " *
        "extension added and which this entry does not read. Name an output that is computed from it")
    isnothing(axis.name) || return ArgumentError(held * "with as many entries as the input `$(axis.name)` says. A " *
        "NUTS state takes no size from a number that is given in `inputs`. Give an array of that size there and " *
        "start the field from it, as `zero(x)`, or " * chain)
    here, there = _with_tape(_NUTS_EXAMPLE), _with_tape(_NUTS_SECOND)
    both(n) = "($(here[n]) and $(there[n]))"
    ArgumentError(held * "of a size that a state cannot follow: $(axis.first) entries at the first example that a " *
        "method is built at, and $(axis.second) at the second. A state follows the dimension $(both(:dimension)), " *
        "the depth $(both(:max_depth)), the `2^depth` states of the longest trajectory $(both(:tape)), an axis of " *
        "an array given in `inputs`, and a number of entries that the text fixes. Give the field such a size, or " *
        chain)
end

# The names and layouts of the values that a NUTS method keeps for itself: all
# but its entry, the opaque values and the tape. Every array says what its axes
# follow (`_AxesLayout`).
function _nuts_kept(graph::MethodGraph)
    isnothing(graph.layouts) && throw(ArgumentError("this method was not built by a NUTS constructor"))
    Pair{Symbol,Any}[q.name => _with_axes(graph.layouts[q.name], graph.layouts[q.name], _single_axis)
        for q in graph.quantities if haskey(graph.layouts, q.name) && q.name ∉ _NUTS_OPAQUE]
end

# Those values for positions of length d and trees of at most `depth`
# doublings. `more` has further sizes by name (`transitions`, `directions`), and
# `inputs` the values given for the inputs that an extension added. With
# `only`, the values of those names alone.
function _nuts_workspace(graph::MethodGraph, d, depth; more::NamedTuple=(;), inputs::NamedTuple=(;), only=nothing)
    sizes = (; dimension=d, max_depth=depth, tape=1 << depth, more...)
    function size_of(@nospecialize(axis))::Int
        axis isa Int && return axis
        axis isa Symbol && haskey(sizes, axis) && return sizes[axis]
        axis isa _ArgumentAxis || throw(_no_size(axis))
        given = filter(a -> haskey(inputs, first(a)), axis.of)
        isempty(given) && throw(_added_missing(first(first(axis.of))))
        found = Int[size(_added_value(graph, name, inputs[name]), i) for (name, i) in given]
        allequal(found) || throw(DimensionMismatch(_one_size_said(graph, given, join(found, ", ", " and "))))
        first(found)
    end
    for (name, i, word) in _said_sizes(graph, keys(inputs))
        n = size(_added_value(graph, name, inputs[name]), i)
        n == sizes[word] || throw(DimensionMismatch(_axis_said(name, i, word, "$n there and not $(sizes[word])")))
    end
    made = Dict{Any,Any}()
    values = Dict{Symbol,Any}(n => _nuts_sized(x, size_of, made) for (n, x) in _nuts_kept(graph)
        if isnothing(only) || n in only)
    for h in graph.entry_held
        haskey(values, h.field) && haskey(inputs, h.input) || continue
        n = size(_added_value(graph, h.input, inputs[h.input]), h.axis)
        n == h.number || !h.follows && n in _sizes_in(values[h.field]) ||
            throw(DimensionMismatch(_held_said(graph, h, string(n))))
    end
    values
end
_sizes_in(@nospecialize(x)) = x isa AbstractArray ? collect(Int, size(x)) :
    x isa Union{Tuple,NamedTuple} ? reduce(vcat, map(_sizes_in, Tuple(x)); init=Int[]) : Int[]
# The refusal of an array that has another size than a field which keeps the size of the example. `:own` for the
# array gives a field that follows it the array's size, unless the build then goes by the caller's numbers
# (`_first_built`). Where `axes` has that word for an array already it may have gone so, and the graph does not say:
# the refusal then names the examples alone, which are a way out in both. A field keeps another number than 1 where
# the caller's arrays kept their sizes (`_second_layouts`), and the word helps there for an array that stands alone.
# One entry is kept there as any other number is: an example of two entries refuses a state of three again, so the
# refusal names the sizes that are given here and not an example with more entries.
function _held_said(graph::MethodGraph, h::_HeldSize, found="another number")
    own = any(words -> :own in words, values(graph.entry_axes)) ? nothing :
        _axes_text([h.input => ntuple(_ -> :own, ndims(_input_type(graph, h.input)))])
    whole, short = isnothing(h.said) ? ("the field `$(h.field)` of", "the field") : (h.said * " in", "the value")
    sized = "$short has the size of the array that a state is given"
    way = if h.number != 1 || h.follows && h.held
        "Build the method with examples of the sizes that are given here" * (!h.follows || isnothing(own) ? "" :
            ". If no text combines `$(h.input)` with another array, $own does it too, and $sized")
    elseif h.follows
        "Build the method with $(isnothing(own) ? "" : "$own, or with ")an example that has more entries there, and $sized"
    else
        "Give it one entry there, or as many as $short has"
    end
    "$whole this NUTS method keeps the size that it had at the examples given to its builder, where " *
        "axis $(h.axis) of the input `$(h.input)` had $(h.number) $(h.number == 1 ? "entry" : "entries"). The value given " *
        "here has $found there. $way"
end
# The checks of an entry for those of its arrays `names` that keep such a size: the refusal's words, and the numbers
# of which the axis of the argument has to have one. A number is an integer or one of `_entry_follows`.
function _entry_held(graph::MethodGraph, names, read)
    kept = Dict{Symbol,Any}(_nuts_kept(graph))
    allowed(h) = h.follows ? Any[h.number] : unique(Any[h.number; [_entry_follows(a, read) for a in _axes_in(kept[h.field])]])
    [(h, allowed(h)) for h in graph.entry_held if h.field in names && h.input in read]
end
_axes_in(@nospecialize(x)) = x isa _AxesLayout ? collect(Any, x.axes) :
    x isa Union{Tuple,NamedTuple} ? reduce(vcat, map(_axes_in, Tuple(x)); init=Any[]) : Any[]
# Of axes that a method takes for one size, for the refusal of values that have
# several there. The way out is `:own` for each, unless `axes` has that word
# already. An axis with that word is one size with another only where the build
# went by the caller's numbers (`_first_built`). It then ties every axis of
# that word, also one that no text combines, and the word parts no two axes
# that have one number in the examples. An example with another number does.
function _one_size_said(graph::MethodGraph, of, found="different numbers")
    axes_of(name) = ntuple(_ -> :own, ndims(_input_type(graph, name)))
    listed(these) = join(("axis $i of `$name`" for (name, i) in these), ", ", " and ")
    own = [a for a in of if get(get(graph.entry_axes, first(a), ()), last(a), nothing) === :own]
    another = "build the method with an example in which it has another number of entries"
    way = if !isempty(own)
        "`axes` says `:own` for $(listed(own)). A text of this method fits an axis with that word only at the number " *
            "of its example, so the build took the axes that have one number in the examples for one size. If no text " *
            "combines one of these with the others, $another"
    elseif any(words -> :own in words, values(graph.entry_axes))
        "If no text combines one of these with the others, $another"
    else
        "If no text combines them, give each a size of its own when the method is built, as " *
            _axes_text(Pair{Symbol,Tuple}[name => axes_of(name) for name in unique(map(first, of))])
    end
    "a value that this NUTS method keeps has the size of $(listed(of)): the examples that its builder was given have " *
        "one number of entries there. The values given here have $found. Give them one size. $way"
end
# The axes of the added inputs `names` that follow a size of the method because the caller of the builder said
# so (`axes=`): the name, the axis and the word. A value that is given later has to have that size.
_said_sizes(graph::MethodGraph, names) = Tuple{Symbol,Int,Symbol}[(name, i, word) for name in names
    for (i, word) in enumerate(get(graph.entry_axes, name, ())) if word !== :own]
_axis_said(name::Symbol, i::Int, word::Symbol, found="another number there") = "axis $i of the input `$name` has as many " *
    "entries as $(word === :dimension ? "the position" : "`max_depth` says"), as `axes` told the builder of this " *
    "method. The value given here has $found"
# What an axis follows, for an entry that makes the arrays itself: an integer,
# a size of one transition, or an axis of an argument. `read` are the added
# inputs that the entry has as arguments.
function _entry_follows(@nospecialize(axis), read)
    (axis isa Int || axis in (:dimension, :max_depth, :tape)) && return axis
    axis isa _ArgumentAxis || throw(_no_size(axis))
    given = filter(a -> first(a) in read, axis.of)
    isempty(given) ? throw(_no_size(axis)) : _ArgumentAxis(given)
end
# The axes of arguments that such an entry takes for one size, and has to
# compare: those that size one of the arrays `names`, which it makes.
function _entry_compares(graph::MethodGraph, names, read)
    found = Vector{Pair{Symbol,Int}}[]
    function visit(@nospecialize(x))
        x isa Union{Tuple,NamedTuple} && return foreach(visit, x)
        x isa _AxesLayout || return
        for a in x.axes
            of = a isa _ArgumentAxis ? _entry_follows(a, read).of : continue
            length(of) > 1 && of ∉ found && push!(found, of)
        end
    end
    foreach(((n, x),) -> n in names && visit(x), _nuts_kept(graph))
    found
end

# What each input of the resolved transition is at entry, for an entry that
# makes the workspace itself (`jax_nuts_source`, `nuts_cpp_source`): `name =>
# start` in the order of `inputs`. A start is the name of an argument of that
# entry, a number, `_Zeros`, or `_KeyStart`. The arguments are the chain state
# and the controls; the tape of a recording method is made inside.
const _NUTS_ARGUMENTS = (:key, :position, :logdensity, :gradient, :step_size, :inverse_mass, :control,
    :max_depth, :divergence_threshold)
const _NUTS_STREAM_ARGUMENTS = (keys(_NUTS_CHAIN)..., Base.tail(_NUTS_ARGUMENTS)...)
_nuts_arguments(graph::MethodGraph) = _nuts_from_stream(graph) ? _NUTS_STREAM_ARGUMENTS : _NUTS_ARGUMENTS
# An array of zeros. Each axis is one of `_entry_follows`.
struct _Zeros
    eltype::Type
    dims::Tuple
end
# What the randomness makes of the key is set before it is read, so its start
# only has to have the right form: the key itself (`:tree`), the key of a
# half's states (`:leaves`) or of its acceptance (`:doubling`).
struct _KeyStart
    role::Symbol
end
const _NUTS_KEY_STARTS = (; tree_key=_KeyStart(:tree), subtree_key=_KeyStart(:leaves), choice_key=_KeyStart(:doubling))
function _nuts_starts(graph::MethodGraph, inputs)
    T = eltype(_nuts_metric(graph))
    kept, added = Dict{Symbol,Any}(_nuts_kept(graph)), _nuts_added(graph, inputs)
    function start(@nospecialize(x))
        x isa Number && return zero(x)
        x isa Tuple && return map(start, x)
        x isa _AxesLayout && return _Zeros(first(typeof(x).parameters), map(a -> _entry_follows(a, added), x.axes))
        throw(ArgumentError("no entry value for a $(typeof(x)) of the NUTS workspace"))
    end
    own = _nuts_arguments(graph)
    Pair{Symbol,Any}[name => (name in own || name in added ? name :
            haskey(_NUTS_KEY_STARTS, name) ? _NUTS_KEY_STARTS[name] :
            name in _NUTS_TAPES ? _Zeros(T, name in (:leaf_positions, :leaf_gradients) ? (:tape, :dimension) : (:tape,)) :
            start(kept[name])) for name in inputs]
end

# The inputs that an extension added to a method (`inputs=` of its builder,
# kernel_extensions.jl), among the program inputs `inputs` of an entry that
# gives the names `known` itself, as arguments or made inside the call. The
# method keeps a layout for every value of its workspace and none for an input,
# so a name that is left and has no layout is such an input. An entry takes
# them as further arguments, behind its own and in the method's order.
function _added_inputs(graph::MethodGraph, inputs, known)
    isnothing(graph.layouts) && throw(ArgumentError("this method was not built by a NUTS constructor"))
    Tuple(name for name in inputs if name ∉ known && !haskey(graph.layouts, name))
end
# The type that an input had at the example which the method's builder was given. The graph keeps it for
# every entry (`MethodGraph.entry_types`), so it is there whether or not a kernel takes the input: a flag
# that a text reads as a bare condition has its type as an input that a kernel takes has. `nothing` for a
# method that was built without examples.
function _input_type(graph::MethodGraph, name::Symbol)
    types = graph.entry_types
    T = isnothing(types) ? nothing : get(types, name, nothing)
    T isa Type && T !== Any ? T : nothing
end
# The examples that a builder's caller gives for the inputs of an extension's
# own, as in `inputs=(; limit=0.5)`. A floating-point number, and an array of
# them, takes the method's floating-point type `T`, whatever precision it was
# written in: a method of single precision then has no double in it, in Julia,
# in JAX and in C++. An integer stays an integer and a flag a flag.
function _examples(::Type{T}, inputs) where {T}
    inputs isa NamedTuple || throw(ArgumentError(
        "`inputs` gives an example of every input that an extension adds, by name, as in `inputs=(; limit=0.5)`; " *
        "it is a `$(typeof(inputs))`"))
    map(x -> _example(T, x), inputs)
end
function _example(::Type{T}, @nospecialize(x)) where {T}
    x isa AbstractFloat && return convert(T, x)
    x isa AbstractArray{<:AbstractFloat} && return convert(AbstractArray{T}, x)
    x
end
# A value given for an input that an extension added, as an entry takes its own
# inputs (`T(step_size)`, `max_depth::Integer`). `T` is the type of the example
# that the method was built with, and says what the input takes:
#
#   - a floating-point number takes a real number, at the example's type;
#   - an integer takes an integer, and no floating-point number, whole or not;
#   - a flag takes a flag;
#   - an array of one of these takes an array of the same, with as many dimensions.
#
# Every other value is refused. The JAX entry refuses the same (`_JAX_ADDED`):
# it sees the kind of a traced value and not the value, which is why a whole
# floating-point number is no integer here either.
const _EXAMPLE_TAKES = "An input whose example is a floating-point number takes a real number, one whose example is " *
    "an integer takes an integer, and one whose example is a flag takes `true` or `false`; an array takes an array " *
    "of as many dimensions"
function _as_example(name::Symbol, T, @nospecialize(value))
    (isnothing(T) || value isa T) && return value
    E = T <: AbstractArray ? eltype(T) : T
    takes = E <: Bool ? Bool : E <: Integer ? Integer : E <: AbstractFloat ? Real : Number
    right = T <: AbstractArray ? value isa AbstractArray{<:takes} && ndims(value) == ndims(T) :
        T <: Number && value isa takes
    said = "the input `$name` of this method is a `$T`, as the example given to its builder was, and the value given here"
    right || throw(ArgumentError("$said is a `$(typeof(value))`. $(_EXAMPLE_TAKES)"))
    try
        convert(T, value)
    catch
        throw(ArgumentError("$said, `$(repr(value))`, cannot be converted to it. $(_EXAMPLE_TAKES)"))
    end
end
_added_value(graph::MethodGraph, name::Symbol, @nospecialize(value)) = _as_example(name, _input_type(graph, name), value)
_nuts_added(graph::MethodGraph, inputs) =
    _added_inputs(graph, inputs, (_nuts_arguments(graph)..., keys(_NUTS_KEY_STARTS)..., _NUTS_TAPES...))

# Every quantity's value, in the method's order, for a `prototypes` function
# that has made `values` of its own. What is missing there is an input that an
# extension added: the caller gives values for those as `inputs`, and names
# nothing else so.
#
# The entry and its prototypes take one list. An entry takes an added input as
# a further argument where its list of inputs has it (`_added_inputs`), and
# the prototypes ask for the same ones: those of the form's list for
# `outputs`, its own outputs. An added input is never assigned, so a step
# that reads it reads it at entry, whatever the outputs are, and it is asked
# for here. One that only an equation reads is read at entry where that
# equation's value is asked for: an entry made for other outputs can take it
# while the form's own does not. No value is asked for such an input, and one
# that the caller gives is kept, so that such an entry finds it among the
# prototypes. An input that no text reads is on no list; the builder refuses
# it (`_check_added`, kernel_extensions.jl). A method without extensions has
# every value already, and its list is not read.
function _all_values(method::MethodSpec, values::AbstractDict, inputs::NamedTuple, outputs)
    graph = method.graph
    added = Symbol[q.name for q in graph.quantities if !haskey(values, q.name)]
    taken = isempty(added) ? added : filter(in(_nuts_entry(method, outputs, true)), added)
    said = isempty(added) ? "no extension added an input to this method" :
        "the inputs that an extension added to this method are $(Tuple(added))"
    for name in keys(inputs)
        name in added || throw(ArgumentError("`inputs` names `$name`, and $said. `inputs` gives values for " *
            "those and for nothing else"))
    end
    for name in taken
        haskey(inputs, name) || throw(_added_missing(name))
    end
    for (name, value) in pairs(inputs)
        values[name] = _added_value(graph, name, value)
    end
    (; (q.name => values[q.name] for q in graph.quantities if haskey(values, q.name))...)
end
_added_missing(name::Symbol) = ArgumentError("this method has the input `$name`, which an extension added " *
    "(`inputs=` of its builder). Give a value for it here too, as `inputs=(; $name=...)`")
# What takes `names` from the prototypes `values` needs a value for each: the
# interpreter's state, which holds every source, and an entry made for outputs
# other than the form's own. The only value that prototypes can lack is that
# of an added input which the form's own entry does not take (`_all_values`),
# and the caller is asked for it by name, as for one that it does take.
function _with_added(values::NamedTuple, names)
    for name in names
        haskey(values, name) || throw(_added_missing(name))
    end
    values
end

# The target's joint result, and the kernel that computes it.
_nuts_joint(graph::MethodGraph) = only(dependencies(graph, :logdensity))
_nuts_target(graph::MethodGraph) = graph.quantities[graph.index[_nuts_joint(graph)]].kernel
# The type of the metric that the method's kinetic energy takes.
_nuts_metric(graph::MethodGraph) = graph.quantities[graph.index[:velocity]].kernel.types.metric

# The low-rank metric's entry arguments beside `inverse_mass`, and the derived
# value the phase point reads in its place (`_metric_groups`).
const _LOWRANK_ENTRY = (:metric_directions, :metric_variances)
const _LOWRANK_METRIC = :lowrank_metric
_nuts_metric_entry(metric) = metric === :lowrank ? (:inverse_mass, _LOWRANK_ENTRY...) : (:inverse_mass,)
_nuts_metric_of(graph::MethodGraph) = haskey(graph.index, _LOWRANK_METRIC) ? :lowrank : :diagonal

# The draw of a momentum scales it by `S^-½` along each low-rank direction
# (`_lowrank_momentum`), and the kinetic energy by `S` (`_lowrank_velocity`).
# The draw, the energy and the draw once more give back what they are applied to
# only where the columns of `U` are orthonormal, or zero where they are not
# used. With other columns a chain has another distribution than the target.
#
# For each column this applies the three to it and gives the relative error of
# what comes back: how far the variance of the momentum is from the metric's
# there. How much an error of the columns matters depends on `S`, about that
# error times the larger of `S` and `1 / S`. So this is asked and not a
# tolerance of the columns. `U c` stands for the vectors here, by their
# coefficients `c`, so the products `U'U` are all it needs. They are taken in
# double precision. It stands in the emitted entries too, so it is written on
# single elements.
@traceable function _momentum_errors(U, S)
    d = size(U, 1)
    k = size(U, 2)
    products = zeros(k, k)
    for j in 1:k
        for i in 1:j
            total = 0.0
            for n in 1:d
                total = total + convert(Float64, U[n, i]) * convert(Float64, U[n, j])
            end
            products[i, j] = total
            products[j, i] = total
        end
    end
    errors = zeros(k)
    moved = zeros(k)
    along = zeros(k)
    for j in 1:k
        if products[j, j] != 0.0
            for i in 1:k
                moved[i] = 0.0
            end
            moved[j] = 1.0
            for step in 1:4                      # the draw, the energy, the draw, and the length of what is left
                if step == 4
                    moved[j] = moved[j] - 1.0
                end
                for i in 1:k
                    total = 0.0
                    for n in 1:k
                        total = total + products[i, n] * moved[n]
                    end
                    along[i] = total
                end
                if step < 4
                    for i in 1:k
                        variance = convert(Float64, S[i])
                        scale = ifelse(step == 2, variance, 1.0 / sqrt(variance))
                        moved[i] = moved[i] + (scale - 1.0) * along[i]
                    end
                end
            end
            squared = 0.0
            for i in 1:k
                squared = squared + moved[i] * along[i]
            end
            errors[j] = sqrt(abs(squared) / products[j, j])
        end
    end
    errors
end
# What is allowed. The `Q` of a QR in single precision with variances between
# 1e-4 and 1e4 had 0.17 % for 3000 × 100 and 0.02 % for 1000 × 20, by a
# calculation in plain Julia.
const _MOMENTUM_ERROR = 0.01
function _check_directions(U::AbstractMatrix, S::AbstractVector)
    errors = _momentum_errors(U, S)
    all(errors .<= _MOMENTUM_ERROR) && return
    j = argmax(errors)
    products = [sum(Float64.(u) .* Float64.(view(U, :, j))) for u in eachcol(U)]
    others = maximum(abs, products[1:end .!= j]; init=0.0)
    throw(ArgumentError("the columns of metric_directions must be orthonormal, or zero where a direction is not used. " *
        "Along column $j the variance of the momentum is $(round(100errors[j]; sigdigits=2)) % off: its squared length is " *
        "$(products[j]), and its largest inner product with another column is $others. " *
        "`Matrix(qr(U).Q)[:, 1:k]` makes k independent columns orthonormal"))
end

# Checked values of the low-rank metric's entry arguments for positions of
# length `d`: `metric_directions` a d × k matrix with orthonormal or zero
# columns, `metric_variances` k positive finite variances. A metric other than
# `:lowrank` takes neither.
function _lowrank_prototypes(graph::MethodGraph, ::Type{T}, d, metric_directions, metric_variances) where {T}
    if _nuts_metric_of(graph) !== :lowrank
        metric_directions === nothing && metric_variances === nothing ||
            throw(ArgumentError("metric_directions and metric_variances need metric=:lowrank"))
        return (;)
    end
    metric_directions isa AbstractMatrix && metric_variances isa AbstractVector || throw(ArgumentError(
        "metric=:lowrank needs metric_directions (a d × k matrix) and metric_variances (a vector of length k)"))
    k = size(metric_directions, 2)
    size(metric_directions, 1) == d && length(metric_variances) == k || throw(DimensionMismatch(
        "metric_directions must be a $d × k matrix and metric_variances a vector of its k columns' variances"))
    U, S = convert(Matrix{T}, metric_directions), convert(Vector{T}, metric_variances)
    all(isfinite, U) && all(s -> isfinite(s) && s > 0, S) ||
        throw(ArgumentError("metric_directions must be finite and metric_variances positive and finite"))
    _check_directions(U, S)
    (; metric_directions=U, metric_variances=S)
end

# The emitted entry's checks of the low-rank metric's arguments: their shapes,
# and with `directions` what `_check_directions` asks. A C++ entry asks it once
# for a call. A kernel that another method binds leaves it out: that method may
# call it for every transition, or be emitted to JAX, where a check of values is
# a callback to the host in each compiled call. `_momentum_errors` is a name of
# the entry's module (`_portable_entry`).
function _lowrank_checks(graph::MethodGraph, d; directions::Bool)
    _nuts_metric_of(graph) === :lowrank || return quote end
    checks = quote
        if size(metric_directions, 1) != $d || size(metric_directions, 2) != length(metric_variances)
            throw(DimensionMismatch("metric directions must be a d × k matrix and metric variances a vector of length k"))
        end
    end
    directions && push!(checks.args, quote
        if !all(_momentum_errors(metric_directions, metric_variances) .<= $_MOMENTUM_ERROR)
            throw(ArgumentError("the columns of metric_directions must be orthonormal, or zero where a direction is not used"))
        end
    end)
    checks
end

# Every value a NUTS method could be given at entry: its sources, and the
# target's value and gradient at the start when they are `cached`.
function _nuts_sources(method::MethodSpec, cached)
    sources = Tuple(q.name for q in method.graph.quantities if q.kernel === nothing)
    cached ? (sources..., :logdensity, :gradient) : sources
end

# The entry of a NUTS method for `outputs`: of the values it could be given,
# those its schedule reads before it writes them on some path, and the outputs
# it does not write on every path. A loop may make no pass, so a value that is
# written only in a loop and read after it stays, and so does an array that is
# filled slice by slice, since a slice write reads its array. The schedule is
# the one before the steps that nothing uses are taken out: their inputs have
# to exist where they are scheduled (`_entry_reads`), so the method resolves
# with this entry: every other source is scratch, which `resolve_method`
# works out for itself.
_nuts_entry_list(method::MethodSpec, outputs, cached) = first(_nuts_entry_schedule(method, outputs, cached))
# The list, and the schedule it is read off. That schedule reads no entry value
# outside the list, so it is the schedule of a resolve with the list as well
# (`_KeptSchedule`, resolve_method.jl).
function _nuts_entry_schedule(method::MethodSpec, outputs, cached)
    foreach(n -> _require_quantity(method.graph, n), outputs)
    every = _nuts_sources(method, cached)
    foreach(n -> _require_quantity(method.graph, n), every)
    found = _resolve_schedule(method, every, outputs)
    flow = _flow!(IdDict{ResolvedInstruction,_ValueFlow}(), found.storage, found.body)
    live = _live_in(flow, Set{Symbol}(outputs))
    # An entry that a condition names, as the depth limit, is asked at every
    # call (`_check_entry`), though no step may read it, and `resolve_method`
    # refuses a resolve that leaves it out.
    union!(live, _condition_entries(method.graph))
    Tuple(n for n in every if n in live), _KeptSchedule(found.code, found.repeated, found.copies_alone)
end

# Reading the entry off the schedule takes a resolve, and callers ask for the
# list at every call of a transition. Keep the lists asked last. A list is
# kept under what its method is made of and not under the method, which holds
# the caller's target: the vector of the graph's quantities and the vector of
# the body's instructions, each by a reference that does not keep it alive,
# and the loops around those instructions. Two methods of one text have each
# their own vectors. A body of another form has no such name, and its entry
# is read off its schedule at every call.
#
# The schedule that a list was read off is kept with it, for the resolve that
# follows: `resolve_method(method; valid=nuts_inputs(method), outputs)` would
# schedule the method a second time, and takes this one (`_kept_schedule`).
# The schedule names quantities and holds the kernels of the method's
# statements. It holds neither of the two vectors, so a list still goes when
# its method does: at the next call for a list after the two vectors are
# collected, or when `_NUTS_ENTRIES_KEPT` newer lists have been asked.
#
# One lock is around the kept lists. A call for a list holds it while it
# schedules a method it has no list of, and a `resolve_method` takes it for
# the lookup (`_kept_schedule`), so on another thread it waits that long.
# The docstring of `nuts_inputs` says both to a caller.
struct _NutsEntry
    quantities::WeakRef
    instructions::WeakRef
    around::Tuple
    outputs::Tuple{Vararg{Symbol}}
    cached::Bool
    entry::Tuple{Vararg{Symbol}}
    schedule::_KeptSchedule
end
const _NUTS_ENTRIES = _NutsEntry[]
const _NUTS_ENTRIES_LOCK = ReentrantLock()
const _NUTS_ENTRIES_KEPT = 32
_body_identity(x::Sequence) = (x.instructions, ())
function _body_identity(x::Repeat)
    inner = _body_identity(x.body)
    isnothing(inner) ? nothing : (inner[1], (:repeat, x.count, x.index, inner[2]...))
end
_body_identity(::MethodInstruction) = nothing
function _nuts_entry(method::MethodSpec, outputs::Tuple{Vararg{Symbol}}, cached::Bool)
    identity = _body_identity(method.body)
    isnothing(identity) && return _nuts_entry_list(method, outputs, cached)
    instructions, around = identity
    quantities = method.graph.quantities
    lock(_NUTS_ENTRIES_LOCK) do
        filter!(e -> !isnothing(e.quantities.value) && !isnothing(e.instructions.value), _NUTS_ENTRIES)
        i = findfirst(e -> e.quantities.value === quantities && e.instructions.value === instructions &&
            e.around === around && e.outputs === outputs && e.cached === cached, _NUTS_ENTRIES)
        if isnothing(i)
            entry, schedule = _nuts_entry_schedule(method, outputs, cached)
            length(_NUTS_ENTRIES) < _NUTS_ENTRIES_KEPT || popfirst!(_NUTS_ENTRIES)
            push!(_NUTS_ENTRIES, _NutsEntry(WeakRef(quantities), WeakRef(instructions), around, outputs, cached, entry, schedule))
            return entry
        end
        found = _NUTS_ENTRIES[i]
        # The list asked last is the last to go.
        i == lastindex(_NUTS_ENTRIES) || push!(_NUTS_ENTRIES, popat!(_NUTS_ENTRIES, i))
        found.entry
    end
end
# The schedule that the list `valid` of this method was read off, for these
# outputs, if that list is kept. A resolve asks at every call, with lists of
# every length, so the two lists are `@nospecialize` and are compared as they
# are, by `===`: a kept list is one that `_nuts_entry` gave out, in its order.
# With a list for either value of `cached` the schedule is one for `valid`.
Base.@nospecializeinfer function _kept_schedule(method::MethodSpec, @nospecialize(valid::Tuple), @nospecialize(outputs::Tuple))
    identity = _body_identity(method.body)
    isnothing(identity) && return nothing
    instructions, around = identity
    quantities = method.graph.quantities
    lock(_NUTS_ENTRIES_LOCK)
    try
        for e in _NUTS_ENTRIES
            e.quantities.value === quantities && e.instructions.value === instructions && e.around === around &&
                e.outputs === outputs && e.entry === valid && return e.schedule
        end
        return nothing
    finally
        unlock(_NUTS_ENTRIES_LOCK)
    end
end
"""
    nuts_inputs(method; cached=true, outputs=nuts_outputs(method))

Ordered arguments to resolve_method for a NUTS transition: the values the
transition reads at entry, in the order of the method's sources, then the
target's `logdensity` and `gradient` at the start when `cached`. These are
the chain state and the controls (`key`, or `chain_key` and `transition` with
a stream, then `position`, `inverse_mass`, `control`, `step_size`,
`max_depth`, `divergence_threshold`) and what the schedule cannot show to be
written first: the arrays of the runs that wait, which the method fills one
height at a time (`pending_...`). The other names follow the sampler's text
and can change with it. Take the names from this list and their values from
[`reactive_nuts_prototypes`](@ref).

Every other source of the method is workspace that it writes before it reads
it. It needs no entry value and no call lists it:
`resolve_method(method; valid=nuts_inputs(method), outputs=nuts_outputs(method))`
resolves the transition. Its layouts come from the prototypes, which name
every value of the method. The list is for `nuts_outputs(method)` or any part
of them; a resolve for another output that reads more at entry is refused with
the name of the source it reads.

`outputs` names what the resolve is for, where that is more than the
method's own outputs: a field of an observer, as in
`outputs = (nuts_outputs(method)..., :visited)`. The list is then the entry
for those outputs, `resolve_method(method; valid=nuts_inputs(method; outputs), outputs)`
resolves, and the list has the field where a call reads it as it was left.

A caller that lists every source as `valid` instead, as this function did
before, still gets the same program: an entry value the method does not read
is checked against its example at each call and not used.

The list is read off a schedule of the method, which takes as long as a
resolve. So the 32 lists asked last are kept, of this function,
[`nuts_segment_inputs`](@ref) and [`nuts_advance_inputs`](@ref) together, each
with its schedule. A second call for the same method returns the kept list,
and `resolve_method` with that list and the outputs it was read for takes the
kept schedule and does not schedule the method again. The builders of a text
fill the same 32 places, each with the list for the outputs it is asked:
[`jax_nuts_source`](@ref), and the C++ sources, headers and kernels of a
transition and of a segment ([`nuts_cpp_source`](@ref),
[`nuts_segment_cpp_source`](@ref), [`nuts_transition_kernel`](@ref),
[`nuts_segment_kernel`](@ref)).
- **What a kept list keeps alive:** the kernels of the method's statements,
  each with what it captured. It keeps neither the method nor its graph, and
  so not the target, which is the kernel of an equation. It goes at the next
  call for a list after the method is collected, or when 32 newer lists have
  been asked.
- **The lock:** the kept lists are behind one lock. A call for the list of a
  method that has none kept holds it while it schedules the method, and
  `resolve_method` takes it once at its start. A resolve on another thread
  waits for that long.
"""
nuts_inputs(method::MethodSpec; cached=true, outputs=nuts_outputs(method)) =
    _nuts_entry(method, Tuple(outputs), cached)

_nuts_end(side) = map(n -> Symbol(side, :_, n), (:position, :momentum, :logdensity, :gradient))

"""
Selected chain state, transition diagnostics, endpoints, and optional leaf tape. A method with a stream has
`transition` last, the number of the chain's next transition.
"""
function nuts_outputs(method::MethodSpec)
    common = (:position, :logdensity, :gradient, :energy, :momentum0, :n_states, :depth,
        :num_doublings, :diverged, :turning, :acceptance_rate, _nuts_end(:left)..., _nuts_end(:right)...)
    recorded = haskey(method.graph.index, :leaf_weights) ? (common..., _NUTS_TAPES...) : common
    _nuts_from_stream(method.graph) ? (recorded..., :transition) : recorded
end

# A keyword that the caller left out, where every value is one that they may give.
struct _NotGiven end
# What names the draws of a call, checked for the randomness of the method. The
# caller supplies them under a name of the entry's, `own`: the `key` of one
# transition, the `variates` of a run or the `normals` of a search. With a
# stream they are named by the chain's key and the number of a transition,
# which the entry calls `number`. A search has a place of its own in the chain
# and no number. Each is refused by name where the method takes the other.
const _DRAWS_GIVEN = (; key="the `key` of one transition", variates="the caller's `variates`",
    normals="the caller's `normals`")
function _nuts_draws_given(graph::MethodGraph, own::Pair{Symbol}, @nospecialize(chain_key),
        number::Union{Pair{Symbol},Nothing}=nothing)
    name, given = own
    counted, at = isnothing(number) ? (nothing, nothing) : number
    if !_nuts_from_stream(graph)
        isnothing(chain_key) && isnothing(at) || throw(ArgumentError(
            (isnothing(counted) ? "`chain_key` names" : "`chain_key` and `$counted` name") *
            " the draws of a method with a stream (`nuts_randomness(:stream)`), and this method takes " *
            _DRAWS_GIVEN[name]))
        given isa _NotGiven && throw(UndefKeywordError(name))
        return NamedTuple{(name,)}((given,))
    end
    needs = isnothing(counted) ? "give the chain's key, one integer for each chain, as in `chain_key=17`" :
        "give the chain's key, one integer for each chain, and the number of its next transition, as in " *
        "`chain_key=17, $counted=1`"
    given isa _NotGiven || throw(ArgumentError("this method makes its random numbers itself, from a stream " *
        "(`nuts_randomness(:stream)`), so it takes no `$name`: $needs"))
    isnothing(chain_key) && throw(ArgumentError("this method draws from a stream (`nuts_randomness(:stream)`): $needs"))
    root = _stream_root(:chain_key, chain_key)
    isnothing(counted) && return (; chain_key=root)
    NamedTuple{(:chain_key, counted)}((root, _stream_number(counted, isnothing(at) ? 1 : at)))
end

# The depth limits that an entry of NUTS takes. With a limit of 0 a transition
# would take no step: it could not move, and its acceptance rate would be 0/0.
const _NUTS_DEPTHS = 1:(8sizeof(Int) - 2)
const _NUTS_DEPTH_REFUSAL = "max_depth must be in $_NUTS_DEPTHS"
_nuts_depth(max_depth) = max_depth in _NUTS_DEPTHS ? Int(max_depth) : throw(ArgumentError(_NUTS_DEPTH_REFUSAL))

"""
    reactive_nuts_prototypes(method; key, position, control, step_size, inverse_mass,
        max_depth=10, divergence_threshold=1000, logdensity=nothing, gradient=nothing,
        tree_key=..., subtree_key=..., choice_key=..., inputs=(;))
    reactive_nuts_prototypes(method; chain_key, transition=1, position, ...)

Named entry values and shape exemplars for every intermediate, constructed without
evaluating the target or drawing randomness. A diagonal inverse mass is a vector,
a dense inverse mass is a symmetric positive definite matrix. Array prototypes
are borrowed and can share storage. Record-enabled methods use a fixed tape of
2^max_depth entries. The subtrees that wait to be joined are kept in arrays of
shape (max_depth, length(position)), and `max_depth` is at least 1. `inputs` gives a value for every input
that an extension added to the method, by name, as in `inputs=(; limit=0.5)`:
it is taken at the type of the builder's example, and a value of another kind
is refused.

A method with a stream (`nuts_randomness(:stream)`) takes `chain_key`, the
integer that names the chain, and `transition`, the number of the transition
that the call makes, in place of `key`. A chain counts its transitions from 1.
The method returns the number one higher, so a state that runs again makes the
chain's next transition.
"""
function reactive_nuts_prototypes(method::MethodSpec; key=_NotGiven(), chain_key=nothing, transition=nothing,
        position, control, step_size, inverse_mass, max_depth::Integer=10, divergence_threshold=1000,
        logdensity=nothing, gradient=nothing, tree_key=key, subtree_key=nothing, choice_key=nothing,
        inputs::NamedTuple=(;))
    graph = method.graph
    draws = _nuts_draws_given(graph, :key => key, chain_key, :transition => transition)
    # A method with a stream writes the transition's key before it reads it.
    key = first(draws)
    tree_key isa _NotGiven && (tree_key = key)
    metric_type = _nuts_metric(graph)
    T = eltype(metric_type)
    position isa AbstractVector{T} || throw(ArgumentError("position must be a vector of $T"))
    d = length(position)
    d > 0 || throw(ArgumentError("NUTS requires a nonempty position"))
    depth = _nuts_depth(max_depth)
    expected = metric_type <: AbstractVector ? (d,) : (d, d)
    size(inverse_mass) == expected || throw(DimensionMismatch("inverse_mass must have shape $expected"))
    mass = convert(metric_type, inverse_mass)
    good_mass = all(isfinite, mass) && (mass isa Vector ? all(>(0), mass) :
        LinearAlgebra.issymmetric(mass) && LinearAlgebra.isposdef(mass))
    good_mass || throw(ArgumentError("inverse_mass must be positive definite"))
    dt, threshold = T(step_size), T(divergence_threshold)
    isfinite(dt) && dt > 0 && threshold >= 0 ||
        throw(ArgumentError("positive finite step_size and nonnegative divergence_threshold required"))
    (logdensity === nothing) == (gradient === nothing) ||
        throw(ArgumentError("supply logdensity and gradient together"))
    gradient === nothing || size(gradient) == (d,) || throw(DimensionMismatch("gradient"))
    values = _nuts_workspace(graph, d, depth; inputs)
    value = logdensity === nothing ? zero(T) : T(logdensity)
    grad = gradient === nothing ? values[:gradient] : convert(Vector{T}, gradient)
    injected = key isa Tuple{AbstractVector, AbstractVector{Bool}, AbstractVector, AbstractVector}
    if injected
        size(key[1]) == (d,) && length(key[2]) >= depth && length(key[3]) >= (1 << depth) - 1 &&
            length(key[4]) >= depth || throw(DimensionMismatch("injected NUTS tape is too short"))
        all(u -> 0 <= u < 1, key[3]) && all(u -> 0 <= u < 1, key[4]) ||
            throw(ArgumentError("injected uniforms must be in [0, 1)"))
        eltype(key[1]) === T || throw(ArgumentError("injected momentum must have element type $T"))
    end
    sub = subtree_key === nothing ? (injected ? (key[3], 1) : key) : subtree_key
    choice = choice_key === nothing ? (injected ? zero(eltype(key[4])) : key) : choice_key
    haskey(graph.index, :leaf_weights) && merge!(values, pairs(_nuts_tape(T, 1 << depth, d)))
    merge!(values, graph.implicit, pairs((; key, draws..., tree_key, subtree_key=sub, choice_key=choice,
        position=convert(Vector{T}, position), control, step_size=dt, inverse_mass=mass,
        max_depth=depth, divergence_threshold=threshold, logdensity=value, gradient=grad)))
    values[_nuts_joint(graph)] = (value, grad)
    # With the entry values of the method's extensions: those its entry takes.
    _all_values(method, values, inputs, nuts_outputs(method))
end

"""
Initialize the interpreter. Supplying logdensity and gradient reuses both. The
state keeps its own copy of the gradient, which may be an array that the target
fills again at its next call.
"""
function reactive_nuts_state(method::MethodSpec; logdensity=nothing, gradient=nothing, kwargs...)
    # The interpreter's state holds a value for every source, so it asks for
    # every input that an extension added, also for one that only an equation
    # reads, which the prototypes do not ask for.
    inputs = _nuts_sources(method, logdensity !== nothing)
    # A known gradient may be the target's own array. The state keeps its own copy of what the target returns
    # to it (`_kept`, state.jl), and so of what a caller hands it in place of that. The copy is made here and
    # not in `reactive_nuts_prototypes`, whose values a compiled entry copies for itself.
    gradient = _mapped_own(gradient)
    values = _with_added(reactive_nuts_prototypes(method; logdensity, gradient, kwargs...), inputs)
    MethodState(method.graph; (n => getproperty(values, n) for n in inputs)...)
end
