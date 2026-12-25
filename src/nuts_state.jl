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
function _nuts_source(::Type{T}, metric, record; chain=(;), inputs=(;), added=(;), hints=(;)) where {T}
    d, depth = _NUTS_EXAMPLE
    q = zeros(T, d)
    key = isempty(chain) ? nothing : zero(Int64)
    tape = record ? _nuts_tape(T, 1 << depth, d) : (;)
    entry = (; step_size=one(T), max_depth=depth, divergence_threshold=one(T), tape...)
    results = (; kinetic_velocity=q, drift_velocity=q, momentum0=q, tree_key=key, subtree_key=key,
        choice_key=key, forward=false, take=false)
    source = _phase_source(T, metric; before=(; key, chain...), inputs=merge(entry, inputs),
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
function _phase_source(::Type{T}, metric; before=(;), inputs=(;), hints=(;)) where {T}
    d, k = _NUTS_EXAMPLE.dimension, _NUTS_EXAMPLE.directions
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

# A kept layout as a value for other sizes. `sizes` maps each size of the
# example to its size here, and all values of one layout share one array of
# `made`. Numbers start at zero and flags at false.
function _nuts_sized(@nospecialize(x), sizes, made)
    x isa Number && return zero(x)
    x isa Union{Tuple,NamedTuple} && return map(v -> _nuts_sized(v, sizes, made), x)
    x isa _ArrayLayout || return x
    T, dims = first(typeof(x).parameters), map(n -> _nuts_size(sizes, n), x.dims)
    get!(() -> zeros(T, dims), made, (T, dims))
end
# The size here of an axis that has `n` entries at the example. An axis is read by that number alone, so
# the refusal says the number it met and the numbers that are read: whatever the text of an observer
# computed the size from, a number that is none of them has no size of the state to follow.
_nuts_size(sizes, n) = get(sizes, n) do
    d, depth = _NUTS_EXAMPLE.dimension, _NUTS_EXAMPLE.max_depth
    further = sort!(Int[k for k in keys(sizes) if k ∉ (1, d, depth, 1 << depth)])
    throw(ArgumentError("a value that this NUTS method keeps has an axis of $n entries at the example the method " *
        "was built at. A NUTS state reads an axis by its number of entries at that example and follows three " *
        "sizes: $d entries are the dimension, $depth the depth and $(1 << depth) the `2^depth` states of the " *
        "longest trajectory" * (isempty(further) ? "" :
            " (this method's state follows $(join(further, " and ")) entries too, for sizes of its own)") *
        ". An axis of 1 stays 1. $n is none of these, so a field of an observer with such an axis is refused here, " *
        "whether its text takes the size from a fixed number or from a value given in `inputs`. Give the field one " *
        "of the three sizes, or hold it in a chain (`warmuphmc_method`, `fixed_dense_method`), which is built at " *
        "its prototype"))
end

# The names and layouts of the values that a NUTS method keeps for itself: all
# but its entry, the opaque values and the tape.
function _nuts_kept(graph::MethodGraph)
    isnothing(graph.layouts) && throw(ArgumentError("this method was not built by a NUTS constructor"))
    Pair{Symbol,Any}[q.name => graph.layouts[q.name] for q in graph.quantities
        if haskey(graph.layouts, q.name) && q.name ∉ _NUTS_OPAQUE]
end

# Those values for positions of length d and trees of at most `depth`
# doublings. `more` maps further sizes of the example. With `only`, the values
# of those names alone.
function _nuts_workspace(graph::MethodGraph, d, depth, more::Pair{Int,Int}...; only=nothing)
    # An axis of 2^max_depth has one entry per state of the longest trajectory,
    # as the tape has and as an observer's array may have.
    sizes = Dict{Int,Int}(1 => 1, _NUTS_EXAMPLE.dimension => d, _NUTS_EXAMPLE.max_depth => depth,
        1 << _NUTS_EXAMPLE.max_depth => 1 << depth, more...)
    made = Dict{Any,Any}()
    Dict{Symbol,Any}(n => _nuts_sized(x, sizes, made) for (n, x) in _nuts_kept(graph)
        if isnothing(only) || n in only)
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
# An array of zeros. Each axis is `:dimension`, `:max_depth`, `:tape` (the
# 2^max_depth rows of the tape) or a number.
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
    kept = Dict{Symbol,Any}(_nuts_kept(graph))
    axis(n) = n == _NUTS_EXAMPLE.dimension ? :dimension : n == _NUTS_EXAMPLE.max_depth ? :max_depth :
        n == 1 << _NUTS_EXAMPLE.max_depth ? :tape : n == 1 ? 1 : _nuts_size(Dict{Int,Int}(), n)
    function start(@nospecialize(x))
        x isa Number && return zero(x)
        x isa Tuple && return map(start, x)
        x isa _ArrayLayout && return _Zeros(first(typeof(x).parameters), map(axis, x.dims))
        throw(ArgumentError("no entry value for a $(typeof(x)) of the NUTS workspace"))
    end
    added, own = _nuts_added(graph, inputs), _nuts_arguments(graph)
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

# Checked values of the low-rank metric's entry arguments for positions of
# length `d`: `metric_directions` a d × k matrix, `metric_variances` k positive
# finite variances. A metric other than `:lowrank` takes neither.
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
    (; metric_directions=U, metric_variances=S)
end

# The emitted entry's shape check of the low-rank metric's arguments.
_lowrank_checks(graph::MethodGraph, d) = _nuts_metric_of(graph) === :lowrank ? quote
    if size(metric_directions, 1) != $d || size(metric_directions, 2) != length(metric_variances)
        throw(DimensionMismatch("metric directions must be a d × k matrix and metric variances a vector of length k"))
    end
end : quote end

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
    # An entry whose size or type decided a branch when the method was built is
    # asked at every call (`_check_entry`), though no step may read it, and
    # `resolve_method` refuses a resolve that leaves it out.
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
height at a time (`pending_...`), and the two sums of a half (`half_weight`,
`half_accept`), which it writes in a loop and reads after it. The other names
follow the sampler's text and can change with it. Take the names from this
list and their values from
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
shape (max_depth, length(position)). `inputs` gives a value for every input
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
    0 <= max_depth < 8sizeof(Int) - 1 || throw(ArgumentError("max_depth exceeds the integer tree capacity"))
    depth = Int(max_depth)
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
    values = _nuts_workspace(graph, d, depth)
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

"""Initialize the interpreter. Supplying logdensity and gradient reuses both."""
function reactive_nuts_state(method::MethodSpec; logdensity=nothing, gradient=nothing, kwargs...)
    # The interpreter's state holds a value for every source, so it asks for
    # every input that an extension added, also for one that only an equation
    # reads, which the prototypes do not ask for.
    inputs = _nuts_sources(method, logdensity !== nothing)
    values = _with_added(reactive_nuts_prototypes(method; logdensity, gradient, kwargs...), inputs)
    MethodState(method.graph; (n => getproperty(values, n) for n in inputs)...)
end
