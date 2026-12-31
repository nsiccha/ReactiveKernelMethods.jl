import Random, LinearAlgebra

"""A resolved single-chain transition and its example physical inputs.

`run!(sampler; inputs...)` interprets one step. For repeated native steps,
call `p = prepare_julia(sampler)`, then `transition!(p; inputs...)`.
After `using ReactiveKernelsJAX`, `jax_source(sampler)` emits a module with the same positional `INPUTS` and
`OUTPUTS`; `jax_source(sampler; data = (...))` takes the entry inputs it names,
which stay the same for every call of a run, through the module's
`prepare_data` instead (see `jax_source(::ResolvedMethod)`), and
`prepare_julia(sampler; data = (...))` takes them with other array lengths
than their examples; `cpp_source(sampler)` and `cpp_header(sampler)` name the result
record's fields `rk_<output>` by the same outputs. Injection of the random
variates makes each transition replayable on either backend. Supplying a new position or control at a cached entry
also requires its corresponding cached target outputs.

For Metropolis–Hastings and both HMC variants, supply one noise or momentum
component per position coordinate. A cached gradient has the same requirement.
Julia checks entry arguments before drawing from an RNG. Errors during the
step, including target and proposal errors, can still advance it.
"""
struct SamplerTransition{Names,P,I,O,F,R,C}
    method::MethodSpec
    program::ResolvedMethod
    exemplars::P
    inputs::I
    outputs::O
    gradient::Union{Symbol,Nothing}
    draw::F
    random_inputs::R
    # What an entry must hold beyond its layout: `check(entry)` throws for an entry that the method refuses, or
    # `nothing` for a method that asks nothing (`_checks_entry`).
    check::C
end

# The entry examples are also the values of omitted entry inputs, so a
# transition keeps them. Every other array exemplar describes only a layout:
# the transition keeps its element type and size and allocates an exemplar
# where a layout is consumed (preparation, emission, interpretation). A
# compiled or prepared transition then holds no dense copy of each quantity
# it computes. Leaves shared with the entry stay shared.
struct _ArrayLayout{T,N}
    dims::NTuple{N,Int}
end

_compact_exemplar(x, shared) = x
_compact_exemplar(x::Array{T,N}, shared) where {T,N} =
    isbitstype(T) && !(x in shared) ? _ArrayLayout{T,N}(size(x)) : x
function _compact_exemplar(x::LinearAlgebra.Cholesky{T,Matrix{T}}, shared) where T
    factors = _compact_exemplar(x.factors, shared)
    factors isa _ArrayLayout ? _CholeskyLayout(factors, x.uplo, x.info) : x
end
_compact_exemplar(x::Union{Tuple,NamedTuple}, shared) = map(v -> _compact_exemplar(v, shared), x)

_exemplar(x) = x
_exemplar(x::_ArrayLayout{T,N}) where {T,N} = T <: Number ? zeros(T, x.dims) : Array{T,N}(undef, x.dims)
_exemplar(x::_CholeskyLayout) = LinearAlgebra.Cholesky(_exemplar(x.factors), x.uplo, x.info)
_exemplar(x::Union{Tuple,NamedTuple}) = map(_exemplar, x)

function _array_leaves!(leaves, x)
    if x isa AbstractArray
        push!(leaves, x)
    elseif x isa LinearAlgebra.Cholesky
        push!(leaves, x.factors)
    elseif x isa Union{Tuple,NamedTuple}
        foreach(v -> _array_leaves!(leaves, v), x)
    end
    leaves
end

function _compact_exemplars(prototypes::NamedTuple{names}, entry) where names
    shared = _array_leaves!(Base.IdSet{Any}(), entry)
    NamedTuple{names}(map(n -> haskey(entry, n) ? prototypes[n] : _compact_exemplar(prototypes[n], shared), names))
end

"""The transition's exemplars, with an allocated array for each layout it keeps."""
@inline function Base.getproperty(s::SamplerTransition, name::Symbol)
    name === :prototypes && return _exemplar(getfield(s, :exemplars))
    getfield(s, name)
end
Base.propertynames(s::SamplerTransition, private::Bool=false) = (fieldnames(typeof(s))..., :prototypes)

# Emission selects and names outputs by the transition's public names, as the
# native result and `jax_source` do; a free update's exported locals are
# internal slots of the program, matched to those names by position.
function _sampler_emission(s::SamplerTransition{Names}; outputs=Names, kwargs...) where Names
    selected = _name_tuple(outputs)
    slots = map(selected) do n
        i = findfirst(==(n), Names)
        isnothing(i) && throw(ArgumentError("unknown output $n; select among $(Names)"))
        s.outputs[i]
    end
    (; outputs=slots, output_names=selected, kwargs...)
end
resolved_procedure(s::SamplerTransition; kwargs...) = resolved_procedure(s.program,s.prototypes; _sampler_emission(s; kwargs...)...)
resolved_kernel(s::SamplerTransition; kwargs...) = resolved_kernel(s.program,s.prototypes; _sampler_emission(s; kwargs...)...)
function cpp_source(s::SamplerTransition; kwargs...)
    _need_back_end(:cpp, :cpp_source)
    cpp_source(s.program, s.prototypes; _sampler_emission(s; kwargs...)...)
end
function cpp_header(s::SamplerTransition; kwargs...)
    _need_back_end(:cpp, :cpp_header)
    cpp_header(s.program, s.prototypes; _sampler_emission(s; kwargs...)...)
end

_sampler_binding(name, @nospecialize(f::Union{_MethodKernel,_KernelRoutine,_KernelLayer,_ConfiguredState})) = f
function _sampler_binding(name, spec::ReactiveKernels.KernelSpec)
    outputs = Tuple(getfield(spec, :want_names))
    want = length(outputs) == 1 ? only(outputs) : outputs
    PureKernel(spec; have=Tuple(getfield(spec, :have_names)), want)
end
function _sampler_binding(name, f)
    f isa _KernelState && _state_as_kernel(f, "`bindings` gives `$name` a state, and takes a function or a kernel there")
    BlackBoxKernel(name; native=NativeBinding(f))
end
# The kernels of `bindings` under their names. A loop over the names makes them:
# a generator's type holds the type of what it walks, which is `bindings`.
Base.@nospecializeinfer function _sampler_bindings(@nospecialize(bindings::NamedTuple))
    names = fieldnames(typeof(bindings))
    kernels = Any[]
    for name in _julia_names(names)
        push!(kernels, _sampler_binding(name, getfield(bindings, name)))
    end
    NamedTuple{names}((kernels...,))
end

function _sampler_transition(method, prototypes::NamedTuple, inputs, outputs; gradient=nothing, draw=nothing,
        random_inputs=nothing, names=outputs, cache_mode=:static, hinted=(), listed=nothing)
    method = _choose_producers(_before_copies(method, inputs, outputs), inputs, outputs)
    locals = Tuple(q.name for q in method.graph.quantities if isnothing(q.kernel) && q.name ∉ inputs)
    arrays = Set{Symbol}(n for (n, x) in pairs(prototypes) if x isa AbstractArray)
    program = resolve_method(method; valid=inputs, outputs, locals, cache_mode, arrays)
    prototype = _Prototypes(prototypes)
    _check_number_types(program, prototype, listed)
    _check_returned_types(program, prototype, gradient, hinted)
    entry = NamedTuple{inputs}(prototypes)
    exemplars = _compact_exemplars(prototypes, entry)
    SamplerTransition{names,typeof(exemplars),typeof(entry),typeof(outputs),typeof(draw),typeof(random_inputs),
        Nothing}(method, program, exemplars, entry, outputs, gradient, draw, random_inputs, nothing)
end

# What the entry of a call is held to by a transition of `_checks_entry`. Each array that the method sizes its
# results by has the axes that it had where the method was built, and the refusal names the input. `settings(entry)`
# then gets the entry by name, the values of the call over those of the build, and throws for an entry that the
# method refuses. Last, each number of `numbers`, which holds the build's, takes the type that it has there. The
# check returns the entry that the call runs on.
struct _EntryCheck{F,A<:NamedTuple,N<:NamedTuple}
    settings::F
    axes::A
    numbers::N
end
@inline function (check::_EntryCheck)(entry)
    _hold_axes(check.axes, entry)
    check.settings(entry)
    NamedTuple{keys(entry)}(resolved_inputs(entry, _numbers_as_built(check.numbers, entry)))
end
_any_settings(entry) = nothing
function _built_axes(inputs::NamedTuple, sized::Tuple{Vararg{Symbol}})
    for name in sized
        haskey(inputs, name) && getfield(inputs, name) isa AbstractArray ||
            throw(ArgumentError("$name is no array among the inputs of the transition"))
    end
    NamedTuple{sized}(map(name -> axes(getfield(inputs, name)), sized))
end
@inline _hold_axes(::NamedTuple{()}, entry) = nothing
@inline function _hold_axes(built::NamedTuple{names}, entry) where names
    name = first(names)
    value = getfield(entry, name)
    !(value isa AbstractArray) || axes(value) == getfield(built, 1) ||
        _refuse_axes(name, axes(value), getfield(built, 1))
    _hold_axes(Base.tail(built), entry)
end
@noinline _refuse_axes(name, given, built) = throw(DimensionMismatch(
    "`$name` has the axes $given, and the method is built for the axes $built; build a method for each size"))

# The numbers of a call in the types of the build, as a constructor converts its keywords: any real number where the
# build has a floating-point number, and any integer where it has an integer. So `first_step = 1` is the step of
# length one in both ways of running, and a method for `Float32` computes in `Float32` whatever the call writes.
@generated function _numbers_as_built(built::NamedTuple{names}, entry) where names
    values = map(name -> :(_number_as_built($(QuoteNode(name)), getfield(built, $(QuoteNode(name))),
        getfield(entry, $(QuoteNode(name))))), names)
    :(NamedTuple{$names}(($(values...),)))
end
@inline _number_as_built(name, ::T, value::Real) where {T<:AbstractFloat} = T(value)
@inline _number_as_built(name, ::T, value::Integer) where {T<:Integer} = T(value)
@noinline _number_as_built(name, ::T, value) where T = throw(ArgumentError(
    "`$name` is $(repr(value)), of type $(typeof(value)), and the method takes $(T <: Integer ? "an integer" :
        "a real number") there"))

# The transition that holds the entry of every call to `settings` and the arrays named in `sized` to the build's axes
# (`_EntryCheck`). A constructor that calls the same function on its keywords then refuses at a call what it refuses
# where the method is built, in the same words. `sized` names the arrays that the method sizes its results by, as a
# position: the interpreter runs a method on the storage of the build, so without their axes it takes one of another
# length and returns a result that is partly the build's. An array that the method only hands on, as a control that
# goes to the target, is not named there: `prepare_julia(method; data)` lets a call give it at another length.
# `numbers` names the settings that the constructor converts, and a call then converts them too
# (`_numbers_as_built`). The check runs before a key is taken from a generator, and before compiled Julia holds the
# layout to the build.
function _checks_entry(s::SamplerTransition{Names}, settings=_any_settings; sized::Tuple{Vararg{Symbol}}=(),
        numbers::Tuple{Vararg{Symbol}}=()) where Names
    exemplars = getfield(s, :exemplars)
    check = _EntryCheck(settings, _built_axes(s.inputs, sized), NamedTuple{numbers}(s.inputs))
    SamplerTransition{Names,typeof(exemplars),typeof(s.inputs),typeof(s.outputs),typeof(s.draw),
        typeof(s.random_inputs),typeof(check)}(s.method, s.program, exemplars, s.inputs, s.outputs, s.gradient,
        s.draw, s.random_inputs, check)
end

# What a transition of `_checks_entry` asks of the names that a call gave, `updates`, where its entry alone cannot
# say it: that two inputs come together. The settings of the transition say it, by a method of this function for
# their type, and a transition without one is asked nothing. It is asked after the entry is checked and before a
# key is taken from a generator.
@inline _holds_given(check, entry, updates) = nothing
@inline _holds_given(check::_EntryCheck, entry, updates) = _holds_given(check.settings, entry, updates)

function _sampler_vector(position, name, value)
    value isa AbstractVector && length(value) == length(position) ||
        throw(DimensionMismatch("$name must be a vector matching position"))
end

# The random inputs of a built-in step: their names, whether it draws them itself
# when a call supplies none, and which of them are vectors like the position. All
# three are settled when the sampler is built, so they are part of its type. A
# prepared step then knows at compile time whether it draws, and allocates
# nothing to find out.
struct _RandomInputs{Names,Automatic,Vectors} end
@generated _count_supplied(::_RandomInputs{Names}, ::NamedTuple{Supplied}) where {Names,Supplied} =
    count(in(Supplied), Names)

# A built-in step either replays both variates or takes fresh draws.
# In automatic mode zeros only describe the entry layout.
function _initial_variates(position::AbstractVector{T}, name, value, uniform) where T
    auto = isnothing(value)
    auto == isnothing(uniform) || throw(ArgumentError("supply $name and uniform together"))
    auto || _sampler_vector(position, name, value)
    vector = auto ? zeros(T, length(position)) : Vector{T}(value)
    draws = (; name => vector, uniform=auto ? zero(T) : _sampler_uniform(T(uniform)))
    draws, _RandomInputs{keys(draws),auto,(name,)}()
end

function _target_cache(position::AbstractVector{T}, cached) where T
    isnothing(cached) && return (;)
    cached isa Tuple && length(cached) == 2 ||
        throw(ArgumentError("cached must be a (logdensity, gradient) pair"))
    _sampler_vector(position, :gradient, cached[2])
    (; logdensity=T(cached[1]), gradient=Vector{T}(cached[2]))
end

_noise_draw(::Type{T}) where T = (rng, entry) ->
    (; noise=randn(rng, T, length(entry.position)), uniform=rand(rng, T))

# `bindings` and `target` hold the type of the user's function, so they stand
# before the `;`. Julia compiles a call with keywords once for each type of its
# keywords, whatever the function says about them, and it would compile this
# one for every new target (`test/builder_new_target.jl`). `target` is the
# binding whose function also gives the gradient, or `nothing`.
Base.@nospecializeinfer function _standard_transition(phasepoint, update!, entry, outputs,
        @nospecialize(bindings::NamedTuple), @nospecialize(target);
        hints, random_inputs, draw=_noise_draw(eltype(entry.position)))
    # The proposal, target and metric results of these three builders have
    # one entry per coordinate on every axis. Model data are independent.
    coordinates = (:noise, :momentum, :inverse_mass, keys(hints)...)
    method, prototypes, slots = _update_method(phasepoint, update!, entry, outputs, bindings; hints, coordinates)
    gradient = target isa BlackBoxKernel ? target.name : nothing
    _sampler_transition(method, prototypes, keys(entry), slots; names=outputs, gradient, draw, random_inputs)
end

_sampler_result(::SamplerTransition{Names}, result) where Names = NamedTuple{Names}(result)

# A transition with no random inputs and no draw takes no generator: there is nothing that it would give a key to.
@inline _sampler_rng(::Nothing, updates, rng) = isnothing(rng) ? nothing :
    throw(ArgumentError("a Julia generator was given to a method that draws nothing; call it without one. " *
        "A method of `compile_state_transition` whose update draws from a stream takes a generator after " *
        "`draws_from(transition, name)`, and a built-in method where its constructor is given what it draws from"))
@inline function _sampler_rng(inputs::_RandomInputs{Names,Automatic}, updates, rng) where {Names,Automatic}
    supplied = _count_supplied(inputs, updates)
    if !isnothing(rng)
        supplied == 0 || throw(ArgumentError("supply either an RNG or its random variates"))
    elseif Automatic
        supplied == 0 && return Random.default_rng()
        supplied == length(Names) ||
            throw(ArgumentError("supply all injected random variates together"))
    end
    rng
end

# A draw that names no stream of the entry takes the generator as it is given (random_draws.jl has the other).
@inline _one_stream(draw, updates, rng) = rng

@inline function _sampler_entry(s, updates, rng, prepared=nothing)
    given = NamedTuple{keys(s.inputs)}(resolved_inputs(s.inputs, updates))
    entry = isnothing(s.check) ? given : s.check(given)
    # A transition whose updates draw takes only its stream's key from the caller's generator (`draws_from`), and
    # not beside the stream that the key would replace (`_one_stream`).
    rng = isnothing(s.random_inputs) && !isnothing(s.draw) ? _one_stream(s.draw, updates, rng) :
        _sampler_rng(s.random_inputs, updates, rng)
    isnothing(s.random_inputs) || _standard_sampler_inputs(s, entry, updates, isnothing(rng))
    _holds_given(s.check, entry, updates)
    # Validate the layout and buffer disjointness with the variate placeholders.
    # Fresh draws replace only those slots and cannot alias a destination.
    if !isnothing(prepared)
        ws = prepared.workspace
        ws.validate(ws, prepared.current, resolved_inputs(entry, (;)))
    end
    isnothing(rng) ? entry : merge(entry, s.draw(rng, entry))
end

# These are contracts of the built-in MCMC transitions. User-authored
# equations may give the same input names different meanings.
# A step that draws inside has a stream where the others have a vector of variates.
_variate_vectors(::Nothing) = ()
_variate_vectors(::_RandomInputs{Names,Automatic,Vectors}) where {Names,Automatic,Vectors} = Vectors
function _sampler_vectors(s)
    vectors = _variate_vectors(s.random_inputs)
    !isnothing(s.random_inputs) && haskey(s.inputs, :gradient) ? (vectors..., :gradient) : vectors
end

function _standard_sampler_inputs(s, entry, updates, replay)
    q = entry.position
    q isa AbstractVector || throw(DimensionMismatch("position must be a vector"))
    haskey(entry, :max_iterations) && isempty(q) &&
        throw(ArgumentError("Riemannian HMC requires a nonempty position"))
    vectors = _variate_vectors(s.random_inputs)
    replay && !isempty(vectors) && _sampler_vector(q, only(vectors), entry[only(vectors)])
    haskey(entry, :gradient) && _sampler_vector(q, :gradient, entry.gradient)
    _cached_target_given(entry, updates)
    haskey(updates, :logdensity) && _check_start("`logdensity`", updates.logdensity)
    haskey(updates, :gradient) && _check_start_gradient("`gradient`", updates.gradient)
    haskey(updates, :uniform) && _sampler_uniform(updates.uniform)
    haskey(updates, :n_steps) && _repeat_count(updates.n_steps)
    if haskey(updates, :step_size)
        isfinite(updates.step_size) && updates.step_size > 0 ||
            throw(ArgumentError("step_size must be finite and positive"))
    end
    if haskey(updates, :scale)
        isfinite(updates.scale) && updates.scale >= 0 ||
            throw(ArgumentError("proposal scale must be finite and nonnegative"))
    end
    if haskey(entry, :inverse_mass)
        mass = entry.inverse_mass
        expected = s.inputs.inverse_mass isa AbstractVector ? (length(q),) : (length(q), length(q))
        size(mass) == expected || throw(DimensionMismatch("inverse mass has wrong shape"))
        haskey(updates, :inverse_mass) && _check_inverse_mass(mass)
    end
    if haskey(updates, :max_iterations)
        _repeat_count(updates.max_iterations) >= 1 || throw(ArgumentError("max_iterations must be positive"))
    end
    haskey(updates, :tolerance) && _check_solver_tolerance(updates.tolerance)
    haskey(updates, :reverse_tolerance) && _check_solver_tolerance(updates.reverse_tolerance)
    nothing
end

# What a call of a step with a cached target gives together. The step never evaluates the target at the position it
# is given: it takes the entry's `logdensity` and `gradient` as that position's. So a call that gives a position or
# a control gives both of them too, and a call that gives one of the two gives the other. This is asked of the
# names that the call gave, `updates`, and the entry alone cannot say it.
@inline function _cached_target_given(entry, updates)
    if haskey(entry, :gradient) && xor(haskey(updates, :logdensity), haskey(updates, :gradient))
        throw(ArgumentError("supply cached logdensity and gradient together"))
    end
    if haskey(updates, :position) || haskey(updates, :control)
        haskey(entry, :logdensity) && !haskey(updates, :logdensity) &&
            throw(ArgumentError("supply the cached target for the updated position or control"))
    end
    nothing
end

function _check_solver_tolerance(x)
    isfinite(x) && x > 0 || throw(ArgumentError("solver tolerance must be positive and finite"))
end

function _sampler_uniform(u)
    0 <= u < 1 || throw(ArgumentError("acceptance uniform must be in [0,1)"))
    u
end

run!(s::SamplerTransition; updates...) = _run_sampler(s, nothing, (; updates...))

"""Draw fresh variates for one interpreted sampler transition."""
run!(s::SamplerTransition, rng::Random.AbstractRNG; updates...) = _run_sampler(s, rng, (; updates...))

# The entry of an interpreted step, with its own copy of a gradient that the call gave. A known gradient may be
# the target's own array, which the target's next call fills: the step would save it for a rejection and return
# it with the gradient of a later point. The state keeps its own copy of what a black box returns to it (`_kept`,
# state.jl), and so of what a caller hands it in place of that. `gradient` is the one array among the cached
# values of the built-in steps (`_target_cache`), and a call that names it is a call of a step that has it
# (`resolved_inputs`). The copy goes by the name, as `_sampler_entry` does not say which step is a built-in one
# without the checks that `transition!` shares: a transition of one's own with an input `gradient` gets the same
# copy when a call gives it. A compiled step writes its results into storage of its own and holds no array of an
# input past a call that could write it (julia.jl), and a constructor copies what it is given as `cached`.
_own_given_gradient(entries, updates) =
    haskey(updates, :gradient) ? merge(entries, (; gradient=_mapped_own(entries.gradient))) : entries

function _run_sampler(s::SamplerTransition, rng, updates)
    entries = _own_given_gradient(_sampler_entry(s, updates, rng), updates)
    foreach(n -> _check_entry_number(n, s.inputs[n], entries[n]), keys(s.inputs))
    graph = s.method.graph
    exemplars = getfield(s, :exemplars)
    locals = (; (q.name => _exemplar(exemplars[q.name]) for q in graph.quantities
        if isnothing(q.kernel) && !haskey(entries,q.name))...)
    state = MethodState(graph; locals..., entries...)
    state.numbers = _graph_numbers(graph, name -> get(exemplars, name, nothing))
    run!(state, s.method)
    _sampler_result(s, map(n -> read!(state,n), s.outputs))
end

mutable struct _PreparedSampler{S,W,D,F}
    const sampler::S
    const workspace::W
    current::D
    previous::D
    const oracle!::F
end

"""Prepare a sampler for repeated execution with the supplied entry shapes.

Pass `oracle! = (gradient_dest, position, control) -> logdensity` to use an
in-place joint target for HMC. The target is bound here, once, as `transition!`
binds a function that it is handed: a prepared sampler is of one type for
every target, and Julia compiles its transition once.
`oracle! = specialize_julia_oracle(f)` has Julia compile the transition for
`f` instead. A prepared transition borrows its result arrays
from two alternating buffers. Use one step's result as input to the next
and copy any draws to be retained. Each concurrent chain owns its preparation.
The step computes each array result in the buffer it returns, so a step that
throws can leave the alternate buffer partly written; the previous result stays
intact.

`data = (...)` names the entry inputs that stay the same for every call of a
run, such as the model's data record, as `jax_source(sampler; data)` does.
Each call may then pass another dataset's values of the same types and
structure, with other array lengths (see `prepare_julia(::ResolvedMethod)`).
"""
function prepare_julia(s::SamplerTransition; oracle! = nothing, data=())
    !isnothing(oracle!) && isnothing(s.gradient) &&
        throw(ArgumentError("this sampler has no replaceable joint gradient binding"))
    # Allocated exemplars live only while preparing.
    prototypes = s.prototypes
    buffers() = map(n -> _julia_buffer(prototypes[n]), s.outputs)
    current, previous = buffers(), buffers()
    ws = prepare_julia(s.program, prototypes; gradient=isnothing(oracle!) ? nothing : s.gradient, data,
        _destinations=current)
    _PreparedSampler(s, ws, current, previous, _sampler_target(ws, oracle!))
end
# The target a prepared sampler runs with. A function is bound once, here, so
# that the prepared sampler is of one type for every function; a handle of
# either kind is taken as it is.
_sampler_target(ws::JuliaWorkspace, ::Nothing) = nothing
_sampler_target(ws::JuliaWorkspace, own::_OwnJuliaOracle) = own
_sampler_target(ws::JuliaWorkspace, oracle!) = bind_julia_oracle(ws, oracle!)

@inline transition!(p::_PreparedSampler; updates...) = _run_sampler(p, nothing, (; updates...))

"""Draw fresh variates for one prepared sampler transition."""
@inline transition!(p::_PreparedSampler, rng::Random.AbstractRNG; updates...) =
    _run_sampler(p, rng, (; updates...))

@inline function _run_sampler(p::_PreparedSampler, rng, updates)
    entry = _sampler_entry(p.sampler, updates, rng, p)
    result = p.workspace.driver(p.workspace, p.current, p.oracle!, resolved_inputs(entry, (;)))
    p.previous, p.current = p.current, p.previous
    _sampler_result(p.sampler, result)
end

julia_expr(p::_PreparedSampler) = julia_expr(p.workspace)

function _sampler_precision(inputs)
    for x in inputs
        T = x isa AbstractArray ? eltype(typeof(x)) : typeof(x)
        T in (Float32, Float64) && return T
    end
    Float64
end

function jax_source(s::SamplerTransition{Names}; float_type=_sampler_precision(s.inputs), data=(),
        runtime_checks=:raise) where Names
    _need_back_end(:jax, :jax_source)
    _resolved_jax_module(s.program; float_type, output_names=Names, prototypes=s.prototypes, data,
        position_vectors=_sampler_vectors(s), runtime_checks)
end
