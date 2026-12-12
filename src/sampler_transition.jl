import Random, LinearAlgebra

"""A resolved single-chain transition and its example physical inputs.

`run!(sampler; inputs...)` interprets one step. For repeated native steps,
call `p = prepare_julia(sampler)`, then `transition!(p; inputs...)`.
`jax_source(sampler)` emits a module with the same positional `INPUTS` and
`OUTPUTS`; `jax_source(sampler; data = (...))` takes the entry inputs it names,
which stay the same for every call of a run, through the module's
`prepare_data` instead (see `jax_source(::ResolvedMethod)`), and
`prepare_julia(sampler; data = (...))` takes them with other array lengths
than their examples; `cpp_source(sampler)` and `cpp_header(sampler)` name the result
record's fields `rk_<output>` by the same outputs. Injection of the random
variates makes each transition replayable on either backend. Supplying a new position or control at a cached entry
also requires its corresponding cached target outputs.
"""
struct SamplerTransition{Names,P,I,O,F,R,V}
    method::MethodSpec
    program::ResolvedMethod
    prototypes::P
    inputs::I
    outputs::O
    gradient::Union{Symbol,Nothing}
    draw::F
    random_inputs::R
    validate::V
end

# Emission selects and names outputs by the transition's public names, as the
# native result and `jax_source` do; a free update's exported locals are
# internal slots of the program, matched to those names by position.
function _sampler_emission(s::SamplerTransition{Names}; outputs=Names, kwargs...) where Names
    selected = outputs isa Symbol ? (outputs,) : Tuple(outputs)
    slots = map(selected) do n
        i = findfirst(==(n), Names)
        isnothing(i) && throw(ArgumentError("unknown output $n; select among $(Names)"))
        s.outputs[i]
    end
    (; outputs=slots, output_names=selected, kwargs...)
end
resolved_kernel(s::SamplerTransition; kwargs...) = resolved_kernel(s.program,s.prototypes; _sampler_emission(s; kwargs...)...)
cpp_source(s::SamplerTransition; kwargs...) = cpp_source(s.program,s.prototypes; _sampler_emission(s; kwargs...)...)
cpp_header(s::SamplerTransition; kwargs...) = cpp_header(s.program,s.prototypes; _sampler_emission(s; kwargs...)...)

_sampler_binding(name, f::_MethodKernel) = f
function _sampler_binding(name, spec::ReactiveKernels.KernelSpec)
    outputs = Tuple(spec.want_names)
    want = length(outputs) == 1 ? only(outputs) : outputs
    PureKernel(spec; have=Tuple(spec.have_names), want)
end
_sampler_binding(name, f) = BlackBoxKernel(name; native=NativeBinding(f))

function _sampler_transition(method, prototypes::NamedTuple, inputs, outputs; gradient=nothing, draw=nothing,
        random_inputs=(), validate=nothing, names=outputs, cache_mode=:static)
    locals = Tuple(q.name for q in method.graph.quantities if isnothing(q.kernel) && q.name ∉ inputs)
    program = resolve_method(method; valid=inputs, outputs, locals, cache_mode)
    entry = NamedTuple{inputs}(prototypes)
    SamplerTransition{names,typeof(prototypes),typeof(entry),typeof(outputs),typeof(draw),typeof(random_inputs),typeof(validate)}(
        method, program, prototypes, entry, outputs, gradient, draw, random_inputs, validate)
end

# A built-in step either replays both variates or takes fresh draws.
# In automatic mode zeros only describe the entry layout.
function _initial_variates(position::AbstractVector{T}, name, value, uniform) where T
    auto = isnothing(value)
    auto == isnothing(uniform) || throw(ArgumentError("supply $name and uniform together"))
    vector = auto ? zeros(T, length(position)) : Vector{T}(value)
    draws = (; name => vector, uniform=auto ? zero(T) : _sampler_uniform(T(uniform)))
    draws, auto ? keys(draws) : ()
end

function _target_cache(position::AbstractVector{T}, cached) where T
    isnothing(cached) && return (;)
    cached isa Tuple && length(cached) == 2 ||
        throw(ArgumentError("cached must be a (logdensity, gradient) pair"))
    logdensity, gradient = T(cached[1]), Vector{T}(cached[2])
    length(gradient) == length(position) || throw(DimensionMismatch("cached gradient must match position"))
    (; logdensity, gradient)
end

_noise_draw(::Type{T}) where T = (rng, entry) ->
    (; noise=randn(rng, T, length(entry.position)), uniform=rand(rng, T))

function _standard_transition(states, entry, outputs; hints, bindings, random_inputs,
        constants=(;), groups=(;), target=nothing, draw=_noise_draw(eltype(entry.position)))
    ctx = MethodSource(; inputs=entry, hints)
    method = kernel_method(ctx, states, :step!; bindings, constants, groups)
    gradient = target isa BlackBoxKernel ? target.name : nothing
    _sampler_transition(method, method_prototypes(ctx), keys(entry), outputs;
        gradient, draw, random_inputs, validate=_standard_sampler_inputs)
end

_sampler_result(::SamplerTransition{Names}, result) where Names = NamedTuple{Names}(result)

@inline function _sampler_variates(s, updates)
    if !isempty(s.random_inputs) && !all(k -> haskey(updates,k), s.random_inputs)
        any(k -> haskey(updates,k), s.random_inputs) &&
            throw(ArgumentError("supply all injected random variates together"))
        return _draw_updates(s, Random.default_rng(), updates)
    end
    updates
end

@inline function _sampler_args(s, supplied)
    isnothing(s.validate) || s.validate(s.inputs, supplied)
    resolved_inputs(s.inputs, _sampler_variates(s, supplied))
end

# These are contracts of the built-in MCMC transitions. User-authored
# equations may give the same input names different meanings.
function _standard_sampler_inputs(entry, updates)
    if haskey(entry, :gradient) && xor(haskey(updates, :logdensity), haskey(updates, :gradient))
        throw(ArgumentError("supply cached logdensity and gradient together"))
    end
    if haskey(updates, :position) || haskey(updates, :control)
        haskey(entry, :logdensity) && !haskey(updates, :logdensity) &&
            throw(ArgumentError("supply the cached target for the updated position or control"))
    end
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
    if haskey(updates, :inverse_mass)
        mass = updates.inverse_mass
        size(mass) == size(entry.inverse_mass) || throw(DimensionMismatch("inverse mass has wrong shape"))
        _check_inverse_mass(mass)
    end
    if haskey(updates, :max_iterations)
        _repeat_count(updates.max_iterations) >= 1 || throw(ArgumentError("max_iterations must be positive"))
    end
    haskey(updates, :tolerance) && _check_solver_tolerance(updates.tolerance)
    haskey(updates, :reverse_tolerance) && _check_solver_tolerance(updates.reverse_tolerance)
    nothing
end

function _check_solver_tolerance(x)
    isfinite(x) && x > 0 || throw(ArgumentError("solver tolerance must be positive and finite"))
end

function _sampler_uniform(u)
    0 <= u < 1 || throw(ArgumentError("acceptance uniform must be in [0,1)"))
    u
end

function run!(s::SamplerTransition; updates...)
    entries = NamedTuple{keys(s.inputs)}(_sampler_args(s, (; updates...)))
    graph = s.method.graph
    locals = (; (q.name => s.prototypes[q.name] for q in graph.quantities
        if isnothing(q.kernel) && !haskey(entries,q.name))...)
    state = MethodState(graph; locals..., entries...)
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
in-place joint target for HMC. A prepared transition borrows its result arrays
from two alternating buffers. Use one step's result as input to the next
and copy any draws to be retained. Each concurrent chain owns its preparation.

`data = (...)` names the entry inputs that stay the same for every call of a
run, such as the model's data record, as `jax_source(sampler; data)` does.
Each call may then pass another dataset's values of the same types and
structure, with other array lengths (see `prepare_julia(::ResolvedMethod)`).
"""
function prepare_julia(s::SamplerTransition; oracle! = nothing, data=())
    !isnothing(oracle!) && isnothing(s.gradient) &&
        throw(ArgumentError("this sampler has no replaceable joint gradient binding"))
    ws = prepare_julia(s.program,s.prototypes; gradient=isnothing(oracle!) ? nothing : s.gradient, data)
    buffers() = map(n -> _julia_buffer(s.prototypes[n]), s.outputs)
    _PreparedSampler(s, ws, buffers(), buffers(), oracle!)
end

@inline function transition!(p::_PreparedSampler; updates...)
    args = _sampler_args(p.sampler, (; updates...))
    result = transition!(p.workspace,p.current,p.oracle!; inputs=args)
    p.previous, p.current = p.current, p.previous
    _sampler_result(p.sampler, result)
end

function _draw_updates(s, rng, updates)
    isnothing(s.draw) && throw(ArgumentError("supply random variates explicitly for this sampler"))
    draws = s.draw(rng, merge(s.inputs, updates))
    any(k -> haskey(updates,k), keys(draws)) &&
        throw(ArgumentError("supply either an RNG or its random variates"))
    merge(updates, draws)
end

"""Draw fresh variates for one interpreted sampler transition."""
run!(s::SamplerTransition, rng::Random.AbstractRNG; updates...) =
    run!(s; _draw_updates(s, rng, (; updates...))...)

"""Draw fresh variates for one prepared sampler transition."""
transition!(p::_PreparedSampler, rng::Random.AbstractRNG; updates...) =
    transition!(p; _draw_updates(p.sampler, rng, (; updates...))...)

julia_expr(p::_PreparedSampler) = julia_expr(p.workspace)

function _sampler_precision(inputs)
    for x in inputs
        T = x isa AbstractArray ? eltype(x) : typeof(x)
        T in (Float32, Float64) && return T
    end
    Float64
end

jax_source(s::SamplerTransition{Names}; float_type=_sampler_precision(s.inputs), data=()) where Names =
    _resolved_jax_module(s.program; float_type, output_names=Names, prototypes=s.prototypes, data)
