# A method that another package defines for its own type drops, from the package
# image, every function that made the same call on a value inference could not
# type, and with it every function that calls it (`test/image_invalidation.jl`).
# The session then compiles them again. Where this package made such a call it
# now states the type it works on. A constructor cannot: its argument is whatever
# the caller has, and `convert` is what other packages extend most.

"""
`x` as a struct field of type `T`, converted at run time and only when it has
another type, so that the constructor depends on no method of `convert`.
ReactiveKernels has the same helper.
"""
_field(::Type{T}, x) where {T} = x isa T ? x : Base.inferencebarrier(convert)(T, x)::T

# The builder is ordinary Julia code that handles values and kernels of as many
# types as the method has kernels. Julia would compile it once per type, so a
# builder function takes such a value as `@nospecialize` and never lets its type
# into another signature (`test/builder_specializations.jl`): no closure
# captures it, no tuple or dictionary key
# holds it (`_JuliaKey`), and `getfield` reads it. Names are walked as vectors
# (`_julia_names`), because a tuple's type holds its length. The equations
# `@kernel` emits hold their kernels as constants, so the functions they call
# are `Base.@nospecializeinfer` as well: inference would repeat itself per kernel.
Base.@nospecializeinfer function _julia_names(@nospecialize(names::Tuple))
    n = nfields(names)
    out = Vector{Symbol}(undef, n)
    for i in 1:n
        out[i] = getfield(names, i)::Symbol
    end
    out
end

"""
    NativeBinding(f; into! = nothing, prepare_into = nothing, reuse_first = false)

The interpreter calls `f(args...)`. For a single array result the Julia emitter
can call `into!(dest, args...)` to fill a destination of the same axes and
element type. Its return value is ignored. For a tuple of results the first
argument is a tuple of destinations (with `nothing` for scalars); return the
complete result tuple. Use `prepare_into(exemplars...) -> into!` when each
workspace needs a distinct stateful binding. Set `reuse_first=true` if a single-array
operation also supports `dest === first(args)`. For example, a checkpoint row
replacement can skip copying the bank in this case. Other inputs are read-only.
"""
struct NativeBinding{F,D}
    callable::F
    into!::D
    reuse_first::Bool
end
struct _PrepareInto{F}
    factory::F
end
function NativeBinding(f; into! = nothing, prepare_into=nothing, reuse_first::Bool=false)
    !isnothing(into!) && !isnothing(prepare_into) && throw(ArgumentError("choose into! or prepare_into"))
    binding = isnothing(prepare_into) ? into! : _PrepareInto(prepare_into)
    reuse_first && isnothing(binding) && throw(ArgumentError("reuse_first needs an into! implementation"))
    NativeBinding(f, binding, reuse_first)
end

"""An importable JAX implementation with the same positional interface."""
struct JAXBinding
    module_name::String
    function_name::String
    function JAXBinding(module_name, function_name)
        identifier = r"^[A-Za-z_][A-Za-z_0-9]*$"
        all(x -> occursin(identifier, x), split(module_name, '.')) ||
            throw(ArgumentError("invalid Python module name: $module_name"))
        occursin(identifier, function_name) ||
            throw(ArgumentError("invalid Python function name: $function_name"))
        new(_field(String, module_name), _field(String, function_name))
    end
end

"""
    BlackBoxKernel(name; native, jax=nothing)

Declare one positional interface with one implementation for each target.
Bindings own their algorithms; the method layer only calls the interface.
Inputs and published outputs must not be mutated by a binding. The arrays of
its own result are another matter: a native binding may fill and return the
same arrays at every call, since a method keeps its own copy of them. That
holds for a result that is an array, for the arrays in a tuple or a named
tuple, and for the factors of a `Cholesky`. An array inside another struct or
inside an array is kept as the binding returned it, so such a result must be
new at every call.
The copy is of what the binding returns to the method. A value that a caller
gives is held as it is given: `MethodState(graph; x=value)`, `assign!`,
`run_resolved(program, inputs...)` and an input of a transition made by
`compile_state_transition` take an array as it is, and no copy of it. The
prototypes of a NUTS method, as `reactive_nuts_prototypes`,
`nuts_segment_prototypes` and `nuts_step_size_search_prototypes` make them,
hand a known `gradient` on in the same way. So an array that such a binding
returned to the caller is given to them as a copy. The built-in steps make
that copy of a known `gradient` themselves: `run!` of a step that was built
with `cached`, and `reactive_nuts_state`.
Omit `jax` when the Python consumer supplies that callback with
`module.bind(name=callable)`. Its implementation is required when reached.
"""
struct BlackBoxKernel{N,D}
    name::Symbol
    native::NativeBinding{N,D}
    jax::Union{JAXBinding,Nothing}
end
BlackBoxKernel(name; native::NativeBinding, jax::Union{JAXBinding,Nothing}=nothing) =
    BlackBoxKernel(Symbol(name), native, jax)

# A kernel that ReactiveKernels prepares writes none of its inputs through a
# function that ReactiveKernels has read: a `@traceable` function, or one with
# `!` in its name, is given a copy of what it writes. That a plain function
# writes none is asked of its author and nothing checks it, and the same goes
# for the function of a black box. ReactiveKernels does not say whether a kernel
# calls a plain function. So the Julia driver hands a kernel the caller's own
# array under another name only where this package answers for the kernel
# (`_julia_vouched`, julia.jl): where its specification, or the function of a
# black box, is on this list. The list is filled in one place, where the last
# of its entries is defined (nuts_segment.jl), which says what an entry
# promises and which test holds each entry to it.
const _READS_ONLY = Any[]
Base.@nospecializeinfer function _reads_only(@nospecialize(x))
    for entry in _READS_ONLY
        entry === x && return true
    end
    false
end

target_binding(k::BlackBoxKernel, ::Val{:native}) = k.native
target_binding(k::BlackBoxKernel, ::Val{:jax}) = k.jax
invoke_kernel(k::BlackBoxKernel, args...) = k.native.callable(args...)

# Where a kernel keeps what is made from it once and then reused. Two tasks
# that fill it at the same time each make a value, and either one is kept.
# The slot is part of the kernel's identity: two kernels are the same (`===`)
# only with the same slot. A copy of a kernel that differs in nothing the slot
# depends on takes the slot of the original, so copies stay the same kernel.
mutable struct _CalleeSlot
    @atomic callee::Any
    # Whether the kernel hands back what a function of `bindings` returns, as
    # the kernel of a filled call does (`_kernel_filled_call`,
    # kernel_methods.jl). Such a function may fill and return the same array at
    # every call, so an interpreter keeps its own copy of the kernel's arrays,
    # as of a black box's (`_kept`, state.jl). The slot goes with the kernel's
    # copies, and so does this.
    const filled::Bool
    _CalleeSlot(filled::Bool=false) = new(nothing, filled)
end

"""An RK specification prepared once for a method quantity."""
struct PureKernel{S, P}
    spec::S
    prepared::P
    have::Tuple
    want
    types
    # The kernel as a callee of ReactiveKernels' method form, made at its first
    # use in a procedure and kept for every later one (`_kernel_callee`,
    # resolved_procedure.jl). It depends on `spec`, `have` and `want` alone.
    callee::_CalleeSlot
    # One constructor for every specification and prepared kernel, and one
    # that takes the slot of the kernel it copies.
    PureKernel(@nospecialize(spec), @nospecialize(prepared), @nospecialize(have::Tuple), @nospecialize(want),
            @nospecialize(types)) =
        new{typeof(spec),typeof(prepared)}(spec, prepared, have, want, types, _CalleeSlot())
    PureKernel(@nospecialize(spec), @nospecialize(prepared), @nospecialize(have::Tuple), @nospecialize(want),
            @nospecialize(types), callee::_CalleeSlot) =
        new{typeof(spec),typeof(prepared)}(spec, prepared, have, want, types, callee)
end
PureKernel(@nospecialize(spec); have, want, types=nothing) = _pure_kernel(spec, Tuple(have), want, types)
# The kernel `k` as one that hands back what a function of `bindings` returns (`_CalleeSlot`).
_filled_kernel(k::PureKernel) = PureKernel(getfield(k, :spec), getfield(k, :prepared), getfield(k, :have),
    getfield(k, :want), getfield(k, :types), _CalleeSlot(true))
Base.@nospecializeinfer function _pure_kernel(@nospecialize(spec), @nospecialize(have::Tuple), @nospecialize(want), @nospecialize(types))
    spec isa _KernelState && _state_as_kernel(spec, "`PureKernel` takes a kernel of ReactiveKernels")
    flat = _flat_boundary(spec, have, want)
    prepared = isnothing(flat) ? prepare(spec; have, want) : prepare(_flat_plan(spec, flat))
    PureKernel(spec, prepared, have, want, types)
end
# The names of a flat boundary, `(have, want)`, whose plan has one type for
# every specification; `nothing` for another boundary, which takes the general
# method `prepare(spec; have, want)`.
Base.@nospecializeinfer function _flat_boundary(@nospecialize(spec), @nospecialize(have::Tuple), @nospecialize(want))
    spec isa ReactiveKernels.KernelSpec || return nothing
    given, results = _symbol_names(have), want isa Symbol ? Symbol[want] : _symbol_names(want)
    isnothing(given) || isnothing(results) ? nothing : (given::Vector{Symbol}, results::Vector{Symbol})
end
_flat_plan(@nospecialize(spec), flat::Tuple{Vector{Symbol},Vector{Symbol}}) =
    ReactiveKernels.plan(spec; have=first(flat), want=last(flat))
# A kernel whose `types` name its ports, in order.
_typed_kernel(@nospecialize(spec), @nospecialize(want), @nospecialize(types::NamedTuple)) =
    PureKernel(spec; have=keys(types), want, types)
_typed_kernel(@nospecialize(spec), @nospecialize(want); types...) = _typed_kernel(spec, want, (; types...))
# The ports that a kernel takes, in order, as a vector. A port of a record is no `Symbol`.
Base.@nospecializeinfer function _taken_ports(@nospecialize(k::PureKernel))
    have = getfield(k, :have)
    ports = Any[]
    for i in 1:nfields(have)
        push!(ports, getfield(have, i))
    end
    ports
end
_symbol_names(@nospecialize(names)) =
    names isa Tuple && all(n -> n isa Symbol, Any[names...]) ? _julia_names(names) : nothing
invoke_kernel(k::PureKernel, args...) = k.prepared(args...)

"""
    MappedKernel(kernel::PureKernel; mapped)

`kernel` applied to every slice along the last axis of the inputs flagged `true`
in `mapped` (one flag per input, in `kernel.have` order); the other inputs are
passed whole. Each result is stacked along a new last axis, so a scalar result
becomes a vector and a vector a matrix, with the slices in order. The mapped
inputs share one last-axis length, at least 1. Natively the slices run in a
loop; JAX emits `jax.vmap(kernel, in_axes, out_axes=-1)`. A method that
publishes a mapped result supplies its layout as a hint.
"""
struct MappedKernel{K<:PureKernel}
    kernel::K
    mapped::Tuple{Vararg{Bool}}
    function MappedKernel(kernel::PureKernel; mapped)
        flags = Tuple(Bool(m) for m in mapped)
        length(flags) == length(kernel.have) || throw(ArgumentError(
            "MappedKernel needs one flag per kernel input $(kernel.have), got $(length(flags))"))
        any(flags) || throw(ArgumentError("MappedKernel maps no input"))
        new{typeof(kernel)}(kernel, flags)
    end
end

const _DenseCholesky = LinearAlgebra.Cholesky{T,Matrix{T}} where {T<:Union{Float32,Float64}}

# Base's scalar functions that layout derivation and native emission take as
# pure on numbers, whatever inference proves of them.
const _SCALAR_FUNCTIONS = ( +, -, *, /, ^, ÷, %, &, |, !, <, <=, >, >=, ==, !=,
    abs, abs2, sqrt, exp, expm1, log, log1p, hypot, min, max, clamp, zero, one, oftype,
    sign, iszero, isone, isodd, iseven, isfinite, isnan, sin, cos, tanh, div, mod, ifelse )

# The concrete result type of a pure call on scalars of types `ts`, `nothing`
# for any other call, and whether the call is proven not to throw.
function _pure_scalar(@nospecialize(f), ts)
    T = Base.promote_op(f, ts...)
    isconcretetype(T) || return nothing, false
    effects = Base.infer_effects(f, Tuple{ts...})
    pure = any(g -> g === f, _SCALAR_FUNCTIONS) ||
        (Core.Compiler.is_effect_free(effects) && Core.Compiler.is_consistent(effects))
    pure ? (T, Core.Compiler.is_nothrow(effects)) : (nothing, false)
end

# One name or several, as a tuple.
_name_tuple(x) = x isa Symbol ? (x,) : Tuple(x)

# The module an RK recipe's source names resolve in.
_recipe_module(recipe) = hasproperty(recipe.op, :mod) ? recipe.op.mod : parentmodule(typeof(recipe.op))

# RK retains a module-qualified call in a source closure. Resolve only a
# direct qualified callee with exactly the declared positional operands.
function _direct_operator(recipe)
    source = recipe.source
    Meta.isexpr(source, :call) || return recipe.op
    callee = first(source.args)
    Meta.isexpr(callee, :., 2) || return recipe.op
    owner, name = callee.args
    owner isa Symbol && name isa QuoteNode && name.value isa Symbol || return recipe.op
    Tuple(source.args[2:end]) == map(v -> v.name, recipe.inputs) || return recipe.op
    hasproperty(recipe.op, :mod) || return recipe.op
    scope = recipe.op.mod
    isdefined(scope, owner) || return recipe.op
    mod = getglobal(scope, owner)
    mod isa Module && isdefined(mod, name.value) ? getglobal(mod, name.value) : recipe.op
end

# Require the actual numerical function and the same ordered ports as the
# whole selected cut. An unrelated call or a compound RK recipe uses RK.
Base.@nospecializeinfer function _factor_operation(@nospecialize(kernel::PureKernel), @nospecialize(types))
    types isa Union{NamedTuple,Tuple} || return nothing
    spec = getfield(kernel, :spec)
    # A kernel's graph is read as a field; a specification of another kind is read as before (`_const_bool_recipe`).
    recipes = (spec isa ReactiveKernels.KernelSpec ? getfield(spec, :graph) : spec.graph).recipes
    length(recipes) == 1 || return nothing
    recipe = only(recipes)
    _taken_ports(kernel) == Symbol[v.name for v in recipe.inputs] || return nothing
    length(recipe.outputs) == 1 && getfield(kernel, :want) === only(recipe.outputs).name || return nothing
    op = _direct_operator(recipe)
    n = nfields(types)
    if op === LinearAlgebra.cholesky && n == 1 &&
            getfield(types, 1) <: Union{Matrix{<:Union{Float32,Float64}}, LinearAlgebra.Symmetric{<:Union{Float32,Float64},<:Matrix}}
        return :factor
    elseif op === LinearAlgebra.logdet && n == 1 && getfield(types, 1) <: _DenseCholesky
        return :logdet
    elseif op === (\) && n == 2 && getfield(types, 1) <: _DenseCholesky
        T = eltype(getfield(types, 1))
        getfield(types, 2) <: Union{Vector{T},Matrix{T}} && return :solve
    end
    nothing
end
