# Import the producers selected by RK, including the choice between a density
# call and a joint density/gradient call. The method resolver then schedules
# these recipes around the ordered writes in the update kernel.
_field_id(@nospecialize(spec::ReactiveKernels.KernelSpec), value) =
    ReactiveKernels.canon_id(getfield(spec, :graph), value.id)
_port_type(::ReactiveKernels.Value{T}) where {T} = T

function _field_recipe(recipe)
    rk = ReactiveKernels
    graph = rk.Graph()
    ports = Dict{Symbol,ReactiveKernels.Value}()
    function port(v)
        get!(ports, v.name) do
            rk.value!(graph, v.name, _port_type(v))
        end
    end
    ins, outs = map(port, recipe.inputs), map(port, recipe.outputs)
    rk.add!(graph; inputs=ins, outputs=outs, op=recipe.op, source=recipe.source)
    have, want = map(v -> v.name, ins), map(v -> v.name, outs)
    spec = rk.KernelSpec(graph, ports, Symbol[have..., want...], Symbol[have...], Symbol[want...])
    PureKernel(spec; have, want=length(want) == 1 ? only(want) : want)
end

@kernel _phase_identity(x) = begin
    value = x
end

function _field_layout(recipe, args)
    env = Dict{Symbol,Any}(v.name => a for (v,a) in zip(recipe.inputs, args))
    author = hasproperty(recipe.op, :mod) ? recipe.op.mod : parentmodule(typeof(recipe.op))
    _layout_expr(recipe.source, env, author)
end

# The layouts of the values one selected RK cut computes, as `_MathLayout`.
struct _CutLayout <: Function
    graph::ReactiveKernels.Graph
    ports::Dict{Symbol,ReactiveKernels.Value}
    plan::ReactiveKernels.Plan
    wants::Vector{Symbol}
    single::Bool
end
function (c::_CutLayout)(args)
    id(v) = ReactiveKernels.canon_id(c.graph, v.id)
    values = Dict{ReactiveKernels.ValueId,Any}(id(v) => a for (v,a) in zip(c.plan.have, args))
    for r in c.plan.recipes
        operands = Any[get(values, id(v), _unknown_layout) for v in r.inputs]
        all(_layout_known, operands) || continue
        result = _field_layout(r, operands)
        _layout_known(result) || continue
        fields = length(r.outputs) == 1 ? (result,) : result
        fields isa Tuple && length(fields) == length(r.outputs) || continue
        for (v, value) in zip(r.outputs, fields)
            get(c.plan.producer, id(v), nothing) === r && (values[id(v)] = value)
        end
    end
    result = Any[get(values, id(c.ports[n]), _unknown_layout) for n in c.wants]
    c.single ? only(result) : Tuple(result)
end

# A callable bound to an RK graph exposes equations just like the enclosing
# phase point. Propagate layout exemplars through its selected producers
# without evaluating the callable. An opaque equation can still take a hint.
Base.@nospecializeinfer function _bound_field_layout!(ctx, dest, deps, @nospecialize(kernel::PureKernel))
    isnothing(ctx.layouts) && return
    haskey(ctx.layouts.values, dest) && return
    wants = kernel.want isa Symbol ? (kernel.want,) : kernel.want
    wants isa Tuple && all(n -> n isa Symbol, wants) || return
    spec = getfield(kernel, :spec)
    plan = ReactiveKernels.plan(spec; have=kernel.have, want=wants)
    _layout_rule!(_CutLayout(getfield(spec,:graph), getfield(spec,:ports), plan,
        _julia_names(wants), kernel.want isa Symbol), ctx, (dest,), deps)
end

function _phase_names(spec)
    # The original HAVE or the first authored field owns an alias group.
    names = Dict{ReactiveKernels.ValueId,Symbol}()
    for n in reverse(union(spec.have_names, spec.port_order))
        names[_field_id(spec,spec.ports[n])] = n
    end
    names
end

# A recipe's inputs are its unique dependencies, not the positional arguments
# of a call. Reuse the state authoring path to materialize argument expressions
# and retain argument order, repetitions, and nested bound calls.
function _field_call_source(x, params, captures, author)
    if x isa Symbol
        x in params && return x
        if haskey(captures, x)
            value = captures[x]
            # Tuple layout inference needs a literal index, as in rows[3].
            value isa Int && return value
            return value isa Core.Box ?
                Expr(:call, GlobalRef(Core, :getfield), QuoteNode(value), QuoteNode(:contents)) :
                QuoteNode(value)
        end
        return isdefined(author, x) ? GlobalRef(author, x) : x
    end
    x isa Expr || return x
    x.head === :kw && return Expr(:kw, first(x.args),
        _field_call_source(last(x.args), params, captures, author))
    Expr(x.head, (_field_call_source(a, params, captures, author) for a in x.args)...)
end

function _attach_field_call!(ctx, recipe, inputs, dest, @nospecialize(bindings::NamedTuple))
    rk = ReactiveKernels
    op = recipe.op
    params = rk._recipe_source_names(recipe)
    # RK can wrap the whole call in split metadata for its argument expressions.
    captures = rk._source_captures(rk._source_record(op.f))
    rhs = _field_call_source(recipe.source, params, captures, op.mod)
    output = gensym(:result)
    scope = gensym(:scope)
    arguments = _kernel_arguments(params, inputs)
    arguments[output] = dest
    env = _KernelScope(ctx, bindings, (;), (;), (;), arguments)
    args = rhs.args[2:end]
    if all(a -> a isa Symbol && a in params, args)
        return _kernel_bound_call(env, true, dest, first(rhs.args),
            Tuple(arguments[a] for a in args))
    end
    build = _kr_assign(output, rhs, scope, LineNumberNode(0), op.mod, true)
    # RK's construction evaluator preserves caller-module hygiene and works
    # while that module is being precompiled, just as ordinary @kernel does.
    rk._kernel_eval_construction(op.mod, macroexpand(op.mod, build),
        NamedTuple{(scope,)}((env,)))
end

function _attach_kernel!(ctx, @nospecialize(spec::ReactiveKernels.KernelSpec), @nospecialize(bindings::NamedTuple);
        requested=getfield(spec,:port_order), names=_phase_names(spec))
    graph, ports, order = getfield(spec,:graph), getfield(spec,:ports), getfield(spec,:port_order)
    have = [ports[n] for n in getfield(spec,:have_names)]
    want = [ports[n] for n in order if n in requested]
    plan = ReactiveKernels.plan(graph; have, want)
    id(v) = ReactiveKernels.canon_id(graph, v.id)
    field(v) = get(names, id(v), v.name)
    for recipe in plan.recipes
        inputs = map(field, recipe.inputs)
        outputs = map(field, recipe.outputs)
        joint = length(outputs) > 1
        dest = joint ? Symbol("#joint", length(ctx.quantities) + 1) : only(outputs)
        portcall = applicable(ReactiveKernels.kernel_sourceop_form, recipe.op) &&
            ReactiveKernels.kernel_sourceop_form(recipe.op) === :portcall
        if portcall
            port = first(inputs)
            isdefined(bindings, port) || throw(ArgumentError("supply a binding for callable field $port"))
            _attach_field_call!(ctx, recipe, inputs, dest, bindings)
        else
            kernel = _field_recipe(recipe)
            deps = inputs
            _layout_rule!(ctx, (dest,), deps) do args
                _field_layout(recipe, args)
            end
            _source_recipe(ctx, true, dest, kernel, deps)
        end
        if joint
            # Store a joint result once. Publish only the fields this recipe
            # owns: another selected producer may return a collateral output.
            _layout_rule!(_layout_tuple, ctx, (dest,), outputs)
            for (i,v) in enumerate(recipe.outputs)
                get(plan.producer, id(v), nothing) === recipe || continue
                @kernel projection(x) = begin
                    result = x[i]
                end
                _source_recipe(ctx, true, field(v), PureKernel(projection; have=(:x,), want=:result), (dest,))
                _layout_rule!(xs -> only(xs)[i], ctx, (field(v),), (dest,))
            end
        end
    end
    for name in order
        name in requested || continue
        canonical = field(ports[name])
        canonical === name && continue
        isdefined(bindings, canonical) && continue
        _source_recipe(ctx, true, name, PureKernel(_phase_identity; have=(:x,), want=:value), (canonical,))
        _layout_rule!(only, ctx, (name,), (canonical,))
    end
end

# Select RK producers against the fields the update reads and the caller
# returns. In particular a density-only update need not evaluate a gradient.
# Capture the same update again with its equations attached, so argument
# snapshots also see the dependencies invalidated by the callee.
_read_fields!(out, x::Materialize) = push!(out, x.quantity)
_read_fields!(out, x::Assign) = push!(out, x.source)
_read_fields!(out, x::Publish) = union!(out, x.sources)
_read_fields!(out, x::Transition) = union!(out, x.inputs)
_read_fields!(out, ::SetValue) = nothing
_read_fields!(out, x::Sequence) = foreach(i -> _read_fields!(out,i), x.instructions)
function _read_fields!(out, x::Union{Repeat,While})
    push!(out, x isa Repeat ? x.count : x.condition)
    _read_fields!(out, x.body)
end
function _read_fields!(out, x::Choose)
    push!(out, x.condition)
    _read_fields!(out, x.yes)
    _read_fields!(out, x.no)
end

function _requested_fields(update!, fields, inputs, groups, bindings, outputs)
    probe = MethodSource(map(typeof,inputs))
    foreach(name -> _source_slot(probe,name), (values(fields)..., keys(inputs)...))
    method = kernel_method(probe, update!; groups, bindings)
    requested = Set{Symbol}(outputs)
    _read_fields!(requested, method.body)
    for quantity in method.graph.quantities
        union!(requested, quantity.dependencies)
    end
    requested
end

"""
    compile_state_transition(state, update!, inputs; outputs, bindings=(;), hints=(;))
    compile_state_transition(state, :method!, inputs; outputs, bindings=(;), hints=(;), constants=(;))

Compile a pure RK state definition and a free update kernel into one
`SamplerTransition`. The first argument of the update method is the state.
The remaining arguments and keywords take their values from the named inputs;
reassigning them changes a private local. A terminal `return tries` or
`return tries, accepted` exports named locals or value arguments. `outputs`
selects and orders state fields, inputs, and these explicit results. An exported
name selects its final local value even when an input has the same name;
requesting a reassigned argument without returning it is an error. A local
initialized inside the update needs no input. The default output list remains
the state kernel's outputs. Field equations are recomputed on demand after
updates. Interpreter, native Julia and JAX return the same selected values.

The default `cache_mode=:auto` first tries a static schedule. If a loop needs
to remember whether a derived field is current, the compiler adds selective
runtime cache checks. Use `cache_mode=:static` to require a flag-free schedule.
Existing statically resolved updates use the same emission in both modes.
Under JAX `vmap`, conditional target work can execute on both arms; cache
checks preserve results but do not promise per-lane evaluation counts.
For a state with its own update methods, select the entry by name. Its fields
are in scope inside the method. Construction-time Boolean policies can be
supplied in `constants`.

Bind callable fields by name. Supply shape examples in `hints` for opaque
results, including storage for currently unavailable cached values. Building
the method never evaluates a target or mutates the inputs.
For a dense real SPD matrix, a published Cholesky factor is a
`LinearAlgebra.Cholesky` in Julia. In JAX it is the lower-triangular array
`L` satisfying `A = L * L'`.
"""
function compile_state_transition(state::ReactiveKernels.KernelSpec, update!::_KernelRoutine,
        inputs::NamedTuple; outputs=Tuple(state.want_names), bindings=(;), hints=(;), cache_mode=:auto)
    isempty(update!.positional) && throw(ArgumentError("the first update argument must be the phase point"))
    isempty(intersect(keys(inputs),keys(bindings))) || throw(ArgumentError("bind callable fields separately from numeric inputs"))
    for name in state.have_names
        haskey(inputs,name) || haskey(bindings,name) || throw(ArgumentError("missing phase-point input $name"))
    end
    for name in (Base.tail(update!.positional)..., update!.keywords...)
        haskey(inputs,name) || throw(ArgumentError("missing update argument $name"))
    end
    names = _phase_names(state)
    fields = (; (n => names[_field_id(state,state.ports[n])] for n in state.port_order)...)
    group = NamedTuple{(first(update!.positional),)}((fields,))
    selected = outputs isa Symbol ? (outputs,) : Tuple(outputs)
    all(n -> n isa Symbol,selected) && allunique(selected) ||
        throw(ArgumentError("outputs must select distinct names"))
    arguments = (Base.tail(update!.positional)..., update!.keywords...)
    for name in selected
        name in update!.returns && continue
        if name in update!.locals && (name in arguments || !haskey(fields,name))
            throw(ArgumentError("output $name is private to $(update!.name); add a terminal `return $name` to select its final value"))
        end
        haskey(fields,name) || haskey(inputs,name) || throw(ArgumentError(
            "unknown output $name; select a declared state field, an input, or a local explicitly exported by the update's terminal return"))
    end
    kernels = (; (name => _sampler_binding(name,f) for (name,f) in pairs(bindings))...)
    requested = _requested_fields(update!, fields, inputs, group, kernels, filter(n -> n ∉ update!.returns,selected))
    ctx = MethodSource(; inputs, hints)
    _attach_kernel!(ctx, state, kernels; requested, names)
    method, results = _kernel_entry(ctx, update!; bindings=kernels, groups=group)
    slots = map(n -> get(results,n,n), selected)
    _sampler_transition(method, method_prototypes(ctx), keys(inputs), slots; names=selected, cache_mode)
end

function compile_state_transition(state::_KernelState, update::Symbol, inputs::NamedTuple;
        outputs, bindings=(;), hints=(;), constants=(;), cache_mode=:auto)
    available = union(keys(inputs),keys(bindings),keys(constants))
    for n in state.inputs
        n in available || throw(ArgumentError("missing state input $n"))
    end
    for n in keys(inputs)
        haskey(bindings,n) || haskey(constants,n) || continue
        throw(ArgumentError("numeric input $n was also supplied as a binding or constant"))
    end
    isempty(intersect(keys(bindings),keys(constants))) || throw(ArgumentError("a name has both a binding and a constant"))
    ctx = MethodSource(; inputs, hints)
    kernels = (; (name => _sampler_binding(name,f) for (name,f) in pairs(bindings))...)
    method = kernel_method(ctx, state, update; bindings=kernels, constants)
    selected = outputs isa Symbol ? (outputs,) : Tuple(outputs)
    _sampler_transition(method, method_prototypes(ctx), keys(inputs), selected; cache_mode)
end
