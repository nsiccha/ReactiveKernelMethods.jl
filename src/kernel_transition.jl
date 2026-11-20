# Import the producers selected by RK, including the choice between a density
# call and a joint density/gradient call. The method resolver then schedules
# these recipes around the ordered writes in the update kernel.
_field_id(spec, value) = ReactiveKernels.canon_id(spec.graph, value.id)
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
    env = NamedTuple{map(v -> v.name, recipe.inputs)}(args)
    author = hasproperty(recipe.op, :mod) ? recipe.op.mod : parentmodule(typeof(recipe.op))
    _layout_expr(recipe.source, env, author)
end

# A callable bound to an RK graph exposes equations just like the enclosing
# phase point. Propagate layout exemplars through its selected producers
# without evaluating the callable. An opaque equation can still take a hint.
function _bound_field_layout!(ctx, dest, deps, kernel::PureKernel)
    isnothing(ctx.layouts) && return
    haskey(ctx.layouts.values, dest) && return
    wants = kernel.want isa Symbol ? (kernel.want,) : kernel.want
    wants isa Tuple && all(n -> n isa Symbol, wants) || return
    plan = ReactiveKernels.plan(kernel.spec; have=kernel.have, want=wants)
    id(v) = _field_id(kernel.spec, v)
    _layout_rule!(ctx, (dest,), deps) do args
        values = Dict{ReactiveKernels.ValueId,Any}(id(v) => a for (v,a) in zip(plan.have, args))
        for r in plan.recipes
            operands = map(v -> get(values, id(v), _unknown_layout), r.inputs)
            all(_layout_known, operands) || continue
            result = _field_layout(r, operands)
            _layout_known(result) || continue
            fields = length(r.outputs) == 1 ? (result,) : result
            fields isa Tuple && length(fields) == length(r.outputs) || continue
            for (v, value) in zip(r.outputs, fields)
                get(plan.producer, id(v), nothing) === r && (values[id(v)] = value)
            end
        end
        result = map(n -> get(values, id(kernel.spec.ports[n]), _unknown_layout), wants)
        kernel.want isa Symbol ? only(result) : result
    end
end

function _attach_kernel!(ctx, spec::ReactiveKernels.KernelSpec, bindings)
    have = [spec.ports[n] for n in spec.have_names]
    want = [spec.ports[n] for n in spec.port_order]
    plan = ReactiveKernels.plan(spec.graph; have, want)
    # The original HAVE or the first authored field owns an alias group.
    names = Dict{ReactiveKernels.ValueId,Symbol}()
    for n in reverse(union(spec.have_names, spec.port_order))
        names[_field_id(spec,spec.ports[n])] = n
    end
    field(v) = get(names, _field_id(spec,v), v.name)
    for recipe in plan.recipes
        inputs = map(field, recipe.inputs)
        outputs = map(field, recipe.outputs)
        joint = length(outputs) > 1
        dest = joint ? Symbol("#joint", length(ctx.quantities) + 1) : only(outputs)
        portcall = applicable(ReactiveKernels.kernel_sourceop_form, recipe.op) &&
            ReactiveKernels.kernel_sourceop_form(recipe.op) === :portcall
        if portcall
            port = first(inputs)
            haskey(bindings, port) || throw(ArgumentError("supply a binding for callable field $port"))
            kernel = _sampler_binding(port, bindings[port])
            deps = Base.tail(inputs)
            kernel isa PureKernel && _bound_field_layout!(ctx, dest, deps, kernel)
        else
            kernel = _field_recipe(recipe)
            deps = inputs
            _layout_rule!(ctx, (dest,), deps) do args
                _field_layout(recipe, args)
            end
        end
        _source_recipe(ctx, true, dest, kernel, deps)
        if joint
            # Store a joint result once. Publish only the fields this recipe
            # owns: another selected producer may return a collateral output.
            _layout_rule!(identity, ctx, (dest,), outputs)
            for (i,v) in enumerate(recipe.outputs)
                get(plan.producer, _field_id(spec,v), nothing) === recipe || continue
                @kernel projection(x) = begin
                    result = x[i]
                end
                _source_recipe(ctx, true, field(v), PureKernel(projection; have=(:x,), want=:result), (dest,))
                _layout_rule!(xs -> only(xs)[i], ctx, (field(v),), (dest,))
            end
        end
    end
    for name in spec.port_order
        canonical = field(spec.ports[name])
        canonical === name && continue
        haskey(bindings, canonical) && continue
        _source_recipe(ctx, true, name, PureKernel(_phase_identity; have=(:x,), want=:value), (canonical,))
        _layout_rule!(only, ctx, (name,), (canonical,))
    end
    (; (n => field(spec.ports[n]) for n in spec.port_order)...)
end

"""
    compile_state_transition(state, update!, inputs; outputs, bindings=(;), hints=(;))
    compile_state_transition(state, :method!, inputs; outputs, bindings=(;), hints=(;), constants=(;))

Compile a pure RK state definition and a free update kernel into one
`SamplerTransition`. The first argument of the update method is the state.
The remaining arguments and keywords take their values from the named inputs.
Field equations are recomputed on demand after updates. `outputs` selects the
fields returned by the interpreter, native Julia transition and JAX module.
For a state with its own update methods, select the entry by name. Its fields
are in scope inside the method. Construction-time Boolean policies can be
supplied in `constants`.

Bind callable fields by name. Supply shape examples in `hints` for opaque
results. Building the method never evaluates a target or mutates the inputs.
"""
function compile_state_transition(state::ReactiveKernels.KernelSpec, update!::_KernelRoutine,
        inputs::NamedTuple; outputs=Tuple(state.want_names), bindings=(;), hints=(;))
    isempty(update!.positional) && throw(ArgumentError("the first update argument must be the phase point"))
    isempty(intersect(keys(inputs),keys(bindings))) || throw(ArgumentError("bind callable fields separately from numeric inputs"))
    for name in state.have_names
        haskey(inputs,name) || haskey(bindings,name) || throw(ArgumentError("missing phase-point input $name"))
    end
    for name in (Base.tail(update!.positional)..., update!.keywords...)
        haskey(inputs,name) || throw(ArgumentError("missing update argument $name"))
    end
    ctx = MethodSource(; inputs, hints)
    fields = _attach_kernel!(ctx, state, bindings)
    group = NamedTuple{(first(update!.positional),)}((fields,))
    method = kernel_method(ctx, update!; bindings, groups=group)
    selected = outputs isa Symbol ? (outputs,) : Tuple(outputs)
    _sampler_transition(method, method_prototypes(ctx), keys(inputs), selected)
end

function compile_state_transition(state::_KernelState, update::Symbol, inputs::NamedTuple;
        outputs, bindings=(;), hints=(;), constants=(;))
    ctx = MethodSource(; inputs, hints)
    kernels = (; (name => _sampler_binding(name,f) for (name,f) in pairs(bindings))...)
    method = kernel_method(ctx, state, update; bindings=kernels, constants)
    selected = outputs isa Symbol ? (outputs,) : Tuple(outputs)
    _sampler_transition(method, method_prototypes(ctx), keys(inputs), selected)
end
