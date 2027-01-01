# Import the producers selected by RK, including the choice between a density
# call and a joint density/gradient call. The method resolver then schedules
# these recipes around the ordered writes in the update kernel.
Base.@nospecializeinfer _spec_graph(@nospecialize(spec)) = getfield(spec, :graph)
Base.@nospecializeinfer _spec_ports(@nospecialize(spec)) = getfield(spec, :ports)
Base.@nospecializeinfer _spec_have(@nospecialize(spec)) = getfield(spec, :have_names)
Base.@nospecializeinfer _spec_want(@nospecialize(spec)) = getfield(spec, :want_names)

_field_id(@nospecialize(spec::ReactiveKernels.KernelSpec), value) =
    ReactiveKernels.canon_id(_spec_graph(spec), value.id)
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

function _source_parameter_names(src)::Vector{Symbol}
    names = src.names
    names isa Vector{Symbol} ? names : names isa Tuple ? _julia_names(names) :
        Symbol[n::Symbol for n in (names::AbstractVector)]
end

# The names a recipe's source spells for its inputs. A value that comes from a
# kernel called by a kernel is named after that call (`line.value`), and the
# source of its recipe still spells the called kernel's name (`value`).
function _recipe_parameters(recipe, src=ReactiveKernels.recipe_source(recipe))::Vector{Symbol}
    if src === nothing
        out = Vector{Symbol}(undef, length(recipe.inputs))
        for i in eachindex(recipe.inputs)
            out[i] = recipe.inputs[i].name
        end
        return out
    end
    _source_parameter_names(src)
end

# Build the layout environment for a recipe from `recipe_source`'s result:
# parameter values, captured and unassigned locals (in both `env` and
# `_OF_THE_BLOCK`), and `_MODULE_VALUES` for module constants. A captured local
# held in a `Core.Box` (assigned more than once around the kernel) has no fixed
# build-time value and gets `_unknown_layout`, as an unassigned one does.
function _recipe_source_env(names::Vector{Symbol}, args, src, @nospecialize(op=nothing))::Dict{Symbol,Any}
    env = Dict{Symbol,Any}()
    for i in eachindex(names)
        env[names[i]] = args[i]
    end
    if src !== nothing
        caps = src.captures::NamedTuple
        unassigned = src.unassigned::Vector{Symbol}
        _, boxed = nfields(caps) > 0 ? _equation_captures(op) : (nothing, nothing)
        if nfields(caps) > 0 || !isempty(unassigned)
            block = Dict{Symbol,Any}()
            cnames = fieldnames(typeof(caps))
            for i in 1:nfields(caps)
                k = getfield(cnames, i)::Symbol
                v = boxed !== nothing && k in boxed ? _unknown_layout : getfield(caps, i)
                block[k] = v
                haskey(env, k) || (env[k] = v)
            end
            for u in unassigned
                block[u] = _unknown_layout
                haskey(env, u) || (env[u] = _unknown_layout)
            end
            env[_OF_THE_BLOCK] = block
        end
    end
    env[_MODULE_VALUES] = true
    env
end

function _field_layout(recipe, args, again::Bool, arms=nothing, sizes=())
    src = ReactiveKernels.recipe_source(recipe)
    env = _recipe_values(recipe, args, sizes, src)
    again && (env[_SECOND_PASS] = true)
    isnothing(arms) || (env[_ARMS_APART] = arms)
    mod = src !== nothing && src.mod isa Module ? src.mod : _recipe_module(recipe)
    _layout_of_text(recipe.source, env, mod)
end
# The operands of a recipe under the names in its text. `sizes` has the axis of each that stands for a size, or `nothing`.
function _recipe_values(recipe, args, sizes=(), src=ReactiveKernels.recipe_source(recipe))
    names = _recipe_parameters(recipe, src)
    env = _recipe_source_env(names, args, src, recipe.op)
    for i in 1:min(length(names), length(sizes))
        size = sizes[i]
        isnothing(size) || _know_size!(env, names[i], size)
    end
    # A call of a value that the recipe holds itself, which the module of its type does not have under that name.
    x, op = recipe.source, recipe.op
    mod = src !== nothing && src.mod isa Module ? src.mod : _recipe_module(recipe)
    if Meta.isexpr(x, :call) && first(x.args) isa Symbol && !hasproperty(op, :mod) && op isa Function &&
            !isdefined(mod, first(x.args))
        block = haskey(env, _OF_THE_BLOCK) ? env[_OF_THE_BLOCK]::Dict{Symbol,Any} :
            (env[_OF_THE_BLOCK] = Dict{Symbol,Any}())
        block[first(x.args)] = op
    end
    env
end
# An equation that ReactiveKernels put into another one, for the layouts `args` of its operands.
function _inner_equation(op, args::Vector{Any}, env::Dict{Symbol,Any})
    text = ReactiveKernels.recipe_source(op, length(args))
    isnothing(text) && return _unknown_layout
    inner = _recipe_source_env(_source_parameter_names(text), args, text, op)
    foreach(k -> haskey(env, k) && (inner[k] = env[k]), (_SECOND_PASS, _ARMS_APART))
    _layout_of_text(text.body, inner, text.mod::Module)
end
# The layout of the values that one recipe of a kernel computes.
struct _RecipeLayout <: _EquationLayout
    recipe::ReactiveKernels.Recipe
end
(r::_RecipeLayout)(args; again::Bool=false, arms=nothing) = _field_layout(r.recipe, args, again, arms)
function _equation_text(r::_RecipeLayout, inputs, outputs)
    x = r.recipe.source
    x isa Expr ? _equation_text(Symbol[v.name for v in r.recipe.outputs], string(x)) : nothing
end

# The layouts of the values one selected RK cut computes, as `_MathLayout`.
struct _CutLayout <: _EquationLayout
    graph::ReactiveKernels.Graph
    ports::Dict{Symbol,ReactiveKernels.Value}
    plan::ReactiveKernels.Plan
    wants::Vector{Symbol}
    single::Bool
end
function (c::_CutLayout)(args; again::Bool=false, arms=nothing)
    id(v) = ReactiveKernels.canon_id(c.graph, v.id)
    values = Dict{ReactiveKernels.ValueId,Any}(id(v) => a for (v,a) in zip(c.plan.have, args))
    # The values that stand for a size, as `d` of `d = length(x)`, each with its axis.
    sizes = Dict{ReactiveKernels.ValueId,_NamedExtent}()
    for r in c.plan.recipes
        operands = Any[get(values, id(v), _unknown_layout) for v in r.inputs]
        # A choice can stand beside an operand without a layout, and an arm can be the known part of a tuple. So all that is
        # known goes on where the choices are looked for.
        all(_layout_known, operands) || !isnothing(arms) || continue
        given = Any[get(sizes, id(v), nothing) for v in r.inputs]
        result = _field_layout(r, operands, again, arms, given)
        _layout_known(result) || !isnothing(arms) || continue
        if again && result isa Int && length(r.outputs) == 1
            src = ReactiveKernels.recipe_source(r)
            mod = src !== nothing && src.mod isa Module ? src.mod : _recipe_module(r)
            size = _unless_refused(() -> _size_axis(r.source, _recipe_values(r, operands, given, src), mod), nothing)
            isnothing(size) || get(c.plan.producer, id(only(r.outputs)), nothing) !== r || (sizes[id(only(r.outputs))] = size)
        end
        fields = length(r.outputs) == 1 ? (result,) : result
        fields isa Tuple && length(fields) == length(r.outputs) || continue
        for (v, value) in zip(r.outputs, fields)
            get(c.plan.producer, id(v), nothing) === r && (values[id(v)] = value)
        end
    end
    result = Any[_for_a_name(get(values, id(c.ports[n]), _unknown_layout)) for n in c.wants]
    c.single ? only(result) : Tuple(result)
end

# A callable bound to an RK graph exposes equations just like the enclosing
# phase point. Propagate layout exemplars through its selected producers
# without evaluating the callable. An opaque equation can still take a hint.
Base.@nospecializeinfer function _own_layout(@nospecialize(kernel::PureKernel))
    wants = kernel.want isa Symbol ? (kernel.want,) : kernel.want
    wants isa Tuple && all(n -> n isa Symbol, wants) || return nothing
    spec = getfield(kernel, :spec)
    plan = ReactiveKernels.plan(spec; have=kernel.have, want=wants)
    # One result is handed as it is, also where its name is given in a tuple.
    _CutLayout(_spec_graph(spec), _spec_ports(spec), plan, _julia_names(wants), length(wants) == 1)
end
_own_layout(kernel::BlackBoxKernel) = _CallableLayout(getfield(getfield(kernel, :native), :callable))
_own_layout(@nospecialize(kernel)) = nothing

# The rule of `dest = name(deps...)` for a bound `kernel`. Every call has one, also
# where its results have examples already: a transposed vector is looked for there.
Base.@nospecializeinfer function _bound_layout!(ctx, name::Symbol, @nospecialize(dest), @nospecialize(deps),
        @nospecialize(kernel), results::Union{Nothing,_NamedResults}=nothing)
    isnothing(ctx.layouts) && return
    outputs, own = _source_names(ctx, dest), nothing
    all(n -> haskey(ctx.layouts.values, n), outputs) || (own = _own_layout(kernel))
    # `a, b = f(x)` takes the results of a kernel, each by its name, or the one result that is a tuple.
    dest isa Symbol || own isa _CutLayout && (own.single || length(own.wants) == length(outputs)) || (own = nothing)
    dest isa Symbol || own isa _CutLayout && own.single && (own = _PartsLayout(own, length(outputs)))
    _layout_rule!(_CallLayout(name, something(own, kernel), results), ctx, outputs, _source_names(ctx, deps))
end

# The parts of the one result of a kernel, where a line gives them to `count` names.
struct _PartsLayout <: _EquationLayout
    own::_CutLayout
    count::Int
end
function (p::_PartsLayout)(args; again::Bool=false, arms=nothing)
    result = p.own(args; again, arms)
    result isa Tuple && length(result) == p.count ? result : _unknown_layout
end

# The layouts of a mapped kernel's results: those of one cell, over all slices.
struct _MappedLayout <: _EquationLayout
    cell::_CutLayout
    name::Symbol
    ranks::Tuple
    results::Tuple
    numbers::Tuple
end
function (m::_MappedLayout)(args; again::Bool=false, arms=nothing)
    slices, counts = Any[], Int[]
    extent = nothing
    for (a, rank) in zip(args, m.ranks)
        if rank > 0
            a isa AbstractArray && ndims(a) == rank || throw(ArgumentError(
                "the comprehension over $(m.name) slices with $rank $(rank == 1 ? "index" : "indices") " *
                (a isa AbstractArray ? "an array with $(ndims(a)) axes" : "a $(typeof(a))") *
                "; a slice names every axis and counts along the last"))
            push!(counts, size(a, rank))
            last(counts) >= 1 || throw(ArgumentError("the comprehension over $(m.name) needs at least one cell"))
            if a isa _ShapeArray
                # Any mapped axis gives the result count. MappedKernel and
                # Procedures.Mapped check the lengths again at the call.
                extent = axes(a, rank)
                a = _slice_example(_ReadSlice{rank}(1), a, 1)
            else
                a = _mapped_slice(a, 1)
            end
        end
        push!(slices, a)
    end
    allequal(counts) || throw(DimensionMismatch(
        "the slices of the comprehension over $(m.name) differ in their numbers $counts"))
    layouts = map(m.cell(slices; again, arms), m.results, m.numbers) do x, result, number
        number && x isa AbstractArray && throw(ArgumentError(
            "`[t.$result for t in ...]` collects one number from every cell, and $result of $(m.name) is an array; " *
            "write `stack(t.$result for t in ...)`"))
        if !isnothing(extent) && x isa Union{Number,AbstractArray}
            _shape_array(_layout_eltype(x), (axes(x)..., extent))
        else
            x isa Number ? fill(x, first(counts)) : x isa AbstractArray ? similar(x, size(x)..., first(counts)) : _unknown_layout
        end
    end
    length(layouts) == 1 ? only(layouts) : layouts
end

function _phase_names(spec)
    # The original HAVE or the first authored field owns an alias group.
    names = Dict{ReactiveKernels.ValueId,Symbol}()
    ports = _spec_ports(spec)
    for n in reverse(union(_spec_have(spec), getfield(spec, :port_order)))
        names[_field_id(spec, ports[n])] = n
    end
    names
end

# A literal passed to a bound callable field, as a zero-input kernel.
function _field_literal_kernel(@nospecialize(value))
    expr = value isa Union{Symbol,Expr} ? QuoteNode(value) : value
    spec = ReactiveKernels.KernelSpec(
        Expr(:(=), Expr(:call, :argument), Expr(:block, Expr(:(=), :result, expr)));
        mod=@__MODULE__)
    PureKernel(spec; have=(), want=:result)
end

# Materialize one argument returned by `ReactiveKernels.call_arguments(recipe)`
# as a quantity slot in `ctx`: a graph `Value` resolves directly to its slot,
# a `KernelSpec` (expression, capture, or nested bound call) is attached through
# `_attach_kernel!`, and any literal becomes a constant derived quantity.
Base.@nospecializeinfer function _attach_field_argument!(ctx, recipe, slots::Vector{Symbol}, param_to_slot::Dict{Symbol,Any},
        @nospecialize(arg), @nospecialize(bindings::NamedTuple))
    if arg isa ReactiveKernels.Value
        rinputs = recipe.inputs
        for i in eachindex(rinputs)
            rinputs[i] === arg && return slots[i]
        end
        for i in eachindex(rinputs)
            rinputs[i].id == arg.id && return slots[i]
        end
        throw(ArgumentError("call argument $(arg.name) is not among the recipe's inputs"))
    elseif arg isa ReactiveKernels.KernelSpec
        ports = _spec_ports(arg)
        arg_names = Dict{ReactiveKernels.ValueId,Symbol}()
        rinputs = recipe.inputs
        for n in _spec_have(arg)
            slot = nothing
            for i in eachindex(rinputs)
                if rinputs[i].name === n
                    slot = slots[i]
                    break
                end
            end
            arg_names[_field_id(arg, ports[n])] = slot === nothing ? param_to_slot[n]::Symbol : slot::Symbol
        end
        want_names = _spec_want(arg)
        want_name = only(want_names)
        want_id = _field_id(arg, ports[want_name])
        haskey(arg_names, want_id) && return arg_names[want_id]
        tmp = _source_slot(ctx, _free_slot(ctx, Symbol("#arg_", length(ctx.quantities) + 1)))
        arg_names[want_id] = tmp
        _attach_kernel!(ctx, arg, bindings; requested=want_names, names=arg_names, prefix=tmp)
        return tmp
    end
    tmp = _source_slot(ctx, _free_slot(ctx, Symbol("#arg_", length(ctx.quantities) + 1)))
    kernel = _field_literal_kernel(arg)
    r = only(_spec_graph(getfield(kernel, :spec)).recipes)
    _layout_rule!(_RecipeLayout(r), ctx, (tmp,), ())
    _source_recipe(ctx, true, tmp, kernel, ())
    tmp
end

# Symbols read by an argument expression of a bound call, in source order,
# skipping quoted literals, property names, and keyword or named-tuple keys.
function _call_arg_symbols!(out::Vector{Symbol}, @nospecialize(x))
    if x isa Symbol
        x in out || push!(out, x)
    elseif x isa Expr && x.head ∉ (:quote, :inert)
        if x.head === :kw && length(x.args) == 2
            _call_arg_symbols!(out, x.args[2])
        elseif x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode
            _call_arg_symbols!(out, x.args[1])
        elseif x.head === :tuple
            for a in x.args
                if Meta.isexpr(a, :(=), 2)
                    _call_arg_symbols!(out, a.args[2])
                elseif Meta.isexpr(a, :parameters)
                    for p in a.args
                        _call_arg_symbols!(out, Meta.isexpr(p, (:(=), :kw), 2) ? p.args[2] : p)
                    end
                else
                    _call_arg_symbols!(out, a)
                end
            end
        else
            for a in x.args
                _call_arg_symbols!(out, a)
            end
        end
    end
    out
end

# Refuse a bound-call argument that reads a captured local reassigned in the
# enclosing block (`Core.Box`): `call_arguments` would keep its build-time value
# (or throw `UndefRefError` when unassigned). Check only names spelled in the
# arguments that are not inputs of the recipe.
function _check_boxed_call_arguments(recipe, params::Vector{Symbol})
    call = recipe.source
    Meta.isexpr(call, :call) || return nothing
    _, boxed = _equation_captures(recipe.op)
    isempty(boxed) && return nothing
    spelled = Symbol[]
    for arg in Iterators.drop(call.args, 1)
        _call_arg_symbols!(spelled, arg)
    end
    for name in spelled
        name in boxed && !(name in params) || continue
        throw(ArgumentError(
            "`$name` in `$(_text_said(call))` gets more than one value around the kernel, " *
            "and the method would keep the one it has now. " *
            "Give the value a name of its own before the kernel, as in `$(name)_now = $name`."))
    end
    nothing
end

# A recipe's inputs are its unique dependencies, not the positional arguments
# of a call. Ask `ReactiveKernels.call_arguments(recipe)` for each argument in
# call order and materialize expressions, captures, literals, and nested bound
# calls as derived quantities before calling the bound callable.
Base.@nospecializeinfer function _attach_field_call!(ctx, recipe, inputs, dest, @nospecialize(bindings::NamedTuple))
    params = _recipe_parameters(recipe)
    _check_boxed_call_arguments(recipe, params)
    slots = inputs isa Vector{Symbol} ? inputs : _julia_names(inputs::Tuple)
    arguments = _kernel_arguments(params, slots)
    callee = first(params)
    raw = ReactiveKernels.call_arguments(recipe)::Vector
    arg_slots = Symbol[]
    for arg in raw
        arg isa Pair && _kernel_no_keywords(callee, false)
        push!(arg_slots, _attach_field_argument!(ctx, recipe, slots, arguments, arg, bindings))
    end
    arguments[gensym(:result)] = dest
    env = _KernelScope(ctx, bindings, (;), (;), (;), arguments)
    _kernel_bound_call(env, true, dest, callee, Tuple(arg_slots))
end

# The `i`th value of a joint result. With a literal index, both emitters write
# `x[i]` in place. A read past the eighth is made where a method needs it, and
# the first one made for an index is kept and used for every later one, so
# that it is known as a field read wherever a method has it (`_part_index`).
const _TUPLE_PARTS = Any[]
for i in 1:8
    @eval let
        @kernel part(x) = begin
            result = x[$i]
        end
        push!(_TUPLE_PARTS, part)
    end
end
const _TUPLE_PARTS_PAST = Dict{Int,Any}()
const _TUPLE_PARTS_LOCK = ReentrantLock()
function _tuple_part(i)
    i <= length(_TUPLE_PARTS) && return PureKernel(_TUPLE_PARTS[i]; have=(:x,), want=:result)
    @kernel part(x) = begin
        result = x[i]
    end
    kept = lock(() -> get!(_TUPLE_PARTS_PAST, i, part), _TUPLE_PARTS_LOCK)
    PureKernel(kept; have=(:x,), want=:result)
end

# Whether the equation calls one of the kernel's inputs, as `value = f(x)` does for an input `f`.
_is_portcall(recipe) = ReactiveKernels.calls_input(recipe)
Base.@nospecializeinfer function _attach_kernel!(ctx, @nospecialize(spec::ReactiveKernels.KernelSpec), @nospecialize(bindings::NamedTuple);
        requested=getfield(spec,:port_order), names=_phase_names(spec), prefix=nothing, absent=Symbol[])
    graph, ports, order = _spec_graph(spec), _spec_ports(spec), getfield(spec,:port_order)
    have = [ports[n] for n in _spec_have(spec) if n ∉ absent]
    want = [ports[n] for n in order if n in requested]
    plan = ReactiveKernels.plan(graph; have, want)
    id(v) = ReactiveKernels.canon_id(graph, v.id)
    # A value inside the kernel of a phase point that is no field of it. The plan can name it twice, once where it is made
    # and once where it is read, so it has one name here for its id. A text can assign the name that is spelt so, and has
    # no way to say this value. So the value takes another name then (`_field_slot`).
    inside = Dict{ReactiveKernels.ValueId,Symbol}()
    field(v) = haskey(names, id(v)) ? names[id(v)] : isnothing(prefix) ? v.name :
        get!(() -> _field_slot(ctx, Symbol(prefix, :_, v.name), v.name; refuse=false), inside, id(v))
    for recipe in plan.recipes
        inputs = map(field, recipe.inputs)
        outputs = map(field, recipe.outputs)
        _recipe_identities!(ctx, recipe, inputs, n -> haskey(ports, n))
        joint = length(outputs) > 1
        dest = joint ? Symbol("#joint", length(ctx.quantities) + 1) : only(outputs)
        portcall = _is_portcall(recipe)
        if portcall
            port = first(inputs)
            isdefined(bindings, port) || throw(ArgumentError("supply a binding for callable field $port"))
            # `a, b = f(x)` takes the results of an `f` that names them in that order.
            _attach_field_call!(ctx, recipe, inputs, dest, joint ? _by_position(bindings, port) : bindings)
        else
            kernel = _field_recipe(recipe)
            deps = inputs
            _layout_rule!(_RecipeLayout(recipe), ctx, (dest,), deps)
            _source_recipe(ctx, true, dest, kernel, deps)
        end
        if joint
            # Store a joint result once. Publish only the fields this recipe
            # owns: another selected producer may return a collateral output.
            _layout_rule!(_layout_tuple, ctx, (dest,), outputs)
            for (i,v) in enumerate(recipe.outputs)
                get(plan.producer, id(v), nothing) === recipe || continue
                _source_recipe(ctx, true, field(v), _tuple_part(i), (dest,))
                _layout_rule!(xs -> only(xs)[i], ctx, (field(v),), (dest,))
            end
        end
    end
    # An `@recipe` declares a second producer of a field. The plan reads the
    # field from a joint result; a read that needs no other part of it can take
    # the second producer instead (`_choose_producers`). A recipe marked
    # `effectful = true` is no such producer: ReactiveKernels' planner never
    # chooses one, so the plan above holds none, and neither does this loop.
    for recipe in graph.recipes
        recipe.effectful && continue
        (length(recipe.outputs) != 1 || any(r -> r === recipe, plan.recipes)) && continue
        v = only(recipe.outputs)
        producer = get(plan.producer, id(v), nothing)
        (isnothing(producer) || producer === recipe || length(producer.outputs) == 1) && continue
        inputs = map(field, recipe.inputs)
        any(in(absent), inputs) && continue
        portcall = _is_portcall(recipe)
        all(n -> _declared(ctx, n), portcall ? Base.tail(Tuple(inputs)) : inputs) || continue
        portcall && !isdefined(bindings, first(inputs)) && continue
        _recipe_identities!(ctx, recipe, inputs, n -> haskey(ports, n))
        second = _free_slot(ctx, Symbol("#second_", field(v)))
        if portcall
            _attach_field_call!(ctx, recipe, inputs, second, bindings)
        else
            _source_recipe(ctx, true, second, _field_recipe(recipe), Tuple(inputs))
            _layout_rule!(_CallLayout(nothing, _field_recipe(recipe)), ctx, (second,), Tuple(inputs))
        end
        _layout_rule!(only, ctx, (second,), (field(v),))
        ctx.seconds[field(v)] = second
    end
    isnothing(prefix) || return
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
_read_fields!(out, ::Union{CopyFields,Supply}) = nothing
_read_fields!(out, x::Sequence) = foreach(i -> _read_fields!(out,i), x.instructions)
function _read_fields!(out, x::Union{Repeat,While})
    push!(out, x isa Repeat ? x.count : x.condition)
    x isa While && !isnothing(x.test) && _read_fields!(out, x.test)
    _read_fields!(out, x.body)
end
function _read_fields!(out, x::Choose)
    push!(out, x.condition)
    _read_fields!(out, x.yes)
    _read_fields!(out, x.no)
end

Base.@nospecializeinfer function _requested_fields(update!, fields, inputs, groups,
        @nospecialize(bindings::NamedTuple), outputs)
    probe = MethodSource(map(typeof,inputs))
    foreach(name -> _source_slot(probe,name), (values(fields)..., keys(inputs)...))
    method = first(_kernel_entry(probe, update!, bindings; groups, supplied=keys(inputs)))
    requested = Set{Symbol}(outputs)
    _read_fields!(requested, method.body)
    for quantity in method.graph.quantities
        union!(requested, quantity.dependencies)
    end
    # A field read from a copy is a field of the original.
    copies = Pair{Symbol,Symbol}[]
    _each_copy((d, n) -> push!(copies, d => n), method.body)
    while true
        count = length(requested)
        for (d, n) in copies
            d in requested && push!(requested, n)
        end
        length(requested) == count && return requested
    end
end

"""
    compile_state_transition(state, update!, inputs; outputs, bindings=(;), hints=(;), size_comparisons=:runtime)
    compile_state_transition(state, :method!, inputs; outputs, bindings=(;), hints=(;), constants=(;),
        stored_outside=(), size_comparisons=:runtime)
    compile_state_transition((state, more...), :method!, inputs; outputs, bindings=(;), hints=(;), constants=(;),
        stored_outside=(), size_comparisons=:runtime)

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

By default (`size_comparisons=:runtime`), a condition comparing two sizes,
such as `length(x) == length(y)` or `size(A, 2) < length(y)`, runs on each
call. Both arms must build. Only the selected arm runs, so a mismatch can
take a fallback before reading an element. Use `size_comparisons=:static`
to build only the arm selected by the examples, for instance when the other
arm reads a missing field. The method then checks the assumptions behind
that choice at entry. In either mode a size compared with an integer literal
or fixed integer in `constants` can still decide a branch at build time.
Ordinary `prepare_julia` inputs keep their example shapes. Declare inputs
whose lengths may change with `prepare_julia(s; data=(:x, :y))`.
Under JAX `vmap`, conditional target work can execute on both arms; cache
checks preserve results but do not promise per-lane evaluation counts.
For a state with its own update methods, select the entry by name. Its fields
are in scope inside the method.

A tuple of such states in place of the one builds the entry among the methods
of all of them. The states are one scope: a name is the same field in each, a
bank that one declares is the other's too, and a method of one calls a method
of another by its name where the name ends in `!`. A text that several methods
use is then written once, as a state of its own, and each method gives it with
the state that holds its entry. A function without `!` that a state's text
defines is a name of that text alone: a function that several states share is
a function of their module, marked `@traceable` for JAX and C++. Every state
needs its inputs, and two methods of one name are refused. An input of one
state whose name ends in `!` is an update that the state is given: the method
of that name where another of the states has it.

A call of a name that nothing defines is refused when the method is built. A
name is defined by the module, also below the text, by `bindings`, or by the
block around the text. A call in an arm that the build cuts is not asked.

What `constants` gives is fixed when the method is built: a `Bool`, an integer,
a `Symbol` or `nothing` by name, or a named tuple that fixes fields.
`constants=(; bucket=(; structured=true))` fixes `bucket.structured`, and the
other fields of an input `bucket` stay values of the run. A field that such a
table fixes holds for every call of the method: where the input has a field
of that name, the two agree when the method is built, the input's field is
not read when the method runs, and a call that gives another value there is
not refused. A `Symbol` of such a table names a field, as in
`values[family.scale]`. An update can be given a name that holds a `Symbol` or
`nothing`, as in `by_rule!(__self__, family)`, and decides its branches by it, as
in `if how == :normal` or `if isnothing(part)`. A branch
is decided at build, and only its chosen arm is built, where its condition is
such a value, `isnothing(x)`, `x isa T`, a size compared with an integer
(`size(x, 1) > 0`, `length(x) == 0`), or `!`, `&&` and `||` of these. `===`
and `!==` between two such values are decided too, with Julia's meaning:
`family === :normal`, `flag === 1`, which is false where `flag` is `true`, and
`x === nothing`, which is `isnothing(x)`. Between two numbers of the run they
are computed when the method runs, by their bits. Any other `===` is refused.
Between two arrays or two records it has no answer, since every value is a
copy in a kernel text: compare what the two hold, with `==`. Where the build
does not know that a side is a number, give it a name in a line before.
`if`, `c ? a : b` and `c && return x` mean the same. The arms can then differ in
shape and read a part that the other does not have. A part that is not there
is `nothing`: an input, a name that an equation of the state gives `nothing`,
a parameter with the default `nothing` that the call leaves out, or a name to
which an update gives `nothing`. The run has no value for such a name, nor
for one that takes a `Symbol` of `constants`, so the build follows it: a line
of the update can read it where every way of the run has passed the
assignment. Under a condition of the run, in a loop and after a `return` that
the run can take, a name keeps to one kind of value, and a field of the state
keeps to one kind in all updates. Anything else is refused where the method is
built. A literal `true` or `false` handed to a method that does not assign the
parameter decides a branch there. Any other name that an update assigns is a
value of the run, also where it is assigned from a size or from one of these
conditions: a branch on it has both arms. An update that assigns a name of
`constants`, or a name that an equation of the state fixed, is refused. When a
size or type decides a branch at build time, it comes from the example. The
method holds for the inputs that decide each such branch the same way, and
every way of running it refuses the others at entry, with a
`DimensionMismatch` for a size and an `ArgumentError` for a type.
`program_text` prints these as `holds at entry: ...`. A branch on the size of
a value that no array among the inputs gives, as that of `zeros(n)` for an
input `n`, is refused where the method is built: test `n`, or give it in
`constants`.

`pending = Vector{typeof(x)}(undef, n)` declares a bank: `n` values shaped like
`x`, which is a number, an array or a named tuple of those. An update reads
and writes one of them at a time, as `y = pending[i]` and `pending[i] = y`
with `i` or `i + 1` for the index. The length `n` is an integer, an input or a
power of an input such as `2^n`. A name can stand for one of these if the text
gives it no other value. Any other length is refused where the method is
built. The declaration allocates nothing. Each
field of the values is one array whose first axis counts the values, and these
arrays are entry values of the transition after `inputs`, named after the
bank and the field (`pending_first`). The transition holds arrays of the
example's size.

`stored_outside=(:rows,)` names arrays that an update of the state writes one
entry at a time inside a branch, as in `if picked; rows[slot] = point; end`.
Under JAX `vmap` a branch selects each array it writes whole, for every chain.
For a named array the branch only notes the index and the entry, and one store
follows the outermost branch, so the branch selects an index and an entry. The
values are the same when the array holds at least one entry, every path
through the branch writes it at most once, by index, and nothing in the branch
reads it after the write. The index is an `Int`, and the entry has the type
and the size of the one it replaces: where a write stands in its branch the
store converts what it is given, and the store after the branch takes the
index and the entry as the branch noted them. A text for which that does not
hold is refused, with the write named. An array that is not named is written
where the text says. A
quantity that no branch writes by index may be named too: there is no write to
move, and nothing says so.

Bind callable fields by name. A bound `PureKernel` can name its results, as
`want=(; value=:value, slope=:slope)` does: in an update, `r = f(x)` then reads
`r.value`, `(; value, slope) = f(x)` names them, and `value, slope = f(x)`
takes them in that order. An equation `r = f(x)`, of the state or of a pure
kernel that is given `f`, holds them as a named tuple, and an equation
`value, slope = f(x)` takes them in that order too.
A kernel that the calling module defines is the same thing in an update as
that kernel given in `bindings`: a name is looked up in `bindings` first and
in the module second, and the several results of such a kernel are a record
too. An update gives `f` to a kernel by name, as in `y = g(x + 1, f)`. Only
the argument that names the function has to be a plain name. `g` is a kernel,
or a derivative kernel of ReactiveKernels that is given in `bindings`.
The value of a function of `bindings`, of a method and of a kernel is a value
of its own: `y = sort!(f(x))` leaves `x` as it was, also where `f` returns its
argument, which Julia would sort too.
Such a call of a function without equations of its own becomes a kernel of
one equation, which names the function and what it is given. Two limits
follow. JAX and C++ read the code of the function that is called, so a host
callable that their printers do not translate is refused when the text is
printed, with its name: mark it `@traceable` or write it as a kernel. And a
method cannot be cut inside that function: `Procedures.cut_at` stops at a
call that the method leaves open, not inside a call that is filled.
Supply shape examples in `hints` for opaque
results, including storage for currently unavailable cached values. Building
the method never evaluates a target or mutates the inputs.
A number that the method makes has the type of its prototype, which `inputs`,
`hints` or the build gives it, in every way of running the method. Another type
is refused, and the refusal names the function, the value and both types. The
build refuses a function of `bindings` that Julia knows can return one, as
`x > 0 ? x : 0` can return an `Int` for a `Float64`: write `zero(x)` there.
What Julia cannot know before the call is refused at the call.
For a dense real SPD matrix, a published Cholesky factor is a
`LinearAlgebra.Cholesky` in Julia. In JAX it is the lower-triangular array
`L` satisfying `A = L * L'`.
"""
function compile_state_transition(state::ReactiveKernels.KernelSpec, update!::_KernelRoutine,
        inputs::NamedTuple; outputs=Tuple(_spec_want(state)), bindings=(;), hints=(;), cache_mode=:auto,
        size_comparisons=:runtime)
    _compile_state_transition(state, update!, inputs; outputs, bindings, hints, cache_mode, size_comparisons)
end
function _compile_state_transition(state, update!, inputs; outputs, bindings, hints, cache_mode=:auto,
        size_comparisons=:runtime, coordinates=())
    selected = _name_tuple(outputs)
    # The builder takes a named tuple. Whatever else gives names and functions
    # by `pairs`, a dictionary for one, is made into one here, as it always was.
    named = bindings isa NamedTuple ? bindings : (; pairs(bindings)...)
    method, prototypes, slots, storage = _update_method(state, update!, inputs, selected, named;
        hints, size_comparisons, coordinates)
    _sampler_transition(method, prototypes, _entry_with_storage(keys(inputs), storage), slots; names=selected, cache_mode,
        hinted=keys(hints))
end

# The inputs that only an alternative (`@recipe`) producer reads. Without
# them, the phase point has its other producer.
function _alternative_inputs(spec)
    graph = getfield(spec, :graph)
    id(v) = ReactiveKernels.canon_id(graph, v.id)
    alternative(r) = all(r.outputs) do v
        any(o -> o !== r && any(w -> id(w) == id(v), o.outputs), graph.recipes)
    end
    filter(getfield(spec, :have_names)) do n
        input = _field_id(spec, getfield(spec, :ports)[n])
        readers = [r for r in graph.recipes if any(v -> id(v) == input, r.inputs)]
        !isempty(readers) && all(alternative, readers)
    end
end

# A phase-point input without a value must be written before it is read.
function _check_supplied(ctx, body, missed, inputs, outputs)
    isempty(missed) && return
    method = MethodSpec(MethodGraph(ctx.quantities; implicit=ctx.predicates, ctx.seconds), body)
    d = _Demands(method, inputs)
    for n in missed
        held = Set{Symbol}((n,))
        _may(d, body, held) || _reads(d, _possible(d, body, held), outputs) || continue
        throw(ArgumentError("missing phase-point input $n; the update reads it before writing it"))
    end
end

function _transition_source(inputs, hints, selected, size_comparisons)
    size_comparisons === :runtime || size_comparisons === :static ||
        throw(ArgumentError("size_comparisons must be :runtime or :static, got $(repr(size_comparisons))"))
    ctx = MethodSource(; inputs, hints)
    ctx.build.given_back = collect(Symbol, selected)
    ctx.build.size_comparisons = size_comparisons
    ctx
end

# The method of an update on one phase point, with its exemplars and the
# quantities that hold the selected outputs. `bindings` holds the type of the
# user's function and stands before the `;` (`_standard_transition`). What is
# asked of it is asked of its names, `bound`: a closure over `bindings` would
# have its type in its own.
Base.@nospecializeinfer function _update_method(state, update!, inputs, selected,
        @nospecialize(bindings::NamedTuple); hints, size_comparisons=:static, coordinates=())
    isempty(update!.positional) && throw(ArgumentError("the first update argument must be the phase point"))
    bound = _julia_names(fieldnames(typeof(bindings)))
    any(n -> haskey(inputs,n), bound) && throw(ArgumentError("bind callable fields separately from numeric inputs"))
    absent = filter(n -> !haskey(inputs,n) && n ∉ bound, collect(Symbol,getfield(state, :have_names)))
    missed = setdiff(absent, _alternative_inputs(state))
    for name in (Base.tail(update!.positional)..., update!.keywords...)
        haskey(inputs,name) || name in bound || haskey(update!.defaults,name) ||
            throw(ArgumentError("missing update argument $name"))
    end
    names = _phase_names(state)
    fields = (; (n => names[_field_id(state,getfield(state, :ports)[n])] for n in getfield(state, :port_order))...)
    group = NamedTuple{(first(update!.positional),)}((fields,))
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
    kernels = _sampler_bindings(bindings)
    requested = _requested_fields(update!, fields, inputs, group, kernels, filter(n -> n ∉ update!.returns,selected))
    ctx = _transition_source(inputs, hints, selected, size_comparisons)
    _coordinate_axes!(ctx, coordinates)
    _attach_kernel!(ctx, state, kernels; requested, names, absent=setdiff(absent, missed))
    fields_read = filter(n -> n ∉ update!.returns && haskey(fields, n), selected)
    method, results, storage = _kernel_entry(ctx, update!, kernels; groups=group, supplied=keys(inputs),
        check=body -> _check_supplied(ctx, body, missed, keys(inputs), map(n -> fields[n], fields_read)))
    method, method_prototypes(ctx), map(n -> _output_slot(results,n), selected), storage
end

compile_state_transition(state::_KernelState, update::Symbol, inputs::NamedTuple; kwargs...) =
    compile_state_transition((state,), update, inputs; kwargs...)

# The method `update` among the methods of several states, as `kernel_method` builds it from a tuple of states.
# `bindings` comes by keyword and holds the type of the user's function, so
# Julia makes this method's two pieces for each new target. They only make a
# named tuple of whatever gives names and functions by `pairs`, a dictionary for
# one, and hand it on before a `;` (`_standard_transition`,
# `test/builder_new_target.jl`).
function compile_state_transition(states::Tuple{_KernelState,Vararg{_KernelState}}, update::Symbol, inputs::NamedTuple;
        outputs, bindings=(;), hints=(;), constants=(;), cache_mode=:auto, stored_outside=(), size_comparisons=:runtime)
    named = bindings isa NamedTuple ? bindings : (; pairs(bindings)...)
    _state_transition(states, update, inputs, named, outputs, hints, constants, cache_mode, _name_tuple(stored_outside),
        size_comparisons)
end
# What is asked of `bindings` is asked of its names, `bound`, and a loop makes
# its kernels (`_update_method`, `_sampler_bindings`).
Base.@nospecializeinfer function _state_transition(states, update, inputs, @nospecialize(bindings::NamedTuple),
        outputs, hints, constants, cache_mode, stored_outside::Tuple, size_comparisons)
    bound = _julia_names(fieldnames(typeof(bindings)))
    phases = NamedTuple{filter(n -> inputs[n] isa ReactiveKernels.KernelSpec,keys(inputs))}(inputs)
    inputs = Base.structdiff(inputs,phases)
    for (name,spec) in pairs(phases), n in getfield(spec, :have_names)
        haskey(inputs,n) || n in bound || throw(ArgumentError("missing input $n of the phase point $name"))
    end
    # An update among the inputs of one state may be an update of another of the states.
    updates = Symbol[]
    foreach(state -> append!(updates, keys(getfield(state, :methods))), states)
    for state in states
        available = union(keys(inputs),bound,keys(constants),keys(state.defaults),keys(phases))
        for n in state.inputs
            n in available || (_names_update(n) && n in updates) || throw(ArgumentError(_names_update(n) ?
                "the state has no update for its input `$n`; bind one, as in `bindings=(; $n = ...)`" :
                "missing state input $n"))
        end
    end
    for n in keys(inputs)
        n in bound || haskey(constants,n) || continue
        # `constants` can fix fields of an input that is a named tuple, and of the named tuples in an input that is a tuple.
        n ∉ bound && (inputs[n] isa NamedTuple && constants[n] isa NamedTuple ||
            inputs[n] isa Tuple && constants[n] isa Tuple) && continue
        throw(ArgumentError("numeric input $n was also supplied as a binding or constant"))
    end
    any(n -> haskey(constants,n), bound) && throw(ArgumentError("a name has both a binding and a constant"))
    selected = _name_tuple(outputs)
    _check_own_outputs(states, update, selected)
    ctx = _transition_source(inputs, hints, selected, size_comparisons)
    kernels = _sampler_bindings(bindings)
    (body,), records, storage = _kernel_bodies(ctx, states, (update,), kernels, constants, (;); phases, stored_outside)
    # The variable of a loop is no output. The last round's value of it needs a name of the state.
    for n in selected
        within = haskey(records, n) || _declared(ctx, n) ? nothing : _own_elsewhere(ctx, [n])
        isnothing(within) || throw(ArgumentError("the state has no value `$n` to give back as an output. $within"))
    end
    given_back = filter!(n -> n isa Symbol, Any[get(records, n, n) for n in selected])
    method = MethodSpec(method_graph(ctx, body; outputs=given_back), body)
    slots = map(n -> _output_slot(records,n), selected)
    _sampler_transition(method, method_prototypes(ctx), _entry_with_storage(keys(inputs), storage), slots;
        names=selected, cache_mode, hinted=keys(hints), listed=n -> _listed(ctx, n))
end
