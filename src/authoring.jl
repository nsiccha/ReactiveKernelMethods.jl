"""
    MethodSource(types; quantities=Quantity[], groups=(;))

Construction context for an authored method. A group names quantities that
move together, such as the fields of a phase point. Types specialize the
numerical RK recipes. Construction never calls a target or draws a sample.
"""
mutable struct MethodSource
    types::Dict{Symbol,Any}
    quantities::Vector{Quantity}
    index::Dict{Symbol,Int}
    groups::NamedTuple
    predicates::Dict{Symbol,Any}
    layouts::Union{Nothing,_SourceLayouts}
    # Records (kernel_records.jl): the names with an entry value, the writable
    # fields whose equation only gives their first value, and the quantities
    # already made for `x.field`, for a whole named tuple and for a phase point.
    entries::Set{Symbol}
    roots::Set{Symbol}
    projections::Dict{Pair{Symbol,Symbol},Symbol}
    packs::Dict{Any,Symbol}
    packed::Dict{Any,Symbol}
    instances::Dict{Any,Any}
    seconds::Dict{Symbol,Symbol}
    # What the build has decided: the values it knows and the sizes that chose a branch (kernel_static.jl).
    build::_BuildFacts
end
function MethodSource(types; quantities=Quantity[], groups=(;))
    qs = collect(Quantity, quantities)
    MethodSource(Dict{Symbol,Any}(pairs(types)), qs, Dict(q.name=>i for (i,q) in enumerate(qs)),
        groups, Dict{Symbol,Any}(), nothing, Set{Symbol}(), Set{Symbol}(), Dict{Pair{Symbol,Symbol},Symbol}(),
        Dict{Any,Symbol}(), Dict{Any,Symbol}(), Dict{Any,Any}(), Dict{Symbol,Symbol}(), _BuildFacts())
end
# The same source, which keeps the quantities that it has now when a later pass of the build renames or merges them.
_as_it_is(s::MethodSource) = MethodSource(s.types, copy(s.quantities), copy(s.index), s.groups, s.predicates, s.layouts,
    copy(s.entries), copy(s.roots), copy(s.projections), s.packs, s.packed, s.instances, s.seconds, s.build)
"""
    MethodSource(; inputs, hints=(;), quantities=Quantity[], groups=(;))

Use physical input values as shape and type exemplars. Supply an exemplar in
`hints` for an opaque result whose layout the method cannot derive.
"""
function MethodSource(; inputs::NamedTuple, hints::NamedTuple=(;), quantities=Quantity[], groups=(;))
    s = MethodSource((;); quantities,groups)
    s.layouts = _SourceLayouts()
    for (n,value) in pairs(inputs)
        push!(s.entries, _source_slot(s,n))
        _record_layout!(s,n,value)
    end
    for (n,value) in pairs(hints)
        if value isa _LikeEntry
            _record_layout!(s, n, value.example)
            _coordinate_axes!(s, (n,), value.name)
        else
            _record_layout!(s,n,value)
        end
    end
    s
end
# `bodies` are the instructions of the methods built from `s`. They say which
# sizes that decided a branch are sizes of the entries (`_entry_conditions`),
# and whether a bank's length is a number that every run has as the example has
# it (`_check_bank_lengths`). The graph keeps what that check found, for an instruction that is attached to it
# later (`_check_kept_lengths`). With the names that the caller gets back, `outputs`, an equation that nothing reads
# needs no shape (`_leave_out!`). Without them the caller can still ask the graph for every name.
function method_graph(s::MethodSource, bodies...; outputs=nothing)
    _resolve_layouts!(s, isnothing(outputs) ? nothing : _names_needed(s, bodies, outputs))
    lengths = _check_bank_lengths(s, bodies)
    MethodGraph(s.quantities; implicit=s.predicates, s.seconds, layouts=method_layouts(s), declared=_declarations(s, lengths),
        conditions=append!(_entry_conditions(s, bodies), _room_conditions(s, lengths)), entry_types=method_entry_types(s),
        lengths, unassigned=s.build.unassigned)
end

function _source_slot(s, n::Symbol)
    get!(s.index,n) do
        push!(s.quantities,Quantity(n))
        length(s.quantities)
    end
    n
end
Base.@nospecializeinfer _source_names(s, @nospecialize(names)) = Tuple(_source_names!(Symbol[],s,names))
function _source_names!(out, s, @nospecialize(names))
    if names isa Tuple
        for i in 1:nfields(names)
            _source_names!(out,s,getfield(names,i))
        end
    elseif isdefined(s.groups,names::Symbol)
        for name in getfield(s.groups,names)
            push!(out,_source_slot(s,name))
        end
    else
        push!(out,_source_slot(s,names))
    end
    out
end

Base.@nospecializeinfer function _source_recipe(s, derived, @nospecialize(dest), @nospecialize(kernel), @nospecialize(inputs))
    outputs = _source_names(s,dest)
    deps = _source_names(s,inputs)
    if kernel isa PureKernel && isnothing(getfield(kernel,:types)) &&
            (!isnothing(s.layouts) || all(n -> haskey(s.types,n),_julia_names(deps)))
        have = getfield(kernel,:have)
        # The same kernel with the types of its ports. It keeps the callee
        # slot, so two such copies of one kernel are still the same kernel
        # (`===`), which is how two lanes are found to compute one equation.
        kernel = PureKernel(getfield(kernel,:spec), getfield(kernel,:prepared), have, getfield(kernel,:want),
            _source_ports(s, have, deps), getfield(kernel,:callee))
    end
    if kernel isa _IndexedStorage && !isnothing(s.layouts)
        _layout_rule!(s,outputs,deps) do args
            _slice_example(kernel,args...)
        end
    end
    parts = derived || length(outputs) == 1 || !(kernel isa PureKernel) ? nothing : _separate_results(s, kernel, outputs, deps)
    isnothing(parts) || return Sequence(parts...)
    if derived
        length(outputs) == 1 || throw(ArgumentError("one line among the equations of a state gives values to " *
            join((_said_name(s, n) for n in outputs), ", ", " and ") * ", and the build cannot take it apart. Give each " *
            "name a line of its own"))
        name = only(outputs)
        i = s.index[name]
        isnothing(s.quantities[i].kernel) || throw(ArgumentError("duplicate recipe for $(_said_bare(s, name))"))
        s.quantities[i] = Quantity(name,deps,kernel)
        return Sequence()
    end
    Transition(outputs,kernel,deps)
end

# `a.f(x)`, where the text did not know what `a` is (`_src_assignment`). A step's own kernel, which a value in the scope of
# the text can hold, is the kernel of the step. A function, and a kernel of a module that is defined below the text, are
# called in the equation that `equation` makes.
Base.@nospecializeinfer _source_called(s, derived, @nospecialize(dest), @nospecialize(f), @nospecialize(inputs),
        @nospecialize(equation)) =
    f isa _MethodKernel ? _source_called(s,derived,dest,f,inputs) : equation()

# The same for a kernel that the text calls by a value and not by a name.
Base.@nospecializeinfer function _source_called(s, derived, @nospecialize(dest), @nospecialize(kernel), @nospecialize(inputs))
    _whole_identities!(s, nothing, kernel, inputs)
    _source_recipe(s, derived, dest, kernel, inputs)
end

# `a, b = f(x), g(y)` as one equation per value, when no equation shares work
# with another and no assignment changes a value that is read or assigned here.
Base.@nospecializeinfer function _separate_results(s, @nospecialize(kernel::PureKernel), outputs, deps)
    have, want = getfield(kernel, :have), getfield(kernel, :want)
    want isa Tuple && length(want) == length(outputs) && getfield(kernel, :spec) isa ReactiveKernels.KernelSpec || return nothing
    whole = _wholes(s)
    any(out -> any(n -> n !== out && _kernel_affected(s, n, (out,), whole), (deps..., outputs...)) || out in deps, outputs) &&
        return nothing
    spec, types = getfield(kernel, :spec), getfield(kernel, :types)
    given = Dict(_field_id(spec, getfield(spec, :ports)[h]) => i for (i, h) in enumerate(have))
    parts = MethodInstruction[]
    for (out, w) in zip(outputs, want)
        id = _field_id(spec, getfield(spec, :ports)[w])
        producers = [r for r in getfield(spec, :graph).recipes if any(v -> _field_id(spec, v) == id, r.outputs)]
        length(producers) == 1 && !haskey(given, id) || return nothing
        recipe = only(producers)
        reads = sort!(unique!([get(given, _field_id(spec, v), 0) for v in recipe.inputs]))
        length(recipe.outputs) == 1 && 0 ∉ reads || return nothing
        names = Tuple(deps[i] for i in reads)
        ports = Tuple(have[i] for i in reads)
        kinds = types isa _SourcePorts ? _SourcePorts(types.types, ports, names) :
            isnothing(types) ? nothing : NamedTuple{ports}(Tuple(types[p] for p in ports))
        push!(parts, Transition((out,), _pure_kernel(spec, ports, w, kinds), names))
    end
    parts
end

Base.@nospecializeinfer function _source_ports(s, @nospecialize(ports::Tuple), @nospecialize(names::Tuple))
    if !isnothing(s.layouts) && any(n -> !haskey(s.types,n),_julia_names(names))
        return _SourcePorts(s.types,ports,names)
    end
    NamedTuple{ports}(Tuple(Any[get(s.types,n,Any) for n in _julia_names(names)]))
end

# The layouts of an equation's values. Its fields have the same types for every
# equation, where a closure would carry the types of its ports and expressions.
# `later` are the functions that it calls and that the module of the text did
# not have when the text was read (`_kr_below`).
struct _MathLayout <: _EquationLayout
    ports::Vector{Symbol}
    expressions::Vector{Any}
    author::Module
    held::Dict{Symbol,Any}    # what the block around the text binds (`_TextPlace`)
    later::Vector{Any}
    spelling::Tuple           # renamed input ports => names in the author's text
end
_MathLayout(ports, expressions, place, later=(), spelling=()) =
    _MathLayout(ports, expressions, place.author, place.held, Any[later...], spelling)
_MathLayout(ports, expressions, author::Module) = _MathLayout(ports, expressions, _TextPlace(author))
function _math_values(m::_MathLayout, args, again::Bool, arms=nothing)
    env = _kernel_arguments(m.ports,args)
    isempty(m.held) || (env[_OF_THE_BLOCK] = m.held)
    again && (env[_SECOND_PASS] = true)
    if !isnothing(arms)
        env[_ARMS_APART] = arms
        isempty(m.spelling) || (env[_ARM_NAMES] = m.spelling)
    end
    isempty(m.later) || (env[_CALLED_LATER] = m.later)
    env
end
function (m::_MathLayout)(args; again::Bool=false, arms=nothing)
    env = _math_values(m,args,again,arms)
    results = Any[_layout_of_text(x,env,m.author) for x in m.expressions]
    length(results) == 1 ? only(results) : Tuple(results)
end
function _equation_text(m::_MathLayout, inputs, outputs)
    # The package writes some equations itself, as `x[i]` for a read at a vector of indices. The quantities
    # stand in the place of its names, so that the text is the author's `A[rows]`.
    ours = m.author === @__MODULE__
    ours && !all(_plain_name, inputs) && return nothing
    w, y = length(m.expressions) == 1 ? _filled(only(m.expressions)) : (nothing, nothing)
    isnothing(w) || return all(_plain_name, outputs) ? "$(only(outputs)) .= $y" : string(y)
    names = Dict{Symbol,Symbol}(ours ? zip(m.ports, inputs) : ())
    written = String[]
    for x in m.expressions
        x = _with_names(x, names)
        # A name or a number alone has a shape.
        push!(written, x isa Expr ? string(_short_names(x)) : x isa Symbol ? String(x) : "...")
    end
    _equation_text(outputs, join(written, ", "))
end
_with_names(@nospecialize(x), names) = x isa Symbol ? get(names, x, x) :
    x isa Expr ? Expr(x.head, Any[_with_names(a, names) for a in x.args]...) : x

# The layouts of the results of a kernel's call, one for each name that takes one. The call alone gives them under the
# names of the results (`_kernel_example`).
struct _ResultsLayout <: _EquationLayout
    call::_MathLayout
end
function (r::_ResultsLayout)(args; again::Bool=false, arms=nothing)
    results = r.call(args; again, arms)
    results isa NamedTuple ? Tuple(results) : results
end
_equation_text(r::_ResultsLayout, inputs, outputs) = _equation_text(r.call, inputs, outputs)

# ReactiveKernels puts the equations of a kernel in the place of its call, and finds the kernel in the module of the text
# alone. An equation that calls one is refused where the block around the text gives the name another value.
function _check_kernels_there(place)
    for (f, held) in place.held
        isdefined(place.author, f) || continue
        of_module = getglobal(place.author, f)
        of_module isa ReactiveKernels.KernelSpec && held !== of_module && _refuse_hidden(f)
    end
end

Base.@nospecializeinfer function _source_math(s, derived, @nospecialize(dest), @nospecialize(spec), @nospecialize(ports::Tuple),
        @nospecialize(names::Tuple), @nospecialize(want), @nospecialize(expressions::Tuple), @nospecialize(spelling::Tuple),
        place, @nospecialize(later::Tuple=()))
    _check_kernels_there(place)
    _source_equation(s,derived,dest,spec,ports,names,want,expressions,spelling,place,later)
end
Base.@nospecializeinfer function _source_equation(s, derived, @nospecialize(dest), @nospecialize(spec), @nospecialize(ports::Tuple),
        @nospecialize(names::Tuple), @nospecialize(want), @nospecialize(expressions::Tuple), @nospecialize(spelling::Tuple),
        place, @nospecialize(later::Tuple))
    types = _source_ports(s,ports,names)
    if !isnothing(s.layouts)
        _called_identities!(s,expressions,ports,names,place)
        parameters = _julia_names(ports)
        rule = _LayoutRule(names,_source_names(s,dest),_MathLayout(parameters,Any[expressions...],place,later,spelling))
        _layout_rule!(rule.infer,s,rule.outputs,names)
        push!(get!(Vector{Any},s.build.computed,spec),rule)
        w, u = length(expressions) == 1 ? _filled(only(expressions)) : (nothing,nothing)
        at = Dict{Any,Symbol}(zip(parameters,rule.inputs))
        if haskey(at,w) && (haskey(at,u) || u isa Expr) && !_holds_symbol(u,w)
            haskey(at,u) && _layout_rule!(_FilledLayout(s,at[u]),s,(at[u],),(at[w],))
            # In `lent.Vt .= A` or `lent.Vt .= 2 .* A` the type of the field can be known without its shape. Ask the
            # right side for that shape without asking for the shape of the field itself.
            ports_rhs = filter(!=(w), parameters)
            rhs = _MathLayout(ports_rhs, Any[u], place, later)
            _layout_rule!(_FilledLayout(s,at[w],rhs),s,(at[w],),Tuple(at[p] for p in ports_rhs))
        end
    end
    _source_recipe(s,derived,dest,_pure_kernel(spec,ports,want,types),names)
end

# Whether a part of `dest` is one name where `src` has a written tuple, or the other way round. A group is a name that
# stands for several slots, which a tuple fills one by one.
Base.@nospecializeinfer function _packs_or_unpacks(s, @nospecialize(dest), @nospecialize(src))
    if dest isa Tuple && src isa Tuple
        return length(dest) == length(src) && any(i -> _packs_or_unpacks(s,dest[i],src[i]), eachindex(dest))
    end
    dest isa Tuple && return !isdefined(s.groups,src::Symbol)
    src isa Tuple && return !isdefined(s.groups,dest::Symbol)
    false
end
Base.@nospecializeinfer function _source_copy(s,@nospecialize(dest),@nospecialize(src), @nospecialize(tuple_expression=nothing))
    lhs,rhs = _source_names(s,dest),_source_names(s,src)
    # `r = (w,)` and `r, q = (w,), v` have as many names on the left as on the right, and are no copies.
    if length(lhs) != length(rhs) || !isnothing(tuple_expression) && _packs_or_unpacks(s,dest,src)
        isnothing(tuple_expression) || return tuple_expression()
        throw(DimensionMismatch("method tuple assignment"))
    end
    if !isnothing(s.layouts)
        for (out,input) in zip(_julia_names(lhs),_julia_names(rhs))
            _layout_rule!(only,s,(out,),(input,))
            _layout_rule!(_layout_back,s,(input,),(out,))
        end
    else
        # A source of types alone, as the first pass over a free update has: the copy of a named tuple has its type, so
        # that a draw from it and a write into it find its fields (`_whole_type`).
        for (out,input) in zip(_julia_names(lhs),_julia_names(rhs))
            T = _whole_type(s,input)
            isnothing(T) || get!(s.types,out,T)
        end
    end
    length(lhs)==1 ? Assign(only(lhs),only(rhs)) : Publish(lhs,rhs)
end

_src_ref(name) = GlobalRef(@__MODULE__,name)
_src_call(name,args...) = Expr(:call,_src_ref(name),args...)
_src_splice(x) = Meta.isexpr(x,:$)
_src_name(x::Symbol) = QuoteNode(x)
function _src_name(x)
    _src_splice(x) && return only(x.args)
    Meta.isexpr(x,:tuple) && return Expr(:tuple,_src_name.(x.args)...)
    throw(ArgumentError("expected a quantity name or tuple, got $x"))
end
# Whether `lhs` and `rhs` are names, or tuples with the same parts at every depth.
_src_same_parts(lhs, rhs) = Meta.isexpr(lhs,:tuple) && Meta.isexpr(rhs,:tuple) ?
    length(lhs.args) == length(rhs.args) && all(splat(_src_same_parts), zip(lhs.args,rhs.args)) :
    !Meta.isexpr(lhs,:tuple) && !Meta.isexpr(rhs,:tuple)
_src_isname(x) = x isa Symbol || _src_splice(x) || (Meta.isexpr(x,:tuple) && all(_src_isname,x.args))

# A call to a captured free method resolves its field dynamically. Keep the
# lexical spelling as the RK port while binding it to the resolved quantity.
function _src_port_hint(x, fields=true)
    x isa QuoteNode && return x.value isa Symbol ? x.value : nothing
    x isa Symbol && return x
    _src_splice(x) && return _src_port_hint(only(x.args), fields)
    Meta.isexpr(x, :call) || return nothing
    op = first(x.args)
    op in (_src_ref(:_kernel_slots), _src_ref(:_kernel_written_slots), _src_ref(:_kernel_operand), _src_ref(:_kernel_target),
        _src_ref(:_kernel_part_target), _src_ref(:_kernel_single_slot), _src_ref(:_kernel_expression_value)) &&
        return _src_port_hint(last(x.args), fields)
    op === _src_ref(:_kernel_ref) || fields && op === _src_ref(:_kernel_field) || return nothing
    _src_port_hint(last(x.args), fields)
end

# The reads of `w` in `2 .* w` and `transpose(w)` can have different ports: the latter also checks for a
# method of the state. Keep both reads. Only a diagnostic uses the original name. A field's last part
# alone does not identify it, and an author can have a name such as `input_w` too.
function _src_port_spelling(ports, names)
    spelling = Pair{Symbol,Symbol}[]
    for i in eachindex(ports)
        name = _src_port_hint(names[i], false)
        name isa Symbol && name !== ports[i] && Base.isidentifier(name) && push!(spelling, ports[i] => name)
    end
    Tuple(spelling)
end

# The RK definition shares a lexical namespace with the Julia calls in its
# equations. Keep the names of those functions and modules available there.
function _src_globals!(used, x)
    x isa Expr && !_src_splice(x) || return
    # A port must not take a name that a part of `x` binds: an anonymous function
    # or a generator, with what it declares, a `let`, a loop or a function.
    x.head === :-> && union!(used, _arrow_names(x))
    x.head === :generator && _walk_generator((part, names) -> (union!(used, names); part), x)
    _binds_names(x) && foreach(part -> union!(used, last(part)), _named_parts(x))
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args), :tuple))
        f = first(x.args)
        # A quantity in a larger head, as the `u` of `(y -> y * u).(w)`, is left there by its name (`_src_operands`), so
        # its port must have that name, and it is not among these.
        while Meta.isexpr(f, :.)
            f = first(f.args)
        end
        f isa Symbol && push!(used, f)
        at = _reduced_by(f, @view x.args[2:end])
        isnothing(at) || push!(used, x.args[at+1])
    end
    x.head === :comparison && union!(used, filter(op -> op isa Symbol, x.args[2:2:end]))
    foreach(a -> _src_globals!(used, a), x.args::Vector{Any})
end

# The names in `x` that stand in the head of a call: `f`, the `M` of `M.f(a)` and the `kernels` of `kernels[1](a)`; the
# function that `sum(f, a)` hands on; and the operators of `a < b < c`. `own` are the names that a function or a
# generator around `x` binds. They are none of the block's, and `_` cannot be read at all. `head` says that `x` stands in
# such a head itself.
function _src_called!(called, x, own=(), head=false)
    x isa Symbol && head && x ∉ own && push!(called, x)
    x isa Expr && !_src_splice(x) && x.head !== :quote || return
    if x.head === :->
        return _src_called!(called, last(x.args), (own...,_kr_own_names(first(x.args))...))
    elseif x.head === :generator
        _walk_generator((part,bound) -> (_src_called!(called,part,(own...,bound...)); part),x)
        return
    end
    call = x.head === :call || (x.head === :. && Meta.isexpr(last(x.args),:tuple))
    called_at(i) = call && i == 1 || x.head === :comparison && iseven(i)
    at = call ? _reduced_by(first(x.args), @view x.args[2:end]) : nothing
    isnothing(at) || _src_called!(called, x.args[at+1], own, true)
    for i in eachindex(x.args)
        _src_called!(called, x.args[i], own, head || called_at(i))
    end
end

# The code that tells the build where the text `x` stands (`_TextPlace`): its module `author`, and of each name that a
# call in `x` calls what the block around the text gives it.
function _src_place(x, author)
    called = Set{Symbol}()
    _src_called!(called, x)
    _src_place_of(sort!(unique!(Symbol[_kr_undotted(f) for f in called])), author)
end
_src_place_of(names, author) =
    _src_call(:_text_place, author, QuoteNode(Tuple(names)), Expr(:tuple, (_src_held(f) for f in names)...))
# The code for what the block around the text gives the name `f`: `_not_built` where no block binds it, and
# `_unknown_layout` where the block has given it no value yet. `Expr(:islocal, f)` is Julia's own answer whether a block
# binds `f`, and is known where the code is lowered. The code stands in a function that the build calls, so a block can
# give `f` its value below the text.
_src_held(f) = Expr(:if, Expr(:islocal,f), Expr(:if, Expr(:isdefined,f), f, _src_ref(:_unknown_layout)), _src_ref(:_not_built))

function _src_port!(used, expression, fallback, prefix)
    hint = _src_port_hint(expression)
    name = isnothing(hint) || !Base.isidentifier(String(hint)) ? fallback : hint
    name in used && (name = Symbol(prefix, name))
    stem = name
    index = 2
    while name in used
        name = Symbol(stem, "_", index)
        index += 1
    end
    push!(used, name)
    name
end

function _src_operands(x, names, ports, used, caller, own=())
    x isa Symbol && x in own && return x
    if _src_splice(x) || (x isa Symbol && !_kernel_literal(x))
        arg = _src_name(x)
        i = findfirst(==(arg), names)
        if isnothing(i)
            push!(names,arg)
            push!(ports,_src_port!(used, x, Symbol(:input_,length(names)), "input_"))
            i = length(names)
        end
        return ports[i]
    end
    x isa Expr || return x
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args),:tuple))
        callee = first(x.args)
        args = x.args[2:end]
        # In sum(abs2, q), abs2 is Julia code and q is a method quantity.
        at = _reduced_function(callee, args, caller)
        return Expr(x.head,callee,(i === at ? y : _src_operands(y,names,ports,used,caller,own) for (i,y) in enumerate(args))...)
    elseif x.head === :kw
        return Expr(:kw, first(x.args), _src_operands(last(x.args),names,ports,used,caller,own))
    elseif x.head === :->
        header, body = x.args
        return Expr(:->, header, _src_operands(body,names,ports,used,caller,(own...,_arrow_names(x)...)))
    elseif x.head === :generator
        return _walk_generator((part,bound) -> _src_operands(part,names,ports,used,caller,(own...,bound...)),x)
    elseif _binds_names(x)
        return _walk_names((part,bound) -> _src_operands(part,names,ports,used,caller,(own...,bound...)),x)
    elseif x.head === :comparison
        # The operators of `a < b < c`, at the even places, are Julia code too.
        return Expr(:comparison, (iseven(i) ? y : _src_operands(y,names,ports,used,caller,own) for (i,y) in enumerate(x.args))...)
    end
    Expr(x.head,(_src_operands(y,names,ports,used,caller,own) for y in x.args)...)
end

function _src_math(ctx,dest,rhs,derived,line,caller)
    names,ports = Any[], Symbol[]
    # `a, b` is a result for each of its parts. `(; a, b)` is a `:tuple` too, and one value.
    # A tuple with one part that is given to one name, as in `r = (w,)`, is one value too: `r` is not `w`.
    values = Meta.isexpr(rhs,:tuple) && !_is_record(rhs) && !(length(rhs.args) == 1 && !Meta.isexpr(dest,:tuple)) ? rhs.args : Any[rhs]
    used = Set{Symbol}()
    _src_globals!(used,rhs)
    operands = Any[_src_operands(x,names,ports,used,caller) for x in values]
    dests = Meta.isexpr(dest,:tuple) && length(dest.args)==length(values) ? dest.args : (dest,)
    wants = Symbol[_src_port!(used, get(dests,i,nothing), Symbol(:result_,i), "updated_") for i in eachindex(values)]
    eqs = [Expr(:(=),v,x) for (v,x) in zip(wants,operands)]
    spec = Expr(:macrocall, GlobalRef(ReactiveKernels,Symbol("@kernel")),line,
        Expr(:(=), Expr(:call,gensym(:equation),ports...),Expr(:block,line,eqs...)))
    want = length(wants)==1 ? only(wants) : Tuple(wants)
    _src_call(:_source_math,ctx,derived,dest,spec,QuoteNode(Tuple(ports)),Expr(:tuple,names...),QuoteNode(want),
        QuoteNode(Tuple(Any[_without_own_values(last(eq.args)) for eq in eqs])), QuoteNode(_src_port_spelling(ports, names)),
        _src_place(rhs, Expr(:macrocall,GlobalRef(Base,Symbol("@__MODULE__")),line)), _src_later(rhs,caller)...)
end
# The functions that `rhs` calls and that `caller` does not have now, as the last argument of the two functions that
# write an equation. No argument where there is none.
function _src_later(rhs, caller::Module)
    later = Any[]
    _kr_each_call(rhs) do call
        f = first(call.args)
        _kr_below(f,caller) && f ∉ later && push!(later,f)
    end
    isempty(later) ? () : (QuoteNode(Tuple(later)),)
end

# The call `rhs` of a kernel that gives `count` results, as one equation with a name for each. The arguments of
# `_kernel_results_call` from it: the equation, its ports, the quantities that they stand for, the names of the results,
# and the call with the ports in it.
function _src_results(rhs, count::Int, line, caller)
    names, ports, used = Any[], Symbol[], Set{Symbol}()
    _src_globals!(used,rhs)
    call = _src_operands(rhs,names,ports,used,caller)
    results = Symbol[_src_port!(used,nothing,Symbol(:result_,i),"updated_") for i in 1:count]
    equation = Expr(:macrocall,GlobalRef(ReactiveKernels,Symbol("@kernel")),line,
        Expr(:(=),Expr(:call,gensym(:equation),ports...),Expr(:block,line,Expr(:(=),Expr(:tuple,results...),call))))
    equation, QuoteNode(Tuple(ports)), Expr(:tuple,names...), QuoteNode(Tuple(results)), QuoteNode(_without_own_values(call))
end

# An index selecting a whole row/column has a storage lowering on both
# targets. In an explicitly zero-based algorithm, i + 1 is its Julia index.
function _src_selection(x)
    Meta.isexpr(x,:ref) || return nothing
    indices=x.args[2:end]
    axes=findall(i->i !== :(:), indices)
    length(axes)==1 || return nothing
    d=only(axes)
    i=indices[d]
    origin=1
    if Meta.isexpr(i,:call,3) && i.args[1]===:+ && i.args[3]===1
        i,origin=i.args[2],0
    end
    i isa Symbol || _src_splice(i) || return nothing
    (d,origin,x.args[1],i)
end

function _src_assignment(ctx,lhs,rhs,derived,line,caller)
    if Meta.isexpr(rhs,:macrocall) && first(rhs.args) === Symbol("@__dot__")
        rhs = macroexpand(caller, rhs)
    end
    selection = _src_selection(lhs)
    if !isnothing(selection)
        derived && throw(ArgumentError("indexed writes cannot declare a recipe"))
        d,o,array,i=selection
        kernel = Expr(:call,Expr(:curly,_src_ref(:_ReplaceSlice),d),o)
        return _src_call(:_source_write,ctx,_src_name(array),kernel,
            Expr(:tuple,_src_name(array),_src_name(i),_src_name(rhs)),length(lhs.args)-1)
    end
    dest = _src_name(lhs)
    selection = _src_selection(rhs)
    # A storage read needs a named array. A slice of a computed value
    # belongs to the expression that computes it, as in A[:, i][j].
    if !isnothing(selection) && _src_isname(selection[3])
        d,o,array,i=selection
        kernel = Expr(:call,Expr(:curly,_src_ref(:_ReadSlice),d),o)
        return _src_call(:_source_read,ctx,derived,dest,kernel,Expr(:tuple,_src_name(array),_src_name(i)),length(rhs.args)-1)
    end
    callee = Meta.isexpr(rhs,:call) ? first(rhs.args) : nothing
    qualified = Meta.isexpr(callee,:.,2)
    _src_splice(callee) &&
        return _src_call(:_source_called,ctx,derived,dest,only(callee.args),Expr(:tuple,_src_name.(rhs.args[2:end])...))
    # `a.f(x)` for an `a` that is no module where the text is read: a value in the scope of the text, or a module that is
    # defined below it. The build has `a.f`. A step's own kernel takes names alone, so any other argument decides here.
    if qualified && isnothing(_kr_module(first(callee.args),caller)) && all(_src_isname,rhs.args[2:end])
        return _src_call(:_source_called,ctx,derived,dest,callee,Expr(:tuple,_src_name.(rhs.args[2:end])...),
            Expr(:->,Expr(:tuple),_src_math(ctx,dest,rhs,derived,line,caller)))
    end
    if !derived
        if _src_isname(rhs)
            copy = _src_call(:_source_copy,ctx,dest,_src_name(rhs))
            if !_src_same_parts(lhs,rhs)
                # A group expands into separate slots. An ordinary tuple-valued
                # quantity is packed or unpacked by one pure RK expression.
                push!(copy.args, Expr(:->,Expr(:tuple),_src_math(ctx,dest,rhs,false,line,caller)))
            end
            return copy
        end
        rhs isa Union{Bool,Int,Float64} && return _src_call(:_source_literal,ctx,dest,rhs)
    end
    _src_math(ctx,dest,rhs,derived,line,caller)
end

# Whether `index` is a vector of indices. In a loop it can come from the number of the round, as `rows = table[:, k]`
# does, which has no layout while the body of the loop is built (`_layout_found`).
function _is_index_list(s, index::Symbol)
    found = _layout_found(s, index; again=true, rounds=true)
    !isnothing(found) && something(found) isa AbstractVector{<:Integer} && !(something(found) isa AbstractVector{Bool})
end
# `x[i]` reads one slice of `x`. With a vector of indices, as in `x[rows]` or
# `A[rows, :]`, the read is an ordinary array expression, which ReactiveKernels
# compiles for every target. `rank` is the number of indices as written.
Base.@nospecializeinfer function _source_read(s, derived, @nospecialize(dest), kernel::_ReadSlice{D},
        @nospecialize(operands::Tuple), rank::Int) where D
    array, index = operands
    if kernel.origin == 1 && array isa Symbol && index isa Symbol && _is_index_list(s, index)
        ports = [:x, :i]
        value = Expr(:ref, :x, (k == D ? :i : :(:) for k in 1:rank)...)
        _layout_rule!(_MathLayout(ports, Any[value], @__MODULE__), s, _source_names(s, dest), operands)
        return _source_recipe(s, derived, dest, _record_equation(s, ports, value, operands), operands)
    end
    _source_recipe(s, derived, dest, kernel, operands)
end

# `x[i] = v` replaces one slice of `x`. With a vector of indices, as in
# `x[rows] = v` or `A[rows, :] = V`, it replaces those entries, rows or
# columns one after another, so the last of two writes to one place stands, as
# in Julia. That is an ordinary equation over a helper with a loop, which
# ReactiveKernels compiles for every target. `rank` is the number of indices
# as written.
Base.@nospecializeinfer function _source_write(s, @nospecialize(dest), kernel::_ReplaceSlice{D},
        @nospecialize(operands::Tuple), rank::Int) where D
    array, index, value = operands
    if kernel.origin == 1 && array isa Symbol && index isa Symbol && value isa Symbol && _is_index_list(s, index)
        rank <= 2 || throw(ArgumentError(
            "a write at a vector of indices takes the entries of a vector, or the rows or columns of a matrix"))
        replace = rank == 1 ? :_replace_entries : D == 1 ? :_replace_rows : :_replace_columns
        _layout_rule!(s, _source_names(s, dest), operands) do layouts
            x, i, v = layouts
            x isa AbstractArray && ndims(x) == rank || throw(ArgumentError(
                "$(_said_bare(s, array)) is written with $rank $(rank == 1 ? "index" : "indices"), which is not its number of axes"))
            expected = ntuple(k -> k == D ? axes(i, 1) : axes(x, k), rank)
            v isa AbstractArray && axes(v) == expected || throw(DimensionMismatch(
                "$(_said_bare(s, array)) at $(length(i)) indices takes an array of size $(map(length, expected)); " *
                "$(_said_bare(s, value)) has $(v isa AbstractArray ? "size $(size(v))" : "no axes")"))
            x
        end
        ports = [:x, :i, :v]
        equation = Expr(:call, replace, ports...)
        return _source_recipe(s, false, dest, _record_equation(s, ports, equation, operands), operands)
    end
    _source_recipe(s, false, dest, kernel, operands)
end
@traceable function _replace_entries(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        j = i[k]
        result[j] = v[k]
    end
    result
end
@traceable function _replace_rows(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        j = i[k]
        result[j, :] = v[k, :]
    end
    result
end
@traceable function _replace_columns(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        j = i[k]
        result[:, j] = v[:, k]
    end
    result
end

# The build sets the quantity `n` to a number, which every target can hold as one of three types.
function _source_literal(s,n,value)
    value isa Union{Bool,Int,Float64} || throw(ArgumentError(
        (_plain_name(n) ? "`constants` gives `$n` as " : "a value that is fixed when the method is built is ") *
        (value isa Union{Number,AbstractString} ? repr(value) : "a value") * " of type $(typeof(value)). A value of the run " *
        "that the build sets is a `Bool`, an `Int` or a `Float64`. Give a number as one of these, and an array as an input"))
    isnothing(s.layouts) || _hand_example!(s,n,Returns(value))
    SetValue(_source_slot(s,n),value)
end
function _source_index(s,n,count)
    if !isnothing(s.layouts)
        _layout_rule!(s,(n,),(count,)) do args
            1   # an `Int` for every count (`_repeat_count`)
        end
    end
    _source_slot(s,n)
end

# The condition of an `if only_saves_work(c)` is a predicate of its own kind:
# the name is the mark, so no pass that rebuilds a branch can lose it. The two
# kinds count apart, so a guard does not change the name of a condition.
_is_guard(name::Symbol) = startswith(String(name), "#only_saves_work")
function _source_predicate(s, guard=false)
    n=Symbol(guard ? "#only_saves_work" : "#condition",count(k -> _is_guard(k) == guard,keys(s.predicates))+1)
    s.predicates[n]=false
    s.types[n]=Bool
    isnothing(s.layouts) || _hand_example!(s,n,Returns(false))
    n
end
