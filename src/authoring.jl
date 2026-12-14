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
end
function MethodSource(types; quantities=Quantity[], groups=(;))
    qs = collect(Quantity, quantities)
    MethodSource(Dict{Symbol,Any}(pairs(types)), qs, Dict(q.name=>i for (i,q) in enumerate(qs)),
        groups, Dict{Symbol,Any}(), nothing)
end
"""
    MethodSource(; inputs, hints=(;), quantities=Quantity[], groups=(;))

Use physical input values as shape and type exemplars. Supply an exemplar in
`hints` for an opaque result whose layout the method cannot derive.
"""
function MethodSource(; inputs::NamedTuple, hints::NamedTuple=(;), quantities=Quantity[], groups=(;))
    s = MethodSource((;); quantities,groups)
    s.layouts = _SourceLayouts(Dict{Symbol,Any}(), _LayoutRule[])
    for (n,value) in pairs(inputs)
        _source_slot(s,n)
        _record_layout!(s,n,value)
    end
    for (n,value) in pairs(hints)
        _record_layout!(s,n,value)
    end
    s
end
function method_graph(s::MethodSource)
    _resolve_layouts!(s)
    MethodGraph(s.quantities; implicit=s.predicates)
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
        kernel = PureKernel(getfield(kernel,:spec), getfield(kernel,:prepared), have, getfield(kernel,:want),
            _source_ports(s, have, deps))
    end
    if kernel isa _IndexedStorage && !isnothing(s.layouts)
        _layout_rule!(s,outputs,deps) do args
            _slice_example(kernel,args...)
        end
    end
    if derived
        name = only(outputs)
        i = s.index[name]
        isnothing(s.quantities[i].kernel) || throw(ArgumentError("duplicate recipe for $name"))
        s.quantities[i] = Quantity(name,deps,kernel)
        return Sequence()
    end
    Transition(outputs,kernel,deps)
end

Base.@nospecializeinfer function _source_ports(s, @nospecialize(ports::Tuple), @nospecialize(names::Tuple))
    if !isnothing(s.layouts) && any(n -> !haskey(s.types,n),_julia_names(names))
        return _SourcePorts(s.types,ports,names)
    end
    NamedTuple{ports}(Tuple(Any[get(s.types,n,Any) for n in _julia_names(names)]))
end

# The layouts of an equation's values. Its fields have the same types for every
# equation, where a closure would carry the types of its ports and expressions.
struct _MathLayout <: Function
    ports::Vector{Symbol}
    expressions::Vector{Any}
    author::Module
end
function (m::_MathLayout)(args)
    env = _kernel_arguments(m.ports,args)
    results = Any[_layout_expr(x,env,m.author) for x in m.expressions]
    length(results) == 1 ? only(results) : Tuple(results)
end

Base.@nospecializeinfer function _source_math(s, derived, @nospecialize(dest), @nospecialize(spec), @nospecialize(ports::Tuple),
        @nospecialize(names::Tuple), @nospecialize(want), @nospecialize(expressions::Tuple), author)
    types = _source_ports(s,ports,names)
    if !isnothing(s.layouts)
        _layout_rule!(_MathLayout(_julia_names(ports),Any[expressions...],author),
            s,_source_names(s,dest),names)
    end
    _source_recipe(s,derived,dest,_pure_kernel(spec,ports,want,types),names)
end

Base.@nospecializeinfer function _source_copy(s,@nospecialize(dest),@nospecialize(src), @nospecialize(tuple_expression=nothing))
    lhs,rhs = _source_names(s,dest),_source_names(s,src)
    if length(lhs) != length(rhs)
        if !isnothing(s.layouts) && !isnothing(tuple_expression)
            return tuple_expression()
        end
        throw(DimensionMismatch("method tuple assignment"))
    end
    if !isnothing(s.layouts)
        for (out,input) in zip(_julia_names(lhs),_julia_names(rhs))
            _layout_rule!(only,s,(out,),(input,))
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
_src_isname(x) = x isa Symbol || _src_splice(x) || (Meta.isexpr(x,:tuple) && all(_src_isname,x.args))

# A call to a captured free method resolves its field dynamically. Keep the
# lexical spelling as the RK port while binding it to the resolved quantity.
function _src_port_hint(x)
    x isa QuoteNode && return x.value isa Symbol ? x.value : nothing
    x isa Symbol && return x
    _src_splice(x) && return _src_port_hint(only(x.args))
    Meta.isexpr(x, :call) || return nothing
    op = first(x.args)
    op === _src_ref(:_kernel_slots) && return _src_port_hint(last(x.args))
    op in (_src_ref(:_kernel_field), _src_ref(:_kernel_ref)) || return nothing
    _src_port_hint(last(x.args))
end

# The RK definition shares a lexical namespace with the Julia calls in its
# equations. Keep the names of those functions and modules available there.
function _src_globals!(used, x)
    x isa Expr && !_src_splice(x) || return
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args), :tuple))
        f = first(x.args)
        while Meta.isexpr(f, :.)
            f = first(f.args)
        end
        f isa Symbol && push!(used, f)
        if f in (:sum, :prod, :maximum, :minimum, :all, :any) && length(x.args) >= 3
            op = x.args[2]
            op isa Symbol && push!(used, op)
        end
    end
    foreach(a -> _src_globals!(used, a), x.args)
end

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

function _src_operands(x, names, ports, used, caller)
    if _src_splice(x) || (x isa Symbol && x ∉ (:Inf,:NaN,:π,:nothing,:missing,Symbol(":")))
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
        if callee in (:sum, :prod, :maximum, :minimum, :all, :any) &&
                length(args) >= 2 && first(args) isa Symbol && isdefined(caller, first(args)) &&
                getfield(caller, first(args)) isa Function
            return Expr(:call, callee, first(args), (_src_operands(y,names,ports,used,caller) for y in args[2:end])...)
        end
        return Expr(x.head,callee,(_src_operands(y,names,ports,used,caller) for y in args)...)
    elseif x.head === :kw
        return Expr(:kw, first(x.args), _src_operands(last(x.args),names,ports,used,caller))
    end
    Expr(x.head,(_src_operands(y,names,ports,used,caller) for y in x.args)...)
end

function _src_math(ctx,dest,rhs,derived,line,caller)
    names,ports = Any[], Symbol[]
    values = Meta.isexpr(rhs,:tuple) ? rhs.args : Any[rhs]
    used = Set{Symbol}()
    _src_globals!(used,rhs)
    operands = [_src_operands(x,names,ports,used,caller) for x in values]
    dests = Meta.isexpr(dest,:tuple) && length(dest.args)==length(values) ? dest.args : (dest,)
    wants = [_src_port!(used, get(dests,i,nothing), Symbol(:result_,i), "updated_") for i in eachindex(values)]
    eqs = [Expr(:(=),v,x) for (v,x) in zip(wants,operands)]
    spec = Expr(:macrocall, GlobalRef(ReactiveKernels,Symbol("@kernel")),line,
        Expr(:(=), Expr(:call,gensym(:equation),ports...),Expr(:block,line,eqs...)))
    want = length(wants)==1 ? only(wants) : Tuple(wants)
    _src_call(:_source_math,ctx,derived,dest,spec,QuoteNode(Tuple(ports)),Expr(:tuple,names...),QuoteNode(want),
        QuoteNode(Tuple(last(eq.args) for eq in eqs)), Expr(:macrocall,GlobalRef(Base,Symbol("@__MODULE__")),line))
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
        return _src_call(:_source_recipe,ctx,false,_src_name(array),kernel,
            Expr(:tuple,_src_name(array),_src_name(i),_src_name(rhs)))
    end
    dest = _src_name(lhs)
    selection = _src_selection(rhs)
    if !isnothing(selection)
        d,o,array,i=selection
        kernel = Expr(:call,Expr(:curly,_src_ref(:_ReadSlice),d),o)
        return _src_call(:_source_recipe,ctx,derived,dest,kernel,Expr(:tuple,_src_name(array),_src_name(i)))
    end
    callee = Meta.isexpr(rhs,:call) ? first(rhs.args) : nothing
    qualified = Meta.isexpr(callee,:.,2)
    module_call = qualified && first(callee.args) isa Symbol && isdefined(caller,first(callee.args)) &&
        getfield(caller,first(callee.args)) isa Module
    if (qualified && !module_call) || _src_splice(callee)
        kernel=_src_splice(callee) ? only(callee.args) : callee
        return _src_call(:_source_recipe,ctx,derived,dest,kernel,Expr(:tuple,_src_name.(rhs.args[2:end])...))
    end
    if !derived
        if _src_isname(rhs)
            copy = _src_call(:_source_copy,ctx,dest,_src_name(rhs))
            if Meta.isexpr(lhs,:tuple) != Meta.isexpr(rhs,:tuple)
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

function _source_literal(s,n,value)
    isnothing(s.layouts) || _record_layout!(s,n,value)
    SetValue(_source_slot(s,n),value)
end
function _source_index(s,n,count)
    if !isnothing(s.layouts)
        _layout_rule!(s,(n,),(count,)) do args
            one(eltype(1:only(args)))
        end
    end
    _source_slot(s,n)
end

function _source_predicate(s)
    n=Symbol("#condition",length(s.predicates)+1)
    s.predicates[n]=false
    s.types[n]=Bool
    isnothing(s.layouts) || _record_layout!(s,n,false)
    n
end
function _src_steps(ctx,x,line,caller; derived=false)
    x isa Symbol && return _src_call(:Materialize,_src_call(:_source_slot,ctx,_src_name(x)))
    x isa Expr || throw(ArgumentError("unsupported method statement: $x"))
    if x.head === :block
        stmts=Any[]
        for child in x.args
            if child isa LineNumberNode
                line=child
            else
                push!(stmts,_src_steps(ctx,child,line,caller;derived))
            end
        end
        return length(stmts) == 1 ? only(stmts) : _src_call(:Sequence,stmts...)
    elseif x.head === :$
        return only(x.args)
    elseif x.head === :(=)
        return _src_assignment(ctx,x.args[1],x.args[2],derived,line,caller)
    elseif x.head in (:(+=),:(-=),:(*=),:(/=))
        lhs,rhs=x.args
        return _src_assignment(ctx,lhs,Expr(:call,Symbol(chop(String(x.head))),lhs,rhs),false,line,caller)
    elseif x.head === :macrocall && x.args[1] === Symbol("@derived")
        return _src_steps(ctx,last(x.args),line,caller;derived=true)
    elseif x.head in (:if,:elseif,:while)
        cond=x.args[1]
        if Meta.isexpr(cond,:block)
            items = filter(y -> !(y isa LineNumberNode),cond.args)
            length(items) == 1 && (cond = only(items))
        end
        yes=_src_steps(ctx,x.args[2],line,caller;derived)
        no=length(x.args)==3 ? _src_steps(ctx,x.args[3],line,caller;derived) : _src_call(:Sequence)
        if x.head !== :while
            _src_splice(cond) && return Expr(:if,only(cond.args),yes,no)
            if Meta.isexpr(cond,:call,2) && cond.args[1] === :!
                cond=cond.args[2]
                yes,no=no,yes
            end
        end
        branch(name) = x.head===:while ? _src_call(:While,name,yes) : _src_call(:Choose,name,yes,no)
        cond isa Symbol && return branch(_src_call(:_source_slot,ctx,QuoteNode(cond)))
        name=gensym(:condition)
        recipe=_src_math(ctx,name,cond,true,line,caller)
        return :(let $name=$(_src_call(:_source_predicate,ctx)); $recipe; $(branch(name)); end)
    elseif x.head === :for
        it,body=x.args
        Meta.isexpr(it,:(=),2) || throw(ArgumentError("use for i in 1:count"))
        index,range=it.args
        Meta.isexpr(range,:call,3) && range.args[1] === :(:) && range.args[2]===1 ||
            throw(ArgumentError("method loops count over 1:count"))
        idx=index===:_ ? nothing : _src_call(:_source_index,ctx,_src_name(index),_src_name(range.args[3]))
        return _src_call(:Repeat,_src_call(:_source_slot,ctx,_src_name(range.args[3])),_src_steps(ctx,body,line,caller),idx)
    end
    throw(ArgumentError("unsupported method statement: $x"))
end

"""
    @steps source begin ... end

Capture mathematical Julia assignments, parallel tuples, conditionals and
loops. Numerical expressions become ReactiveKernels specs. Use `@derived`
inside the block to declare a quantity whose value follows its inputs. A
qualified call such as `model.density(x)` invokes a supplied binding.
Interpolation selects a definition-time policy or composes a captured block.
"""
macro steps(source, body)
    ctx=gensym(:source)
    esc(:(let $ctx=$source; $(_src_steps(ctx,body,__source__,__module__)); end))
end
