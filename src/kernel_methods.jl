# Stateful @kernel definitions belong to RKM. Numerical recipes, including
# those inside a state definition, go through ReactiveKernels' own @kernel.
struct _KernelRoutine{F}
    name::Symbol
    positional::Tuple
    keywords::Tuple
    locals::Tuple
    build::F
end

struct _KernelState{F,M}
    equations::F
    methods::M
end

struct _KernelScope{S}
    source::S
    bindings::NamedTuple
    constants::NamedTuple
    groups::NamedTuple
    methods::NamedTuple
    arguments::NamedTuple
end

_kernel_subscope(s, args) = _KernelScope(s.source, s.bindings, s.constants, s.groups, s.methods, args)
_kernel_ref(s, n) = get(s.arguments, n, get(s.groups, n, n === :__self__ ? :self : n))
_kernel_field(x::NamedTuple, field) = x[field]
function _kernel_field(x::Symbol, field)
    x === :self || throw(ArgumentError("no reactive fields declared for $x (accessed .$field)"))
    field
end
_kernel_slots(x::Symbol) = x
_kernel_slots(x::NamedTuple) = Tuple(_kernel_slots(v) for v in values(x))
_kernel_slots(x::Tuple) = map(_kernel_slots, x)

function _kernel_copy(s, dest, src)
    if dest isa NamedTuple && src isa NamedTuple
        fields = filter(k -> haskey(src, k), keys(dest))
        length(fields) == min(length(dest), length(src)) ||
            throw(ArgumentError("incompatible reactive fields $(keys(dest)) and $(keys(src))"))
        return _source_copy(s.source, _kernel_slots(NamedTuple{fields}(dest)),
            _kernel_slots(NamedTuple{fields}(src)))
    end
    _source_copy(s.source, _kernel_slots(dest), _kernel_slots(src))
end

function _kernel_invoke(s, f::_KernelRoutine, args, kws)
    length(args) == length(f.positional) ||
        throw(ArgumentError("$(f.name) expects arguments $(f.positional)"))
    Set(keys(kws)) == Set(f.keywords) ||
        throw(ArgumentError("$(f.name) expects keywords $(f.keywords)"))
    formals = merge(NamedTuple{f.positional}(args), kws)
    isempty(f.locals) && return f.build(_kernel_subscope(s, formals))

    # Free Julia methods own their temporaries. Inlining two independent
    # invocations must never let a saved local clobber an enclosing method.
    prefix = Symbol("#", f.name, "_", length(s.source.index) + 1, "_")
    local_slots = NamedTuple{f.locals}(map(n -> Symbol(prefix, n), f.locals))
    copies = MethodInstruction[]
    for (name,slot) in pairs(local_slots)
        if !isnothing(s.source.layouts) && haskey(s.source.layouts.values, name)
            _record_layout!(s.source,slot,s.source.layouts.values[name])
        end
        if haskey(formals,name)
            push!(copies,_source_copy(s.source,slot,formals[name]))
        end
    end
    body = f.build(_kernel_subscope(s, merge(formals, local_slots)))
    isempty(copies) ? body : Sequence(copies...,body)
end

"""Build a method from reactive equations and the named update in a stateful
`@kernel`. Functions shared among backends are supplied in `bindings`.
Boolean `constants` choose construction-time branches. Optional `groups`
map fields of structured inputs onto existing quantities."""
function kernel_method(ctx, states::Tuple, name::Symbol;
        bindings=(;), constants=(;), groups=(;))
    members = (;)
    for spec in states
        spec isa _KernelState || continue
        overlap = intersect(keys(members), keys(spec.methods))
        isempty(overlap) || throw(ArgumentError("duplicate reactive methods $overlap"))
        members = merge(members, spec.methods)
    end
    env = _KernelScope(ctx, bindings, constants, groups, members, (;))
    for spec in states
        if spec isa _KernelState
            spec.equations(env)
        else
            _attach_kernel!(ctx, spec, bindings)
        end
    end
    haskey(members,name) || throw(ArgumentError("unknown reactive method $name"))
    method = members[name]
    body = _kernel_invoke(env, method, map(n -> _kernel_ref(env,n), method.positional),
        NamedTuple{method.keywords}(map(n -> _kernel_ref(env,n), method.keywords)))
    MethodSpec(method_graph(ctx), body)
end
kernel_method(ctx, s::_KernelState, name; kwargs...) = kernel_method(ctx, (s,), name; kwargs...)

function kernel_method(ctx, f::_KernelRoutine; bindings=(;), constants=(;), groups=(;))
    env = _KernelScope(ctx, bindings, constants, groups, (;), (;))
    args = map(f.positional) do n
        n === first(f.positional) ? get(groups, n, :self) : _kernel_ref(env, n)
    end
    body = _kernel_invoke(env, f, args, NamedTuple{f.keywords}(map(n -> _kernel_ref(env,n), f.keywords)))
    MethodSpec(method_graph(ctx), body)
end

_kr_call(n, args...) = Expr(:call, GlobalRef(@__MODULE__, n), args...)
_kr_code(x) = Expr(:$, x)
_kr_scope_field(env, field) = Expr(:., env, QuoteNode(field))

function _kr_member(x, env)
    x isa Symbol && return _kr_call(:_kernel_ref, env, QuoteNode(x))
    if Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode
        return _kr_call(:_kernel_field, _kr_member(x.args[1],env), x.args[2])
    end
    if Meta.isexpr(x, :tuple)
        return Expr(:tuple, (_kr_member(a,env) for a in x.args)...)
    end
    throw(ArgumentError("expected a reactive field or method argument, got $x"))
end
_kr_isfield(x) = x isa Symbol || (Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && _kr_isfield(x.args[1]))

# In a bank of structured records, bank[i].field selects a slice of the
# corresponding field array along its leading axis. _ReadSlice also handles
# scalar fields in an ordinary vector.
function _kr_bank(x)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && Meta.isexpr(x.args[1], :ref) || return x
    bank, indices... = x.args[1].args
    Expr(:ref, Expr(:., bank, x.args[2]), indices...)
end

function _kr_expr(x, env, caller)
    x = _kr_bank(x)
    x isa QuoteNode && return x
    x isa Symbol && x in (:Inf,:NaN,:π,:nothing,:missing,Symbol(":")) && return x
    if _kr_isfield(x)
        return _kr_code(_kr_call(:_kernel_slots, _kr_member(x,env)))
    end
    x isa Expr || return x
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args), :tuple))
        f, args... = x.args
        ys = Any[_kr_expr(a,env,caller) for a in args]
        if f in (:sum,:prod,:maximum,:minimum,:all,:any) && length(args) >= 2 &&
                first(args) isa Symbol && isdefined(caller,first(args)) && getglobal(caller,first(args)) isa Function
            ys[1] = first(args)
        end
        return Expr(x.head,f,ys...)
    end
    Expr(x.head,(_kr_expr(a,env,caller) for a in x.args)...)
end

function _kr_static(x, env)
    if x isa Symbol
        return Expr(:call, GlobalRef(Base,:get), _kr_scope_field(env,:constants), QuoteNode(x), nothing)
    elseif Meta.isexpr(x,:call,2) && x.args[1] === :!
        value = gensym(:static)
        return :(let $value = $(_kr_static(x.args[2],env))
            isnothing($value) ? nothing : !$value
        end)
    end
    nothing
end

function _kr_test(x, env, line, caller)
    ctx = _kr_scope_field(env,:source)
    _kr_isfield(x) && return _kr_call(:_source_slot,ctx,_kr_member(x,env))
    name = gensym(:predicate)
    equation = _src_math(ctx,name,_kr_expr(x,env,caller),true,line,caller)
    :(let $name = $(_kr_call(:_source_predicate,ctx))
        $equation
        $name
    end)
end

function _kr_assign(lhs, rhs, env, line, caller, derived)
    ctx = _kr_scope_field(env,:source)
    lhs, rhs = _kr_bank(lhs), _kr_bank(rhs)
    l = _kr_expr(lhs,env,caller)
    r = _kr_expr(rhs,env,caller)
    if Meta.isexpr(lhs,:tuple) && derived && Meta.isexpr(rhs,:call)
        # Project callback results by literal index to give RK a static tuple cut.
        f = first(rhs.args)
        if f isa Symbol
            t = Symbol("#joint_",join(string.(lhs.args),'_'))
            return _kr_block(Expr(:block,Expr(:(=),t,rhs),
                (Expr(:(=),a,Expr(:ref,t,i)) for (i,a) in enumerate(lhs.args))...),env,line,caller,true)
        end
    end
    fallback = _src_assignment(ctx,l,r,derived,line,caller)
    if Meta.isexpr(rhs,:call) && first(rhs.args) isa Symbol && all(_kr_isfield,rhs.args[2:end])
        f = first(rhs.args)
        bindings = _kr_scope_field(env,:bindings)
        kernel = Expr(:ref, bindings, QuoteNode(f))
        return :(if haskey($bindings, $(QuoteNode(f)))
            $(_kr_call(:_source_recipe,ctx,derived,_src_name(l),kernel,
                Expr(:tuple,(_src_name(a) for a in r.args[2:end])...)))
        else
            $fallback
        end)
    end
    fallback
end

function _kr_invoke(x,env,caller)
    name = first(x.args)
    if name === :copy!! && length(x.args) == 3
        return _kr_call(:_kernel_copy,env,_kr_member(x.args[2],env),_kr_member(x.args[3],env))
    end
    name isa Symbol || throw(ArgumentError("expected a named stateful method, got $name"))
    args, kws = Any[], Any[]
    for a in x.args[2:end]
        if Meta.isexpr(a,:parameters)
            for kw in a.args
                k,v = kw isa Symbol ? (kw,kw) : kw.args
                push!(kws,Expr(:kw,k,_kr_member(v,env)))
            end
        else
            push!(args,_kr_member(a,env))
        end
    end
    members = _kr_scope_field(env,:methods)
    callee = :(haskey($members,$(QuoteNode(name))) ? $members[$(QuoteNode(name))] : $(GlobalRef(caller,name)))
    _kr_call(:_kernel_invoke,env,callee,Expr(:tuple,args...),Expr(:tuple,Expr(:parameters,kws...)))
end

const _kr_updates = Dict(:(+=)=>:+, :(-=)=>:-, :(*=)=>:*, :(/=)=>:/,
    :(.+=)=>:.+, :(.-=)=>:.-, :(.*=)=>:.*, :(./=)=>:./)
function _kernel_branch(flag, derived, inverted, test, yes, no)
    flag isa Bool && return flag ? yes() : no()
    isnothing(flag) || throw(ArgumentError("a kernel branch constant must be a Bool"))
    derived && throw(ArgumentError("a conditional group of equations requires a Boolean construction constant"))
    cond = test()
    inverted ? Choose(cond,no(),yes()) : Choose(cond,yes(),no())
end

function _kr_block(x, env, line, caller, derived)
    ctx = _kr_scope_field(env,:source)
    if _kr_isfield(x)
        return _kr_call(:Materialize,_kr_call(:_source_slot,ctx,_kr_member(x,env)))
    end
    x isa Expr || throw(ArgumentError("unsupported reactive method statement $x"))
    if x.head === :block
        items = Any[]
        for a in x.args
            if a isa LineNumberNode
                line = a
            else
                push!(items,_kr_block(a,env,line,caller,derived))
            end
        end
        return length(items) == 1 ? only(items) : _kr_call(:Sequence,items...)
    elseif x.head === :(=) || x.head === :(.=)
        return _kr_assign(x.args...,env,line,caller,derived)
    elseif haskey(_kr_updates,x.head)
        lhs, rhs = x.args
        return _kr_assign(lhs,Expr(:call,_kr_updates[x.head],lhs,rhs),env,line,caller,derived)
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return _kr_block(macroexpand(caller,x),env,line,caller,derived)
    elseif x.head === :if || x.head === :elseif
        c, y = x.args[1:2]
        yes = _kr_block(y,env,line,caller,derived)
        no = length(x.args)==3 ? _kr_block(x.args[3],env,line,caller,derived) : _kr_call(:Sequence)
        inverted = Meta.isexpr(c,:call,2) && c.args[1] === :!
        predicate = _kr_test(inverted ? c.args[2] : c, env, line, caller)
        thunk(body) = Expr(:->,Expr(:tuple),body)
        return _kr_call(:_kernel_branch, _kr_static(c,env), derived, inverted,
            thunk(predicate), thunk(yes), thunk(no))
    elseif x.head === :while
        return _kr_call(:While,_kr_test(x.args[1],env,line,caller),_kr_block(x.args[2],env,line,caller,derived))
    elseif x.head === :for
        (i, range), body = x.args[1].args,x.args[2]
        Meta.isexpr(range,:call,3) && range.args[1] === :(:) && range.args[2] === 1 ||
            throw(ArgumentError("expected a counted 1:n kernel loop"))
        count = _kr_member(range.args[3],env)
        index = i === :_ ? nothing : _kr_call(:_source_index,ctx,_kr_member(i,env),count)
        return _kr_call(:Repeat,_kr_call(:_source_slot,ctx,count),_kr_block(body,env,line,caller,derived),index)
    elseif x.head === :call
        return _kr_invoke(x,env,caller)
    end
    throw(ArgumentError("unsupported reactive method statement $x"))
end

_kr_method(x) = x isa Expr && x.head in (:(=),:function) && Meta.isexpr(first(x.args),:call)
function _kernel_locals!(names, x)
    x isa Expr || return
    if x.head === :(=) || haskey(_kr_updates,x.head)
        lhs = first(x.args)
        for field in (Meta.isexpr(lhs,:tuple) ? lhs.args : (lhs,))
            field isa Symbol && field !== :_ && push!(names,field)
        end
    end
    foreach(a -> _kernel_locals!(names,a), x.args)
    nothing
end

function _kr_routine(def, line, caller; free=false)
    sig, body = def.args
    pos, kw = Symbol[], Symbol[]
    for a in sig.args[2:end]
        if Meta.isexpr(a,:parameters)
            all(x -> x isa Symbol, a.args) || throw(ArgumentError("expected named kernel keywords"))
            append!(kw,a.args)
        else
            a isa Symbol || throw(ArgumentError("expected a named kernel argument"))
            push!(pos,a)
        end
    end
    env = gensym(:scope)
    locals = Symbol[]
    free && _kernel_locals!(locals, body)
    _kr_call(:_KernelRoutine,QuoteNode(first(sig.args)),QuoteNode(Tuple(pos)),QuoteNode(Tuple(kw)),QuoteNode(Tuple(unique(locals))),
        Expr(:->,env,_kr_block(body,env,line,caller,false)))
end

"""Capture a reactive state and its update methods, or a free update method.
Ordinary numerical definitions use the ReactiveKernels @kernel frontend."""
macro kernel(def)
    pure() = esc(Expr(:macrocall,GlobalRef(ReactiveKernels,Symbol("@kernel")),__source__,def))
    _kr_method(def) || return pure()
    sig,body = def.args
    name = first(sig.args)
    name isa Symbol || return pure()
    if endswith(String(name),"!")
        return esc(Expr(:(=), name, _kr_routine(def,__source__,__module__; free=true)))
    end
    parts = Meta.isexpr(body,:block) ? body.args : Any[body]
    defs = filter(_kr_method,parts)
    any(x -> endswith(string(first(first(x.args).args)), "!"), defs) || return pure()
    equations = Expr(:block,filter(x -> !_kr_method(x),parts)...)
    env = gensym(:scope)
    setup = Expr(:->,env,_kr_block(equations,env,__source__,__module__,true))
    table = Expr(:tuple,Expr(:parameters,(Expr(:kw,first(first(x.args).args),
        _kr_routine(x,__source__,__module__)) for x in defs)...))
    esc(Expr(:(=),name,_kr_call(:_KernelState,setup,table)))
end
