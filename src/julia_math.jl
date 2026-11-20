# Recover ordinary arithmetic from RK's selected native program. The callback
# table and actual function bindings establish each operation's identity.
# A complex cut keeps its prepared implementation, including private caches.
struct _JuliaMathTerm
    expression
    element::Type
    axes::Union{Nothing,Tuple}
    kind::Symbol
    fallible_broadcast::Bool
end
_JuliaMathTerm(expr,element,axes,kind) = _JuliaMathTerm(expr,element,axes,kind,false)

const _JuliaReal = Union{Bool,Int8,Int16,Int32,Int64,UInt8,UInt16,UInt32,UInt64,Float16,Float32,Float64}
const _julia_scalar_functions = ( +, -, *, /, ^, ÷, %, &, |, !, <, <=, >, >=, ==, !=,
    abs, abs2, sqrt, exp, expm1, log, log1p, min, max, clamp, zero, one, oftype,
    sign, iszero, isone, isodd, iseven, isfinite, isnan, sin, cos, tanh, div, mod, ifelse )

function _julia_math_input(name,value)
    value isa _JuliaReal && return _JuliaMathTerm(name,typeof(value),nothing,:scalar)
    value isa Array{<:_JuliaReal} && return _JuliaMathTerm(name,eltype(value),axes(value),:array)
    nothing
end

function _julia_math_function(x,@nospecialize(k))
    if x isa GlobalRef && isdefined(x.mod,x.name) && isconst(x.mod,x.name)
        return getglobal(x.mod,x.name)
    elseif x isa Symbol && isdefined(Base,x)
        return getglobal(Base,x)
    elseif Meta.isexpr(x,:ref,2) && x.args[1] === :__callables__ && x.args[2] isa Int
        return k.callables[x.args[2]]
    end
    nothing
end

function _julia_math_operation(p,@nospecialize(f),args,broadcasted)
    isnothing(f) && return nothing
    any(isnothing,args) && return nothing
    name = nameof(f)
    if f === LinearAlgebra.dot
        length(args) == 2 && all(x -> x.kind === :array,args) || return nothing
        broadcasted && return nothing
        ts = map(x -> Array{x.element,length(x.axes)},args)
        T = Base.promote_op(f,ts...)
        ax = nothing
    else
        any(op -> op === f,_julia_scalar_functions) || return nothing
        T = Base.promote_op(f,(a.element for a in args)...)
        arrays = filter(a -> a.axes !== nothing,args)
        ax = isempty(arrays) ? nothing : first(arrays).axes
        # Only pointwise broadcasts over identical axes can write directly to
        # a quantity's own buffer while reading its previous value.
        if ax !== nothing
            broadcasted && all(a -> a.axes == ax,arrays) || return nothing
        end
    end
    isconcretetype(T) && T <: _JuliaReal || return nothing
    callee = isdefined(@__MODULE__,name) && getglobal(@__MODULE__,name) === f &&
        name ∉ p.used ? name : GlobalRef(parentmodule(f),name)
    operands = map(a -> a.expression,args)
    if !broadcasted
        any(a -> a.kind === :broadcast,args) && return nothing
        return _JuliaMathTerm(Expr(:call,callee,operands...),T,nothing,:scalar)
    end
    dotted = callee isa Symbol && Base.isoperator(callee) ?
        Expr(:call,Symbol(".",callee),operands...) : Expr(:.,callee,Expr(:tuple,operands...))
    # These primitive operations can fill the destination without failing
    # part way through. Other pointwise operations need a staging buffer.
    total = f in ((+),(-),(*)) && (T <: AbstractFloat || all(a -> a.element === T,args)) ||
            f === (/) && T <: AbstractFloat
    _JuliaMathTerm(dotted,T,ax,:broadcast,!total || any(a -> a.fallible_broadcast,args))
end

function _julia_math_term(p,@nospecialize(k),x,env,temporaries,used)
    x isa _JuliaReal && return _julia_math_input(x,x)
    if x isa GlobalRef && isdefined(x.mod,x.name) && isconst(x.mod,x.name)
        value = getglobal(x.mod,x.name)
        value isa _JuliaReal && return _julia_math_input(value,value)
    end
    if x isa Symbol
        haskey(env,x) || return nothing
        if x in temporaries
            x in used && return nothing # preserve the prepared kernel's sharing
            push!(used,x)
        end
        return env[x]
    end
    if Meta.isexpr(x,:block)
        stmts = filter(s -> !(s isa LineNumberNode),x.args)
        length(stmts) == 1 || return nothing
        return _julia_math_term(p,k,only(stmts),env,temporaries,used)
    elseif Meta.isexpr(x,:let,2)
        aliases,body = x.args
        aliases = Meta.isexpr(aliases,:block) ? aliases.args : (aliases,)
        local_env = copy(env)
        for binding in aliases
            binding isa LineNumberNode && continue
            Meta.isexpr(binding,:(=),2) || return nothing
            name,source = binding.args
            name isa Symbol && source isa Symbol && haskey(local_env,source) || return nothing
            term = _julia_math_term(p,k,source,local_env,temporaries,used)
            isnothing(term) && return nothing
            # These bindings just rename operands. Moving mathematical work
            # out of an unchosen branch would change exception behaviour.
            term.expression isa Symbol || return nothing
            local_env[name] = term
        end
        return _julia_math_term(p,k,body,local_env,temporaries,used)
    elseif Meta.isexpr(x,:if,3)
        cond = _julia_math_term(p,k,x.args[1],env,temporaries,used)
        before_arms = copy(used)
        yes = _julia_math_term(p,k,x.args[2],env,temporaries,used)
        no = _julia_math_term(p,k,x.args[3],env,temporaries,used)
        any(isnothing,(cond,yes,no)) && return nothing
        # An earlier assignment still runs when its only use is in the
        # unchosen arm. Inlining it there would suppress its exceptions.
        any(n -> env[n].expression isa Expr,setdiff(used,before_arms)) && return nothing
        cond.kind === :scalar && cond.element === Bool || return nothing
        yes.kind === no.kind === :scalar && yes.element === no.element || return nothing
        return _JuliaMathTerm(Expr(:if,cond.expression,yes.expression,no.expression),yes.element,nothing,:scalar)
    end
    Meta.isexpr(x,:call) || return nothing
    op, operands... = x.args
    if op === :__cache_apply__
        length(operands) == 3 || return nothing
        cache, table, value = operands
        Meta.isexpr(cache,:ref,2) && cache.args[1] === :__caches__ || return nothing
        marker = _julia_math_function(table,k)
        marker isa ReactiveKernels._MaterializeStep || return nothing
        term = _julia_math_term(p,k,value,env,temporaries,used)
        !isnothing(term) && term.kind === :broadcast || return nothing
        return _JuliaMathTerm(term.expression,term.element,term.axes,:materialize,term.fallible_broadcast)
    end
    f = _julia_math_function(op,k)
    broadcasted = f === Base.Broadcast.broadcasted
    if broadcasted
        isempty(operands) && return nothing
        f = _julia_math_function(popfirst!(operands),k)
    end
    # Reject all other operation-table objects before asking for their name.
    f isa Function || return nothing
    args = map(a -> _julia_math_term(p,k,a,env,temporaries,used),operands)
    # A materialized intermediate belongs to the RK workspace. Leaving this
    # cut intact avoids allocating it or changing its evaluation schedule.
    any(a -> !isnothing(a) && a.kind === :materialize,args) && return nothing
    _julia_math_operation(p,f,args,broadcasted)
end

function _julia_math(p,@nospecialize(f),inputs,dest)
    k = f isa ReactiveKernels._KernelSignatureCallable ? f.target : f
    k isa ReactiveKernels.NonAllocatingKernel || return nothing
    ast = ReactiveKernels.code_expr(k)
    Meta.isexpr(ast,:function,2) || return nothing
    signature,body = ast.args
    Meta.isexpr(signature,:tuple) && length(signature.args) == length(inputs)+4 || return nothing
    signature.args[1:4] == [:__constants__,:__callables__,:__caches__,:__cache_apply__] || return nothing
    formals = map(arg -> Meta.isexpr(arg,:(::),2) ? arg.args[1] : arg, signature.args[5:end])
    # If the entire native body forwards to a named numerical helper, call
    # that same global directly. Preserve its retained result and alias rules.
    statements = filter(s -> !(s isa LineNumberNode),body.args)
    if length(statements) == 2 && Meta.isexpr(statements[1],:(=),2) && Meta.isexpr(statements[2],:return,1)
        result, call = statements[1].args
        if result === only(statements[2].args) && Meta.isexpr(call,:call) && call.args[2:end] == formals
            op = _julia_math_function(first(call.args),k)
            if op isa Function && parentmodule(op) !== Base && op !== LinearAlgebra.dot
                mod,name = parentmodule(op),nameof(op)
                if Base.isidentifier(String(name)) && isdefined(mod,name) && isconst(mod,name) && getglobal(mod,name) === op
                    fun = mod === (@__MODULE__) && name ∉ p.used ? name : GlobalRef(mod,name)
                    rhs = Expr(:call,fun,(_julia_value(p,n) for n in inputs)...)
                    slots,rotations = _julia_writes!(p,(dest,),inputs)
                    return _julia_publish(p,(dest,),rhs,slots,rotations)
                end
            end
        end
    end
    env = Dict{Symbol,_JuliaMathTerm}()
    for (formal,name) in zip(formals,inputs)
        formal isa Symbol || return nothing
        term = _julia_math_input(_julia_value(p,name),p.prototypes[name])
        isnothing(term) && return nothing
        env[formal] = term
    end
    temporaries,used = Set{Symbol}(),Set{Symbol}()
    for stmt in body.args
        stmt isa LineNumberNode && continue
        if Meta.isexpr(stmt,:(=),2)
            name,rhs = stmt.args
            name isa Symbol && !haskey(env,name) || return nothing
            value = _julia_math_term(p,k,rhs,env,temporaries,used)
            isnothing(value) && return nothing
            env[name] = value
            push!(temporaries,name)
        elseif Meta.isexpr(stmt,:return,1)
            term = _julia_math_term(p,k,only(stmt.args),env,temporaries,used)
            isnothing(term) && return nothing
            used == temporaries || return nothing
            output = p.prototypes[dest]
            field = _julia_value(p,dest)
            if term.kind === :scalar && typeof(output) === term.element
                return :($field = $(term.expression))
            elseif term.kind === :materialize && output isa Array{term.element} && axes(output) == term.axes
                buffer = _julia_bank!(p,dest,false)
                if term.fallible_broadcast
                    spare = _julia_bank!(p,dest,true)
                    return quote
                        $field = ($spare .= $(term.expression))
                        ($buffer,$spare) = ($spare,$buffer)
                    end
                end
                return :($field = ($buffer .= $(term.expression)))
            end
            return nothing
        else
            return nothing
        end
    end
    nothing
end
