# Recover ordinary arithmetic from RK's selected native program. The callback
# table and actual function bindings establish each operation's identity.
# A complex cut keeps its prepared implementation, including private caches.
struct _JuliaMathTerm
    expression
    element::Type
    axes::Union{Nothing,Tuple}
    kind::Symbol
    fallible_broadcast::Bool
    prototype::Any
end
_JuliaMathTerm(expr,element,axes,kind) = _JuliaMathTerm(expr,element,axes,kind,false,nothing)
_JuliaMathTerm(expr,element,axes,kind,fallible) = _JuliaMathTerm(expr,element,axes,kind,fallible,nothing)

const _JuliaReal = Union{Bool,Int8,Int16,Int32,Int64,UInt8,UInt16,UInt32,UInt64,Float16,Float32,Float64}

_julia_supported_value(@nospecialize(v)) =
    v isa _JuliaReal || v isa Array{<:_JuliaReal} || _julia_supported_product(v)
function _julia_supported_fields(@nospecialize(x::Union{Tuple,NamedTuple}))
    for i in 1:nfields(x)
        _julia_supported_value(getfield(x,i)) || return false
    end
    true
end
_julia_supported_product(@nospecialize(x)) =
    x isa Union{Tuple,NamedTuple} && nfields(x) > 0 && _julia_supported_fields(x)

function _julia_math_input(@nospecialize(name),@nospecialize(value))
    value isa _JuliaReal && return _JuliaMathTerm(name,typeof(value),nothing,:scalar,false,value)
    value isa Array{<:_JuliaReal} && return _JuliaMathTerm(name,eltype(value),axes(value),:array,false,value)
    _julia_supported_product(value) && return _JuliaMathTerm(name,typeof(value),nothing,:product,false,value)
    nothing
end

function _julia_math_function(x,@nospecialize(k))
    if x isa GlobalRef && isdefined(x.mod,x.name) && isconst(x.mod,x.name)
        return getglobal(x.mod,x.name)
    elseif x isa Symbol && isdefined(Base,x)
        return getglobal(Base,x)
    elseif Meta.isexpr(x,:ref,2) && x.args[1] === :__callables__ && x.args[2] isa Int
        return getfield(getfield(k,:callables)::Tuple,x.args[2])
    end
    nothing
end

function _julia_callable_callee(p,@nospecialize(f))
    name = nameof(f)
    if isdefined(@__MODULE__,name) && getglobal(@__MODULE__,name) === f && name ∉ p.used
        return name
    end
    mod = parentmodule(f)
    if (Base.isidentifier(String(name)) || Base.isoperator(name)) &&
            isdefined(mod,name) && isconst(mod,name) && getglobal(mod,name) === f
        return GlobalRef(mod,name)
    end
    nothing
end

function _julia_pure_scalar(@nospecialize(f), ts)
    all(t -> t <: _JuliaReal, ts) || return nothing, false
    T, nothrow = _pure_scalar(f, ts)
    !isnothing(T) && T <: _JuliaReal ? (T, nothrow) : (nothing, false)
end

function _julia_project_term(base::_JuliaMathTerm, key)
    base.kind === :product || return nothing
    proto = base.prototype
    if key isa Int
        1 <= key <= nfields(proto) || return nothing
        val = getfield(proto, key)
        expr = :($(base.expression)[$key])
    elseif key isa Symbol && proto isa NamedTuple && key in fieldnames(typeof(proto))
        val = getfield(proto, key)
        expr = :($(base.expression).$key)
    else
        return nothing
    end
    _julia_math_input(expr, val)
end

function _julia_math_operation(p,@nospecialize(f),args,broadcasted)
    isnothing(f) && return nothing
    any(isnothing,args) && return nothing
    if !broadcasted && length(args) == 1 && args[1].kind === :product
        f === Base.first && return _julia_project_term(args[1], 1)
        f === Base.last && return _julia_project_term(args[1], nfields(args[1].prototype))
    elseif !broadcasted && length(args) == 2 && args[1].kind === :product &&
            (f === Base.getindex || f === Base.getfield) &&
            (args[2].kind === :symbol || args[2].kind === :scalar && args[2].expression isa Int)
        # A part of a tuple or record at a place the text gives: an integer, or a
        # quoted name. A number held under a name is a place of the run, also where
        # the record has a field of that name, and stays ReactiveKernels'.
        return _julia_project_term(args[1], args[2].expression)
    elseif !broadcasted && length(args) == 1 && args[1].kind === :array && f === Base.length
        # The length of an array held under a name, or of one that is a field of a
        # record held under one, as its author writes it. It reads none of the
        # array's values.
        callee = _julia_callable_callee(p, f)
        isnothing(callee) && return nothing
        return _JuliaMathTerm(Expr(:call,callee,args[1].expression),Int,nothing,:scalar)
    elseif !broadcasted && length(args) >= 2 && args[1].kind === :array && f === Base.getindex &&
            isconcretetype(args[1].element) && all(a -> a.kind === :scalar && a.expression isa Int, args[2:end])
        # One entry of such an array at a place written out in integers, `x[1]`.
        # The text is the author's, so a place the array lacks fails where the
        # run reaches it. A place that is a value of the run stays ReactiveKernels'.
        places = Any[a.expression for a in args[2:end]]
        return _JuliaMathTerm(Expr(:ref,args[1].expression,places...),args[1].element,nothing,:scalar)
    end
    any(a -> a.kind === :product, args) && return nothing
    f === ReactiveKernels._native_mul && (f = (*))
    callee = _julia_callable_callee(p, f)
    isnothing(callee) && return nothing
    nothrow = false
    if f === LinearAlgebra.dot
        length(args) == 2 && all(x -> x.kind === :array,args) || return nothing
        broadcasted && return nothing
        ts = Type[Array{x.element,length(x.axes)} for x in args]
        T = Base.promote_op(f,ts...)
        ax = nothing
    else
        ts = Tuple(Type[a.element for a in args])
        T, nothrow = _julia_pure_scalar(f, ts)
        isnothing(T) && return nothing
        arrays = filter(a -> a.axes !== nothing,args)
        ax = isempty(arrays) ? nothing : first(arrays).axes
        if ax !== nothing
            all(a -> a.axes == ax, arrays) || return nothing
            if !broadcasted
                # Undotted linear vector-space operations (+, -, scalar *, array / scalar)
                # fuse identically to broadcasts; matrix-vector/matrix * stays linear algebra.
                # `zero` of an array held under a name, or of an array that is a field of a
                # record held under one, is the zero of each of its cells. It reads the array's
                # axes and element type and none of its values, so a result that is the same
                # name's next value needs no staging.
                allowed = (f in ((+), (-)) && (length(args) == 1 || length(arrays) == length(args))) ||
                          (f === (*) && length(args) == 2 && length(arrays) == 1) ||
                          (f === (/) && length(args) == 2 && length(arrays) == 1 && args[1].axes !== nothing) ||
                          (f === zero && length(args) == 1 && args[1].kind === :array)
                allowed || return nothing
                broadcasted = true
            end
        end
    end
    isconcretetype(T) && T <: _JuliaReal || return nothing
    operands = Any[a.expression for a in args]
    if !broadcasted
        any(a -> a.kind === :broadcast,args) && return nothing
        return _JuliaMathTerm(Expr(:call,callee,operands...),T,nothing,:scalar)
    end
    dotted = callee isa Symbol && Base.isoperator(callee) ?
        Expr(:call,Symbol(".",callee),operands...) : Expr(:.,callee,Expr(:tuple,operands...))
    # Primitive float arithmetic and compiler-proven nothrow scalar functions
    # fill the destination without failing mid-loop; others stage in spare.
    total = nothrow ||
            f in ((+),(-),(*)) && (T <: AbstractFloat || all(a -> a.element === T,args)) ||
            f === (/) && T <: AbstractFloat
    _JuliaMathTerm(dotted,T,ax,:broadcast,!total || any(a -> a.fallible_broadcast,args))
end

function _julia_unwrap_source(@nospecialize(callable))
    src = if callable isa ReactiveKernels._KernelSource
        callable
    elseif callable isa ReactiveKernels._KernelSplit && callable.call isa ReactiveKernels._KernelSource
        getfield(callable, :call)
    else
        return nothing
    end
    captures = getfield(src, :captures)::NamedTuple
    _julia_supported_fields(captures) || return nothing
    # A step with an anonymous function keeps no expression. It is called as it is.
    companion = getfield(src, :companion)
    isnothing(companion) && return nothing
    ast = RuntimeGeneratedFunctions.get_expression(companion)
    Meta.isexpr(ast, :(->), 2) || return nothing
    sig, body = ast.args
    params = Meta.isexpr(sig, :tuple) ? sig.args : Any[sig]
    length(params) >= 1 || return nothing
    cap_sym = Meta.isexpr(params[1], :(::), 2) ? params[1].args[1] : params[1]
    cap_sym isa Symbol || return nothing
    formals = Symbol[]
    for arg in params[2:end]
        sym = Meta.isexpr(arg, :(::), 2) ? arg.args[1] : arg
        sym isa Symbol || return nothing
        push!(formals, sym)
    end
    cap_sym, captures, formals, body
end

function _julia_is_colon(x, @nospecialize(k))
    x === :(:) && return true
    _julia_math_function(x, k) === (:)
end

function _julia_clean_stmts(args)
    [s for s in args if !(s isa LineNumberNode || Meta.isexpr(s, :meta))]
end

function _julia_math_terms(p,@nospecialize(k),xs,env,temporaries,used)
    terms = Union{Nothing,_JuliaMathTerm}[]
    for x in xs
        push!(terms, _julia_math_term(p,k,x,env,temporaries,used))
    end
    terms
end

# One step of RK's native program: `__cache_apply__(cache, operation, arguments...)`
# computes the operation into a buffer of its own.
function _julia_math_step(p,@nospecialize(k),operands,env,temporaries,used)
    length(operands) >= 3 || return nothing
    cache, table, arguments... = operands
    Meta.isexpr(cache,:ref,2) && cache.args[1] === :__caches__ || return nothing
    operation = _julia_math_function(table,k)
    if operation isa ReactiveKernels._MaterializeStep
        length(arguments) == 1 || return nothing
        return _julia_math_materialized(_julia_math_term(p,k,only(arguments),env,temporaries,used))
    elseif operation isa ReactiveKernels._MatMulStep
        length(arguments) == 2 || return nothing
        a, b = _julia_math_terms(p,k,arguments,env,temporaries,used)
        !isnothing(a) && !isnothing(b) && a.kind === :array && b.kind === :array || return nothing
        length(a.axes) == 2 && length(b.axes) in (1, 2) && a.axes[2] == b.axes[1] || return nothing
        a.element === b.element && a.element <: Union{Float32,Float64} || return nothing
        out_ax = length(b.axes) == 1 ? (a.axes[1],) : (a.axes[1], b.axes[2])
        return _JuliaMathTerm((a.expression, b.expression), a.element, out_ax, :matmul)
    elseif operation isa ReactiveKernels._GatherStep
        length(arguments) >= 2 || return nothing
        a = _julia_math_term(p,k,first(arguments),env,temporaries,used)
        idx = _julia_math_term(p,k,last(arguments),env,temporaries,used)
        !isnothing(a) && !isnothing(idx) && a.kind === :array && idx.kind === :array || return nothing
        length(arguments) == length(a.axes) + 1 && length(idx.axes) == 1 && idx.element <: Integer || return nothing
        all(c -> _julia_is_colon(c, k), arguments[2:end-1]) || return nothing
        out_ax = (Base.front(a.axes)..., idx.axes[1])
        return _JuliaMathTerm((a.expression, idx.expression), a.element, out_ax, :gather_last)
    elseif operation === ReactiveKernels._owned_copy || operation === copy
        # A copy of an array that has a name here, or that is a part of a record
        # held under one. ReactiveKernels gives it a buffer of its own, and here
        # its values go straight into the result's.
        length(arguments) == 1 || return nothing
        a = _julia_math_term(p,k,only(arguments),env,temporaries,used)
        !isnothing(a) && a.kind === :array || return nothing
        return _JuliaMathTerm(a.expression,a.element,a.axes,:materialize)
    elseif operation isa Function
        # Undotted array arithmetic has one buffer per call: `q + dt * p` adds
        # the buffered `dt * p` to `q`.
        args = _julia_math_terms(p,k,arguments,env,temporaries,used)
        return _julia_math_materialized(_julia_math_fused(p,operation,args,false))
    end
    nothing
end

_julia_math_materialized(::Nothing) = nothing
_julia_math_materialized(term::_JuliaMathTerm) = term.kind === :broadcast ?
    _JuliaMathTerm(term.expression,term.element,term.axes,:materialize,term.fallible_broadcast) : nothing

function _julia_math_term(p,@nospecialize(k),@nospecialize(x),env,temporaries,used)
    x isa _JuliaReal && return _julia_math_input(x,x)
    x isa QuoteNode && x.value isa Symbol && return _JuliaMathTerm(x.value,Symbol,nothing,:symbol)
    if x isa GlobalRef && isdefined(x.mod,x.name) && isconst(x.mod,x.name)
        value = getglobal(x.mod,x.name)
        value isa _JuliaReal && return _julia_math_input(value,value)
    end
    if x isa Symbol
        haskey(env,x) || return nothing
        if x in temporaries
            x in used && return nothing
            push!(used,x)
        end
        return env[x]
    end
    if Meta.isexpr(x,:ref,2)
        base = _julia_math_term(p,k,x.args[1],env,temporaries,used)
        idx = x.args[2] isa Int ? x.args[2] : begin
            it = _julia_math_term(p,k,x.args[2],env,temporaries,used)
            # A constant of a module, or a local that the text sets to an integer,
            # is that integer. An input of the kernel has a name here and the value
            # of its example beside it: a place read from the example would be
            # written into the text for every call.
            !isnothing(it) && it.kind === :scalar && it.expression isa Int ? it.expression : nothing
        end
        !isnothing(base) && idx isa Int && return _julia_project_term(base, idx)
        return nothing
    elseif Meta.isexpr(x,:.,2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        base = _julia_math_term(p,k,x.args[1],env,temporaries,used)
        !isnothing(base) && return _julia_project_term(base, x.args[2].value)
        return nothing
    elseif Meta.isexpr(x,:block)
        stmts = _julia_clean_stmts(x.args)
        length(stmts) == 1 || return nothing
        inner = only(stmts)
        Meta.isexpr(inner, :return, 1) && (inner = only(inner.args))
        return _julia_math_term(p,k,inner,env,temporaries,used)
    elseif Meta.isexpr(x,:return,1)
        return _julia_math_term(p,k,only(x.args),env,temporaries,used)
    elseif Meta.isexpr(x,:let,2)
        aliases,body = x.args
        aliases = Meta.isexpr(aliases,:block) ? aliases.args : (aliases,)
        local_env = copy(env)
        for binding in aliases
            (binding isa LineNumberNode || Meta.isexpr(binding,:meta)) && continue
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
    op === :__cache_apply__ && return _julia_math_step(p,k,operands,env,temporaries,used)
    f = _julia_math_function(op,k)
    broadcasted = f === Base.Broadcast.broadcasted
    if broadcasted
        isempty(operands) && return nothing
        f = _julia_math_function(popfirst!(operands),k)
    end
    unwrapped = _julia_unwrap_source(f)
    if !isnothing(unwrapped)
        cap_sym, cap_val, sub_formals, sub_body = unwrapped
        # Captures must not embed array constants into the driver AST; only scalar/index captures inline.
        for i in 1:nfields(cap_val)
            getfield(cap_val,i) isa _JuliaReal || return nothing
        end
        length(sub_formals) == length(operands) || return nothing
        args = _julia_math_terms(p,k,operands,env,temporaries,used)
        any(a -> isnothing(a) || a.kind in (:materialize, :matmul, :gather_last), args) && return nothing
        sub_env = Dict{Symbol,_JuliaMathTerm}(zip(sub_formals, args))
        if nfields(cap_val) > 0
            sub_env[cap_sym] = _JuliaMathTerm(cap_sym, typeof(cap_val), nothing, :product, false, cap_val)
        end
        return _julia_math_term(p, k, sub_body, sub_env, Set{Symbol}(), Set{Symbol}())
    end
    f isa Function || return nothing
    args = _julia_math_terms(p,k,operands,env,temporaries,used)
    _julia_math_fused(p,f,args,broadcasted)
end

# An operation on terms, some of which RK buffers. Arithmetic over equal axes
# reads each cell of a buffered broadcast once, at the cell's own index, so one
# loop computes both. Any other buffer belongs to the RK workspace: leaving that
# cut intact avoids allocating it or changing its evaluation schedule.
function _julia_math_fused(p,@nospecialize(f),args,broadcasted)
    held = f in (+, -, *, /) ? (:matmul, :gather_last) : (:materialize, :matmul, :gather_last)
    any(a -> !isnothing(a) && a.kind in held,args) && return nothing
    _julia_math_operation(p,f,args,broadcasted)
end

# A `let` local for the kernel's local `name`. It may not hide a function that
# the expression calls by its bare name (`_julia_callable_callee`), as an
# authored `max = a + b` would hide the `max` of a helper inlined beside it.
function _julia_math_local!(used, name)
    stem = _julia_identifier(name)
    sym = _julia_fresh!(used, stem)
    while isdefined(@__MODULE__, sym)
        sym = _julia_fresh!(used, stem)
    end
    sym
end

function _julia_math_wrap_lets(let_bindings, expr)
    isempty(let_bindings) && return expr
    Expr(:let, Expr(:block, let_bindings...), expr)
end

# The destination of a broadcast that runs in a function of its own, as `_julia_apart(bank) .= x .+ s .* y`. The driver of a
# method is one large function, and LLVM's code for a broadcast written out in it is slower than that of the broadcast alone.
# It is Julia's own broadcast all the same, which checks the lengths and copies an operand that overlaps the destination in
# part. Its value is the array.
struct _JuliaApart{A<:AbstractArray}
    array::A
end
_julia_apart(array::AbstractArray) = _JuliaApart(array)
@noinline _julia_broadcast!(array, source) = Base.Broadcast.materialize!(array, source)
@inline Base.Broadcast.materialize!(d::_JuliaApart, source::Base.Broadcast.Broadcasted{<:Any}) = _julia_broadcast!(d.array, source)
@inline Base.Broadcast.materialize!(d::_JuliaApart, source) = _julia_broadcast!(d.array, source)

# Store `rhs(bank)`, an expression filling `bank`, in `dest`. A staged fill can
# fail partway or read `dest`, so it writes the spare and the banks then swap.
function _julia_math_fill!(p, dest, staged, let_bindings, @nospecialize(rhs))
    field, buffer = _julia_value(p, dest), _julia_bank!(p, dest, false)
    staged || return :($field = $(_julia_math_wrap_lets(let_bindings, rhs(buffer))))
    spare = _julia_bank!(p, dest, true)
    _julia_math_wrap_lets(let_bindings, quote
        $field = $(rhs(spare))
        ($buffer, $spare) = ($spare, $buffer)
    end)
end

# `vouched`: whether the package answers for the kernel (`_julia_vouched`). The
# arithmetic written out below needs no answer, whatever the kernel is, since
# nothing in it writes an argument. A function of the kernel's text is called
# on numbers, entry by entry. Of an array held under a name the text may also
# read the `length`, and one entry at a place written in integers (`x[1]`):
# both read. The operations on whole arrays are the driver's own (a matrix
# product or a gather), and each fills its destination, a bank of the
# driver. A body that is one call of a named function hands that function the
# arguments, so the call is prepared like any other (`_julia_own_code!`).
function _julia_math(p,@nospecialize(f),inputs::Vector{Symbol},dest::Symbol,vouched::Bool)
    k = f isa ReactiveKernels._KernelSignatureCallable ? getfield(f, :target) : f
    k isa ReactiveKernels.NonAllocatingKernel || return nothing
    ast = getfield(k, :ast)::Expr
    Meta.isexpr(ast,:function,2) || return nothing
    signature,body = ast.args
    Meta.isexpr(signature,:tuple) && length(signature.args) == length(inputs)+4 || return nothing
    signature.args[1:4] == [:__constants__,:__callables__,:__caches__,:__cache_apply__] || return nothing
    formals = map(arg -> Meta.isexpr(arg,:(::),2) ? arg.args[1] : arg, signature.args[5:end])
    # If the entire native body forwards to a named numerical helper, call
    # that same global directly. Preserve its retained result and alias rules.
    statements = _julia_clean_stmts(body.args)
    if length(statements) == 2 && Meta.isexpr(statements[1],:(=),2) && Meta.isexpr(statements[2],:return,1)
        result, call = statements[1].args
        if result === only(statements[2].args) && Meta.isexpr(call,:call) && call.args[2:end] == formals
            op = _julia_math_function(first(call.args),k)
            if op isa Function && parentmodule(op) !== Base && op !== LinearAlgebra.dot
                mod,name = parentmodule(op),nameof(op)
                # A number whose type inference leaves open goes through the workspace, which checks it (`_julia_held`).
                held = _number_types(p.prototypes[dest])
                known = isnothing(held) ||
                    _numbers_known(held,Base.promote_op(op,Any[typeof(p.prototypes[n]) for n in inputs]...))
                if known && Base.isidentifier(String(name)) && isdefined(mod,name) && isconst(mod,name) &&
                        getglobal(mod,name) === op
                    fun = mod === (@__MODULE__) && name ∉ p.used ? name : GlobalRef(mod,name)
                    rhs = Expr(:call,fun,(_julia_value(p,n) for n in inputs)...)
                    own = vouched ? nothing : _julia_own_code!(p,inputs)
                    slots,rotations = _julia_writes!(p,Symbol[dest],inputs)
                    code = _julia_publish(p,Symbol[dest],rhs,slots,rotations)
                    return isnothing(own) ? code : Expr(:block,own,code)
                end
            end
        end
    end
    env = Dict{Symbol,_JuliaMathTerm}()
    local_used = copy(p.used)
    # The result's banks may get their names only once the locals have theirs.
    foreach(spare -> _julia_fresh!(local_used,_julia_bank_name(p,dest,spare)), (false,true))
    for (formal,name) in zip(formals,inputs)
        formal isa Symbol || return nothing
        term = _julia_math_input(_julia_value(p,name),p.prototypes[name])
        isnothing(term) && return nothing
        env[formal] = term
        push!(local_used, formal)
    end
    # Count symbol references across statements so multi-use or fallible scalar
    # locals can be bound once in a sequential `let` without losing sharing or exceptions.
    ref_counts = Dict{Symbol,Int}()
    function count_refs!(node)
        if node isa Symbol
            ref_counts[node] = get(ref_counts, node, 0) + 1
        elseif node isa Expr
            foreach(count_refs!, node.args)
        end
    end
    for i in eachindex(statements)
        stmt = statements[i]
        if Meta.isexpr(stmt, :(=), 2)
            count_refs!(stmt.args[2])
        else
            count_refs!(stmt)
        end
    end
    temporaries,used = Set{Symbol}(),Set{Symbol}()
    let_bindings = Expr[]
    for (idx, stmt) in enumerate(statements)
        if Meta.isexpr(stmt,:(=),2)
            name,rhs = stmt.args
            name isa Symbol && !haskey(env,name) || return nothing
            value = _julia_math_term(p,k,rhs,env,temporaries,used)
            isnothing(value) && return nothing
            is_final_ret = idx + 1 == length(statements) && Meta.isexpr(statements[idx+1], :return, 1) &&
                only(statements[idx+1].args) === name && isempty(let_bindings)
            if value.kind === :scalar && value.expression isa Expr && !is_final_ret && get(ref_counts, name, 0) != 1
                sym = _julia_math_local!(local_used, name)
                push!(let_bindings, :($sym = $(value.expression)))
                env[name] = _JuliaMathTerm(sym, value.element, nothing, :scalar)
            else
                env[name] = value
                push!(temporaries,name)
            end
        elseif Meta.isexpr(stmt,:return,1)
            term = _julia_math_term(p,k,only(stmt.args),env,temporaries,used)
            isnothing(term) && return nothing
            used == temporaries || return nothing
            output = p.prototypes[dest]
            field = _julia_value(p,dest)
            if term.kind === :scalar && typeof(output) === term.element
                return :($field = $(_julia_math_wrap_lets(let_bindings, term.expression)))
            elseif term.kind === :array && output isa Array{term.element} && axes(output) == term.axes
                slots, rotations = _julia_writes!(p, Symbol[dest], inputs)
                return _julia_math_wrap_lets(let_bindings, _julia_publish(p, Symbol[dest], term.expression, slots, rotations))
            elseif (term.kind === :materialize || term.kind === :broadcast) && output isa Array{term.element} && axes(output) == term.axes
                return _julia_math_fill!(p, dest, term.fallible_broadcast, let_bindings,
                    bank -> :(_julia_apart($bank) .= $(term.expression)))
            elseif term.kind === :matmul && output isa Array{term.element} && axes(output) == term.axes
                a_expr, b_expr = term.expression
                # LinearAlgebra.mul! works on StridedArray; ensure inputs are dense Vector/Matrix if SubArray might be non-strided, or use _julia_example!
                foreach(n -> p.prototypes[n] isa AbstractArray && _julia_example!(p, n), inputs)
                return _julia_math_fill!(p, dest, dest in inputs, let_bindings,
                    bank -> :(LinearAlgebra.mul!($bank, $a_expr, $b_expr)))
            elseif term.kind === :gather_last && output isa Array{term.element} && axes(output) == term.axes
                a_expr, idx_expr = term.expression
                return _julia_math_fill!(p, dest, dest in inputs, let_bindings,
                    bank -> :(_julia_gather_last!($bank, $a_expr, $idx_expr)))
            end
            return nothing
        else
            return nothing
        end
    end
    nothing
end
