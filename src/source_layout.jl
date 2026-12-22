# These rules propagate exemplars. They inspect array axes, tuple fields and
# Julia's inferred scalar result types, without evaluating an authored recipe.
# A rule takes its operand exemplars as one `Vector{Any}`, and these functions
# read exemplars as `@nospecialize`: one compiled copy serves every layout.
struct _LayoutRule
    inputs::Tuple
    outputs::Tuple
    infer::Function
end
_layout_tuple(args) = Tuple(args)

struct _SourceLayouts
    values::Dict{Symbol,Any}
    rules::Vector{_LayoutRule}
end

struct _SourcePorts
    types::Dict{Symbol,Any}
    ports::Tuple
    names::Tuple
end
_port_types(types) = types
_port_types(p::_SourcePorts) = NamedTuple{p.ports}(map(n -> p.types[n], p.names))

# The ports of a kernel that runs at every slice of a last axis: a flagged port
# takes one slice of its quantity.
struct _SlicePorts
    whole::_SourcePorts
    mapped::Tuple{Vararg{Bool}}
end
_slice_type(@nospecialize(T)) = T
_slice_type(::Type{<:AbstractVector{T}}) where {T} = T
_slice_type(::Type{<:AbstractArray{T,N}}) where {T,N} = Array{T,N-1}
_slice_ports(p::_SourcePorts, mapped) = _SlicePorts(p, mapped)
_slice_ports(types::NamedTuple, mapped) =
    NamedTuple{keys(types)}(map((T, m) -> m ? _slice_type(T) : T, Tuple(types), mapped))
_port_types(p::_SlicePorts) = _slice_ports(_port_types(p.whole), p.mapped)

struct _UnknownLayout end
const _unknown_layout = _UnknownLayout()
function _layout_known(@nospecialize(x))
    x isa Union{Tuple,NamedTuple} || return x !== _unknown_layout
    for i in 1:nfields(x)
        _layout_known(getfield(x,i)) || return false
    end
    true
end

function _same_layout(@nospecialize(a), @nospecialize(b))
    if a isa AbstractArray && b isa AbstractArray
        return eltype(a) === eltype(b) && axes(a) == axes(b)
    elseif a isa LinearAlgebra.Cholesky && b isa LinearAlgebra.Cholesky
        return typeof(a) === typeof(b) && axes(a.factors) == axes(b.factors) && a.uplo == b.uplo
    elseif (a isa Tuple && b isa Tuple) || (a isa NamedTuple && b isa NamedTuple)
        nfields(a) == nfields(b) || return false
        a isa NamedTuple && fieldnames(typeof(a)) != fieldnames(typeof(b)) && return false
        for i in 1:nfields(a)
            _same_layout(getfield(a,i), getfield(b,i)) || return false
        end
        return true
    end
    typeof(a) === typeof(b)
end

function _record_layout!(s, name::Symbol, @nospecialize(value))
    layouts = s.layouts.values
    if haskey(layouts, name)
        _same_layout(layouts[name], value) || throw(ArgumentError(
            "inconsistent sampler layout for $name: $(typeof(layouts[name])) and $(typeof(value)) must agree in type and array axes"))
        return false
    end
    layouts[name] = value
    s.types[name] = typeof(value)
    true
end

Base.@nospecializeinfer function _layout_rule!(@nospecialize(infer), s, @nospecialize(outputs::Tuple), @nospecialize(inputs::Tuple))
    isnothing(s.layouts) || push!(s.layouts.rules, _LayoutRule(inputs, outputs, infer))
    nothing
end

# A composed fragment can mention a quantity before the caller supplies its
# equation. Wake a rule once all its operand layouts are known, in either order.
function _resolve_layouts!(s)
    layouts = s.layouts
    isnothing(layouts) && return
    waiting = Dict{Symbol,Vector{Int}}()
    missing = zeros(Int, length(layouts.rules))
    ready = Int[]
    for (i, rule) in enumerate(layouts.rules)
        for n in rule.inputs
            haskey(layouts.values,n) && continue
            push!(get!(Vector{Int}, waiting, n), i)
            missing[i] += 1
        end
        iszero(missing[i]) && push!(ready, i)
    end
    while !isempty(ready)
        rule = layouts.rules[pop!(ready)]
        result = rule.infer(Any[layouts.values[n] for n in rule.inputs])
        result === _unknown_layout && continue
        values = length(rule.outputs) == 1 ? (result,) : result
        values isa Tuple && length(values) == length(rule.outputs) ||
            throw(DimensionMismatch("sampler layout result for $(rule.outputs)"))
        for (n,value) in zip(rule.outputs,values)
            _layout_known(value) || continue
            _record_layout!(s,n,value) || continue
            for i in get(waiting,n,())
                missing[i] -= 1
                iszero(missing[i]) && push!(ready,i)
            end
        end
    end
    absent = [q.name for q in s.quantities if !haskey(layouts.values,q.name)]
    isempty(absent) || throw(ArgumentError("cannot infer sampler layout for $(join(absent, ", ")); supply exemplars in hints=(name=value, ...) for opaque results or unresolved shapes"))
    empty!(layouts.rules)
    nothing
end

# The layout of `name` as far as the equations written so far give it, or
# `nothing`. A read `x[i]` asks, before all layouts are resolved, whether `i`
# is one index or a vector of them (`_source_read`). Nothing is recorded.
function _layout_so_far(s, name::Symbol)
    layouts = s.layouts
    isnothing(layouts) && return nothing
    haskey(layouts.values, name) && return layouts.values[name]
    # The rules that `name` can follow from, then the layouts they give.
    rules, pending, seen = _LayoutRule[], [name], Set{Symbol}()
    while !isempty(pending)
        n = pop!(pending)
        (haskey(layouts.values, n) || n in seen) && continue
        push!(seen, n)
        for rule in layouts.rules
            n in rule.outputs && !(rule in rules) || continue
            push!(rules, rule)
            append!(pending, rule.inputs)
        end
    end
    found = copy(layouts.values)
    while !haskey(found, name)
        k = findfirst(rule -> all(n -> haskey(found, n), rule.inputs), rules)
        isnothing(k) && return nothing
        rule = popat!(rules, k)
        result = rule.infer(Any[found[n] for n in rule.inputs])
        result === _unknown_layout && continue
        values = length(rule.outputs) == 1 ? (result,) : result
        values isa Tuple && length(values) == length(rule.outputs) || continue
        for (n, value) in zip(rule.outputs, values)
            _layout_known(value) && get!(found, n, value)
        end
    end
    found[name]
end

"""Return the fixed-shape exemplars of an input-based method source in graph order."""
function method_prototypes(s)
    isnothing(s.layouts) && throw(ArgumentError("method_prototypes requires MethodSource(; inputs, hints)"))
    _resolve_layouts!(s)
    (; (q.name => s.layouts.values[q.name] for q in s.quantities)...)
end

function _array_example(T, ax, args)
    for a in args
        a isa AbstractArray && eltype(a) === T && axes(a) == ax && return a
    end
    similar(Array{T}, ax)
end

const _layout_scalar_ops = (:+, :-, :*, :/, :^, :÷, :%, :&, :|, :!, :<, :<=, :>, :>=,
    :(==), :(!=), :abs, :abs2, :sqrt, :exp, :expm1, :log, :log1p, :min, :max, :clamp,
    :zero, :one, :oftype, :sign, :iszero, :isone, :isodd, :iseven, :isfinite, :isnan,
    :sin, :cos, :tanh, :div, :mod, :ifelse)
_layout_eltype(@nospecialize(x)) = x isa AbstractArray ? eltype(x) : typeof(x)

function _product_example(@nospecialize(a), @nospecialize(b))
    a isa AbstractMatrix && b isa Union{AbstractMatrix,AbstractVector} || return _unknown_layout
    axes(a,2) == axes(b,1) || throw(DimensionMismatch("sampler matrix product contracted axes"))
    ax = b isa AbstractVector ? (axes(a,1),) : (axes(a,1), axes(b,2))
    T = Base.promote_op(*, typeof(a), typeof(b))
    T <: AbstractArray && isconcretetype(eltype(T)) || return _unknown_layout
    _array_example(eltype(T),ax,(a,b))
end

function _layout_pure_scalar(@nospecialize(f), op, ts)
    all(t -> t <: Number, ts) || return nothing
    T = Base.promote_op(f, ts...)
    isconcretetype(T) && isbitstype(T) && T <: Number || return nothing
    eff = Base.infer_effects(f, Tuple{ts...})
    if op in _layout_scalar_ops || (Core.Compiler.is_effect_free(eff) && Core.Compiler.is_consistent(eff))
        return T
    end
    nothing
end

function _layout_call(author, op, args::Vector{Any}, broadcasted)
    fn = if isdefined(author, op) && isconst(author, op)
        getglobal(author, op)
    elseif op in (:dot, :cholesky, :logdet, :Symmetric, :transpose, :adjoint, :diag, :norm) && isdefined(LinearAlgebra, op)
        getglobal(LinearAlgebra, op)
    elseif isdefined(Base, op)
        getglobal(Base, op)
    else
        return _unknown_layout
    end
    fn isa Function || fn isa Type || return _unknown_layout
    if !broadcasted && fn === LinearAlgebra.cholesky && length(args) == 1
        a = only(args)
        mat = a isa LinearAlgebra.Symmetric ? parent(a) : a
        mat isa Matrix{<:Union{Float32,Float64}} || return _unknown_layout
        size(mat,1) == size(mat,2) || throw(DimensionMismatch("Cholesky requires a square matrix"))
        # Only the representation and axes are needed. In particular, never
        # factor an input or inspect its numerical values to build a sampler.
        return LinearAlgebra.Cholesky(similar(mat), 'U', 0)
    elseif !broadcasted && fn === LinearAlgebra.Symmetric && length(args) in (1, 2) && first(args) isa Matrix
        m = first(args)
        size(m,1) == size(m,2) || throw(DimensionMismatch("Symmetric requires a square matrix"))
        return LinearAlgebra.Symmetric(m)
    elseif !broadcasted && (fn === LinearAlgebra.transpose || fn === LinearAlgebra.adjoint) &&
            length(args) == 1 && only(args) isa AbstractVecOrMat
        a = only(args)
        ax = a isa AbstractVector ? (Base.OneTo(1), axes(a, 1)) : (axes(a, 2), axes(a, 1))
        return _array_example(eltype(a), ax, ())
    elseif !broadcasted && (fn === Base.zero || fn === Base.copy || fn === Base.similar) &&
            length(args) == 1 && only(args) isa AbstractArray
        return only(args)
    elseif !broadcasted && fn === Base.oftype && length(args) == 2 &&
            first(args) isa AbstractArray && last(args) isa AbstractArray
        axes(first(args)) == axes(last(args)) || return _unknown_layout
        return first(args)
    elseif !broadcasted && fn === Base.size && length(args) in (1, 2) &&
            first(args) isa AbstractArray && (length(args) == 1 || last(args) isa Integer)
        # An array's size is an Int, or a tuple of them; like `length` below,
        # its layout is only its type. JAX emission keeps the value static.
        return length(args) == 1 ? map(zero, size(first(args))) : zero(Int)
    elseif !broadcasted && fn === Base.vec && length(args) == 1 && only(args) isa AbstractArray
        a = only(args)
        return _array_example(eltype(a), (Base.OneTo(length(a)),), (a,))
    elseif !broadcasted && fn === LinearAlgebra.diag && length(args) == 1 && only(args) isa AbstractMatrix
        a = only(args)
        return _array_example(eltype(a), (Base.OneTo(min(size(a, 1), size(a, 2))),), ())
    elseif !broadcasted && fn === LinearAlgebra.logdet && length(args) == 1 && only(args) isa LinearAlgebra.Cholesky
        return zero(eltype(only(args)))
    elseif !broadcasted && fn === (\) && length(args) == 2 && first(args) isa LinearAlgebra.Cholesky
        factor, rhs = args
        rhs isa Union{Vector,Matrix} && eltype(rhs) === eltype(factor) || return _unknown_layout
        size(factor,1) == size(rhs,1) || throw(DimensionMismatch("Cholesky solve right-hand side"))
        return rhs
    elseif !broadcasted && fn === LinearAlgebra.dot && length(args) == 2 && all(x -> x isa AbstractArray, args)
        length(args[1]) == length(args[2]) || throw(DimensionMismatch("sampler dot product lengths"))
        T = Base.promote_op(LinearAlgebra.dot, typeof.(args)...)
        return isconcretetype(T) && T <: Number ? zero(T) : _unknown_layout
    elseif !broadcasted && fn in (Base.sum,Base.prod,Base.maximum,Base.minimum,Base.all,Base.any,Base.length,LinearAlgebra.norm) && length(args) == 1
        a = only(args)
        a isa AbstractArray || return _unknown_layout
        T = Base.promote_op(fn, typeof(a))
        return isconcretetype(T) && T <: Number ? zero(T) : _unknown_layout
    end
    fn isa Function || return _unknown_layout
    if !broadcasted && fn === Base.ifelse && length(args) == 3
        args[1] isa Bool || return _unknown_layout
        _same_layout(args[2],args[3]) || throw(ArgumentError("sampler ifelse branches must have matching layouts"))
        return args[2]
    end
    arrays = filter(a -> a isa AbstractArray, args)
    ts = Any[_layout_eltype(a) for a in args]
    T = _layout_pure_scalar(fn, op, ts)
    isnothing(T) && return _unknown_layout
    isempty(arrays) && return zero(T)
    if broadcasted
        # Every other operand is a number, which has no axes to combine.
        return _array_example(T, Base.Broadcast.combine_axes(arrays...), args)
    elseif fn === (*) && length(arrays) == 2 && length(args) == 2
        return _product_example(args...)
    elseif fn in ((+),(-)) && length(arrays) == length(args)
        ax = axes(first(arrays))
        all(a -> axes(a) == ax, arrays) || throw(DimensionMismatch("sampler array addition or subtraction axes"))
        return _array_example(T, ax, args)
    elseif length(args) == 2 && length(arrays) == 1 && (fn === (*) || (fn === (/) && first(args) isa AbstractArray))
        return _array_example(T, axes(only(arrays)), args)
    end
    _unknown_layout
end

function _layout_expr(@nospecialize(x), env::Dict{Symbol,Any}, author::Module)
    x isa Number && return x
    x isa QuoteNode && return x.value
    x isa GlobalRef && return getglobal(x.mod, x.name)
    if x isa Symbol
        haskey(env,x) && return env[x]
        x in (:Inf,:NaN,:π,:nothing,:missing) && return getfield(Base,x)
    end
    x isa Expr || return _unknown_layout
    if x.head === :ref
        a = _layout_expr(first(x.args),env,author)
        idx = x.args[2:end]
        if a isa Union{Tuple,NamedTuple} && length(idx) == 1 && only(idx) isa Int
            return getfield(a, only(idx)::Int)
        elseif a isa AbstractArray && (length(idx) == 1 || length(idx) == ndims(a))
            T = eltype(a)
            isbitstype(T) && T <: Number || return _unknown_layout
            # One index drops its axis, a vector of indices brings its own,
            # and a colon keeps the array's.
            kept = Any[]
            for (d, i) in enumerate(idx)
                at = i === Symbol(":") ? Colon() : _layout_expr(i,env,author)
                if at isa Colon
                    push!(kept, length(idx) == 1 ? Base.OneTo(length(a)) : axes(a, d))
                elseif at isa AbstractVector{<:Integer} && !(at isa AbstractVector{Bool})
                    push!(kept, axes(at, 1))
                elseif !(at isa Integer)
                    return _unknown_layout
                end
            end
            return isempty(kept) ? zero(T) : _array_example(T, Tuple(kept), ())
        end
        return _unknown_layout
    elseif x.head === :. && last(x.args) isa QuoteNode
        a = _layout_expr(first(x.args),env,author)
        key = last(x.args).value
        return a isa NamedTuple && key in fieldnames(typeof(a)) ? getfield(a, key) : _unknown_layout
    elseif x.head === :tuple && !isempty(x.args) && Meta.isexpr(first(x.args), :parameters)
        length(x.args) == 1 && all(kw -> Meta.isexpr(kw, :kw), first(x.args).args) || return _unknown_layout
        fields = first(x.args).args
        return NamedTuple{Tuple(Symbol[first(kw.args) for kw in fields])}(
            Tuple(Any[_layout_expr(last(kw.args),env,author) for kw in fields]))
    elseif x.head === :tuple
        return Tuple(Any[_layout_expr(y,env,author) for y in x.args])
    end
    dotted = x.head === :. && Meta.isexpr(last(x.args),:tuple)
    (x.head === :call || dotted) || return _unknown_layout
    f = first(x.args)
    f isa Symbol && haskey(env, f) && return _unknown_layout
    scope = author
    if f isa GlobalRef
        scope, f = f.mod, f.name
    elseif Meta.isexpr(f, :., 2) && last(f.args) isa QuoteNode
        owner = first(f.args)
        scope = if owner isa GlobalRef
            getglobal(owner.mod, owner.name)
        elseif owner isa Symbol && isdefined(author, owner)
            getglobal(author, owner)
        else
            return _unknown_layout
        end
        scope isa Module || return _unknown_layout
        f = last(f.args).value
    end
    f isa Symbol || return _unknown_layout
    operands = dotted ? last(x.args).args : x.args[2:end]
    if !dotted && f in (:sum,:prod,:maximum,:minimum,:all,:any) && length(operands) == 2
        mapper, collection = operands
        mapper_scope, mapper_name = mapper isa GlobalRef ? (mapper.mod, mapper.name) : (author, mapper)
        if mapper_name isa Symbol && !haskey(env, mapper_name) && isdefined(mapper_scope, mapper_name) &&
                isdefined(scope, f) && getglobal(scope, f) === getglobal(Base, f)
            fn = getglobal(mapper_scope, mapper_name)
            array = _layout_expr(collection,env,author)
            if fn isa Function && array isa AbstractArray
                T = Base.promote_op(getglobal(Base,f),typeof(fn),typeof(array))
                return isconcretetype(T) && isbitstype(T) && T <: Number ? zero(T) : _unknown_layout
            end
        end
    end
    args = Any[_layout_expr(a,env,author) for a in operands]
    all(_layout_known,args) || return _unknown_layout
    if startswith(String(f),".")
        f = Symbol(chop(String(f);head=1,tail=0))
        dotted = true
    end
    _layout_call(scope,f,args,dotted)
end


_slice_example(k::_ReplaceSlice, a, i, rhs) = a
function _slice_example(k::_ReadSlice{D}, a::AbstractArray{T,N}, i) where {D,T,N}
    D <= N || throw(DimensionMismatch("indexed dimension exceeds the array rank"))
    N == 1 && return T <: Number && isbitstype(T) ? zero(T) : _unknown_layout
    ax = Tuple(axes(a,d) for d in 1:N if d != D)
    _array_example(T,ax,())
end
