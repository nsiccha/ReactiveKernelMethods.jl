# Follow the axes through the same rules that found the types. An axis has
# a length for the rule's ordinary dimension checks and, separately, its
# origin. Only the latter reaches the scheduler. No element is ever read.
struct _NamedExtent <: AbstractUnitRange{Int}
    count::Int
    origin::Any
end
Base.first(::_NamedExtent) = 1
Base.last(x::_NamedExtent) = x.count
Base.length(x::_NamedExtent) = x.count
struct _ShapeArray{T,N} <: AbstractArray{T,N}
    ranges::NTuple{N,_NamedExtent}
end
Base.axes(x::_ShapeArray) = x.ranges
Base.size(x::_ShapeArray) = map(length, x.ranges)
_extent(x::_NamedExtent) = x
_extent(x::AbstractUnitRange) = _NamedExtent(length(x), length(x))
_shape_array(T, ax) = _ShapeArray{T,length(ax)}(map(_extent, ax))

# Type inference for a matrix product needs the storage type. Shape-only
# arrays deliberately have no method for reading individual elements.
_storage_type(@nospecialize(x)) = typeof(x)
_storage_type(::_ShapeArray{T,N}) where {T,N} = Array{T,N}
_storage_type(::LinearAlgebra.Transpose{T,_ShapeArray{T,1}}) where {T} = LinearAlgebra.Transpose{T,Vector{T}}
_storage_type(::LinearAlgebra.Adjoint{T,_ShapeArray{T,1}}) where {T} = LinearAlgebra.Adjoint{T,Vector{T}}

# A broadcast can use either operand's axis on the next call, even when
# their lengths agree in the example. Only a *literal* one can be dropped.
function _broadcast_extent(a, b)
    x, y = _extent(a), _extent(b)
    length(x) == length(y) || length(x) == 1 || length(y) == 1 ||
        throw(DimensionMismatch("cannot broadcast axes of lengths $(length(x)) and $(length(y))"))
    x.origin === 1 && return y
    (y.origin === 1 || x.origin === y.origin) && return x
    _NamedExtent(length(x) == 1 ? length(y) : length(x), _axis_calculation(:broadcast, x.origin, y.origin))
end
function _broadcast_axes(arrays)
    any(a -> any(r -> r isa _NamedExtent, axes(a)), arrays) || return Base.Broadcast.combine_axes(arrays...)
    ntuple(maximum(ndims, arrays)) do i
        reduce(_broadcast_extent, (axes(a,i) for a in arrays))
    end
end
function _flat_extent(a)
    ax = axes(a)
    any(r -> r isa _NamedExtent, ax) || return Base.OneTo(length(a))
    foldl(ax; init=_NamedExtent(1,1)) do u, v
        x, y = u.origin, _extent(v).origin
        _NamedExtent(length(u)*length(v), x === 1 ? y : y === 1 ? x : _axis_calculation(:*, x, y))
    end
end

# Rebuild a record with its arrays replaced, keeping both field names and
# positions. A named field is read by name in JAX and by position on some
# other targets.
function _shape_of(origin, @nospecialize(x), path::_EntryPath)
    if x isa AbstractArray
        return _ShapeArray{eltype(typeof(x)),ndims(x)}(ntuple(i ->
            _NamedExtent(size(x,i), origin(path, i, size(x,i))), ndims(x)))
    elseif x isa LinearAlgebra.Cholesky
        return LinearAlgebra.Cholesky(_shape_of(origin, x.factors, path), x.uplo, x.info)
    elseif x isa Union{Tuple,NamedTuple}
        fields = Tuple(Any[_shape_of(origin, getfield(x,i), _EntryPath(path.name,
            (path.fields..., fieldname(typeof(x),i)), (path.places..., i))) for i in 1:nfields(x)])
        return x isa NamedTuple ? NamedTuple{keys(x)}(fields) : fields
    end
    x
end
_root_path(n) = _EntryPath(n, (), ())
function _declare_axes!(origin, s, name)
    haskey(s.layouts.values, name) || return
    s.layouts.named[name] = _shape_of(origin, s.layouts.values[name], _root_path(name))
end

# These are declarations of a particular builder. User equations with
# identically named inputs get no such constraint.
struct _LikeEntry
    name::Symbol
    example::Any
end

function _coordinate_axes!(s, names, position=:position)
    isempty(names) && return
    d = _EntrySize(_root_path(position), 1, length(s.layouts.values[position]))
    for name in names
        _declare_axes!(s, name) do path, i, n
            n == d.example || throw(DimensionMismatch("axis $i of $(_entry_text(path)) must match $position"))
            d
        end
    end
end

# Keep the scalar type from the original pass, including in a record. In
# particular a wrapper used by the layout rules is never a port type.
function _declaration(@nospecialize(x), @nospecialize(shape))
    if x isa AbstractArray
        ax = ntuple(ndims(x)) do i
            shape isa AbstractArray && ndims(shape) == ndims(x) && size(x,i) == size(shape,i) || return nothing
            _extent(axes(shape,i)).origin
        end
        return _AxesLayout{eltype(typeof(x)),ndims(x)}(ax)
    elseif x isa LinearAlgebra.Cholesky
        matrix = shape isa LinearAlgebra.Cholesky ? shape.factors : nothing
        return _CholeskyLayout(_declaration(x.factors, matrix), x.uplo, x.info)
    elseif x isa Union{Tuple,NamedTuple}
        parts = Tuple(Any[_declaration(getfield(x,i), shape isa Union{Tuple,NamedTuple} && i <= nfields(shape) ?
            getfield(shape,i) : nothing) for i in 1:nfields(x)])
        return x isa NamedTuple ? NamedTuple{keys(x)}(parts) : parts
    end
    typeof(x)
end

_needs_axes(@nospecialize(x)) = x isa Union{Tuple,NamedTuple} ? any(_needs_axes, x) :
    x isa Union{AbstractArray,LinearAlgebra.Cholesky}

# Rules for a bank already have a checked origin for the count, including
# through record projections and copies (_check_bank_lengths).
function _count_origin(s, lengths, name)
    index = findfirst(k -> k.counted === s.build.renamed(name), lengths)
    isnothing(index) && return nothing
    found = lengths[index].found
    n = first(found)
    n isa Integer && return Int(n)
    places = Base.tail(found)
    value = s.layouts.values[n]
    fields = Any[]
    for i in places
        push!(fields, fieldname(typeof(value), i))
        value = getfield(value, i)
    end
    _EntryPath(n, Tuple(fields), places)
end

function _axis_results(s, lengths, rule, args)
    f = rule.infer
    # Working backwards from a copy or fill can supply an example, but
    # cannot prove a callback's axes. In w .= u, u may have length one.
    _goes_back(f) && return ()
    if f isa _BankLayout
        return (_bank_shape(f, args, () -> _count_origin(s, lengths, last(rule.inputs))),)
    end
    f isa _CallLayout && !(f.own isa _EquationLayout) && return ()
    result = _for_a_name(f isa _EquationLayout ? f(args; again=true) : f(args))
    length(rule.outputs) == 1 ? (result,) : result isa Tuple ? result : ()
end

function _declarations(s, lengths)
    found = Dict{Symbol,Any}()
    isnothing(s.layouts) && return found
    layouts = s.layouts
    # Values without arrays already have all their layout information.
    # Initial hints that are arrays supply a type only, unless the builder
    # has declared the axes. Their numerical sizes justify no equality.
    named = _SourceLayouts()
    values = named.values
    for (name, x) in layouts.values
        if haskey(layouts.named, name)
            values[name] = layouts.named[name]
        elseif !_needs_axes(x)
            values[name] = x
        elseif name in s.entries
            values[name] = _shape_of(_EntrySize, x, _root_path(name))
        end
    end
    # A hint or input that the build handed on to a different quantity.
    for (name, example) in layouts.handed
        haskey(values, name) && continue
        try
            values[name] = example(named)
        catch err
            err isa KeyError || rethrow()
        end
    end
    # As in _resolve_layouts!, a rule becomes ready when its last operand
    # has a shape. No recipe, target or draw is evaluated here.
    waiting = Dict{Symbol,Vector{Int}}()
    missing = zeros(Int, length(layouts.asked))
    ready = Int[]
    for (i, rule) in enumerate(layouts.asked)
        all(n -> haskey(values, n), rule.outputs) && continue
        for n in rule.inputs
            haskey(values,n) && continue
            push!(get!(Vector{Int}, waiting, n), i)
            missing[i] += 1
        end
        missing[i] == 0 && push!(ready, i)
    end
    for i in ready
        rule = layouts.asked[i]
        all(n -> haskey(values,n), rule.outputs) && continue
        results = _unless_refused(() -> _axis_results(s, lengths, rule, _operands(rule, values)), ())
        for (n, value) in zip(rule.outputs, results)
            (haskey(values,n) || !_layout_known(value)) && continue
            values[n] = _kept_example(value)
            for j in get(waiting, n, ())
                missing[j] -= 1
                missing[j] == 0 && push!(ready, j)
            end
        end
    end
    for q in s.quantities
        n = q.name
        value = layouts.values[n]
        # A builder can leave its key or model data to an external binding.
        found[n] = isnothing(value) ? get(s.types, n, Nothing) : _declaration(value, get(values, n, nothing))
    end
    found
end
