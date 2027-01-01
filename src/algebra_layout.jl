# ---- The layouts of linear algebra, of joined arrays and of parts between sizes ----
#
# The second pass asks these (`_resolve_layouts!`). Each rule here says which axes the result has. Julia's inference says its
# type, from the types of the operands alone, so nothing is calculated.
#
# A triangle, a diagonal matrix and the factors of `qr` and `eigen` are parts of an equation only: what Julia returns for
# `low \ x` turns on the type of `low`. No quantity holds one, so a name that is given one has no layout (`_for_a_name`).

# A matrix that Julia keeps in a type of its own. The example holds another one.
const _Triangle = Union{LinearAlgebra.LowerTriangular,LinearAlgebra.UpperTriangular}
const _Special = Union{_Triangle,LinearAlgebra.Diagonal}
# The factors of `qr(a)`, and the factor `Q` among them.
struct _QRExample{A}
    of::A
end
struct _QExample{A}
    of::A
end
const _InEquation = Union{_Special,_QRExample,_QExample,LinearAlgebra.Eigen}

_storage_type(x::LinearAlgebra.LowerTriangular{T,_ShapeArray{T,2}}) where {T} = LinearAlgebra.LowerTriangular{T,Matrix{T}}
_storage_type(x::LinearAlgebra.UpperTriangular{T,_ShapeArray{T,2}}) where {T} = LinearAlgebra.UpperTriangular{T,Matrix{T}}
_storage_type(x::LinearAlgebra.Symmetric{T,_ShapeArray{T,2}}) where {T} = LinearAlgebra.Symmetric{T,Matrix{T}}
_storage_type(x::LinearAlgebra.Diagonal{T,_ShapeArray{T,1}}) where {T} = LinearAlgebra.Diagonal{T,Vector{T}}

# What a name can be given of the layout `x`.
function _for_a_name(@nospecialize(x))
    x isa _InEquation && return _unknown_layout
    x isa Union{Tuple,NamedTuple} && any(i -> _for_a_name(getfield(x, i)) !== getfield(x, i), 1:nfields(x)) || return x
    fields = Tuple(Any[_for_a_name(getfield(x, i)) for i in 1:nfields(x)])
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(fields) : fields
end

_matrix_axes(x::LinearAlgebra.Diagonal) = (axes(x.diag, 1), axes(x.diag, 1))
_matrix_axes(x::Union{_Triangle,LinearAlgebra.Symmetric}) = axes(parent(x))
_matrix_axes(@nospecialize(x::AbstractMatrix)) = axes(x)
_array_axes(@nospecialize(x)) = x isa AbstractMatrix ? _matrix_axes(x) : axes(x)

# An array of the type that Julia's inference gives the call, with the axes `ax`.
function _inferred_example(@nospecialize(fn), args::Vector{Any}, ax::Tuple)
    R = Base.promote_op(fn, Any[_storage_type(a) for a in args]...)
    R isa DataType && R !== Union{} && R <: AbstractArray && isconcretetype(eltype(R)) && ndims(R) == length(ax) || return _unknown_layout
    T = eltype(R)
    R <: Array && return _array_example(T, ax, ())
    R <: LinearAlgebra.LowerTriangular && return LinearAlgebra.LowerTriangular(_array_example(T, ax, ()))
    R <: LinearAlgebra.UpperTriangular && return LinearAlgebra.UpperTriangular(_array_example(T, ax, ()))
    R <: LinearAlgebra.Symmetric && return LinearAlgebra.Symmetric(_array_example(T, ax, ()))
    R <: LinearAlgebra.Diagonal && return LinearAlgebra.Diagonal(_array_example(T, (first(ax),), ()))
    _unknown_layout
end

_is_matrix(@nospecialize(x)) = x isa AbstractMatrix && !(x isa _Row)
function _square_axes(@nospecialize(fn), @nospecialize(x))
    ax = _matrix_axes(x)
    length(ax[1]) == length(ax[2]) || throw(DimensionMismatch("`$fn` needs a square matrix, and this one is $(length(ax[1]))×$(length(ax[2]))"))
    ax
end

# The layout of `fn(args...)`, or `nothing` where `fn` is none of these functions.
function _algebra_layout(@nospecialize(fn), args::Vector{Any})
    n = length(args)
    x = n == 0 ? nothing : args[1]
    if fn in (LinearAlgebra.LowerTriangular, LinearAlgebra.UpperTriangular, Base.inv) && n == 1 && _is_matrix(x)
        return _inferred_example(fn, args, _square_axes(fn, x))
    elseif fn === Base.Matrix && n == 1 && x isa _QExample
        rows, columns = axes(x.of)
        return _array_example(eltype(typeof(x.of)), (rows, _shorter(rows, columns)), ())
    elseif fn in (Base.Matrix, Base.Array) && n == 1 && _is_matrix(x)
        return _inferred_example(fn, args, _matrix_axes(x))
    elseif fn in (LinearAlgebra.tril, LinearAlgebra.triu) && _is_matrix(x) && (n == 1 || n == 2 && args[2] isa Integer)
        return _inferred_example(fn, args, _matrix_axes(x))
    elseif fn in (LinearAlgebra.transpose, LinearAlgebra.adjoint) && n == 1 && x isa _Special
        return _inferred_example(fn, args, reverse(_matrix_axes(x)))
    elseif fn in (LinearAlgebra.Diagonal, LinearAlgebra.diagm) && n == 1 && x isa AbstractVector
        return _inferred_example(fn, args, (axes(x, 1), axes(x, 1)))
    elseif fn === (\) && n == 2 && _is_matrix(x) && (args[2] isa AbstractVector || _is_matrix(args[2]))
        (rows, columns), b = _matrix_axes(x), args[2]
        of_b = b isa AbstractVector ? axes(b) : _matrix_axes(b)
        length(rows) == length(first(of_b)) ||
            throw(DimensionMismatch("`A \\ b` with $(length(rows)) rows in `A` and $(length(first(of_b))) in `b`"))
        return _inferred_example(fn, args, (columns, Base.tail(of_b)...))
    elseif fn === (/) && n == 2 && _is_matrix(x) && _is_matrix(args[2])
        (rows, columns), (others, across) = _matrix_axes(x), _matrix_axes(args[2])
        length(columns) == length(across) ||
            throw(DimensionMismatch("`B / A` with $(length(columns)) columns in `B` and $(length(across)) in `A`"))
        return _inferred_example(fn, args, (rows, others))
    elseif fn === LinearAlgebra.qr && n == 1 && _is_matrix(x) && _storage_type(x) <: Matrix{<:Union{Float32,Float64}}
        return _QRExample(x)
    elseif fn in (LinearAlgebra.eigen, LinearAlgebra.eigvals) && n == 1 && x isa LinearAlgebra.Symmetric{<:Union{Float32,Float64}}
        T, ax = eltype(typeof(x)), _matrix_axes(x)
        values = _array_example(T, (ax[1],), ())
        return fn === LinearAlgebra.eigvals ? values : LinearAlgebra.Eigen(values, _array_example(T, ax, ()))
    elseif fn === ReactiveKernels.rk_cholesky_lower && n == 1 && _is_matrix(x)
        return _inferred_example(fn, args, _square_axes(fn, x))
    elseif fn in (Base.vcat, Base.hcat) && n >= 1
        return _joined_layout(fn, args)
    elseif fn === Base.only && n == 1 && x isa AbstractArray && _layout_eltype(x) <: Number
        length(x) == 1 || throw(DimensionMismatch("`only` takes an array of one entry, and this one has $(length(x))"))
        return zero(_layout_eltype(x))
    end
    nothing
end

_shorter(a, b) = _extent(a).origin === _extent(b).origin || length(a) <= length(b) && !(a isa _NamedExtent || b isa _NamedExtent) ? a :
    !(a isa _NamedExtent || b isa _NamedExtent) ? b :
    _NamedExtent(min(length(a), length(b)), _axis_calculation(:min, _extent(a).origin, _extent(b).origin))

# `vcat(x, y, ...)` and `hcat(x, y, ...)` of numbers, vectors and matrices.
function _joined_layout(@nospecialize(fn), args::Vector{Any})
    all(a -> a isa Number || a isa AbstractVecOrMat, args) || return _unknown_layout
    R = Base.promote_op(fn, Any[_storage_type(a) for a in args]...)
    R isa DataType && R !== Union{} && R <: Array && ndims(R) in (1, 2) || return _unknown_layout
    one = Base.OneTo(1)
    parts = Any[a isa Number ? (one, one) : a isa AbstractVector ? (axes(a, 1), one) : _matrix_axes(a) for a in args]
    along, across = fn === Base.vcat ? (1, 2) : (2, 1)
    beside = first(parts)[across]
    all(p -> length(p[across]) == length(beside), parts) || throw(DimensionMismatch(
        "`$fn` joins arrays of one $(along == 1 ? "width" : "height"), and these have $(join(unique(length(p[across]) for p in parts), " and "))"))
    joined = foldl((a, b) -> _computed_extent(:+, _extent(a), _extent(b)), Any[p[along] for p in parts])
    joined = joined.origin isa Int ? Base.OneTo(joined.count) : joined
    _array_example(eltype(R), ndims(R) == 1 ? (joined,) : along == 1 ? (joined, beside) : (beside, joined), ())
end

# `sum(x; dims=k)` and the other functions that give one number for the entries along an axis. `nothing` for any other.
function _reduced_layout(@nospecialize(fn), @nospecialize(x), @nospecialize(k))
    fn in (Base.sum, Base.prod, Base.maximum, Base.minimum, Base.all, Base.any) && x isa AbstractArray && !(x isa _Row) &&
        k isa Int && k >= 1 || return nothing
    T = Base.promote_op(fn, Vector{_layout_eltype(x)})
    isconcretetype(T) && T <: Number || return nothing
    _array_example(T, ntuple(i -> i == k ? Base.OneTo(1) : _array_axes(x)[i], ndims(x)), ())
end

# A field of a factor: `cholesky(A).L`, `qr(A).R`, `eigen(A).values`. `nothing` for any other.
function _part_of_factor(@nospecialize(x), key::Symbol)
    if x isa LinearAlgebra.Cholesky && key in (:L, :U)
        return (key === :L ? LinearAlgebra.LowerTriangular : LinearAlgebra.UpperTriangular)(x.factors)
    elseif x isa LinearAlgebra.Eigen && key in (:values, :vectors)
        return getfield(x, key)
    elseif x isa _QRExample && key === :Q
        return _QExample(x.of)
    elseif x isa _QRExample && key === :R
        rows, columns = axes(x.of)
        return _array_example(eltype(typeof(x.of)), (_shorter(rows, columns), columns), ())
    end
    nothing
end
