# A target behind one type, whichever function it is (`bind_julia_oracle`, and
# the calls of a target below). It stands before the workspace, which keeps one.
struct _BoundJuliaOracle
    model::Any
end

# The planner and its dictionaries exist only during preparation. The generated
# driver has ordinary Julia locals, control flow and statically indexed fields.
# `bound` is the one field that changes: the handle of the function that the
# workspace was last handed as itself (`_julia_handle!`).
mutable struct JuliaWorkspace{F,B,K,I,O,A,V}
    const driver::F
    const banks::B
    const kernels::K
    const inputs::I
    const outputs::O
    const oracle_frames::A
    const validate::V
    bound::_BoundJuliaOracle
end

# `map(f, x, ys...)` for an `f` that maps itself over records, as the stores and
# checks of every transition do, unrolled for records of any length and depth.
# Base unrolls a `map` only below 32 elements, and the splat that makes a tuple
# of a named tuple (`values(x)`, `Tuple(x)`) only up to 32. A longer record is
# then read through a `Vector{Any}`, with each field boxed and dispatched on at
# every call. Nested records of one shape are unrolled here down to their leaves:
# a call of this function per level would be recursive, and inference widens the
# types of such calls, which boxes nested records of any length.
_julia_shape(T) = T <: NamedTuple ? fieldnames(T) : fieldcount(T)
function _julia_unrolled(types, values)
    T = first(types)
    all(S -> isconcretetype(S) && S <: Union{Tuple,NamedTuple}, types) &&
        all(S -> _julia_shape(S) == _julia_shape(T), types) || return nothing
    fields = Any[]
    for i in 1:fieldcount(T)
        field = Any[:(getfield($x, $i)) for x in values]
        push!(fields, something(_julia_unrolled(Any[fieldtype(S, i) for S in types], field), Expr(:call, :f, field...)))
    end
    T <: NamedTuple ? :(NamedTuple{$(fieldnames(T))}(($(fields...),))) : Expr(:tuple, fields...)
end
@inline function _julia_map(f::F, x::X, ys::Vararg{Any,M}) where {F,X,M}
    if @generated
        something(_julia_unrolled(Any[x, ys...], Any[:x, (:(getfield(ys, $j)) for j in 1:M)...]), :(map(f, x, ys...)))
    else
        map(f, x, ys...)
    end
end

# The sampler and frame type depend on the numerical ABI. Only the dispatched
# leaf specializes on the user's callable. Returning nothing through that call
# avoids boxing a scalar result on Julia 1.10. `_BoundJuliaOracle`, the handle
# of that call, is defined at the head of the file.
#
# The other handle carries the function's type: Julia compiles the transition
# for it, and the function is called as it is (`specialize_julia_oracle`).
struct _OwnJuliaOracle{F}
    model::F
end
mutable struct _OracleFrame{R,A}
    scratch::A
    args::A
    value::R
    # The kernel that the target takes the place of, and the names of its results, for the words of a refusal.
    kernel::Any
    outputs::Vector{Symbol}
end
_oracle_scratch(x) = x
_oracle_empty_axis(axis::Base.OneTo) = Base.OneTo(0)
_oracle_empty_axis(axis) = first(axis):(first(axis) - 1)
function _oracle_scratch(x::AbstractArray{T}) where T
    # Shape alone drops nonstandard indices. Request empty axes so arrays
    # that support them keep their representation in the prepared signature.
    inds = map(_oracle_empty_axis, axes(x))
    applicable(similar, x, T, inds) ? similar(x, T, inds) : similar(x, map(zero, size(x)))
end
_oracle_scratch(x::Union{NamedTuple,Tuple}) = map(_oracle_scratch, x)
function _oracle_frame(value, gradient_bank, inputs, kernel, outputs)
    # The destination is already workspace-owned. Array inputs need storage
    # only when an actual argument requires a layout conversion.
    scratch = (gradient_bank, map(_oracle_scratch, inputs)...)
    _OracleFrame(scratch, scratch, value, kernel, outputs)
end
# The target's value has the type of its prototype, in every form of the target (number_types.jl).
@inline _oracle_held(frame::_OracleFrame{R}, value) where R = value isa R ? value : _refuse_target(frame, value)
@noinline _refuse_target(frame::_OracleFrame{R}, value) where R = value isa Number && R <: Number ?
    _refuse_result(frame.kernel, frame.outputs, (; way=(1,), held=R, found=typeof(value)), "returned") : value::R
@noinline function _oracle_leaf!(model::F, frame::_OracleFrame{R}) where {F,R}
    frame.value = _oracle_held(frame, model(frame.args...))
    nothing
end
_oracle_arg(scratch, arg) = arg
_oracle_arg(scratch::AbstractArray, arg::AbstractArray) = _julia_argument!(scratch, arg)
_oracle_arg(scratch::Union{NamedTuple,Tuple}, arg::Union{NamedTuple,Tuple}) = _julia_map(_oracle_arg, scratch, arg)

_oracle_reserve(scratch, arg) = scratch
function _oracle_reserve(scratch::AbstractArray, arg::AbstractArray)
    typeof(scratch) === typeof(arg) && return scratch
    axes(scratch) == axes(arg) ? scratch : similar(scratch, axes(arg))
end
_oracle_reserve(scratch::Union{NamedTuple,Tuple}, arg::Union{NamedTuple,Tuple}) = _julia_map(_oracle_reserve, scratch, arg)

_oracle_args!(frame::_OracleFrame{R,A}, args::A) where {R,A} = args
function _oracle_args!(frame::_OracleFrame{R,A}, args) where {R,A}
    scratch = map(_oracle_reserve, frame.scratch, args)::A
    frame.scratch = scratch
    # Field assignment converts by default. Check the full ABI before the
    # model sees the arguments. A scalar does not arrive here in another type
    # than its prototype's, as such a scalar is refused where the method makes
    # it (number_types.jl). No road from a method to this assertion is known;
    # it stays for what is no scalar.
    (first(args), map(_oracle_arg, Base.tail(scratch), Base.tail(args))...)::A
end

@inline _oracle_value!(oracle::F, frame, args...) where F = _oracle_held(frame, oracle(args...))
@inline _oracle_value!(oracle::_OwnJuliaOracle, frame, args...) = _oracle_held(frame, oracle.model(args...))
@inline function _oracle_value!(oracle::_BoundJuliaOracle, frame, args...)
    try
        frame.args = _oracle_args!(frame, args)
        _oracle_leaf!(oracle.model, frame)
        return frame.value
    finally
        frame.args = frame.scratch
    end
end

"""
    bind_julia_oracle(workspace, oracle!)

A handle of one type for every function, for a prepared gradient site.
`transition!` makes one by itself for a function that it is handed, and the
workspace keeps the last. Ask for a handle where several targets are held at
once and handed over in turn: a handle that the caller keeps is taken as it
is, and a change of target then allocates nothing. What `transition!` says of
a function that it is handed holds for the function behind a handle. A
workspace without a gradient call has no use for one and refuses. A handle
bound again is returned as it is. Supply a fresh or recomputed cache on model
changes.
"""
function bind_julia_oracle(ws::JuliaWorkspace, oracle!)
    isempty(ws.oracle_frames) && _refuse_julia_target()
    _BoundJuliaOracle(oracle!)
end
# A handle is bound already: a helper that binds whatever it is handed gets it
# back, after the same check. A handle around a handle would fail at the first
# transition, by the name of this internal type.
function bind_julia_oracle(ws::JuliaWorkspace, bound::_BoundJuliaOracle)
    isempty(ws.oracle_frames) && _refuse_julia_target()
    bound
end
bind_julia_oracle(ws::JuliaWorkspace, own::_OwnJuliaOracle) = bind_julia_oracle(ws, own.model)

"""
    specialize_julia_oracle(oracle!)

A handle that carries the type of `oracle!`. Handed to `transition!`, or to
`prepare_julia(sampler; oracle!)`, in the function's place, it has Julia
compile the transition for that function, as Julia did for every function up
to 0.1.95. Julia can then inline the target into the transition, which saves
the one call that is dispatched at run time for each gradient, and it compiles
the transition again for each new function. The function is called with the
arrays the method has: an array of another type than the prepared one is not
copied.
"""
specialize_julia_oracle(oracle!) = _OwnJuliaOracle(oracle!)
specialize_julia_oracle(own::_OwnJuliaOracle) = own
specialize_julia_oracle(bound::_BoundJuliaOracle) = _OwnJuliaOracle(bound.model)

# The handle a transition runs with, for a function that it is handed as
# itself: the handle of the last call where that call had the same function,
# and otherwise a new one, which the workspace keeps. The store is the only
# place that can allocate, and it does where Julia holds the callable without a
# box (16 bytes for a closure over one value).
@inline function _julia_handle!(ws::JuliaWorkspace, oracle)
    handle = ws.bound
    handle.model === oracle && return handle
    ws.bound = _BoundJuliaOracle(oracle)
end
# A workspace without a gradient call keeps no function. This handle stands for
# the one it was handed until the entry check is through; then `_julia_target`
# refuses it, as it refuses every handle there.
const _NO_JULIA_TARGET = _BoundJuliaOracle(nothing)
@inline _julia_handle!(ws::JuliaWorkspace{F,B,K,I,O,Tuple{}}, oracle) where {F,B,K,I,O} = _NO_JULIA_TARGET

# The refusal of a target by a workspace that calls none, in one place for the
# handle and for `transition!`.
@noinline _refuse_julia_target() = throw(ArgumentError("no reachable gradient call in this workspace"))

# What a transition runs with in the target's place. A workspace without a
# gradient call calls no target: `nothing` is its argument, and anything else
# is refused, since the transition would run the kernels' own bindings and
# return without having called it.
@inline _julia_target(ws::JuliaWorkspace, oracle) = oracle
@inline _julia_target(ws::JuliaWorkspace{F,B,K,I,O,Tuple{}}, ::Nothing) where {F,B,K,I,O} = nothing
_julia_target(ws::JuliaWorkspace{F,B,K,I,O,Tuple{}}, @nospecialize(oracle)) where {F,B,K,I,O} = _refuse_julia_target()

struct _JuliaArray{T,A}
    axes::A
end
struct _JuliaScalar{T} end

struct _JuliaCholesky{A}
    factors::A
    uplo::Char
    info::LinearAlgebra.BlasInt
end
_julia_layout(x::_DenseCholesky) = _JuliaCholesky(_julia_layout(x.factors), x.uplo, x.info)
const _JuliaProduct = Union{Tuple,NamedTuple}
_julia_layout(@nospecialize(x::_JuliaProduct)) = _julia_map_fields(_julia_layout, x)
function _julia_layout(x::AbstractArray{T}) where T
    isbitstype(T) || throw(ArgumentError("Julia array quantities require isbits elements, got $T"))
    _JuliaArray{T,typeof(axes(x))}(axes(x))
end
function _julia_layout(x::T) where T
    isbitstype(T) || throw(ArgumentError("unsupported Julia quantity $T; supply arrays, tuples or isbits values"))
    _JuliaScalar{T}()
end

# An output can have a `Symbol` in a named tuple, where a table of `constants` or a held state gave it. An input has none:
# the build decided by the one of the example, and nothing asks the value of another.
_julia_output_layout(x) = _julia_layout(x)
_julia_output_layout(::Symbol) = _JuliaScalar{Symbol}()
_julia_output_layout(@nospecialize(x::_JuliaProduct)) = _julia_map_fields(_julia_output_layout, x)

function _julia_input_layout(name::Symbol, @nospecialize(x))
    way = _way_to_symbol(x)
    isnothing(way) && return _julia_layout(x)
    value = foldl(getfield, way; init=x)
    place = string(name, (k isa Symbol ? ".$k" : "[$k]" for k in way)...)
    fixed = foldr((k, v) -> "(; $k=$v)", (name, way...); init=repr(value))
    throw(ArgumentError("the input `$place` is the `Symbol` $(repr(value)), and compiled Julia takes none as an input. Give it in " *
        "`constants` when the method is built" * (all(k -> k isa Symbol, way) ? ", as in `constants=$fixed`" : "") *
        ", and leave it out of the inputs"))
end
# The fields that lead to the first `Symbol` in `x`, or `nothing`.
function _way_to_symbol(@nospecialize(x))
    x isa Symbol && return ()
    x isa _JuliaProduct || return nothing
    for i in 1:nfields(x)
        way = _way_to_symbol(getfield(x, i))
        isnothing(way) || return (x isa NamedTuple ? fieldname(typeof(x), i) : i, way...)
    end
    nothing
end

# One kernel called with one list of inputs. Its methods compare the kernel by
# identity, as `==` does for every kernel type.
struct _JuliaKey
    kernel::Any
    inputs::Vector{Symbol}
end
Base.hash(k::_JuliaKey, h::UInt) = hash(k.inputs, hash(objectid(k.kernel), h))
Base.:(==)(a::_JuliaKey, b::_JuliaKey) = a.kernel === b.kernel && a.inputs == b.inputs

# `map(f, x)` over a record, which Julia compiles for each record type. `x`
# itself comes back when `f` changes no field.
function _julia_map_fields(f, @nospecialize(x::Union{Tuple,NamedTuple}))
    n = nfields(x)
    fields = Vector{Any}(undef, n)
    same = true
    for i in 1:n
        field = getfield(x, i)
        fields[i] = f(field)
        same &= fields[i] === field
    end
    same && return x
    x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(Tuple(fields)) : Tuple(fields)
end

function _julia_has_array(@nospecialize(x), types=nothing)
    (x isa AbstractArray || x isa _DenseCholesky) && return isnothing(types) || typeof(x) in types
    x isa _JuliaProduct || return false
    for i in 1:nfields(x)
        _julia_has_array(getfield(x, i), types) && return true
    end
    false
end
_julia_buffer(x::AbstractArray) = similar(x)
_julia_buffer(x::_DenseCholesky) = LinearAlgebra.Cholesky(similar(x.factors), x.uplo, x.info)
# Typed by its record: `_julia_direct_outputs` infers the buffer's type.
_julia_buffer(x::_JuliaProduct) = _julia_map(_julia_buffer, x)
_julia_buffer(x) = nothing

# The bank of an entry input that the method only reads. It converts an
# argument of another array type to the bank's, for the kernels prepared for
# that type, and holds storage only once such an argument arrives.
mutable struct _LazyBank{T,N}
    value::Union{Nothing,Array{T,N}}
    const dims::NTuple{N,Int}
end
_julia_lazy_bank(x::Array{T,N}) where {T,N} = isbitstype(T) ? _LazyBank{T,N}(nothing, size(x)) : _julia_buffer(x)
_julia_lazy_bank(x) = _julia_buffer(x)

# Where a checked value stands: the entry input `name`, the destination of the output `name`, or a result inside the
# driver, which has no name here. A refusal begins with it, so a caller who gives many inputs by keyword reads which
# one was wrong; a value inside a record is refused under the name of the record's input.
struct _JuliaPlace
    name::Symbol
    dest::Bool
end
const _JULIA_RESULT = _JuliaPlace(Symbol(""), false)
_julia_place(p::_JuliaPlace) = p === _JULIA_RESULT ? "a result inside the transition" :
    p.dest ? "the destination of `$(p.name)`" : "`$(p.name)`"
@noinline _julia_refuse(place, words...) = throw(ArgumentError(string(_julia_place(place), ": ", words...)))
@noinline _julia_refuse_axes(place, given, built) = throw(DimensionMismatch(string(_julia_place(place),
    ": an array has the axes $given, and the method is built for the axes $built",
    place === _JULIA_RESULT || place.dest ? "" : "; build a method for each size, or name the input in " *
        "`data` of `prepare_julia` where the method only hands it on")))

function _julia_check(layout::_JuliaArray{T}, value, place) where T
    value isa AbstractArray{T} ||
        _julia_refuse(place, "expected an array with element type ", T, ", got a value of type ", typeof(value))
    axes(value) == layout.axes || _julia_refuse_axes(place, axes(value), layout.axes)
    nothing
end
function _julia_check(::_JuliaScalar{T}, value, place) where T
    if place.dest
        value === nothing || _julia_refuse(place, "use nothing as the destination of a scalar")
    else
        value isa T ||
            _julia_refuse(place, "expected a scalar of type ", T, ", got a value of type ", typeof(value))
    end
    nothing
end
function _julia_check(layout::_JuliaCholesky, value, place)
    value isa _DenseCholesky && value.uplo == layout.uplo && value.info == layout.info ||
        _julia_refuse(place, "expected a Cholesky factorization matching the prototype")
    _julia_check(layout.factors, value.factors, place)
end
_julia_check_fields(layout, value, place) = (_julia_map((l, v) -> _julia_check(l, v, place), layout, value); nothing)
_julia_check(l::NTuple{N,Any}, v::NTuple{N,Any}, place) where N = _julia_check_fields(l, v, place)
_julia_check(l::NamedTuple{K}, v::NamedTuple{K}, place) where K = _julia_check_fields(l, v, place)
_julia_check(::_JuliaProduct, v, place) = _julia_refuse(place, "the tuple or record does not match its prototype")

# An entry input declared data (`prepare_julia(...; data)`) is the same for
# every call of a run, but another dataset of the model gives its arrays other
# lengths. Its layout keeps the element types, the dimensions and the record
# structure of the prototype, not the axes.
struct _JuliaDataArray{T,N,A} end
_julia_data_layout(x::_DenseCholesky) = _JuliaCholesky(_julia_data_layout(x.factors), x.uplo, x.info)
_julia_data_layout(@nospecialize(x::_JuliaProduct)) = _julia_map_fields(_julia_data_layout, x)
# The binding reads the elements as supplied. Unlike ordinary workspace
# arrays, these can hold references, including rows of different lengths.
_julia_data_layout(x::AbstractArray{T,N}) where {T,N} = _JuliaDataArray{T,N,typeof(x)}()
_julia_data_layout(x) = _julia_layout(x)
function _julia_check(::_JuliaDataArray{T,N}, value, place) where {T,N}
    value isa AbstractArray{T,N} || _julia_refuse(place, "expected a data array with element type ", T, " and ", N,
        " dimensions, got a value of type ", typeof(value))
    nothing
end
# A data input by its name, and an example of it without the entries of its arrays: what the refusal of another kind
# of data says (`_data_fault`).
struct _JuliaData{L}
    layout::L
    name::String
    example::Any
end
_julia_data(name::Symbol, @nospecialize(x)) = _JuliaData(_julia_data_layout(x), String(name), _julia_data_example(x))
_julia_data_example(@nospecialize(x)) = x
_julia_data_example(@nospecialize(x::_JuliaProduct)) = _julia_map_fields(_julia_data_example, x)
_julia_data_example(::AbstractArray{T,N}) where {T,N} = Array{T,N}(undef, ntuple(_ -> 0, N))
function _julia_check(data::_JuliaData, value, place)
    try
        _julia_check(data.layout, value, place)
    catch
        fault = _data_fault(data.name, data.example, value)
        isnothing(fault) ? rethrow() : throw(_other_data(fault))
    end
    nothing
end

# The arrays of the declared data inputs, as the driver loaded them. Every
# copy, field read or record of them holds these same arrays, which the
# caller owns and which no call changes, so the driver borrows them where it
# would copy into its own fixed-shape storage (`_julia_store!` with leaves).
@generated function _julia_data_leaves(x::Tuple)
    paths = Any[]
    function walk(T, expr)
        if T <: AbstractArray
            push!(paths, expr)
        elseif T <: _DenseCholesky
            push!(paths, :($expr.factors))
        elseif T <: _JuliaProduct
            foreach(i -> walk(fieldtype(T, i), :(getfield($expr, $i))), 1:fieldcount(T))
        end
    end
    walk(x, :x)
    Expr(:tuple, paths...)
end
# Only a leaf of the value's own type can be the value itself.
@generated function _julia_is_leaf(value, leaves::Tuple)
    checks = [:(leaves[$i] === value) for i in 1:fieldcount(leaves) if fieldtype(leaves, i) === value]
    isempty(checks) ? false : foldr((a, b) -> :($a || $b), checks)
end

# A result leaf that is a data leaf passes with the data's own axes.
_julia_check(layout, value, place, leaves) = _julia_check(layout, value, place)
function _julia_check(layout::_JuliaArray{T}, value::AbstractArray, place, leaves) where T
    value isa AbstractArray{T} && _julia_is_leaf(value, leaves) && return nothing
    _julia_check(layout, value, place)
end
function _julia_check(layout::_JuliaCholesky, value::_DenseCholesky, place, leaves)
    value.uplo == layout.uplo && value.info == layout.info ||
        _julia_refuse(place, "expected a Cholesky factorization matching the prototype")
    _julia_check(layout.factors, value.factors, place, leaves)
end
_julia_check_fields(layout, value, place, leaves) =
    (_julia_map((l, v) -> _julia_check(l, v, place, leaves), layout, value); nothing)
_julia_check(l::NTuple{N,Any}, v::NTuple{N,Any}, place, leaves) where N = _julia_check_fields(l, v, place, leaves)
_julia_check(l::NamedTuple{K}, v::NamedTuple{K}, place, leaves) where K = _julia_check_fields(l, v, place, leaves)

# Return the retained value. Scalars stay in locals, including the scalar
# components of a joint (value, gradient) recipe.
function _julia_store!(::Nothing, value)
    _julia_immutable(typeof(value)) || throw(ArgumentError("Julia scalar result does not match its prototype"))
    value
end
# Whether no line can change a value of the type `T`, so that a name keeps the value itself. A `Symbol` is such a value
# and no `isbits` one. A named tuple has one where a table of `constants` gives it, as `(; mode=:plain, on=true)`.
_julia_keeps(@nospecialize(T)) = isbitstype(T) || T === Symbol ||
    T <: _JuliaProduct && isconcretetype(T) && all(_julia_keeps, fieldtypes(T))
@generated _julia_immutable(::Type{T}) where T = _julia_keeps(T)
@noinline _julia_refuse_result(held, value) = throw(DimensionMismatch("Julia transition result axes: a line gives an array " *
    "of size $(size(value)) to a name that holds one of size $(size(held)). Compiled Julia keeps the size that each name has when " *
    "the method is built. Give the new array a name of its own"))
# In `u = f(x); w .= u` with one number `u` whose type Julia cannot infer, the build takes `u` for an array (`_FilledLayout`).
_julia_store!(::AbstractArray, value::Number) = throw(ArgumentError("a line gave the number $value to a name that the build " *
    "takes for an array, because Julia cannot infer the type of the right side. If the number fills an array, as in `w .= u`, " *
    "write its expression there in the place of the name, or convert it, as in `u = Float64(f(x))`"))
function _julia_store!(buffer::AbstractArray{T}, value::AbstractArray{T}) where T
    axes(buffer) == axes(value) || _julia_refuse_result(buffer, value)
    buffer === value || copyto!(buffer, value)
    buffer
end
function _julia_store!(buffer::_DenseCholesky, value::_DenseCholesky)
    buffer.uplo == value.uplo && buffer.info == value.info ||
        throw(ArgumentError("Julia Cholesky result does not match its prototype"))
    _julia_store!(buffer.factors, value.factors)
    buffer
end

function _julia_copy_vector!(dst::StridedVector{T}, src::StridedVector{T}) where T
    axes(dst) == axes(src) || _julia_refuse_result(dst, src)
    dst === src && return dst
    n = length(src)
    n == 0 && return dst
    if dst isa Vector{T} && src isa Vector{T} && isbitstype(T)
        return unsafe_copyto!(dst, 1, src, 1, n)
    end
    if !isbitstype(T) || Base.mightalias(dst, src)
        return copyto!(dst, src)
    end
    @inbounds @simd for lane in 0:(n - 1)
        dst[firstindex(dst) + lane] = src[firstindex(src) + lane]
    end
    dst
end
_julia_store!(dst::Vector{T}, src::StridedVector{T}) where T = _julia_copy_vector!(dst, src)
_julia_copy_row!(dst, src) = copyto!(dst, src)
_julia_copy_row!(dst::StridedVector{T}, src::StridedVector{T}) where T =
    _julia_copy_vector!(dst, src)

function _julia_gather_last!(dst::Array{T,N}, a::AbstractArray{T,N}, index::AbstractVector{<:Integer}) where {T,N}
    Base.front(axes(dst)) == Base.front(axes(a)) && axes(dst, N) == axes(index, 1) ||
        throw(DimensionMismatch("Julia last-axis gather result axes"))
    ax_last = axes(a, N)
    for k in eachindex(index)
        checkbounds(Bool, ax_last, index[k]) || throw(BoundsError(a, index[k]))
    end
    stride = prod(Base.front(size(dst)))
    stride == 0 && return dst
    a_first = first(ax_last)
    i_first = firstindex(index)
    if a isa Array{T,N} && isbitstype(T)
        @inbounds for k in eachindex(index)
            u = Int(index[k]) - a_first
            d_off = (k - i_first) * stride + 1
            unsafe_copyto!(dst, d_off, a, u * stride + 1, stride)
        end
    else
        @inbounds for (d_k, k) in enumerate(eachindex(index))
            copyto!(selectdim(dst, N, d_k), selectdim(a, N, Int(index[k])))
        end
    end
    dst
end

function _julia_scatter_last!(dst::Array{T,N}, a::AbstractArray{T,N},
        index::AbstractVector{<:Integer}, mask::AbstractVector{Bool}, values::AbstractArray{T,N}) where {T,N}
    axes(dst) == axes(a) && axes(index, 1) == axes(mask, 1) == axes(values, N) &&
        Base.front(axes(values)) == Base.front(axes(a)) ||
        throw(DimensionMismatch("Julia last-axis scatter result axes"))
    ax_last = axes(a, N)
    for k in eachindex(index)
        checkbounds(Bool, ax_last, index[k]) || throw(BoundsError(a, index[k]))
    end
    dst === a || copyto!(dst, a)
    stride = prod(Base.front(size(dst)))
    stride == 0 && return dst
    a_first = first(ax_last)
    v_first = first(axes(values, N))
    if values isa Array{T,N} && isbitstype(T)
        @inbounds for k in eachindex(index, mask)
            if mask[k]
                u = Int(index[k]) - a_first
                v_off = (k - v_first) * stride + 1
                unsafe_copyto!(dst, u * stride + 1, values, v_off, stride)
            end
        end
    else
        @inbounds for (v_k, k) in enumerate(eachindex(index, mask))
            if mask[k]
                copyto!(selectdim(dst, N, Int(index[k])), selectdim(values, N, v_k))
            end
        end
    end
    dst
end

_julia_store!(b::NTuple{N,Any}, v::NTuple{N,Any}) where N = _julia_map(_julia_store!, b, v)
_julia_store!(b::NamedTuple{K}, v::NamedTuple{K}) where K = _julia_map(_julia_store!, b, v)
_julia_store!(::_JuliaProduct, v) = throw(ArgumentError("Julia transition result tuple does not match its prototype"))

# With declared data, an array that is one of its leaves is borrowed, not
# copied into a bank of the exemplar's shape: a copy, field read or record of
# data keeps the current dataset's arrays (`_julia_data_leaves`).
_julia_store!(buffer, value, leaves) = _julia_store!(buffer, value)
function _julia_store!(buffer::AbstractArray{T,N}, value::AbstractArray, leaves) where {T,N}
    value isa AbstractArray{T,N} && _julia_is_leaf(value, leaves) && return value
    axes(buffer) == axes(value) || throw(DimensionMismatch("Julia transition result axes: with declared " *
        "data, only the data arrays themselves, and the copies, fields and records that hold them, may " *
        "have other axes than at preparation; compute an array of the data's shape inside a kernel binding"))
    _julia_store!(buffer, value)
end
function _julia_store!(buffer::_DenseCholesky, value::_DenseCholesky, leaves)
    typeof(value) === typeof(buffer) && _julia_is_leaf(value.factors, leaves) && return value
    _julia_store!(buffer, value)
end
_julia_store_fields!(b, v, leaves) = _julia_map((x, y) -> _julia_store!(x, y, leaves), b, v)
_julia_store!(b::NTuple{N,Any}, v::NTuple{N,Any}, leaves) where N = _julia_store_fields!(b, v, leaves)
_julia_store!(b::NamedTuple{K}, v::NamedTuple{K}, leaves) where K = _julia_store_fields!(b, v, leaves)

# An entry input that no instruction writes is the caller's array for the whole
# call: the driver writes banks and destinations alone, and the entry keeps
# both apart from every input that is read. So a store of that very array
# keeps it, where a copy, a field read or a record of the input would copy it
# into a bank. `inputs` are those arrays as the caller gave them
# (`_julia_data_leaves` of the arguments), so no bank is among them. Unlike a
# data array it is kept only with the axes of the bank: an array of other axes
# is stored as before, and that store refuses it. `leaves` are the declared
# data's, or `()`.
@inline _julia_lent(buffer, value, inputs) = false
@inline _julia_lent(buffer::AbstractArray, value::AbstractArray, inputs) =
    typeof(value) === typeof(buffer) && axes(buffer) == axes(value) && _julia_is_leaf(value, inputs)
@inline _julia_lent(buffer::_DenseCholesky, value::_DenseCholesky, inputs) =
    typeof(value) === typeof(buffer) && buffer.uplo == value.uplo && buffer.info == value.info &&
        _julia_lent(buffer.factors, value.factors, inputs)
_julia_store_rest!(buffer, value, ::Tuple{}) = _julia_store!(buffer, value)
_julia_store_rest!(buffer, value, leaves::Tuple) = _julia_store!(buffer, value, leaves)
_julia_keep!(buffer, value, inputs, leaves) =
    _julia_lent(buffer, value, inputs) ? value : _julia_store_rest!(buffer, value, leaves)
_julia_keep_fields!(b, v, inputs, leaves) = _julia_map((x, y) -> _julia_keep!(x, y, inputs, leaves), b, v)
_julia_keep!(b::NTuple{N,Any}, v::NTuple{N,Any}, inputs, leaves) where N = _julia_keep_fields!(b, v, inputs, leaves)
_julia_keep!(b::NamedTuple{K}, v::NamedTuple{K}, inputs, leaves) where K = _julia_keep_fields!(b, v, inputs, leaves)

# What a kernel is handed that may write its arguments (`_julia_own_code!`).
# An array that the store kept (`_julia_lent`, the store's own question) goes
# into the bank of the name that holds it, as the store filled that bank
# before; the name then holds its bank. Any other value is handed over as it
# is: a scalar, an array of the bank, and an array of declared data, which
# keeps its own axes. `_julia_is_leaf` asks only the arrays of the value's own
# type, so a value of another type costs nothing here.
@inline _julia_own!(buffer, value, inputs) =
    _julia_lent(buffer, value, inputs) ? _julia_store!(buffer, value) : value
_julia_own_fields!(b, v, inputs) = _julia_map((x, y) -> _julia_own!(x, y, inputs), b, v)
_julia_own!(b::NTuple{N,Any}, v::NTuple{N,Any}, inputs) where N = _julia_own_fields!(b, v, inputs)
_julia_own!(b::NamedTuple{K}, v::NamedTuple{K}, inputs) where K = _julia_own_fields!(b, v, inputs)

# RK prepares for exact argument types. A retained view uses the concrete
# array type of its private bank. Normalize a borrowed entry to that same
# representation once, and keep ordinary dense inputs borrowed without a copy.
_julia_argument!(::Nothing, x) = x
_julia_argument!(bank::_DenseCholesky, x::_DenseCholesky) = x
function _julia_argument!(bank::AbstractArray, x::AbstractArray)
    typeof(x) === typeof(bank) ? x : _julia_store!(bank, x)
end
_julia_argument!(bank::_JuliaProduct, x::_JuliaProduct) = _julia_map(_julia_argument!, bank, x)
_julia_argument!(::_LazyBank{T,N}, x::Array{T,N}) where {T,N} = x
function _julia_argument!(bank::_LazyBank{T,N}, x::AbstractArray) where {T,N}
    storage = bank.value
    if storage === nothing
        storage = Array{T,N}(undef, bank.dims)
        bank.value = storage
    end
    _julia_store!(storage, x)
end

# A declared data array of the prototype's type passes unchanged, even when
# similar(prototype) is dense. A kernel inside a kernel can check that exact
# type. Other representations still take the bank's type and their own axes.
_julia_data_argument!(bank, x, layout) = _julia_argument!(bank, x)
function _julia_data_argument!(bank::AbstractArray, x::AbstractArray, ::_JuliaDataArray{T,N,A}) where {T,N,A}
    x isa A && return x
    (typeof(x) === typeof(bank) || axes(x) == axes(bank)) && return _julia_argument!(bank, x)
    if bank isa Vector && x isa AbstractVector && !Base.has_offset_axes(x)
        resize!(bank, length(x))
        return copyto!(bank, x)
    end
    copyto!(similar(bank, axes(x)), x)
end
_julia_data_argument!(bank::_JuliaProduct, x::_JuliaProduct, layout) =
    _julia_map(_julia_data_argument!, bank, x, layout)

# Keep authored names in the executable driver. Internal fields, Julia keywords
# and collisions with the driver's own bindings receive stable local names. A
# generated name drops its `gensym` number, which counts every `gensym` of the
# process: a driver that spelled it had its own type at each preparation of one
# method, and Julia compiled the whole driver again.
function _julia_identifier(name::Symbol)
    name = _local_name(name)
    text = Base.isidentifier(name) ? String(name) : ReactiveKernels._stable_generated_name(name)
    text = replace(text, r"[^\p{L}\p{N}_]+" => "_")
    text = strip(text, '_')
    isempty(text) && return :value
    Base.isidentifier(text) && !Base.isoperator(Symbol(text)) ? Symbol(text) : Symbol(:value_,text)
end
function _julia_fresh!(used,name)
    candidate = name
    index = 1
    while candidate in used
        index += 1
        candidate = Symbol(name,"_",index)
    end
    push!(used,candidate)
    candidate
end

mutable struct _JuliaPlan
    graph::MethodGraph
    prototypes::Dict{Symbol,Any}
    gradient::Union{Nothing,Symbol}
    # Each bank's (name, spare) key, by index. Storage is chosen once the
    # driver is complete (`_julia_bank_storage`), from how the driver uses it.
    banks::Vector{Tuple{Symbol,Bool}}
    kernels::Vector{Any}
    # The table index of each call's kernel, and of each gradient site's frame.
    preparations::Dict{_JuliaKey,Int}
    locals::Dict{Symbol,Int}
    kernel_inputs::Set{Symbol}
    oracle_frames::Vector{Any}
    fields::Dict{Symbol,Symbol}
    used::Set{Symbol}
    buffers::Dict{Tuple{Symbol,Bool},Symbol}
    kernel_names::Vector{Symbol}
    prepared::Dict{_JuliaKey,Any}
    # ReactiveKernels' writer of each call that was asked for one, or nothing (`_julia_writer!`).
    writers::Dict{_JuliaKey,Any}
    iteration::Symbol
    repeat_bound::Symbol
    # The local holding the declared data's leaves, or nothing without data.
    data_leaves::Union{Symbol,Nothing}
    # Non-dense array types a declared input can lend, and their dense counterparts.
    data_types::Set{DataType}
    # The local holding the arrays of the entry inputs that no instruction
    # writes (`_julia_keep!`), or nothing where the method has none.
    input_leaves::Union{Symbol,Nothing}
    # Banks the driver writes; any other bank only converts an entry argument.
    written::Set{Symbol}
    # The program's value flows, its entry inputs, the names a write may have
    # reached at the instruction being emitted, and the entry inputs some
    # instruction updates in their bank while still reading the argument.
    flows::IdDict{ResolvedInstruction,_ValueFlow}
    entry::Set{Symbol}
    stored::Set{Symbol}
    unstaged::Set{Symbol}
end

function _JuliaPlan(graph, prototypes, gradient)
    used = Set((:ws,:out,:oracle,:args,:results,:nothing,:missing,Symbol("true"),Symbol("false"),
                :length,:throw,:Val,:iszero,:first,:typeof,:Base,:LinearAlgebra,:_julia_argument!,
                :_julia_store!,:_oracle_value!,:_repeat_count,:_julia_results!,:_julia_outputs!,
                :_julia_data_argument!,:_julia_data_leaves,:_julia_keep!,:_julia_own!,:_results_by_place,:_julia_apart))
    names = Dict{Symbol,Symbol}()
    # Original Julia identifiers win over compiler-generated names.
    for q in sort(graph.quantities;by=q -> _julia_identifier(q.name) != q.name)
        names[q.name] = _julia_fresh!(used,_julia_identifier(q.name))
    end
    _JuliaPlan(graph,prototypes,gradient,Tuple{Symbol,Bool}[],Any[],Dict(),Dict(),Set{Symbol}(),Any[],
               names,used,Dict(),Symbol[],Dict(),Dict(),_julia_fresh!(used,:iteration),_julia_fresh!(used,:count),nothing,
               Set{DataType}(),nothing,Set{Symbol}(),IdDict{ResolvedInstruction,_ValueFlow}(),
               Set{Symbol}(),Set{Symbol}(),Set{Symbol}())
end

_julia_value(p,name) = p.fields[name]

# A store into a bank, which with declared data borrows the data's own arrays,
# and keeps the array of an entry input that no instruction writes. `lent` is
# the name of those inputs' arrays, or `nothing` where the value cannot be one
# of them and the store asks none (`_julia_publish`). Of the stores that ask
# here, the finished driver keeps the question only where the value may be one
# of those arrays (julia_lent.jl).
_julia_data_expr(p) = isnothing(p.data_leaves) ? Expr(:tuple) : p.data_leaves
function _julia_store_expr(p, slot, value, lent=p.input_leaves)
    isnothing(lent) || return :(_julia_keep!($slot, $value, $lent, $(_julia_data_expr(p))))
    isnothing(p.data_leaves) ? :(_julia_store!($slot, $value)) : :(_julia_store!($slot, $value, $(p.data_leaves)))
end

_julia_bank_name(p, name, spare) = Symbol(p.fields[name], spare ? "_spare" : "_buffer")
function _julia_bank!(p, name, spare; write=true)
    slot = get!(p.buffers,(name,spare)) do
        localname = _julia_fresh!(p.used,_julia_bank_name(p,name,spare))
        push!(p.banks,(name,spare))
        p.locals[localname] = length(p.banks)
        localname
    end
    write && push!(p.written, slot)
    slot
end

include("julia_math.jl")

# A kernel prepared for exact argument types reads an ordinary entry input
# in its bank's representation. Declared data can also lend their own arrays.
function _julia_example!(p, name::Symbol)
    _julia_has_array(p.prototypes[name]) || return nothing
    push!(p.kernel_inputs, name)
    _julia_bank!(p, name, false; write=false)
    nothing
end

# An entry argument a kernel reads converted, in a bank of its own: the name's
# bank takes an update that still reads the argument (`p.unstaged`).
function _julia_entry_bank!(p, name::Symbol)
    entry = Symbol(name, "#entry")
    p.prototypes[entry] = p.prototypes[name]
    p.fields[entry] = _julia_fresh!(p.used, Symbol(p.fields[name], :_entry))
    _julia_bank!(p, entry, false; write=false)
end

# A name's private bank never escapes as another name's value. This lets a
# write reuse the bank unless the instruction also reads that name's value from
# it. In that case stage in its spare and rotate after all old RHS values have
# been read. An entry input that no write can have reached is still the
# caller's argument, which the entry checks keep apart from every bank and
# destination: the bank takes its update directly.
function _julia_writes!(p, outputs::Vector{Symbol}, inputs::Vector{Symbol})
    slots = Union{Symbol,Nothing}[]
    rotations = Expr[]
    reads = length(outputs) == 1 ? inputs : Set(inputs)
    for name in outputs
        if !_julia_has_array(p.prototypes[name])
            push!(slots, nothing)
            continue
        end
        bank = _julia_bank!(p, name, false)
        self = name in reads
        if self && name in p.entry && !(name in p.stored)
            push!(p.unstaged, name)
            push!(slots, bank)
        elseif self
            spare = _julia_bank!(p, name, true)
            push!(slots, spare)
            push!(rotations, :(($bank, $spare) = ($spare, $bank)))
        else
            push!(slots, bank)
        end
    end
    slots, rotations
end

@inline function _julia_results!(buffers::NTuple{N,Any}, values) where N
    values isa Tuple && length(values) == N || throw(DimensionMismatch("Julia transition result arity"))
    _julia_map(_julia_store!, buffers, values)
end
@inline function _julia_results!(buffers::NTuple{N,Any}, values, leaves) where N
    values isa Tuple && length(values) == N || throw(DimensionMismatch("Julia transition result arity"))
    _julia_store_fields!(buffers, values, leaves)
end
@inline function _julia_results!(buffers::NTuple{N,Any}, values, inputs, leaves) where N
    values isa Tuple && length(values) == N || throw(DimensionMismatch("Julia transition result arity"))
    _julia_keep_fields!(buffers, values, inputs, leaves)
end

# `filled`: the array of the result is the slot itself, which the call has
# written. A slot is a bank of the workspace or a destination, and neither is
# the array of an input, so such a store asks no input for it.
function _julia_publish(p, outputs::Vector{Symbol}, @nospecialize(result), slots, rotations; filled::Bool=false)
    allunique(outputs) || throw(ArgumentError("duplicate Julia publication"))
    fields = Symbol[_julia_value(p,name) for name in outputs]
    lent = filled ? nothing : p.input_leaves
    write = if length(outputs) == 1
        :($(only(fields)) = $(_julia_store_expr(p, only(slots), result, lent)))
    elseif !isnothing(lent)
        :($(Expr(:tuple,fields...)) =
            _julia_results!(($(slots...),),$result,$lent,$(_julia_data_expr(p))))
    elseif isnothing(p.data_leaves)
        :($(Expr(:tuple,fields...)) = _julia_results!(($(slots...),),$result))
    else
        :($(Expr(:tuple,fields...)) = _julia_results!(($(slots...),),$result,$(p.data_leaves)))
    end
    Expr(:block,write,rotations...)
end

function _julia_publish_code!(p, x::ResolvedPublish)
    length(x.destinations) == length(x.sources) || throw(DimensionMismatch("parallel publication"))
    if length(x.sources) == 1
        source = first(x.sources)::Symbol
        dest = first(x.destinations)::Symbol
        value = _julia_value(p,source)
        target = _julia_value(p,dest)
        dest === source && return :(nothing)
        # Scalar/immutable copies need no storage.
        if !_julia_has_array(p.prototypes[dest])
            !_julia_has_array(p.prototypes[source]) && return :($target = $value)
            return :($target = _julia_store!(nothing,$value))
        end
        return :($target = $(_julia_store_expr(p, _julia_bank!(p,dest,false), value)))
    end
    destinations, sources = _julia_names(x.destinations), _julia_names(x.sources)
    slots, rotations = _julia_writes!(p,destinations,sources)
    values = Any[]
    for (source,slot) in zip(sources,slots)
        value = _julia_value(p,source)
        push!(values, isnothing(slot) && !_julia_has_array(p.prototypes[source]) ? value : _julia_store_expr(p, slot, value))
    end
    lhs = Expr(:tuple,(_julia_value(p,n) for n in destinations)...)
    Expr(:block,:($lhs = $(Expr(:tuple,values...))),rotations...)
end

# MutatingFunctions' generic cached \ factors its left operand with LU.
# A Cholesky operand is already factored. Preserve both caller inputs.
function _cholesky_solve!(dest, factor, rhs)
    copyto!(dest, rhs)
    LinearAlgebra.ldiv!(factor, dest)
end
function _julia_binding(p, @nospecialize(k::PureKernel), inputs)
    length(inputs) == 2 && p.prototypes[first(inputs)] isa _DenseCholesky || return nothing
    types = (typeof(p.prototypes[inputs[1]]), typeof(p.prototypes[inputs[2]]))
    _factor_operation(k, types) === :solve ? NativeBinding((\); into! = _cholesky_solve!) : nothing
end
_julia_binding(p, @nospecialize(k), inputs) = _julia_binding(k)
_julia_binding(@nospecialize(k::BlackBoxKernel)) = getfield(k, :native)
_julia_binding(k::_ReadSlice) = NativeBinding(k)
_julia_binding(k::_ReplaceSlice) = NativeBinding(k; into! = (dst, a, i, rhs) -> _replace_slice!(k, dst, a, i, rhs, _julia_copy_row!), reuse_first=true)

# The type of the dense array that takes the entries of `x`, read by the signature.
# A call of `eltype` at an unknown type would cost the caller its compiled code
# as soon as a package adds a method to `eltype` (test/image_invalidation.jl).
_julia_dense_type(::AbstractArray{T,N}) where {T,N} = Array{T,N}
function _julia_data_types!(types, @nospecialize(x))
    if x isa AbstractArray && !(x isa Array)
        push!(types, typeof(x), _julia_dense_type(x)::DataType)
    elseif x isa _JuliaProduct
        for i in 1:nfields(x)
            _julia_data_types!(types, getfield(x, i))
        end
    end
end

_julia_dense_example(x::AbstractArray{T,N}) where {T,N} = Array{T,N}(undef, size(x))
function _julia_prepare_example(@nospecialize(x), data_types=nothing)
    if x isa AbstractArray
        x isa Array && return x
        !isnothing(data_types) && typeof(x) in data_types && return x
        return _julia_dense_example(x)
    end
    x isa _JuliaProduct ? _julia_map_fields(v -> _julia_prepare_example(v, data_types), x) : x
end

# What `prepare_nonallocating` starts from: a plan, which has one type for all
# kernels, made from the kernel's specification. The plan inside the prepared
# kernel does not serve. That one was prepared without types, so ReactiveKernels
# has put a copy before each argument that a call might write into, and with
# the types known here most of these copies are not needed. A bound template's
# kernel goes whole: it shares its program with other bindings.
_julia_unshared(@nospecialize(prepared)) =
    prepared isa ReactiveKernels.PreparedKernel && isnothing(getfield(prepared, :rebinding))
function _julia_source_plan(@nospecialize(kernel::PureKernel))
    prepared = getfield(kernel, :prepared)
    _julia_unshared(prepared) || return prepared
    flat = _flat_boundary(getfield(kernel, :spec), getfield(kernel, :have), getfield(kernel, :want))
    isnothing(flat) ? getfield(prepared, :plan)::ReactiveKernels.Plan : _flat_plan(getfield(kernel, :spec), flat)
end

# RK fixes the argument types of a nonallocating call. A record can carry
# borrowed data, dense banks, or a mixture (for example after a branch).
# Prepare the prototype and bank signatures once. For other combinations use
# the kernel's ordinary prepared call, which specializes on its arguments.
struct _JuliaDataKernel{A,F,G}
    exact::F
    other::G
end
_JuliaDataKernel(args, f, g) = _JuliaDataKernel{typeof(Tuple(args)),typeof(f),typeof(g)}(f, g)
@inline (k::_JuliaDataKernel{A})(args...) where A = args isa A ? k.exact(args...) : k.other(args...)

function _julia_prepare_kernel(p, @nospecialize(kernel), inputs)
    ordinary = getfield(kernel, :prepared)
    plan = _julia_source_plan(kernel)
    borrowed = Any[_julia_prepare_example(p.prototypes[n], p.data_types) for n in inputs]
    isempty(p.data_types) && return ReactiveKernels.prepare_nonallocating(plan, borrowed...)
    examples = Any[_julia_prepare_example(x) for x in borrowed]
    dense = ReactiveKernels.prepare_nonallocating(plan, examples...)
    # A store can borrow a data leaf only at its element type and rank.
    any(x -> _julia_has_array(x, p.data_types), examples) || return dense
    bank = _JuliaDataKernel(examples, dense, ordinary)
    typeof(Tuple(borrowed)) === typeof(Tuple(examples)) && return bank
    _JuliaDataKernel(borrowed, ReactiveKernels.prepare_nonallocating(plan, borrowed...), bank)
end

# ReactiveKernels' writer for a kernel that the driver passes on, or nothing.
# A passed-on kernel fills an array of its own, which the store copies into the
# result's slot. A writer (`prepare_into`) fills the slot itself. It is taken
# only where ReactiveKernels answers that it does so in one pass, without an
# array of its own (`writes_directly`, which runs nothing): several linked
# elementwise lines, or one. Any other writer copies too, or allocates.
#
# The answer holds for a destination apart from every input, of the result's
# element type and axes, and for inputs of the prepared types:
#   * The slot is apart from the inputs, as for a binding with `into!`: the
#     spare bank where the call reads the name that it writes (`_julia_writes!`).
#   * A slot of another element type would be converted, where the store refuses
#     it, so such a call keeps its store. Other axes the writer refuses, before
#     it writes.
#   * A kernel that is handed declared data in more than one array type is
#     prepared for each (`_JuliaDataKernel`) and has no writer.
# Only numbers and arrays of numbers are asked about: a kernel that reads a
# record has no such writer, and asking takes time. The question goes to the
# ordinary prepared kernel, which the method holds already, and not to its plan,
# which `prepare_into` would prepare once more. The answer is the same: the
# types of the examples change only how that preparation writes plates, scans
# and branches, and a kernel with one of these has no such writer. A bound
# template's kernel is not asked (`_julia_unshared`): its writer would be a
# program for this one binding, compiled again for the next data.
_julia_numbers(@nospecialize(x)) = x isa Number || x isa AbstractArray{<:Number}
function _julia_writer!(p, @nospecialize(kernel), @nospecialize(prepared), output::Symbol, inputs::Vector{Symbol})
    result = p.prototypes[output]
    result isa Array && _julia_numbers(result) && !(prepared isa _JuliaDataKernel) &&
        all(n -> _julia_numbers(p.prototypes[n]), inputs) || return nothing
    examples = Any[_julia_prepare_example(p.prototypes[n]) for n in inputs]
    key = _JuliaKey(kernel, inputs)
    if !haskey(p.writers, key)
        ordinary = getfield(kernel, :prepared)
        write! = _julia_unshared(ordinary) ? ReactiveKernels.prepare_into(ordinary, examples...) : nothing
        p.writers[key] = !isnothing(write!) && ReactiveKernels.writes_directly(write!) ? write! : nothing
    end
    write! = p.writers[key]
    isnothing(write!) && return nothing
    Base.promote_op(prepared, Any[typeof(x) for x in examples]...) === typeof(result) ? write! : nothing
end

function _julia_call!(p, @nospecialize(kernel), outputs::Vector{Symbol}, inputs::Vector{Symbol})
    binding = _julia_binding(p, kernel, inputs)
    into! = isnothing(binding) ? nothing : getfield(binding, :into!)
    into = !isnothing(into!)
    args = Symbol[_julia_value(p, n) for n in inputs]
    name = kernel isa BlackBoxKernel ? getfield(kernel, :name)::Symbol : nothing
    gradient = !isnothing(name) && name === p.gradient
    # The one array an into! call fills, if the call has a single array result.
    single = length(outputs) == 1 && p.prototypes[outputs[1]] isa AbstractArray
    # An explicitly alias-safe into! can update its own bank. Other quantities
    # (even a view returned by a binding) have already retained separate values.
    reuse = !gradient && !isnothing(binding) && getfield(binding, :reuse_first)::Bool && !isempty(inputs)
    reuse && !single && throw(ArgumentError("reuse_first requires a single array result"))
    key = _JuliaKey(kernel, inputs)
    # The model is whatever the caller gives the call, so nothing answers for it.
    vouched = !gradient && _julia_vouched(kernel, binding)
    prepared = nothing
    if kernel isa PureKernel && isnothing(binding)
        # A masked scatter can fill its first argument's bank. Match the
        # specification here, before preparation rewrites the helper call.
        if length(inputs) == 4 && single && _julia_scatters_last(kernel, p.prototypes[only(outputs)]) &&
                applicable(_julia_scatter_last!, p.prototypes[only(outputs)], (p.prototypes[n] for n in inputs)...)
            slots, rotations = _julia_writes!(p, outputs, inputs[2:end])
            field = _julia_value(p, only(outputs))
            call = Expr(:call, :_julia_scatter_last!, only(slots), args...)
            return Expr(:block, :($field = $call), rotations...)
        end
        prepared = get(p.prepared, key, nothing)
        if isnothing(prepared)
            prepared = _julia_prepare_kernel(p, kernel, inputs)
            p.prepared[key] = prepared
        end
    end
    if !isnothing(prepared) && length(outputs) == 1
        math = _julia_math(p,prepared,inputs,outputs[1],vouched)
        isnothing(math) || return math
    end
    writer = nothing
    if !isnothing(prepared)
        _emitter_fallback!(:julia_math, isempty(outputs) ? :effect : first(outputs))
        foreach(n -> _julia_example!(p, n), inputs)
        single && (writer = _julia_writer!(p, kernel, prepared, only(outputs), inputs))
    end
    if !isnothing(writer)
        # One pass of arithmetic writes no argument, as `_julia_math` says of its own.
        into = vouched = true
        key = _JuliaKey(writer, inputs)
    end
    own = vouched ? nothing : _julia_own_code!(p, inputs)
    slots, rotations = _julia_writes!(p, outputs, reuse ? inputs[2:end] : inputs)
    if gradient
        # One tuple-valued recipe or a transition publishing its two components.
        pair = length(outputs) == 1
        proto = pair ? p.prototypes[outputs[1]] : Tuple(Any[p.prototypes[n] for n in outputs])
        proto isa Tuple && length(proto) == 2 && proto[1] isa Real && proto[2] isa AbstractArray ||
            throw(ArgumentError("gradient binding must produce (value, gradient array)"))
        g = pair ? :($(only(slots))[2]) : slots[2]
        site = _JuliaKey((:oracle_frame, outputs...), inputs)
        frame = get(p.preparations, site, 0)
        if iszero(frame)
            # The model writes the gradient bank itself, so the frame keeps
            # only an empty array of the bank's type for its call signature.
            gradient_bank = _oracle_scratch(_julia_buffer(proto[2]))
            examples = Tuple(Any[p.prototypes[n] for n in inputs])
            push!(p.oracle_frames, _oracle_frame(proto[1], gradient_bank, examples, kernel, outputs))
            frame = p.preparations[site] = length(p.oracle_frames)
        end
        call = :(_oracle_value!(oracle, ws.oracle_frames[$frame], $g, $(args...)))
        scalar = :($call::$(typeof(proto[1])))
        result = :(($scalar, $g))
    else
        index = get(p.preparations, key, 0)
        if iszero(index)
            f = if !isnothing(writer)
                writer
            elseif !isnothing(prepared)
                prepared
            elseif into! isa _PrepareInto
                into!.factory((p.prototypes[n] for n in inputs)...)
            else
                into ? into! : getfield(binding, :callable)
            end
            f = _julia_held(p, kernel, f, outputs, inputs, into ? slots : nothing)
            stem = something(name, Symbol("compute_",join((_julia_value(p,n) for n in outputs),"_")))
            push!(p.kernel_names,_julia_fresh!(Set(p.kernel_names),_julia_identifier(stem)))
            push!(p.kernels, f)
            index = p.preparations[key] = length(p.kernels)
        end
        f = :(ws.kernels.$(p.kernel_names[index]))
        if into && single
            dest = only(slots)
            result = :(begin
                $f($dest, $(args...))
                $dest
            end)
        else
            dest = length(outputs) == 1 ? only(slots) : Expr(:tuple, slots...)
            call = into ? :($f($dest, $(args...))) : :($f($(args...)))
            result = length(outputs) > 1 && _takes_apart(kernel) ? :(_results_by_place($call)) : call
        end
    end
    # The oracle writes the gradient into its slot, and an `into!` call or a
    # writer with one array result writes that slot: the array of the result is
    # the slot itself.
    code = _julia_publish(p, outputs, result, slots, rotations; filled=gradient || (into && single))
    isnothing(own) ? code : Expr(:block, own, code)
end

# Whether this package answers for a kernel: no function that a call of it
# runs writes an argument. That holds for the storage kernels, which write
# their destination alone, for the Cholesky solve that the driver puts in the
# place of a pure kernel (`_julia_binding`), and for the kernels and functions
# on the package's list (`_reads_only`, bindings.jl). Arithmetic that the
# driver writes out itself (`_julia_math`) needs no answer: it hands a
# function of the kernel's text numbers alone, and of an array it reads the
# `length` and an entry at a place written in integers. Nor does a kernel whose
# result ReactiveKernels writes in one pass (`_julia_writer!`). For anything else
# the package does not answer: a `BlackBoxKernel` of the caller's, a
# `MappedKernel`, a `PureKernel` of another text. The last runs as
# ReactiveKernels' kernel, or as a call of the one function it names where
# ReactiveKernels put no copy before that call. Either way an input is safe from
# a function that ReactiveKernels has read, and the kernel may call one that it
# has not (`_READS_ONLY`, bindings.jl). A binding made by `prepare_into` is
# among them: the list holds no such function.
Base.@nospecializeinfer function _julia_vouched(@nospecialize(kernel), @nospecialize(binding))
    kernel isa _IndexedStorage && return true
    kernel isa PureKernel && return !isnothing(binding) || _reads_only(getfield(kernel, :spec))
    kernel isa BlackBoxKernel || return false
    into! = getfield(binding, :into!)
    _reads_only(getfield(binding, :callable)) && (isnothing(into!) || _reads_only(into!))
end

# The statements before a call for which the package does not answer. A store
# keeps the array of an input that no instruction writes (`_julia_keep!`), so
# a name that a write has reached can hold the caller's own array. Such a
# call is given every name of that kind in the name's own bank, which is
# filled here if the name holds an input's array: the copy that the store made
# before, made at the first call that could write it. A name that no write has
# reached is an entry input as the caller gave it, and is handed over as it
# always was. The finished driver keeps this only for a name that may hold an
# input's array where the call stands (julia_lent.jl).
function _julia_own_code!(p, inputs::Vector{Symbol})
    isnothing(p.input_leaves) && return nothing
    code = Expr[]
    for name in unique(inputs)
        name in p.stored && _julia_has_array(p.prototypes[name]) || continue
        value = _julia_value(p, name)
        push!(code, :($value = _julia_own!($(_julia_bank!(p, name, false)), $value, $(p.input_leaves))))
    end
    isempty(code) ? nothing : Expr(:block, code...)
end

# The code of one instruction. Afterwards its writes may hold their values in
# their banks (`p.stored`), for the instructions emitted after it.
function _julia_code!(p, x::ResolvedInstruction)
    code = _julia_leaf_code!(p, x)
    union!(p.stored, p.flows[x].writes)
    code
end
function _julia_leaf_code!(p, x::_ResolvedCalling)
    call = _resolved_call(p.graph, x)
    _julia_call!(p, call.kernel, _julia_names(call.outputs), _julia_names(call.inputs))
end
_julia_leaf_code!(p, x::ResolvedPublish) = _julia_publish_code!(p, x)
_julia_leaf_code!(p, x::ResolvedConst) = :($(_julia_value(p, x.destination)) = $(x.value))
_julia_leaf_code!(p, ::ResolvedPlaceholder) = nothing
_julia_code!(p, x::ResolvedSequence) = Expr(:block, (_julia_code!(p, i) for i in x.instructions)...)
# One arm's code, emitted from the writes that reach the arm's start; returns
# the code and the writes that may have reached its end.
function _julia_arm!(p, x, before::Set{Symbol})
    p.stored = copy(before)
    code = _julia_code!(p, x)
    code, p.stored
end
function _julia_code!(p, x::ResolvedIf)
    before = p.stored
    yes, after_yes = _julia_arm!(p, x.yes, before)
    no, after_no = _julia_arm!(p, x.no, before)
    p.stored = union(after_yes, after_no)
    Expr(:if, _julia_value(p, x.condition), yes, no)
end
function _julia_index(p, name, value)
    isnothing(name) ? nothing : :($(_julia_value(p, name)) = $value)
end
# A loop body also runs after its own writes (the back edge).
function _julia_code!(p, x::ResolvedRepeat)
    iteration = p.iteration
    union!(p.stored, p.flows[x].writes)
    body = _julia_code!(p, x.body)
    quote
        for $iteration in 1:_repeat_count($(_julia_value(p, x.count)))
            $(_julia_index(p, x.index, iteration))
            $body
        end
    end
end
function _julia_code!(p, x::ResolvedPeelRepeat)
    count,iteration = p.repeat_bound,p.iteration
    before = p.stored
    empty, after_empty = _julia_arm!(p, x.empty, before)
    # A first round that is the code of the later ones is a round of the loop.
    # Every local is declared ahead of the body, so what a round defines is
    # there for `finish`.
    opening, from = if _rounds_alike(x)
        p.stored = copy(before)
        nothing, 1
    else
        first_code, _ = _julia_arm!(p, x.first, before)
        Expr(:block, _julia_index(p, x.index, :(first(1:$count))), first_code), 2
    end
    union!(p.stored, p.flows[x.body].writes)
    body = _julia_code!(p, x.body)
    finish = _julia_code!(p, x.finish)
    p.stored = union(p.stored, after_empty)
    quote
        let $count = _repeat_count($(_julia_value(p, x.count)))
            if iszero($count)
                $empty
            else
                $opening
                for $iteration in $from:$count
                    $(_julia_index(p, x.index, iteration))
                    $body
                end
                $finish
            end
        end
    end
end
function _julia_code!(p, x::ResolvedWhile)
    union!(p.stored, p.flows[x].writes)
    test = _julia_code!(p, x.test)
    body = _julia_code!(p, x.body)
    quote
        while true
            $test
            $(_julia_value(p, x.condition)) || break
            $body
        end
    end
end

# Enumerate array leaves at preparation time. Only actual array pairs appear
# in the entry overlap checks; tuples may hold mixtures of arrays and scalars.
function _julia_array_refs!(refs, @nospecialize(value), expr)
    if value isa AbstractArray
        push!(refs, expr)
    elseif value isa _DenseCholesky
        push!(refs, :($expr.factors))
    elseif value isa _JuliaProduct
        for i in 1:nfields(value)
            _julia_array_refs!(refs, getfield(value, i), :($expr[$i]))
        end
    end
    refs
end

@generated function _julia_outputs!(layouts::NTuple{N,Any}, destinations, values) where N
    checks = [:(_julia_check(layouts[$i],values[$i],_JULIA_RESULT)) for i in 1:N]
    results = [:(_julia_store!(destinations[$i],values[$i])) for i in 1:N]
    Expr(:block,checks...,Expr(:tuple,results...))
end
# With declared data, a result that holds a data array returns that array.
@generated function _julia_outputs!(layouts::NTuple{N,Any}, destinations, values, leaves) where N
    checks = [:(_julia_check(layouts[$i],values[$i],_JULIA_RESULT,leaves)) for i in 1:N]
    results = [:(_julia_store!(destinations[$i],values[$i],leaves)) for i in 1:N]
    Expr(:block,checks...,Expr(:tuple,results...))
end

_julia_alias_error() = throw(ArgumentError("Julia transition destinations must be disjoint from inputs and one another"))

# A declared data array can itself contain arrays, possibly inside records.
# Visit those at run time, without specializing the driver on the row count.
# Dense rows share the destination lookup. A view needs its own mightalias.
_julia_check_source(seen, destinations, x) = nothing
_julia_check_source(seen, destinations, x::_DenseCholesky) =
    _julia_check_source(seen, destinations, x.factors)
function _julia_check_source(seen, destinations, x::_JuliaProduct)
    _julia_map(v -> _julia_check_source(seen, destinations, v), x)
    nothing
end
function _julia_check_source(seen, destinations, a::AbstractArray{T}) where T
    if seen !== nothing && a isa Array
        Base.mightalias(a, a) && only(Base.dataids(a)) in seen && _julia_alias_error()
    else
        _julia_map(destinations) do dest
            Base.mightalias(dest, a) && _julia_alias_error()
            nothing
        end
    end
    if !isbitstype(T)
        for item in a
            _julia_check_source(seen, destinations, item)
        end
    end
    nothing
end

# For Array, mightalias compares a single storage id. Test each destination
# once against the other destinations, then probe that set for each input.
# Asking about the array itself preserves Base's treatment of empty arrays
# (which changed in Julia 1.11). Reuse the set, never the caller's arrays.
function _julia_disjoint!(seen, destinations::Tuple{Vararg{Array}}, inputs::Tuple)
    empty!(seen)
    _julia_map(destinations) do a
        if Base.mightalias(a, a)
            id = only(Base.dataids(a))
            id in seen && _julia_alias_error()
            push!(seen, id)
        end
        nothing
    end
    _julia_map(a -> _julia_check_source(seen, destinations, a), inputs)
    nothing
end

# Views and custom arrays can specialize mightalias. Keep their exact
# pairwise test, sharing the walk over the tuple across destinations.
@generated function _julia_check_before(dest, arrays::Tuple, stop)
    checks = [:($i < stop && _julia_check_source(nothing, (dest,), arrays[$i]))
              for i in 1:fieldcount(arrays)]
    Expr(:block, checks..., nothing)
end
@generated function _julia_disjoint!(seen, destinations::Tuple, inputs::Tuple)
    checks = [quote
        _julia_check_before(destinations[$i], inputs, $(fieldcount(inputs)+1))
        _julia_check_before(destinations[$i], destinations, $i)
    end for i in 1:fieldcount(destinations)]
    Expr(:block, checks..., nothing)
end

# Flatten straight-line regions, preserving the scopes of loops and branches.
function _julia_compact(x)
    x isa Expr || return x
    x.head === :quote && return x
    args = Any[]
    for arg in x.args
        arg isa LineNumberNode && continue
        child = _julia_compact(arg)
        if x.head === :block && Meta.isexpr(child,:block)
            append!(args,child.args)
        elseif x.head !== :block || !(child in (nothing,:nothing))
            push!(args,child)
        end
    end
    if x.head === :if && length(args)==3 && Meta.isexpr(args[3],:block,0)
        pop!(args)
    end
    Expr(x.head,args...)
end

function _julia_assigned!(seen, nested, x, inner=false)
    x isa Expr || return
    if x.head === :(=)
        lhs = first(x.args)
        names = Meta.isexpr(lhs,:tuple) ? lhs.args : (lhs,)
        union!(inner ? nested : seen,(n for n in names if n isa Symbol))
    end
    scope = inner || x.head in (:while,:for,:let)
    foreach(a -> _julia_assigned!(seen,nested,a,scope),x.args)
end

# With example destinations, each array output whose destination has its
# bank's type is computed in that destination: its bank is `out[i]`, so the
# driver holds no copy of the result. A destination then holds partial values
# when the transition throws, so only a caller whose destinations hold no
# result it still promises (a prepared sampler's alternate buffer) asks for it.
# A data input keeps its own bank, which may take another dataset's length.
function _julia_direct_outputs(program, prototypes, data, @nospecialize(destinations))
    direct = Dict{Symbol,Int}()
    isnothing(destinations) && return direct
    length(destinations) == length(program.outputs) ||
        throw(ArgumentError("one example destination is needed per output"))
    seen, repeated = Set{Symbol}(), Set{Symbol}()
    for name in program.outputs
        name in seen && push!(repeated, name)
        push!(seen, name)
    end
    for (i, name) in enumerate(program.outputs)
        name ∉ repeated && name ∉ data || continue
        proto = prototypes[name]
        _julia_has_array(proto) && typeof(getfield(destinations, i)) === Base.promote_op(_julia_buffer, typeof(proto)) ||
            continue
        direct[name] = i
    end
    direct
end

# Storage for each bank, chosen from how the finished driver uses it: an
# output's own bank is its destination when `direct` names it, a bank that only
# converts an entry argument holds storage only once one needs converting, a
# data input's bank owns its array (another dataset resizes it), and every
# other bank can take a free array of its prototype's layout after its
# previous user's last instruction (`julia_banks.jl`). The driver is
# the same either way: it reads each bank by its own name.
function _julia_bank_storage(p, data, direct, spans::_BankSpans)
    slots = sort!(collect(keys(p.locals)); by=k -> p.locals[k])
    storage = Dict{Symbol,Any}()
    shared = Symbol[]
    for slot in slots
        name, spare = p.banks[p.locals[slot]]
        !spare && haskey(direct, name) && continue
        proto = p.prototypes[name]
        storage[slot] = if !(slot in p.written) && !(name in data)
            _julia_lazy_bank(proto)
        elseif name in data || !haskey(spans, name)
            _julia_buffer(proto)
        else
            push!(shared, slot)
            nothing
        end
    end
    _bank_assign!(storage, shared, p, spans)
    names, values, loads = Symbol[], Any[], Expr[]
    for slot in slots
        name, spare = p.banks[p.locals[slot]]
        if !spare && haskey(direct, name)
            push!(loads, :(local $slot = out[$(direct[name])]))
            continue
        end
        push!(names, slot)
        push!(values, storage[slot])
        push!(loads, :(local $slot = ws.banks.$slot))
    end
    NamedTuple{Tuple(names)}(Tuple(values)), loads
end

"""
    prepare_julia(program::ResolvedMethod, prototypes; gradient=nothing, data=())

Compile a resolved schedule and allocate workspace-owned storage. `prototypes`
is a named tuple of fixed-shape arrays, dense real Cholesky factorizations,
isbits scalars and (possibly nested) tuples. Preparation never invokes the gradient.
Set `gradient` to the joint black-box binding's name to supply its callable at
execution time. A name that no call of the method has is refused, since the
callable would never be called. Each concurrent caller needs its own preparation.

`data` names entry inputs that stay the same for every call of a run, such as
the model's data record, as in `jax_source(program; data)`. Their arrays may
have other axes than their prototypes, so one preparation serves every dataset
of the model: the entry checks their element types, dimensions and record
structure. Data arrays can hold nested arrays or records, including ragged
rows. All levels are read-only and must be disjoint from output storage.
The driver borrows these arrays wherever it would
copy them into its own storage, so a quantity that copies, reads a field of or
builds a record from them holds the current dataset's arrays, also when the
record mixes them with per-call values. Kernel bindings receive them as they
are. An array the method computes from them in its own updates keeps the
shape of its prototype; compute such arrays inside a kernel binding instead.
The method may not assign a declared input.

An entry input that is not declared keeps the axes of its prototype. Where the
method reads it and never writes it, the driver keeps its arrays in the same
way without a declaration: a quantity that copies it, reads a field of it or
builds a record from it holds the caller's array during the call, and no copy
is made until a kernel that this package does not answer for is given the
quantity. A result is written into its destination as before, so no result
holds an array of an input. The driver follows an input's array by name: a
quantity is taken to hold one only where the input, or a quantity that may
hold one, stands in what it is computed from. Every other quantity is stored
as it was before an input was lent: copied into its own storage, or the
data's own array where it holds declared `data`. So a kernel that returns the
caller's array without an argument that holds it has it copied.

A binding is given the values of its arguments as they are and must write none
of them (`NativeBinding`). Nothing checks that, so a kernel that this package
does not answer for (the model, a `BlackBoxKernel` or a `PureKernel` of the
caller's, a `MappedKernel`) is given such a quantity in the quantity's own
storage, which is filled before the call. The input itself it is given as the
caller's array, as it always was.

A number that the method makes has the type of its prototype. A constant or a
copy of another type is refused here, and a result of another type at the call
that returned it. A call whose result Julia can infer costs no check.
"""
function prepare_julia(program::ResolvedMethod, @nospecialize(prototypes::NamedTuple);
        gradient::Union{Symbol,Nothing}=nothing, data=(), _destinations=nothing)
    layouts = copy(program.graph.implicit)
    for (i, name) in enumerate(_julia_names(fieldnames(typeof(prototypes))))
        layouts[name] = getfield(prototypes, i)
    end
    for name in _julia_names(program.cache_flags)
        layouts[name] = false
    end
    _prepare_julia(program, layouts, gradient, data isa Symbol ? Set((data,)) : Set{Symbol}(data), _destinations)
end
function _prepare_julia(program::ResolvedMethod, prototypes::Dict{Symbol,Any}, gradient, data::Set{Symbol},
        @nospecialize(_destinations))
    _check_number_types(program, _Prototypes(prototypes))
    p = _JuliaPlan(_resolved_storage_graph(program),prototypes,gradient)
    program = ResolvedMethod(program.graph, program.inputs, program.outputs,
        _without_needless_copies(p.graph, program.body, program.outputs, prototypes, data), program.cache_flags, program.guarded)
    union!(p.entry, program.inputs)
    for name in data
        name in p.entry || throw(ArgumentError(
            "data input $name is not an entry input; declare among $(program.inputs)"))
    end
    isempty(data) || (p.data_leaves = _julia_fresh!(p.used, :data_leaves))
    flow = _flow!(p.flows, p.graph, program.body)
    # The body is the one that is written out. `_without_needless_copies` has
    # gone over it, so a copy into a declared input that nothing reads any
    # more, because its readers read the original, is not among its writes.
    _refuse_assigned_data(program, data, flow)
    live_entry = _live_in(flow, Set{Symbol}(program.outputs))
    for name in data
        name in live_entry && _julia_data_types!(p.data_types, prototypes[name])
    end
    # The entry inputs whose arrays a store keeps (`_julia_keep!`): those that
    # the method reads and that no instruction writes. An input that is
    # written could be lent as well, since its own array is never written
    # either; it is left out because every array that is lent is one more
    # comparison at each store that asks for an array of its type, and the
    # state that a method advances is most of its inputs.
    lent = Int[i for (i, name) in enumerate(program.inputs) if name in live_entry && name ∉ data &&
        name ∉ flow.writes && _julia_has_array(prototypes[name])]
    isempty(lent) || (p.input_leaves = _julia_fresh!(p.used, :input_leaves))
    body = _julia_code!(p, program.body)
    # Every store whose value a call did not put into its own slot was written
    # as one that asks. A question stays only where the value may be one of
    # the lent arrays, followed by name through the finished code. Every other
    # store is the store of 0.1.94, from before an input was lent (a copy into
    # its slot, or with declared data the data's own array), and so is right
    # whatever its value is.
    asks = !isempty(lent) && _julia_lent_only!(body,
        Set{Symbol}(_julia_value(p, program.inputs[i]) for i in lent), p.input_leaves)
    setup = Expr[]
    input_loads = Expr[]
    sources = Expr[]
    destinations = Expr[]
    results = Symbol[]
    # Explicit locals make a definition in a loop available on its exit.
    visible = Set(_julia_value(p,n) for n in program.inputs if n in live_entry)
    nested = Set{Symbol}()
    _julia_assigned!(visible,nested,body)
    declarations = [_julia_value(p,q.name) for q in p.graph.quantities if
        _julia_value(p,q.name) in nested && _julia_value(p,q.name) ∉ visible]
    variables = isempty(declarations) ? nothing : Expr(:local,declarations...)
    for (i, name) in enumerate(program.inputs)
        value = _julia_value(p, name)
        arg = :(args[$i])
        push!(setup, :(_julia_check(ws.inputs[$i], $arg, _JuliaPlace($(QuoteNode(name)), false))))
        if name in live_entry
            # A data input's arrays become the leaves the driver borrows.
            if name in data && _julia_has_array(prototypes[name])
                bank = _julia_bank!(p, name, false)
                push!(input_loads, :($value = _julia_data_argument!($bank, $arg, ws.inputs[$i].layout)))
            elseif name in p.kernel_inputs
                bank = name in p.unstaged ? _julia_entry_bank!(p, name) : _julia_bank!(p, name, false; write=false)
                push!(input_loads, :($value = _julia_argument!($bank, $arg)))
            else
                push!(input_loads, :($value = $arg))
            end
        end
        # What the method never reads cannot spoil a result, so a destination
        # may share its storage and no call compares the two.
        name in live_entry && _julia_array_refs!(sources, prototypes[name], arg)
    end
    # A branch that the build decided by a size: the sizes of this call decide it the same way.
    for condition in _conditions_at_entry(program.graph, program.inputs)
        # A record with a field that the example did not have was refused above.
        condition isa _EntryFixed && _entry_value(condition.value, n -> prototypes[n]) isa _EntryMissing && continue
        push!(setup, _entry_check(condition, name -> :(args[$(_entry_index(program, name))])))
    end
    direct = _julia_direct_outputs(program, prototypes, data, _destinations)
    for (i, name) in enumerate(program.outputs)
        dest = :(out[$i])
        push!(setup, :(_julia_check(ws.outputs[$i], $dest, _JuliaPlace($(QuoteNode(name)), true))))
        if haskey(direct, name)
            T = typeof(getfield(_destinations, i))
            push!(setup, :($dest isa $T || throw(ArgumentError(
                "this preparation computes its results in destinations of the prepared types"))))
        end
        _julia_array_refs!(destinations, prototypes[name], dest)
        push!(results, _julia_value(p,name))
    end
    if length(destinations) == 1
        for source in sources
            push!(setup, :(_julia_check_source(nothing, ($(only(destinations)),), $source)))
        end
    elseif !isempty(destinations)
        push!(setup, :(_julia_disjoint!(seen, ($(destinations...),), ($(sources...),))))
    end
    if !isempty(data)
        live_data = [_julia_value(p, n) for n in program.inputs if n in data && n in live_entry]
        push!(input_loads, :(local $(p.data_leaves) = _julia_data_leaves(($(live_data...),))))
    end
    # The caller's arrays themselves, also where the entry converted one into a
    # bank. A driver in which no place asks needs none of them.
    asks && push!(input_loads,
        :(local $(p.input_leaves) = _julia_data_leaves(($((:(args[$i]) for i in lent)...),))))
    spans = _bank_spans(p.flows, program, live_entry, p.entry)
    banks, loadbank = _julia_bank_storage(p, data, direct, spans)
    validator = :(function (ws,out,args,seen)
        length(args) == $(length(program.inputs)) || throw(ArgumentError("Julia transition input arity"))
        length(out) == $(length(results)) || throw(ArgumentError("Julia transition output arity"))
        $(setup...)
        nothing
    end)
    driver = :(function (ws, out, oracle, args)
        $variables
        $(loadbank...)
        $(input_loads...)
        $body
        return $(isempty(data) ? :(_julia_outputs!(ws.outputs,out,($(results...),))) :
            :(_julia_outputs!(ws.outputs,out,($(results...),),$(p.data_leaves))))
    end)
    # The body is written, so every call of the method has been seen. With a
    # name that none of them has, a target would be taken and never called.
    isnothing(gradient) || !isempty(p.oracle_frames) || throw(ArgumentError(string(
        "`gradient = :", gradient, "` names no call of this method: no black-box kernel of that name is called ",
        "anywhere in it, so a target handed to `transition!` would never be called. Name the kernel whose call ",
        "the target takes the place of, or leave `gradient` out.")))
    f = RuntimeGeneratedFunctions.@RuntimeGeneratedFunction(_julia_compact(driver))
    check = RuntimeGeneratedFunctions.@RuntimeGeneratedFunction(validator)
    seen = length(destinations) > 1 ? sizehint!(Set{UInt}(), length(destinations)) : nothing
    validate = (ws, out, args) -> check(ws, out, args, seen)
    inputs = Any[n in data ? _julia_data(n, prototypes[n]) : _julia_input_layout(n, prototypes[n]) for n in program.inputs]
    outputs = Any[_julia_output_layout(prototypes[n]) for n in program.outputs]
    JuliaWorkspace(f,banks,NamedTuple{Tuple(p.kernel_names)}(Tuple(p.kernels)),
        Tuple(inputs),Tuple(outputs),Tuple(p.oracle_frames),validate,_BoundJuliaOracle(nothing))
end

"""
    transition!(workspace, destinations::Tuple, oracle!, inputs...)
    transition!(workspace, destinations::Tuple, oracle!; inputs=ordered_tuple)

Run the resolved method once. Inputs follow the resolved entry order. For each
requested output supply an array of matching axes and element type, `nothing`
for a scalar, or a matching tuple of destinations. Array destinations must be
disjoint from each other and from every input that the method reads. The
returned tuple contains the scalar results and caller-owned arrays, which
remain valid across workspace reuse. With a gradient binding,
`oracle!(gdest, args...)` fills the gradient and returns the scalar log
density. Otherwise pass `nothing`: a workspace prepared without `gradient`
calls no target, and refuses anything else in its place. The caller owns the
validity of any cached value/gradient supplied as an entry input.

Hand `oracle!` over as it is. Julia compiles the transition once for a
workspace's types, and for a new function only the call of that function: the
workspace calls every function through one signature. For the function this
means:

- It gets each array argument in the array type the workspace was prepared
  for. An array of another type with the same elements, a view for one,
  reaches it as a dense copy in storage that the workspace allocates at the
  first such call, and every such call copies. A function that keeps its
  argument, or compares it by identity, sees the copy.
- Julia does not inline it into the transition: one call for each gradient is
  dispatched at run time.
- An error that it throws reaches the caller.

`specialize_julia_oracle(oracle!)` in the function's place gives the other
form: Julia compiles the transition for that function and calls it with the
arrays the method has. In both forms the function gets each scalar argument in
the type of its prototype, also inside a tuple control, and returns a scalar of
the prepared type. A scalar that the method made in another type is converted
as `convert` converts it. For a prototype of a float it is rounded to that
type: a `Float64` to the nearest `Float32`, a large integer to the nearest
float. No number is refused there for its size: a `Float64` beyond the range of
`Float32` reaches the target as `Inf32`. A value that `convert` refuses, 0.5
for a prototype of `Int`, is refused before the target is called, by an
`ArgumentError` that names the quantity.

A warm transition allocates nothing, whichever callable it is handed, where
the arrays it is called with are of the prepared types. The workspace keeps
the function that it was last handed alive, with what that function captures,
until it is handed another. A call with another function than the last
allocates once where Julia holds the callable without a box: 16 bytes for a
closure over one value, 32 for an immutable struct of two numbers
(`test/julia.jl`), nothing for a top-level function or a mutable struct. A
caller who alternates between targets keeps a handle of `bind_julia_oracle` for
each. Two tasks never share a workspace.
"""
@inline function transition!(ws::JuliaWorkspace, out::Tuple, oracle::Union{Nothing,_BoundJuliaOracle,_OwnJuliaOracle},
        inputs::Vararg{Any,N}) where N
    transition!(ws, out, oracle; inputs)
end
# What has a type to compile the transition for: `nothing`, and a handle of either kind.
@inline function transition!(ws::JuliaWorkspace, out::Tuple, oracle::Union{Nothing,_BoundJuliaOracle,_OwnJuliaOracle};
        inputs::Tuple=())
    ws.validate(ws, out, inputs)
    ws.driver(ws, out, _julia_target(ws, oracle), inputs)
end
# A function handed over as itself: one compiled transition for all of them.
# Each of these two methods takes the workspace's handle first and calls the
# method for a handle with it, so that the function is used for nothing but the
# comparison and the store of `_julia_handle!`. Any further call on the function
# here would be chosen at run time wherever Julia holds it as `Any`, and would
# box it and the result at every transition. For the same reason the two carry
# no `Base.@nospecializeinfer`: it makes the function `Any` also in a caller
# that is compiled for it, and all it saves is the inference of one line for a
# new function. `test/julia.jl` holds a warm call of this text to 0 bytes.
@inline function transition!(ws::JuliaWorkspace, out::Tuple, @nospecialize(oracle), inputs::Vararg{Any,N}) where N
    transition!(ws, out, _julia_handle!(ws, oracle); inputs)
end
@inline function transition!(ws::JuliaWorkspace, out::Tuple, @nospecialize(oracle); inputs::Tuple=())
    transition!(ws, out, _julia_handle!(ws, oracle); inputs)
end

"""The executable Julia expression for inspecting a prepared resolved method."""
julia_expr(ws::JuliaWorkspace) = RuntimeGeneratedFunctions.get_expression(ws.driver)
