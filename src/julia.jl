# The planner and its dictionaries exist only during preparation. The generated
# driver has ordinary Julia locals, control flow and statically indexed fields.
mutable struct JuliaWorkspace{F,B,K,I,O,A}
    const driver::F
    const banks::B
    const kernels::K
    const inputs::I
    const outputs::O
    const oracle_frames::A
end

# The sampler and frame type depend on the numerical ABI. Only the dispatched
# leaf specializes on the user's callable. Returning nothing through that call
# avoids boxing a scalar result on Julia 1.10.
struct _BoundJuliaOracle
    model::Any
end
mutable struct _OracleFrame{R,A}
    scratch::A
    args::A
    value::R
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
function _oracle_frame(value, gradient_bank, inputs)
    # The destination is already workspace-owned. Array inputs need storage
    # only when an actual argument requires a layout conversion.
    scratch = (gradient_bank, map(_oracle_scratch, inputs)...)
    _OracleFrame(scratch, scratch, value)
end
@noinline function _oracle_leaf!(model::F, frame::_OracleFrame{R}) where {F,R}
    frame.value = model(frame.args...)::R
    nothing
end
_oracle_arg(scratch, arg) = arg
_oracle_arg(scratch::AbstractArray, arg::AbstractArray) = _julia_argument!(scratch, arg)
_oracle_arg(scratch::Union{NamedTuple,Tuple}, arg::Union{NamedTuple,Tuple}) = map(_oracle_arg, scratch, arg)

_oracle_reserve(scratch, arg) = scratch
function _oracle_reserve(scratch::AbstractArray, arg::AbstractArray)
    typeof(scratch) === typeof(arg) && return scratch
    axes(scratch) == axes(arg) ? scratch : similar(scratch, axes(arg))
end
_oracle_reserve(scratch::Union{NamedTuple,Tuple}, arg::Union{NamedTuple,Tuple}) = map(_oracle_reserve, scratch, arg)

_oracle_args!(frame::_OracleFrame{R,A}, args::A) where {R,A} = args
function _oracle_args!(frame::_OracleFrame{R,A}, args) where {R,A}
    scratch = map(_oracle_reserve, frame.scratch, args)::A
    frame.scratch = scratch
    # Field assignment converts by default. Check the full ABI before the
    # model sees the arguments, including scalar leaves inside tuple controls.
    (first(args), map(_oracle_arg, Base.tail(scratch), Base.tail(args))...)::A
end
@inline _oracle_value!(oracle::F, frame, args...) where F = oracle(args...)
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

Use a model-independent Julia call signature for a prepared gradient site.
Pass the returned handle to `transition!`. The callable still fills the
gradient destination and must return a scalar of the prepared type. An input
view may be copied into the workspace's dense scratch. A failed model call
propagates to the caller. Supply a fresh or recomputed cache on model changes.
Concurrent transitions require separate workspaces.
"""
function bind_julia_oracle(ws::JuliaWorkspace, oracle!)
    isempty(ws.oracle_frames) && throw(ArgumentError("no reachable gradient call in this workspace"))
    _BoundJuliaOracle(oracle!)
end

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
_julia_layout(x::_JuliaProduct) = map(_julia_layout, x)
function _julia_layout(x::AbstractArray{T}) where T
    isbitstype(T) || throw(ArgumentError("Julia array quantities require isbits elements, got $T"))
    _JuliaArray{T,typeof(axes(x))}(axes(x))
end
function _julia_layout(x::T) where T
    isbitstype(T) || throw(ArgumentError("unsupported Julia quantity $T; supply arrays, tuples or isbits values"))
    _JuliaScalar{T}()
end

_julia_has_array(x::AbstractArray) = true
_julia_has_array(x::_DenseCholesky) = true
_julia_has_array(x::_JuliaProduct) = any(_julia_has_array, x)
_julia_has_array(x) = false
_julia_buffer(x::AbstractArray) = similar(x)
_julia_buffer(x::_DenseCholesky) = LinearAlgebra.Cholesky(similar(x.factors), x.uplo, x.info)
_julia_buffer(x::_JuliaProduct) = map(_julia_buffer, x)
_julia_buffer(x) = nothing

function _julia_check(layout::_JuliaArray{T}, value, dest) where T
    value isa AbstractArray{T} || throw(ArgumentError("expected an array with element type $T"))
    axes(value) == layout.axes || throw(DimensionMismatch("Julia transition array axes"))
    nothing
end
function _julia_check(::_JuliaScalar{T}, value, dest) where T
    (dest ? value === nothing : value isa T) || throw(ArgumentError(
        dest ? "use nothing as the destination of a scalar" : "expected a scalar of type $T"))
    nothing
end
function _julia_check(layout::_JuliaCholesky, value, dest)
    value isa _DenseCholesky && value.uplo == layout.uplo && value.info == layout.info ||
        throw(ArgumentError("expected a Cholesky factorization matching the prototype"))
    _julia_check(layout.factors, value.factors, dest)
end
@generated function _julia_check(layout::NTuple{N,Any}, value::NTuple{N,Any}, dest) where N
    Expr(:block, (:(_julia_check(layout[$i], value[$i], dest)) for i in 1:N)..., nothing)
end
_julia_check(l::NamedTuple{K}, v::NamedTuple{K}, d) where K = _julia_check(values(l), values(v), d)
_julia_check(::_JuliaProduct, v, d) = throw(ArgumentError("Julia transition tuple does not match its prototype"))

# Return the retained value. Scalars stay in locals, including the scalar
# components of a joint (value, gradient) recipe.
function _julia_store!(::Nothing, value)
    isbitstype(typeof(value)) || throw(ArgumentError("Julia scalar result does not match its prototype"))
    value
end
function _julia_store!(buffer::AbstractArray{T}, value::AbstractArray{T}) where T
    axes(buffer) == axes(value) || throw(DimensionMismatch("Julia transition result axes"))
    buffer === value || copyto!(buffer, value)
    buffer
end
function _julia_store!(buffer::_DenseCholesky, value::_DenseCholesky)
    buffer.uplo == value.uplo && buffer.info == value.info ||
        throw(ArgumentError("Julia Cholesky result does not match its prototype"))
    _julia_store!(buffer.factors, value.factors)
    buffer
end
# Give the compiler a small constant copy size while keeping array lengths out
# of the generated method and the prepared callable types.
@inline _julia_copy_lanes!(dst::Vector{T}, src::Vector{T}, ::Val{N}) where {T,N} =
    unsafe_copyto!(dst, 1, src, 1, N)

@inline function _julia_copy_lanes!(dst, src, ::Val{N}) where N
    start = firstindex(src)
    @inbounds @simd for lane in 1:N
        i = start + (lane - 1)
        dst[i] = src[i]
    end
    dst
end

function _julia_copy_vector!(dst::StridedVector{T}, src::StridedVector{T}) where T
    axes(dst) == axes(src) || throw(DimensionMismatch("Julia transition result axes"))
    dst === src && return dst
    n = length(src)
    if n > 16 || !isbitstype(T) || sizeof(T) > 16 ||
            (!(dst isa Vector && src isa Vector) && Base.mightalias(dst, src))
        return copyto!(dst, src)
    end
    # The dense case uses one overlap-safe memmove at each width. Other
    # strided inputs reach the unrolled loop only when the arrays are disjoint.
    Base.Cartesian.@nif 17 i -> (n == i) i -> _julia_copy_lanes!(dst, src, Val(i)) i -> dst
end
_julia_store!(dst::Vector{T}, src::StridedVector{T}) where T = _julia_copy_vector!(dst, src)
_julia_copy_row!(dst, src) = copyto!(dst, src)
_julia_copy_row!(dst::StridedVector{T}, src::StridedVector{T}) where T =
    _julia_copy_vector!(dst, src)

_julia_store!(b::NTuple{N,Any}, v::NTuple{N,Any}) where N = map(_julia_store!, b, v)
_julia_store!(b::NamedTuple{K}, v::NamedTuple{K}) where K = NamedTuple{K}(_julia_store!(values(b), values(v)))
_julia_store!(::_JuliaProduct, v) = throw(ArgumentError("Julia transition result tuple does not match its prototype"))

# RK prepares for exact argument types. A retained view uses the concrete
# array type of its private bank. Normalize a borrowed entry to that same
# representation once, and keep ordinary dense inputs borrowed without a copy.
_julia_argument!(::Nothing, x) = x
_julia_argument!(bank::_DenseCholesky, x::_DenseCholesky) = x
function _julia_argument!(bank::AbstractArray, x::AbstractArray)
    typeof(x) === typeof(bank) ? x : _julia_store!(bank, x)
end
_julia_argument!(bank::_JuliaProduct, x::_JuliaProduct) = map(_julia_argument!, bank, x)

mutable struct _JuliaPlan
    graph::MethodGraph
    prototypes::NamedTuple
    gradient::Union{Nothing,Symbol}
    banks::Vector{Any}
    kernels::Vector{Any}
    preparations::Dict{Any,Int}
    locals::Dict{Symbol,Int}
    kernel_inputs::Set{Symbol}
    oracle_frames::Vector{Any}
end

_julia_value(p, name) = Symbol(:quantity_, p.graph.index[name])

function _julia_bank!(p, name, spare)
    id = p.graph.index[name]
    localname = Symbol(spare ? :spare_ : :bank_, id)
    get!(p.locals, localname) do
        push!(p.banks, _julia_buffer(p.prototypes[name]))
        length(p.banks)
    end
    localname
end

function _julia_example!(p, name)
    example = p.prototypes[name]
    _julia_has_array(example) || return example
    push!(p.kernel_inputs, name)
    slot = _julia_bank!(p, name, false)
    _julia_argument!(p.banks[p.locals[slot]], example)
end

# A name's private bank never escapes as another name's value. This lets a
# write reuse the bank unless the instruction also reads that name. In that
# case stage in its spare and rotate after all old RHS values have been read.
function _julia_writes!(p, outputs, inputs)
    slots = Union{Symbol,Nothing}[]
    rotations = Expr[]
    for name in outputs
        if !_julia_has_array(p.prototypes[name])
            push!(slots, nothing)
            continue
        end
        bank = _julia_bank!(p, name, false)
        if name in inputs
            spare = _julia_bank!(p, name, true)
            push!(slots, spare)
            push!(rotations, :(($bank, $spare) = ($spare, $bank)))
        else
            push!(slots, bank)
        end
    end
    slots, rotations
end

function _julia_publish(p, outputs, result, slots, rotations)
    length(unique(outputs)) == length(outputs) || throw(ArgumentError("duplicate Julia publication"))
    writes = Expr[]
    for (i, (name, slot)) in enumerate(zip(outputs, slots))
        push!(writes, :($(_julia_value(p, name)) = _julia_store!($slot, results[$i])))
    end
    quote
        results = $result
        results isa Tuple && length(results) == $(length(outputs)) ||
            throw(DimensionMismatch("Julia transition result arity"))
        $(writes...)
        $(rotations...)
    end
end

function _julia_code!(p, x::ResolvedPublish)
    length(x.destinations) == length(x.sources) || throw(DimensionMismatch("parallel publication"))
    result = Expr(:tuple, (_julia_value(p, n) for n in x.sources)...)
    slots, rotations = _julia_writes!(p, x.destinations, x.sources)
    _julia_publish(p, x.destinations, result, slots, rotations)
end

# MutatingFunctions' generic cached \ factors its left operand with LU.
# A Cholesky operand is already factored. Preserve both caller inputs.
function _cholesky_solve!(dest, factor, rhs)
    copyto!(dest, rhs)
    LinearAlgebra.ldiv!(factor, dest)
end
function _julia_binding(p, k::PureKernel, inputs)
    length(inputs) == 2 && p.prototypes[first(inputs)] isa _DenseCholesky || return nothing
    types = map(name -> typeof(p.prototypes[name]), inputs)
    _factor_operation(k, types) === :solve ? NativeBinding((\); into! = _cholesky_solve!) : nothing
end
_julia_binding(p, k, inputs) = _julia_binding(k)
_julia_binding(k::BlackBoxKernel) = k.native
_julia_binding(k::_ReadSlice) = NativeBinding(k)
_julia_binding(k::_ReplaceSlice) = NativeBinding(k; into! = (dst, a, i, rhs) -> _replace_slice!(k, dst, a, i, rhs, _julia_copy_row!), reuse_first=true)

function _julia_call!(p, kernel, outputs, inputs)
    binding = _julia_binding(p, kernel, inputs)
    args = [_julia_value(p, n) for n in inputs]
    gradient = kernel isa BlackBoxKernel && kernel.name === p.gradient
    # An explicitly alias-safe into! can update its own bank. Other quantities
    # (even a view returned by a binding) have already retained separate values.
    reuse = !gradient && binding !== nothing && binding.reuse_first && !isempty(inputs)
    reuse && !(length(outputs) == 1 && p.prototypes[only(outputs)] isa AbstractArray) &&
        throw(ArgumentError("reuse_first requires a single array result"))
    slots, rotations = _julia_writes!(p, outputs, reuse ? Base.tail(inputs) : inputs)
    if gradient
        # One tuple-valued recipe or a transition publishing its two components.
        pair = length(outputs) == 1
        proto = pair ? p.prototypes[only(outputs)] : map(n -> p.prototypes[n], outputs)
        proto isa Tuple && length(proto) == 2 && proto[1] isa Real && proto[2] isa AbstractArray ||
            throw(ArgumentError("gradient binding must produce (value, gradient array)"))
        g = pair ? :($(only(slots))[2]) : slots[2]
        frame = get!(p.preparations, (:oracle_frame, outputs, inputs)) do
            bank = p.banks[p.locals[pair ? only(slots) : slots[2]]]
            gradient_bank = pair ? bank[2] : bank
            push!(p.oracle_frames, _oracle_frame(proto[1], gradient_bank, map(n -> p.prototypes[n], inputs)))
            length(p.oracle_frames)
        end
        call = :(_oracle_value!(oracle, ws.oracle_frames[$frame], $g, $(args...)))
        scalar = :($call::$(typeof(proto[1])))
        result = pair ? :((($scalar, $g),)) : :(($scalar, $g))
    else
        into = binding !== nothing && binding.into! !== nothing
        index = get!(p.preparations, (kernel, inputs)) do
            f = if kernel isa PureKernel && !into
                examples = map(n -> _julia_example!(p, n), inputs)
                ReactiveKernels.prepare_nonallocating(kernel.prepared, examples...)
            elseif into && binding.into! isa _PrepareInto
                binding.into!.factory((p.prototypes[n] for n in inputs)...)
            else
                into ? binding.into! : binding.callable
            end
            push!(p.kernels, f)
            length(p.kernels)
        end
        f = :(ws.kernels[$index])
        if into && length(outputs) == 1 && p.prototypes[only(outputs)] isa AbstractArray
            dest = only(slots)
            result = :(begin
                $f($dest, $(args...))
                ($dest,)
            end)
        else
            dest = length(outputs) == 1 ? only(slots) : Expr(:tuple, slots...)
            call = into ? :($f($dest, $(args...))) : :($f($(args...)))
            result = length(outputs) == 1 ? :(($call,)) : call
        end
    end
    _julia_publish(p, outputs, result, slots, rotations)
end

_julia_code!(p, x::ResolvedCall) = _julia_call!(p, x.kernel, x.outputs, x.inputs)
function _julia_code!(p, x::ResolvedCompute)
    q = p.graph.quantities[p.graph.index[x.quantity]]
    _julia_call!(p, q.kernel, (q.name,), q.dependencies)
end
_julia_code!(p, x::ResolvedSequence) = Expr(:block, (_julia_code!(p, i) for i in x.instructions)...)
_julia_code!(p, x::ResolvedConst) = :($(_julia_value(p, x.destination)) = $(x.value))
function _julia_code!(p, x::ResolvedIf)
    Expr(:if, _julia_value(p, x.condition), _julia_code!(p, x.yes), _julia_code!(p, x.no))
end
function _julia_index(p, name, value)
    isnothing(name) ? nothing : :($(_julia_value(p, name)) = $value)
end
function _julia_code!(p, x::ResolvedRepeat)
    quote
        for iteration in 1:_repeat_count($(_julia_value(p, x.count)))
            $(_julia_index(p, x.index, :iteration))
            $(_julia_code!(p, x.body))
        end
    end
end
function _julia_code!(p, x::ResolvedPeelRepeat)
    quote
        let count = _repeat_count($(_julia_value(p, x.count)))
            if iszero(count)
                $(_julia_code!(p, x.empty))
            else
                $(_julia_index(p, x.index, :(first(1:count))))
                $(_julia_code!(p, x.first))
                for iteration in 2:count
                    $(_julia_index(p, x.index, :iteration))
                    $(_julia_code!(p, x.body))
                end
                $(_julia_code!(p, x.finish))
            end
        end
    end
end
function _julia_code!(p, x::ResolvedWhile)
    test = _julia_code!(p, x.test)
    quote
        while true
            $test
            $(_julia_value(p, x.condition)) || break
            $(_julia_code!(p, x.body))
        end
    end
end

# Enumerate array leaves at preparation time. Only actual array pairs appear
# in the entry overlap checks; tuples may hold mixtures of arrays and scalars.
function _julia_array_refs!(refs, value, expr)
    if value isa AbstractArray
        push!(refs, expr)
    elseif value isa _DenseCholesky
        push!(refs, :($expr.factors))
    elseif value isa _JuliaProduct
        for (i, v) in enumerate(value)
            _julia_array_refs!(refs, v, :($expr[$i]))
        end
    end
    refs
end

"""
    prepare_julia(program::ResolvedMethod, prototypes; gradient=nothing)

Compile a resolved schedule and allocate workspace-owned storage. `prototypes`
is a named tuple of fixed-shape arrays, dense real Cholesky factorizations,
isbits scalars and (possibly nested) tuples. Preparation never invokes the gradient.
Set `gradient` to the joint black-box binding's name to supply its callable at
execution time. Each concurrent caller needs its own preparation.
"""
function prepare_julia(program::ResolvedMethod, prototypes::NamedTuple; gradient::Union{Symbol,Nothing}=nothing)
    isempty(program.graph.implicit) || (prototypes = merge((; program.graph.implicit...), prototypes))
    p = _JuliaPlan(program.graph, prototypes, gradient, Any[], Any[], Dict(), Dict(), Set{Symbol}(), Any[])
    body = _julia_code!(p, program.body)
    setup = Expr[]
    sources = Expr[]
    destinations = Expr[]
    checkresults = Expr[]
    results = Expr[]
    # Explicit locals make a definition in a loop available on its exit.
    variables = Expr(:local, (_julia_value(p, q.name) for q in p.graph.quantities)...)
    for (i, name) in enumerate(program.inputs)
        value = _julia_value(p, name)
        arg = :(args[$i])
        push!(setup, :(_julia_check(ws.inputs[$i], $arg, false)))
        if name in p.kernel_inputs
            bank = _julia_bank!(p, name, false)
            push!(setup, :($value = _julia_argument!($bank, $arg)))
        else
            push!(setup, :($value = $arg))
        end
        _julia_array_refs!(sources, prototypes[name], arg)
    end
    for (i, name) in enumerate(program.outputs)
        dest = :(out[$i])
        push!(setup, :(_julia_check(ws.outputs[$i], $dest, true)))
        push!(checkresults, :(_julia_check(ws.outputs[$i], $(_julia_value(p, name)), false)))
        _julia_array_refs!(destinations, prototypes[name], dest)
        push!(results, :(_julia_store!($dest, $(_julia_value(p, name)))))
    end
    for (i, dest) in enumerate(destinations)
        for other in (sources..., destinations[1:i-1]...)
            push!(setup, :(Base.mightalias($dest, $other) &&
                throw(ArgumentError("Julia transition destinations must be disjoint from inputs and one another"))))
        end
    end
    loadbank = [:(local $k = ws.banks[$v]) for (k, v) in sort!(collect(p.locals); by=last)]
    driver = :(function (ws, out, oracle, args)
        length(args) == $(length(program.inputs)) || throw(ArgumentError("Julia transition input arity"))
        length(out) == $(length(results)) || throw(ArgumentError("Julia transition output arity"))
        $variables
        $(loadbank...)
        $(setup...)
        $body
        $(checkresults...)
        return ($(results...),)
    end)
    f = RuntimeGeneratedFunctions.@RuntimeGeneratedFunction(driver)
    layouts(names) = map(n -> _julia_layout(prototypes[n]), names)
    JuliaWorkspace(f, Tuple(p.banks), Tuple(p.kernels), layouts(program.inputs), layouts(program.outputs),
        Tuple(p.oracle_frames))
end

"""
    transition!(workspace, destinations::Tuple, oracle!, inputs...)
    transition!(workspace, destinations::Tuple, oracle!; inputs=ordered_tuple)

Run the resolved method once. Inputs follow the resolved entry order. For each
requested output supply an array of matching axes and element type, `nothing`
for a scalar, or a matching tuple of destinations. Array destinations must be
disjoint from all inputs and each other. The returned tuple contains the
scalar results and caller-owned arrays, which remain valid across workspace
reuse. With a gradient binding, `oracle!(gdest, args...)` fills the gradient
and returns the scalar log density. Otherwise pass `nothing`. The caller owns
the validity of any cached value/gradient supplied as an entry input.
"""
@inline function transition!(ws::JuliaWorkspace, out::Tuple, oracle::F, inputs::Vararg{Any,N}) where {F,N}
    ws.driver(ws, out, oracle, inputs)
end
@inline function transition!(ws::JuliaWorkspace, out::Tuple, oracle::F; inputs::Tuple=()) where F
    ws.driver(ws, out, oracle, inputs)
end

"""The executable Julia expression for inspecting a prepared resolved method."""
julia_expr(ws::JuliaWorkspace) = RuntimeGeneratedFunctions.get_expression(ws.driver)
