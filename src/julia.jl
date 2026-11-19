# The planner and its dictionaries exist only during preparation. The generated
# driver has ordinary Julia locals, control flow and statically indexed fields.
struct JuliaWorkspace{F,B,K,I,O}
    driver::F
    banks::B
    kernels::K
    inputs::I
    outputs::O
end

struct _JuliaArray{T,A}
    axes::A
end
struct _JuliaScalar{T} end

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
_julia_has_array(x::_JuliaProduct) = any(_julia_has_array, x)
_julia_has_array(x) = false
_julia_buffer(x::AbstractArray) = similar(x)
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
function _julia_check(layout::_JuliaProduct, value, dest)
    typeof(layout).name === typeof(value).name && keys(layout) == keys(value) ||
        throw(ArgumentError("Julia transition tuple structure does not match its prototype"))
    foreach((l, v) -> _julia_check(l, v, dest), layout, value)
    nothing
end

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
function _julia_store!(buffer::_JuliaProduct, value::_JuliaProduct)
    typeof(buffer).name === typeof(value).name && keys(buffer) == keys(value) ||
        throw(ArgumentError("Julia transition result tuple does not match its prototype"))
    map(_julia_store!, buffer, value)
end

mutable struct _JuliaPlan
    graph::MethodGraph
    prototypes::NamedTuple
    gradient::Union{Nothing,Symbol}
    banks::Vector{Any}
    kernels::Vector{Any}
    preparations::Dict{Any,Int}
    locals::Dict{Symbol,Int}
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

# A name's private bank never escapes as another name's value. This lets a
# write reuse the bank unless the instruction also reads that name. In that
# case stage in its spare and rotate after all old RHS values have been read.
function _julia_writes!(p, outputs, inputs)
    slots = []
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

function _julia_call!(p, kernel, outputs, inputs)
    args = [_julia_value(p, n) for n in inputs]
    slots, rotations = _julia_writes!(p, outputs, inputs)
    if kernel isa BlackBoxKernel && kernel.name === p.gradient
        # One tuple-valued recipe or a transition publishing its two components.
        pair = length(outputs) == 1
        proto = pair ? p.prototypes[only(outputs)] : map(n -> p.prototypes[n], outputs)
        proto isa Tuple && length(proto) == 2 && proto[1] isa Real && proto[2] isa AbstractArray ||
            throw(ArgumentError("gradient binding must produce (value, gradient array)"))
        g = pair ? :($(only(slots))[2]) : slots[2]
        call = :(oracle($g, $(args...)))
        scalar = :($call::$(typeof(proto[1])))
        result = pair ? :((($scalar, $g),)) : :(($scalar, $g))
    else
        into = kernel isa BlackBoxKernel && kernel.native.into! !== nothing
        index = get!(p.preparations, (kernel, inputs)) do
            f = if kernel isa PureKernel
                examples = map(n -> p.prototypes[n], inputs)
                ReactiveKernels.prepare_nonallocating(kernel.prepared, examples...)
            else
                into ? kernel.native.into! : kernel.native.callable
            end
            push!(p.kernels, f)
            length(p.kernels)
        end
        f = :(ws.kernels[$index])
        if into
            length(outputs) == 1 && p.prototypes[only(outputs)] isa AbstractArray ||
                throw(ArgumentError("into! requires one array output"))
            dest = only(slots)
            result = :(begin
                $f($dest, $(args...))
                ($dest,)
            end)
        else
            call = :($f($(args...)))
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
function _julia_code!(p, x::ResolvedRepeat)
    count = _julia_value(p, x.count)
    setindex = isnothing(x.index) ? nothing : :($(_julia_value(p, x.index)) = iteration)
    quote
        $count isa Integer && $count >= 0 || throw(ArgumentError("repeat count must be a nonnegative integer"))
        for iteration in 1:$count
            $setindex
            $(_julia_code!(p, x.body))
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
is a named tuple of fixed-shape array, isbits scalar, and (possibly nested)
tuple exemplars for the quantities used. Preparation never invokes the gradient.
Set `gradient` to the joint black-box binding's name to supply its callable at
execution time. Each concurrent caller needs its own preparation.
"""
function prepare_julia(program::ResolvedMethod, prototypes::NamedTuple; gradient::Union{Symbol,Nothing}=nothing)
    p = _JuliaPlan(program.graph, prototypes, gradient, [], [], Dict(), Dict())
    body = _julia_code!(p, program.body)
    setup = Expr[]
    sources = Union{Symbol,Expr}[]
    destinations = Expr[]
    checkresults = Expr[]
    results = Expr[]
    loadbank = [:(local $k = ws.banks[$v]) for (k, v) in sort!(collect(p.locals); by=last)]
    # Explicit locals make a definition in a loop available on its exit.
    variables = Expr(:local, (_julia_value(p, q.name) for q in p.graph.quantities)...)
    for (i, name) in enumerate(program.inputs)
        value = _julia_value(p, name)
        push!(setup, :($value = args[$i]), :(_julia_check(ws.inputs[$i], $value, false)))
        _julia_array_refs!(sources, prototypes[name], value)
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
    driver = :(function (ws, out, oracle, args)
        length(args) == $(length(program.inputs)) || throw(ArgumentError("Julia transition input arity"))
        length(out) == $(length(results)) || throw(ArgumentError("Julia transition output arity"))
        $variables
        $(setup...)
        $(loadbank...)
        $body
        $(checkresults...)
        return ($(results...),)
    end)
    f = RuntimeGeneratedFunctions.@RuntimeGeneratedFunction(driver)
    layouts(names) = map(n -> _julia_layout(prototypes[n]), names)
    JuliaWorkspace(f, Tuple(p.banks), Tuple(p.kernels), layouts(program.inputs), layouts(program.outputs))
end

"""
    transition!(workspace, destinations::Tuple, oracle!, inputs...)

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

"""The executable Julia expression for inspecting a prepared resolved method."""
julia_expr(ws::JuliaWorkspace) = RuntimeGeneratedFunctions.get_expression(ws.driver)
