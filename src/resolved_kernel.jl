# Re-express a resolved schedule as one structured RK recipe. Numerical
# equations stay in their original child graphs; RK owns their lowering,
# temporaries, error handling and exported ABI. No sampler arithmetic lives here.
mutable struct _ResolvedKernelEmitter
    program::ResolvedMethod
    graph::MethodGraph
    scope::Module
    names::Dict{Symbol,Symbol}
    bindings::NamedTuple
    prototypes::NamedTuple
    children::IdDict{Any,Symbol}
    serial::Int
    inplace::Set{Symbol}
end

function _resolved_temp!(e)
    e.serial += 1
    Symbol(:temporary_, e.serial)
end
_resolved_name(e, n) = e.names[n]
_resolved_names(e, ns) = map(n -> _resolved_name(e, n), ns)

# Entry ports keep their quantity names, which become the C record's field
# names. Every other quantity uses a generated local name.
const _RESOLVED_GENERATED = r"^(value|temporary|child)_[0-9]+$"
function _resolved_port_name(n::Symbol)
    (n in (:result, :method_kernel) || occursin(_RESOLVED_GENERATED, String(n))) && throw(ArgumentError(
        "resolved_kernel input $n collides with a generated name; rename that quantity"))
    n
end

function _resolved_child!(e, k::PureKernel)
    get!(e.children, k) do
        # A fresh boundary over the same graph retains PureKernel's exact
        # ordered HAVE/WANT cut, without mutating its specification.
        spec = k.spec
        wants = k.want isa Symbol ? Symbol[k.want] : collect(Symbol, k.want)
        child = ReactiveKernels.KernelSpec(spec.graph, spec.ports,
            spec.port_order, collect(Symbol, k.have), wants)
        # A child with no inputs (a helper called only on literals) is applied
        # through its prepared kernel: RK reads `child()` as a graph view, not
        # a value. Preparing plans and lowers it; nothing is evaluated.
        callee = isempty(k.have) ? ReactiveKernels.prepare(child) : child
        name = Symbol(:child_, length(e.children) + 1)
        Core.eval(e.scope, :(const $name = $(QuoteNode(callee))))
        name
    end
end

function _resolved_child!(e, k::BlackBoxKernel)
    haskey(e.bindings, k.name) || throw(ArgumentError(
        "resolved_kernel needs an RK graph binding for $(k.name); native/JAX callables cannot be emitted"))
    replacement = e.bindings[k.name]
    replacement isa PureKernel || throw(ArgumentError(
        "resolved_kernel binding $(k.name) must be a PureKernel with an explicit HAVE/WANT boundary"))
    _resolved_child!(e, replacement)
end

function _resolved_call_expr(e, k::Union{PureKernel,BlackBoxKernel}, inputs)
    call = Expr(:call, _resolved_child!(e, k), _resolved_names(e, inputs)...)
    selected = k isa BlackBoxKernel ? e.bindings[k.name] : k
    selected.want isa Tuple && length(selected.want) == 1 ? Expr(:tuple,call) : call
end
_resolved_call_expr(e, k::MappedKernel, inputs) = throw(ArgumentError(
    "resolved_kernel does not yet lower MappedKernel; retain its mapped axes in RK before C emission"))

# Indexed storage selects one whole slice of a vector or matrix. The emitted
# code checks the origin-relative index explicitly (status 1 when out of range),
# then copies through call-owned storage, so no borrowed input is written.
function _resolved_storage(e, k::_IndexedStorage{D}, array, index) where D
    haskey(e.prototypes, array) || throw(ArgumentError(
        "indexed storage on $array needs a prototype; its rank and element type are not inferred"))
    prototype = e.prototypes[array]
    rank = prototype isa AbstractArray ? ndims(prototype) : 0
    1 <= rank <= 2 && D <= rank || throw(ArgumentError(
        "resolved_kernel lowers indexed storage on vectors and matrices only; $array has rank $rank"))
    a, i, j = _resolved_name(e, array), _resolved_name(e, index), _resolved_temp!(e)
    extent = rank == 1 ? :(length($a)) : :(size($a, $D))
    check = quote
        $j = $i - $(k.origin - 1)
        if $j < 1 || $j > $extent
            throw(ArgumentError("indexed storage index is out of range"))
        end
    end
    (; a, j, check, rank, other=3 - D, T=eltype(prototype))
end
_resolved_entry(D, a, j, m) = D == 1 ? :($a[$j, $m]) : :($a[$m, $j])

function _resolved_call_expr(e, k::_ReadSlice{D}, inputs) where D
    s = _resolved_storage(e, k, inputs...)
    s.rank == 1 && return Expr(:block, s.check, :($(s.a)[$(s.j)]))
    slice, m = _resolved_temp!(e), _resolved_temp!(e)
    quote
        $(s.check)
        $slice = zeros($(s.T), size($(s.a), $(s.other)))
        for $m in 1:size($(s.a), $(s.other))
            $slice[$m] = $(_resolved_entry(D, s.a, s.j, m))
        end
        $slice
    end
end

# An input array that the program reads and writes only through indexed
# storage, replacing it with its own updated value, and may return, is copied
# once at entry and then written in place. No other quantity can hold the
# value a write replaces, so the copy per write (O(size) each, quadratic over
# a loop that fills the array) is not needed; native Julia reuses it likewise.
function _resolved_inplace(program, graph, prototypes)
    written, barred = Set{Symbol}(), Set{Symbol}()
    use(kernel, inputs, outputs) = if kernel isa _ReplaceSlice && length(outputs) == 1 &&
            only(outputs) === first(inputs) && first(inputs) ∉ Base.tail(inputs)
        push!(written, first(inputs))
        union!(barred, Base.tail(inputs))
    elseif kernel isa _ReadSlice && !isempty(inputs)
        union!(barred, Base.tail(inputs), outputs)
    else
        # A single-output non-slice call may initialize an array before slice
        # updates; copying that initial value once keeps inputs unaliased.
        union!(barred, inputs)
        length(outputs) == 1 || union!(barred, outputs)
    end
    visit(node::ResolvedSequence) = foreach(visit, node.instructions)
    visit(node::ResolvedCompute) = (q = graph.quantities[graph.index[node.quantity]];
        use(q.kernel, q.dependencies, (q.name,)))
    visit(node::ResolvedCall) = use(node.kernel, node.inputs, node.outputs)
    visit(node::ResolvedPublish) = union!(barred, node.destinations, node.sources)
    visit(node::ResolvedConst) = push!(barred, node.destination)
    visit(node::ResolvedPlaceholder) = nothing
    visit(node::ResolvedIf) = (push!(barred, node.condition); visit(node.yes); visit(node.no))
    visit(node::ResolvedRepeat) = (push!(barred, node.count); visit(node.body))
    visit(node::ResolvedPeelRepeat) = (push!(barred, node.count);
        foreach(visit, (node.first, node.body, node.finish, node.empty)))
    visit(node::ResolvedWhile) = (push!(barred, node.condition); visit(node.test); visit(node.body))
    visit(program.body)
    Set(n for n in setdiff(written, barred)
        if (proto = get(prototypes, n, nothing); proto isa AbstractArray && 1 <= ndims(proto) <= 2))
end

function _resolved_call_expr(e, k::_ReplaceSlice{D}, inputs) where D
    array, index, value = inputs
    s = _resolved_storage(e, k, array, index)
    if array in e.inplace
        v = _resolved_name(e, value)
        s.rank == 1 && return Expr(:block, s.check, :($(s.a)[$(s.j)] = $v))
        m = _resolved_temp!(e)
        return quote
            $(s.check)
            if length($v) != size($(s.a), $(s.other))
                throw(DimensionMismatch("replacement slice axes"))
            end
            for $m in 1:size($(s.a), $(s.other))
                $(_resolved_entry(D, s.a, s.j, m)) = $v[$m]
            end
        end
    end
    v, out = _resolved_name(e, value), _resolved_temp!(e)
    if s.rank == 1
        return quote
            $(s.check)
            $out = copy($(s.a))
            $out[$(s.j)] = $v
            $out
        end
    end
    m = _resolved_temp!(e)
    quote
        $(s.check)
        if length($v) != size($(s.a), $(s.other))
            throw(DimensionMismatch("replacement slice axes"))
        end
        $out = copy($(s.a))
        for $m in 1:size($(s.a), $(s.other))
            $(_resolved_entry(D, out, s.j, m)) = $v[$m]
        end
        $out
    end
end

function _resolved_kernel_expr(e, node::ResolvedSequence)
    Expr(:block, (_resolved_kernel_expr(e, n) for n in node.instructions)...)
end
_resolved_writes_inplace(e, kernel, outputs) =
    kernel isa _ReplaceSlice && length(outputs) == 1 && only(outputs) in e.inplace
function _resolved_kernel_expr(e, node::ResolvedCompute)
    q = e.graph.quantities[e.graph.index[node.quantity]]
    call = _resolved_call_expr(e, q.kernel, q.dependencies)
    _resolved_writes_inplace(e, q.kernel, (q.name,)) && return call
    rhs = q.name in e.inplace && !(q.kernel isa _ReadSlice) ? :(copy($call)) : call
    Expr(:(=), _resolved_name(e, q.name), rhs)
end
function _resolved_kernel_expr(e, node::ResolvedCall)
    call = _resolved_call_expr(e, node.kernel, node.inputs)
    _resolved_writes_inplace(e, node.kernel, node.outputs) && return call
    if length(node.outputs) == 1
        out = only(node.outputs)
        rhs = out in e.inplace && !(node.kernel isa _ReadSlice) ? :(copy($call)) : call
        return Expr(:(=), _resolved_name(e, out), rhs)
    end
    lhs = Expr(:tuple, _resolved_names(e, node.outputs)...)
    Expr(:(=), lhs, call)
end
function _resolved_kernel_expr(e, node::ResolvedPublish)
    # Evaluate every source before any destination changes, including cycles.
    saved = map(_ -> _resolved_temp!(e), node.sources)
    Expr(:block,
        (Expr(:(=), t, _resolved_name(e, n)) for (t,n) in zip(saved,node.sources))...,
        (Expr(:(=), _resolved_name(e,n), t) for (n,t) in zip(node.destinations,saved))...)
end
_resolved_kernel_expr(e, node::ResolvedConst) =
    Expr(:(=), _resolved_name(e,node.destination), node.value)

# A runtime-cache slot that is unavailable at entry is written before any
# read. It only needs a value of the right type; arrays start empty, so the
# emitted source does not depend on the prototype's dimensions.
_resolved_placeholder(x::Union{Bool,Integer,AbstractFloat}) = zero(x)
_resolved_placeholder(x::AbstractArray{T,N}) where {T,N} = :(zeros($T, $(ntuple(_ -> 0, N)...)))
_resolved_placeholder(x::Tuple) = Expr(:tuple, map(_resolved_placeholder, x)...)
_resolved_placeholder(x::NamedTuple) =
    Expr(:tuple, (Expr(:(=), n, _resolved_placeholder(v)) for (n, v) in pairs(x))...)
_resolved_placeholder(x) = throw(ArgumentError(
    "resolved_kernel cannot reserve runtime cache storage of type $(typeof(x))"))
function _resolved_kernel_expr(e, node::ResolvedPlaceholder)
    haskey(e.prototypes, node.destination) || throw(ArgumentError(
        "runtime cache storage for $(node.destination) needs a prototype; no recipe is evaluated to infer it"))
    Expr(:(=), _resolved_name(e, node.destination), _resolved_placeholder(e.prototypes[node.destination]))
end
function _resolved_kernel_expr(e, node::ResolvedIf)
    Expr(:if, _resolved_name(e,node.condition), _resolved_kernel_expr(e,node.yes),
        _resolved_kernel_expr(e,node.no))
end

function _resolved_loop(e, node, count, lower)
    iteration = _resolved_temp!(e)
    body = _resolved_kernel_expr(e, node.body)
    if node.index !== nothing
        pushfirst!(body.args, Expr(:(=), _resolved_name(e,node.index), iteration))
    end
    Expr(:for, Expr(:(=), iteration, Expr(:call, :(:), lower, count)), body)
end
function _resolved_count(e, node, count)
    e.prototypes[node.count] isa Integer || throw(ArgumentError(
        "repeat count must be a scalar integer: $(node.count)"))
    value = _resolved_name(e, node.count)
    quote
        $count = $value
        if $count < 0
            throw(ArgumentError("repeat count must be nonnegative"))
        end
    end
end
function _resolved_kernel_expr(e, node::ResolvedRepeat)
    count = _resolved_temp!(e)
    Expr(:block, _resolved_count(e,node,count), _resolved_loop(e,node,count,1))
end
function _resolved_kernel_expr(e, node::ResolvedPeelRepeat)
    count = _resolved_temp!(e)
    positive = Expr(:block)
    node.index === nothing || push!(positive.args, Expr(:(=), _resolved_name(e,node.index), 1))
    append!(positive.args, [_resolved_kernel_expr(e,node.first), _resolved_loop(e,node,count,2),
        _resolved_kernel_expr(e,node.finish)])
    Expr(:block, _resolved_count(e,node,count),
        Expr(:if, :($count > 0), positive, _resolved_kernel_expr(e,node.empty)))
end
function _resolved_kernel_expr(e, node::ResolvedWhile)
    test = _resolved_kernel_expr(e,node.test)
    body = _resolved_kernel_expr(e,node.body)
    push!(body.args, test)
    Expr(:block, test, Expr(:while, _resolved_name(e,node.condition), body))
end

"""
    resolved_kernel(program, prototypes; bindings=(;), outputs=program.outputs, output_names=outputs)

Lower a resolved method to one RK `KernelSpec`, preserving its ordered calls,
parallel publications, branches, loops, indexed storage and runtime-cache
slots. The kernel's positional inputs follow `program.inputs` and keep their
quantity names. Its sole WANT `result` is the selected output, or a named tuple
of all selected outputs in order, whose fields are named by `output_names`
(one distinct name per output, by position). `prototypes` supplies types,
never numerical constants or fixed array sizes; indexed storage and
runtime-cache slots need one for their array or value. Construction never calls a model or runs the
method.

Every black-box operation must be closed over an explicit `PureKernel` in
`bindings`, keyed by its binding name; a method built from `PureKernel`s
needs none. RK's backend determines which resulting types and operations can
be emitted. `MappedKernel` is not lowered yet.

Experimental: see `benchmark/c_emission/README.md` for the validated scope.
"""
function resolved_kernel(program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple=(;), outputs=program.outputs, output_names=outputs)
    graph = _resolved_storage_graph(program)
    prototypes = merge((; program.graph.implicit...), (; (n => false for n in program.cache_flags)...), prototypes)
    outputs = outputs isa Symbol ? (outputs,) : Tuple(outputs)
    output_names = output_names isa Symbol ? (output_names,) : Tuple(output_names)
    isempty(outputs) && throw(ArgumentError("resolved_kernel needs at least one output"))
    all(n -> n in program.outputs, outputs) || throw(ArgumentError(
        "select only outputs present in the resolved method"))
    length(output_names) == length(outputs) && all(n -> n isa Symbol, output_names) &&
        allunique(output_names) || throw(ArgumentError(
            "output_names must give one distinct name for each selected output"))
    names = Dict(q.name => Symbol(:value_, i) for (i,q) in enumerate(graph.quantities))
    for n in program.inputs
        names[n] = _resolved_port_name(n)
    end
    scope = Module(:RKMResolvedKernel)
    e = _ResolvedKernelEmitter(program, graph, scope, names, bindings, prototypes, IdDict{Any,Symbol}(), 0,
        _resolved_inplace(program, graph, prototypes))
    args = map(program.inputs) do n
        haskey(prototypes,n) || throw(ArgumentError("missing input prototype $n"))
        Expr(:(::), n, typeof(prototypes[n]))
    end
    # The one copy of an array written in place is a local: RK keeps an
    # input port borrowed even when it is rebound.
    copies = map(filter(n -> n in e.inplace, collect(program.inputs))) do n
        names[n] = _resolved_temp!(e)
        :($(names[n]) = copy($n))
    end
    body = _resolved_kernel_expr(e,program.body)
    prepend!(body.args, copies)
    result = length(outputs) == 1 ? names[only(outputs)] :
        Expr(:tuple, (Expr(:(=), field, names[n]) for (field, n) in zip(output_names, outputs))...)
    push!(body.args, result)
    definition = Expr(:(=), Expr(:call, :method_kernel, args...),
        Expr(:block, Expr(:(=), :result, body)))
    Core.eval(scope, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), definition))
end

"""
    cpp_source(program::ResolvedMethod, prototypes; bindings=(;), outputs=program.outputs, output_names=outputs, name=:transition)

Emit a closed resolved method through RK's portable C++ backend. A single
scalar or vector output keeps `ReactiveKernels.cpp_source(runtime=:portable)`'s
pointer/length signature. Several outputs, or tuple and matrix inputs, use RK's
generated record ABI: `int name(const name_inputs*, name_outputs*)`, with input
fields `rk_<input>` in `program.inputs` order and the state in
`outputs.rk_result.rk_<name>`, one field per `output_names` entry in order.
A `SamplerTransition` passes its public output names, so a free update's
exported locals appear as `rk_<output>` as well. [`cpp_header`](@ref) gives
the matching C declarations. No native callback, RNG or sampler execution is
used during emission. Keep generated RKM source private.
"""
function cpp_source(program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple=(;), outputs=program.outputs, output_names=outputs, name=:transition)
    spec = resolved_kernel(program,prototypes; bindings,outputs,output_names)
    ReactiveKernels.cpp_source(spec; want=:result, runtime=:portable, name)
end

"""
    cpp_header(program::ResolvedMethod, prototypes; bindings=(;), outputs=program.outputs, output_names=outputs, name=:transition)

The C declarations for [`cpp_source`](@ref) with the same arguments.
"""
function cpp_header(program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple=(;), outputs=program.outputs, output_names=outputs, name=:transition)
    spec = resolved_kernel(program,prototypes; bindings,outputs,output_names)
    ReactiveKernels.cpp_header(spec; want=:result, runtime=:portable, name)
end
