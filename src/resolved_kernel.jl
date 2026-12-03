# Re-express a resolved schedule as one structured RK recipe. Numerical
# equations stay in their original child graphs; RK owns their lowering,
# temporaries, error handling and exported ABI. No sampler arithmetic lives here.
mutable struct _ResolvedKernelEmitter
    program::ResolvedMethod
    scope::Module
    names::Dict{Symbol,Symbol}
    bindings::NamedTuple
    prototypes::NamedTuple
    children::IdDict{Any,Symbol}
    serial::Int
end

function _resolved_temp!(e)
    e.serial += 1
    Symbol(:temporary_, e.serial)
end
_resolved_name(e, n) = e.names[n]
_resolved_names(e, ns) = map(n -> _resolved_name(e, n), ns)

function _resolved_child!(e, k::PureKernel)
    get!(e.children, k) do
        # A fresh boundary over the same graph retains PureKernel's exact
        # ordered HAVE/WANT cut, without mutating its specification.
        spec = k.spec
        wants = k.want isa Symbol ? [k.want] : collect(k.want)
        child = ReactiveKernels.KernelSpec(spec.graph, spec.ports,
            spec.port_order, collect(k.have), wants)
        name = Symbol(:child_, length(e.children) + 1)
        Core.eval(e.scope, :(const $name = $(QuoteNode(child))))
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
_resolved_call_expr(e, k::_IndexedStorage, inputs) = throw(ArgumentError(
    "resolved_kernel does not yet lower indexed storage; preserve its axes, origin and ownership contract in RK"))
_resolved_call_expr(e, k::MappedKernel, inputs) = throw(ArgumentError(
    "resolved_kernel does not yet lower MappedKernel; retain its mapped axes in RK before C emission"))

function _resolved_kernel_expr(e, node::ResolvedSequence)
    Expr(:block, (_resolved_kernel_expr(e, n) for n in node.instructions)...)
end
function _resolved_kernel_expr(e, node::ResolvedCompute)
    q = e.program.graph.quantities[e.program.graph.index[node.quantity]]
    Expr(:(=), _resolved_name(e, q.name), _resolved_call_expr(e, q.kernel, q.dependencies))
end
function _resolved_kernel_expr(e, node::ResolvedCall)
    lhs = length(node.outputs) == 1 ? _resolved_name(e, only(node.outputs)) :
        Expr(:tuple, _resolved_names(e, node.outputs)...)
    Expr(:(=), lhs, _resolved_call_expr(e, node.kernel, node.inputs))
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
    resolved_kernel(program, prototypes; bindings=(;), outputs=program.outputs)

Lower a resolved method to one RK `KernelSpec`, preserving its ordered calls,
parallel publications, branches and loops. The kernel's positional inputs
follow `program.inputs`; its sole `result` is the selected output, or a tuple
for multiple outputs. `prototypes` supplies types, never numerical constants
or fixed array sizes. Construction never calls a model or runs the method.

Every black-box operation must be closed over an explicit `PureKernel` in
`bindings`, keyed by its binding name. RK's backend determines which resulting
types and operations can be emitted. In particular its current portable C ABI
cannot return the full multi-output NUTS state.

Experimental: this path is not yet accepted. RK child-call composition after
local mutation currently reads stale inputs; counted-loop rejection and
aggregate state also need backend support. See `benchmark/c_emission/README.md`.
"""
function resolved_kernel(program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple=(;), outputs=program.outputs)
    prototypes = merge((; program.graph.implicit...), prototypes)
    outputs = outputs isa Symbol ? (outputs,) : Tuple(outputs)
    isempty(outputs) && throw(ArgumentError("resolved_kernel needs at least one output"))
    all(n -> n in program.outputs, outputs) || throw(ArgumentError(
        "select only outputs present in the resolved method"))
    names = Dict(q.name => Symbol(:value_, i) for (i,q) in enumerate(program.graph.quantities))
    scope = Module(:RKMResolvedKernel)
    e = _ResolvedKernelEmitter(program, scope, names, bindings, prototypes, IdDict{Any,Symbol}(), 0)
    args = map(program.inputs) do n
        haskey(prototypes,n) || throw(ArgumentError("missing input prototype $n"))
        Expr(:(::), names[n], typeof(prototypes[n]))
    end
    body = _resolved_kernel_expr(e,program.body)
    result = length(outputs) == 1 ? names[only(outputs)] : Expr(:tuple, _resolved_names(e,outputs)...)
    push!(body.args, result)
    definition = Expr(:(=), Expr(:call, :method_kernel, args...),
        Expr(:block, Expr(:(=), :result, body)))
    Core.eval(scope, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), definition))
end

"""
    cpp_source(program::ResolvedMethod, prototypes; bindings=(;), outputs=program.outputs, name=:transition)

Emit a closed resolved method through RK's portable C++ backend. The status
and pointer/length ABI is exactly `ReactiveKernels.cpp_source(runtime=:portable)`.
No native callback, RNG or sampler execution is used during emission. Current
RK output restrictions apply; selecting one output does not export a complete
sampler state. Keep generated RKM source private.
"""
function cpp_source(program::ResolvedMethod, prototypes::NamedTuple;
        bindings::NamedTuple=(;), outputs=program.outputs, name=:transition)
    spec = resolved_kernel(program,prototypes; bindings,outputs)
    ReactiveKernels.cpp_source(spec; want=:result, runtime=:portable, name)
end
