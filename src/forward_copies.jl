# Remove the copies that a program of many small functions makes. A function
# takes its arguments and returns its result by name, so a record that passes
# through several is copied at every step. After `b = a`, b is a until a write
# to either: read a instead, and drop the copies that nothing reads any more.
#
# `same[b] == a` says that b holds a's value at this point of the program.
struct _CopyForwarding
    graph::MethodGraph
    flows::IdDict{ResolvedInstruction,_ValueFlow}
    prototypes::Dict{Symbol,Any}
    data::Set{Symbol}
end

# Do two values of one type have arrays of the same axes? A record can hold data
# whose arrays hold arrays (ragged rows), which are borrowed as they are.
_same_axes(a, b) = true
_same_axes(a::AbstractArray, b::AbstractArray) = axes(a) == axes(b)
_same_axes(a::_DenseCholesky, b::_DenseCholesky) =
    a.uplo == b.uplo && a.info == b.info && _same_axes(a.factors, b.factors)
_same_axes(a::_JuliaProduct, b::_JuliaProduct) =
    all(i -> _same_axes(getfield(a, i), getfield(b, i)), 1:nfields(a))

# The driver borrows a data input's arrays, whose axes may differ from their
# prototype's, so its copies cost nothing and keep their names.
function _interchangeable(x, copy, original)
    original in x.data && return false
    a, b = get(x.prototypes, copy, nothing), get(x.prototypes, original, nothing)
    typeof(a) === typeof(b) && _same_axes(a, b)
end

_original(same, name) = get(same, name, name)
_originals(same, names) = Tuple(Symbol[_original(same, n) for n in names])
_forget!(same, names) = filter!(((copy, original),) -> copy ∉ names && original ∉ names, same)
_keep_common!(same, other) = filter!(((copy, original),) -> get(other, copy, nothing) === original, same)

_forward!(x, same, node::ResolvedSequence) =
    ResolvedSequence(ResolvedInstruction[_forward!(x, same, i) for i in node.instructions])

# Does a call replace one slice of the array it reads, under the array's name?
_updates_array(kernel, inputs, outputs) = kernel isa _ReplaceSlice && outputs == (first(inputs),)

function _forward!(x, same, node::_ResolvedCalling)
    call = _resolved_call(x.graph, node)
    inputs = _originals(same, call.inputs)
    # An array that takes one new entry is updated where it is.
    _updates_array(call.kernel, call.inputs, call.outputs) &&
        (inputs = (first(call.inputs), Base.tail(inputs)...))
    _forget!(same, call.outputs)
    inputs == call.inputs ? node : ResolvedCall(call.outputs, call.kernel, inputs)
end

function _forward!(x, same, node::ResolvedPublish)
    sources = _originals(same, node.sources)
    _forget!(same, node.destinations)
    for (copy, original) in zip(node.destinations, sources)
        original ∉ node.destinations && _interchangeable(x, copy, original) && (same[copy] = original)
    end
    ResolvedPublish(node.destinations, sources)
end

function _forward!(x, same, node::Union{ResolvedConst,ResolvedPlaceholder})
    _forget!(same, (node.destination,))
    node
end

function _forward!(x, same, node::ResolvedIf)
    condition = _original(same, node.condition)
    other = copy(same)
    yes, no = _forward!(x, same, node.yes), _forward!(x, other, node.no)
    _keep_common!(same, other)
    ResolvedIf(condition, yes, no, node.merged)
end

# Before every pass through a loop, only what the loop does not write is known.
function _forward!(x, same, node::ResolvedRepeat)
    count = _original(same, node.count)
    _forget!(same, x.flows[node].writes)
    ResolvedRepeat(count, node.index, _forward!(x, copy(same), node.body), node.carried)
end
function _forward!(x, same, node::ResolvedWhile)
    _forget!(same, x.flows[node].writes)
    test = _forward!(x, same, node.test)
    condition = _original(same, node.condition)
    ResolvedWhile(test, condition, _forward!(x, copy(same), node.body), node.carried)
end
# A first round that is the code of the later ones is forwarded as they are, by
# what holds before every round, and stays the same code.
function _forward!(x, same, node::ResolvedPeelRepeat)
    count = _original(same, node.count)
    index = isnothing(node.index) ? () : (node.index,)
    other = copy(same)
    empty = _forward!(x, other, node.empty)
    _forget!(same, index)
    alike = _rounds_alike(node)
    first_pass = alike ? node.first : _forward!(x, same, node.first)
    _forget!(same, index)
    _forget!(same, x.flows[node.body].writes)
    body = _forward!(x, copy(same), node.body)
    alike && (first_pass = body)
    finish = _forward!(x, same, node.finish)
    _keep_common!(same, other)
    ResolvedPeelRepeat(count, node.index, first_pass, body, node.carried, empty, finish, node.merged)
end

function _count_copies(body)
    copies = 0
    _each_instruction(i -> i isa ResolvedPublish && (copies += length(i.destinations)), body)
    copies
end

# A copy that goes can free the one before it, so repeat until none goes. A
# program without a needless copy is returned as it is.
function _without_needless_copies(graph, body, outputs, prototypes, data)
    copies = _count_copies(body)
    while copies > 0
        flows = IdDict{ResolvedInstruction,_ValueFlow}()
        _flow!(flows, graph, body)
        x = _CopyForwarding(graph, flows, prototypes, data)
        next = _resolve_liveness(graph, _forward!(x, Dict{Symbol,Symbol}(), body), outputs)
        left = _count_copies(next)
        left < copies || break
        body, copies = next, left
    end
    body
end
