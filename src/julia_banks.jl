# Give every name a closed interval in program order. A write and its reads
# touch the same point, even when a read is the last use of that value.
# Keep the entire span of repeated writes: the driver can rotate a name's
# bank and spare, and either can hold its value. This can forgo reuse in
# gaps between definitions, but needs no graph of simultaneously live pairs.
const _BankSpans = Dict{Symbol,UnitRange{Int}}

function _bank_touch!(spans, names, point)
    for name in names
        start = first(get(spans, name, point:point))
        spans[name] = start:point
    end
    point
end

function _bank_spans!(spans, flows, node::ResolvedInstruction, point)
    flow = flows[node]
    _bank_touch!(spans, flow.uses, point + 1)
    _bank_touch!(spans, flow.defines, point + 1)
end
function _bank_spans!(spans, flows, node::ResolvedSequence, point)
    for child in node.instructions
        point = _bank_spans!(spans, flows, child, point)
    end
    point
end
function _bank_spans!(spans, flows, node::ResolvedIf, point)
    _bank_touch!(spans, (node.condition,), point + 1)
    point = _bank_spans!(spans, flows, node.yes, point + 1)
    _bank_spans!(spans, flows, node.no, point)
end

# A read before a guaranteed definition can see the previous iteration's
# value. Extend it to the back edge even when its last read is early in the
# body. The counted loop's index is set anew before every iteration.
function _bank_iterations!(spans, flows, node, point)
    index = node.index
    isnothing(index) || _bank_touch!(spans, (index,), point + 1)
    point = _bank_spans!(spans, flows, node.body, point + 1)
    _bank_touch!(spans, (n for n in flows[node.body].uses if n !== index), point)
end
function _bank_spans!(spans, flows, node::ResolvedRepeat, point)
    _bank_touch!(spans, (node.count,), point + 1)
    _bank_iterations!(spans, flows, node, point + 1)
end
function _bank_spans!(spans, flows, node::ResolvedPeelRepeat, point)
    _bank_touch!(spans, (node.count,), point + 1)
    point = _bank_spans!(spans, flows, node.empty, point + 1)
    # The driver has the round once where the first one is the code of the later ones.
    if !_rounds_alike(node)
        isnothing(node.index) || _bank_touch!(spans, (node.index,), point + 1)
        point = _bank_spans!(spans, flows, node.first, point + 1)
    end
    point = _bank_iterations!(spans, flows, node, point)
    _bank_spans!(spans, flows, node.finish, point)
end
function _bank_spans!(spans, flows, node::ResolvedWhile, point)
    point = _bank_spans!(spans, flows, node.test, point)
    _bank_touch!(spans, (node.condition,), point + 1)
    point = _bank_spans!(spans, flows, node.body, point + 1)
    _bank_touch!(spans, flows[node].uses, point)
end

function _bank_spans(flows, program, live_entry, inputs)
    spans = _BankSpans()
    _bank_touch!(spans, live_entry, 0)
    point = _bank_spans!(spans, flows, program.body, 0)
    _bank_touch!(spans, program.outputs, point + 1)
    for name in live_entry
        # A non-input read before its first write needs its own array across calls.
        name in inputs || delete!(spans, name)
    end
    spans
end

# A free list per layout. Return a record's leaves under their original
# prototypes: similar(proto) need not have proto's concrete type.
const _BankPool = Dict{Any,Vector{Any}}
_bank_free!(pool, @nospecialize(proto)) = get!(Vector{Any}, pool, (typeof(proto), axes(proto)))
function _bank_pooled!(pool::_BankPool, @nospecialize(proto))
    if proto isa AbstractArray
        free = _bank_free!(pool, proto)
        return isempty(free) ? _julia_buffer(proto) : pop!(free)
    end
    proto isa _JuliaProduct || return _julia_buffer(proto)
    _julia_map_fields(leaf -> _bank_pooled!(pool, leaf), proto)
end
function _bank_release!(pool::_BankPool, @nospecialize(proto), @nospecialize(buffer))
    if proto isa AbstractArray
        push!(_bank_free!(pool, proto), buffer)
    elseif proto isa _JuliaProduct
        for i in 1:nfields(proto)
            _bank_release!(pool, getfield(proto, i), getfield(buffer, i))
        end
    end
    nothing
end

# Visit each bank at most twice. Release a bank only *after* its final
# instruction, so results, arguments and spares never alias within a call.
function _bank_assign!(storage, shared, p, spans)
    name(slot) = first(p.banks[p.locals[slot]])
    start(slot) = first(spans[name(slot)])
    stop(slot) = last(spans[name(slot)])
    ending = sort(shared; by=stop)
    pool = _BankPool()
    i = 1
    for slot in sort!(shared; by=start)
        while i <= length(ending) && stop(ending[i]) < start(slot)
            old = ending[i]
            _bank_release!(pool, p.prototypes[name(old)], storage[old])
            i += 1
        end
        storage[slot] = _bank_pooled!(pool, p.prototypes[name(slot)])
    end
end
