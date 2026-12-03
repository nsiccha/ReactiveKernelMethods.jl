# For a region with live-out L, the values needed at entry are
# uses ∪ (L ∖ defines). Distinguish guaranteed definitions from possible writes:
# an untouched arm can have to forward a value that the other arm replaces.
struct _ValueFlow
    uses::Set{Symbol}
    defines::Set{Symbol}
    writes::Set{Symbol}
end
_ValueFlow(uses, defines) = _ValueFlow(Set{Symbol}(uses), Set{Symbol}(defines), Set{Symbol}(defines))
_live_in(flow, live_out) = union(flow.uses, setdiff(live_out, flow.defines))

_value_flow(g, x::ResolvedCompute, _) = _ValueFlow(dependencies(g, x.quantity), (x.quantity,))
_value_flow(g, x::ResolvedCall, _) = _ValueFlow(x.inputs, x.outputs)
_value_flow(g, x::ResolvedPublish, _) = _ValueFlow(x.sources, x.destinations)
_value_flow(g, x::ResolvedConst, _) = _ValueFlow((), (x.destination,))
_value_flow(g, x::ResolvedPlaceholder, _) = _ValueFlow((), (x.destination,))

function _append_flow!(flow, part)
    union!(flow.uses, setdiff(part.uses, flow.defines))
    union!(flow.defines, part.defines)
    union!(flow.writes, part.writes)
    flow
end

function _value_flow(g, x::ResolvedSequence, flows)
    flow = _ValueFlow((), ())
    for child in x.instructions
        _append_flow!(flow, _flow!(flows, g, child))
    end
    flow
end

function _value_flow(g, x::ResolvedIf, flows)
    yes = _flow!(flows, g, x.yes)
    no = _flow!(flows, g, x.no)
    _ValueFlow(union(yes.uses, no.uses, (x.condition,)), intersect(yes.defines, no.defines),
        union(yes.writes, no.writes))
end

function _value_flow(g, x::ResolvedRepeat, flows)
    body = _flow!(flows, g, x.body)
    index = x.index === nothing ? () : (x.index,)
    # The index is set before each body, and zero trips define no value.
    _ValueFlow(union(setdiff(body.uses, index), (x.count,)), Set{Symbol}(), union(body.writes, index))
end

function _value_flow(g, x::ResolvedPeelRepeat, flows)
    index = x.index === nothing ? () : (x.index,)
    empty = _flow!(flows, g, x.empty)
    positive = _ValueFlow((), index)
    _append_flow!(positive, _flow!(flows, g, x.first))
    body = _flow!(flows, g, x.body)
    rest = _ValueFlow(setdiff(body.uses, index), Set{Symbol}(), union(body.writes, index))
    _append_flow!(positive, rest)
    _append_flow!(positive, _flow!(flows, g, x.finish))
    _ValueFlow(union(positive.uses, empty.uses, (x.count,)), intersect(positive.defines, empty.defines),
        union(positive.writes, empty.writes))
end

function _value_flow(g, x::ResolvedWhile, flows)
    test = _flow!(flows, g, x.test)
    body = _flow!(flows, g, x.body)
    # Even on a false entry, the test runs. For a backedge, uses not
    # supplied by the test must already be available at the head.
    _ValueFlow(_live_in(test, union(body.uses, (x.condition,))), test.defines,
        union(test.writes, body.writes))
end

function _flow!(flows, graph, node)
    flows[node] = _value_flow(graph, node, flows)
end

_ordered_values(g, names) = Tuple(sort!(collect(names); by=n -> g.index[n]))
_live_node(g, node, live, flows) = node

function _live_node(g, x::ResolvedSequence, live, flows)
    result = similar(x.instructions)
    for i in reverse(eachindex(result))
        node = x.instructions[i]
        result[i] = _live_node(g, node, live, flows)
        live = _live_in(flows[node], live)
    end
    ResolvedSequence(result)
end

function _live_node(g, x::ResolvedIf, live, flows)
    merged = intersect(flows[x].writes, live)
    ResolvedIf(x.condition, _live_node(g, x.yes, live, flows), _live_node(g, x.no, live, flows),
        _ordered_values(g, merged))
end

function _live_node(g, x::ResolvedRepeat, live, flows)
    # The bound itself is captured once; only ordinary reads of that name
    # in the body or on exit can make it part of the carry.
    index = x.index === nothing ? () : (x.index,)
    head = union(live, setdiff(flows[x.body].uses, index))
    ResolvedRepeat(x.count, x.index, _live_node(g, x.body, head, flows),
        _ordered_values(g, intersect(flows[x].writes, head)))
end

function _live_node(g, x::ResolvedPeelRepeat, live, flows)
    index = x.index === nothing ? () : (x.index,)
    body = flows[x.body]
    head = union(_live_in(flows[x.finish], live), setdiff(body.uses, index))
    carried = _ordered_values(g, intersect(union(body.writes, index), head))
    merged = _ordered_values(g, intersect(flows[x].writes, live))
    ResolvedPeelRepeat(x.count, x.index, _live_node(g, x.first, head, flows),
        _live_node(g, x.body, head, flows), carried, _live_node(g, x.empty, live, flows),
        _live_node(g, x.finish, live, flows), merged)
end

function _live_node(g, x::ResolvedWhile, live, flows)
    head = _live_in(flows[x], live)
    tested = union(live, (x.condition,), _live_in(flows[x.body], head))
    # A tuple-carry emitter runs the test once before the loop, then after
    # each body. Carry both the inputs to the next test and its live results.
    ResolvedWhile(_live_node(g, x.test, tested, flows), x.condition, _live_node(g, x.body, head, flows),
        _ordered_values(g, intersect(flows[x].writes, union(tested, head))))
end

function _resolve_liveness(g, body, outputs)
    flows = IdDict{ResolvedInstruction,_ValueFlow}()
    _flow!(flows, g, body)
    _live_node(g, body, Set{Symbol}(outputs), flows)
end
