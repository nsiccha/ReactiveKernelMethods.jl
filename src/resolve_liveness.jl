# For a region with live-out L, the values needed at entry are
# uses ∪ (L ∖ defines). Distinguish guaranteed definitions from possible writes:
# an untouched arm can have to forward a value that the other arm replaces.
struct _ValueFlow
    uses::Set{Symbol}
    defines::Set{Symbol}
    writes::Set{Symbol}
end
# One method for every count of names (the rule at the head of bindings.jl). A tuple of names goes into its
# set as a vector, from which `Set{Symbol}` makes the set it makes from the tuple: it reserves by the length
# and then takes the names in order, whatever holds them.
Base.@nospecializeinfer _name_set(@nospecialize(names)) =
    Set{Symbol}(names isa Tuple{Vararg{Symbol}} ? _julia_names(names) : names)
Base.@nospecializeinfer _ValueFlow(@nospecialize(uses), @nospecialize(defines)) =
    _ValueFlow(_name_set(uses), _name_set(defines), _name_set(defines))
_live_in(flow, live_out) = union(flow.uses, setdiff(live_out, flow.defines))

_value_flow(g, x::_ResolvedCalling, _) = (call = _resolved_call(g, x); _ValueFlow(call.inputs, call.outputs))
_value_flow(g, x::ResolvedPublish, _) = _ValueFlow(x.sources, x.destinations)
_value_flow(g, x::ResolvedConst, _) = _ValueFlow((), (x.destination,))
_value_flow(g, x::ResolvedPlaceholder, _) = _ValueFlow(isnothing(x.like) ? () : (x.like,), (x.destination,))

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

# Data that a caller declares for a run (`prepare_julia(...; data)`,
# `jax_source(...; data)`) stays the same for every call of the run, so no
# instruction of the method writes a declared input. `flow` is the flow of the
# body that a target writes out, and `flow.writes` holds every name that one
# of its instructions writes, in whichever arm of a branch or pass of a loop.
# Each target that takes declared data refuses here, so that all of them
# refuse the same methods with the same words.
function _refuse_assigned_data(program::ResolvedMethod, data::Set{Symbol}, flow::_ValueFlow)
    for name in _julia_names(program.inputs)
        name in data && name in flow.writes && throw(ArgumentError(
            "data input $name is assigned by the method; data stays the same for every call of a run"))
    end
    nothing
end

function _is_dead_literal_compute(g, x::ResolvedCompute, live)
    x.quantity in live && return false
    q = g.quantities[g.index[x.quantity]]
    q.kernel isa PureKernel || return false
    spec = q.kernel.spec
    # A kernel's graph is read as a field; a specification of another kind is read as before (`_const_bool_recipe`).
    recipes = (spec isa ReactiveKernels.KernelSpec ? getfield(spec, :graph) : spec.graph).recipes
    length(recipes) == 1 && only(recipes).source isa Union{Bool,Number}
end

_ordered_values(g, names) = Tuple(sort!(collect(names); by=n -> g.index[n]))
_live_node(g, node, live, flows, changed) = node

function _live_node(g, x::ResolvedSequence, live, flows, changed)
    kept = ResolvedInstruction[]
    for i in reverse(eachindex(x.instructions))
        node = x.instructions[i]
        if (node isa ResolvedConst || node isa ResolvedPlaceholder) && node.destination ∉ live
            changed[] = true
            continue
        elseif node isa ResolvedCompute && _is_dead_literal_compute(g, node, live)
            changed[] = true
            continue
        elseif node isa ResolvedPublish
            lanes = [k for k in eachindex(node.destinations)
                     if node.destinations[k] in live && node.destinations[k] !== node.sources[k]]
            if length(lanes) != length(node.destinations)
                changed[] = true
            end
            if isempty(lanes)
                continue
            end
            pruned = length(lanes) == length(node.destinations) ? node :
                ResolvedPublish(Tuple(node.destinations[lanes]), Tuple(node.sources[lanes]))
            push!(kept, pruned)
            live = union(Set{Symbol}(pruned.sources), setdiff(live, pruned.destinations))
            continue
        end
        rewritten = _live_node(g, node, live, flows, changed)
        if rewritten isa ResolvedIf && isempty(rewritten.merged) &&
                isempty(rewritten.yes.instructions) && isempty(rewritten.no.instructions)
            changed[] = true
            continue
        end
        push!(kept, rewritten)
        live = _live_in(_flow!(flows, g, rewritten), live)
    end
    reverse!(kept)
    ResolvedSequence(kept)
end

function _live_node(g, x::ResolvedIf, live, flows, changed)
    yes = _live_node(g, x.yes, live, flows, changed)
    no = _live_node(g, x.no, live, flows, changed)
    writes = union(_flow!(flows, g, yes).writes, _flow!(flows, g, no).writes)
    merged = _ordered_values(g, intersect(writes, live))
    merged != x.merged && (changed[] = true)
    ResolvedIf(x.condition, yes, no, merged)
end

function _live_node(g, x::ResolvedRepeat, live, flows, changed)
    # The bound itself is captured once; only ordinary reads of that name
    # in the body or on exit can make it part of the carry.
    index = x.index === nothing ? () : (x.index,)
    head = union(live, setdiff(flows[x.body].uses, index))
    body = _live_node(g, x.body, head, flows, changed)
    carried = _ordered_values(g, intersect(union(_flow!(flows, g, body).writes, index), head))
    carried != x.carried && (changed[] = true)
    ResolvedRepeat(x.count, x.index, body, carried)
end

function _live_node(g, x::ResolvedPeelRepeat, live, flows, changed)
    index = x.index === nothing ? () : (x.index,)
    finish = _live_node(g, x.finish, live, flows, changed)
    finish_flow = _flow!(flows, g, finish)
    head = union(_live_in(finish_flow, live), setdiff(flows[x.body].uses, index))
    body = _live_node(g, x.body, head, flows, changed)
    body_flow = _flow!(flows, g, body)
    first_arm = _live_node(g, x.first, head, flows, changed)
    empty_arm = _live_node(g, x.empty, live, flows, changed)
    carried = _ordered_values(g, intersect(union(body_flow.writes, index), head))
    all_writes = union(_flow!(flows, g, first_arm).writes, body_flow.writes, index,
        finish_flow.writes, _flow!(flows, g, empty_arm).writes)
    merged = _ordered_values(g, intersect(all_writes, live))
    (carried != x.carried || merged != x.merged) && (changed[] = true)
    ResolvedPeelRepeat(x.count, x.index, first_arm, body, carried, empty_arm, finish, merged)
end

function _live_node(g, x::ResolvedWhile, live, flows, changed)
    head = _live_in(flows[x], live)
    tested = union(live, (x.condition,), _live_in(flows[x.body], head))
    # A tuple-carry emitter runs the test once before the loop, then after
    # each body. Carry both the inputs to the next test and its live results.
    test = _live_node(g, x.test, tested, flows, changed)
    body = _live_node(g, x.body, head, flows, changed)
    writes = union(_flow!(flows, g, test).writes, _flow!(flows, g, body).writes)
    carried = _ordered_values(g, intersect(writes, union(tested, head)))
    carried != x.carried && (changed[] = true)
    ResolvedWhile(test, x.condition, body, carried)
end

function _resolve_liveness(g, body, outputs)
    target = Set{Symbol}(outputs)
    while true
        changed = Ref(false)
        flows = IdDict{ResolvedInstruction,_ValueFlow}()
        _flow!(flows, g, body)
        next = _live_node(g, body, target, flows, changed)
        changed[] || return next
        body = next
    end
end
