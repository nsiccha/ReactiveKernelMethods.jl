# Which banks of a prepared Julia method may hold the same array (snag prepared-transit-dd609b0c, follow-up 1).
#
# A name's value lives in its bank from the write that makes it until its last read. Two names whose values are
# never needed at the same time can therefore keep them in one array. They *interfere* when one is written while
# the other is still needed. At an instruction that writes `a`, `a` interferes with
#   - every name live after the instruction,
#   - the instruction's other results, and
#   - the instruction's own reads: a kernel may write its result while it still reads its arguments, as `into!`
#     bindings, gradient calls, `mul!` and inlined broadcasts do.
# The entry loads every input it reads at once, so the names live there interfere with one another. Loops and
# branches follow `resolve_liveness.jl`: the end of a loop body is followed by the next iteration or the exit, so a
# value carried around the back edge is live through the whole body.
#
# Interference is a property of names, not of arrays. A name that is read and written by one instruction stages
# the write in its spare and swaps the two (`_julia_writes!`), so while it is live both of its arrays hold its
# value or nothing anyone reads, and they are its alone. A name whose value is a borrowed argument or data leaf
# holds no bank array in that time, so the rule is conservative there.
#
# Nothing persists in a bank from one call to the next: every name the driver reads is written in the same call
# or is an entry input. A name that is live at the entry without being an input would read what the last call
# left in its bank, so it keeps its own array (`pinned`).
struct _BankInterference
    edges::Dict{Symbol,Set{Symbol}}
    # Each name's first write in program order: banks are assigned in this order.
    order::Dict{Symbol,Int}
    pinned::Set{Symbol}
end
_BankInterference() = _BankInterference(Dict{Symbol,Set{Symbol}}(), Dict{Symbol,Int}(), Set{Symbol}())

function _bank_edges!(x::_BankInterference, names, others)
    for a in names, b in others
        a === b && continue
        push!(get!(Set{Symbol}, x.edges, a), b)
        push!(get!(Set{Symbol}, x.edges, b), a)
    end
    nothing
end
_bank_conflicts(x::_BankInterference, name::Symbol) = get(x.edges, name, Set{Symbol}())

function _bank_order!(x::_BankInterference, node::ResolvedSequence, flows)
    foreach(child -> _bank_order!(x, child, flows), node.instructions)
end
_bank_order!(x::_BankInterference, node::ResolvedIf, flows) =
    (_bank_order!(x, node.yes, flows); _bank_order!(x, node.no, flows))
_bank_order!(x::_BankInterference, node::ResolvedRepeat, flows) = _bank_order!(x, node.body, flows)
_bank_order!(x::_BankInterference, node::ResolvedWhile, flows) =
    (_bank_order!(x, node.test, flows); _bank_order!(x, node.body, flows))
function _bank_order!(x::_BankInterference, node::ResolvedPeelRepeat, flows)
    for part in (node.empty, node.first, node.body, node.finish)
        _bank_order!(x, part, flows)
    end
end
function _bank_order!(x::_BankInterference, node::ResolvedInstruction, flows)
    for name in flows[node].defines
        get!(x.order, name, length(x.order) + 1)
    end
end

# Record what `node` adds, given the names live after it; return the names live before it.
function _bank_interference!(x::_BankInterference, flows, node::ResolvedSequence, live::Set{Symbol})
    for child in Iterators.reverse(node.instructions)
        live = _bank_interference!(x, flows, child, live)
    end
    live
end
function _bank_interference!(x::_BankInterference, flows, node::ResolvedInstruction, live::Set{Symbol})
    flow = flows[node]
    _bank_edges!(x, flow.defines, union(live, flow.uses, flow.defines))
    _live_in(flow, live)
end
function _bank_interference!(x::_BankInterference, flows, node::ResolvedIf, live::Set{Symbol})
    yes = _bank_interference!(x, flows, node.yes, live)
    no = _bank_interference!(x, flows, node.no, live)
    union(yes, no, (node.condition,))
end
_bank_index(node) = node.index === nothing ? Symbol[] : Symbol[node.index]
function _bank_interference!(x::_BankInterference, flows, node::ResolvedRepeat, live::Set{Symbol})
    index = _bank_index(node)
    # Live where each iteration starts and where the loop exits.
    head = union(live, setdiff(flows[node.body].uses, index))
    _bank_interference!(x, flows, node.body, head)
    _bank_edges!(x, index, head)
    union(head, (node.count,))
end
function _bank_interference!(x::_BankInterference, flows, node::ResolvedPeelRepeat, live::Set{Symbol})
    index = _bank_index(node)
    finish = _bank_interference!(x, flows, node.finish, live)
    # Live after `first` and after every `body`: another body, or `finish`.
    head = union(finish, setdiff(flows[node.body].uses, index))
    _bank_interference!(x, flows, node.body, head)
    first = _bank_interference!(x, flows, node.first, head)
    empty = _bank_interference!(x, flows, node.empty, live)
    _bank_edges!(x, index, union(head, first))
    union(setdiff(first, index), empty, (node.count,))
end
function _bank_interference!(x::_BankInterference, flows, node::ResolvedWhile, live::Set{Symbol})
    # Live before each test: on entry and after every body.
    head = _live_in(flows[node], live)
    tested = union(live, (node.condition,), _live_in(flows[node.body], head))
    _bank_interference!(x, flows, node.body, head)
    union(head, _bank_interference!(x, flows, node.test, tested))
end

function _bank_interference(graph::MethodGraph, program::ResolvedMethod)
    x = _BankInterference()
    flows = IdDict{ResolvedInstruction,_ValueFlow}()
    _flow!(flows, graph, program.body)
    _bank_order!(x, program.body, flows)
    entry = _bank_interference!(x, flows, program.body, Set{Symbol}(program.outputs))
    _bank_edges!(x, entry, entry)
    union!(x.pinned, setdiff(entry, program.inputs))
    x
end

# One array a name's bank holds, from the arrays already given to names it does not interfere with, by exact
# array type and axes. Records of arrays share leaf by leaf; a Cholesky factor keeps its own storage.
mutable struct _BankPool
    arrays::Dict{Any,Vector{Tuple{Any,Set{Symbol}}}}
    conflicts::Set{Symbol}
    name::Symbol
end
function _bank_pooled!(pool::_BankPool, @nospecialize(proto))
    if proto isa AbstractArray
        held = get!(() -> Tuple{Any,Set{Symbol}}[], pool.arrays, (typeof(proto), axes(proto)))
        for (array, names) in held
            pool.name in names && continue
            any(in(pool.conflicts), names) && continue
            push!(names, pool.name)
            return array
        end
        array = _julia_buffer(proto)
        push!(held, (array, Set{Symbol}((pool.name,))))
        return array
    end
    proto isa _JuliaProduct || return _julia_buffer(proto)
    _julia_map_fields(leaf -> _bank_pooled!(pool, leaf), proto)
end
