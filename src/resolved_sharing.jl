# Which arrays an emitted recipe writes in place, and which call outputs it
# copies so that it may.
#
# A program replaces an array by its own updated value: `a = replace(a, i, v)`.
# Emitted as a copy, each write costs O(size), so a loop that fills `a` is
# quadratic. Writing in place gives the same values when no other name that is
# read later holds the storage written.
#
# Every assignment of such an array other than its own updates is copied, so it
# starts out as the only holder of its storage. From there only a call or a
# publication that reads the array can lend that storage on: to an output that
# may be the array itself, a view of it or a record holding it. A loan matters
# only when the array is written while the loan is out and the borrower is read
# afterwards. The pass below follows the loans through the program and finds
# those reads. Where the borrower is a call's output, that output is copied
# once, at the call. A publication costs nothing, so where it is the borrower
# the array keeps its copy per write instead.

struct _ResolvedLoan
    array::Symbol
    site::ResolvedInstruction
    output::Symbol
end

struct _ResolvedSharing
    graph::MethodGraph
    prototypes::NamedTuple
    inplace::Set{Symbol}
    loans::Vector{_ResolvedLoan}
    # Keyed by instruction: equal calls at two places are one site, and copy alike.
    index::IdDict{ResolvedInstruction,Vector{Int}}
    copied::IdDict{ResolvedInstruction,Set{Symbol}}
    barred::Set{Symbol}
end
_ResolvedSharing(graph, prototypes, inplace) =
    _ResolvedSharing(graph, prototypes, inplace, _ResolvedLoan[], IdDict(), IdDict(), Set{Symbol}())

# The loans each name may hold, and whether the storage lent has been written
# since, so that the holder's value is gone.
const _ResolvedHeld = Dict{Tuple{Symbol,Int},Bool}

# A value of unknown type may hold an array. One without storage of its own, or
# whose arrays `copy` separates from every other holder, needs no bar.
_holds_storage(x, n) = !haskey(x.prototypes, n) || !isbitstype(typeof(x.prototypes[n]))
_copy_separates(v) = isbitstype(typeof(v))
_copy_separates(v::AbstractArray) = isbitstype(eltype(v))
_copy_separates(v::Union{Tuple,NamedTuple}) = all(_copy_separates, values(v))

_updates_array(kernel, inputs, outputs) = kernel isa _ReplaceSlice && outputs == (first(inputs),)
# Slices are read and replaced through fresh storage, unless their entries
# themselves hold arrays.
_lends(x, kernel, inputs) = !(kernel isa _IndexedStorage &&
    haskey(x.prototypes, first(inputs)) && _copy_separates(x.prototypes[first(inputs)]))

function _loan!(x, array, site, output)
    known = get!(Vector{Int}, x.index, site)
    for l in known
        x.loans[l].array === array && x.loans[l].output === output && return l
    end
    push!(x.loans, _ResolvedLoan(array, site, output))
    push!(known, length(x.loans))
    last(known)
end

# The borrower's value is needed after its storage was written.
function _recall!(x, l)
    loan = x.loans[l]
    if loan.site isa ResolvedPublish || !haskey(x.prototypes, loan.output) ||
            !_copy_separates(x.prototypes[loan.output])
        push!(x.barred, loan.array)
    else
        push!(get!(Set{Symbol}, x.copied, loan.site), loan.output)
    end
end
function _sharing_read!(x, held, name)
    for ((holder, l), written) in held
        holder === name && written && _recall!(x, l)
    end
end

# The loans `output` may hold after `site` computes it from `inputs`.
function _lent(x, held, site, inputs, output)
    _holds_storage(x, output) || return Int[]
    lent = [l for (holder, l) in keys(held) if holder in inputs]
    for n in inputs
        n in x.inplace && push!(lent, _loan!(x, n, site, output))
    end
    lent
end
function _assign!(x, held, outputs, lent)
    filter!(held) do ((holder, l), written)
        # An array written in place takes new storage here, so nothing writes
        # what it lent before; a value already overwritten stays lost.
        holder ∉ outputs && (written || x.loans[l].array ∉ outputs)
    end
    for (output, loans) in zip(outputs, lent), l in loans
        output in x.inplace || x.loans[l].array in outputs || (held[(output, l)] = false)
    end
end

function _sharing_call!(x, held, site, kernel, inputs, outputs)
    foreach(n -> _sharing_read!(x, held, n), inputs)
    if _updates_array(kernel, inputs, outputs) && first(inputs) in x.inplace
        array = first(inputs)
        for (holder, l) in collect(keys(held))
            x.loans[l].array === array || continue
            # The replacement is read entry by entry during the write.
            holder in Base.tail(inputs) && _recall!(x, l)
            held[(holder, l)] = true
        end
    else
        lent = _lends(x, kernel, inputs) ? [_lent(x, held, site, inputs, o) for o in outputs] :
            [Int[] for _ in outputs]
        _assign!(x, held, outputs, lent)
    end
    held
end

function _sharing!(x, held, node::ResolvedSequence)
    foreach(n -> _sharing!(x, held, n), node.instructions)
    held
end
function _sharing!(x, held, node::ResolvedCompute)
    q = x.graph.quantities[x.graph.index[node.quantity]]
    _sharing_call!(x, held, node, q.kernel, q.dependencies, (q.name,))
end
_sharing!(x, held, node::ResolvedCall) =
    _sharing_call!(x, held, node, node.kernel, node.inputs, node.outputs)
function _sharing!(x, held, node::ResolvedPublish)
    foreach(n -> _sharing_read!(x, held, n), node.sources)
    _assign!(x, held, node.destinations,
        [_lent(x, held, node, (s,), d) for (d, s) in zip(node.destinations, node.sources)])
    held
end
_sharing!(x, held, node::Union{ResolvedConst,ResolvedPlaceholder}) =
    (_assign!(x, held, (node.destination,), (Int[],)); held)

_merge_held!(a, b) = mergewith!(|, a, b)
# The state at a loop's head: before any pass, or after any number of them.
function _sharing_loop!(pass!, held)
    while true
        next = _merge_held!(pass!(copy(held)), held)
        next == held && return held
        _merge_held!(held, next)
    end
end
function _sharing!(x, held, node::ResolvedIf)
    other = _sharing!(x, copy(held), node.no)
    _merge_held!(_sharing!(x, held, node.yes), other)
end
_sharing!(x, held, node::ResolvedRepeat) =
    _sharing_loop!(h -> _sharing!(x, h, node.body), held)
function _sharing!(x, held, node::ResolvedPeelRepeat)
    empty = _sharing!(x, copy(held), node.empty)
    _sharing!(x, held, node.first)
    _sharing_loop!(h -> _sharing!(x, h, node.body), held)
    _merge_held!(_sharing!(x, held, node.finish), empty)
end
function _sharing!(x, held, node::ResolvedWhile)
    _sharing!(x, held, node.test)
    _sharing_loop!(h -> _sharing!(x, _sharing!(x, h, node.body), node.test), held)
end

# Arrays the program updates by slices, and names a scalar instruction or a
# publication assigns. A publication costs nothing, so the copy that would
# make its destination the only holder could cost more than it saves.
function _resolved_updates(program, graph)
    updated, published = Set{Symbol}(), Set{Symbol}()
    use(kernel, inputs, outputs) =
        _updates_array(kernel, inputs, outputs) && push!(updated, first(inputs))
    visit(node::ResolvedSequence) = foreach(visit, node.instructions)
    visit(node::ResolvedCompute) = (q = graph.quantities[graph.index[node.quantity]];
        use(q.kernel, q.dependencies, (q.name,)))
    visit(node::ResolvedCall) = use(node.kernel, node.inputs, node.outputs)
    visit(node::ResolvedPublish) = union!(published, node.destinations)
    visit(node::ResolvedConst) = push!(published, node.destination)
    visit(node::ResolvedPlaceholder) = nothing
    visit(node::ResolvedIf) = (visit(node.yes); visit(node.no))
    visit(node::ResolvedRepeat) = visit(node.body)
    visit(node::ResolvedPeelRepeat) = foreach(visit, (node.first, node.body, node.finish, node.empty))
    visit(node::ResolvedWhile) = (visit(node.test); visit(node.body))
    visit(program.body)
    setdiff(updated, published)
end

"""
    _resolved_inplace(program, graph, prototypes) -> (; inplace, copied)

The arrays whose slice updates the emitted recipe writes in place, and for each
instruction the outputs it must copy so that no later read sees those writes.
"""
function _resolved_inplace(program, graph, prototypes)
    inplace = Set(n for n in _resolved_updates(program, graph)
        if (v = get(prototypes, n, nothing); v isa AbstractArray && 1 <= ndims(v) <= 2 && _copy_separates(v)))
    while true
        x = _ResolvedSharing(graph, prototypes, inplace)
        held = _sharing!(x, _ResolvedHeld(), program.body)
        foreach(n -> _sharing_read!(x, held, n), program.outputs)
        isempty(x.barred) && return (; inplace, x.copied)
        # A barred array is assigned without a copy, so it may hold loans of
        # the others: follow them again.
        inplace = setdiff(inplace, x.barred)
    end
end
