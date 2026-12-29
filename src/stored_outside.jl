# Indexed writes that are stored outside every branch.
#
# Under `jax.vmap` a branch runs both of its arms and selects each of its
# results whole. A branch that writes one row of a large array then costs a
# select over that array, for every chain and at every level of branching. An
# array named in `stored_outside` is therefore not written inside a branch. The
# write notes its index and its row there, and one store follows the outermost
# branch:
#
#     if picked                      index = 1
#         rows[slot] = point         row = rows[index]
#     end                            if picked
#                                        index = slot
#                                        row = point
#                                    end
#                                    rows[index] = row
#
# The row read first is stored back unchanged when the branch writes nothing, so
# the store needs no condition, and the branch selects an index and a row. The
# array therefore holds at least one entry.
#
# This is the same program when, inside that outermost branch, the array has
# at most one indexed write on every path, nothing else writes it, and nothing
# reads it after the write. A loop inside the branch may not write it at all:
# its store would stay inside the branch. And the index is an `Int` and the row
# has the type and the size of the one it replaces: a store in its branch
# converts what it is given, and the store after the branch takes the index and
# the row as the branch noted them. A text for which this does not hold is
# refused, with the write named.

struct _StoredSlots
    index::Symbol
    value::Symbol
end

struct _StoredOutside
    source::MethodSource
    arrays::Set{Symbol}
    slots::Dict{Symbol,_StoredSlots}
    behind::Dict{Symbol,Set{Symbol}}
end

# The indexed write `array[index] = value` of an array that is stored outside.
_stored_write(p::_StoredOutside, x::Transition) = x.kernel isa _ReplaceSlice && length(x.outputs) == 1 &&
    only(x.outputs) in p.arrays && first(x.inputs) === only(x.outputs)
_stored_write(p::_StoredOutside, ::MethodInstruction) = false
# A local has the author's name in the build's table. A temporary has words there
# (`_said_local`) or only a slot such as `#call_12_1` (`_kernel_temps`).
function _stored_name(p, slot)
    name = get(p.source.build.said, slot, slot)
    name isa Symbol && Base.isidentifier(name) ? name : nothing
end
function _stored_text(p, x::Transition)
    index, value = _stored_name(p, x.inputs[2]), _stored_name(p, x.inputs[3])
    "the write of $(isnothing(value) ? "a computed value" : "`$value`") to `$(only(x.outputs))` at " *
        (isnothing(index) ? "a computed index" : "index `$index`")
end
_stored_refusal(array, text) = ArgumentError(
    "`$array` is stored outside its branch (`stored_outside`), but $text")

# What a read of `n` evaluates: `n`, and what its equation reads.
function _stored_behind(p::_StoredOutside, n::Symbol)
    get!(p.behind, n) do
        out = Set{Symbol}((n,))
        i = get(p.source.index, n, nothing)
        if !isnothing(i) && !isnothing(p.source.quantities[i].kernel)
            # Before the dependencies, so that a cycle of equations ends here.
            p.behind[n] = out
            foreach(m -> union!(out, _stored_behind(p, m)), p.source.quantities[i].dependencies)
        end
        out
    end
end

_stored_reads(x::Materialize) = (x.quantity,)
_stored_reads(x::Assign) = (x.source,)
_stored_reads(x::Transition) = x.inputs
_stored_reads(x::Union{Publish,CopyFields}) = x.sources
_stored_reads(x::Supply) = (x.joint, x.second)
_stored_reads(::SetValue) = ()
_stored_writes(::Materialize) = ()
_stored_writes(x::Union{Assign,SetValue}) = (x.destination,)
_stored_writes(x::Transition) = x.outputs
_stored_writes(x::Union{Publish,CopyFields}) = x.destinations
_stored_writes(x::Supply) = (x.quantity,)

function _stored_read!(p, written, names, reader)
    for n in names, (array, write) in written
        array in _stored_behind(p, n) || continue
        throw(_stored_refusal(array, "$(_stored_text(p, write)) takes effect only after the branch, " *
            "and $reader reads `$array` before that. Read it before the write, or after the branch"))
    end
end

# Whether `x` writes one of `arrays` anywhere.
_stored_touches(p, x::Sequence, arrays) = any(i -> _stored_touches(p, i, arrays), x.instructions)
_stored_touches(p, x::Choose, arrays) = _stored_touches(p, x.yes, arrays) || _stored_touches(p, x.no, arrays)
_stored_touches(p, x::Repeat, arrays) = x.index in arrays || _stored_touches(p, x.body, arrays)
_stored_touches(p, x::While, arrays) = _stored_touches(p, x.body, arrays) ||
    (!isnothing(x.test) && _stored_touches(p, x.test, arrays))
_stored_touches(p, x::MethodInstruction, arrays) = any(in(arrays), _stored_writes(x))

# The first indexed write of a stored array in `x`, to name in a refusal.
function _stored_first(p, x::MethodInstruction)
    found = Ref{Union{Nothing,Transition}}(nothing)
    _stored_each(p, x) do write
        isnothing(found[]) && (found[] = write)
    end
    found[]
end
_stored_each(f, p, x::Sequence) = foreach(i -> _stored_each(f, p, i), x.instructions)
_stored_each(f, p, x::Choose) = (_stored_each(f, p, x.yes); _stored_each(f, p, x.no))
_stored_each(f, p, x::Repeat) = _stored_each(f, p, x.body)
_stored_each(f, p, x::While) = (isnothing(x.test) || _stored_each(f, p, x.test); _stored_each(f, p, x.body))
_stored_each(f, p, x::MethodInstruction) = _stored_write(p, x) ? f(x) : nothing

# Follow the paths through an outermost branch. `written` holds, for each array,
# the write that some path to this point has made. `inside` are the arrays that
# the branch stores afterwards.
function _stored_check!(p, x::Sequence, written, inside)
    foreach(i -> _stored_check!(p, i, written, inside), x.instructions)
    written
end
function _stored_check!(p, x::Choose, written, inside)
    _stored_read!(p, written, (x.condition,), "the condition `$(x.condition)`")
    yes = _stored_check!(p, x.yes, copy(written), inside)
    no = _stored_check!(p, x.no, copy(written), inside)
    merge!(written, yes, no)
end
function _stored_loop!(p, x, written, inside)
    if _stored_touches(p, x, inside)
        write = _stored_first(p, x)
        array = isnothing(write) ? first(a for a in inside if _stored_touches(p, x, Set((a,)))) : only(write.outputs)
        text = isnothing(write) ? "a loop inside the branch assigns it" :
            "$(_stored_text(p, write)) is in a loop inside the branch, which can run it several times before the store"
        throw(_stored_refusal(array, "$text. Move the loop out of the branch, or leave `$array` out of `stored_outside`"))
    end
end
function _stored_check!(p, x::Repeat, written, inside)
    _stored_read!(p, written, (x.count,), "the loop count `$(x.count)`")
    _stored_loop!(p, x, written, inside)
    _stored_check!(p, x.body, written, inside)
end
function _stored_check!(p, x::While, written, inside)
    _stored_loop!(p, x, written, inside)
    isnothing(x.test) || _stored_check!(p, x.test, written, inside)
    _stored_read!(p, written, (x.condition,), "the loop condition `$(x.condition)`")
    _stored_check!(p, x.body, written, inside)
end
function _stored_check!(p, x::MethodInstruction, written, inside)
    if _stored_write(p, x)
        array = only(x.outputs)
        _stored_read!(p, written, Base.tail(x.inputs), _stored_text(p, x))
        haskey(written, array) && throw(_stored_refusal(array,
            "two writes to it can run before the store: $(_stored_text(p, written[array])) and $(_stored_text(p, x)). " *
            "Write it once on every path through the branch"))
        written[array] = x
        return written
    end
    reads, writes = _stored_reads(x), _stored_writes(x)
    isempty(reads) || _stored_read!(p, written, reads, isempty(writes) ? "a read of `$(join(reads, "`, `"))`" :
        "the statement that assigns `$(join(writes, "`, `"))`")
    for array in writes
        array in inside && throw(_stored_refusal(array,
            "the branch also assigns `$array` as a whole. Keep only indexed writes of it in the branch"))
    end
    written
end

function _stored_slots!(p, array)
    get!(p.slots, array) do
        _StoredSlots(_source_slot(p.source, Symbol("#stored_index_", array)),
            _source_slot(p.source, Symbol("#stored_value_", array)))
    end
end

# Inside the branch: the write notes its index and its value.
_stored_note(p, x::Sequence) = Sequence(MethodInstruction[_stored_note(p, i) for i in x.instructions])
_stored_note(p, x::Choose) = Choose(x.condition, _stored_note(p, x.yes), _stored_note(p, x.no))
function _stored_note(p, x::MethodInstruction)
    _stored_write(p, x) || return x
    array, index, value = only(x.outputs), x.inputs[2], x.inputs[3]
    slots = _stored_slots!(p, array)
    # A source of types alone has no layouts to compare.
    isnothing(p.source.layouts) &&
        return Sequence(_source_copy(p.source, slots.index, index), _source_copy(p.source, slots.value, value))
    # The two names of the build have a layout of their own: the index that of the first index, which is recorded
    # before any write is noted, and the value that of what a read of the array gives there (`_store_outside`). A
    # copy as `_source_copy` records it gives each side the layout of the other, so a write of another type was
    # refused by `_record_layout!` under one of the build's names or under the author's value, whichever rule
    # came first. Here the write gives its layout to the build's name alone, and one that differs is refused first,
    # by the write. What the value is must be known without the note, as it must where the write stands in its branch.
    layouts, read = p.source.layouts.values, _stored_read_kernel(x.kernel)
    _layout_rule!(p.source, (slots.index,), (index,)) do given
        at, noted = only(given), layouts[slots.index]
        typeof(at) === typeof(noted) || throw(_stored_refusal(array,
            "$(_stored_text(p, x)) has an index of type `$(typeof(at))`, and the index that is stored after the " *
            "branch is an `$(typeof(noted))`. Give the index as an `$(typeof(noted))`, or leave `$array` out of " *
            "`stored_outside`"))
        at
    end
    _layout_rule!(p.source, (slots.value,), (array, value)) do given
        whole, entry = given
        replaced = whole isa AbstractArray ? _slice_example(read, whole, layouts[slots.index]) : _unknown_layout
        # A vector whose entries are no plain numbers has no example of an entry. Then another write's is asked.
        replaced === _unknown_layout && (replaced = get(layouts, slots.value, entry))
        _same_layout(replaced, entry) || throw(_stored_refusal(array,
            "$(_stored_text(p, x)) gives $(_stored_kind(entry)), and what it replaces in `$array` is " *
            "$(_stored_kind(replaced)). Stored after the branch, the value is not converted. Give it that type" *
            (replaced isa AbstractArray ? " and size" : "") * " where it is written, or leave `$array` out of " *
            "`stored_outside`"))
        entry
    end
    Sequence(Assign(slots.index, index), Assign(slots.value, value))
end
# A layout in the words of a refusal: the type, and for an array its size.
_stored_kind(@nospecialize(x)) = "a value of type `$(typeof(x))`" * (x isa AbstractArray ? " and size $(size(x))" : "")

_stored_read_kernel(k::_ReplaceSlice{D}) where D = _ReadSlice{D}(k.origin)

# Outside every branch: a loop body, or the entry itself.
_store_outside(p, x::MethodInstruction) = x
_store_outside(p, x::Sequence) = Sequence(MethodInstruction[_store_outside(p, i) for i in x.instructions])
_store_outside(p, x::Repeat) = Repeat(x.count, _store_outside(p, x.body), x.index)
_store_outside(p, x::While) = While(x.condition, _store_outside(p, x.body),
    isnothing(x.test) ? nothing : _store_outside(p, x.test))
function _store_outside(p, x::Choose)
    kernels = Dict{Symbol,_ReplaceSlice}()
    _stored_each(p, x) do write
        array = only(write.outputs)
        kernel = get!(kernels, array, write.kernel)
        kernel == write.kernel || throw(_stored_refusal(array,
            "the branch writes it along two different axes or from two different first indices: $(_stored_text(p, write)) " *
            "differs from an earlier write. Write it the same way on every path"))
    end
    isempty(kernels) && return x
    inside = Set{Symbol}(keys(kernels))
    _stored_check!(p, x, Dict{Symbol,Transition}(), inside)
    before, after = MethodInstruction[], MethodInstruction[]
    for array in sort!(collect(inside))
        kernel, slots = kernels[array], _stored_slots!(p, array)
        push!(before, _source_literal(p.source, slots.index, kernel.origin))
        push!(before, _source_recipe(p.source, false, slots.value, _stored_read_kernel(kernel), (array, slots.index)))
        push!(after, _source_recipe(p.source, false, array, kernel, (array, slots.index, slots.value)))
    end
    Sequence(MethodInstruction[before; _stored_note(p, x); after])
end

# The bodies of a method with the indexed writes of `arrays` stored outside
# their branches.
function _store_outside!(ctx, bodies, @nospecialize(arrays::Tuple))
    isempty(arrays) && return bodies
    for n in arrays
        n isa Symbol && haskey(ctx.index, n) || throw(ArgumentError(
            "`stored_outside` names `$n`, which is no quantity of this method"))
    end
    p = _StoredOutside(ctx, Set{Symbol}(arrays), Dict{Symbol,_StoredSlots}(), Dict{Symbol,Set{Symbol}}())
    map!(body -> _store_outside(p, body), bodies, bodies)
end
