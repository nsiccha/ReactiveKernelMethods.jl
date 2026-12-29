# The data that an emitted module is given once (`prepare_data`): their kinds, and what the module refuses.

const _NumPyNumber = Union{Bool,Base.BitInteger64,Float16,Float32,Float64,ComplexF32,ComplexF64}
# ReactiveKernels casts an integer of any other type to 64 bits.
_is_data_number(@nospecialize(T)) = T !== Union{} && (T <: _NumPyNumber && isconcretetype(T) || T <: Integer)
# What `_check_data` of the emitted module reads: the kind of data that are like an example of type `T`, as a Python
# literal. Numbers have a NumPy type and a number of axes, a record the kind of each field by its name, and a list of
# rows the kind of a row. A struct whose fields ReactiveKernels casts (`_record_struct`) has kinds as a record does,
# and takes no dictionary: the module reads it by the places of its fields. Nothing else is cast, and nothing is asked
# of it (`("any",)`). Numbers that a module of `float_type` holds in another type than the data's own name both. A
# struct among its own fields, such as a node of a tree, is asked once: `outer` has the structs that `T` is a part of.
_data_kind(@nospecialize(T), float_type=Float64, outer=()) =
    _is_data_number(T) ? _data_numbers(T, 0, float_type) :
    T in outer ? _ANY_DATA :
    ReactiveKernels._record_struct(T) ? _data_product_kind("struct", _data_field_kinds(T, float_type, (outer..., T))) :
    T <: AbstractArray ? _data_array_kind(T, eltype(T), float_type, outer) :
    T <: Tuple && isconcretetype(T) ?
        _data_product_kind("tuple", [_data_kind(F, float_type, outer) for F in fieldtypes(T)]) :
    T <: NamedTuple && isconcretetype(T) ? _data_product_kind("record", _data_field_kinds(T, float_type, outer)) :
    _ANY_DATA
const _ANY_DATA = "(\"any\",)"
_data_array_kind(@nospecialize(T), @nospecialize(E), float_type, outer) =
    _is_data_number(E) ? _data_numbers(E, something(_data_axes(T), "None"), float_type) :
    _data_axes(T) == 1 && isconcretetype(E) &&
        (E <: Union{AbstractArray,Tuple,NamedTuple} || ReactiveKernels._record_struct(E)) ?
        "(\"rows\", $(_data_kind(E, float_type, outer)))" : _ANY_DATA
# A field may be declared as an array without its number of axes, as `AbstractArray{Float64}` is.
_data_axes(@nospecialize(T)) = hasmethod(ndims, Tuple{Type{T}}) ? ndims(T) : nothing
_data_field_kinds(@nospecialize(T), float_type, outer) =
    ["($(_jax_name(name)), $(_data_kind(F, float_type, outer)))" for (name, F) in zip(fieldnames(T), fieldtypes(T))]
_data_product_kind(form, parts) = "(\"$form\", ($(join(parts, ", "))$(isempty(parts) ? "" : ",")))"
function _data_numbers(@nospecialize(T), axes, float_type)
    held = _held_type(T, float_type)
    "(\"numbers\", \"$(_numpy_type(T))\", $axes$(held === T ? "" : ", \"$(_numpy_type(held))\""))"
end
_numpy_type(@nospecialize(T)) = T <: Complex ? "complex$(8 * sizeof(T))" :
    T <: _NumPyNumber && isconcretetype(T) ? lowercase(string(nameof(T))) : "int64"
# ReactiveKernels casts a floating-point number to the module's type, and leaves a `Float32` one as it is.
_held_type(@nospecialize(T), float_type) = T <: Union{Integer,Float32,ComplexF32} ? T :
    T <: Complex ? Complex{float_type} : float_type

# The first entry of data of type `T` that holds a struct among that struct's own fields, or `nothing`. The strict rule
# asks for every entry, and such data have no last one.
function _data_in_itself(name::String, @nospecialize(T), outer=())
    T in outer && return name
    T isa DataType || return nothing
    if ReactiveKernels._record_struct(T) || T <: Union{Tuple,NamedTuple} && isconcretetype(T)
        for (field, F) in zip(fieldnames(T), fieldtypes(T))
            found = _data_in_itself(name * (field isa Int ? "[$field]" : ".$field"), F, (outer..., T))
            isnothing(found) || return found
        end
        return nothing
    end
    T <: AbstractArray ? _data_in_itself(name, eltype(T), outer) : nothing
end

# The line of `prepare_data` that asks `argument`, the data `name`, for `kind`.
_data_check_line(argument, name, kind, strict) =
    "$argument = _check_data($(_jax_name(name)), $argument, $kind$(strict ? "" : ", strict=False"))"

# The check of an emitted module's `prepare_data`, which runs before any kernel's own `prepare_data` is given the data.
#
# ReactiveKernels refuses a number that an integer or a `Bool` of a kernel does not hold, 1.5 for an `Int` for one. It
# has the kernel's own name for it, and the caller of the module may know the entry by another: `weigh(scale, counts)`
# for a kernel of `x` and `weights` would be refused for its `weights`. So this check asks for the same numbers and
# names the entry that the caller gave. It alone refuses a finite number that would be infinite in single precision, a
# complex number for a real one, an integer of more than 64 bits where a kernel takes any integer, and a record whose
# fields stand in another order. Text for an integer is left to the cast, which reads it or raises an error of NumPy's
# without a name.
#
# With `strict`, the rule of a method that was built with data of its own (`QuorumMethod`), a value has the names, the
# kinds of numbers and the numbers of axes of these data, in the words of `_data_fault` in `src/quorum.jl`. The module
# of a plain method knows the types that its kernels read and no more. It takes what the casts take, and refuses a value
# that a cast would change or that is read under another name.
#
# A module in single precision holds floating-point numbers in 32 bits, and both rules ask the data for that. What it
# rounds is taken, and so is a number that is too small for it and becomes zero, as the tail of a table does. A finite
# number that would be infinite is refused. JAX holds every number in 32 bits unless its 64-bit mode is on. The strict
# rule asks the data for that, too. A kernel of a plain method may read a large number on the host alone, so its module
# asks what a transition is handed (`_check_handed`). Every module asks that, because `prepare_data` also computes
# numbers.
#
# The check reads the data before the cast does. Rows that can be read only once, as a generator has them, are read into
# a list, and `_check_data` returns the data with it. The cast makes an array of each row when it is reached, so such a
# list holds copies (`_kept`): the next group of `itertools.groupby` ends the one before, and a reader of a file may
# fill one row anew.
const _JAX_DATA_CHECK = raw"""
import jax
import numpy as np
from collections.abc import Iterator, Mapping
from numbers import Number

def _counted(n, one, many):
    return f"{n} {one if n == 1 else many}"

def _data_type(value):
    sized = isinstance(value, (tuple, list, dict)) or np.ndim(value) > 0
    return f"of type {type(value).__name__}" + (f" with {_counted(len(value), 'entry', 'entries')}" if sized else "")

def _other_data(fault):
    return ValueError(f"{fault} in the data that the method was built with. Other data of a model have the same "
                      "names, kinds of numbers and numbers of axes, and any lengths")

def _check_data(name, value, kind, strict=True):
    # Refuse a `value` that is no data of `kind`, or without `strict` one that a cast to `kind` would change. Return
    # it, with rows that can be read only once in a list.
    form = kind[0]
    if form == "numbers":
        if strict or not isinstance(value, jax.core.Tracer):
            _check_numbers(name, np.asarray(value), np.dtype(kind[1]), kind[2],
                           np.dtype(kind[3] if kind[3:] else kind[1]), strict)
    if form == "numbers":
        return value
    if form == "any":
        return _kept(value) if isinstance(value, Iterator) else value
    if form == "rows":
        if hasattr(value, "__iter__"):
            return _check_rows(name, value, kind[1], strict)
        if strict:
            raise _other_data(f"`{name}` is {_data_type(value)}, and a list of rows")
        return value
    if form == "record" and not strict and not isinstance(value, (tuple, list, dict)) and hasattr(value, "__iter__"):
        # The kernels read its entries by their places, as those of `table.values()`.
        value = tuple(value)
    parts, fault = _data_parts(name, value, form, kind[1])
    if strict and fault is not None:
        raise _other_data(fault)
    read = [_check_data(*part, strict) for part in parts]
    if all(new is old for new, (_, old, _) in zip(read, parts)):
        return value
    if isinstance(value, dict):
        return {**value, **dict(zip((field for field, _ in kind[1] if field in value), read))}
    read += value[len(read):]
    return value._make(read) if hasattr(value, "_make") else read

def _check_rows(name, value, kind, strict):
    once = isinstance(value, Iterator)
    rows, same = [], not once
    for i, row in enumerate(value):
        rows.append(_check_data(f"{name}[{i}]", _kept(row) if once else row, kind, strict))
        same = same and rows[-1] is row
    return value if same else rows

def _kept(value):
    # What an iterator gives, as it is now: its next step may change it or end it.
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {name: _kept(entry) for name, entry in value.items()}
    if not isinstance(value, (tuple, list, Iterator)):
        return value
    entries = [_kept(entry) for entry in value]
    if hasattr(value, "_make"):
        return value._make(entries)
    return tuple(entries) if isinstance(value, tuple) else entries

def _data_parts(name, value, form, kinds):
    # The parts of `value`, each with its name and its kind, and what sets its form apart from `form`, or None.
    if form == "tuple":
        fields, wanted = None, f"a tuple of {_counted(len(kinds), 'entry', 'entries')}"
        parts = [(f"{name}[{i}]", kind) for i, kind in enumerate(kinds)]
    else:
        fields = tuple(field for field, _ in kinds)
        wanted = f"a {'record' if form == 'record' else 'tuple'} of ({', '.join(fields)})"
        parts = [(f"{name}.{field}", kind) for field, kind in kinds]
    if form == "record" and isinstance(value, dict):
        given = (*(f for f in fields if f in value), *(f for f in value if f not in fields))
        found = [(part, value[field], kind) for field, (part, kind) in zip(fields, parts) if field in value]
    else:
        given = fields if form == "tuple" else getattr(value, "_fields", fields)
        placed = isinstance(value, (tuple, list)) or not isinstance(value, dict) and np.ndim(value) > 0
        found = [(part, entry, kind) for (part, kind), entry in zip(parts, value)] if placed else []
    if given != fields:
        fault = f"`{name}` has the fields ({', '.join(map(str, given))}), and ({', '.join(fields)})"
        if sorted(map(str, given)) == sorted(fields):
            # They are read by their places, so each would be taken for another.
            raise _other_data(fault)
        return found, fault
    whole = isinstance(value, (tuple, list, dict)) and len(value) == len(kinds) == len(found)
    return found, None if whole else f"`{name}` is {_data_type(value)}, and {wanted}"

def _check_numbers(name, array, dtype, axes, cast, strict):
    # The data have `dtype` values, which the module casts to `cast`.
    if strict and axes is not None and array.ndim != axes:
        raise _other_data(f"`{name}` has {_counted(array.ndim, 'axis', 'axes')}, and {_counted(axes, 'axis', 'axes')}")
    # A list without entries says nothing about their type.
    if not array.size:
        return
    if strict and array.dtype.kind.replace("u", "i") != dtype.kind.replace("u", "i"):
        # Integers become floating-point numbers, and not the other way round.
        upward = np.can_cast(array.dtype, dtype, "same_kind")
        converts = f", which `np.asarray(values, np.{dtype})` converts," if upward else ","
        raise _other_data(f"`{name}` holds {array.dtype} values{converts} and {dtype} values")
    held = jax.dtypes.canonicalize_dtype(cast) if strict else cast
    if array.dtype.kind in "OSU":
        # An array of Python objects or of text, which the strict rule has refused. Its numbers are asked type by type.
        # The cast takes `None` and text for Booleans, without a word. Among floating-point numbers it makes NaN of
        # `None`, which the result shows, and it says itself what else is no number.
        whole = array.ravel().tolist()
        for one in dict.fromkeys(map(type, whole)):
            entries = [entry for entry in whole if type(entry) is one]
            if issubclass(one, (Number, np.number, np.bool_)):
                numbers = np.asarray(entries)
                numbers = numbers.astype(float) if numbers.dtype.kind == "O" else numbers
                _check_numbers(name, numbers, dtype, None, cast, strict)
            elif held.kind == "b":
                raise ValueError(f"`{name}` holds {entries[0]!r}, which {held} does not hold")
        return
    if array.dtype.kind not in "biufc" or np.can_cast(array.dtype, held, "safe"):
        return
    real = held.kind != "c"
    with np.errstate(all="ignore"):
        changed = (array.real if real else array).astype(held)
    if held.kind in "biu":
        lost = changed != array
    else:
        lost = np.isfinite(array) & ~np.isfinite(changed) | real & (array.imag != 0)
    if lost.any():
        value = array[lost].flat[0].item()
        # A number out of the range of its own type, and no fraction or complex number in a type without them.
        outside = held.kind in "fc" and held.kind == array.dtype.kind
        because = ""
        if held != cast:
            because = f". Without its 64-bit mode (`jax_enable_x64`) JAX holds {cast} values as {held}: turn it on"
        elif held != dtype:
            because = f". This module holds {dtype} values as {held}: build it with `float_type=Float64`"
        elif strict:
            because = ", the type in the data that the method was built with"
            because += ". Build it in double precision" if outside else ""
        elif outside:
            because = ". Declare the entry in double precision"
        elif held.kind in "iu" and isinstance(value, float):
            because = ". Give integers there, or declare the entry with floating-point numbers"
        scale = ", or scale the data" if outside else ""
        raise ValueError(f"`{name}` holds {value}, which {held} does not hold{because}{scale}")

def _check_handed(prepared):
    # Refuse what the prepared data hold and JAX would not hold in 32 bits: a large integer, or a finite number that
    # would be infinite. A scalar may be a number of Python's.
    if not jax.config.jax_enable_x64:
        for name, value in prepared.items():
            parts = {f"{name}.{part}": v for part, v in value.items()} if isinstance(value, Mapping) else {}
            # The leaves of the whole are what JAX is given. Its parts come first, because they have names.
            for part, v in (*parts.items(), (name, value)):
                for leaf in jax.tree_util.tree_leaves(v):
                    if isinstance(leaf, (np.ndarray, np.generic, float, complex)):
                        leaf = np.asarray(leaf)
                        if leaf.dtype.kind in "iufc":
                            _check_numbers(part, leaf, leaf.dtype, None, leaf.dtype, True)
    return prepared
"""
