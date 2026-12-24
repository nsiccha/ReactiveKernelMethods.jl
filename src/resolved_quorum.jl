# A quorum method emitted through the resolver. The per-chain round and the
# admission summary are resolved programs over the carried source quantities,
# so the emitted control flow carries no run-time cache validity: under `vmap`
# a cache read never becomes a `select` that evaluates its recipe.

"""
    jax_source(method::QuorumMethod, carried::Tuple{Vararg{Symbol}}; float_type, runtime_checks = :raise)

Emit `method`'s quorum module with its round resolved for the entry
`carried`: the source quantities a chain keeps between rounds, all valid at
entry, and returned by the round in the same order. Every other source must
be assigned before it is read. The module offers the interface of
`jax_source(method)` (`initialize`, `run`, `READERS`, `WRITERS`, `QUANTITIES`,
`begin_quorum`, `round_quorum`, `judge_quorum`, `advance_quorum`,
`run_quorum`, `PHASES`, `STATUSES`) plus `admit(summaries, verdicts, settle,
thresholds)`, `summary(state)` and `between(state)` (with `BETWEEN_WHEN`, the
index of its carried flag, or `None`) for a caller that schedules chains of
several fits on its own lanes, where `QUANTITIES` lists `carried` and
the summary, and a chain state is `(values, valid)` with every carried value
valid. A synchronized method also exposes synchronize(states) for one
fit's chains and SYNC_WHEN, the index of the carried readiness flag. A module
that does not take its target as `value_and_gradient` says so in
`TARGET_BINDING`, as that of `jax_source(method)` does.

The `data` of a method stay the same for a run, so no chain state holds them:
`carried` does not name them, and the module takes them once.
`prepare_data(*DATA)` computes on the host what depends on the data alone, and
`bind(data=prepare_data(...))` returns the module for these data, beside a
target that `bind` is given. A function of a module without its data raises.
Where the method has prototypes, `prepare_data` refuses data of another kind
than theirs by the name of the entry: an integer where they have a
floating-point number or the other way round, another number of axes, or other
names. A number may have another width. One that the module does not hold is
refused: JAX has 32 bits for it unless its 64-bit mode is on, and a module of
`float_type=Float32` has 32 bits for a floating-point number.
`bind` is a plain function of its arguments. A caller that has one compiled
function for many datasets binds inside of it, and the prepared data are an
argument of that function:

    @jax.jit
    def run(state, prepared):
        return module.bind(data=prepared).run(state)

JAX compiles it again for data of another size.

`runtime_checks` is `:raise` or `:checkify` (see
`jax_source(::ResolvedMethod)`). A caller that schedules chains on its own
lanes exports with `:checkify` and maps `run`, `summary`, `admit` and
`between` with `rkm_checks.lanes`. The operations that run rounds themselves
(`run_quorum`, `advance_quorum`, `round_quorum`) map the chains inside their
own loop, and JAX's `checkify` refuses a mapped loop that runs a different
number of times in each chain. With `:checkify` they therefore compile only
for a round whose loops run equally long in every chain; JAX names the loop
otherwise.

A loop that counts to one of the method's `common` quantities runs equally
long in every chain: these operations give the chains of a batch the first
chain's value of each as one value that is not mapped, and `begin_quorum`
refuses a batch whose chains differ in one. `run` is one chain's round and
reads the chain's own value; a caller that maps it passes the common values
unmapped itself, as `python/rkm_lanes.py` does.
"""
function jax_source(q::QuorumMethod, carried::Tuple{Vararg{Symbol}}; float_type=_quorum_precision(q),
        runtime_checks=:raise)
    vmap = _jax_map(runtime_checks)
    graph = q.method.graph
    sync = q.synchronize
    if sync !== nothing
        all(in(carried), (q.synchronize_when, sync.inputs..., sync.outputs...)) ||
            throw(ArgumentError("resolved synchronization needs its condition, inputs and outputs carried"))
    end
    q.verdict in carried || throw(ArgumentError("the carried state must include the verdict $(q.verdict)"))
    all(in(carried), q.common) ||
        throw(ArgumentError("the carried state must include the common quantities $(join(q.common, ", "))"))
    q.summary in carried && throw(ArgumentError("the summary $(q.summary) is computed, not carried"))
    data = Tuple(q.data)
    for name in data
        name in carried && throw(ArgumentError(
            "`$name` is data of the method, which is given to the module once: leave it out of the carried state"))
    end
    valid = (carried..., data...)
    locals = Tuple(x.name for x in graph.quantities if x.kernel === nothing && x.name ∉ valid)
    round = resolve_method(q.method; valid, outputs=carried, locals)
    summary = resolve_method(MethodSpec(graph, Sequence()); valid, outputs=(q.summary,), locals)
    programs = [("_round_scope", round), ("_summary_scope", summary)]
    if q.between !== nothing
        q.between_when in carried || throw(ArgumentError("the carried state must include $(q.between_when)"))
        push!(programs, ("_between_scope",
            resolve_method(MethodSpec(graph, q.between); valid, outputs=carried, locals)))
    end
    isempty(data) || foreach(((_, program),) -> _check_data_binding(program), programs)
    protos = something(q.prototypes, (;))
    out = IOBuffer()
    println(out, "import jax\nimport jax.numpy as jnp\n")
    for (name, program) in programs
        println(out, "def $name(bindings):")
        _embed_python(out, _resolved_jax_body(program; float_type, prototypes=protos, runtime_checks, data))
        println(out, "    return SimpleNamespace(transition=transition, INPUTS=INPUTS, OUTPUTS=OUTPUTS",
            isempty(data) ? "" : ", prepare_data=prepare_data", ")\n")
    end
    println(out, "_round = _round_scope(bindings)\n_summary = _summary_scope(bindings)")
    println(out, q.between === nothing ? "_between = None\n" : "_between = _between_scope(bindings)\n")
    isempty(data) || _emit_quorum_data(out, data, !isnothing(q.between), protos, float_type)
    # A program reads the data as keywords after the carried values.
    prepared(program) = isempty(data) ? "" : ", **_prepared(\"$program\")"
    println(out, "BETWEEN_WHEN = ", q.between === nothing ? "None" : findfirst(==(q.between_when), carried) - 1)
    _emit_kernel(out, q.admission, "admission"; float_type, runtime_checks)
    if sync !== nothing
        _emit_kernel(out, sync.kernel, "share"; float_type, runtime_checks)
        index(n) = findfirst(==(n), carried) - 1
        println(out, "SYNC_WHEN = ", index(q.synchronize_when))
        println(out, "def synchronize(states):\n    values, valid = states")
        args = join(("values[$(index(n))]" for n in sync.inputs), ", ")
        println(out, "    result = _kernel_share($args)\n    updated = list(values)")
        for (i, n) in enumerate(sync.outputs)
            value = length(sync.outputs) == 1 ? "result" : "result[$(i-1)]"
            println(out, "    updated[$(index(n))] = _like($value, values[$(index(n))])")
        end
        println(out, "    return tuple(updated), valid\n")
    end
    names = [_jax_name(n) for n in carried]
    verdict = findfirst(==(q.verdict), carried) - 1
    println(out, "QUANTITIES = [", join(names, ", "), ", ", _jax_name(q.summary), "]")
    println(out, "_CARRIED = ", length(carried))
    println(out, "PHASES = ", repr(q.phases), "\nSTATUSES = ", repr(q.statuses), "\n")
    println(out, """def initialize(**values):
    if set(values) != set(QUANTITIES[:_CARRIED]):
        raise ValueError('initialize requires exactly the carried quantities')
    state = tuple(jax.tree.map(jnp.asarray, values[n]) for n in QUANTITIES[:_CARRIED])
    return state, jnp.ones(_CARRIED, dtype=bool)

def _like(new, old):
    return jax.tree.map(lambda a, b: jnp.asarray(a, dtype=jnp.result_type(b)), new, old)

def run(state):
    values, valid = state
    result = _round.transition(*values$(prepared("round")))
    return tuple(_like(a, b) for a, b in zip(result, values)), valid

def _read_summary_value(state):
    return _summary.transition(*state[0]$(prepared("summary")))[0]

def _reader(i):
    if i == _CARRIED:
        return lambda state: (state, _read_summary_value(state))
    return lambda state: (state, state[0][i])

def _writer(i):
    if i == _CARRIED:
        def refuse(state, value):
            raise ValueError('the summary is computed from the carried state')
        return refuse
    return lambda state, value: (state[0][:i] + (value,) + state[0][i + 1:], state[1])

READERS = tuple(_reader(i) for i in range(_CARRIED + 1))
WRITERS = tuple(_writer(i) for i in range(_CARRIED + 1))

def between(state):
    \"\"\"The chain's between-rounds step, which a caller runs when the carried
    `BETWEEN_WHEN` flag is set after a round (the identity without one).\"\"\"
    if _between is None:
        return state
    values, valid = state
    result = _between.transition(*values$(prepared("between")))
    return tuple(_like(a, b) for a, b in zip(result, values)), valid

def _after_round(state):
    if _between is None:
        return state
    return jax.lax.cond(state[0][BETWEEN_WHEN], between, lambda s: s, state)
""")
    common = !isempty(q.common)
    _emit_quorum_common(out, q.common, [findfirst(==(n), carried) - 1 for n in q.common])
    println(out, "def _run_batch(states):\n", _quorum_batch_map(vmap, chain -> "_after_round(run($chain))",
        "    states = $vmap(lambda s: _after_round(run(s)))(states)", common), "\n")
    println(out, sync === nothing ? "    return states" :
        "    return jax.lax.cond(jnp.all(states[0][SYNC_WHEN]), synchronize, lambda s: s, states)")
    println(out, _JAX_CHECK_COUNT)
    _emit_quorum_driver(out, """
    summaries = $vmap(_read_summary_value)(carry.states)
    verdicts, admitted, active = _kernel_admission(
        summaries, carry.states[0][$verdict], jnp.asarray(settle), carry.thresholds)
    states = (carry.states[0][:$verdict] + (verdicts,) + carry.states[0][$(verdict + 1):], carry.states[1])
"""; accessors="""def admit(summaries, verdicts, settle, thresholds):
    \"\"\"The admission kernel over one fit's chains: (verdicts, admitted, active).\"\"\"
    return _kernel_admission(summaries, verdicts, jnp.asarray(settle), thresholds)

def summary(state):
    \"\"\"One chain's summary row, from its carried state.\"\"\"
    return _read_summary_value(state)

""", common)
    names = ["initialize", "run", "READERS", "WRITERS", "QUANTITIES", _JAX_QUORUM_OPERATIONS...,
        "admit", "summary", "PHASES", "STATUSES",
        "between", "BETWEEN_WHEN"]
    sync === nothing || append!(names, ("synchronize", "SYNC_WHEN"))
    isempty(data) || append!(names, ("prepare_data", "DATA"))
    source = _bound_jax_module(String(take!(out)), names; preamble=_JAX_QUORUM_PREAMBLE, runtime_checks)
    _jax_target(source, graph)
end

# `bind` takes the data of a method by one name, `data`, whatever the method calls its data quantities. A black box
# of that name would ask for its function under it.
function _check_data_binding(program::ResolvedMethod)
    any(site -> site.kernel === :data, resolved_kernel_sites(program)) && throw(ArgumentError(
        "`bind` takes the data as `data`, and a `BlackBoxKernel` of the method asks for its function under this name: " *
        "give the kernel another name"))
    nothing
end

const _NumPyNumber = Union{Bool,Base.BitInteger64,Float16,Float32,Float64,ComplexF32,ComplexF64}
# What `_check_data` of the emitted module reads: the kind of data that are like an example of type `T`, as a Python
# literal. Numbers have a NumPy type and a number of axes, a record the kind of each field by its name, and a list of
# rows the kind of a row. A struct whose fields ReactiveKernels casts (`_record_struct`) has kinds as a record does,
# and takes no dictionary: the module reads it by the places of its fields. Nothing else is cast, and nothing is asked
# of it (`("any",)`). Numbers that a module of `float_type` holds in another type than the data's own name both.
_data_kind(@nospecialize(T), float_type=Float64) =
    T <: _NumPyNumber && isconcretetype(T) ? _data_numbers(T, 0, float_type) :
    ReactiveKernels._record_struct(T) ? _data_product_kind("struct", _data_field_kinds(T, float_type)) :
    T <: AbstractArray ? _data_array_kind(T, eltype(T), float_type) :
    T <: Tuple && isconcretetype(T) ?
        _data_product_kind("tuple", [_data_kind(F, float_type) for F in fieldtypes(T)]) :
    T <: NamedTuple && isconcretetype(T) ? _data_product_kind("record", _data_field_kinds(T, float_type)) :
    "(\"any\",)"
_data_array_kind(@nospecialize(T), @nospecialize(E), float_type) =
    E <: _NumPyNumber && isconcretetype(E) ? _data_numbers(E, something(_data_axes(T), "None"), float_type) :
    _data_axes(T) == 1 && isconcretetype(E) &&
        (E <: Union{AbstractArray,Tuple,NamedTuple} || ReactiveKernels._record_struct(E)) ?
        "(\"rows\", $(_data_kind(E, float_type)))" : "(\"any\",)"
# A field may be declared as an array without its number of axes, as `AbstractArray{Float64}` is.
_data_axes(@nospecialize(T)) = hasmethod(ndims, Tuple{Type{T}}) ? ndims(T) : nothing
_data_field_kinds(@nospecialize(T), float_type) =
    ["($(_jax_name(name)), $(_data_kind(F, float_type)))" for (name, F) in zip(fieldnames(T), fieldtypes(T))]
_data_product_kind(form, parts) = "(\"$form\", ($(join(parts, ", "))$(isempty(parts) ? "" : ",")))"
function _data_numbers(@nospecialize(T), axes, float_type)
    held = _held_type(T, float_type)
    "(\"numbers\", \"$(_numpy_type(T))\", $axes$(held === T ? "" : ", \"$(_numpy_type(held))\""))"
end
_numpy_type(@nospecialize(T)) = T <: Complex ? "complex$(8 * sizeof(T))" : lowercase(string(nameof(T)))
# ReactiveKernels casts a floating-point number to the module's type, and leaves a `Float32` one as it is.
_held_type(@nospecialize(T), float_type) = T <: Union{Integer,Float32,ComplexF32} ? T :
    T <: Complex ? Complex{float_type} : float_type

# The check of an emitted module's `prepare_data`, with the words of `_data_fault` in `src/quorum.jl`. NumPy casts what
# it is given to the type that the programs read, so data of another kind are refused before that. A module in single
# precision holds floating-point numbers in 32 bits, and JAX does so with every number unless its 64-bit mode is on, so
# what does not fit there is refused too.
const _JAX_DATA_CHECK = raw"""
import jax
import numpy as np

def _counted(n, one, many):
    return f"{n} {one if n == 1 else many}"

def _data_type(value):
    sized = isinstance(value, (tuple, list, dict)) or np.ndim(value) > 0
    return f"of type {type(value).__name__}" + (f" with {_counted(len(value), 'entry', 'entries')}" if sized else "")

def _other_data(fault):
    return ValueError(f"{fault} in the data that the method was built with. Other data of a model have the same "
                      "names, kinds of numbers and numbers of axes, and any lengths")

def _check_data(name, value, kind):
    # Refuse a `value` that is no data of `kind`, the kind of the data that the method was built with.
    form = kind[0]
    if form in ("record", "struct"):
        fields, by_name = tuple(field for field, _ in kind[1]), form == "record" and isinstance(value, dict)
        if by_name:
            given = (*(f for f in fields if f in value), *(f for f in value if f not in fields))
        elif isinstance(value, (tuple, list)) and (hasattr(value, "_fields") or len(value) == len(fields)):
            given = getattr(value, "_fields", fields)
        else:
            shape = "record" if form == "record" else "tuple"
            raise _other_data(f"`{name}` is {_data_type(value)}, and a {shape} of ({', '.join(fields)})")
        if given != fields:
            raise _other_data(f"`{name}` has the fields ({', '.join(map(str, given))}), and ({', '.join(fields)})")
        for i, (field, child) in enumerate(kind[1]):
            _check_data(f"{name}.{field}", value[field if by_name else i], child)
    elif form == "tuple":
        if not isinstance(value, (tuple, list)) or len(value) != len(kind[1]):
            raise _other_data(f"`{name}` is {_data_type(value)}, and a tuple of "
                              f"{_counted(len(kind[1]), 'entry', 'entries')}")
        for i, child in enumerate(kind[1]):
            _check_data(f"{name}[{i}]", value[i], child)
    elif form == "rows":
        if not hasattr(value, "__iter__"):
            raise _other_data(f"`{name}` is {_data_type(value)}, and a list of rows")
        for i, row in enumerate(value):
            _check_data(f"{name}[{i}]", row, kind[1])
    elif form == "numbers":
        _check_numbers(name, np.asarray(value), np.dtype(kind[1]), kind[2], np.dtype(kind[3] if kind[3:] else kind[1]))

def _check_numbers(name, array, dtype, axes, cast):
    # The data have `dtype` values, which the module casts to `cast`.
    if axes is not None and array.ndim != axes:
        raise _other_data(f"`{name}` has {_counted(array.ndim, 'axis', 'axes')}, and {_counted(axes, 'axis', 'axes')}")
    # A list without entries says nothing about their type.
    if not array.size:
        return
    if array.dtype.kind.replace("u", "i") != dtype.kind.replace("u", "i"):
        # Integers become floating-point numbers, and not the other way round.
        upward = np.can_cast(array.dtype, dtype, "same_kind")
        converts = f", which `np.asarray(values, np.{dtype})` converts," if upward else ","
        raise _other_data(f"`{name}` holds {array.dtype} values{converts} and {dtype} values")
    held = jax.dtypes.canonicalize_dtype(cast)
    if held.kind not in "iuf":
        return
    limits = np.finfo(held) if held.kind == "f" else np.iinfo(held)
    low, high = (float(limits.min), float(limits.max)) if held.kind == "f" else (limits.min, limits.max)
    finite = array[np.isfinite(array)]
    for number in (finite.min().item(), finite.max().item()) if finite.size else ():
        if not low <= number <= high:
            because = (f". Without its 64-bit mode (`jax_enable_x64`) JAX holds {cast} values as {held}" if held != cast
                       else f". This module holds {dtype} values as {held}" if held != dtype
                       else ", the type in the data that the method was built with")
            raise ValueError(f"`{name}` holds {number}, which {held} does not hold{because}")
"""

# The module's `DATA` and `prepare_data`, over those of its programs, and what a program is handed of the bound data.
# `protos` has the data that the method was built with, by the quantity's name.
function _emit_quorum_data(out, data, between::Bool, protos::NamedTuple, float_type)
    used = union(Set{String}(_JAX_RESERVED), ("_round", "_summary", "_between", "_check_data"))
    names = [_jax_fresh!(used, name) for name in data]
    arguments = join(names, ", ")
    programs = between ? ("round", "summary", "between") : ("round", "summary")
    entries = join(("\"$program\": _$program.prepare_data($arguments)" for program in programs), ",\n            ")
    checks = join(("    _check_data($(_jax_name(name)), $argument, $(_data_kind(typeof(protos[name]), float_type)))\n"
        for (name, argument) in zip(data, names) if haskey(protos, name)))
    isempty(checks) || println(out, _JAX_DATA_CHECK)
    println(out, "DATA = (", join((_jax_name(name) for name in data), ", "), ",)\n")
    println(out, """def prepare_data($arguments):
    \"\"\"The data `DATA`, the same for every chain and round, for `bind(data=...)`.

    Computes once, on the host, what each program of the module reads of them.
    Data of another kind than those that the method was built with are refused. A
    record is a dictionary, whose order says nothing, or a tuple of its fields in
    the order of the method's data. A number may have another width.\"\"\"
$(checks)    return {$entries}

_data = bindings.get("data")
if _data is not None and not (isinstance(_data, dict) and set(_data) == {$(join(repr.(programs), ", "))}):
    raise ValueError("`bind` takes the data as `prepare_data` returns them: `bind(data=prepare_data($arguments))`")

def _prepared(program):
    if _data is None:
        raise ValueError("the module has no data: use the module that `bind(data=prepare_data($arguments))` returns")
    return _data[program]
""")
end
