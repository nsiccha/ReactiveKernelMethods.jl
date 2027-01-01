# A quorum method emitted through the resolver. The per-chain round and the
# admission summary are resolved programs over the carried source quantities,
# so the emitted control flow carries no run-time cache validity: under `vmap`
# a cache read never becomes a `select` that evaluates its recipe.

"""
    jax_source(method::QuorumMethod, carried::Tuple{Vararg{Symbol}}; float_type, runtime_checks = :raise)

Load the printer first (`using ReactiveKernelsJAX`).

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
refused, whether it is given or computed there: JAX has 32 bits for it unless its
64-bit mode is on, and a module of `float_type=Float32` has 32 bits for a
floating-point number.
`bind` is a plain function of its arguments. A caller that has one compiled
function for many datasets binds inside of it, and the prepared data are an
argument of that function:

    @jax.jit
    def run(state, prepared):
        return module.bind(data=prepared).run(state)

JAX compiles it again for data of another size.

`runtime_checks` is `:raise`, `:checkify` or `:debug_check` (see
`jax_source(::ResolvedMethod)`). A caller that schedules chains on its own
lanes exports with `:checkify` and maps `run`, `summary`, `admit` and
`between` with `rkm_checks.lanes`. The operations that run rounds themselves
(`run_quorum`, `advance_quorum`, `round_quorum`) map the chains inside their
own loop, and the `checkify` of JAX 0.12.2 refuses a mapped loop that runs a
different number of times in each chain. With `:checkify` they therefore
compile there only for a round whose loops run equally long in every chain; JAX
names the loop otherwise. The README names a fork of JAX that runs such a loop
where the loop holds no check of its own.

The writer of a quantity that is the length of arrays in the state, as `max_depth`
is, refuses a known number that the arrays have no room for. Write the larger
arrays first and the number after them, or make a new state. Under plain `jax.jit`
a traced number that did not come through the writer is not refused.

A loop that counts to one of the method's `common` quantities runs equally
long in every chain: these operations give the chains of a batch the first
chain's value of each as one value that is not mapped, and `begin_quorum`
refuses a batch whose chains differ in one. `run` is one chain's round and
reads the chain's own value; a caller that maps it passes the common values
unmapped itself, as `python/rkm_lanes.py` does.
"""
function jax_source(q::QuorumMethod, carried::Tuple{Vararg{Symbol}}; float_type=_quorum_precision(q),
        runtime_checks=:raise)
    _need_back_end(:jax, :jax_source)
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
    for name in data
        entry = haskey(protos, name) ? _data_in_itself(String(name), typeof(protos[name])) : nothing
        isnothing(entry) || throw(ArgumentError("`$entry` in the data holds a struct that is among its own fields, " *
            "as a node of a tree is. A JAX module asks every entry of other data for its kind, and here there is no " *
            "last entry. Give the numbers of such a struct in arrays, such as one with the parent of each node"))
    end
    out = IOBuffer()
    println(out, "import jax\nimport jax.numpy as jnp\n")
    casts = Pair{Symbol,String}[]
    for (name, program) in programs
        println(out, "def $name(bindings):")
        _embed_python(out, _resolved_jax_body(program; float_type, prototypes=protos, runtime_checks, data, casts))
        println(out, "    return SimpleNamespace(transition=transition, INPUTS=INPUTS, OUTPUTS=OUTPUTS",
            isempty(data) ? "" : ", prepare_data=prepare_data", ")\n")
    end
    println(out, "_round = _round_scope(bindings)\n_summary = _summary_scope(bindings)")
    println(out, q.between === nothing ? "_between = None\n" : "_between = _between_scope(bindings)\n")
    isempty(data) || _emit_quorum_data(out, data, !isnothing(q.between), protos, float_type, casts)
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

$(_written_rooms(graph, carried))def _writer(i):
    if i == _CARRIED:
        def refuse(state, value):
            raise ValueError('the summary is computed from the carried state')
        return refuse
$(any(n -> !isempty(_carried_rooms(graph, carried, n)), carried) ? """
    if i in _ROOM:
        def write(state, value):
            _ROOM[i](state, value)
            return (state[0][:i] + (value,) + state[0][i + 1:], state[1])
        return write
""" : "")    return lambda state, value: (state[0][:i] + (value,) + state[0][i + 1:], state[1])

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
    _emit_quorum_batch(out, vmap, common; between=!isnothing(q.between), carried=true)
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

# The checks of a writer, by the place of the quantity that it writes (`_written_python_check`). A method without an array
# whose length is an entry has none, and its module's text is unchanged.
_carried_rooms(graph, carried, name) = filter(c -> c.array in carried, _rooms_of(graph, name))
function _written_rooms(graph, carried)
    out, counted = IOBuffer(), filter(n -> !isempty(_carried_rooms(graph, carried, n)), carried)
    at(n) = findfirst(==(n), carried) - 1
    for name in counted
        println(out, "def _room_$(at(name))(state, value):")
        for condition in _carried_rooms(graph, carried, name)
            _written_python_check(out, "    ", condition, n -> n === name ? "value" : "state[0][$(at(n))]")
        end
        println(out)
    end
    isempty(counted) || println(out, "_ROOM = {", join(("$(at(n)): _room_$(at(n))" for n in counted), ", "), "}\n")
    String(take!(out))
end

# `bind` takes the data of a method by one name, `data`, whatever the method calls its data quantities. A black box
# of that name would ask for its function under it.
function _check_data_binding(program::ResolvedMethod)
    any(site -> site.kernel === :data, resolved_kernel_sites(program)) && throw(ArgumentError(
        "`bind` takes the data as `data`, and a `BlackBoxKernel` of the method asks for its function under this name: " *
        "give the kernel another name"))
    nothing
end

# The module's `DATA` and `prepare_data`, over those of its programs, and what a program is handed of the bound data.
# `protos` has the data that the method was built with, by the quantity's name. Data without such an example are asked
# for what the programs cast (`casts`). They are asked here and not in each program, because a program would read what
# can be read only once and leave nothing for the next.
function _emit_quorum_data(out, data, between::Bool, protos::NamedTuple, float_type, casts)
    used = union(Set{String}(_JAX_RESERVED), ("_round", "_summary", "_between"))
    names = [_jax_fresh!(used, name) for name in data]
    arguments = join(names, ", ")
    programs = between ? ("round", "summary", "between") : ("round", "summary")
    entries = join(("\"$program\": _$program.prepare_data($arguments)" for program in programs), ",\n            ")
    kinds(name) = haskey(protos, name) ? [_data_kind(typeof(protos[name]), float_type)] :
        unique(kind for (q, kind) in casts if q === name)
    checks = join("    " * _data_check_line(argument, name, kind, haskey(protos, name)) * "\n"
        for (name, argument) in zip(data, names) for kind in kinds(name))
    println(out, _JAX_DATA_CHECK)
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
