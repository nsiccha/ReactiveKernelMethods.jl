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
whose target is a kernel has nothing to bind and says so with
`TARGET_BINDING = None`.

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
    locals = Tuple(x.name for x in graph.quantities if x.kernel === nothing && x.name ∉ carried)
    round = resolve_method(q.method; valid=carried, outputs=carried, locals)
    summary = resolve_method(MethodSpec(graph, Sequence()); valid=carried, outputs=(q.summary,), locals)
    programs = [("_round_scope", round), ("_summary_scope", summary)]
    if q.between !== nothing
        q.between_when in carried || throw(ArgumentError("the carried state must include $(q.between_when)"))
        push!(programs, ("_between_scope",
            resolve_method(MethodSpec(graph, q.between); valid=carried, outputs=carried, locals)))
    end
    protos = something(q.prototypes, (;))
    out = IOBuffer()
    println(out, "import jax\nimport jax.numpy as jnp\n")
    for (name, program) in programs
        println(out, "def $name(bindings):")
        _embed_python(out, _resolved_jax_body(program; float_type, prototypes=protos, runtime_checks))
        println(out, "    return SimpleNamespace(transition=transition, INPUTS=INPUTS, OUTPUTS=OUTPUTS)\n")
    end
    println(out, "_round = _round_scope(bindings)\n_summary = _summary_scope(bindings)")
    println(out, q.between === nothing ? "_between = None\n" : "_between = _between_scope(bindings)\n")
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
    result = _round.transition(*values)
    return tuple(_like(a, b) for a, b in zip(result, values)), valid

def _read_summary_value(state):
    return _summary.transition(*state[0])[0]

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
    result = _between.transition(*values)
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
    source = _bound_jax_module(String(take!(out)), names; preamble=_JAX_QUORUM_PREAMBLE, runtime_checks)
    _jax_closed(source, !any(((_, program),) -> _calls_callback(program), programs) &&
        (sync === nothing || !_jax_callback(sync.kernel)))
end

# Whether a program calls a function that its module leaves to the consumer.
function _calls_callback(program::ResolvedMethod)
    found = false
    _each_instruction(program.body) do x
        x isa _ResolvedCalling && (found |= _jax_callback(_resolved_call(program.graph, x).kernel))
    end
    found
end
