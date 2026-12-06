# A quorum method emitted through the resolver. The per-chain round and the
# admission summary are resolved programs over the carried source quantities,
# so the emitted control flow carries no run-time cache validity: under `vmap`
# a cache read never becomes a `select` that evaluates its recipe.

"""
    jax_source(method::QuorumMethod, carried::Tuple{Vararg{Symbol}})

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
valid.
"""
function jax_source(q::QuorumMethod, carried::Tuple{Vararg{Symbol}}; float_type=_quorum_precision(q))
    graph = q.method.graph
    q.synchronize === nothing || throw(ArgumentError("a resolved quorum module has no synchronization step"))
    q.verdict in carried || throw(ArgumentError("the carried state must include the verdict $(q.verdict)"))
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
        for line in split(_resolved_jax_body(program; float_type, prototypes=protos), '\n')
            startswith(line, "from __future__ import ") && continue
            println(out, "    ", line)
        end
        println(out, "    return SimpleNamespace(transition=transition, INPUTS=INPUTS, OUTPUTS=OUTPUTS)\n")
    end
    println(out, "_round = _round_scope(bindings)\n_summary = _summary_scope(bindings)")
    println(out, q.between === nothing ? "_between = None\n" : "_between = _between_scope(bindings)\n")
    println(out, "BETWEEN_WHEN = ", q.between === nothing ? "None" : findfirst(==(q.between_when), carried) - 1)
    _emit_kernel(out, q.admission, "admission"; float_type)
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

def _run_batch(states):
    return jax.vmap(lambda s: _after_round(run(s)))(states)

def _check_count(count):
    if count < 0:
        raise ValueError('repeat count must be a nonnegative integer')

def _check_quorum(min_completed, chains):
    if not 1 <= min_completed <= chains:
        raise ValueError(f'min_completed must lie in 1:{chains}')

def _judge_quorum(carry, settle):
    summaries = jax.vmap(_read_summary_value)(carry.states)
    verdicts, admitted, active = _kernel_admission(
        summaries, carry.states[0][$verdict], jnp.asarray(settle), carry.thresholds)
    states = (carry.states[0][:$verdict] + (verdicts,) + carry.states[0][$(verdict + 1):], carry.states[1])
    return carry._replace(states=states, admitted=admitted, active=active, pending=jnp.asarray(False))

def _settle_quorum(carry):
    done = jnp.logical_or(carry.admitted >= carry.min_completed, ~carry.active)
    return jax.lax.cond(jnp.logical_and(~carry.finished, done),
        lambda c: _judge_quorum(c, True)._replace(finished=jnp.asarray(True)), lambda c: c, carry)

def begin_quorum(states, min_completed, thresholds):
    \"\"\"Judge the initial batch once; settings remain part of the carry.\"\"\"
    chains = jax.tree.leaves(states)[0].shape[0]
    jax.debug.callback(_check_quorum, min_completed, chains)
    carry = QuorumCarry(states, jnp.asarray(0), jnp.asarray(True), jnp.asarray(False),
                        jnp.asarray(0), jnp.asarray(min_completed), jnp.asarray(thresholds), jnp.asarray(False))
    return _settle_quorum(_judge_quorum(carry, False))

def round_quorum(carry):
    \"\"\"Run one round; a pending judgment or finished carry is unchanged.\"\"\"
    return jax.lax.cond(jnp.logical_or(carry.finished, carry.pending), lambda c: c,
        lambda c: c._replace(states=_run_batch(c.states), rounds=c.rounds + 1,
                             pending=jnp.asarray(True)), carry)

def judge_quorum(carry):
    \"\"\"Judge a pending round exactly once, settling only on completion.\"\"\"
    return jax.lax.cond(carry.pending,
        lambda c: _settle_quorum(_judge_quorum(c, False)), lambda c: c, carry)

def advance_quorum(carry, max_rounds):
    \"\"\"Advance at most max_rounds; zero leaves even a pending carry unchanged.\"\"\"
    if not jnp.issubdtype(jnp.asarray(max_rounds).dtype, jnp.integer):
        raise ValueError('max_rounds must be a nonnegative integer')
    jax.debug.callback(_check_count, max_rounds)
    target = carry.rounds + max_rounds
    def unfinished(c):
        return jnp.logical_and(~c.finished, c.rounds < target)
    return jax.lax.while_loop(unfinished, lambda c: judge_quorum(round_quorum(c)), carry)

def admit(summaries, verdicts, settle, thresholds):
    \"\"\"The admission kernel over one fit's chains: (verdicts, admitted, active).\"\"\"
    return _kernel_admission(summaries, verdicts, jnp.asarray(settle), thresholds)

def summary(state):
    \"\"\"One chain's summary row, from its carried state.\"\"\"
    return _read_summary_value(state)

def run_quorum(states, min_completed, thresholds):
    \"\"\"Run lockstep rounds until completion, with the same carry as bounded execution.\"\"\"
    carry = begin_quorum(states, min_completed, thresholds)
    carry = jax.lax.while_loop(lambda c: ~c.finished,
        lambda c: judge_quorum(round_quorum(c)), carry)
    return carry.states
""")
    names = ["initialize", "run", "READERS", "WRITERS", "QUANTITIES", "run_quorum", "begin_quorum",
        "advance_quorum", "round_quorum", "judge_quorum", "admit", "summary", "PHASES", "STATUSES",
        "between", "BETWEEN_WHEN"]
    _bound_jax_module(String(take!(out)), names; preamble=
        "QuorumCarry = namedtuple('QuorumCarry', 'states admitted active finished rounds min_completed thresholds pending')\n")
end
