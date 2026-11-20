# Only method control and cache invalidation are emitted here. RK owns all
# emission of PureKernel bodies; foreign implementations are imported as-is.

_python_source(io) = rstrip(join(rstrip.(split(String(take!(io)), '\n')), '\n')) * "\n"

mutable struct JAXEmitter
    graph::MethodGraph
    kernels::Vector{Any}
    definitions::IOBuffer
    next_instruction::Int
end

function _kernel_id!(e, kernel)
    i = findfirst(k -> k === kernel, e.kernels)
    i !== nothing && return i
    push!(e.kernels, kernel)
    length(e.kernels)
end

function _emit_instruction!(e, instruction::MethodInstruction)
    e.next_instruction += 1
    id = e.next_instruction
    name = "_instruction_$id"
    out = IOBuffer()
    println(out, "def $name(state):")
    _emit_body!(e, out, instruction)
    println(out, "    return state\n")
    write(e.definitions, take!(out))
    name
end

function _emit_read(e, out, quantity, variable)
    i = e.graph.index[quantity] - 1
    println(out, "    state, $variable = _read_$i(state)")
end
function _emit_body!(e, out, x::Materialize)
    _emit_read(e, out, x.quantity, "value")
end
function _emit_body!(e, out, x::Assign)
    _emit_read(e, out, x.source, "value")
    println(out, "    state = _write_$(e.graph.index[x.destination]-1)(state, value)")
end
function _emit_body!(e, out, x::Transition)
    args = ["arg_$i" for i in eachindex(x.inputs)]
    for (input, arg) in zip(x.inputs, args)
        _emit_read(e, out, input, arg)
    end
    kernel = _kernel_id!(e, x.kernel)
    println(out, "    result = _kernel_$kernel(", join(args, ", "), ")")
    for (i, output) in enumerate(x.outputs)
        value = length(x.outputs) == 1 ? "result" : "result[$(i-1)]"
        println(out, "    state = _write_$(e.graph.index[output]-1)(state, $value)")
    end
    indices = [e.graph.index[n]-1 for n in x.outputs]
    println(out, "    state = (state[0], state[1].at[jnp.array(", repr(indices), ")].set(True))")
end
function _emit_body!(e, out, x::Sequence)
    for instruction in x.instructions
        child = _emit_instruction!(e, instruction)
        println(out, "    state = $child(state)")
    end
end
function _emit_body!(e, out, x::Repeat)
    child = _emit_instruction!(e, x.body)
    _emit_read(e, out, x.count, "count")
    println(out, "    if not jnp.issubdtype(jnp.asarray(count).dtype, jnp.integer):\n        raise ValueError('repeat count must be a nonnegative integer')")
    println(out, "    jax.debug.callback(_check_count, count)")
    state = x.index === nothing ? "s" : "_write_$(e.graph.index[x.index]-1)(s, i + 1)"
    println(out, "    state = jax.lax.fori_loop(0, count, lambda i, s: $child($state), state)")
end
function _emit_body!(e, out, x::While)
    child = _emit_instruction!(e, x.body)
    reader = "_read_$(e.graph.index[x.condition]-1)"
    # A read can materialize several quantities. Thread the post-read state
    # into the body and retain it on exit, including a zero-trip exit.
    println(out, "    def step(carry):\n        return $reader($child(carry[0]))")
    println(out, "    state, _ = jax.lax.while_loop(lambda carry: carry[1], step, $reader(state))")
end
function _emit_body!(e, out, x::Publish)
    for (i, source) in enumerate(x.sources)
        _emit_read(e, out, source, "value_$i")
    end
    for (i, destination) in enumerate(x.destinations)
        println(out, "    state = _write_$(e.graph.index[destination]-1)(state, value_$i)")
    end
    indices = [e.graph.index[n]-1 for n in x.destinations]
    println(out, "    state = (state[0], state[1].at[jnp.array(", repr(indices), ")].set(True))")
end
_python_literal(value::Bool) = value ? "True" : "False"
_python_literal(value::Int) = repr(value)
_python_literal(value::Float64) = isfinite(value) ? repr(value) :
    "float(" * repr(isnan(value) ? "nan" : value > 0 ? "inf" : "-inf") * ")"

function _emit_body!(e, out, x::SetValue)
    value = _python_literal(x.value)
    println(out, "    state = _write_$(e.graph.index[x.destination]-1)(state, jnp.asarray($value))")
end
function _emit_body!(e, out, x::Choose)
    yes = _emit_instruction!(e, x.yes)
    no = _emit_instruction!(e, x.no)
    _emit_read(e, out, x.condition, "condition")
    println(out, "    state = jax.lax.cond(condition, $yes, $no, state)")
end

function _emit_kernel(out, kernel::BlackBoxKernel, id; rk_options...)
    b = target_binding(kernel, Val(:jax))
    if isnothing(b)
        println(out, "def _default_kernel_$id(*args):")
        message = "supply the JAX callback " * repr(String(kernel.name)) * " to module.bind(...)"
        println(out, "    raise ValueError(", _jax_name(Symbol(message)), ")")
    else
        println(out, "from $(b.module_name) import $(b.function_name) as _default_kernel_$id")
    end
    println(out, "_kernel_$id = bindings.get(", repr(String(kernel.name)), ", _default_kernel_$id)\n")
end
function _emit_kernel(out, op::_IndexedStorage{D}, id; rk_options...) where D
    writing = op isa _ReplaceSlice
    args = writing ? "array, index, rhs" : "array, index"
    println(out, "def _kernel_$id($args):")
    println(out, "    from jax.experimental import checkify")
    println(out, "    index = jnp.asarray(index)")
    println(out, "    if index.shape or not jnp.issubdtype(index.dtype, jnp.integer):")
    println(out, "        raise TypeError('slice index must be a scalar integer')")
    # A weak Python shape constant is otherwise coerced to the index dtype.
    # For example, a 256-column array can be indexed by a UInt8 value.
    println(out, "    if jnp.iinfo(index.dtype).bits < 32:")
    println(out, "        index = index.astype(jnp.int32)")
    println(out, "    axis = ", D - 1)
    println(out, "    if axis < 0 or axis >= array.ndim:")
    println(out, "        raise ValueError('indexed dimension exceeds the array rank')")
    println(out, "    n = array.shape[axis]")
    println(out, "    valid = (index >= $(op.origin)) & (index < n + $(op.origin))")
    println(out, "    if isinstance(valid, jax.core.Tracer):")
    println(out, "        checkify.debug_check(valid, 'slice index out of bounds')")
    println(out, "    elif not bool(valid):")
    println(out, "        raise IndexError('slice index out of bounds')")
    println(out, "    shape = array.shape[:axis] + array.shape[axis + 1:]")
    println(out, "    selection = (slice(None),) * axis + (index - $(op.origin),)")
    if writing
        println(out, "    if jnp.shape(rhs) != shape:")
        println(out, "        raise ValueError('replacement slice shape')")
        println(out, "    return array.at[selection].set(rhs) if n else array")
    else
        println(out, "    return array[selection] if n else jnp.zeros(shape, dtype=array.dtype)")
    end
end
# A Julia Cholesky owns a packed LAPACK array and an orientation flag. At
# the JAX boundary its value is the lower triangle L of A = L*L'. Choose
# these operations by the function and operand types in the selected RK cut.
@kernel _jax_dense_cholesky(matrix) = begin
    lower = oftype.(matrix, ReactiveKernels.rk_cholesky_lower(matrix))
end
@kernel _jax_factor_logdet(lower) = begin
    result = 2 * sum(log.(LinearAlgebra.diag(lower)))
end

function _emit_kernel(out, kernel::PureKernel, id; rk_options...)
    types = _port_types(kernel.types)
    op = _factor_operation(kernel, types)
    if op === :solve
        # RK has a lower-triangular solve. JAX's Cholesky solve applies both
        # triangular substitutions directly to a vector or a matrix RHS.
        println(out, "def _kernel_$id(lower, rhs):\n    import jax.scipy.linalg as linalg\n    return linalg.cho_solve((lower, True), rhs)\n")
        return
    end
    source = if op === :factor
        ReactiveKernels.jax_source(_jax_dense_cholesky; have=(:matrix,), want=:lower,
            types=(matrix=only(types),), rk_options...)
    elseif op === :logdet
        ReactiveKernels.jax_source(_jax_factor_logdet; have=(:lower,), want=:result,
            types=(lower=Matrix{eltype(only(types))},), rk_options...)
    else
        ReactiveKernels.jax_source(kernel.spec; have=kernel.have, want=kernel.want, types, rk_options...)
    end
    text = sprint(io -> write(io, source))
    println(out, "def _build_kernel_$id():")
    for line in split(text, '\n')
        # The module-level future import below covers every generated RK scope.
        startswith(line, "from __future__ import ") && continue
        println(out, "    ", line)
    end
    println(out, "    return kernel\n")
    println(out, "_kernel_$id = _build_kernel_$id()\n")
end

"""Emit a named collection of RK kernels as one standalone Python module."""
function jax_kernels(kernels::NamedTuple)
    all(k -> k isa PureKernel, kernels) || throw(ArgumentError("jax_kernels expects pure RK kernels"))
    out = IOBuffer()
    println(out, "# Generated by ReactiveKernelMethods via ReactiveKernels. Do not edit.\nfrom __future__ import annotations\n")
    for (i, (name, kernel)) in enumerate(pairs(kernels))
        occursin(r"^[A-Za-z_][A-Za-z_0-9]*$", String(name)) || throw(ArgumentError("invalid Python name $name"))
        _emit_kernel(out, kernel, i)
        println(out, "$name = _kernel_$i\n")
    end
    _python_source(out)
end

"""
    jax_source(method)

Emit a standalone Python module. Pure kernels are emitted by ReactiveKernels;
black-box kernels keep their target imports. `initialize(**values)` takes every
source value and optional shape/dtype prototypes for invalid caches. Missing
prototypes are evaluated once in dependency order. Derived prototypes are not
considered computed. `run(state)` is JIT-compatible
and preserves lazy invalidation through explicit value/validity carries.
"""
jax_source(method::MethodSpec) = _jax_module(method, nothing)

"""
    jax_source(method::QuorumMethod)

Emit the per-chain module of `jax_source(method.method)` plus
`run_quorum(states, min_completed, thresholds)`. `states` is a batch of chain
states with a leading chain axis (`jax.vmap` of `initialize` or of a writer).
It runs `jax.vmap(run)` rounds inside one `jax.lax.while_loop` until
`min_completed` chains are admitted or none is active, then settles the
remaining verdicts. `thresholds` is the admission kernel's threshold vector.
`PHASES` and `STATUSES` name the phase and status codes.

`begin_quorum(states, min_completed, thresholds)` creates an explicit carry;
`advance_quorum(carry, max_rounds)` advances a bounded number of rounds. Its
`finished` field distinguishes completion from a budget boundary. The carry
owns the settings and last admission result, so resuming adds no judgment.
`round_quorum` and `judge_quorum` split one advance for external trace storage:
after a round, publish any summary inputs before judging its pending result.
Never run another round before that judgment. All operations are JIT-compatible.
"""
jax_source(method::QuorumMethod) = _jax_module(method.method, method)

function _jax_module(method::MethodSpec, quorum)
    e = JAXEmitter(method.graph, Any[], IOBuffer(), 0)
    entry = _emit_instruction!(e, method.body)
    for q in method.graph.quantities
        q.kernel === nothing || _kernel_id!(e, q.kernel)
    end
    admission = quorum === nothing ? 0 : _kernel_id!(e, quorum.admission)
    synchronization = quorum === nothing || quorum.synchronize === nothing ? 0 :
        _kernel_id!(e, quorum.synchronize.kernel)
    out = IOBuffer()
    println(out, "# Generated by ReactiveKernelMethods. Do not edit.\nfrom __future__ import annotations\nimport jax\nimport jax.numpy as jnp\n")
    println(out, "def _check_count(count):\n    if count < 0:\n        raise ValueError('repeat count must be a nonnegative integer')\n")
    for (i, kernel) in enumerate(e.kernels)
        _emit_kernel(out, kernel, i)
    end
    names = [String(q.name) for q in e.graph.quantities]
    println(out, "QUANTITIES = ", repr(names))
    println(out, "\ndef initialize(**values):")
    sources = [String(q.name) for q in e.graph.quantities if q.kernel === nothing]
    println(out, "    if not set(", repr(sources), ").issubset(values) or not set(values).issubset(QUANTITIES):\n        raise ValueError('initialize requires every source and accepts only known quantities')")
    println(out, "    values = {n: jax.tree.map(jnp.asarray, v) for n, v in values.items()}")
    for idx in e.graph.order
        q = e.graph.quantities[idx]
        q.kernel === nothing && continue
        args = join(["values[" * repr(String(dep)) * "]" for dep in q.dependencies], ", ")
        println(out, "    if ", repr(String(q.name)), " not in values:\n        values[", repr(String(q.name)), "] = _kernel_$(_kernel_id!(e, q.kernel))($args)")
    end
    flags = [q.kernel === nothing ? "True" : "False" for q in e.graph.quantities]
    println(out, "    return tuple(jax.tree.map(jnp.asarray, values[n]) for n in QUANTITIES), jnp.array([", join(flags, ", "), "], dtype=bool)\n")
    for (idx, q) in enumerate(e.graph.quantities)
        i = idx - 1
        invalidated = [e.graph.index[n]-1 for n in invalidated_by(e.graph, q.name)]
        println(out, "def _write_$i(state, value):\n    values, valid = state")
        if !isempty(invalidated)
            println(out, "    valid = valid.at[jnp.array(", repr(invalidated), ")].set(False)")
        end
        println(out, "    return values[:$i] + (value,) + values[$(i+1):], valid.at[$i].set(True)\n")
        println(out, "def _read_$i(state):")
        if q.kernel !== nothing
            println(out, "    def compute(state):")
            args = ["arg_$j" for j in eachindex(q.dependencies)]
            for (dep, arg) in zip(q.dependencies, args)
                println(out, "        state, $arg = _read_$(e.graph.index[dep]-1)(state)")
            end
            k = _kernel_id!(e, q.kernel)
            println(out, "        value = _kernel_$k(", join(args, ", "), ")")
            # Reading a cache materializes it, without invalidating other caches.
            println(out, "        values, valid = state\n        return values[:$i] + (value,) + values[$(i+1):], valid.at[$i].set(True)")
            println(out, "    state = jax.lax.cond(state[1][$i], lambda s: s, compute, state)")
        end
        println(out, "    return state, state[0][$i]\n")
    end
    write(out, take!(e.definitions))
    println(out, "def run(state):\n    return $entry(state)\n")
    if quorum !== nothing
        summary = e.graph.index[quorum.summary] - 1
        verdict = e.graph.index[quorum.verdict] - 1
        println(out, "PHASES = ", repr(quorum.phases), "\nSTATUSES = ", repr(quorum.statuses), "\n")
        println(out, "def _run_batch(states):\n    states = jax.vmap(run)(states)")
        if synchronization != 0
            sync = quorum.synchronize
            condition = e.graph.index[quorum.synchronize_when] - 1
            println(out, "    states, ready = jax.vmap(_read_$condition)(states)\n    def synchronize(states):")
            for (i, input) in enumerate(sync.inputs)
                println(out, "        states, arg_$i = jax.vmap(_read_$(e.graph.index[input]-1))(states)")
            end
            args = join(["arg_$i" for i in eachindex(sync.inputs)], ", ")
            println(out, "        result = _kernel_$synchronization($args)")
            for (i, output) in enumerate(sync.outputs)
                value = length(sync.outputs) == 1 ? "result" : "result[$(i-1)]"
                println(out, "        states = jax.vmap(_write_$(e.graph.index[output]-1))(states, $value)")
            end
            indices = [e.graph.index[n]-1 for n in sync.outputs]
            println(out, "        states = (states[0], states[1].at[:, jnp.array(", repr(indices), ")].set(True))")
            println(out, "        return states\n    states = jax.lax.cond(jnp.all(ready), synchronize, lambda s: s, states)")
        end
        println(out, "    return states\n")
        println(out, """def _check_quorum(min_completed, chains):
    if not 1 <= min_completed <= chains:
        raise ValueError(f'min_completed must lie in 1:{chains}')

def _judge_quorum(carry, settle):
    states, summaries = jax.vmap(_read_$summary)(carry.states)
    verdicts, admitted, active = _kernel_$admission(
        summaries, states[0][$verdict], jnp.asarray(settle), carry.thresholds)
    states = jax.vmap(_write_$verdict)(states, verdicts)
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

def run_quorum(states, min_completed, thresholds):
    \"\"\"Run lockstep rounds until completion, with the same carry as bounded execution.\"\"\"
    carry = begin_quorum(states, min_completed, thresholds)
    carry = jax.lax.while_loop(lambda c: ~c.finished,
        lambda c: judge_quorum(round_quorum(c)), carry)
    return carry.states
""")
    end
    println(out, "READERS = tuple([", join(["_read_$(i-1)" for i in eachindex(names)], ", "), "])\nWRITERS = tuple([", join(["_write_$(i-1)" for i in eachindex(names)], ", "), "])")
    body = String(take!(out))
    names = ["initialize", "run", "READERS", "WRITERS", "QUANTITIES"]
    quorum === nothing || append!(names, ["run_quorum", "begin_quorum", "advance_quorum", "round_quorum", "judge_quorum", "PHASES", "STATUSES"])
    preamble = quorum === nothing ? "" : "QuorumCarry = namedtuple('QuorumCarry', 'states admitted active finished rounds min_completed thresholds pending')\n"
    _bound_jax_module(body, names; preamble)
end

function _bound_jax_module(body, names; preamble="")
    module_out = IOBuffer()
    println(module_out, "# Generated by ReactiveKernelMethods. Do not edit.\nfrom __future__ import annotations\nfrom types import SimpleNamespace\nfrom collections import namedtuple\n")
    isempty(preamble) || println(module_out, preamble)
    println(module_out, "def bind(**bindings):")
    for line in split(body, '\n')
        startswith(line, "from __future__ import ") && continue
        println(module_out, "    ", line)
    end
    exports = join(["$n=$n" for n in names], ", ")
    println(module_out, "    return SimpleNamespace($exports)\n")
    println(module_out, "_default = bind()\n", join(["$n = _default.$n" for n in names], "\n"))
    _python_source(module_out)
end
