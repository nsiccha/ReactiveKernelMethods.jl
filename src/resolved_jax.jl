# Each entry in env names an immutable Python local (or one of its tuple
# elements). Publishing a value only rebinds the Julia-side name. A closure
# can therefore capture its actual inputs even when a later IR node writes
# the same quantity.
_jax_values(env, names) = map(name -> env[name], names)
_jax_args(env, names) = join(_jax_values(env, names), ", ")
_jax_tuple(env, names) = isempty(names) ? "()" : "(" * _jax_args(env, names) * ",)"

function _jax_name(name)
    chars = map(collect(String(name))) do c
        isprint(c) && c ∉ ('"', '\\') ? string(c) : "\\U" * string(UInt32(c); base=16, pad=8)
    end
    "\"" * join(chars) * "\""
end

function _jax_local!(e, stem)
    e.next_instruction += 1
    "$(stem)_$(e.next_instruction)"
end

function _jax_bind_tuple!(env, names, value)
    for (i, name) in enumerate(names)
        env[name] = "$value[$(i-1)]"
    end
    env
end

function _resolved_jax!(e, out, indent, env, x::ResolvedSequence)
    for child in x.instructions
        _resolved_jax!(e, out, indent, env, child)
    end
end

function _resolved_jax!(e, out, indent, env, x::ResolvedCompute)
    q = e.graph.quantities[e.graph.index[x.quantity]]
    _resolved_jax!(e, out, indent, env, ResolvedCall((q.name,), q.kernel, q.dependencies))
end

function _resolved_jax!(e, out, indent, env, x::ResolvedCall)
    f = _kernel_id!(e, x.kernel)
    result = _jax_local!(e, "result")
    println(out, indent, "$result = _kernel_$f(", _jax_args(env, x.inputs), ")")
    if length(x.outputs) == 1
        env[only(x.outputs)] = result  # a single quantity can itself be a pytree
    else
        _jax_bind_tuple!(env, x.outputs, result)
    end
end

function _resolved_jax!(e, out, indent, env, x::ResolvedPublish)
    snapshot = _jax_values(env, x.sources)
    for (name, value) in zip(x.destinations, snapshot)
        env[name] = value
    end
end

function _resolved_jax!(e, out, indent, env, x::ResolvedConst)
    value = _jax_local!(e, "constant")
    previous = get(env, x.destination, "None")
    println(out, indent, "$value = _scalar_like(", _python_literal(x.value), ", $previous)")
    env[x.destination] = value
end

function _resolved_jax!(e, out, indent, env, x::ResolvedIf)
    condition = env[x.condition]
    arms = map((x.yes, x.no)) do arm
        f = _jax_local!(e, "branch")
        local_env = copy(env)
        println(out, indent, "def $f():")
        _resolved_jax!(e, out, indent * "    ", local_env, arm)
        println(out, indent, "    return ", _jax_tuple(local_env, x.merged))
        f
    end
    result = _jax_local!(e, "merged")
    println(out, indent, "$result = jax.lax.cond(_boolean($condition), ", join(arms, ", "), ")")
    _jax_bind_tuple!(env, x.merged, result)
end

function _resolved_jax!(e, out, indent, env, x::ResolvedRepeat)
    count = _jax_local!(e, "count")
    println(out, indent, "$count = _repeat_count(", env[x.count], ")")
    f = _jax_local!(e, "repeat")
    index = _jax_local!(e, "index")
    carry = _jax_local!(e, "carry")
    local_env = _jax_bind_tuple!(copy(env), x.carried, carry)
    println(out, indent, "def $f($index, $carry):")
    if x.index !== nothing
        previous = get(local_env, x.index, "None")
        local_env[x.index] = "_scalar_like($index + 1, $previous)"
    end
    _resolved_jax!(e, out, indent * "    ", local_env, x.body)
    println(out, indent, "    return ", _jax_tuple(local_env, x.carried))
    result = _jax_local!(e, "after_repeat")
    println(out, indent, "$result = jax.lax.fori_loop(jnp.zeros_like($count), $count, $f, ",
        _jax_tuple(env, x.carried), ")")
    _jax_bind_tuple!(env, x.carried, result)
end

function _resolved_jax!(e, out, indent, env, x::ResolvedWhile)
    # The test may initialize a carried cache. Accept only the slots that
    # exist before its first execution. Keep its outputs even on a false exit.
    slots = Tuple(unique((x.condition, x.carried...)))
    entry = filter(name -> haskey(env, name), slots)
    test = _jax_local!(e, "test")
    args = _jax_local!(e, "before_test")
    local_env = _jax_bind_tuple!(copy(env), entry, args)
    println(out, indent, "def $test($args):")
    _resolved_jax!(e, out, indent * "    ", local_env, x.test)
    println(out, indent, "    return ", _jax_tuple(local_env, slots))

    step = _jax_local!(e, "step")
    carry = _jax_local!(e, "after_test")
    local_env = _jax_bind_tuple!(copy(env), slots, carry)
    println(out, indent, "def $step($carry):")
    _resolved_jax!(e, out, indent * "    ", local_env, x.body)
    println(out, indent, "    return $test(", _jax_tuple(local_env, entry), ")")
    result = _jax_local!(e, "after_while")
    println(out, indent, "$result = jax.lax.while_loop(lambda c: _boolean(c[0]), $step, $test(",
        _jax_tuple(env, entry), "))")
    _jax_bind_tuple!(env, slots, result)
end

"""
    jax_source(program::ResolvedMethod)

Emit a Python module whose `transition(*inputs)` consumes the actual values
in `program.inputs` order and returns a tuple in `program.outputs` order.
The Python tuples `INPUTS` and `OUTPUTS` expose those names.
`bind(**bindings).transition` replaces named black-box implementations.
Only scheduled recipes execute. A single-chain transition supports `jax.jit`
and `jax.vmap`; each loop carry and branch result must have a stable pytree,
shape and dtype. Repeat counts are nonnegative scalar integers. Under JIT,
`jax.experimental.checkify.checkify(transition)` can check that precondition.
"""
function jax_source(program::ResolvedMethod)
    e = JAXEmitter(program.graph, Any[], IOBuffer(), 0)
    inputs = ["arg_$(i)" for i in eachindex(program.inputs)]
    env = Dict{Symbol,String}(zip(program.inputs, inputs))
    println(e.definitions, "def transition(", join(inputs, ", "), "):")
    _resolved_jax!(e, e.definitions, "    ", env, program.body)
    println(e.definitions, "    return ", _jax_tuple(env, program.outputs))

    out = IOBuffer()
    println(out, """import jax
import jax.numpy as jnp
from jax.experimental import checkify

def _scalar_like(value, previous):
    value = jnp.asarray(value)
    if jnp.isscalar(previous):
        dtype = jnp.result_type(previous)
        if dtype.kind == value.dtype.kind or dtype.kind in 'iu' and value.dtype.kind in 'iu':
            return value.astype(dtype)
    return value

def _boolean(value):
    value = jnp.asarray(value)
    if value.shape != () or value.dtype != jnp.bool_:
        raise ValueError('condition must be a scalar boolean')
    return value

def _repeat_count(value):
    value = jnp.asarray(value)
    message = 'repeat count must be a nonnegative scalar integer'
    if value.shape != () or not jnp.issubdtype(value.dtype, jnp.integer):
        raise ValueError(message)
    if isinstance(value, jax.core.Tracer):
        checkify.debug_check(value >= 0, message)
    elif value < 0:
        raise ValueError(message)
    return value
""")
    for (i, kernel) in enumerate(e.kernels)
        _emit_kernel(out, kernel, i)
    end
    names = Dict(name => _jax_name(name) for name in (program.inputs..., program.outputs...))
    println(out, "INPUTS = ", _jax_tuple(names, program.inputs))
    println(out, "OUTPUTS = ", _jax_tuple(names, program.outputs), "\n")
    write(out, take!(e.definitions))
    _bound_jax_module(String(take!(out)), ["transition", "INPUTS", "OUTPUTS"])
end
