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
    call = "_kernel_$f(" * _jax_args(env, x.inputs) * ")"
    if length(x.outputs) == 1
        println(out, indent, "$result = $call")
        env[only(x.outputs)] = result  # a single quantity can itself be a pytree
    else
        println(out, indent, "$result = _outputs($call, $(length(x.outputs)))")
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

function _jax_arm!(emit_body, e, out, indent, env, merged)
    f = _jax_local!(e, "branch")
    local_env = copy(env)
    println(out, indent, "def $f():")
    emit_body(indent * "    ", local_env)
    println(out, indent, "    return ", _jax_tuple(local_env, merged))
    f
end

function _jax_cond!(e, out, indent, env, condition, yes, no, merged)
    result = _jax_local!(e, "merged")
    println(out, indent, "$result = jax.lax.cond($condition, $yes, $no)")
    _jax_bind_tuple!(env, merged, result)
end

function _resolved_jax!(e, out, indent, env, x::ResolvedIf)
    yes, no = map((x.yes, x.no)) do arm
        _jax_arm!(e, out, indent, env, x.merged) do inner, local_env
            _resolved_jax!(e, out, inner, local_env, arm)
        end
    end
    _jax_cond!(e, out, indent, env, "_boolean($(env[x.condition]))", yes, no, x.merged)
end

function _jax_count!(e, out, indent, value)
    count = _jax_local!(e, "count")
    println(out, indent, "$count = _repeat_count($value)")
    count
end

function _jax_set_index!(env, name, value)
    name === nothing && return
    previous = get(env, name, "None")
    env[name] = "_scalar_like($value, $previous)"
end

function _jax_repeat!(e, out, indent, env, x, lower, count)
    f = _jax_local!(e, "repeat")
    index = _jax_local!(e, "index")
    carry = _jax_local!(e, "carry")
    local_env = _jax_bind_tuple!(copy(env), x.carried, carry)
    println(out, indent, "def $f($index, $carry):")
    _jax_set_index!(local_env, x.index, "$index + 1")
    _resolved_jax!(e, out, indent * "    ", local_env, x.body)
    println(out, indent, "    return ", _jax_tuple(local_env, x.carried))
    result = _jax_local!(e, "after_repeat")
    println(out, indent, "$result = jax.lax.fori_loop($lower, $count, $f, ",
        _jax_tuple(env, x.carried), ")")
    _jax_bind_tuple!(env, x.carried, result)
end

function _resolved_jax!(e, out, indent, env, x::ResolvedRepeat)
    count = _jax_count!(e, out, indent, env[x.count])
    _jax_repeat!(e, out, indent, env, x, "jnp.zeros_like($count)", count)
end

function _resolved_jax!(e, out, indent, env, x::ResolvedPeelRepeat)
    count = _jax_count!(e, out, indent, env[x.count])
    first_index = "jnp.ones_like($count)"
    positive = _jax_arm!(e, out, indent, env, x.merged) do inner, local_env
        _jax_set_index!(local_env, x.index, first_index)
        _resolved_jax!(e, out, inner, local_env, x.first)
        _jax_repeat!(e, out, inner, local_env, x, first_index, count)
        _resolved_jax!(e, out, inner, local_env, x.finish)
    end
    empty = _jax_arm!(e, out, indent, env, x.merged) do inner, local_env
        _resolved_jax!(e, out, inner, local_env, x.empty)
    end
    _jax_cond!(e, out, indent, env, "$count > 0", positive, empty, x.merged)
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
function jax_source(program::ResolvedMethod; float_type=Float64)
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

def _outputs(value, n):
    if not isinstance(value, tuple) or len(value) != n:
        raise ValueError(f'kernel must return a tuple of {n} outputs')
    return value

def _scalar_like(value, previous):
    if jnp.isscalar(previous):
        dtype = jnp.result_type(previous)
        previous_kind = getattr(dtype, 'kind', None)  # extended dtypes include PRNG keys
        kind = jnp.result_type(value).kind
        if previous_kind == kind or previous_kind in ('i', 'u') and kind in ('i', 'u'):
            return jnp.asarray(value, dtype=dtype)
    return jnp.asarray(value)

def _boolean(value):
    value = jnp.asarray(value)
    if value.shape != () or value.dtype != jnp.bool_:
        raise ValueError('condition must be a scalar boolean')
    return value

def _repeat_count(value):
    value = jnp.asarray(value)
    message = 'repeat count must be a nonnegative scalar integer'
    if value.shape == () and value.dtype == jnp.bool_:
        return value.astype(jnp.int32)  # Julia Bool is an Integer
    if value.shape != () or not jnp.issubdtype(value.dtype, jnp.integer):
        raise ValueError(message)
    if isinstance(value, jax.core.Tracer):
        checkify.debug_check(value >= 0, message)
    elif value < 0:
        raise ValueError(message)
    return value
""")
    for (i, kernel) in enumerate(e.kernels)
        _emit_kernel(out, kernel, i; float_type)
    end
    names = Dict(name => _jax_name(name) for name in (program.inputs..., program.outputs...))
    println(out, "INPUTS = ", _jax_tuple(names, program.inputs))
    println(out, "OUTPUTS = ", _jax_tuple(names, program.outputs), "\n")
    write(out, take!(e.definitions))
    _bound_jax_module(String(take!(out)), ["transition", "INPUTS", "OUTPUTS"])
end
