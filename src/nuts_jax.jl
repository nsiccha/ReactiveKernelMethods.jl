# The Python forms of the values that the entry makes (`_nuts_starts`). `added`
# are the names of the added inputs, which the entry has in one tuple.
_jax_axis(n, added) = n === :dimension ? "d" : n === :tape ? "1 << max_depth" :
    n isa _ArgumentAxis ? _jax_axis(first(n.of), added) : string(n)
_jax_axis((name, i)::Pair{Symbol,Int}, added) = "rk_added[$(findfirst(==(name), added) - 1)].shape[$(i - 1)]"
_jax_start(name::Symbol, added) = String(name)
_jax_start(x::Bool, added) = "flag"
_jax_start(x::Integer, added) = "counter"
_jax_start(x::AbstractFloat, added) = "zero"
_jax_start(x::Tuple, added) = "(" * join(map(v -> _jax_start(v, added), x), ", ") * (length(x) == 1 ? ",)" : ")")
_jax_start(x::_KeyStart, added) = x.role === :tree ? "key" : x.role === :leaves ? "leaf_key" : "doubling_key"
# An added input as `pack_inputs` takes it, by the type of the builder's
# example: its kind (`f`, `i` or `b`) and its number of dimensions. The module's
# `_rk_added` takes what the Julia entry takes and refuses what it refuses
# (`_as_example`): it does not cast 1.7 to an integer or a number to a flag.
_jax_taken(name::Symbol, ::Nothing) = String(name)
function _jax_taken(name::Symbol, T::Type)
    E = T <: AbstractArray ? eltype(T) : T
    kind = E <: Bool ? "b" : E <: Integer ? "i" : E <: AbstractFloat ? "f" : return String(name)
    "_rk_added(\"$name\", $name, \"$kind\", $(T <: AbstractArray ? ndims(T) : 0), position)"
end
const _JAX_ADDED = """

def _rk_added(name, value, kind, ndim, position):
    # An input that an extension added, as the Julia entry takes it: a real
    # number for a floating-point example, an integer for an integer and a flag
    # for a flag, in an array of as many dimensions as the example had.
    said = "%s must be %s%s, as the example given to the method's builder was" % (
        name, {"f": "a real number", "i": "an integer", "b": "a flag"}[kind],
        " in an array of %d dimension%s" % (ndim, "" if ndim == 1 else "s") if ndim else "")
    try:
        value = jnp.asarray(value)
    except (TypeError, ValueError):
        raise ValueError(said) from None
    given = value.dtype
    flag = given == bool
    whole = flag or jnp.issubdtype(given, jnp.integer)
    right = flag if kind == "b" else whole if kind == "i" else whole or jnp.issubdtype(given, jnp.floating)
    if not right or value.ndim != ndim:
        raise ValueError(said)
    return value.astype(bool if kind == "b" else jnp.asarray(0).dtype if kind == "i" else position.dtype)
"""
function _jax_start(x::_Zeros, added)
    dtype = x.eltype === Bool ? "bool" : x.eltype <: Integer ? "counter.dtype" : "position.dtype"
    "jnp.zeros((" * join(map(n -> _jax_axis(n, added), x.dims), ", ") * ",), dtype=" * dtype * ")"
end

# The lines of `pack_inputs` that take what names the draws: the transition's
# key, or with a stream the chain's key and the number of the transition.
const _JAX_NUTS_KEY = """
    if isinstance(key, tuple):
        momentum, directions, leaf_draws, doubling_draws = key
        if (momentum.shape != (d,) or directions.ndim != 1 or leaf_draws.ndim != 1
                or doubling_draws.ndim != 1 or directions.size < max_depth
                or leaf_draws.size < (1 << max_depth) - 1 or doubling_draws.size < max_depth):
            raise ValueError("injected momentum or draw tape has the wrong shape")
        leaf_key = (key[2], jnp.ones_like(counter))
        doubling_key = zero
    else:
        leaf_key = doubling_key = key
"""
const _JAX_NUTS_CHAIN = """
    # The draws come from a stream. The method makes the key of the transition
    # from the chain's key and the transition's number, before it reads it.
    from jax.core import Tracer
    if counter.dtype == jnp.int64:
        chain_key = jnp.asarray(chain_key)
        if chain_key.ndim or not jnp.issubdtype(chain_key.dtype, jnp.integer):
            raise ValueError("chain_key must be one integer, for example chain_key=17")
        chain_key = chain_key.astype(jnp.int64)
    elif POSITION_DTYPE == jnp.float32:
        from jax.random import key as make_key
        if (getattr(chain_key, "dtype", None) != make_key(0, impl="threefry2x32").dtype
                or chain_key.ndim != 0):
            raise ValueError("with 64-bit mode off, chain_key must be one typed Threefry key. "
                             "Pass jax.random.key(17, impl='threefry2x32')")
    else:
        raise ValueError("a Float64 chain needs JAX's 64-bit mode. Set jax_enable_x64=True")
    # Check a host integer before JAX can discard high bits. For a traced
    # number the program checks both the given number and its successor.
    if not isinstance(transition, Tracer):
        try:
            number = _rk_index(transition)
        except TypeError:
            raise ValueError("transition must be one integer, for example transition=1") from None
        if not 1 <= number < jnp.iinfo(counter.dtype).max:
            raise ValueError("transition counts a chain's transitions from 1 to %d. "
                             "Leave room for the next number" % (jnp.iinfo(counter.dtype).max - 1))
    transition = jnp.asarray(transition)
    if transition.ndim or not jnp.issubdtype(transition.dtype, jnp.integer):
        raise ValueError("transition must be one integer, for example transition=1")
    transition = transition.astype(counter.dtype)
    key = leaf_key = doubling_key = chain_key
"""

"""
    jax_nuts_source(method; runtime_checks = :raise, outputs = nuts_outputs(method))

Load the printer first (`using ReactiveKernelsJAX`).

Emit a cached NUTS transition and a Python `pack_inputs` function for it.
A method built with a `logdensity` kernel emits its own target, differentiated
by JAX. Declare the type of the model's data in the kernel. Call
`rkm_nuts.bind_nuts(module, max_depth=...)` and pass the data to the resulting
step as `control`. For a black box, pass `value_and_gradient=...` or
`logdensity=...` to `bind_nuts` to supply the target. The position dimension
and static depth determine the workspace shape when JAX traces that step.
A method with a stream (`nuts_randomness(:stream)`) gives a step that takes
the chain's key and the number of the transition in place of a key. Its module
draws the random numbers itself. With JAX's 64-bit mode on, pass one integer
per chain. With it off, a `Float32` step takes a scalar Threefry key such as
`jax.random.key(17)` and a transition number from 1 through 2147483646.
`runtime_checks` is `:raise`, `:checkify` or `:debug_check` (see `jax_source(::ResolvedMethod)`). For many chains on
a graphics card take `:debug_check`, or each transition waits for the host. Under plain `jax.jit` the step then
no longer refuses a traced transition number below 1, whose draws would repeat those of the step-size search.

`outputs` names what the step returns: the method's own outputs, or those and
fields of its observers, as in `outputs = (nuts_outputs(method)..., :worst)`.
An input that an extension added (`inputs=` of the method's builder) is a
further argument of `pack_inputs`, behind its own. `pack_inputs` takes a value
of the kind of the builder's example for it, a real number, an integer or a
flag, in an array of as many dimensions, and refuses another.
"""
function jax_nuts_source(method::MethodSpec; runtime_checks=:raise, outputs=nuts_outputs(method))
    _need_back_end(:jax, :jax_nuts_source)
    graph = method.graph
    valid = _nuts_entry(method, outputs, true)   # for these outputs, as in `_nuts_cpp_spec`
    program = resolve_method(method; valid, outputs)
    metric_type = _nuts_metric(graph)
    T = eltype(metric_type)
    target = _nuts_target(graph)

    out = IOBuffer()
    write(out, jax_source(program; float_type=T, runtime_checks))
    println(out, "\nfrom operator import index as _rk_index\nimport jax.numpy as jnp")
    println(out, "TARGET_BINDING = ", target isa BlackBoxKernel ? repr(String(target.name)) : "None")
    println(out, "POSITION_DTYPE = jnp.", lowercase(string(T)))
    println(out, "METRIC_NDIM = ", metric_type <: AbstractVector ? 1 : 2)
    stream = _nuts_from_stream(graph)
    # `rkm_nuts.bind_nuts` reads what its step takes. Another method's module has no such name.
    stream && println(out, "DRAWS_FROM_STREAM = True")
    named, taking = stream ? ("chain_key, transition", _JAX_NUTS_CHAIN) : ("key", _JAX_NUTS_KEY)
    # An input that an extension added (kernel_extensions.jl) is a further
    # argument, behind the entry's own. `pack_inputs` takes them all into one
    # tuple before it assigns a variable of its own, so that an input may have
    # the name of one (`counter`, `zero`, `d`), and converts a number as it
    # converts its own: to the precision of the position, or to its integers.
    # A standard method has none, and its module no `_rk_added`.
    added = _nuts_added(graph, valid)
    more = join(", " .* String.(added))
    forms = map(name -> _jax_taken(name, _input_type(graph, name)), added)
    any(startswith("_rk_added("), forms) && print(out, _JAX_ADDED)
    taken = isempty(added) ? "" : "\n    rk_added = (" * join(forms, ", ") * (length(added) == 1 ? ",)" : ")")
    for of in _entry_compares(graph, valid, added)
        sizes = String[_jax_axis(a, added) for a in of]
        taken *= "\n    if not (" * join(sizes, " == ") * "):\n        raise ValueError(" * repr(_one_size_said(graph, of)) * ")"
    end
    # The axes that the builder was told to follow the position or the depth, and those whose size at the builder's
    # example a field keeps, once `d` is known.
    fits = join("\n    if $(_jax_axis(name => i, added)) != $(word === :dimension ? "d" : "max_depth"):" *
        "\n        raise ValueError(" * repr(_axis_said(name, i, word)) * ")" for (name, i, word) in _said_sizes(graph, added))
    fits *= join("\n    if $(_jax_axis(h.input => h.axis, added)) not in ($(join((_jax_axis(a, added) for a in allowed), ", ")),):" *
        "\n        raise ValueError(" * repr(_held_said(graph, h)) * ")" for (h, allowed) in _entry_held(graph, valid, added))
    println(out, """

def pack_inputs($named, position, logdensity, gradient, step_size, inverse_mass, control,
                max_depth, divergence_threshold$more):$taken
    # The integer itself: a comparison of a `jnp` array is traced in a function that JAX traces, though its value is known.
    max_depth = _rk_index(max_depth)
    if not $(first(_NUTS_DEPTHS)) <= max_depth <= $(last(_NUTS_DEPTHS)):
        raise ValueError("$_NUTS_DEPTH_REFUSAL")
    if position.ndim != 1 or position.size == 0 or position.dtype != POSITION_DTYPE:
        raise ValueError("position must be a nonempty vector of the emitted precision")
    if gradient.shape != position.shape or gradient.dtype != position.dtype:
        raise ValueError("gradient must match position")
    d = position.shape[0]
    shape = (d,) if METRIC_NDIM == 1 else (d, d)
    if inverse_mass.shape != shape:
        raise ValueError("inverse mass shape differs from the emitted metric")
    zero = jnp.zeros((), dtype=position.dtype)
    counter = jnp.asarray(0)
    flag = jnp.asarray(False)$fits
    step_size = jnp.asarray(step_size, dtype=position.dtype)
    inverse_mass = jnp.asarray(inverse_mass, dtype=position.dtype)
    logdensity = jnp.asarray(logdensity, dtype=position.dtype)
    divergence_threshold = jnp.asarray(divergence_threshold, dtype=position.dtype)
$taking    return (""")
    for (name, start) in _nuts_starts(graph, valid)
        at = findfirst(==(name), added)
        println(out, "        ", isnothing(at) ? _jax_start(start, added) : "rk_added[$(at - 1)]", ",  # ", name)
    end
    println(out, "    )")
    _python_source(out)
end
