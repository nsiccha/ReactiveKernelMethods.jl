# The Python forms of the values that the entry makes (`_nuts_starts`).
_jax_axis(n) = n === :dimension ? "d" : n === :max_depth ? "depth" : n === :tape ? "1 << max_depth" : string(n)
_jax_start(name::Symbol) = String(name)
_jax_start(x::Bool) = "flag"
_jax_start(x::Integer) = "counter"
_jax_start(x::AbstractFloat) = "zero"
_jax_start(x::Tuple) = "(" * join(map(_jax_start, x), ", ") * (length(x) == 1 ? ",)" : ")")
_jax_start(x::_KeyStart) = x.role === :tree ? "key" : x.role === :leaves ? "leaf_key" : "doubling_key"
# An added input as `pack_inputs` takes it, by the type of the builder's example.
_jax_taken(name::Symbol, ::Nothing) = String(name)
function _jax_taken(name::Symbol, T::Type)
    E = T <: AbstractArray ? eltype(T) : T
    E <: Bool ? "jnp.asarray($name, dtype=bool)" :
    E <: Integer ? "jnp.asarray($name, dtype=jnp.asarray(0).dtype)" :
    E <: AbstractFloat ? "jnp.asarray($name, dtype=position.dtype)" : String(name)
end
function _jax_start(x::_Zeros)
    dtype = x.eltype === Bool ? "bool" : x.eltype <: Integer ? "counter.dtype" : "position.dtype"
    "jnp.zeros((" * join(map(_jax_axis, x.dims), ", ") * ",), dtype=" * dtype * ")"
end

"""
    jax_nuts_source(method; runtime_checks = :raise)

Emit a cached NUTS transition and a Python `pack_inputs` function for it.
Call `rkm_nuts.bind_nuts(module, value_and_gradient=..., max_depth=...)`
to bind a joint target and get a JIT-compatible step. The position dimension
and static depth determine the workspace shape when JAX traces that step.
`runtime_checks` is `:raise` or `:checkify` (see `jax_source(::ResolvedMethod)`).
"""
function jax_nuts_source(method::MethodSpec; runtime_checks=:raise, outputs=nuts_outputs(method))
    graph = method.graph
    valid = nuts_inputs(method)
    program = resolve_method(method; valid, outputs)
    metric_type = _nuts_metric(graph)
    T = eltype(metric_type)
    target = _nuts_target(graph)

    out = IOBuffer()
    write(out, jax_source(program; float_type=T, runtime_checks))
    println(out, "\nimport jax.numpy as jnp")
    println(out, "TARGET_BINDING = ", target isa BlackBoxKernel ? repr(String(target.name)) : "None")
    println(out, "POSITION_DTYPE = jnp.", lowercase(string(T)))
    println(out, "METRIC_NDIM = ", metric_type <: AbstractVector ? 1 : 2)
    # An input that an extension added (kernel_extensions.jl) is a further
    # argument, behind the entry's own. `pack_inputs` takes them all into one
    # tuple before it assigns a variable of its own, so that an input may have
    # the name of one (`counter`, `zero`, `d`), and converts a number as it
    # converts its own: to the precision of the position, or to its integers.
    added = _nuts_added(graph, valid)
    more = join(", " .* String.(added))
    taken = isempty(added) ? "" : "\n    rk_added = (" * join(map(name -> _jax_taken(name, _input_type(graph, name)), added), ", ") *
        (length(added) == 1 ? ",)" : ")")
    println(out, """

def pack_inputs(key, position, logdensity, gradient, step_size, inverse_mass, control,
                max_depth, divergence_threshold$more):$taken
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
    flag = jnp.asarray(False)
    # JAX traces the read in the leaf loop even when no doubling is allowed.
    depth = max(1, max_depth)
    step_size = jnp.asarray(step_size, dtype=position.dtype)
    inverse_mass = jnp.asarray(inverse_mass, dtype=position.dtype)
    logdensity = jnp.asarray(logdensity, dtype=position.dtype)
    divergence_threshold = jnp.asarray(divergence_threshold, dtype=position.dtype)
    if isinstance(key, tuple):
        momentum, directions, leaf_draws, doubling_draws = key
        if (momentum.shape != (d,) or directions.ndim != 1 or leaf_draws.ndim != 1
                or doubling_draws.ndim != 1 or directions.size < max_depth
                or leaf_draws.size < (1 << max_depth) - 1 or doubling_draws.size < max_depth):
            raise ValueError("injected momentum or draw tape has the wrong shape")
        if max_depth == 0:
            # Empty tapes are valid here. Supply exemplars to the traced loop body.
            key = (momentum, jnp.zeros((1,), dtype=bool), zero[None], zero[None])
        leaf_key = (key[2], jnp.ones_like(counter))
        doubling_key = zero
    else:
        leaf_key = doubling_key = key
    return (""")
    for (name, start) in _nuts_starts(graph, valid)
        at = findfirst(==(name), added)
        println(out, "        ", isnothing(at) ? _jax_start(start) : "rk_added[$(at - 1)]", ",  # ", name)
    end
    println(out, "    )")
    _python_source(out)
end
