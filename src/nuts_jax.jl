"""
    jax_nuts_source(method; runtime_checks = :raise)

Emit a cached NUTS transition and a Python `pack_inputs` function for it.
Call `rkm_nuts.bind_nuts(module, value_and_gradient=..., max_depth=...)`
to bind a joint target and get a JIT-compatible step. The position dimension
and static depth determine the workspace shape when JAX traces that step.
`runtime_checks` is `:raise` or `:checkify` (see `jax_source(::ResolvedMethod)`).
"""
function jax_nuts_source(method::MethodSpec; runtime_checks=:raise)
    graph = method.graph
    valid = nuts_inputs(method)
    program = resolve_method(method; valid, outputs=nuts_outputs(method))
    metric_type = graph.quantities[graph.index[:velocity]].kernel.types.metric
    T = eltype(metric_type)
    target = graph.quantities[graph.index[:eval]].kernel
    defaults = _nuts_workspace_defaults(graph; scalar="zero", count="counter", flag="flag",
        vector="vector", checkpoint="checkpoint", tape_matrix="tape_matrix", tape_vector="tape_vector")
    for name in (:position, :logdensity, :gradient, :control, :inverse_mass, :key,
                 :step_size, :divergence_threshold, :max_depth)
        defaults[name] = String(name)
    end
    merge!(defaults, Dict(:tree_key => "key", :subtree_key => "subtree_key", :choice_key => "choice_key"))

    out = IOBuffer()
    write(out, jax_source(program; float_type=T, runtime_checks))
    println(out, "\nimport jax.numpy as jnp")
    println(out, "TARGET_BINDING = ", target isa BlackBoxKernel ? repr(String(target.name)) : "None")
    println(out, "POSITION_DTYPE = jnp.", lowercase(string(T)))
    println(out, "METRIC_NDIM = ", metric_type <: AbstractVector ? 1 : 2)
    println(out, """

def pack_inputs(key, position, logdensity, gradient, step_size, inverse_mass, control,
                max_depth, divergence_threshold):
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
    vector = jnp.zeros_like(position)
    # JAX traces the read in the leaf loop even when no doubling is allowed.
    checkpoint = jnp.zeros((max(1, max_depth), d), dtype=position.dtype)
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
        subtree_key = (key[2], jnp.ones_like(counter))
        choice_key = zero
    else:
        subtree_key = choice_key = key""")
    if haskey(graph.index, :leaf_weights)
        println(out, "    tape_matrix = jnp.zeros((1 << max_depth, d), dtype=position.dtype)")
        println(out, "    tape_vector = jnp.zeros((1 << max_depth,), dtype=position.dtype)")
    end
    println(out, "    return (")
    for name in valid
        println(out, "        ", defaults[name], ",  # ", name)
    end
    println(out, "    )")
    _python_source(out)
end
