"""Bind an emitted reactive NUTS transition to a target and trajectory settings."""
import operator


def value_gradient(position, control):
    raise ValueError("supply a joint value_and_gradient(position, control) to bind_nuts")


def bind_nuts(module, *, value_and_gradient=None, logdensity=None, max_depth=10,
              divergence_threshold=1000):
    """Return step(key, position, logdensity, gradient, step_size, inverse_mass, control).

    The key belongs to this transition. The caller supplies the known density
    and gradient at the entry position. A step returns a dictionary containing
    the retained position, density, gradient and trajectory diagnostics. A
    recording emission also returns leaf arrays in evaluation order.

    For a black box, supply either a joint value_and_gradient(q, control) or
    a scalar logdensity(q, control) here. A module built from a model kernel
    already contains its target. Call bind_nuts(module, max_depth=...) and pass
    the data as control to step. The logdensity argument of step is always the
    number at the initial position.

    A module that draws from a stream (``nuts_randomness(:stream)``) gives
    step(chain_key, transition, position, ...) instead. ``chain_key`` is the
    same in every step. Pass one integer per chain with 64-bit JAX on.
    With it off, a Float32 step takes one typed Threefry key such as
    ``jax.random.key(17)``. A split or folded key starts its own chain.
    ``transition`` counts from 1 and the result gives the next number.
    In 32 bits the last step takes 2147483646. Check the range before
    passing a wider integer through ``jax.jit``, which can narrow it first.
    """
    max_depth = operator.index(max_depth)
    if not 1 <= max_depth <= 62:
        raise ValueError("max_depth must be in 1:62")
    if divergence_threshold < 0:
        raise ValueError("divergence_threshold must be nonnegative")
    if logdensity is not None:
        if value_and_gradient is not None:
            raise ValueError("supply one target binding")
        import jax

        def value_and_gradient(q, control):
            value, pullback = jax.vjp(lambda x: logdensity(x, control), q)
            # CPU contraction can fuse x*x-1 into a single FMA in the backward
            # pass, changing a gradient at an otherwise bit-identical position.
            pullback = jax.lax.platform_dependent(pullback, cpu=jax.lax.optimization_barrier,
                                                  default=lambda residuals: residuals)
            return value, pullback(jax.numpy.ones_like(value))[0]

    if value_and_gradient is None:
        kernel = module.transition
    else:
        if module.TARGET_BINDING is None:
            raise ValueError("the emitted target is a pure kernel with a fixed implementation")
        kernel = module.bind(**{module.TARGET_BINDING: value_and_gradient}).transition

    if getattr(module, "DRAWS_FROM_STREAM", False):
        import jax
        import numbers
        from rkm_stream import stream_key

        def step(chain_key, transition, position, logdensity, gradient, step_size, inverse_mass, control=(),
                 **inputs):
            # Only convert Python integers where a chain takes a 64-bit key.
            if jax.config.jax_enable_x64 and isinstance(chain_key, numbers.Integral):
                chain_key = stream_key(chain_key)
            args = module.pack_inputs(chain_key, transition, position, logdensity, gradient, step_size,
                                      inverse_mass, control, max_depth, divergence_threshold, **inputs)
            return dict(zip(module.OUTPUTS, kernel(*args), strict=True))

        return step

    def step(key, position, logdensity, gradient, step_size, inverse_mass, control=(), **inputs):
        # `inputs`: a value for every input that an extension added to the method.
        args = module.pack_inputs(key, position, logdensity, gradient, step_size,
                                  inverse_mass, control, max_depth, divergence_threshold, **inputs)
        return dict(zip(module.OUTPUTS, kernel(*args), strict=True))

    return step
