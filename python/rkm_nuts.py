"""Bind an emitted reactive NUTS transition to a target and trajectory settings."""
import operator


def value_gradient(position, control):
    raise ValueError("supply a joint value_and_gradient(position, control) to bind_nuts")


def bind_nuts(module, *, value_and_gradient=None, max_depth=10, divergence_threshold=1000):
    """Return step(key, position, logdensity, gradient, step_size, inverse_mass, control).

    The key belongs to this transition. The caller supplies the known density
    and gradient at the entry position. A step returns a dictionary containing
    the retained position, density, gradient and trajectory diagnostics. A
    recording emission also returns leaf arrays in evaluation order.
    """
    max_depth = operator.index(max_depth)
    if max_depth < 0 or divergence_threshold < 0:
        raise ValueError("max_depth and divergence_threshold must be nonnegative")
    if value_and_gradient is None:
        kernel = module.transition
    else:
        if module.TARGET_BINDING is None:
            raise ValueError("the emitted target is a pure kernel with a fixed implementation")
        kernel = module.bind(**{module.TARGET_BINDING: value_and_gradient}).transition

    def step(key, position, logdensity, gradient, step_size, inverse_mass, control=()):
        args = module.pack_inputs(key, position, logdensity, gradient, step_size,
                                  inverse_mass, control, max_depth, divergence_threshold)
        return dict(zip(module.OUTPUTS, kernel(*args), strict=True))

    return step
