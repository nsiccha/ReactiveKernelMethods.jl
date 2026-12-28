"""Check replay shapes while tracing the emitted single-chain transitions."""
import sys

sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np
from same_shape import close

sys.path.insert(0, sys.argv[1])
import authored
import riemannian
import trajectory
import walk

jax.config.update("jax_enable_x64", True)


def target(q, control):
    return -jnp.dot(q, q) / 2, -q


def metric(q, control):
    return jnp.eye(q.size), jnp.zeros((q.size,) * 3)


def check(module, step, values, names):
    def run(**updates):
        args = values | updates
        prepared = module.prepare_data(*(args[n] for n in module.DATA)) if hasattr(module, "DATA") else {}
        return step(*(args[n] for n in module.INPUTS), **prepared)

    q = values["position"]
    if q.size == 2:
        for name in names:
            for shape in ((1,), (3,), (2, 1)):
                try:
                    run(**{name: jnp.ones(shape)})
                except ValueError as error:
                    assert f"{name} must be a vector matching position" in str(error), error
                else:
                    raise AssertionError((module, name, shape))
    result = dict(zip(module.OUTPUTS, run(), strict=True))
    if module is walk:
        expected = q + values["scale"] * values["noise"]
        np.testing.assert_array_equal(result["position"], expected)
        for n in (1, 3):
            output = dict(zip(module.OUTPUTS, run(control=jnp.ones(n)), strict=True))
            close(output["logdensity"], n - expected @ expected / 2)
    else:
        np.testing.assert_array_equal(result["position"], q)
        np.testing.assert_array_equal(result["gradient"], -q)


mh = jax.jit(walk.bind(logdensity=lambda q, data: jnp.sum(data) - q @ q / 2).transition)
hmc = jax.jit(trajectory.bind(value_and_gradient=target).transition)
rmhmc = jax.jit(riemannian.bind(value_and_gradient=target, metric_and_jacobian=metric).transition)
for position in (jnp.array([.25, -.5]), jnp.array([.25])):
    noise = jnp.array([1., -1.])[:position.size]
    check(walk, mh, dict(position=position, noise=noise, uniform=0., scale=.25,
                         control=jnp.ones(1)), ("noise",))
    common = dict(position=position, uniform=0., control=(), step_size=.125, n_steps=0,
                  logdensity=-position @ position / 2, gradient=-position)
    check(trajectory, hmc, dict(common, momentum=noise, inverse_mass=jnp.ones_like(position)),
          ("momentum", "gradient"))
    check(riemannian, rmhmc, dict(common, noise=noise, max_iterations=50, tolerance=1e-8,
                                 reverse_tolerance=1e-7), ("noise", "gradient"))

inputs = dict(position=jnp.array([.25, -.5]), noise=jnp.ones(1))
result, = jax.jit(authored.transition)(*(inputs[name] for name in authored.INPUTS))
np.testing.assert_array_equal(result, inputs["position"] + 1.)
