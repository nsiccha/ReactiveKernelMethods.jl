import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import emitted  # noqa: F401  (import path for the emitted modules)
import jax
import jax.numpy as jnp
import hmc as module

q = jnp.array([0.25, -0.5], dtype=jnp.float64)
draw = jnp.array([0.5, 0.375], dtype=q.dtype)
def joint(q, control):
    return -jnp.dot(q, q) / 2, -q
value, gradient = joint(q, ())
bound = module.bind(value_and_gradient=joint)
args = (q, draw, 0.2, 0.125, 3, jnp.ones_like(q), (), value, gradient)
out = dict(zip(bound.OUTPUTS, jax.jit(bound.transition)(*args)))
for name, result in out.items():
    print(name, result.tolist())
