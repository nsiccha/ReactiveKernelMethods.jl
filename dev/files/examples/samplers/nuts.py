import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import emitted  # noqa: F401  (import path for the emitted modules)
import jax
import jax.numpy as jnp
import nuts

def joint(q, control):
    return -jnp.dot(q, q) / 2, -q

compiled = nuts.bind(eval=joint)
q = jnp.zeros(8, dtype=jnp.float64)
args = nuts.pack_inputs(jax.random.key(731), q, 0.0, -q, 0.25, jnp.ones_like(q), (), 10, 1000.0)
out = dict(zip(compiled.OUTPUTS, jax.jit(compiled.transition)(*args)))
for name in ("position", "logdensity", "n_states", "depth", "turning", "diverged", "acceptance_rate"):
    print(name, out[name].tolist())
