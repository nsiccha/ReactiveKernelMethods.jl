import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import emitted  # noqa: F401  (import path for the emitted modules)
import jax
import jax.numpy as jnp
from harmonic_trajectory import transition

jax.config.update("jax_enable_x64", True)
q, p, energy = jax.jit(transition)(
    jnp.array([0.25, -0.5]), jnp.array([1.0, 0.0]), 0.1, 4
)
for name, result in (("q", q), ("p", p), ("energy", energy)):
    print(name, result.tolist())
