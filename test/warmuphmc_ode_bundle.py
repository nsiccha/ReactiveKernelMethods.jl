"""A Float32 bundle of a model with an ODE solve evaluates, in float32.

Usage: kb-jax-python -B test/warmuphmc_ode_bundle.py <directory written by test/warmuphmc_ode_bundle.jl>

Loading a bundle switches JAX's 64-bit mode on (its ``method.py`` does), and
until ReactiveKernels 0.1.367 an emitted Float32 ODE solve returned float64
there, so the density failed with ``TypeError: cond branches must have equal
output types``. The Float32 bundle's value and gradient at the start must be
finite float32 and agree with the Float64 bundle's.
Put RKM's ``python`` directory on PYTHONPATH.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rkm_bundle import WarmupHMCBundle


def evaluate(directory):
    bundle = WarmupHMCBundle(directory, chains=2, init="start")
    assert jax.config.jax_enable_x64, "a loaded bundle runs with 64-bit mode on"
    metadata = json.loads((Path(directory) / "export.json").read_text())
    prepared = bundle.prepare(metadata["inputs"])
    position = jnp.asarray(metadata["start"], dtype=bundle.dtype)
    control = jnp.zeros(0, dtype=bundle.dtype)
    value, gradient = jax.jit(jax.value_and_grad(bundle.logdensity(prepared)))(position, control)
    assert value.dtype == bundle.dtype and gradient.dtype == bundle.dtype, (value.dtype, gradient.dtype)
    assert np.isfinite(value) and np.all(np.isfinite(gradient)), (value, gradient)
    return np.asarray(value, dtype=np.float64), np.asarray(gradient, dtype=np.float64)


root = Path(sys.argv[1])
# Float32 first: a float64 export refuses to load before 64-bit mode is on.
value32, gradient32 = evaluate(root / "Float32")
value64, gradient64 = evaluate(root / "Float64")
np.testing.assert_allclose(value32, value64, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(gradient32, gradient64, rtol=1e-3, atol=1e-3)
print(f"ODE bundle: float32 value {value32:.6f} against float64 {value64:.6f}; "
      f"largest gradient difference {np.max(np.abs(gradient32 - gradient64)):.2e}")
