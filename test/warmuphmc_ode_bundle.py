"""A Float32 bundle of a model with an ODE solve evaluates, in float32.

Usage: python3 -B test/warmuphmc_ode_bundle.py <directory written by test/warmuphmc_ode_bundle.jl>

A Float32 bundle keeps the caller's precision mode, and a Float64 bundle needs
JAX's 64-bit mode, so this script switches that mode on itself, as a caller
that loads both does. Until ReactiveKernels 0.1.367 an emitted Float32 ODE
solve returned float64 in that mode, so the density failed with
``TypeError: cond branches must have equal output types``. The Float32
bundle's value and gradient at the start must be finite float32 and agree with
the Float64 bundle's.
Put RKM's ``python`` directory on PYTHONPATH.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path

import jax

# The caller chooses the precision mode: 64-bit on, before any bundle loads.
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_bundle import WarmupHMCBundle


def evaluate(directory):
    bundle = WarmupHMCBundle(directory, chains=2, init="start")
    assert jax.config.jax_enable_x64, "loading a bundle keeps the caller's 64-bit mode on"
    metadata = json.loads((Path(directory) / "export.json").read_text())
    prepared = bundle.prepare(metadata["inputs"])
    position = jnp.asarray(metadata["start"], dtype=bundle.dtype)
    control = jnp.zeros(0, dtype=bundle.dtype)
    value, gradient = jax.jit(jax.value_and_grad(bundle.logdensity(prepared)))(position, control)
    assert value.dtype == bundle.dtype and gradient.dtype == bundle.dtype, (value.dtype, gradient.dtype)
    assert np.isfinite(value) and np.all(np.isfinite(gradient)), (value, gradient)
    return np.asarray(value, dtype=np.float64), np.asarray(gradient, dtype=np.float64)


root = Path(sys.argv[1])
# Float32 first, so only the caller's 64-bit mode is on while it evaluates,
# not anything a Float64 bundle's method.py sets when it loads.
value32, gradient32 = evaluate(root / "Float32")
value64, gradient64 = evaluate(root / "Float64")
np.testing.assert_allclose(value32, value64, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(gradient32, gradient64, rtol=1e-3, atol=1e-3)
print(f"ODE bundle: float32 value {value32:.6f} against float64 {value64:.6f}; "
      f"largest gradient difference {np.max(np.abs(gradient32 - gradient64)):.2e}")
