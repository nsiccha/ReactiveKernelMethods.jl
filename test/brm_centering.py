"""Run by test/brm_centering.jl to compare emitted maps with native BRM on CPU or CUDA.

For a separate run, point RKM_BRM_OUTPUT at the directory that test wrote.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib.util
import os
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from same_shape import close

root = Path(os.environ.get("RKM_BRM_OUTPUT", Path(__file__).parent / "generated_brm"))
cases = sorted(root.glob("*/centering.py"))
assert len(cases) >= 5, f"missing Julia-generated BRM fixtures in {root}"
if os.environ.get("RKM_REQUIRE_GPU") == "1":
    assert jax.default_backend() == "gpu", jax.devices()

for file in cases:
    print("BRM centering in JAX:", file.parent.name, flush=True)
    spec = importlib.util.spec_from_file_location(file.parent.name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    forward = jax.jit(module.map)
    inverse = jax.jit(module.inverse)
    geometry = jax.jit(module.geometry)

    def quadratic(x, control, weight):
        y, lj = module.map(x, control)
        return lj - jnp.sum((weight*y)**2)/2

    gradient = jax.jit(jax.grad(quadratic))
    orientation = np.loadtxt(file.parent / "orientation.csv")
    for trial in (1, 2):
        print(file.parent.name, "trial", trial, flush=True)
        def fixture(name):
            return np.loadtxt(file.parent / f"{name}{trial}.csv", delimiter=",")
        x, control = jnp.asarray(fixture("x")), jnp.asarray(fixture("control"))
        y, lj = forward(x, control)
        np.testing.assert_allclose(y, fixture("model"), rtol=1e-12, atol=1e-12)
        close(lj, fixture("jac"), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inverse(y, control), x, rtol=1e-12, atol=1e-12)
        loc, ls = geometry(y)
        np.testing.assert_allclose(jnp.stack((loc, ls), axis=1), fixture("geometry"), rtol=1e-12, atol=1e-12)
        level_frame = (file.parent / f"expanded{trial}.csv").exists()
        if level_frame:
            expanded = jnp.asarray(fixture("expanded"))
            full, full_jac = forward(x, expanded)
            np.testing.assert_allclose(full, fixture("independent"), rtol=1e-12, atol=1e-12)
            close(full_jac, lj, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(inverse(full, expanded), x, rtol=1e-12, atol=1e-12)
        # The Julia reference weights each coordinate by the same fixture values.
        weight = 1/np.maximum(1, np.abs(fixture("model")))
        np.testing.assert_allclose(gradient(x, control, weight), fixture("map_gradient"), rtol=1e-5, atol=1e-5)
        # Transport a covector through the grouping map and its inverse.
        if file.parent.name in ("means", "means_crossed", "means_nested", "correlated", "known"):
            _, to_model = jax.vjp(lambda v: inverse(v, control), y)
            _, to_sampler = jax.vjp(lambda v: forward(v, control)[0], x)
            close(to_sampler(to_model(x)[0])[0], x, rtol=1e-9, atol=1e-9)
        # The declared Jacobian also agrees with direct differentiation.
        jac = jax.jit(jax.jacfwd(lambda v: module.map(v, control)[0]))(x)
        sign, logdet = jnp.linalg.slogdet(jac)
        # Each nontrivial grouping reflection reverses orientation. Walks
        # have their own common-effect rotations.
        close(abs(sign) if level_frame else sign, 1 if level_frame else orientation)
        close(logdet, lj, rtol=1e-11, atol=1e-11)
    print(file.parent.name, "map/inverse/geometry/Jacobian/gradient passed", flush=True)
print("BRM public-row parity passed on", jax.default_backend(), jax.devices())
