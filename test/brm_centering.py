"""Native BRM oracle against RK-emitted maps, on CPU or CUDA.

First run test/brm_centering.jl with RKM_BRM_OUTPUT pointing to the same directory.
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

root = Path(os.environ.get("RKM_BRM_OUTPUT", Path(__file__).parent / "generated_brm"))
if sys.argv[1:]:
    cases = [root / name / "centering.py" for name in sys.argv[1:]]
else:
    cases = sorted(root.glob("*/centering.py"))
    assert len(cases) >= 5, f"missing Julia-generated BRM fixtures in {root}"
if os.environ.get("RKM_REQUIRE_GPU") == "1":
    assert jax.default_backend() == "gpu", jax.devices()

for file in cases:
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
    for trial in (1, 2):
        def fixture(name):
            return np.loadtxt(file.parent / f"{name}{trial}.csv", delimiter=",")
        x, control = jnp.asarray(fixture("x")), jnp.asarray(fixture("control"))
        y, lj = forward(x, control)
        np.testing.assert_allclose(y, fixture("model"), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lj, fixture("jac"), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inverse(y, control), x, rtol=1e-12, atol=1e-12)
        loc, ls = geometry(y)
        np.testing.assert_allclose(jnp.stack((loc, ls), axis=1), fixture("geometry"), rtol=1e-12, atol=1e-12)
        level_frame = (file.parent / f"expanded{trial}.csv").exists()
        if level_frame:
            expanded = jnp.asarray(fixture("expanded"))
            full, full_jac = forward(x, expanded)
            np.testing.assert_allclose(full, fixture("independent"), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(full_jac, lj, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(inverse(full, expanded), x, rtol=1e-12, atol=1e-12)
        # The Julia reference weights each coordinate by the same fixture values.
        weight = 1/np.maximum(1, np.abs(fixture("model")))
        np.testing.assert_allclose(gradient(x, control, weight), fixture("map_gradient"), rtol=1e-5, atol=1e-5)
        # Transport a covector to the model frame and back.
        _, to_model = jax.vjp(lambda v: inverse(v, control), y)
        _, to_sampler = jax.vjp(lambda v: forward(v, control)[0], x)
        np.testing.assert_allclose(to_sampler(to_model(x)[0])[0], x, rtol=1e-9, atol=1e-9)
        # The declared Jacobian also agrees with direct differentiation.
        jac = jax.jit(jax.jacfwd(lambda v: module.map(v, control)[0]))(x)
        sign, logdet = jnp.linalg.slogdet(jac)
        # Each nontrivial grouping reflection reverses orientation. Walks
        # have their own common-effect rotations.
        orientation = np.loadtxt(file.parent / "orientation.csv")
        np.testing.assert_allclose(abs(sign) if level_frame else sign, 1 if level_frame else orientation)
        np.testing.assert_allclose(logdet, lj, rtol=1e-11, atol=1e-11)
    print(file.parent.name, "map/inverse/geometry/Jacobian/gradient passed", flush=True)
print("BRM public-row parity passed on", jax.default_backend(), jax.devices())
