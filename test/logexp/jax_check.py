"""Execute the actual emitted modules against the native acceptance fixtures."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from importlib import import_module
import argparse
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from rkm_nuts import bind_nuts


def check(directory, parts, precisions):
    sys.path.insert(0, str(Path(directory).resolve()))
    checks = 0
    for typename, dtype in (("Float32", np.float32), ("Float64", np.float64)):
        if typename not in precisions:
            continue
        eps = np.finfo(dtype).eps

        def compare(value, expected):
            nonlocal checks
            actual = np.asarray(value)
            assert actual.dtype == dtype, actual.dtype
            assert actual.shape == np.shape(expected), (actual.shape, np.shape(expected))
            np.testing.assert_allclose(actual, expected, rtol=32*eps, atol=8*eps, equal_nan=True)
            checks += 1

        scalar = import_module(f"scalar_{typename}")
        points = np.array([-np.inf, -1000, -150, -100, -40, -20, -1, -eps, -0.0,
                           0, eps, 1, 16, 18, 33, 37, 100, 1000, np.inf, np.nan], dtype=dtype)
        with np.errstate(invalid="ignore"):
            compare(jax.jit(jax.vmap(scalar.softplus))(points), np.logaddexp(0, points))
            a, b = np.meshgrid(points, points)
            compare(jax.jit(jax.vmap(scalar.logaddexp))(a.ravel(), b.ravel()),
                    np.logaddexp(a.ravel(), b.ravel()))
        x = jnp.array([-100, -20, -1, -eps, 0, eps, 1, 20, 100], dtype=dtype)
        compare(jax.jit(jax.vmap(jax.grad(scalar.softplus)))(x), jax.nn.sigmoid(x))
        grad_add = jax.jit(jax.vmap(jax.grad(scalar.logaddexp, argnums=(0, 1))))
        for a, b in ((x, x), (x, jnp.zeros_like(x)), (jnp.zeros_like(x), x)):
            da, db = grad_add(a, b)
            compare(da, jax.nn.sigmoid(a-b))
            compare(db, jax.nn.sigmoid(b-a))
        infinities = jnp.array([-np.inf, np.inf], dtype=dtype)
        da, db = grad_add(infinities, infinities)
        compare(da, np.ones(2))
        compare(db, np.zeros(2))

        reference = tomllib.loads((Path(directory) / f"reference_{typename}.toml").read_text())
        center = import_module(f"centering_{typename}")
        mapping, inverse, geometry = map(jax.jit, (center.map, center.from_model, center.geometry))
        gradient = jax.jit(jax.grad(center.log_jacobian, argnums=0))
        for row in reference["centering"] if "centering" in parts else ():
            q, control = jnp.array(row["position"], dtype=dtype), jnp.array(row["control"], dtype=dtype)
            model, jacobian = mapping(q, control)
            compare(model, row["model"])
            compare(jacobian, row["jacobian"])
            locations, scales = geometry(model)
            compare(locations, row["locations"])
            compare(scales, row["scales"])
            recovered = np.asarray(inverse(model, control))
            assert recovered.dtype == dtype
            # Subtracting the location during inversion amplifies forward
            # rounding by 1/scale. Bound each cell's effect separately; a tiny
            # scale with zero location must not loosen the other coordinates.
            # The cells' effects are the first coordinates.
            bounds = np.full(q.shape, 8*eps, dtype=dtype)
            affine_scale = np.exp((1-np.asarray(control)) * np.asarray(row["scales"]))
            location = np.asarray(row["locations"])
            cells = len(location)
            bounds[:cells] += 32*eps*(np.abs(np.asarray(q)[:cells]) +
                np.abs(np.asarray(control)*location) + np.abs(location)/affine_scale)
            np.testing.assert_array_less(np.abs(recovered-np.asarray(q)), bounds)
            checks += 1
            compare(gradient(q, control), row["gradient"])

        for row in reference["nuts"] if "nuts" in parts else ():
            module = import_module(f"nuts_{row['rule']}_{typename}")
            scenario = row["scenario"]

            def target(q, control):
                if scenario == "gaussian":
                    return -jnp.vdot(q, q)/2, -q
                return jnp.asarray(0 if scenario == "flat" else -np.inf, dtype=dtype), jnp.zeros_like(q)

            step = jax.jit(bind_nuts(module, value_and_gradient=target, max_depth=3,
                                    divergence_threshold=np.inf))
            q = jnp.zeros(2, dtype=dtype)
            key = (jnp.array([1, 0.5], dtype=dtype), jnp.array([True, False, True]),
                   jnp.full(7, 0.37, dtype=dtype), jnp.full(3, 0.61, dtype=dtype))
            actual = step(key, q, jnp.asarray(0, dtype=dtype), -q,
                          jnp.asarray(0.125, dtype=dtype), jnp.ones_like(q))
            assert actual.keys() == row["outputs"].keys()
            for name, expected in row["outputs"].items():
                if np.asarray(actual[name]).dtype.kind in "biu":
                    assert np.shape(actual[name]) == np.shape(expected), name
                    np.testing.assert_array_equal(actual[name], expected)
                    checks += 1
                else:
                    compare(actual[name], expected)
            np.testing.assert_array_equal(np.asarray(actual["leaf_weights"]) == 0,
                                          np.asarray(row["outputs"]["leaf_weights"]) == 0)
        print(f"{typename}: scalar values/gradients and selected checks {parts} passed", flush=True)
    print(f"{checks} emitted comparisons passed; JAX {jax.__version__}; devices={jax.devices()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--parts", nargs="+", choices=("scalar", "centering", "nuts"), default=["centering", "nuts"],
                        help="Independent integration groups; scalar checks always run")
    parser.add_argument("--precision", nargs="+", choices=("Float32", "Float64"), default=["Float32", "Float64"])
    args = parser.parse_args()
    with jax.enable_x64(True):
        check(args.directory, args.parts, args.precision)
