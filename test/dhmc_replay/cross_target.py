"""Compare JIT-compiled injected transitions with cross_target.jl's interpreter results."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from importlib import import_module
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np
from rkm_nuts import bind_nuts


def compare(directory):
    directory = Path(directory).resolve()
    sys.path.insert(0, str(directory))
    fixture = tomllib.loads(Path(__file__).with_name("trajectories.toml").read_text())
    rows = {case["name"]: case for case in fixture["case"]}
    runs = tomllib.loads((directory / "cross_target.toml").read_text())["runs"]
    for run in runs:
        case, depth = rows[run["case"]], run["depth"]
        q = jnp.array(case["position"])
        inverse_mass = jnp.array(case["inverse_mass"])
        metric = "diagonal" if inverse_mass.ndim == 1 else "dense"
        module = import_module(f"nuts_{run['rule']}_{metric}_float64_injected_leaves")
        def target(q, control):
            return -jnp.vdot(q, q) / 2, -q
        step = jax.jit(bind_nuts(module, value_and_gradient=target, max_depth=depth,
                                 divergence_threshold=-case["min_delta"]))
        uniforms = fixture["uniforms"]
        directions = jnp.array([bool((case["directions"] >> i) & 1) for i in range(depth)], dtype=bool)
        key = (jnp.array(case["momentum"]), directions,
               jnp.array(np.resize(uniforms, 2 ** depth - 1)), jnp.array(np.resize(uniforms, depth)))
        result = step(key, q, *target(q, ()), case["step_size"], inverse_mass)
        assert result.keys() == run["outputs"].keys()
        for name, reference in run["outputs"].items():
            got = np.asarray(result[name])
            message = f"{case['name']} {run['rule']} depth={depth} {name}"
            assert got.shape == np.shape(reference), (message, got.shape, np.shape(reference))
            if got.dtype.kind in "biu":
                np.testing.assert_array_equal(got, reference, err_msg=message)
            else:
                # Julia and XLA can contract the multiply-add in leapfrog and
                # reduce target energies differently. Compare every coordinate.
                eps = np.finfo(got.dtype).eps
                np.testing.assert_allclose(got, reference, rtol=32*eps, atol=8*eps,
                                           equal_nan=True, err_msg=message)
            if name == "leaf_weights":
                np.testing.assert_array_equal(got == 0, np.asarray(reference) == 0, err_msg=message)
    print(f"{len(runs)} injected JAX transitions matched every interpreter and native output")


if __name__ == "__main__":
    with jax.enable_x64(True):
        compare(sys.argv[1])
