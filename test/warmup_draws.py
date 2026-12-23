"""The warm-ups whose draws are kernels, emitted to JAX, against the interpreter.

Usage: python test/warmup_draws.py <directory written by test/warmup_draws.jl>

Each case is a module, a chain's first state and its state after some rounds
of the Julia interpreter. The module's only bound function is the target. Its
rounds must end in the interpreter's state: keys, counts and flags exactly, and
floating-point values to a scaled deviation of 1e-7 (the two compilers round
differently). A case with a spec starts from the state that
``rkm_warmuphmc.warmuphmc_state`` builds from it and an integer key.
Put RKM's ``python`` directory on PYTHONPATH.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib.util
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_warmuphmc import warmuphmc_state

DTYPES = {"Float64": jnp.float64, "Float32": jnp.float32, "Int64": jnp.int64, "Bool": jnp.bool_}


def value(entry):
    if "tuple" in entry:
        return tuple(value(v) for v in entry["tuple"])
    data = entry.get("values", entry.get("value"))
    convert = lambda v: {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}.get(v, v) if isinstance(v, str) else v
    data = [convert(v) for v in data] if isinstance(data, list) else convert(data)
    array = jnp.asarray(data, dtype=DTYPES[entry["dtype"]])
    return array.reshape(tuple(entry["shape"])) if "shape" in entry else array


def check(case, directory):
    name = case["name"]
    spec = importlib.util.spec_from_file_location(f"warmup_draws_{name}", directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scales = jnp.asarray(case["scales"])

    # The native target's own formulas (test/warmuphmc_targets.jl), so both sides round alike.
    def value_and_gradient(q, control):
        return -jnp.sum((q / scales) ** 2) / 2, -q / scales ** 2

    method = module.bind(value_and_gradient=value_and_gradient)
    state = method.initialize(**{n: value(v) for n, v in case["initial"].items()})
    if "spec" in case:
        # The package's loader builds the same first state from the exported spec and an integer key.
        built = warmuphmc_state(method, case["spec"], key=case["key"], position=case["position"],
                                inverse_mass=case["inverse_mass"], dtype=jnp.float64)
        for entry in case["spec"]:
            index = method.QUANTITIES.index(entry["name"])
            if entry["kind"] == "stream_key":
                assert built[0][index].dtype == jnp.int64, entry["name"]
        for quantity in ("chain_key", "position", "inverse_mass", "step_size"):
            index = method.QUANTITIES.index(quantity)
            np.testing.assert_array_equal(built[0][index], state[0][index], err_msg=quantity)
        state = built
    run = jax.jit(method.run)
    for _ in range(case["rounds"]):
        state = run(state)
    checked, worst, failures = 0, 0.0, []
    for quantity, expected in case["final"].items():
        got = jax.tree.map(np.asarray, state[0][method.QUANTITIES.index(quantity)])
        want = jax.tree.map(np.asarray, value(expected))
        for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
            if g.dtype.kind == "f":
                both = np.isfinite(g) & np.isfinite(w)
                error = float(np.max(np.where(both, np.abs(g - w) / np.maximum(np.abs(w), 1.0), 0.0), initial=0.0))
                worst = max(worst, error)
                ok = error <= 1e-7 and np.array_equal(np.isfinite(g), np.isfinite(w))
            else:
                ok = g.dtype == w.dtype and np.array_equal(g, w)
            if not ok:
                failures.append(quantity)
            checked += 1
    if failures:
        raise AssertionError(f"{name}: {len(failures)} of {checked} carried values differ: {failures[:20]}")
    print(f"{name}: {checked} carried values agree with the interpreter after {case['rounds']} rounds; "
          f"largest scaled deviation {worst:.1e}")


def main(directory):
    directory = Path(directory)
    for case in json.loads((directory / "cases.json").read_text()):
        check(case, directory)


if __name__ == "__main__":
    main(sys.argv[1])
