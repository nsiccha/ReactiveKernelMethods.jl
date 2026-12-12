"""Run the bound low-rank NUTS segment and the step-size searches under JAX.

The low-rank segment agrees with native Julia to rounding; with every column
unused it equals the diagonal segment bit for bit.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
import json
import os

import jax
import numpy as np

directory = sys.argv[1]
sys.path.insert(0, directory)
jax.config.update("jax_enable_x64", True)


def value(name, x):
    if name == "variates":
        return tuple(np.asarray(v) for v in x)
    if isinstance(x, dict):
        return tuple(value(k, v) for k, v in x.items())
    if isinstance(x, bool):
        return np.bool_(x)
    if isinstance(x, int):
        return np.int64(x)
    if isinstance(x, float):
        return np.float64(x)
    return np.asarray(x)


def call(module, inputs):
    step = jax.jit(module.transition)
    prepared = module.prepare_data(*(inputs[n] for n in module.DATA)) if hasattr(module, "DATA") else {}
    outputs = step(*(value(n, inputs[n]) for n in module.INPUTS), **prepared)
    return dict(zip(module.OUTPUTS, outputs, strict=True))


def compare(got, want, label, exact=False):
    if isinstance(want, dict):
        if isinstance(got, tuple):
            got = dict(zip(want, got, strict=True))
        assert got.keys() == want.keys(), (label, got.keys(), want.keys())
        for field in want:
            compare(got[field], want[field], f"{label}.{field}", exact)
        return
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want), label
        for i, (x, y) in enumerate(zip(got, want, strict=True)):
            compare(x, y, f"{label}[{i}]", exact)
        return
    x, y = np.asarray(got), np.asarray(want)
    assert x.shape == y.shape, (label, x.shape, y.shape)
    if exact:
        assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), (label, x, y)
    elif y.dtype.kind == "f":
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12, err_msg=label)
    else:
        np.testing.assert_array_equal(x, y, err_msg=label)


with open(os.path.join(directory, "values.json")) as f:
    values = json.load(f)
lowrank = importlib.import_module("bound_lowrank")
diagonal = importlib.import_module("bound_diagonal")
assert getattr(lowrank, "DATA", ()) == getattr(diagonal, "DATA", ()) == tuple(values["data"])
assert lowrank.OUTPUTS == diagonal.OUTPUTS

for k, case in enumerate(values["cases"]):
    compare(call(lowrank, case["inputs"]), case["expected"], f"case {k}")

for k, case in enumerate(values["unused"]):
    got, want = call(lowrank, case["lowrank"]), call(diagonal, case["diagonal"])
    compare(got, want, f"unused {k}", exact=True)

print(f"low-rank {lowrank.OUTPUTS} in JAX: {len(values['cases'])} cases to rounding, "
      f"{len(values['unused'])} without directions bit for bit")
