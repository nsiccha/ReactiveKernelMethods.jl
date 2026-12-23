"""Run the JAX modules of test/pathfinder_method.jl once each and hold them to what Julia returned.

Usage: python test/optimization_jax.py <directory written by test/pathfinder_method.jl>

The directory holds `optimization_cases.py` and one module `<name>.py` for each of its cases. A case is the
module's name, the inputs of one call by name and the outputs Julia returned for them. Every output of a case is
compared: a float within RTOL and ATOL, and an integer, a Boolean and a stream exactly. The path of an optimizer
repeats its arithmetic, so the last digits of JAX and of Julia differ by more than one rounding; the tolerance is
far above that and far below any fault of a formula.

Every difference is printed, and then the exit status says whether there was one.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parents[1] / "python")]

RTOL, ATOL = 1e-8, 1e-10


def parts(value):
    """The arrays of one output. A stream is its key and its counter, as a dictionary or in that order."""
    if isinstance(value, dict):
        return [np.asarray(value[name]) for name in ("key", "counter")]
    if isinstance(value, (tuple, list)):
        return [np.asarray(part) for part in value]
    return [np.asarray(value)]


def difference(got, expected):
    """What tells the two arrays apart, or nothing."""
    if got.shape != expected.shape:
        return f"shape {got.shape}, expected {expected.shape}"
    if expected.dtype.kind == "f":
        if np.allclose(got, expected, rtol=RTOL, atol=ATOL, equal_nan=True):
            return None
        return f"largest difference {np.nanmax(np.abs(got - expected)):.3e}: {got} expected {expected}"
    if np.array_equal(got, expected):
        return None
    return f"{got} expected {expected}"


differences = []
for name, inputs, expected in importlib.import_module("optimization_cases").CASES:
    module = importlib.import_module(name)
    result = jax.jit(module.transition)(*(inputs[input] for input in module.INPUTS))
    jax.block_until_ready(result)
    got = dict(zip(module.OUTPUTS, result, strict=True))
    for output, value in expected.items():
        for a, b in zip(parts(got[output]), parts(value), strict=True):
            found = difference(a, b)
            if found is not None:
                differences.append(f"{name} {output}: {found}")
    print(name, "ran:", ", ".join(expected))

for line in differences:
    print("DIFFERENT", line)
sys.exit(1 if differences else 0)
