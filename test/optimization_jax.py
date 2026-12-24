"""Run the JAX modules of an optimizer test once each and hold them to what Julia returned.

Usage: python test/optimization_jax.py <directory written by `holds_jax_values` of test/optimization_targets.jl>

The directory holds `optimization_cases.py` and one module `<name>.py` for each of its cases. A case is the
module's name, the inputs of one call by name and the outputs Julia returned for them, or a tuple of calls with the
tuple of their outputs, which are the lanes of one map. A module is mapped and compiled as its mode asks
(`rkm_checks.Checks.of`): one written with `runtime_checks = :checkify`, as a module of several lanes is, with
`rkm_checks.lanes` and `rkm_checks.compiled`, and one written with the default with `jax.vmap` and `jax.jit`.

Every output of a case is compared: a float must have Julia's type and lie within TOLERANCES, and an integer, a
Boolean and a stream are compared exactly. The path of an optimizer repeats its arithmetic, so the last digits of
JAX and of Julia differ by more than one rounding; the tolerances are far above that and far below any fault of a
formula.

Every difference is printed, and so is a case that raised, after which the others still run. Then the exit status
says whether there was one.
"""
import sys
import traceback

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parents[1] / "python")]
from rkm_checks import Checks

TOLERANCES = {"float64": (1e-8, 1e-10), "float32": (1e-5, 1e-6)}  # relative and absolute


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
        if got.dtype != expected.dtype:
            return f"type {got.dtype}, expected {expected.dtype}"
        rtol, atol = TOLERANCES[expected.dtype.name]
        if np.allclose(got, expected, rtol=rtol, atol=atol, equal_nan=True):
            return None
        return f"largest difference {np.nanmax(np.abs(got - expected)):.3e}: {got} expected {expected}"
    if np.array_equal(got, expected):
        return None
    return f"{got} expected {expected}"


def shared(values):
    """Whether every lane is given the same value."""
    leaves = [jax.tree.leaves(value) for value in values]
    return all(np.array_equal(a, b) for lane in leaves[1:] for a, b in zip(leaves[0], lane, strict=True))


def run(module, calls):
    """The results of the calls: of one call by itself, and of several as the lanes of one map, which maps the
    inputs that differ between them, as a caller who maps over streams writes it.

    The map and the compilation are those of the module's mode. Under `jax.vmap` JAX also computes the lanes of a
    loop that have ended and the arm of a branch that a lane does not take. A module written with
    `runtime_checks = :checkify` holds a check of such a computation back with its other results, and a check that
    a lane did fail raises here as checkify's `JaxRuntimeError`, a `ValueError`. A default module calls the host
    from every check that JAX computes, so under the map it can raise for a lane that never ran the check."""
    checks = Checks.of(module)
    given = [[call[name] for call in calls] for name in module.INPUTS]
    if len(calls) == 1:
        results = (checks.compiled(module.transition)(*(values[0] for values in given)),)
    else:
        axes = tuple(None if shared(values) else 0 for values in given)
        stacked = (values[0] if axis is None else jax.tree.map(lambda *lanes: np.stack(lanes), *values)
                   for values, axis in zip(given, axes))
        mapped = checks.compiled(checks.lanes(module.transition, in_axes=axes))(*stacked)
        results = tuple(jax.tree.map(lambda value: value[lane], mapped) for lane in range(len(calls)))
    return jax.block_until_ready(results)


differences = []
for name, inputs, expected in importlib.import_module("optimization_cases").CASES:
    calls, wanted = (inputs, expected) if isinstance(inputs, tuple) else ((inputs,), (expected,))
    try:
        module = importlib.import_module(name)
        results = run(module, calls)
    except Exception:
        traceback.print_exc()
        differences.append(f"{name}: raised, as printed above")
        continue
    for lane, (result, values) in enumerate(zip(results, wanted, strict=True)):
        got = dict(zip(module.OUTPUTS, result, strict=True))
        for output, value in values.items():
            for a, b in zip(parts(got[output]), parts(value), strict=True):
                found = difference(a, b)
                if found is not None:
                    differences.append(f"{name}, call {lane}, {output}: {found}")
    print(name, "ran:", ", ".join(wanted[0]))

for line in differences:
    print("DIFFERENT", line)
sys.exit(1 if differences else 0)
