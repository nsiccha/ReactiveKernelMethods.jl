"""Run the modules that compare.jl wrote, under jit, and compare each with the values of plain Julia.

Arguments: the directory with a module `<name>.py` and its inputs and expected outputs `<name>.case` for each text, and
the table to write: name, `right`, `wrong` or `stops`, seconds of the CPU, and the values or what the error says.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
import pathlib
import time

import jax
import numpy as np

directory, table = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
sys.path.insert(0, str(directory))
jax.config.update("jax_enable_x64", True)


def agrees(actual, expected):
    """The same shape, and the same numbers up to rounding.

    A named tuple that the update writes comes back as a dictionary. One that it only reads comes back as it was given,
    as the tuple of its values in the order of its fields.
    """
    if isinstance(expected, dict):
        if isinstance(actual, tuple):
            return agrees(actual, tuple(expected.values()))
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            agrees(actual[name], value) for name, value in expected.items()
        )
    if isinstance(expected, tuple):
        return isinstance(actual, tuple) and len(actual) == len(expected) and all(map(agrees, actual, expected))
    if expected is None or actual is None:
        return actual is expected
    actual, expected = np.asarray(actual), np.asarray(expected)
    return actual.shape == expected.shape and np.allclose(
        actual.astype(float), expected.astype(float), rtol=1e-12, atol=1e-13, equal_nan=True
    )


def outcome(name):
    inputs, expected = eval((directory / f"{name}.case").read_text(), {"np": np, "nan": np.nan, "inf": np.inf})
    try:
        actual = jax.block_until_ready(jax.jit(importlib.import_module(name).transition)(*inputs))
        return ("right" if agrees(actual, expected) else "wrong"), repr(actual)
    except Exception as error:
        return "stops", f"{type(error).__name__}: {error}"


with table.open("w") as rows:
    jax.jit(lambda x: x + 1)(1.0).block_until_ready()
    print("startup", "", time.process_time(), "", sep="\t", file=rows)
    for case in sorted(directory.glob("*.case")):
        start = time.process_time()
        verdict, words = outcome(case.stem)
        jax.clear_caches()
        print(case.stem, verdict, time.process_time() - start, " ".join(words.split())[:300], sep="\t", file=rows, flush=True)
