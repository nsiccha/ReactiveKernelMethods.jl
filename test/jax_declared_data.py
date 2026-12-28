"""Run the modules that test/jax_declared_data.jl wrote, and compare each result with the interpreter's.

`cases.py` in the directory gives, for each module, the names it exports as
`INPUTS`, `DATA` and `OUTPUTS`, the entry values, and what the interpreter
returned for them.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import numpy as np
from same_shape import equal

sys.path.insert(0, sys.argv[1])
jax.config.update("jax_enable_x64", True)


def value(v):
    return np.bool_(v) if isinstance(v, bool) else np.asarray(v, dtype=np.float64)


cases = importlib.import_module("cases").CASES
for name, inputs, data, outputs, given, fixed, expected in cases:
    module = importlib.import_module(name)
    exported = (module.INPUTS, module.DATA, module.OUTPUTS)
    assert exported == (inputs, data, outputs), (name, exported)
    arguments = tuple(value(v) for v in given)
    # Plainly, and compiled: `prepare_data` once, then the transition.
    for transition in (module.transition, jax.jit(module.transition)):
        result = transition(*arguments, **module.prepare_data(*(value(v) for v in fixed)))
        assert len(result) == len(expected), (name, len(result), len(expected))
        for output, got, want in zip(outputs, result, expected):
            equal(got, value(want), err_msg=f"{name}: {output}")
print(f"{len(cases)} modules with declared data agree with the interpreter on {jax.devices()}")
