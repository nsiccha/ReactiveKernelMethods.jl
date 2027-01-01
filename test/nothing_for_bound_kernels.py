"""Run the JAX modules of calls that hand a bound kernel `nothing`, beside Julia's values."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
import inspect
import json
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
folder = Path(sys.argv[1])
sys.path.insert(0, str(folder))

cases = json.loads((folder / "cases.json").read_text())
assert cases
for name, (given, expected) in cases.items():
    # Nothing is bound here: a kernel that stayed a call to Julia would refuse to run.
    transition = importlib.import_module(name).transition
    arguments = [np.asarray(given[p]) for p in inspect.signature(transition).parameters if p in given]
    actual = jax.jit(transition)(*arguments)
    np.testing.assert_allclose(actual[0], expected, rtol=1e-12, err_msg=name)
print("ran", len(cases), "modules")
