"""Run the methods emitted by bound_cells.jl and compare them with the values that Julia gives."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np


def main(directory):
    sys.path.insert(0, directory)
    cases = importlib.import_module("cases")
    for name, expected in cases.EXPECTED.items():
        module = importlib.import_module(name)
        given = [np.array(cases.GIVEN[n]) for n in module.INPUTS]
        (value,) = jax.jit(module.transition)(*given)
        np.testing.assert_allclose(value, np.array(expected), err_msg=name)
    print(f"bound cells: JAX matches in {len(cases.EXPECTED)} cases")


if __name__ == "__main__":
    main(*sys.argv[1:])
