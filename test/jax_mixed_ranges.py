"""Prepared range metadata survives records carrying per-call controls."""
import sys

sys.dont_write_bytecode = True

import importlib

import jax
import numpy as np
from same_shape import equal

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])
x = np.arange(1.0, 9.0)
cases = 0
for name in ("mixed", "nested", "unpacked", "repeated"):
    module = importlib.import_module(name)
    assert module.DATA == ("data",), module.DATA
    assert set(module.INPUTS) == {"x", "control"}, module.INPUTS
    step = jax.jit(module.transition)

    def arguments(position, control):
        values = {"x": position, "control": control}
        return tuple(values[key] for key in module.INPUTS)

    for modes in ([2, 3], [2, 2], [2, 2, 2], [0, 3], []):
        raw = {"modes": np.array(modes, dtype=np.int64)}
        saved = raw["modes"].copy()
        prepared = module.prepare_data(raw)
        count = int(np.prod(raw["modes"]))
        for control in (1.5, -2.0):
            expected = np.sum(x[:count] ** 2) + control
            result = step(*arguments(x, np.float64(control)), **prepared)
            if name == "repeated":
                np.testing.assert_array_equal(result, (2 * expected + 1, control + 2))
            else:
                np.testing.assert_array_equal(result, (expected,))
                # The changing record field is still differentiable; prepared
                # metadata does not accidentally capture this call's control.
                value = lambda position, c: module.transition(*arguments(position, c), **prepared)[0]
                gx, gc = jax.jit(jax.grad(value, argnums=(0, 1)))(x, np.float64(control))
                expected_gradient = np.zeros_like(x)
                expected_gradient[:count] = 2 * x[:count]
                np.testing.assert_array_equal(gx, expected_gradient)
                equal(gc, 1.0)
            cases += 1
        np.testing.assert_array_equal(raw["modes"], saved)
    np.testing.assert_array_equal(x, np.arange(1.0, 9.0))
print(f"Mixed-record ranges: {cases} JIT/native-formula cases passed")
