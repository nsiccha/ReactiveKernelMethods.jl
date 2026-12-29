"""Run the direct JAX module of each NUTS rule and compare it with the native transition."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import numpy as np
from same_shape import close

sys.path[:0] = [sys.argv[1], str(__import__("pathlib").Path(__file__).resolve().parents[1] / "python")]
jax.config.update("jax_enable_x64", True)

for rule in ("dynamichmc", "stan", "blackjax"):
    module = importlib.import_module(f"direct_{rule}")
    run = jax.jit(module.run)
    depths = []
    for values, expected in importlib.import_module(f"cases_{rule}").CASES:
        state = run(module.initialize(**values))
        for quantity, value in expected.items():
            _, computed = module.READERS[module.QUANTITIES.index(quantity)](state)
            close(computed, value, rtol=1e-12, atol=1e-12, err_msg=f"{rule} {quantity}")
        depths.append((int(expected["depth"]), bool(expected["diverged"])))
    print(rule, "depth and divergence:", depths)
    assert len({depth for depth, _ in depths}) > 1 and any(diverged for _, diverged in depths)
