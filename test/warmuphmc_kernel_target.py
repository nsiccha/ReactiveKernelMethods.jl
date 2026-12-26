"""A warm-up's module with its target inside, against its twin with a bound target.

Usage: python test/warmuphmc_kernel_target.py <directory written by test/warmuphmc_kernel_target.jl>

Both modules start from the state that ``rkm_warmuphmc.warmuphmc_state`` builds
and run three rounds. Keys, counts and flags must be equal, and floating-point
values agree to a scaled deviation of 1e-7. That the bound module's rounds are
the Julia interpreter's is the check of test/warmup_draws.py.
Put RKM's ``python`` directory on PYTHONPATH.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_jax import load_module
from rkm_warmuphmc import warmuphmc_state


def rounds(module, spec):
    state = warmuphmc_state(module, spec, key=17, position=[0.3, -0.4, 0.2],
                            inverse_mass=[0.5, 1.0, 1.5], dtype=jnp.float64)
    run = jax.jit(module.run)
    for _ in range(3):
        state = run(state)
    return state[0]


def main(directory):
    directory = Path(directory)
    spec = json.loads((directory / "spec.json").read_text())
    kernel, black_box = (load_module(directory / f"{name}.py") for name in ("kernel", "black_box"))
    assert kernel.TARGET_BINDING is None and not hasattr(black_box, "TARGET_BINDING")
    # The module with its target inside refuses a target, and the one that takes a target refuses a misspelt name.
    for module, wrong in ((kernel, "value_and_gradient"), (black_box, "value_and_gradent")):
        try:
            module.bind(**{wrong: lambda q, control: (-jnp.dot(q, q) / 2, -q)})
        except TypeError as error:
            message = str(error)
            assert message.startswith(f"bind() got {wrong!r}, which this module does not take. It takes "), message
            assert ("'value_and_gradient'" in message.split("It takes ")[1]) == (module is black_box), message
        else:
            raise AssertionError(f"bind took {wrong}")
    bound = black_box.bind(value_and_gradient=lambda q, control: (-jnp.dot(q, q) / 2, -q))
    assert kernel.QUANTITIES == bound.QUANTITIES
    got, want = rounds(kernel, spec), rounds(bound, spec)
    assert int(want[bound.QUANTITIES.index("transitions")]) > 5
    for name, a, b in zip(kernel.QUANTITIES, got, want):
        for g, w in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            g, w = np.asarray(g), np.asarray(w)
            assert g.dtype == w.dtype and g.shape == w.shape, name
            if g.dtype.kind == "f":
                scale = np.maximum(np.abs(np.where(np.isfinite(w), w, 1.0)), 1.0)
                np.testing.assert_allclose(g / scale, w / scale, rtol=0, atol=1e-7, err_msg=name)
            else:
                np.testing.assert_array_equal(g, w, err_msg=name)
    print(f"{len(got)} carried values agree after three rounds")


if __name__ == "__main__":
    main(sys.argv[1])
