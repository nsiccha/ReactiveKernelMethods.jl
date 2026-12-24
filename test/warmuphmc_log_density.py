"""A warm-up's module with a log density inside, given its data, against its twin with a bound target.

Usage: python test/warmuphmc_log_density.py <directory written by test/warmuphmc_log_density.jl>

Both modules take the data of a fit with ``bind(data=module.prepare_data(data))``. For each of two datasets of
different length both start from the state that ``rkm_warmuphmc.warmuphmc_state`` builds and run three rounds. Keys,
counts and flags must be equal, and floating-point values agree to a scaled deviation of 1e-7.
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


def posterior(q, control, observed):
    x, y = (observed["x"], observed["y"]) if isinstance(observed, dict) else observed
    residual = y - jnp.mean(y) - x @ q
    return -(residual @ residual + q @ q) / 2, x.T @ residual - q


def start(module, spec):
    return warmuphmc_state(module, spec, key=17, position=[0.3, -0.4, 0.2],
                           inverse_mass=[0.5, 1.0, 1.5], dtype=jnp.float64)


def rounds(run, state):
    for _ in range(3):
        state = run(state)
    return state


def compare(names, got, want):
    for name, a, b in zip(names, got, want, strict=True):
        for g, w in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            g, w = np.asarray(g), np.asarray(w)
            assert g.dtype == w.dtype and g.shape == w.shape, name
            if g.dtype.kind == "f":
                scale = np.maximum(np.abs(np.where(np.isfinite(w), w, 1.0)), 1.0)
                np.testing.assert_allclose(g / scale, w / scale, rtol=0, atol=1e-7, err_msg=name)
            else:
                np.testing.assert_array_equal(g, w, err_msg=name)


def main(directory):
    directory = Path(directory)
    spec, datasets = (json.loads((directory / f"{name}.json").read_text()) for name in ("spec", "data"))
    datasets = [{name: np.asarray(value) for name, value in data.items()} for data in datasets]
    density, black_box = (load_module(directory / f"{name}.py") for name in ("density", "black_box"))
    assert density.DATA == black_box.DATA == ("data",)
    assert density.TARGET_BINDING is None
    assert density.QUANTITIES == black_box.QUANTITIES
    carried = density.QUANTITIES[:-1]

    # The data of a fit can also be an argument of the caller's own compiled function.
    argument = jax.jit(lambda state, prepared: density.bind(data=prepared).run(state))
    ends = []
    for data in datasets:
        prepared = density.prepare_data(data)
        own = density.bind(data=prepared)
        bound = black_box.bind(value_and_gradient=posterior, data=black_box.prepare_data(data))
        got = rounds(jax.jit(own.run), start(own, spec))
        want = rounds(jax.jit(bound.run), start(bound, spec))
        assert int(want[0][carried.index("transitions")]) > 5
        compare(carried, got[0], want[0])
        compare(("summary",), (own.summary(got),), (bound.summary(want),))
        compare(carried, rounds(lambda state: argument(state, prepared), start(density, spec))[0], got[0])
        ends.append(np.asarray(got[0][carried.index("position")]))
    assert not np.allclose(*ends)

    # A module without its data says what to do.
    for module in (density, black_box.bind(value_and_gradient=posterior)):
        try:
            module.run(start(module, spec))
        except ValueError as error:
            assert "bind(data=prepare_data(data))" in str(error), error
        else:
            raise AssertionError("a round ran without its data")
    print(f"{len(carried)} carried values agree after three rounds for {len(datasets)} datasets")


if __name__ == "__main__":
    main(sys.argv[1])
