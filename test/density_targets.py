"""NUTS modules with a model's log density inside, bound with ``rkm_nuts.bind_nuts(module, max_depth=...)``.

Usage: python test/density_targets.py <directory written by test/density_targets.jl>

``density.py`` has the model inside, so nothing is bound to it. ``black_box.py`` is its twin whose target is bound
here, as ``logdensity=logp``. ``data.json`` holds datasets of two lengths. For each of them both modules step three
times from one start with the same keys, and the data are the ``control`` of every step.
``unit.py`` has a model without data. ``ascent.py`` has a model whose data are given at the build.

Keys, counts and flags must be equal, and floating-point values agree to a scaled deviation of 1e-7.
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
from rkm_nuts import bind_nuts

START = [0.3, -0.4, 0.2]
INVERSE_MASS = [0.5, 1.0, 1.5]
SEEDS = (11, 12, 13)


def logp(q, control):
    """The regression of the Julia file. A black box is given the record as its caller gave it."""
    x, y = (control["x"], control["y"]) if isinstance(control, dict) else control
    residual = y - x @ q
    return -(residual @ residual + q @ q) / 2


def compare(names, got, want):
    for name in names:
        for g, w in zip(jax.tree.leaves(got[name]), jax.tree.leaves(want[name]), strict=True):
            g, w = np.asarray(g), np.asarray(w)
            assert g.dtype == w.dtype and g.shape == w.shape, name
            if g.dtype.kind == "f":
                scale = np.maximum(np.abs(np.where(np.isfinite(w), w, 1.0)), 1.0)
                np.testing.assert_allclose(g / scale, w / scale, rtol=0, atol=1e-7, err_msg=name)
            else:
                np.testing.assert_array_equal(g, w, err_msg=name)


def refused(words, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError as error:
        assert words in str(error), error
    else:
        raise AssertionError(f"nothing was refused: {words}")


def steps(step, control, model=logp):
    """The results of one transition for each seed, each from the end of the one before it."""
    position = jnp.asarray(START)
    value, gradient = jax.value_and_grad(model)(position, control)
    inverse_mass = jnp.asarray(INVERSE_MASS)
    run = jax.jit(step)
    results = []
    for seed in SEEDS:
        out = run(jax.random.key(seed), position, value, gradient, 0.25, inverse_mass, control)
        position, value, gradient = out["position"], out["logdensity"], out["gradient"]
        results.append(out)
    return results


def main(directory):
    directory = Path(directory)
    density, black_box = (load_module(directory / f"{name}.py") for name in ("density", "black_box"))
    assert density.TARGET_BINDING is None and black_box.TARGET_BINDING == "value_and_gradient"
    assert density.OUTPUTS == black_box.OUTPUTS
    # The model is inside: no target is bound.
    own = bind_nuts(density, max_depth=3)
    bound = bind_nuts(black_box, logdensity=logp, max_depth=3)
    datasets = json.loads((directory / "data.json").read_text())
    ends = []
    for data in datasets:
        control = {name: jnp.asarray(value) for name, value in data.items()}
        got, want = steps(own, control), steps(bound, control)
        for a, b in zip(got, want, strict=True):
            compare(density.OUTPUTS, a, b)
        assert not np.array_equal(np.asarray(got[0]["position"]), np.asarray(START)), "the chain did not move"
        ends.append(np.asarray(got[-1]["position"]))
    assert len(datasets) == 2 and not np.allclose(*ends)
    # A module with its model inside takes no target of the caller's.
    fixed = "the emitted target is a pure kernel with a fixed implementation"
    refused(fixed, bind_nuts, density, logdensity=logp)
    refused(fixed, bind_nuts, density, value_and_gradient=jax.value_and_grad(logp))
    unit = load_module(directory / "unit.py")

    def standard(q, control):
        return -(q @ q) / 2

    got = steps(bind_nuts(unit, max_depth=3), (), standard)
    want = steps(bind_nuts(black_box, logdensity=standard, max_depth=3), (), standard)
    for a, b in zip(got, want, strict=True):
        compare(unit.OUTPUTS, a, b)

    ascent = load_module(directory / "ascent.py")
    case = json.loads((directory / "ascent.json").read_text())
    inputs = (jnp.asarray(case["inputs"][name]) for name in ascent.INPUTS)
    result = jax.jit(ascent.transition)(*inputs)
    compare(ascent.OUTPUTS, dict(zip(ascent.OUTPUTS, result, strict=True)),
            {name: np.asarray(value) for name, value in case["expected"].items()})
    print(f"{len(density.OUTPUTS)} results agree after {len(SEEDS)} transitions for {len(datasets)} datasets")


if __name__ == "__main__":
    main(sys.argv[1])
