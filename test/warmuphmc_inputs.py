"""Check the shape contract with a freshly exported two-coordinate warm-up."""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

sys.dont_write_bytecode = True
directory = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(directory))
import method
from rkm_warmuphmc import warmuphmc_state

jax.config.update("jax_enable_x64", True)
spec = json.loads((directory / "export.json").read_text())["state_spec"]
inputs = dict(key=jax.random.key(17), position=[0.25, -0.5], inverse_mass=[1.0, 1.0],
              control=[], dtype=jnp.float64)
state, _ = warmuphmc_state(method, spec, **inputs)
for name in ("position", "inverse_mass", "control"):
    assert state[method.QUANTITIES.index(name)].tolist() == inputs[name]

for bad in (dict(position=[[0.25, -0.5]]), dict(inverse_mass=[1.0]),
            dict(inverse_mass=[[1.0, 1.0]]), dict(control=[0.4])):
    try:
        warmuphmc_state(method, spec, **(inputs | bad))
    except ValueError as error:
        assert "exported" in str(error), error
    else:
        raise AssertionError(f"accepted malformed inputs {bad}")
