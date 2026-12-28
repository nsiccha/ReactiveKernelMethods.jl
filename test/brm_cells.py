"""Hold the start of a bundle with centring cells and no walk states to its export.

Usage: python test/brm_cells.py <export of export_brm_method(...; kind=:warmuphmc)>

Run by test/brm_export.jl on an export whose control is not zero. The export
records the control its method starts at and its native checkpoint: the point
of the sampler's frame that the exported start maps to at that control, with
the density and gradient there. A bundle of that export must start its chains
at that control and that point, and the emitted model must give the
checkpoint's density and gradient there. With a control chosen here instead,
the chains must still start at the exported point of the model.

`WarmupHMCBundle.initial_values` asks `rkm_fits` for a key, and `rkm_fits`
imports `treebars`: put the `python` directory of Treebars.jl on `PYTHONPATH`.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "python")]

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from same_shape import close

from rkm_bundle import FitJob, WarmupHMCBundle

directory = Path(sys.argv[1])
bundle = WarmupHMCBundle(directory, chains=1, init="start")
metadata, check = bundle.metadata, bundle.metadata["check"]
assert bundle.n_cells > 0 and not metadata.get("n_states"), "an export with cells and no walk states"
assert any(c != 0 for c in check["control"]), "an export whose control is not zero"
prepared = bundle.prepare(metadata["inputs"])
initial = bundle.initial_values(FitJob("cells", metadata["inputs"], 43), prepared)
control, position = jnp.asarray(initial["control"][0]), jnp.asarray(initial["position"][0])
np.testing.assert_allclose(control, check["control"], atol=1e-12, rtol=0)
np.testing.assert_allclose(position, check["point"], atol=1e-11, rtol=1e-11)
assert not np.allclose(position, metadata["start"]), "the control moves the start in the sampler's frame"
# One lane: the density's runtime check is functionalized inside the map, as in a fit.
density = bundle.checks.compiled(bundle.checks.lanes(jax.value_and_grad(bundle.logdensity(prepared))))
value, gradient = density(position[None], control[None])
close(value[0], check["value"], rtol=1e-9, atol=1e-9)
np.testing.assert_allclose(gradient[0], check["gradient"], rtol=1e-8, atol=1e-8)
print("the bundle starts at the export's control", np.asarray(control).tolist(),
      "and at the native checkpoint; the emitted density and gradient there are the checkpoint's")

other = 0.25
override = WarmupHMCBundle(directory, chains=1, init="start", initial_control=other)
custom = override.initial_values(FitJob("override", metadata["inputs"], 44), prepared)
chosen = jnp.asarray(custom["control"][0])
np.testing.assert_array_equal(np.asarray(chosen), np.full(bundle.n_cells, other))
model_point, _ = bundle.maps.map(jnp.asarray(custom["position"][0]), chosen)
np.testing.assert_allclose(model_point, metadata["start"], atol=1e-11, rtol=1e-11)
assert not np.allclose(custom["position"][0], position)
print(f"with a control of {other} chosen in Python the chains start at the exported point of the model")
