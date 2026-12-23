"""Check the JAX restart against test/brm_export.jl on BRM 0.3.116+.

Pass "$RKM_BRM_OUTPUT/exports/walk" and put the package's python directory on PYTHONPATH.
"""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from rkm_bundle import WarmupHMCBundle, FitJob
from rkm_warmuphmc import warmuphmc_state
from rkm_state import value

directory = Path(sys.argv[1])
bundle = WarmupHMCBundle(directory, chains=1, init="start")
prepared = bundle.prepare(bundle.metadata["inputs"])
spec = bundle.spec
check = bundle.metadata["check"]
initial = bundle.initial_values(FitJob("cdar", bundle.metadata["inputs"], 43), prepared)
control = jnp.asarray(initial["control"][0])
position = jnp.asarray(initial["position"][0])
np.testing.assert_allclose(position, check["point"], atol=1e-11, rtol=1e-11)
np.testing.assert_allclose(control, check["control"], atol=1e-11, rtol=1e-11)
override = WarmupHMCBundle(directory, chains=1, init="start", initial_control=0.25)
custom = override.initial_values(FitJob("override", bundle.metadata["inputs"], 44), prepared)
custom_c = jnp.asarray(custom["control"][0])
np.testing.assert_equal(custom_c[:bundle.n_cells].tolist(), [0.25] * bundle.n_cells)
np.testing.assert_equal(custom_c[bundle.n_cells:].tolist(), [0.75] * bundle.metadata["n_states"])
model_point, _ = bundle.maps.map(jnp.asarray(custom["position"][0]), custom_c)
np.testing.assert_allclose(model_point, bundle.metadata["start"], atol=1e-11, rtol=1e-11)
# One lane: the density's runtime check is functionalized inside the map, as in a fit.
density = bundle.checks.lanes(jax.value_and_grad(bundle.logdensity(prepared)))
logp, grad = bundle.checks.compiled(density)(position[None], control[None])
np.testing.assert_allclose(logp[0], check["value"], rtol=1e-9, atol=1e-9)
np.testing.assert_allclose(grad[0], check["gradient"], rtol=1e-8, atol=1e-8)

tr = json.loads((directory / "transport.json").read_text())
m = bundle.bind(prepared)
state = warmuphmc_state(m, spec, key=jax.random.key(42), position=tr["pos"],
    inverse_mass=np.ones_like(tr["pos"]), control=control, dtype=bundle.dtype)
for name, data in dict(halo_positions=tr["X"], halo_gradients=tr["G"],
                       halo_size=len(tr["X"]), transport_pending=True, pending_control=control).items():
    state = m.WRITERS[m.QUANTITIES.index(name)](state, jnp.asarray(data))
moved = bundle.checks.compiled(m.between)(state)
for name, expected in (("position", tr["position"]), ("control", tr["expected"]),
                       ("inverse_mass", tr["inverse_mass"]), ("centering_updates", 1),
                       ("halo_size", 0), ("transport_pending", False)):
    np.testing.assert_allclose(value(m, moved, name), expected, atol=1e-8, rtol=1e-8)
print("BRM level start, density, gradient, controls, transport and metric passed")
