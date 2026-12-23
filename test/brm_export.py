"""Hold an emitted fixed-dense export without centring cells to its native checkpoint.

Usage: python test/brm_export.py <directory of the export>
test/brm_export.jl writes the export and launches this file.

The bundle is loaded as a fit loads it. Its model's log density and gradient
at the checkpoint's point must be the native ones that `export.json` carries:
the value to 1e-9 and the gradient to 1e-8, each relative and absolute.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "python")]

from rkm_bundle import ExportBundle

bundle = ExportBundle(Path(sys.argv[1]), kind="fixed_dense", chains=1)
# A dense export has no centring module, and one without cells no control.
assert bundle.maps is None
check = bundle.metadata["check"]
assert check["control"] == [] and check["point"] == check["model_point"]
prepared = bundle.prepare(bundle.metadata["inputs"])
position = jnp.asarray(check["point"])
control = jnp.zeros(0)
# One lane: the density's runtime check is functionalized inside the map, as in a fit.
density = bundle.checks.lanes(jax.value_and_grad(bundle.logdensity(prepared)))
logp, grad = bundle.checks.compiled(density)(position[None], control[None])
np.testing.assert_allclose(logp[0], check["value"], rtol=1e-9, atol=1e-9)
np.testing.assert_allclose(grad[0], check["gradient"], rtol=1e-8, atol=1e-8)
print("BRM fixed-dense export without centring cells: density and gradient at the native checkpoint passed")
