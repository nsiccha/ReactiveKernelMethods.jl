"""Pass a batch of Pathfinder starts to the first round of a checked warm-up."""
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_bundle import WarmupHMCBundle
from rkm_warmuphmc import warmuphmc_state

jax.config.update("jax_enable_x64", True)
bundle = WarmupHMCBundle(sys.argv[1], chains=2)
prepared = bundle.prepare(dict(scales=[0.75, 1.25, 2.0]))
keys = jax.random.split(jax.random.key(42), 2)
q, m, usable, factor = bundle._starts(prepared, keys, None, jnp.empty(0))
assert np.all(usable) and np.all(factor["pf_active"])
assert factor["pf_along"].shape == (2, 3, 6)
bundle.template(prepared, bundle.segment_length)
initial = dict(key=jax.random.key(17), position=q[0], inverse_mass=m[0], dtype=bundle.dtype)
try:
    warmuphmc_state(bundle.module, bundle.spec, **initial)
except ValueError as exc:
    assert "metric" in str(exc)
else:
    raise AssertionError("a diagonal start was accepted by a factor method")

run = bundle.checks.compiled(bundle.bind(prepared).run)
for i in range(2):
    fields = {name: x[i] for name, x in factor.items()}
    state = warmuphmc_state(bundle.module, bundle.spec, key=jax.random.key(17 + i),
                            position=q[i], inverse_mass=m[i], factor=fields, dtype=bundle.dtype)
    values, _ = run(state)
    read = dict(zip(bundle.module.QUANTITIES, values))
    for name, x in fields.items():
        np.testing.assert_array_equal(read[name], x)
    assert read["evaluations"] > 0 and np.all(np.isfinite(read["position"]))
