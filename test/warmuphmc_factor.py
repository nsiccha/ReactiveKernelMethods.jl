"""Pass a batch of Pathfinder starts to the first round of a checked warm-up, and take one over a restart."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path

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

# The factor is the metric until the first restart. A diagonal that the first window's test refuses brings one about.
names = bundle.module.QUANTITIES
state = warmuphmc_state(bundle.module, bundle.spec, key=jax.random.key(17), position=q[0],
                        inverse_mass=np.array([1e4, 1.0, 1e-4]), factor={name: x[0] for name, x in factor.items()},
                        dtype=bundle.dtype)
for _ in range(40):
    assert dict(zip(names, state[0]))["pf_active"]
    state = run(state)
    read = dict(zip(names, state[0]))
    if read["restarts"] > 0:
        break
assert read["restarts"] == 1 and not read["pf_active"]
# For a Gaussian the ratio of the two spreads is the variance, whichever leaves were picked.
np.testing.assert_allclose(read["inverse_mass"], np.array([0.75, 1.25, 2.0]) ** 2, rtol=1e-6)
# No later round reads the factor: other numbers in its place change nothing else.
unread = {"pf_unit", "pf_scale", "pf_along", "pf_across", "pf_gain", "pf_variance"}
other = (tuple(3 * x + 1 if name in unread else x for name, x in zip(names, state[0])), *state[1:])
for _ in range(3):
    state, other = run(state), run(other)
after, changed = dict(zip(names, state[0])), dict(zip(names, other[0]))
assert after["transitions"] > read["transitions"]
for name in set(after) - unread:
    a, b = after[name], changed[name]
    if jnp.issubdtype(a.dtype, jax.dtypes.prng_key):
        a, b = jax.random.key_data(a), jax.random.key_data(b)
    np.testing.assert_array_equal(a, b, err_msg=name)
