"""Whole-method native/JAX agreement with a deterministic sampler interface."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "generated"), str(ROOT / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import adaptive_centering
from rkm_state import centering_state, value


def initialize(key, q, control, length):
    return q, jnp.asarray(0, dtype=jnp.int64)


def step(key, state, control, adapting, at_end):
    q = state[0] + jnp.array([0.1*jnp.sin(key), 0.03*jnp.cos(key), 0.05*jnp.sin(key/2)])
    gradient = jnp.array([-q[0] + 0.1*q[1]**2, -q[1], -q[2]])
    return key + 1, (q, state[1] + 1), q, gradient, key % 3 == 0


method = adaptive_centering.bind(sampler_init=initialize, sampler_step=step)
initial = centering_state(method, key=1, model_position=[0.3, 1.2, -0.5],
                         control=[0.4], indices=[1], n_windows=2, window_length=5, n_draws=4)
result = jax.jit(method.run)(initial)
jax.block_until_ready(result)
assert value(method, result, "key") == 20
assert value(method, result, "sampler_state")[1] == 9
for name, output in (("draws", "draws"), ("controls", "control_history")):
    expected = np.loadtxt(ROOT / "test" / "generated" / (name + ".csv"), delimiter=",", ndmin=2)
    np.testing.assert_allclose(value(method, result, output), expected, rtol=1e-12, atol=1e-12)
assert not value(method, result, "adapting")
assert value(method, result, "warmup_divergences") == 5
assert value(method, result, "sampling_divergences") == 1
np.testing.assert_array_equal(value(method, initial, "draws"), np.zeros((3, 4)))
changed = method.WRITERS[method.QUANTITIES.index("control")](result, jnp.array([0.3]))
assert not changed[1][method.QUANTITIES.index("sampler_state")]
assert not changed[1][method.QUANTITIES.index("accumulator")]
np.testing.assert_array_equal(value(method, changed, "draws"), value(method, result, "draws"))
# Batched output reads must inspect each chain's validity flag. Changing one
# chain's controls invalidates its sampler cache while preserving its draws.
batch = jax.tree.map(lambda a, b: jnp.stack((a, b)), result, changed)
np.testing.assert_array_equal(value(method, batch, "draws"),
                              np.stack([value(method, result, "draws")] * 2))
try:
    value(method, batch, "sampler_state")
    raise AssertionError("an invalid chain cache was accepted")
except ValueError:
    pass

# Both empty histories and empty retained-draw buffers must trace under JIT,
# including the vmap used by the real uncentered panel driver.
for windows, retained in ((0, 4), (2, 0), (0, 0)):
    edge = centering_state(method, key=1, model_position=[0.3, 1.2, -0.5],
                           control=[0.4], indices=[1], n_windows=windows,
                           window_length=5, n_draws=retained)
    batch = jax.tree.map(lambda x: jnp.stack([x, x]), edge)
    checked = jax.jit(jax.vmap(method.run))(batch)
    np.testing.assert_array_equal(value(method, checked, "key"),
                                  [1 + 5*(windows + 1) + retained]*2)
    assert value(method, checked, "draws").shape == (2, 3, retained)
    assert value(method, checked, "control_history").shape == (2, 1, windows)
    if windows == 0:
        np.testing.assert_array_equal(value(method, checked, "control"), [[0.4], [0.4]])
print("Full adaptive method native/JAX parity passed on", jax.default_backend())
