"""Actual black-box NUTS on the emitted triangular method (not BRM acceptance)."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "generated"), str(ROOT / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import blackjax
import adaptive_centering
from rkm_blackjax import make_nuts, make_adaptive_nuts
from rkm_state import centering_state, quorum_thresholds, chain_batch, chain_report, value


def logdensity_factory(control):
    def logdensity(v):
        z = (v[0] - control[0]*v[1])*jnp.exp(-control[0]*v[2])
        return -0.5*(z*z + v[1]*v[1] + v[2]*v[2]) - control[0]*v[2]
    return logdensity


key = jax.random.key(71)
q = jnp.array([1.2, -0.3, 0.5])
fixed = make_nuts(lambda c: lambda q: -0.5*jnp.sum(q*q))
next_key, next_q, g, acceptance, divergent = jax.jit(fixed)(
    key, q, 0.3, jnp.ones(3), jnp.array([0.0]))
np.testing.assert_array_equal(g, -next_q)
assert 0 <= acceptance <= 1
assert not np.array_equal(jax.random.key_data(key), jax.random.key_data(next_key))
np.testing.assert_array_equal(q, [1.2, -0.3, 0.5])

bindings = make_adaptive_nuts(logdensity_factory, window_length=100)
method = adaptive_centering.bind(**bindings)
run_quorum = jax.jit(method.run_quorum)
draws = []
for seed in (31, 97):
    template = centering_state(method, key=jax.random.key(seed),
                               model_position=[0.3, 1.2, -0.5], control=[0.4], indices=[1],
                               window_length=100, n_draws=400)
    keys = jnp.stack([jax.random.key(1000 * seed + i) for i in range(1, 5)])
    result = run_quorum(chain_batch(method, template, keys), 3, quorum_thresholds())
    jax.block_until_ready(result)
    reports = chain_report(method, result)
    admitted = [i for i, r in enumerate(reports) if r["status"] == "admitted"]
    assert len(admitted) >= 3, reports
    samples = np.asarray(value(method, result, "draws"))[admitted]
    assert np.isfinite(samples).all()
    assert (np.asarray(value(method, result, "phase"))[admitted] == method.PHASES.index("completed") + 1).all()
    opaque = jax.tree.map(lambda x: x[admitted[0]], value(method, result, "sampler_state"))
    _, frozen, _, _, _, _ = jax.jit(bindings["sampler_step"])(
        value(method, result, "key")[admitted[0]], opaque,
        value(method, result, "control")[admitted[0]], False, False)
    np.testing.assert_array_equal(frozen.adaptation.step_size, opaque.adaptation.step_size)
    np.testing.assert_array_equal(frozen.adaptation.inverse_mass_matrix, opaque.adaptation.inverse_mass_matrix)
    draws.extend(samples)
    print("seed", seed, "statuses", [r["status"] for r in reports],
          "windows", [r["windows"] for r in reports],
          "conditions", np.asarray(value(method, result, "condition_history")).round(2).tolist(),
          "mean", samples.mean(axis=(0, 2)).tolist(), "variance", samples.var(axis=2).mean(axis=0).tolist())
samples = np.concatenate(draws, axis=1)
assert np.max(np.abs(samples.mean(axis=1))) < 0.3
assert np.all((samples.var(axis=1) > 0.6) & (samples.var(axis=1) < 1.5))
print("BlackJAX", blackjax.__version__, "JAX", jax.__version__,
      "actual NUTS method passed on", jax.default_backend(), jax.devices())
