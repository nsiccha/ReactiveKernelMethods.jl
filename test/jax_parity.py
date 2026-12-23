"""Numerical agreement checks of emitted code, under CPU or CUDA JAX."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


root = Path(__file__).resolve().parents[1]
m = load("method_fixture", root / "test/generated/method_fixture.py")
initial = m.initialize(x=1.0, increment=2.0, count=4, keep=np.array([10.0]), next=0.0)
final = jax.jit(m.run)(initial)
assert float(final[0][0]) == 9.0
np.testing.assert_array_equal(final[0][3], [10.0])
assert not bool(final[1][4])

s = load("synchronized", root / "test/generated/synchronized.py")
states = jax.vmap(lambda x: s.initialize(x=x, y=x*2, ready=True,
    summary=jnp.array([1., 1., 0., 0., 0., 1., 0., jnp.nan, jnp.nan]),
    verdict=jnp.array([0., jnp.nan, jnp.nan, jnp.nan])))(jnp.array([1., 2.]))
carry = jax.jit(s.begin_quorum)(states, 2, jnp.array([10., 0.1, 25., 4., 10., 1.]))
pending = jax.jit(s.round_quorum)(carry)
assert np.all(np.asarray(pending.states[1][:, s.QUANTITIES.index("y")]))
np.testing.assert_array_equal(pending.states[0][s.QUANTITIES.index("x")], [2., 3.])
np.testing.assert_array_equal(pending.states[0][s.QUANTITIES.index("y")], [2., 4.])

k = load("centering_kernels", root / "generated/centering_kernels.py")
v = jnp.array([2.0, -4.0, 1.2])
c = jnp.array([0.0, 0.4, 1.0])
loc = jnp.array([10.0, 3.0, -1.0])
ls = jnp.log(jnp.array([0.3, 2.0, 5.0]))
u, lj = jax.jit(k.to_model)(v, c, loc, ls)
np.testing.assert_allclose(k.from_model(u, c, loc, ls), v, rtol=1e-12)
np.testing.assert_allclose(lj, -jnp.sum(c * ls), rtol=1e-12)
g = jnp.array([0.3, -0.7, 1.2])
t = jnp.array([0.9, 0.0, 0.3])
qt, gt, dlj = jax.jit(k.candidates)(v, g, c, t, loc, ls)
np.testing.assert_allclose(qt, k.from_model(u, t, loc, ls), rtol=1e-12)
np.testing.assert_allclose(gt, g * jnp.exp((c - t) * ls), rtol=1e-12)
np.testing.assert_allclose(dlj, (t - c) * ls, rtol=1e-12)
q = jnp.array([[1e8 + 1, -2, 2], [1e8 + 2, 0, 2], [1e8 + 3, 4, 2], [1e8 + 4, 3, 2], [1e8 + 5, 8, 2]])
g = jnp.array([[4, 1, 2], [2, 5, 3], [-1, 2, 1], [1, 8, 2], [-3, 4, 4]], dtype=float)
w = jnp.array([1.0, 0.5, 2.0, 1.5, 3.0])


def accumulate(acc, evidence):
    qi, gi, wi = evidence
    return k.observe(acc, qi, gi, jnp.zeros(3), jnp.full(3, wi), 1.0), None


acc, _ = jax.jit(lambda: jax.lax.scan(accumulate, jnp.zeros((3, 8)), (q, g, w)))()
loss = jax.jit(k.losses)(acc, 0.0)
for i in range(2):
    qi, gi, wi = np.asarray(q[:, i]), np.asarray(g[:, i]), np.asarray(w)
    qc = qi - np.average(qi, weights=wi)
    gc = gi - np.average(gi, weights=wi)
    expected = np.sum(wi * qc * gc) / np.sqrt(np.sum(wi * qc**2) * np.sum(wi * gc**2))
    np.testing.assert_allclose(loss[i], expected, atol=1e-8)
assert np.isnan(loss[2])
selected = jax.jit(k.select)(jnp.array([[np.nan, np.inf, -np.inf], [0.3, -0.2, -0.2]]), jnp.array([0.0, 0.5, 1.0]), jnp.array([0.7, 0.8]))
np.testing.assert_array_equal(selected, [0.7, 0.5])
print("JAX agreement passed:", jax.devices())
