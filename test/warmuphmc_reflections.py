"""Simultaneous windows that choose three different frames in a checked JAX batch."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_bundle import WarmupHMCBundle
from rkm_warmuphmc import warmuphmc_state

jax.config.update("jax_enable_x64", True)


def values(bundle, state):
    return dict(zip(bundle.module.QUANTITIES, state[0]))


def replace(bundle, state, **edits):
    before = values(bundle, state)
    for name, value in edits.items():
        before[name] = jnp.asarray(value, dtype=before[name].dtype)
    return tuple(before.values()), state[1]


def fixture(bundle, z, direction, width, available):
    # The window has covariance L L' with L = I + (width - 1) uu'.
    n, d = z.shape
    u = direction / np.linalg.norm(direction)
    x = z + (width - 1) * np.outer(z @ u, u)
    g = -z - (1 / width - 1) * np.outer(z @ u, u)
    factor = dict(pf_active=available, pf_unit=np.ones(d), pf_scale=np.ones(d),
                  pf_along=np.zeros((d, 6)), pf_across=np.zeros((d, 6)), pf_gain=np.ones(6))
    if available:
        factor["pf_along"][:, 0] = (width - 1) * u
        factor["pf_across"][:, 0] = u
        factor["pf_gain"][0] = width
    s = warmuphmc_state(bundle.module, bundle.spec, key=jax.random.key(17),
                        position=np.zeros(d), inverse_mass=np.ones(d), factor=factor, dtype=bundle.dtype)
    return replace(bundle, s, phase=1, window_pending=True, halo_size=n,
                   halo_positions=x, halo_gradients=g, window_evaluations=48)


def fixed(directory):
    bundle = WarmupHMCBundle(str(directory), chains=3)
    bound = bundle.bind(bundle.prepare(dict(scales=[0.75, 1.25, 2.0])))
    between = bundle.checks.compiled(bundle.checks.lanes(bound.between))
    z = np.random.default_rng(42).standard_normal((32, 3))
    z = np.linalg.qr(z - z.mean(axis=0))[0] * np.sqrt(len(z) - 1)
    u = np.array([3.0, -2.0, 1.0])
    states = [fixture(bundle, z, u, width, available)
              for width, available in ((1.0, False), (2.5, True), (24.0, False))]
    batch = jax.tree.map(lambda *arrays: jnp.stack(arrays), *states)
    result = between(batch)
    a = values(bundle, result)
    np.testing.assert_array_equal(a["restarts"], [1, 1, 1])
    np.testing.assert_array_equal(a["pf_active"], [False, True, False])
    np.testing.assert_array_equal(a["reflection_active"], [False, False, True])
    np.testing.assert_allclose(a["pf_variance"][1], 1, atol=1e-10)
    np.testing.assert_array_equal(a["window_pending"], [False, False, False])
    np.testing.assert_array_equal(a["halo_size"], [0, 0, 0])
    # A forward step must actually use each lane's installed transform.
    run = bundle.checks.compiled(bundle.checks.lanes(bound.run))
    after = values(bundle, run(result))
    assert np.all(after["evaluations"] > 0) and np.all(np.isfinite(after["position"]))


def adaptive(directory):
    bundle = WarmupHMCBundle(str(directory), chains=1)
    data = bundle.prepare(dict(y=1.5, sigma=0.05))
    control = jnp.zeros(1)
    q, mass, usable, factor = bundle._starts(data, jax.random.split(jax.random.key(42), 1), None, control)
    assert np.all(usable)
    s = warmuphmc_state(bundle.module, bundle.spec, key=jax.random.key(17), position=q[0],
                        inverse_mass=mass[0], control=control, factor={k: x[0] for k, x in factor.items()},
                        dtype=bundle.dtype)
    bound = bundle.bind(data)
    run, between = bundle.checks.compiled(bound.run), bundle.checks.compiled(bound.between)
    for _ in range(24):
        s = run(s)
        if values(bundle, s)["window_pending"]:
            s = between(s)
            if values(bundle, s)["centering_updates"] > 0:
                break
    a = values(bundle, s)
    assert a["centering_updates"] > 0 and a["control"][0] != 0
    assert a["restarts"] > 0 and not a["transport_pending"] and not a["window_pending"]
    assert np.all(np.isfinite(values(bundle, run(s))["position"]))


if __name__ == "__main__":
    for check in sys.argv[2:] or ("fixed", "adapt"):
        (fixed if check == "fixed" else adaptive)(Path(sys.argv[1]) / check)
