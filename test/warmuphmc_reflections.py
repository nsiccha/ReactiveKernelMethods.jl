"""Frame selection, transport and independent chains in checked JAX batches."""
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_bundle import WarmupHMCBundle
from rkm_checks import Checks
from rkm_state import quorum_thresholds
from rkm_warmuphmc import spec_value, warmuphmc_state

jax.config.update("jax_enable_x64", True)


def values(bundle, state):
    return dict(zip(bundle.module.QUANTITIES, state[0]))


def replace(bundle, state, **edits):
    before = values(bundle, state)
    for name, value in edits.items():
        before[name] = jnp.asarray(value, dtype=before[name].dtype)
    return tuple(before.values()), state[1]


def fixture(bundle, z, direction, width, available, seed):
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
    s = warmuphmc_state(bundle.module, bundle.spec, key=jax.random.key(seed),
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
    states = [fixture(bundle, z, u, width, available, seed)
              for width, available, seed in ((1.0, False, 17), (2.5, True, 23), (24.0, False, 41))]
    batch = jax.tree.map(lambda *arrays: jnp.stack(arrays), *states)
    result = between(batch)
    a = values(bundle, result)
    np.testing.assert_array_equal(a["restarts"], [1, 1, 1])
    np.testing.assert_array_equal(a["pf_active"], [False, True, False])
    np.testing.assert_array_equal(a["reflection_active"], [False, False, True])
    np.testing.assert_allclose(a["pf_variance"][1], 1, atol=1e-10)
    np.testing.assert_array_equal(a["window_pending"], [False, False, False])
    np.testing.assert_array_equal(a["halo_size"], [0, 0, 0])
    # Split the marginal scales between a nonunit Pathfinder factor
    # and its fitted diagonal. The product matches the plain control.
    rows = values(bundle, states[2])
    mass = np.std(rows["halo_positions"], axis=0) / np.std(rows["halo_gradients"], axis=0)
    unit = np.array([2., 0.5, 1.])
    ridge = replace(bundle, states[2], variance_cond_target=2., pf_active=True,
                    pf_unit=unit, pf_variance=mass / unit**2)
    control = replace(bundle, ridge, variance_cond_target=100.)
    plain = replace(bundle, states[2], variance_cond_target=2., inverse_mass=mass)
    changed = values(bundle, between(stack([ridge, control, plain])))
    np.testing.assert_array_equal(changed["restarts"], [1, 0, 1])
    np.testing.assert_array_equal(changed["reflection_active"], [True, False, True])
    np.testing.assert_array_equal(changed["pf_active"], [False, True, False])
    np.testing.assert_array_equal(changed["halo_size"], [0, len(z), 0])
    np.testing.assert_allclose(changed["reflection_variance"][0], changed["reflection_variance"][2])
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


def transport(directory):
    bundle = WarmupHMCBundle(str(directory), chains=3)
    bound = bundle.bind(bundle.prepare(dict(y=1.5, sigma=0.05)))
    assert {"moved_positions", "moved_gradients"}.isdisjoint(bundle.module.QUANTITIES)
    z = np.random.default_rng(42).standard_normal((32, 3))
    z = np.linalg.qr(z - z.mean(axis=0))[0] * np.sqrt(len(z) - 1)
    scales = np.array([0.1, 1., 0.25])
    acc = np.zeros((11, 8))
    acc[-1] = [3., 0., 0., 1., 1., -1., 0., 3.]
    # Adding 1 to 2**54 loses the first coordinate in the round trip.
    # Fail the current point alone, then one stored row alone.
    good, bad = [0.3, -0.4, 0.1], [1., 2.**54, 0.]
    def density(x):
        residual = 1.5 - x[1] - jnp.exp(x[2]) * x[0]
        return -(x @ x + (residual / 0.05)**2) / 2

    states = []
    for seed, x in enumerate((good, bad, good)):
        value, gradient = jax.value_and_grad(density)(jnp.array(x))
        rows = z * scales
        if seed == 2:
            rows[0] = bad
        states.append(replace(bundle, fixture(bundle, z, scales, 1., False, seed),
                              position=x, logdensity=value, gradient=gradient, halo_positions=rows,
                              halo_gradients=-z / scales, centering_acc=acc))
    result = bundle.checks.compiled(bundle.checks.lanes(bound.between))(stack(states))
    a = values(bundle, result)
    np.testing.assert_array_equal(a["centering_updates"], [1, 0, 0])
    np.testing.assert_array_equal(a["centering_rejections"], [0, 1, 1])
    np.testing.assert_array_equal(a["reflection_active"][:2], [True, False])
    np.testing.assert_array_equal(a["control"][:, 0], [1., 0., 0.])
    np.testing.assert_allclose(a["inverse_mass"][1], scales**2)
    np.testing.assert_allclose(a["position"][0], [-0.4 + 0.3 * np.exp(0.1), -0.4, 0.1])
    for i in (1, 2):
        before = values(bundle, states[i])
        for field in ("position", "logdensity", "gradient"):
            np.testing.assert_array_equal(a[field][i], before[field])


def stack(states):
    return jax.tree.map(lambda *arrays: jnp.stack(arrays), *states)


def check_first_draw(batch, seed, x, width):
    # The gradient has leading direction (2, 3). Reflecting that direction
    # onto axis two puts the long direction on axis one. Construct the map
    # directly, independently of the fitted vectors and the product kernels.
    q = np.array([[3., -2.], [-2., -3.]]) / np.sqrt(13.)
    mass = np.array([width**2, 1.])
    np.testing.assert_allclose(batch["reflection_variance"][0], mass, rtol=1e-12)
    # The restart's search takes key 1. The first draw takes key 2.
    # With key 1, the acceptance probabilities at 0.05 and 0.025 are
    # 0.700 and 1. Drawing momentum from the plain diagonal would give
    # only 0.701 at 0.025 and require a third halving.
    assert batch["search_iterations"][0] == 2
    assert batch["window_step"][0] == batch["step_size"][0] == 0.025
    key = jax.random.fold_in(jax.random.key(seed), 2)
    refresh, tree = jax.random.split(key)
    direction, _, choice = jax.random.split(jax.random.fold_in(tree, 0), 3)
    step = float(batch["step_size"][0]) * (1 if jax.random.bernoulli(direction) else -1)
    w = np.asarray(jax.random.normal(refresh, (2,), dtype=jnp.float64)) / np.sqrt(mass)
    mid = w - (step / 2) * (q.T @ x)
    proposal = x + step * (q @ (mass * mid))
    last = mid - (step / 2) * (q.T @ proposal)
    log_ratio = (x @ x - proposal @ proposal + mass @ (w**2 - last**2)) / 2
    assert jax.random.bernoulli(choice, np.exp(min(0., log_ratio)))
    assert not np.allclose(proposal, x)
    np.testing.assert_allclose(batch["draws"][0, :, 0], proposal, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(batch["gradient"][0], -proposal, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(batch["log_densities"][0, 0], -(proposal @ proposal) / 2,
                               atol=1e-12, rtol=1e-12)


def windows(directory):
    bundle = WarmupHMCBundle(str(directory), chains=3, init="start")
    bound = bundle.bind(bundle.prepare(dict(scales=[1., 1.])))

    def chain(seed):
        return warmuphmc_state(bundle.module, bundle.spec, key=jax.random.key(seed),
                                position=np.zeros(2), inverse_mass=np.ones(2), dtype=bundle.dtype)

    def rows(x, y):
        return np.pad(np.column_stack((x, y)), ((0, 2), (0, 0)), constant_values=np.nan)

    varying = np.arange(1., 4.)
    const = np.full(3, -0.1)
    offset = 2.**40 + varying / 64
    a = 2.**40
    u = np.spacing(a)
    states = [replace(bundle, chain(i), phase=1, window_pending=True, halo_size=3,
                      window_evaluations=8, halo_positions=rows(x, varying), halo_gradients=rows(g, -varying))
              for i, (x, g) in enumerate(((varying, const), (const, varying), (offset, -offset),
                                          (offset, -varying), (varying, [1., np.nan, 3.]),
                                          ([a, a + u, a + u], [0., -u/3, -u/3])))]
    result = bundle.checks.compiled(bundle.checks.lanes(bound.between))(stack(states))
    a = values(bundle, result)
    np.testing.assert_array_equal(a["restarts"], [1, 1, 0, 1, 1, 0])
    assert np.isfinite(a["inverse_mass"]).all() and not a["window_pending"].any()

    # One chain needs a fit, one can draw without it and one has finished.
    # Two bounded rounds include a real draw after the first boundary.
    advance = bundle.checks.compiled(bound.advance_quorum)
    begin = bundle.checks.compiled(bound.begin_quorum)

    def run(batch):
        carry = begin(stack(batch), len(batch), quorum_thresholds())
        return values(bundle, advance(carry, 2).states)

    # Five centered rows with sample covariance I. Stretch along (3, -2)
    # and contract the gradients along the same axis.
    z = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.], [0., 0.]])
    direction = np.array([3., -2.]) / np.sqrt(13.)
    along = np.outer(z @ direction, direction)
    seed, width = 17, 24.
    x = np.array([0.3, -0.4])
    positions = z + (width - 1) * along
    gradients = -z - (1 / width - 1) * along
    # Perfect marginal scales. Only the shape test can trigger the restart
    # whose first draw is checked below.
    mass = positions.std(axis=0) / gradients.std(axis=0)
    pending = replace(bundle, chain(seed), phase=3, position=x, logdensity=-(x @ x) / 2, gradient=-x,
                      window_pending=True, window_evaluations=8, variance_cond_target=2., halo_size=5,
                      inverse_mass=mass, halo_positions=positions, halo_gradients=gradients)
    lanes = [pending,
             replace(bundle, chain(23), phase=3, step_size=0.1),
             replace(bundle, chain(41), phase=4, draw_index=8)]
    batch = run(lanes)
    np.testing.assert_array_equal(batch["evaluations"], [1, 2, 0])
    np.testing.assert_array_equal(batch["draw_index"], [1, 2, 8])
    np.testing.assert_array_equal(batch["restarts"], [1, 0, 0])
    np.testing.assert_array_equal(batch["reflection_active"], [True, False, False])
    np.testing.assert_array_equal(batch["reflection_count"], [1, 0, 0])
    check_first_draw(batch, seed, x, width)
    assert not batch["window_pending"].any()
    permuted = run([lanes[2], lanes[0], lanes[1]])
    perturbed = run([lanes[0], replace(bundle, chain(29), phase=3, step_size=0.2), lanes[2]])
    assert not np.array_equal(perturbed["draws"][1], batch["draws"][1])
    for i, lane in enumerate(lanes):
        single = run([lane])
        for field in ("draws", "log_densities", "position", "gradient", "phase", "draw_index",
                      "restarts", "reflection_active", "reflection_count", "reflections", "reflection_variance",
                      "inverse_mass", "step_size", "window_index", "block_means"):
            want = batch[field][i]
            np.testing.assert_allclose(single[field][0], want, atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(permuted[field][(i + 1) % 3], want)
            if i != 1:
                np.testing.assert_array_equal(perturbed[field][i], want)


def stateful(directory):
    """Only for the separate joint check of the one-argument emitter."""
    spec = importlib.util.spec_from_file_location("stateful", directory / "method.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bound = module.bind(value_and_gradient=lambda x, control: (-jnp.dot(x, x) / 2, -x))
    checks = Checks.of(bound)
    entries = json.loads((directory / "spec.json").read_text())

    def source(entry):
        if entry["kind"] == "record":
            return {k: source(v) for k, v in entry["fields"].items()}
        if entry["kind"] == "tuple":
            return tuple(map(source, entry["fields"]))
        if entry["kind"] == "key":
            return jax.random.key(17)
        return spec_value(entry, jnp.float64)

    state = bound.initialize(**{entry["name"]: source(entry) for entry in entries})
    carry = checks.compiled(bound.begin_quorum)(stack([state]), 1, quorum_thresholds())
    advance = checks.compiled(bound.advance_quorum)
    observed = []
    for _ in range(3):
        carry = advance(carry, 1)
        a = dict(zip(module.QUANTITIES, carry.states[0]))
        observed.append((int(carry.rounds), int(a["evaluations"][0]), bool(a["window_pending"][0])))
    assert observed == [(1, 1, False), (2, 2, False), (3, 3, False)], observed


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["stateful"]:
        stateful(root)
    else:
        checks = {"fixed": fixed, "adapt": adaptive, "windows": windows, "transport": transport}
        for check in sys.argv[2:] or checks:
            checks[check](root / ("adapt" if check == "transport" else check))
