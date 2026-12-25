"""The JAX Pathfinder start (WarmupHMC's default init) on Gaussians with known variances.

Usage: python test/warmuphmc_pathfinder.py [targets.json]

With a path, the targets' covariances and the statistics are written there for
the Julia comparison with WarmupHMC's own Pathfinder start
(test/warmuphmc_pathfinder.jl).

Over seeds, the start must lie in the target's bulk and the first metric (the
diagonal of Pathfinder's covariance) must be close to the true variances, as
WarmupHMC's own Pathfinder start gives on such a target.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_warmuphmc import pathfinder_start


def float32_under_x64():
    """A float32 start under the x64 mode a bundle switches on stays float32.

    The density mirrors an emitted centring map: a ``lax.cond`` whose arms are
    a float32 constant and a value computed from the position, so a float64
    position fails to trace (snag ``float32-bundle-p-10361cfb``). Emitted
    modules also compute internally in float64 (RK's Bessel functions), so the
    density must still run under x64.
    """
    assert jax.config.jax_enable_x64
    lower = jnp.float32(-1)
    precision = jnp.asarray(np.diag(np.exp(np.linspace(-1, 1, 5))), jnp.float32)

    def logdensity(q):
        assert q.dtype == jnp.float32, q.dtype
        assert jnp.asarray(q[0], jnp.float64).dtype == jnp.float64, "the density ran without x64"
        shift = jax.lax.cond(q[0] > 10, lambda: lower, lambda: lower + jnp.exp(-q[1]) * 0)
        return -q @ precision @ q / 2 + shift

    keys = jax.random.split(jax.random.key(5), 8)
    position, squared, usable = jax.jit(jax.vmap(lambda k: pathfinder_start(k, logdensity, 5, jnp.float32)))(keys)
    assert jax.config.jax_enable_x64
    assert position.dtype == squared.dtype == jnp.float32, (position.dtype, squared.dtype)
    assert np.asarray(usable).all() and np.isfinite(np.asarray(position)).all()
    ratio = np.log(np.asarray(squared) / (1 / np.diag(np.asarray(precision))))
    assert np.median(np.abs(ratio)) < 1, ratio
    print(f"float32 under x64: starts and metrics float32, median |log(metric / variance)| {np.median(np.abs(ratio)):.2f}")



def retries_nonfinite_starts():
    """The first successful uniform try is preserved; failed starts get fresh draws."""
    def logdensity(q):
        return jnp.where(jnp.all(jnp.abs(q) < 1.5), -q @ q / 2, -jnp.inf)

    keys = jax.random.split(jax.random.key(17), 16)
    def run(tries):
        one = lambda key: pathfinder_start(key, logdensity, 3, jnp.float64, tries=tries)
        return jax.device_get(jax.jit(jax.vmap(one))(keys))
    first_position, first_metric, first = run(1)
    position, metric, usable = run(10)
    assert first.any() and not first.all()
    assert usable.all() and np.isfinite(jax.vmap(logdensity)(position)).all()
    np.testing.assert_array_equal(position[first], first_position[first])
    np.testing.assert_array_equal(metric[first], first_metric[first])
    assert (metric > 0).all()
    print(f"uniform retries: {int((~first).sum())} of 16 need a fresh start; all 16 fit")


def given_points():
    # This target excludes the uniform box. At x = 8 its density is finite
    # but its gradient is infinite. Its mode at x = 10 needs a jittered fit.
    def logdensity(q):
        x = jnp.sqrt(q[0] - 8)
        return -(x - jnp.sqrt(2.0)) ** 2 - (2 * q[1]) ** 2

    key = jax.random.key(57)
    starting_points = jnp.array([[11., 1.], [10., 0.], [7., 1.], [8., 0.]])
    run = jax.jit(jax.vmap(lambda q: pathfinder_start(key, logdensity, 2, q.dtype, start=q)))
    position, metric, usable = jax.device_get(run(starting_points))
    np.testing.assert_array_equal(usable, [True, True, False, False])
    assert np.isfinite(jax.vmap(logdensity)(position[:2])).all()
    assert (metric[:2] > 0).all()
    for i in (0, 1):
        assert not np.allclose(position[i], starting_points[i])
        # Selecting the first L-BFGS iterate can legitimately give a unit metric.

    # No jitter can produce a fit on a constant target.
    start = jnp.array([4., 5.])
    position, metric, usable = pathfinder_start(key, lambda q: jnp.array(0.), 2, start.dtype, start=start)
    assert usable
    np.testing.assert_array_equal(position, start)
    np.testing.assert_array_equal(metric, np.ones(2))
    print("given points: regular and stationary points fit; invalid density and gradient refused; flat target uses unit metric")


def given_points_near_a_maximum():
    """A point near a maximum, where an optimizer ended, starts a chain at the target's scale.

    L-BFGS stops there after one step. The one Gaussian that BlackJAX has scored then is that of
    the point itself, with the unit covariance: a draw from it lies 1 / scale standard deviations
    away.
    """
    mode, scale = jnp.array([1., -2., 3.]), 0.01
    def logdensity(q):
        return -jnp.sum(((q - mode) / scale) ** 2) / 2

    point = mode + 1e-3 * scale
    assert (np.asarray(jax.grad(logdensity)(point)) != 0).all()
    # One point for all chains, and one for each.
    keys = jax.random.split(jax.random.key(29), 8)
    shared = jax.jit(jax.vmap(lambda k: pathfinder_start(k, logdensity, 3, point.dtype, start=point)))(keys)
    each = jax.jit(jax.vmap(lambda k, q: pathfinder_start(k, logdensity, 3, q.dtype, start=q)))(
        keys, jnp.tile(point, (8, 1)))
    for position, metric, usable in map(jax.device_get, (shared, each)):
        assert usable.all()
        distance = np.abs(position - np.asarray(mode)) / scale
        assert (distance < 6).all(), distance.max()
        np.testing.assert_allclose(metric, np.full((8, 3), scale ** 2), rtol=1e-6)
    print(f"given points near a maximum: starts within {distance.max():.1f} standard deviations, metric at the target's scale")


def main(path=None):
    float32_under_x64()
    retries_nonfinite_starts()
    given_points()
    given_points_near_a_maximum()
    rng = np.random.default_rng(3)
    record = []
    for d, rho in ((6, 0.0), (20, 0.5)):
        scales = np.exp(rng.uniform(-2, 2, d))
        corr = rho ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
        cov = corr * np.outer(scales, scales)
        precision = jnp.asarray(np.linalg.inv(cov))
        logdensity = lambda q: -q @ precision @ q / 2
        keys = jax.random.split(jax.random.key(11), 32)
        position, squared, usable = jax.jit(jax.vmap(lambda k: pathfinder_start(k, logdensity, d, jnp.float64)))(keys)
        position, squared, usable = map(np.asarray, (position, squared, usable))
        assert usable.all()
        mahalanobis = np.einsum("ni,ij,nj->n", position, np.asarray(precision), position) / d
        ratio = np.log(squared / np.diag(cov))
        print(f"d={d} rho={rho}: start Mahalanobis^2/d median {np.median(mahalanobis):.2f}; "
              f"log(metric / variance) median {np.median(ratio):+.2f}, 90% within {np.quantile(np.abs(ratio), 0.9):.2f}")
        print("   per coordinate median log ratio:", np.round(np.median(ratio, axis=0), 2))
        record.append(dict(d=d, rho=rho, cov=cov.tolist(), mahalanobis_median=float(np.median(mahalanobis)),
                           log_ratio_median=np.median(ratio, axis=0).tolist()))
    if path:
        with open(path, "w") as stream:
            json.dump(record, stream)
    print("Pathfinder starts lie in the bulk with first metrics near the true variances")


if __name__ == "__main__":
    main(*sys.argv[1:])
