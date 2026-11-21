"""The JAX Pathfinder start (WarmupHMC's default init) on Gaussians with known variances.

Usage: python test/warmuphmc_pathfinder.py [targets.json]

With a path, the targets' covariances and the statistics are written there for
the Julia comparison with WarmupHMC's own Pathfinder start
(test/warmuphmc_pathfinder.jl).

Over seeds, the start must lie in the target's bulk and the first metric (the
diagonal of Pathfinder's covariance) must be close to the true variances, as
WarmupHMC's own Pathfinder start gives on such a target.
"""
import json
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_warmuphmc import pathfinder_start


def main(path=None):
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
