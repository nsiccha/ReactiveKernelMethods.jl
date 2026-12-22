"""Distribution check of the dense warm-up against BlackJAX's dense window adaptation.

Whole transitions and stepped trees have different random streams and warm-up
lengths. Check both samplers against the known target and against each other.
Started by test/fit_acceptance.py under --extended for --kind fixed_dense.
"""
import sys

sys.dont_write_bytecode = True

import argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from rkm_blackjax import make_adaptive_nuts
from rkm_bundle import ExportBundle, FitJob
from rkm_fits import admitted_draws, fit_key, run_fits

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--dtype", default="Float64")
args = parser.parse_args()
chains, warmup, draws = 4, 1000, 1000
bundle = ExportBundle(ROOT / "test/generated/orchestration" / f"fixed_dense-{args.dtype}",
    kind="fixed_dense", chains=chains, draws=draws, warmup=warmup)
job = FitJob("gaussian", dict(shift=np.array([-2., 0.5, 1.]), scale=np.array([1., 2., 0.5])), 7001)
prepared = bundle.prepare(job.inputs)
binding = make_adaptive_nuts(lambda _: lambda q: bundle.model.log_density(q, **prepared),
    window_length=warmup, is_mass_matrix_diagonal=False)
start = jnp.asarray(bundle.metadata["start"], dtype=bundle.dtype)
control = jnp.empty(0, dtype=bundle.dtype)


def scan(key, position, step, metric, adapting, length):
    state = binding["sampler_init"](key, position, control, warmup, step, metric)
    def advance(carry, index):
        result = binding["sampler_step"](*carry, control, adapting, index == warmup - 1)
        return result[:2], result[2]
    (_, state), samples = jax.lax.scan(advance, (key, state), jnp.arange(length))
    return state, samples


def reference(warm_keys, sample_keys):
    def adapt(key):
        state, _ = scan(key, start, jnp.ones((), start.dtype), jnp.eye(3, dtype=start.dtype), True, warmup)
        return state.chain.position, binding["sampler_tuning"](state)
    positions, (steps, metrics) = jax.vmap(adapt)(warm_keys)
    def sample(key, q):
        return scan(key, q, jnp.min(steps), jnp.mean(metrics, axis=0), False, draws)[1]
    return jax.vmap(sample)(sample_keys, positions).reshape((-1, 3))


def keys(purpose):
    return jnp.stack([fit_key(job.seed, job.fit_id, c, purpose) for c in range(chains)])


old = np.asarray(jax.jit(reference)(keys("warmup"), keys("sampling")))
run_fits(bundle, [job], args.output, batch_size=1, lanes=chains, segment_draws=100)
result = admitted_draws(args.output, job.fit_id)
new = result["draws"]
assert len(set(o["step_size"] for o in result["outcomes"])) == 1
assert min(o["transitions"] for o in result["outcomes"]) >= warmup + draws


def moments(samples):
    assert samples.shape == (chains * draws, 3)
    z = (samples - job.inputs["shift"]) / np.sqrt(job.inputs["scale"])
    return z.mean(axis=0), np.cov(z.T)


# Standardized units. Each sampler must reproduce mean, variance and
# off-diagonals on its own, so a common error cannot pass by agreement.
a, b = moments(old), moments(new)
for mean, covariance in (a, b):
    np.testing.assert_allclose(mean, 0, atol=0.1)
    np.testing.assert_allclose(covariance, np.eye(3), atol=0.12)
np.testing.assert_allclose(a[0], b[0], atol=0.12)
np.testing.assert_allclose(a[1], b[1], atol=0.15)
print("BlackJAX vs dense rounds", args.dtype, "max standardized differences",
      "mean", np.max(abs(a[0]-b[0])), "covariance", np.max(abs(a[1]-b[1])))
