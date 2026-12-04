"""Check the fixed method's shared warm-up against independent BlackJAX tuning.

The reference uses the public opaque binding in one uninterrupted scan, then
the consumer's arithmetic mean metric / minimum step rule within each fit.
It shares the PRNG and recorded compilation/batch context, not the emitted
method's phase graph. Different batch shapes need not follow the same path.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from rkm_blackjax import make_adaptive_nuts
from rkm_bundle import ExportBundle
from rkm_fits import fit_key
from rkm_storage import Store

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--dtype", default="Float64")
args = parser.parse_args()
bundle = ExportBundle(ROOT / "test" / "generated" / "orchestration" / f"fixed_dense-{args.dtype}",
    kind="fixed_dense", chains=4, draws=35, warmup=40, max_tree_depth=4)
root = Store(args.output)
ledger = root.manifest()
groups = {v["group"] for v in ledger["attempts"].values()}
assert len(groups) == 1
store = Store(args.output / groups.pop())
manifest = store.manifest()
arrays = store.read_arrays(manifest["checkpoint"]["block"])
entries = {e["path"]: e["name"] for e in manifest["checkpoint"]["schema"]["leaves"]}
assert np.all(arrays[entries[".rounds"]] == 2), "stop the worker after warmup round 2"


def quantity(name):
    index = bundle.module.QUANTITIES.index(name)
    return arrays[entries[f".states[0][{index}]"]]


prepared_inputs, fit_keys = [], []
for fit_id in manifest["ids"]:
    i = int(fit_id.split("-")[-1])
    prepared_inputs.append(bundle.prepare(dict(shift=np.full(3, 0.7*i), scale=np.array([1.0,2.0,0.5]))))
    fit_keys.append(jnp.stack([fit_key(8201+i, fit_id, c, "warmup") for c in range(bundle.chains)]))


def warm_fit(prepared, keys):
    binding = make_adaptive_nuts(lambda _: lambda q: bundle.model.log_density(q, **prepared),
        window_length=40, max_tree_depth=4, is_mass_matrix_diagonal=False)
    start = jnp.asarray(bundle.metadata["start"], dtype=bundle.dtype)
    control = jnp.empty(0, dtype=bundle.dtype)
    def warm(key):
        state = binding["sampler_init"](key, start, control, 40,
                                          jnp.asarray(1, dtype=bundle.dtype), jnp.eye(3, dtype=bundle.dtype))
        def step(carry, index):
            result = binding["sampler_step"](carry[0], carry[1], control, True, index == 39)
            return (result[0], result[1]), None
        (_, state), _ = jax.lax.scan(step, (key, state), jnp.arange(40))
        return state.chain.position, binding["sampler_tuning"](state)
    return jax.vmap(warm)(keys)


prepared = jax.tree.map(lambda *leaves: jnp.stack(leaves), *prepared_inputs)
positions, (steps, metrics) = jax.jit(jax.vmap(warm_fit),
    compiler_options=ledger["identity"]["environment"]["compiler_options"])(prepared, jnp.stack(fit_keys))
# Two compilations of one algorithm differ in rounding, and 40 adaptive NUTS
# iterations amplify that by the same factor in either element type. Both
# types therefore get one tolerance in units of machine epsilon: 1e-10 for
# Float64 (about 450,000 eps), which is 5.4e-2 for Float32.
epsilon = np.finfo(np.float32 if args.dtype == "Float32" else np.float64).eps
rtol = 1e-10 * float(epsilon / np.finfo(np.float64).eps)
for row, fit_id in enumerate(manifest["ids"]):
    np.testing.assert_allclose(quantity("model_position")[row], positions[row], rtol=rtol, atol=rtol)
    np.testing.assert_allclose(quantity("step_size")[row], np.min(steps[row]), rtol=rtol, atol=rtol)
    np.testing.assert_allclose(quantity("inverse_mass")[row], np.broadcast_to(np.mean(metrics[row], axis=0), (bundle.chains,3,3)),
                               rtol=rtol, atol=rtol)
    assert np.all(quantity("phase")[row] == 3)
print("Dense/shared warmup agrees with uninterrupted BlackJAX tuning", args.dtype)
