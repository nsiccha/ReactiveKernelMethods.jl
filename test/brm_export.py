"""Hold an emitted fixed-dense export without centring cells to its native target.

Usage: python test/brm_export.py <directory of the export>
test/brm_export.jl writes the export and launches this file.

The bundle is loaded as a fit loads it.

- Its model's log density and gradient at the checkpoint's point must be the
  native ones that `export.json` carries: the value to 1e-9 and the gradient
  to 1e-8, each relative and absolute.
- One round of its method runs, bound and started as a fit starts a lane
  (`rkm_lanes.LaneExecutables`). The round makes its evaluations, the state
  keeps the template's shapes and types, and the momentum's factor is that of
  the start's metric, which is not the identity. The chain's point, both ends
  of its tree and its proposal are finite, and each carries the emitted
  model's log density and gradient at its position, to the same tolerances.
  One of them is the state that the round's last evaluation made. The four go
  to `round.json` beside the export, where test/brm_export.jl holds the native
  log density and gradient to them.

What the round does not hold: that compiled Julia makes the same transition.
An export draws with the host's generator (a JAX key here, a `UInt64` seed in
Julia), so the two targets have no draws in common. The dense transition is
held between the interpreter, compiled Julia and JAX in test/warmup_draws.jl,
for the same method with its draws and the momentum's factor as kernels of the
package, on a Gaussian target. An export's draws are held in distribution by
test/brm_draws.jl, for two exports of test/brm_export.jl.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "python")]

from rkm_bundle import ExportBundle, FitJob

directory = Path(sys.argv[1])
bundle = ExportBundle(directory, kind="fixed_dense", chains=1)
# An export without cells has no control. That it wrote no centring module is
# held where the export is written (test/brm_export.jl): the loader gives every
# dense bundle `maps = None` and does not look for the file.
check = bundle.metadata["check"]
assert check["control"] == [] and check["point"] == check["model_point"]
prepared = bundle.prepare(bundle.metadata["inputs"])
control = jnp.zeros(0)
# One lane: the density's runtime check is functionalized inside the map, as in a fit.
density = bundle.checks.compiled(bundle.checks.lanes(jax.value_and_grad(bundle.logdensity(prepared))))


def emitted(position):
    """The emitted model's log density and gradient at one position."""
    logp, grad = density(jnp.asarray(position)[None], control[None])
    return np.asarray(logp[0]), np.asarray(grad[0])


logp, grad = emitted(check["point"])
np.testing.assert_allclose(logp, check["value"], rtol=1e-9, atol=1e-9)
np.testing.assert_allclose(grad, check["gradient"], rtol=1e-8, atol=1e-8)
print("BRM fixed-dense export without centring cells: density and gradient at the native checkpoint passed")

# One round, as `rkm_lanes.LaneExecutables` starts a lane and runs it: the bundle's template, the
# exported start with the target cached at it, the chain's two root keys, the round's evaluations
# and one `run`. The start's step is small against the model's scales, where the default of 1 is
# not, so the round's states are ordinary ones and not the first leaves of diverging trees. The
# start's metric is not the identity, so the momentum's factor is held below to a metric that
# differs from its inverse; a warm-up refits no metric this early.
EVALUATIONS = 8
module, index = bundle.module, bundle.module.QUANTITIES.index
start_metric = np.eye(len(bundle.coordinates)) + 0.25
job = FitJob("round", bundle.metadata["inputs"], 0,
    initial=dict(step_size=np.full(1, 0.01), inverse_mass=start_metric[None]))
start = bundle.initial_values(job, prepared)
warmup_key, sampling_key = jax.random.split(jax.random.key(11))
start = dict(start, sampling_key=sampling_key[None])


def one_round(initial, key):
    method = bundle.bind(prepared)
    state = bundle.template(prepared, EVALUATIONS)
    position = initial["model_position"]
    value, gradient = jax.value_and_grad(bundle.logdensity(prepared))(position, initial["control"])
    initial = dict(initial, position=position, logdensity=value, gradient=gradient, chain_key=key)
    for name, written in initial.items():
        state = method.WRITERS[index(name)](state, written)
    count = index("segment_evaluations")
    evaluations = jnp.asarray(EVALUATIONS, method.READERS[count](state)[1].dtype)
    return method.run(method.WRITERS[count](state, evaluations))


values, _ = bundle.checks.compiled(bundle.checks.lanes(one_round))(start, warmup_key[None])
template, _ = bundle.template(prepared, EVALUATIONS)
for name, after, before in zip(module.QUANTITIES, values, template):
    for a, b in zip(jax.tree.leaves(after), jax.tree.leaves(before), strict=True):
        assert a.shape == (1,) + b.shape and a.dtype == b.dtype, name
carried = dict(zip(module.QUANTITIES, values))
read = lambda name: np.asarray(carried[name])[0]
assert read("evaluations") == EVALUATIONS
assert np.isfinite(read("step_size")) and read("step_size") > 0
# The host's `refresh_factor` ran: the factor started as zeros, and F Fᵀ times the metric is the
# identity. The metric is still the start's.
factor, metric = read("momentum_factor"), read("inverse_mass")
np.testing.assert_array_equal(metric, start_metric)
np.testing.assert_allclose(factor @ factor.T @ metric, np.eye(len(metric)), rtol=0, atol=1e-12)
# The chain's point, the two ends of its tree and its proposal. An evaluation leaves the state it
# made in the chain's point or, where it ends a doubling, in one end of the tree.
points = []
for prefix in ("", "left_", "right_", "proposal_"):
    point = {part: read(prefix + part) for part in ("position", "logdensity", "gradient")}
    assert all(np.all(np.isfinite(v)) for v in point.values()), prefix + "position"
    logp, grad = emitted(point["position"])
    np.testing.assert_allclose(point["logdensity"], logp, rtol=1e-9, atol=1e-9, err_msg=prefix + "logdensity")
    np.testing.assert_allclose(point["gradient"], grad, rtol=1e-8, atol=1e-8, err_msg=prefix + "gradient")
    points.append(dict(name=prefix + "position", **{part: v.tolist() for part, v in point.items()}))
first = start["model_position"][0].tolist()
moved = [point["name"] for point in points if point["position"] != first]
assert moved, "every state of the round is the start: the round evaluated nothing new"
# The file holds what the script cannot hold itself: the start and the four states, for the
# native target. The round's count of evaluations is held above, from the state.
(directory / "round.json").write_text(json.dumps(dict(start=first, points=points)))
print(f"BRM fixed-dense export without centring cells: one round of {EVALUATIONS} evaluations ran; "
      f"{len(points)} states carry the emitted model's density and gradient, {len(moved)} away from the start")
