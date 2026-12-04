"""Whole-method native/JAX agreement with a deterministic sampler interface."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "generated"), str(ROOT / "python"), str(ROOT / "test")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import adaptive_centering
from quorum_fixture import BINDINGS
from rkm_state import centering_state, quorum_thresholds, chain_batch, chain_report, value

method = adaptive_centering.bind(**BINDINGS)
START = [0.3, 1.2, -0.5]
run_quorum = jax.jit(method.run_quorum)
begin_quorum = jax.jit(method.begin_quorum)
advance_quorum = jax.jit(method.advance_quorum)


def equal_trees(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        np.testing.assert_array_equal(a, b)


def nan(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


# Every quorum case of the native test: statuses, verdicts, draws, controls.
expected = json.loads((ROOT / "test" / "generated" / "quorum_expected.json").read_text())
for name, case in expected.items():
    template = centering_state(method, key=1, model_position=START, control=[0.4], indices=[1],
                               window_length=10, n_draws=20, max_windows=6)
    batch = chain_batch(method, template, jnp.asarray(case["keys"]))
    result = run_quorum(batch, case["min_completed"], quorum_thresholds())
    jax.block_until_ready(result)
    for budget in (1, 2, 3):
        carry = begin_quorum(batch, case["min_completed"], quorum_thresholds())
        while not bool(carry.finished):
            equal_trees(carry, advance_quorum(carry, 0))
            before = int(carry.rounds)
            carry = advance_quorum(carry, budget)
            assert 0 < int(carry.rounds) - before <= budget
        equal_trees(carry.states, result)
        equal_trees(advance_quorum(carry, 1), carry)
    # Split execution is idempotent on either side of the admission boundary.
    carry = begin_quorum(batch, case["min_completed"], quorum_thresholds())
    while not bool(carry.finished):
        pending = jax.jit(method.round_quorum)(carry)
        equal_trees(jax.jit(method.round_quorum)(pending), pending)
        carry = jax.jit(method.judge_quorum)(pending)
        equal_trees(jax.jit(method.judge_quorum)(carry), carry)
    equal_trees(carry.states, result)
    assert [r["status"] for r in chain_report(method, result)] == case["statuses"], name
    verdicts = np.asarray(value(method, result, "verdict"))
    for i, verdict in enumerate(case["verdicts"]):
        np.testing.assert_allclose(verdicts[i], nan(verdict), rtol=1e-12, atol=1e-12, err_msg=name)
    for quantity in ("key", "window_index", "draw_index", "restarts", "phase",
                     "warmup_divergences", "sampling_divergences"):
        np.testing.assert_array_equal(value(method, result, quantity), case[quantity], err_msg=name)
    draws = np.asarray(value(method, result, "draws"))
    controls = np.asarray(value(method, result, "control_history"))
    conditions = np.asarray(value(method, result, "condition_history"))
    for i in range(len(case["keys"])):
        np.testing.assert_allclose(draws[i], np.asarray(case["draws"][i]).T.reshape(draws[i].shape),
                                   rtol=1e-12, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(controls[i].reshape(-1), case["controls"][i], rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(conditions[i], nan(case["conditions"][i]), rtol=1e-12, err_msg=name)
    print("quorum case", name, case["statuses"], flush=True)

# The fixed schedule, including empty histories and empty retained-draw
# buffers, under JIT and the vmap the drivers use.
off = quorum_thresholds(float("inf"), 1.0, float("inf"))
for windows, retained, key in ((2, 4, 21), (0, 4, 11), (2, 0, 16), (0, 0, 6)):
    edge = centering_state(method, key=1, model_position=START, control=[0.4], indices=[1],
                           schedule="fixed", max_windows=windows, window_length=5, n_draws=retained)
    checked = run_quorum(chain_batch(method, edge, jnp.asarray([1, 1])), 2, off)
    np.testing.assert_array_equal(value(method, checked, "key"), [key, key])
    assert value(method, checked, "draws").shape == (2, 3, retained)
    assert value(method, checked, "control_history").shape == (2, 1, windows)
    assert [r["status"] for r in chain_report(method, checked)] == ["admitted"] * 2
    if windows == 0:
        np.testing.assert_array_equal(value(method, checked, "control"), [[0.4], [0.4]])

# A new control invalidates the sampler cache and the accumulator, not the draws.
result = run_quorum(chain_batch(method, centering_state(
    method, key=1, model_position=START, control=[0.4], indices=[1], window_length=10,
    n_draws=20, max_windows=6), jnp.asarray([1])), 1, quorum_thresholds())
single = jax.tree.map(lambda x: x[0], result)
changed = method.WRITERS[method.QUANTITIES.index("control")](single, jnp.array([0.3]))
assert not changed[1][method.QUANTITIES.index("sampler_state")]
assert not changed[1][method.QUANTITIES.index("accumulator")]
np.testing.assert_array_equal(value(method, changed, "draws"), value(method, single, "draws"))
batch = jax.tree.map(lambda a, b: jnp.stack((a, b)), single, changed)
try:
    value(method, batch, "sampler_state")
    raise AssertionError("an invalid chain cache was accepted")
except ValueError:
    pass
try:
    run_quorum(chain_batch(method, edge, jnp.asarray([1, 2])), 3, off)
    jax.effects_barrier()
    raise AssertionError("an impossible quorum was accepted")
except Exception as error:
    assert "min_completed" in str(error), error
print("Full adaptive quorum method native/JAX parity passed on", jax.default_backend())
