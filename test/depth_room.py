"""The stored dense module refuses a depth limit above the levels that its state has arrays for.

JAX stops at no index outside an array, so without this a chain goes on with the wrong subtrees.
"""
import sys

sys.dont_write_bytecode = True

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify
from rkm_bundle import ExportBundle

bundle = ExportBundle(ROOT / "test/generated/orchestration/fixed_dense-Float64", kind="fixed_dense", chains=1, max_tree_depth=3)
prepared = bundle.prepare(dict(shift=np.zeros(3), scale=np.array([1.0, 2.0, 0.5])))
module = bundle.bind(prepared)
at = module.QUANTITIES.index
state = bundle.template(prepared, 20)
WAITING = ("pending_first", "pending_sum")
assert [state[0][at(n)].shape for n in WAITING] == [(3, 3), (3, 3)]


def write(state, name, value):
    return module.WRITERS[at(name)](state, value)


def refusal(call):
    try:
        call()
    except ValueError as error:
        return str(error)
    raise AssertionError("not refused")


# The chain also counts its trees by depth, and JAX stops at a count that is missing, with words that do not name the
# limit. Here only the arrays of the waiting subtrees are short, so nothing else stops a chain.
for name in ("warmup_depths", "sampling_depths"):
    state = write(state, name, jnp.zeros(11, state[0][at(name)].dtype))

# The writer: a number that is known, as one of Python, of NumPy or of JAX.
for deeper in (10, np.int64(10), jnp.asarray(10)):
    said = refusal(lambda: write(state, "max_depth", deeper))
    assert said.startswith("`max_depth` is 10 in this call, which needs 10 entries in `pending_first`, and the array has 3. "), said
    assert "write the larger arrays first and `max_depth` after them" in said, said
for fits in (1, 3):
    assert int(write(state, "max_depth", fits)[0][at("max_depth")]) == fits

# The order that the refusal names, and a number that is traced, as where a caller makes the state inside `jax.jit`.
larger = state
for name in WAITING:
    larger = write(larger, name, jnp.zeros((10, 3)))
assert int(write(larger, "max_depth", 10)[0][at("max_depth")]) == 10
traced = jax.jit(lambda n: write(state, "max_depth", n))(10)
assert int(traced[0][at("max_depth")]) == 10

# A round whose state got the number some other way: refused where the number is known, and by the checks that a caller
# collects where it is traced.
assert refusal(lambda: module.run(traced)).startswith("`max_depth` is 10 in this call")
error, _ = jax.jit(checkify.checkify(module.run, errors=checkify.user_checks))(traced)
assert "`max_depth` needs more entries in `pending_first` than the array has" in str(error.get()), error.get()
error, _ = jax.jit(checkify.checkify(module.run, errors=checkify.user_checks))(write(larger, "max_depth", 10))
assert error.get() is None, error.get()
print("ok")
