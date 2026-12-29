"""Take a chain with Pathfinder's factor in JAX over a restart that changes its centring.

DIR/pathfinder and DIR/diagonal are the one-cell funnel of test/warmuphmc_bundle.jl with `metric=:pathfinder` and
`metric=:diagonal`. The step between rounds moves the chain into the new centring and refits the diagonal. It gives
what the diagonal method's step gives from the same state, with the factor off, and so do the rounds after it.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_bundle import WarmupHMCBundle
from rkm_warmuphmc import warmuphmc_state

jax.config.update("jax_enable_x64", True)
factor = WarmupHMCBundle(str(Path(sys.argv[1], "pathfinder")), chains=1)
plain = WarmupHMCBundle(str(Path(sys.argv[1], "diagonal")), chains=1, init="start")
prepared = factor.prepare(dict(y=1.5, sigma=0.05))
control = jnp.zeros(1)
q, _, usable, fields = factor._starts(prepared, jax.random.split(jax.random.key(42), 1), None, control)
assert np.all(usable) and np.all(fields["pf_active"])


def steps(bundle):
    """The round, and the step between rounds where the chain waits for it."""
    bound = bundle.bind(prepared)
    run, between = bundle.checks.compiled(bound.run), bundle.checks.compiled(bound.between)
    return run, lambda state: between(state) if values(bundle, state)["transport_pending"] else state


def values(bundle, state):
    """What the chain carries, by name. The names after these are computed where they are read."""
    return dict(zip(bundle.module.QUANTITIES, state[0]))


def agree(a, b, names):
    for name in names:
        x, y = a[name], b[name]
        if jnp.issubdtype(x.dtype, jax.dtypes.prng_key):
            x, y = jax.random.key_data(x), jax.random.key_data(y)
        if jnp.issubdtype(x.dtype, jnp.floating):  # Two programs may round differently.
            np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-8, err_msg=name)
        else:
            np.testing.assert_array_equal(x, y, err_msg=name)


run, between = steps(factor)
start = dict(key=jax.random.key(17), position=q[0], inverse_mass=np.array([1e4, 1.0, 1e-4]), control=control)
state = warmuphmc_state(factor.module, factor.spec, **start, factor={name: x[0] for name, x in fields.items()},
                        dtype=factor.dtype)
for _ in range(40):
    state = run(state)
    before = values(factor, state)
    assert before["pf_active"]
    if before["transport_pending"]:
        break
assert before["transport_pending"] and before["restarts"] == 1

# The same chain for the diagonal method, which has every quantity but the factor's.
other = warmuphmc_state(plain.module, plain.spec, **start, dtype=plain.dtype)
names = list(values(plain, other))
missing = [name for name in names if name not in before]
assert not missing, missing
other = (tuple(before[name] for name in names), *other[1:])
run_plain, between_plain = steps(plain)

state, other = between(state), between_plain(other)
after = values(factor, state)
assert not after["pf_active"] and not after["transport_pending"]
assert after["centering_updates"] == 1 and after["control"][0] != 0
assert np.all(after["inverse_mass"] > 0) and not np.array_equal(after["inverse_mass"], before["inverse_mass"])
agree(after, values(plain, other), names)
for _ in range(3):
    state, other = between(run(state)), between_plain(run_plain(other))
last = values(factor, state)
assert last["transitions"] > after["transitions"] and not last["pf_active"]
agree(last, values(plain, other), names)
