"""Run the emitted quorum on the scripted chains of quorum.jl and compare every verdict with the native one."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from same_shape import equal

jax.config.update("jax_enable_x64", True)
sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parents[1] / "python")]

from rkm_checks import Checks
from rkm_lanes import mapped_admission

import admission
import cases
import scripted


def start(script):
    return scripted.initialize(clock=np.int64(0), script=script, verdict=np.array([0.0, np.nan, np.nan, np.nan]))


def read(name, states):
    return np.asarray(jax.vmap(scripted.READERS[scripted.QUANTITIES.index(name)])(states)[1])


ADMITTED = 2  # `CENTERING_STATUSES` in src/quorum.jl
refused = 0
# One compilation serves the cases with equally many chains.
run_quorum = jax.jit(scripted.run_quorum)
for name, min_completed, scripts, verdicts, clocks, thresholds in cases.CASES:
    states = jax.vmap(start)(np.array(scripts))
    done = run_quorum(states, min_completed, np.array(thresholds))
    np.testing.assert_allclose(read("verdict", done), np.array(verdicts), rtol=1e-12, err_msg=name)
    np.testing.assert_array_equal(read("clock", done), clocks, err_msg=name)
    # The first entry is the status: 0 while running, then admitted or the reason.
    refused += int(np.sum(np.array(verdicts)[:, 0] != ADMITTED))
assert refused >= 4, refused
print("quorum:", len(cases.CASES), "scripted cases,", refused, "chains not admitted")

# The admission as `run_fits` compiles it: emitted with `:checkify` checks,
# mapped over a batch of fits, the `settle` flag static. The two fits take
# different numbers of passes, and each gets its native verdict.
assert admission.RUNTIME_CHECKS == "checkify"
checks = Checks.of(admission, "the admission")
# The resolved module's `admit` hands the kernel `settle` as an array.
module = SimpleNamespace(admit=lambda s, v, settle, t: admission.admit(s, v, jnp.asarray(settle), t))
mapped = checks.compiled(mapped_admission(module, checks.lanes), static_argnums=2)
summaries = np.array(cases.MAPPED["summaries"])
verdicts = np.tile(np.array([0.0, np.nan, np.nan, np.nan]), summaries.shape[:2] + (1,))
# In `CHAIN_VERDICT_DEFAULTS`' order, as quorum.jl judged them.
defaults = np.array([10.0, 0.1, 25.0, 4.0, 10.0, 1.0])
for settle, native in ((False, cases.MAPPED["judged"]), (True, cases.MAPPED["settled"])):
    verdicts, admitted, active = (np.asarray(x) for x in mapped(summaries, verdicts, settle, defaults))
    for fit, (native_verdicts, native_admitted, native_active) in enumerate(native):
        np.testing.assert_allclose(verdicts[fit], np.array(native_verdicts), rtol=1e-12, err_msg=f"fit {fit}")
        equal(admitted[fit], native_admitted, err_msg=f"fit {fit}, settle={settle}")
        equal(active[fit], native_active, err_msg=f"fit {fit}, settle={settle}")
print("quorum: one mapped admission of", len(summaries), "fits, judged and settled")
