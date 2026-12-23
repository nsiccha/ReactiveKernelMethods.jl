"""Run the emitted quorum on the scripted chains of quorum.jl and compare every verdict with the native one."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])

import cases
import scripted

# The defaults of the native `run!`, in `CHAIN_VERDICT_DEFAULTS`' order.
THRESHOLDS = np.array([10.0, 0.1, 25.0, 4.0, 10.0, 1.0])


def start(script):
    return scripted.initialize(clock=np.int64(0), script=script, verdict=np.array([0.0, np.nan, np.nan, np.nan]))


def read(name, states):
    return np.asarray(jax.vmap(scripted.READERS[scripted.QUANTITIES.index(name)])(states)[1])


ADMITTED = 2  # `CENTERING_STATUSES` in src/quorum.jl
refused = 0
for name, min_completed, scripts, verdicts, clocks in cases.CASES:
    states = jax.vmap(start)(np.array(scripts))
    done = jax.jit(scripted.run_quorum)(states, min_completed, THRESHOLDS)
    np.testing.assert_allclose(read("verdict", done), np.array(verdicts), rtol=1e-12, err_msg=name)
    np.testing.assert_array_equal(read("clock", done), clocks, err_msg=name)
    # The first entry is the status: 0 while running, then admitted or the reason.
    refused += int(np.sum(np.array(verdicts)[:, 0] != ADMITTED))
assert refused >= 4, refused
print("quorum:", len(cases.CASES), "scripted cases,", refused, "chains not admitted")
