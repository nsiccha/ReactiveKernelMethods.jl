"""Run the emitted block and score kernels on the draws of streaming.jl and compare with the native numbers."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import numpy as np
from same_shape import close

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])

import cases
import score_kernels

blocks, mass = jax.jit(score_kernels.blocks), jax.jit(score_kernels.mass)
with_error = 0
for name, draws, density, limit, count, capacity, native_blocks, native_mass in cases.CASES:
    draws, density = np.array(draws), np.array(density)
    d = draws.shape[0]
    state = (np.zeros((d, cases.BLOCKS)), np.zeros((d, cases.BLOCKS)), np.zeros((d, 2)),
             np.zeros(cases.BLOCKS), np.zeros(cases.BLOCKS), np.float64(0.0))
    # The draws go through a round's buffer, as a chain's do. Unused columns
    # hold NaN: no sum may read them.
    start = 0
    while start < count:
        used = min(capacity, count - start)
        buffer, densities = np.full((d, capacity), np.nan), np.full(capacity, np.nan)
        buffer[:, :used] = draws[:, start:start + used]
        densities[:used] = density[start:start + used]
        state = blocks(*state, buffer, densities, used, start, limit, True)
        start += used
    for got, want in zip(state, native_blocks):
        close(np.asarray(got), np.array(want), rtol=1e-9, atol=1e-9, err_msg=name)
    got = np.asarray(mass(*state, count, limit, cases.MIN_BLOCKS, np.float64(cases.BLOCK_RATIO),
                          np.float64(cases.GROWTH_CAP)))
    # Score, error and ceiling. A NaN must be a NaN on both sides.
    np.testing.assert_allclose(got, np.array(native_mass), rtol=1e-9, err_msg=name)
    with_error += int(np.isfinite(native_mass[1]))
assert 0 < with_error < len(cases.CASES), with_error
print("streaming:", len(cases.CASES), "cases,", with_error, "with an error")
