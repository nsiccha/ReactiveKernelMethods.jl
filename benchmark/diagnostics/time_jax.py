"""Time the JAX modules of ess_rhat_method that benchmark/diagnostics/time.jl wrote.

Usage: python benchmark/diagnostics/time_jax.py <directory written by time.jl>

For the module for Float64 and the one for Float32: the first call, which traces and compiles, and of five later
calls the fastest. It runs on the device this Python's JAX uses, a GPU where it has one, and prints which.

JAX's 64-bit mode is on for both modules, and `n` is a 64-bit integer. The floats of the module for Float32 stay
single precision there; the dtype of its outputs is printed. That module also runs without the mode, which
test/diagnostics.jl holds and this script does not time.

Nothing is held to a recorded value here; test/diagnostics.jl does that.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
import json
from pathlib import Path
from time import perf_counter

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

DIRECTORY = Path(sys.argv[1])
sys.path.insert(0, str(DIRECTORY))
CASE = json.loads((DIRECTORY / "case.json").read_text())
D, CHAINS, N = CASE["coordinates"], CASE["chains"], CASE["draws"]
# A coordinate a row and the chains side by side, written by Julia column by column.
VALUES = np.fromfile(DIRECTORY / "draws.f64", dtype="<f8").reshape((D, CHAINS * N), order="F")


def timed(name, dtype):
    module = importlib.import_module(name)
    step = jax.jit(module.transition)
    inputs = {"draws": jnp.asarray(VALUES.astype(dtype)), "counted": jnp.ones(CHAINS, dtype=jnp.bool_),
              "n": np.int64(N)}
    arguments = [inputs[key] for key in module.INPUTS]
    start = perf_counter()
    result = jax.block_until_ready(step(*arguments))
    first = perf_counter() - start
    later = []
    for _ in range(5):
        start = perf_counter()
        result = jax.block_until_ready(step(*arguments))
        later.append(perf_counter() - start)
    out = dict(zip(module.OUTPUTS, result, strict=True))
    floats = sorted({np.asarray(out[key]).dtype.name for key in ("ess_bulk", "ess_tail", "rhat")})
    print(f"| `{name}` | {np.dtype(dtype).name} | {','.join(floats)} | {first:.3f} | {1000 * min(later):.3f} | "
          f"{float(out['ess_bulk']):.4f} | {float(out['ess_tail']):.4f} | {float(out['rhat']):.6f} | "
          f"{bool(out['finite'])} |")


print(f"jax {jax.__version__}, devices {jax.devices()}, default backend {jax.default_backend()}")
print(f"{CHAINS} chains of {N} draws in {D} coordinates")
print()
print("| module | draws | outputs | first call (s) | later call (ms) | bulk ESS | tail ESS | R-hat | finite |")
print("|---|---|---|---|---|---|---|---|---|")
timed("diagnostics_method", np.float64)
timed("diagnostics_method_single", np.float32)
