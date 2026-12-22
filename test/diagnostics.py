"""Run the JAX modules of test/diagnostics.jl on its cases and print every output.

Usage: python test/diagnostics.py <directory written by test/diagnostics.jl>

The directory holds `diagnostics_cases.py` and the modules ReactiveKernels emitted, `diagnostics_ess.py` and
`diagnostics_psis.py` (either may be missing: a kernel JAX does not translate). For each module this writes
`ess.out` or `psis.out` there, one line an output, `case name values...`, with every float as the hexadecimal text
of its bits. The Julia test holds those lines to the recorded values; nothing is compared here.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

DIRECTORY = Path(sys.argv[1])
sys.path.insert(0, str(DIRECTORY))
CASES = importlib.import_module("diagnostics_cases")


def floats(text):
    return np.array([float.fromhex(word) for word in text.split()], dtype=np.float64)


def shown(value):
    """One float as portable_c_host.jl's `parse_float` reads it."""
    value = float(value)
    if value != value:
        return "NaN"
    if value in (float("inf"), float("-inf")):
        return "Inf" if value > 0 else "-Inf"
    return value.hex()


def emitted(name):
    return importlib.import_module(name) if (DIRECTORY / f"{name}.py").exists() else None


ess = emitted("diagnostics_ess")
if ess is not None:
    # One compiled program for every case: they share one shape, and `n` is a run-time number.
    point = jax.jit(ess.ess_rhat)
    lines = []
    for k, (rows, columns, values, counted, n) in enumerate(CASES.ESS, start=1):
        draws = floats(values).reshape((rows, columns), order="F")
        mask = np.array([word == "1" for word in counted.split()], dtype=np.bool_)
        bulk, tail, rhat, finite = point(draws, mask, np.int64(n))
        lines += [f"{k} ess_bulk {shown(bulk)}", f"{k} ess_tail {shown(tail)}", f"{k} rhat {shown(rhat)}",
                  f"{k} finite {int(bool(finite))}"]
    (DIRECTORY / "ess.out").write_text("\n".join(lines) + "\n")

psis = emitted("diagnostics_psis")
if psis is not None:
    smooth = jax.jit(psis.psis)
    lines = []
    for k, (values, n) in enumerate(CASES.PSIS, start=1):
        log_weights, shape = smooth(floats(values), np.int64(n))
        log_weights = np.asarray(log_weights, dtype=np.float64)
        lines += [f"{k} log_weights {len(log_weights)} " + " ".join(shown(w) for w in log_weights),
                  f"{k} shape {shown(shape)}"]
    (DIRECTORY / "psis.out").write_text("\n".join(lines) + "\n")
