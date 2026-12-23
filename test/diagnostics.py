"""Run the JAX modules of test/diagnostics.jl on its cases and print every output.

Usage: python test/diagnostics.py <directory written by test/diagnostics.jl>

The directory holds `diagnostics_cases.py` and the modules ReactiveKernels emitted, `diagnostics_ess.py` and
`diagnostics_psis.py`, and the module of the method `ess_rhat_method`, `diagnostics_method.py` (any may be missing:
a kernel or a method JAX does not translate). For each module this writes `ess.out`, `psis.out` or `method.out`
there, one line an output, `case name values...`, with every float as the hexadecimal text of its bits. The Julia
test holds those lines to the recorded values; nothing is compared here.

A module that raises leaves no file, its traceback is printed, the other modules still run, and the exit status
is 1.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
import traceback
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


def ess_inputs():
    """The saved draws of every case, by the kernel's input names."""
    for k, (rows, columns, values, counted, n) in enumerate(CASES.ESS, start=1):
        draws = floats(values).reshape((rows, columns), order="F")
        mask = np.array([word == "1" for word in counted.split()], dtype=np.bool_)
        yield k, {"draws": draws, "counted": mask, "n": np.int64(n)}


def ess_lines(k, bulk, tail, rhat, finite):
    return [f"{k} ess_bulk {shown(bulk)}", f"{k} ess_tail {shown(tail)}", f"{k} rhat {shown(rhat)}",
            f"{k} finite {int(bool(finite))}"]


def run_ess(module):
    # One compiled program for every case: they share one shape, and `n` is a run-time number.
    point = jax.jit(module.ess_rhat)
    lines = []
    for k, inputs in ess_inputs():
        lines += ess_lines(k, *point(inputs["draws"], inputs["counted"], inputs["n"]))
    return lines


def run_method(module):
    # The method's module names its inputs and outputs; the cases are the kernel's.
    step = jax.jit(module.transition)
    lines = []
    for k, inputs in ess_inputs():
        result = dict(zip(module.OUTPUTS, step(*(inputs[name] for name in module.INPUTS)), strict=True))
        lines += ess_lines(k, result["ess_bulk"], result["ess_tail"], result["rhat"], result["finite"])
    return lines


def run_psis(module):
    smooth = jax.jit(module.psis)
    lines = []
    for k, (values, n) in enumerate(CASES.PSIS, start=1):
        log_weights, shape = smooth(floats(values), np.int64(n))
        log_weights = np.asarray(log_weights, dtype=np.float64)
        lines += [f"{k} log_weights {len(log_weights)} " + " ".join(shown(w) for w in log_weights),
                  f"{k} shape {shown(shape)}"]
    return lines


failed = False
for name, run, output in (("diagnostics_ess", run_ess, "ess.out"), ("diagnostics_method", run_method, "method.out"),
                          ("diagnostics_psis", run_psis, "psis.out")):
    if not (DIRECTORY / f"{name}.py").exists():
        continue
    try:
        lines = run(importlib.import_module(name))
    except Exception:  # the other modules still run; the caller sees the status and the missing file
        traceback.print_exc()
        failed = True
        continue
    (DIRECTORY / output).write_text("\n".join(lines) + "\n")
sys.exit(1 if failed else 0)
