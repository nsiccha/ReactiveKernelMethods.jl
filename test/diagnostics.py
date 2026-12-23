"""Run the JAX modules of test/diagnostics.jl on its cases and print every output.

Usage: python test/diagnostics.py <directory written by test/diagnostics.jl> [single]

The directory holds `diagnostics_cases.py` and any of the modules of `MODULES` below, as `diagnostics_<name>.py`:
those ReactiveKernels emitted for the two kernels and the one of the method `ess_rhat_method`. A module that is
missing is one JAX does not translate, or one of another run. For each module that ran this writes two files there:

- `<name>.out`, one line an output, `case name values...`, with every float as the hexadecimal text of its bits;
- `<name>.floats`, the dtypes of the float outputs and whether JAX's 64-bit mode was on, as `float64 x64=True`.

The Julia test holds those lines to the recorded values; nothing is compared here.

Without `single` the process turns JAX's 64-bit mode on. With it the process leaves that mode alone, as a device
without float64 would, and an integer is 32 bits wide. The test chooses the modules of a process by what it
writes into the directory.

A module that raises leaves `<name>.error` instead, with the error's type and message in one line. Its traceback
is printed, the other modules still run, and the exit status is 1.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
import traceback
from pathlib import Path

import jax

SINGLE = sys.argv[2:] == ["single"]
if not SINGLE:
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

DIRECTORY = Path(sys.argv[1])
sys.path.insert(0, str(DIRECTORY))
CASES = importlib.import_module("diagnostics_cases")
INTEGER = np.int32 if SINGLE else np.int64


def floats(text, dtype):
    """The values of a case. Those of a `Float32` case are single-precision numbers, so the cast is exact."""
    return np.array([float.fromhex(word) for word in text.split()], dtype=np.float64).astype(dtype)


def shown(value):
    """One float as portable_c_host.jl's `parse_float` reads it."""
    value = float(value)
    if value != value:
        return "NaN"
    if value in (float("inf"), float("-inf")):
        return "Inf" if value > 0 else "-Inf"
    return value.hex()


def dtypes(*values):
    return {np.asarray(value).dtype.name for value in values}


def ess_inputs(dtype):
    """The saved draws of every case, by the kernel's input names."""
    for k, (rows, columns, values, counted, n) in enumerate(CASES.ESS, start=1):
        draws = floats(values, dtype).reshape((rows, columns), order="F")
        mask = np.array([word == "1" for word in counted.split()], dtype=np.bool_)
        yield k, {"draws": draws, "counted": mask, "n": INTEGER(n)}


def ess_lines(k, bulk, tail, rhat, finite):
    return [f"{k} ess_bulk {shown(bulk)}", f"{k} ess_tail {shown(tail)}", f"{k} rhat {shown(rhat)}",
            f"{k} finite {int(bool(finite))}"]


def run_ess(module, dtype):
    # One compiled program for every case: they share one shape, and `n` is a run-time number.
    point = jax.jit(module.ess_rhat)
    lines, kinds = [], set()
    for k, inputs in ess_inputs(dtype):
        bulk, tail, rhat, finite = point(inputs["draws"], inputs["counted"], inputs["n"])
        lines += ess_lines(k, bulk, tail, rhat, finite)
        kinds |= dtypes(bulk, tail, rhat)
    return lines, kinds


def run_method(module, dtype):
    # The method's module names its inputs and outputs; the cases are the kernel's.
    step = jax.jit(module.transition)
    lines, kinds = [], set()
    for k, inputs in ess_inputs(dtype):
        result = dict(zip(module.OUTPUTS, step(*(inputs[name] for name in module.INPUTS)), strict=True))
        bulk, tail, rhat = result["ess_bulk"], result["ess_tail"], result["rhat"]
        lines += ess_lines(k, bulk, tail, rhat, result["finite"])
        kinds |= dtypes(bulk, tail, rhat)
    return lines, kinds


def run_psis(module, dtype):
    smooth = jax.jit(module.psis)
    lines, kinds = [], set()
    for k, (values, n) in enumerate(CASES.PSIS, start=1):
        log_weights, shape = smooth(floats(values, dtype), INTEGER(n))
        kinds |= dtypes(log_weights, shape)
        log_weights = np.asarray(log_weights, dtype=np.float64)
        lines += [f"{k} log_weights {len(log_weights)} " + " ".join(shown(w) for w in log_weights),
                  f"{k} shape {shown(shape)}"]
    return lines, kinds


# A module's name, how it runs, and the float type of its inputs. `_float32` is a module for `Float64` given
# `Float32` values, `_single` a module emitted for `Float32`.
MODULES = (
    ("ess", run_ess, np.float64),
    ("method", run_method, np.float64),
    ("psis", run_psis, np.float64),
    ("ess_float32", run_ess, np.float32),
    ("psis_float32", run_psis, np.float32),
    ("method_single", run_method, np.float32),
    ("psis_single", run_psis, np.float32),
)

failed = False
for name, run, dtype in MODULES:
    if not (DIRECTORY / f"diagnostics_{name}.py").exists():
        continue
    try:
        lines, kinds = run(importlib.import_module(f"diagnostics_{name}"), dtype)
    except Exception as error:  # the other modules still run; the caller sees the status and the error's line
        traceback.print_exc()
        text = " ".join(f"{type(error).__name__}: {error}".split())
        (DIRECTORY / f"{name}.error").write_text(text + "\n")
        failed = True
        continue
    # Asked after the module ran: a module may turn the 64-bit mode on when it is imported.
    x64 = jnp.zeros(()).dtype.name == "float64"
    (DIRECTORY / f"{name}.floats").write_text(f"{','.join(sorted(kinds))} x64={x64}\n")
    (DIRECTORY / f"{name}.out").write_text("\n".join(lines) + "\n")
sys.exit(1 if failed else 0)
