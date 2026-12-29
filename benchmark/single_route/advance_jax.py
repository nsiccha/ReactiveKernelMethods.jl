"""JAX time of one leapfrog step per call (`nuts_advance_kernel`), one chain and batched.

Runs the step from a fresh tree for a number of rounds, feeding each result
back, with the module ReactiveKernels emits for the kernel (the single route)
and the module RKM's emitter writes for a method that calls that kernel, which
is the package's own JAX route for the step. Reports the time to trace and
compile and the warm time per round, and compares the bits of the outputs both
forms share after every round.

    python advance_jax.py <directory written by emit.jl> <metric> <chains> <rounds> <dimension>...
"""
import importlib.util
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
SHARED = ("position", "logdensity", "gradient", "done", "n_states", "depth", "diverged", "acceptance_rate")
# The caller's entry names of the state it returns under the kernel's names.
CALLER_STATE = {"tree0": "tree", "position0": "position", "logdensity0": "logdensity", "gradient0": "gradient"}


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def as_tuple(value, fields):
    """A result record as the tuple a module takes for a record input.

    A ReactiveKernels module returns a record as a dictionary in its own key
    order, so the fields are taken by name in the order of the input.
    """
    return tuple(value[k] for k in fields) if isinstance(value, dict) else value


def batched(call, start, chains):
    start = [jax.tree_util.tree_map(jnp.asarray, v) for v in start]
    if chains > 0:
        call = jax.vmap(call)
        start = [jax.tree_util.tree_map(lambda x: jnp.stack([x] * chains), v) for v in start]
    return jax.jit(call), start


def kernel_stepper(module, names, values, chains):
    """The kernel with `max_depth` fixed and every other input traced, batched over `chains`."""
    traced = [i for i, n in enumerate(names) if n != "max_depth"]
    fixed = [int(v) if n == "max_depth" else None for n, v in zip(names, values)]

    def call(*args):
        full = list(fixed)
        for i, v in zip(traced, args):
            full[i] = v
        return module.kernel(*full)

    function, start = batched(call, [values[i] for i in traced], chains)
    return function, [names[i] for i in traced], start, None, {}


def caller_stepper(module, names, values, chains):
    """RKM's module of the calling method: `max_depth` is its data, every other input is traced."""
    by_name = dict(zip(names, values, strict=True))
    data = module.prepare_data(*(int(by_name[n]) for n in module.DATA))
    function, start = batched(lambda *args: module.transition(*args, **data),
                              [by_name[n] for n in module.INPUTS], chains)
    return function, list(module.INPUTS), start, module.OUTPUTS, CALLER_STATE


def run(function, names, args, outputs, feeds, rounds, records):
    """Per-round seconds and the shared outputs of every round."""
    seconds, shared = [], []
    for _ in range(rounds):
        start = time.perf_counter()
        result = jax.block_until_ready(function(*args))
        seconds.append(time.perf_counter() - start)
        result = result if isinstance(result, dict) else dict(zip(outputs, result, strict=True))
        shared.append({k: np.asarray(result[k]) for k in SHARED if k in result})
        fed = [feeds.get(n, n) for n in names]
        args = [as_tuple(result[m], records.get(m)) if m in result else a for m, a in zip(fed, args)]
    return seconds, shared


def agreement(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        for key in x.keys() & y.keys():
            if x[key].shape != y[key].shape:
                return f"round {i + 1}: {key} has shape {x[key].shape} against {y[key].shape}"
            if x[key].astype("<f8").tobytes() != y[key].astype("<f8").tobytes():
                return f"round {i + 1}: {key} differs by {np.max(np.abs(x[key].astype(float) - y[key])):.3g}"
    return "same"


def main(directory, metric, chains, rounds, dimensions):
    rows = []
    for d in dimensions:
        data = load(directory / f"advance_{metric}_data_{d}.py")
        forms = {
            "kernel inside RKM's caller method": (f"advance_{metric}_rkm.py", caller_stepper, data.CALLER, data.CALLER_VALUES),
            "kernel alone (single route)": (f"advance_{metric}_single.py", kernel_stepper, data.ENTRY, data.ENTRY_VALUES),
        }
        shared = {}
        for label, (file, stepper, names, values) in forms.items():
            try:
                function, traced, start, outputs, feeds = stepper(load(directory / file), names, values, chains)
                first = time.perf_counter()
                jax.block_until_ready(function(*start))
                first = time.perf_counter() - first
                seconds, shared[label] = run(function, traced, start, outputs, feeds, rounds, {"tree": data.TREE})
                rows.append([metric, d, label, f"{first:.2f}", f"{min(seconds) * 1e3:.3f}",
                             f"{statistics.median(seconds) * 1e3:.3f}", f"{max(seconds) * 1e3:.3f}"])
            except Exception as error:
                rows.append([metric, d, label, f"failed: {type(error).__name__}: {error}"[:400], "", "", ""])
        bits = agreement(*shared.values()) if len(shared) == 2 else "one form did not run"
        for row in rows:
            if row[1] == d and len(row) == 7:
                row.append(bits)
    batch = f"{chains} chains under jax.vmap" if chains > 0 else "one chain"
    print(f"device: {jax.devices()[0]}, jax {jax.__version__}, {batch}, {rounds} rounds")
    print("| metric | d | form | first call, s | ms per round, least | median | most | shared outputs, both forms |")
    print("|---|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [int(x) for x in sys.argv[5:]])
