"""JAX time of one leapfrog step per call (`nuts_advance_kernel`), one chain and batched.

Runs the step from a fresh tree for a number of rounds, feeding each result
back, with the module ReactiveKernels emits for the kernel (the single route)
and the module RKM's emitter writes for the same method. Reports the time to
trace and compile and the warm time per round, and compares the bits of the
outputs both forms share after every round.

    python advance_jax.py <directory written by emit.jl> <chains> <rounds> <dimension>...
"""
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
SHARED = ("position", "logdensity", "gradient", "done", "n_states", "depth", "diverged", "acceptance_rate")


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def as_tuple(value, fields):
    """A result record as the tuple a ReactiveKernels module takes for a record input.

    The module returns a record as a dictionary in its own key order, so the
    fields are taken by name in the order of the input.
    """
    return tuple(value[k] for k in fields) if isinstance(value, dict) else value


def stepper(function, names, values, chains):
    """`function` with `max_depth` fixed and every other input traced, batched over `chains`."""
    traced = [i for i, n in enumerate(names) if n != "max_depth"]
    fixed = [int(v) if n == "max_depth" else None for n, v in zip(names, values)]

    def call(*args):
        full = list(fixed)
        for i, v in zip(traced, args):
            full[i] = v
        return function(*full)

    start = [jax.tree_util.tree_map(jnp.asarray, values[i]) for i in traced]
    if chains > 0:
        call = jax.vmap(call)
        start = [jax.tree_util.tree_map(lambda x: jnp.stack([x] * chains), v) for v in start]
    return jax.jit(call), [names[i] for i in traced], start


def run(function, names, args, outputs, rounds, records):
    """Per-round seconds and the shared outputs of every round."""
    seconds, shared = [], []
    for _ in range(rounds):
        start = time.perf_counter()
        result = jax.block_until_ready(function(*args))
        seconds.append(time.perf_counter() - start)
        result = result if isinstance(result, dict) else dict(zip(outputs, result))
        shared.append({k: np.asarray(result[k]) for k in SHARED if k in result})
        args = [as_tuple(result[n], records.get(n)) if n in result else a for n, a in zip(names, args)]
    return seconds, shared


def agreement(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        for key in x.keys() & y.keys():
            if x[key].shape != y[key].shape:
                return f"round {i + 1}: {key} has shape {x[key].shape} against {y[key].shape}"
            if x[key].astype("<f8").tobytes() != y[key].astype("<f8").tobytes():
                return f"round {i + 1}: {key} differs by {np.max(np.abs(x[key].astype(float) - y[key])):.3g}"
    return "same"


def main(directory, chains, rounds, dimensions):
    rows = []
    for d in dimensions:
        data = load(directory / f"advance_data_{d}.py")
        forms = {
            "RKM emitter": ("advance_rkm.py", "transition", data.METHOD_INPUTS, data.METHOD_VALUES, data.METHOD_OUTPUTS),
            "single route": ("advance_single.py", "kernel", data.ENTRY, data.ENTRY_VALUES, None),
        }
        shared = {}
        for label, (file, name, names, values, outputs) in forms.items():
            try:
                function, traced, start = stepper(getattr(load(directory / file), name), names, values, chains)
                first = time.perf_counter()
                jax.block_until_ready(function(*start))
                first = time.perf_counter() - first
                seconds, shared[label] = run(function, traced, start, outputs, rounds, {"tree": data.TREE})
                rows.append([d, label, f"{first:.2f}", f"{min(seconds) * 1e3:.3f}",
                             f"{statistics.median(seconds) * 1e3:.3f}", f"{max(seconds) * 1e3:.3f}"])
            except Exception as error:
                rows.append([d, label, f"failed: {type(error).__name__}: {error}"[:400], "", "", ""])
        bits = agreement(*shared.values()) if len(shared) == 2 else "one form did not run"
        for row in rows:
            if row[0] == d and len(row) == 6:
                row.append(bits)
    batch = f"{chains} chains under jax.vmap" if chains > 0 else "one chain"
    print(f"device: {jax.devices()[0]}, jax {jax.__version__}, {batch}, {rounds} rounds")
    print("| d | form | first call, s | ms per round, least | median | most | shared outputs, both forms |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4:]])
