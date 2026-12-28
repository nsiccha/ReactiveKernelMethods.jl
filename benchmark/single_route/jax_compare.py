"""JAX: RKM's emitter against the single route, on the entry values `emit.jl` wrote.

For one case (`hmc` or `nuts`) and each dimension: the bits of every output of
both modules against Julia's reference interpreter and against each other,
the time to trace and compile, and the warm time per transition.

    python jax_compare.py <directory written by emit.jl> <case> [--chains N] <dimension>...

With `--chains N` the first N entry values run as N chains under `jax.vmap`,
and the time is that of one round of N transitions.
"""
import importlib.util
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
# RKM's NUTS module imports the package's replay bindings for supplied variates.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ordered(result, names):
    """The outputs in `names` order; a ReactiveKernels module returns a dictionary."""
    return tuple(result[n] for n in names) if isinstance(result, dict) else tuple(result)


def entry(module, name, names, values, static, chains=1, wrap=lambda function: function):
    """The module's function with the run-fixed integers closed over and every other input traced.

    `wrap` is applied to the function of one chain, before `jax.vmap` and `jax.jit`.

    The traced arguments are in the order of `names`. A module that lists its
    own `INPUTS` and `OUTPUTS` takes each argument, and returns each result,
    under its name.
    """
    function = getattr(module, name)
    traced = [i for i, n in enumerate(names) if n not in static]
    fixed = [int(v) if n in static else None for n, v in zip(names, values)]
    own = getattr(module, "INPUTS", None)
    if own is not None and set(own) != set(names):
        raise ValueError(f"the module takes {sorted(set(own) ^ set(names))} differently from the entry values")
    order = None if own is None else [names.index(n) for n in own]
    outputs = getattr(module, "OUTPUTS", None)

    def call(*args):
        full = list(fixed)
        for i, v in zip(traced, args):
            full[i] = v
        result = function(*(full if order is None else [full[i] for i in order]))
        return result if outputs is None or isinstance(result, dict) else dict(zip(outputs, result, strict=True))

    return jax.jit(wrap(call) if chains == 1 else jax.vmap(wrap(call))), traced


def batch(examples, traced, chains):
    """The traced inputs of the first `chains` entry values, stacked along a new first axis."""
    if len(examples) < chains:
        raise ValueError(f"{chains} chains need {chains} entry values; the data has {len(examples)}")
    rows = [[example["inputs"][j] for j in traced] for example in examples[:chains]]
    return [jax.tree_util.tree_map(lambda *xs: np.stack(xs), *column) for column in zip(*rows)]


def same_bits(a, b):
    """None when every leaf has the same type, shape and bytes, else what differs."""
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        return f"{len(la)} leaves against {len(lb)}"
    worst = None
    for x, y in zip(la, lb):
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape:
            return f"shape {x.shape} against {y.shape}"
        if x.dtype.kind != y.dtype.kind:
            return f"dtype {x.dtype} against {y.dtype}"
        if x.dtype.kind == "f":
            if x.astype("<f8").tobytes() != y.astype("<f8").tobytes():
                difference = float(np.max(np.abs(x - y))) if x.size else 0.0
                worst = max(worst or 0.0, difference)
        elif not np.array_equal(x, y):
            return "integer or boolean values differ"
    return None if worst is None else f"max abs difference {worst:.3g}"


def compare(got, want, names):
    bad = [f"{n}: {d}" for n, x, y in zip(names, got, want) if (d := same_bits(x, y)) is not None]
    return "same" if not bad else "; ".join(bad[:3]) + (f" (+{len(bad) - 3} more)" if len(bad) > 3 else "")


def timed(function, args):
    start = time.perf_counter()
    jax.block_until_ready(function(*args))
    return time.perf_counter() - start


def main(directory, case, dimensions, chains=1):
    sources = {"RKM emitter": ("rkm", "transition"), "single route": ("single", "kernel")}
    rows = []
    for d in dimensions:
        data = load(directory / f"{case}_data_{d}.py")
        routes = {}
        for label, (suffix, name) in sources.items():
            path = directory / f"{case}_{suffix}.py"
            if not path.exists():
                rows.append((case, d, label, "module was not emitted", "", "", "", ""))
                continue
            try:
                routes[label] = entry(load(path), name, data.INPUTS, data.CASES[0]["inputs"], data.STATIC, chains)
            except Exception as error:  # report the refusal; the other route still runs
                rows.append((case, d, label, f"import failed: {type(error).__name__}: {error}"[:300], "", "", "", ""))
        results, compile_seconds, first, failed = {}, {}, {}, set()
        for label, (function, traced) in routes.items():
            try:
                # One call per entry value, or one call for all chains.
                calls = ([[example["inputs"][j] for j in traced] for example in data.CASES] if chains == 1
                         else [batch(data.CASES, traced, chains)])
                outputs = []
                for i, values in enumerate(calls):
                    args = [jax.device_put(v) for v in values]
                    if i == 0:
                        first[label] = args
                        compile_seconds[label] = timed(function, args)
                    result = ordered(function(*args), data.OUTPUTS)
                    outputs.extend([result] if chains == 1 else
                                   [tuple(np.asarray(x)[k] for x in result) for k in range(chains)])
                results[label] = outputs
            except Exception as error:
                failed.add(label)
                rows.append((case, d, label, f"failed: {type(error).__name__}: {error}"[:300], "", "", "", ""))
        live = [label for label in routes if label not in failed]
        # Interleaved warm samples of the first call.
        samples = {label: [] for label in live}
        counts = {}
        for label in live:
            function, args = routes[label][0], first[label]
            routes[label] = (function, args)
            counts[label] = max(1, min(20000, int(0.1 / max(timed(function, args), 1e-7))))
        for _ in range(15):
            for label in live:
                function, args = routes[label]
                start = time.perf_counter()
                for _ in range(counts[label]):
                    jax.block_until_ready(function(*args))
                samples[label].append((time.perf_counter() - start) / counts[label])
        for label in live:
            julia = [compare(got, example["expected"], data.OUTPUTS)
                     for got, example in zip(results[label], data.CASES)]
            other = next((x for x in live if x != label), None)
            each = "" if other is None else next(
                (c for c in (compare(a, b, data.OUTPUTS) for a, b in zip(results[label], results[other]))
                 if c != "same"), "same")
            rows.append((case, d, label, next((c for c in julia if c != "same"), "same"), each,
                         f"{compile_seconds[label]:.2f}", f"{min(samples[label]) * 1e6:.1f}",
                         f"{statistics.median(samples[label]) * 1e6:.1f}"))
    print(f"device: {jax.devices()[0]}, jax {jax.__version__}"
          + ("" if chains == 1 else f", {chains} chains under jax.vmap"))
    unit = "transition" if chains == 1 else f"round of {chains} transitions"
    print("| case | d | route | bits vs. Julia interpreter | bits vs. the other route | first call, s "
          f"| µs per {unit}, least | median |")
    print("|---|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")


if __name__ == "__main__":
    rest, chains = sys.argv[3:], 1
    if rest[:1] == ["--chains"]:
        chains, rest = int(rest[1]), rest[2:]
    main(Path(sys.argv[1]), sys.argv[2], [int(x) for x in rest], chains)
