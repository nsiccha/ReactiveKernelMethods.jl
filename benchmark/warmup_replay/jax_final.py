"""Run an emitted warm-up module on its replay case and keep every final value.

Usage: python jax_final.py <case directory> [<case directory> ...]
(PYTHONPATH must hold the package's ``python`` directory.)

The run is test/warmuphmc_jax.py's, for the native run's number of rounds.
It writes jax_final.npz, one array per leaf of every carried quantity and
chain batch, and jax.json with the deviation from the native run and timings.
"""
import sys

sys.dont_write_bytecode = True

import importlib.util
import json
import time
import traceback
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_state import value as value_of
from rkm_trace import PrefixIndex, trace_block

DTYPES = {"Float64": jnp.float64, "Float32": jnp.float32, "Int64": jnp.int64, "Bool": jnp.bool_,
          "UInt64": jnp.uint64}


def value(entry):
    if "tuple" in entry:
        return tuple(value(v) for v in entry["tuple"])
    data = entry.get("values", entry.get("value"))
    convert = lambda v: {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}.get(v, v) if isinstance(v, str) else v
    data = [convert(v) for v in data] if isinstance(data, list) else convert(data)
    array = jnp.asarray(data, dtype=DTYPES[entry["dtype"]])
    return array.reshape(tuple(entry["shape"])) if "shape" in entry else array


def run(directory):
    directory = Path(directory)
    case = json.loads((directory / "case.json").read_text())
    spec = importlib.util.spec_from_file_location("warmuphmc_case_" + directory.name, directory / "method.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    real = DTYPES[case.get("dtype", "Float64")]
    if case.get("model", "gaussian") == "one_cell":
        y, sigma = case["y"], case["sigma"]

        def value_and_gradient(q, control):
            c = control[0]
            s = jnp.exp(-c * q[2])
            z = (q[0] - c * q[1]) * s
            mu, log_tau = q[1], q[2]
            r = y - mu - jnp.exp(log_tau) * z
            value = -(z * z + mu * mu + log_tau * log_tau) / 2 - r * r / (2 * sigma * sigma)
            g = jnp.stack([-z + r * jnp.exp(log_tau) / sigma ** 2, -mu + r / sigma ** 2,
                           -log_tau + r * jnp.exp(log_tau) * z / sigma ** 2])
            return value - c * log_tau, jnp.stack([g[0] * s, g[1] - c * s * g[0], g[2] - c * z * g[0] - c])
    else:
        scales = jnp.asarray(case["scales"], dtype=real)

        def value_and_gradient(q, control):
            return -jnp.sum((q / scales) ** 2) / 2, -q / scales ** 2

    method = module.bind(value_and_gradient=value_and_gradient)
    states = [method.initialize(**{n: value(v) for n, v in chain.items()}) for chain in case["initial"]]
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    thresholds = jnp.asarray([10.0, 0.1, 25.0])
    index = PrefixIndex(case["chains"])
    write_prefix = jax.vmap(method.WRITERS[method.QUANTITIES.index("mass_prefix")])
    write_count = jax.vmap(method.WRITERS[method.QUANTITIES.index("mass_prefix_count")])

    def judge(carry, endpoints, counts):
        states = write_count(write_prefix(carry.states, endpoints), counts)
        return method.judge_quorum(carry._replace(states=states))

    step, judge = jax.jit(method.round_quorum), jax.jit(judge)
    carry = jax.jit(method.begin_quorum, static_argnums=1)(batch, case["min_completed"], thresholds)
    rounds, first, rest = 0, None, 0.0
    while not bool(carry.finished) and rounds < case["rounds"]:
        start = time.perf_counter()
        carry = jax.block_until_ready(step(carry))
        elapsed = time.perf_counter() - start
        if first is None:
            first = elapsed
        else:
            rest += elapsed
        host = jax.device_get(carry.states)
        block = trace_block(module, host)
        if np.any(block["count"]):
            index.append(block)
        counts = np.asarray(value_of(module, host, "draw_index"))
        # The prefix sums keep the precision of the case, or the state changes type.
        endpoints = index.endpoints(np.asarray(value_of(module, host, "restarts")), counts, np.dtype(real).type)
        carry = judge(carry, jnp.asarray(endpoints), jnp.asarray(counts))
        rounds += 1
    final = jax.device_get(carry.states)
    arrays = {}
    # The state holds a value for the carried quantities, which come first.
    for i, name in enumerate(method.QUANTITIES[:len(final[0])]):
        for j, leaf in enumerate(jax.tree.leaves(final[0][i])):
            arrays[f"{name}/{j}"] = np.asarray(leaf)
    np.savez(directory / "jax_final.npz", **arrays)
    worst, discrete = {}, []
    for chain, expected in enumerate(case["final"]):
        for name, entry in expected.items():
            got = jax.tree.map(lambda x: np.asarray(x[chain]), final[0][method.QUANTITIES.index(name)])
            want = jax.tree.map(np.asarray, value(entry))
            for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
                if g.dtype.kind == "f":
                    both = np.isfinite(g) & np.isfinite(w)
                    scale = np.maximum(np.abs(w), 1.0)
                    error = float(np.max(np.where(both, np.abs(g - w) / scale, 0.0), initial=0.0))
                    worst[name] = max(worst.get(name, 0.0), error)
                elif not np.array_equal(g, w):
                    discrete.append([chain + 1, name])
    report = {"rounds": rounds, "native_rounds": case["rounds"], "finished": bool(carry.finished),
              "first_round_seconds": first, "later_rounds_seconds": rest,
              "largest_native_deviation": max(worst.values(), default=0.0),
              "discrete_differences_from_native": discrete[:20], "quantities": len(method.QUANTITIES)}
    (directory / "jax.json").write_text(json.dumps(report))
    print(directory.name, report, flush=True)


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        try:
            run(directory)
        except Exception as error:  # keep the other cases; the comparison reports the missing file
            (Path(directory) / "jax.json").write_text(json.dumps({"error": repr(error)[:2000]}))
            print(Path(directory).name, "ERROR", repr(error)[:2000], flush=True)
            traceback.print_exc()
