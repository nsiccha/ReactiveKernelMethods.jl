"""Time the emitted warm-up's round on the accelerator.

Usage: python gpu_time.py <case directory> [replicas=64] [rounds=10]
(PYTHONPATH must hold the package's ``python`` directory. The case is one
of ``gpu_ring_d100`` and ``gpu_online_d100``, which ``replay.sh`` writes when named.)

The case's chains are repeated `replicas` times into one batch. The round is
compiled once, then `rounds` rounds are timed one by one. Prints one JSON line:
device, lanes, compile seconds, and the rounds' seconds.
"""
import sys

sys.dont_write_bytecode = True

import importlib.util
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

DTYPES = {"Float64": jnp.float64, "Float32": jnp.float32, "Int64": jnp.int64, "Bool": jnp.bool_,
          "UInt64": jnp.uint64}


def value(entry):
    if "tuple" in entry:
        return tuple(value(v) for v in entry["tuple"])
    data = entry.get("values", entry.get("value"))
    convert = lambda v: {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}.get(v, v) if isinstance(v, str) else v
    data = [convert(v) for v in data] if isinstance(data, list) else convert(data)
    array = np.asarray(data, dtype=DTYPES[entry["dtype"]])
    return array.reshape(tuple(entry["shape"])) if "shape" in entry else array


def main(directory, replicas=64, rounds=10):
    directory = Path(directory)
    case = json.loads((directory / "case.json").read_text())
    spec = importlib.util.spec_from_file_location("warmuphmc_case", directory / "method.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    real = DTYPES[case.get("dtype", "Float64")]
    scales = jnp.asarray(case["scales"], dtype=real)

    def value_and_gradient(q, control):
        return -jnp.sum((q / scales) ** 2) / 2, -q / scales ** 2

    method = module.bind(value_and_gradient=value_and_gradient)
    states = [method.initialize(**{n: value(v) for n, v in chain.items()}) for chain in case["initial"]]
    batch = jax.tree.map(lambda *xs: jnp.concatenate([jnp.stack(xs)] * replicas), *states)
    lanes = len(states) * replicas
    # In `CHAIN_VERDICT_DEFAULTS`' order. A round reads none of them, so a tree
    # of before 0.1.92, whose verdict took the first three, is timed alike.
    thresholds = jnp.asarray([10.0, 0.1, 25.0, 4.0, 10.0, 1.0])
    step = jax.jit(method.round_quorum)
    carry = jax.jit(method.begin_quorum, static_argnums=1)(batch, lanes - 1, thresholds)
    start = time.perf_counter()
    carry = jax.block_until_ready(step(carry))
    compile_seconds = time.perf_counter() - start
    seconds = []
    for _ in range(rounds):
        start = time.perf_counter()
        carry = jax.block_until_ready(step(carry))
        seconds.append(time.perf_counter() - start)
    evaluations = np.asarray(jax.device_get(carry.states[0][method.QUANTITIES.index("evaluations")]))
    print(json.dumps({"case": directory.name, "tree": directory.parent.name, "device": str(jax.devices()[0]),
                      "lanes": lanes, "compile_and_first_round_seconds": round(compile_seconds, 3),
                      "round_seconds": [round(s, 4) for s in seconds],
                      "median_round_seconds": round(float(np.median(seconds)), 4),
                      "min_round_seconds": round(min(seconds), 4),
                      "evaluations_per_lane": int(evaluations.max()),
                      "evaluations_all_equal": bool((evaluations == evaluations.flat[0]).all())}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:]))
