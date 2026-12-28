"""Time the emitted warm-up's round on the accelerator.

Usage: python gpu_time.py <case directory> [replicas=64] [rounds=10]
(PYTHONPATH must hold the package's ``python`` directory. The case is one
of ``gpu_ring_d100`` and ``gpu_online_d100``, which ``replay.sh`` writes when named.)

The case's chains are repeated `replicas` times into one batch. The round is
compiled once and run once, then `rounds` rounds are timed one by one.
The quorum judges every round outside the timer. Every lane must advance.
Prints one JSON line with the device, lanes, compilation and round times.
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
from rkm_state import quorum_thresholds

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
    if replicas < 1 or rounds < 1:
        raise ValueError("replicas and rounds must be positive")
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
    step, judge = jax.jit(method.round_quorum), jax.jit(method.judge_quorum)
    carry = jax.jit(method.begin_quorum, static_argnums=1)(batch, lanes - 1, quorum_thresholds())
    carry = jax.block_until_ready(carry)
    index = method.QUANTITIES.index("evaluations")
    evaluations = np.asarray(jax.device_get(carry.states[0][index]))
    start = time.perf_counter()
    compiled = step.lower(carry).compile()
    compile_seconds = time.perf_counter() - start
    seconds = []
    for number in range(1, rounds + 2):
        if bool(carry.finished):
            raise RuntimeError(f"quorum finished after {number - 1} rounds, before all requested rounds ran")
        start = time.perf_counter()
        carry = jax.block_until_ready(compiled(carry))
        seconds.append(time.perf_counter() - start)
        if int(carry.rounds) != number:
            raise RuntimeError(f"round {number} did not advance the quorum")
        previous, evaluations = evaluations, np.asarray(jax.device_get(carry.states[0][index]))
        if np.any(evaluations <= previous):
            raise RuntimeError(f"round {number} completed no new evaluations in at least one lane")
        # A pending round must be judged before the next round can run.
        carry = jax.block_until_ready(judge(carry))
    first = seconds.pop(0)
    print(json.dumps({"case": directory.name, "tree": directory.parent.name, "device": str(jax.devices()[0]),
                      "lanes": lanes, "rounds": int(carry.rounds), "timed_rounds": len(seconds),
                      "compile_seconds": round(compile_seconds, 3), "first_round_seconds": round(first, 4),
                      "compile_and_first_round_seconds": round(compile_seconds + first, 3),
                      "round_seconds": [round(s, 4) for s in seconds],
                      "median_round_seconds": round(float(np.median(seconds)), 4),
                      "min_round_seconds": round(min(seconds), 4),
                      "evaluations_per_lane": int(evaluations.max()),
                      "evaluations_all_equal": bool((evaluations == evaluations.flat[0]).all())}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:]))
