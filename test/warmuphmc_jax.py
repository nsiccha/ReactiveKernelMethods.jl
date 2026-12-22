"""The emitted WarmupHMC warm-up against its native Julia run, draw for draw.

Usage: python test/warmuphmc_jax.py <directory written by test/warmuphmc_emit.jl>

Both runs replay the same variates, so the JAX quorum must end in the native
chains' states: windows, budgets, step sizes, metric, halo, draws and verdicts.
Integers, flags and the number of rounds agree exactly; floating-point values to
a scaled deviation of 1e-7 (the two compilers round differently).
Put RKM's ``python`` directory on PYTHONPATH.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib.util
import json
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


def main(directory):
    directory = Path(directory)
    case = json.loads((directory / "case.json").read_text())
    spec = importlib.util.spec_from_file_location("warmuphmc_case", directory / "method.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if case.get("model", "gaussian") == "one_cell":
        y, sigma = case["y"], case["sigma"]

        # The native target's own formulas (test/warmuphmc_targets.jl), so both
        # sides round alike; automatic differentiation would round differently.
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
    elif case.get("model") == "cells":
        # Any number of partially centred cells (test/centering_emit.jl): the
        # sampler holds (v, mu, s) and the model frame is standard normal.
        def value_and_gradient(q, control):
            n = control.shape[0]
            mu, s = q[n:2 * n], q[2 * n:]
            a = jnp.exp(-control * s)
            z = (q[:n] - control * mu) * a
            value = -(jnp.sum(z * z) + jnp.sum(mu * mu) + jnp.sum(s * s)) / 2 - jnp.sum(control * s)
            return value, jnp.concatenate([-z * a, -mu + control * z * a, -s + control * z * z - control])
    else:
        scales = jnp.asarray(case["scales"])

        def value_and_gradient(q, control):
            return -jnp.sum((q / scales) ** 2) / 2, -q / scales ** 2

    method = module.bind(value_and_gradient=value_and_gradient)
    states = [method.initialize(**{n: value(v) for n, v in chain.items()}) for chain in case["initial"]]
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    thresholds = jnp.asarray([10.0, 0.1, 25.0])
    # As run_fits: each round's streamed density prefixes are indexed on the
    # host, and the current epochs' endpoints are published before judging.
    index = PrefixIndex(case["chains"])
    write_prefix = jax.vmap(method.WRITERS[method.QUANTITIES.index("mass_prefix")])
    write_count = jax.vmap(method.WRITERS[method.QUANTITIES.index("mass_prefix_count")])
    def judge(carry, endpoints, counts):
        states = write_count(write_prefix(carry.states, endpoints), counts)
        return method.judge_quorum(carry._replace(states=states))
    run, judge = jax.jit(method.round_quorum), jax.jit(judge)
    carry = jax.jit(method.begin_quorum, static_argnums=1)(batch, case["min_completed"], thresholds)
    rounds = 0
    while not bool(carry.finished) and rounds < case["rounds"]:
        carry = run(carry)
        host = jax.device_get(carry.states)
        block = trace_block(module, host)
        if np.any(block["count"]):
            index.append(block)
        counts = np.asarray(value_of(module, host, "draw_index"))
        endpoints = index.endpoints(np.asarray(value_of(module, host, "restarts")), counts, np.float64)
        carry = judge(carry, jnp.asarray(endpoints), jnp.asarray(counts))
        rounds += 1
    if rounds != case["rounds"]:
        raise AssertionError(f"{rounds} rounds against the native run's {case['rounds']}")
    final = carry.states
    checked, worst, failures = 0, {}, []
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
                    # Julia and XLA round differently (contraction, reduction order),
                    # and a chain amplifies it; every discrete value must agree exactly.
                    ok = error <= 1e-7 and np.array_equal(np.isfinite(g), np.isfinite(w))
                else:
                    ok = np.array_equal(g, w)
                if not ok:
                    failures.append((chain + 1, name))
                checked += 1
    largest = sorted(worst.items(), key=lambda kv: -kv[1])[:8]
    print("largest scaled deviations:", ", ".join(f"{n} {e:.1e}" for n, e in largest))
    if failures:
        by_chain = {c: sum(1 for f in failures if f[0] == c) for c in sorted({f[0] for f in failures})}
        raise AssertionError(f"{len(failures)} of {checked} carried values differ (by chain {by_chain}): "
                             f"{failures[:20]}")
    print(f"{checked} carried values of {len(case['final'])} chains agree with the native run")


if __name__ == "__main__":
    main(sys.argv[1])
