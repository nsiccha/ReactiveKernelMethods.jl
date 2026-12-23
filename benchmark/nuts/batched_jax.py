"""Time one batched NUTS transition of BlackJAX-compatible factories on a cheap Gaussian.

Every arm gets the same keys, start and tuning, so arms that agree bit for bit do the
same work in every call. Step size and inverse mass are arguments of the compiled
function, as they are for a sampler whose tuning was adapted. With several factories
the timed calls alternate between them; use one factory per fresh process for the
cold trace, compile and first-call times.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from time import perf_counter, process_time

STARTED = perf_counter()

import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

import jax
import jax.numpy as jnp
import numpy as np


def logdensity(q):
    return -0.5 * jnp.sum(q * q)


def inverse_mass(metric, dimension):
    if metric == "diagonal":
        return jnp.ones(dimension)
    return jnp.eye(dimension) + 0.08 * (jnp.eye(dimension, k=1) + jnp.eye(dimension, k=-1))


def prepare(factory, args, keys, positions, mass):
    def init(position):
        return factory(logdensity, args.step_size, mass, max_num_doublings=args.max_depth).init(position)

    def step(key, state, step_size, mass):
        return factory(logdensity, step_size, mass, max_num_doublings=args.max_depth).step(key, state)

    states = jax.block_until_ready(jax.jit(jax.vmap(init))(positions))
    batched = jax.vmap(step, in_axes=(0, 0, None, None))
    step_size = jnp.asarray(args.step_size)
    started = perf_counter()
    lowered = jax.jit(batched).lower(keys, states, step_size, mass)
    lowered_at = perf_counter()
    compiled = lowered.compile()
    compiled_at = perf_counter()
    jax.block_until_ready(compiled(keys, states, step_size, mass))
    first = perf_counter() - compiled_at
    timing = dict(trace_and_lower_seconds=lowered_at - started, compile_seconds=compiled_at - lowered_at,
                  first_call_seconds=first)
    return (lambda key, state: compiled(key, state, step_size, mass)), states, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--factory", action="append", required=True, metavar="MODULE:CALLABLE")
    parser.add_argument("--metric", choices=("diagonal", "dense"), default="diagonal")
    parser.add_argument("--dimension", type=int, default=100)
    parser.add_argument("--chains", type=int, default=512)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--step-size", type=float, default=0.01)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--calls", type=int, default=20, help="timed calls per arm in a round")
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    factories = []
    for spec in args.factory:
        module, name = spec.split(":")
        factories.append(getattr(importlib.import_module(module), name))
    import_seconds = perf_counter() - STARTED
    mass = inverse_mass(args.metric, args.dimension)
    root = jax.random.key(args.seed)
    positions = jax.random.normal(jax.random.fold_in(root, 0), (args.chains, args.dimension))
    calls = args.rounds * args.calls
    keys = jax.random.split(jax.random.fold_in(root, 1), (calls + 1, args.chains))
    keys = jax.block_until_ready([keys[i] for i in range(calls + 1)])
    starting_load = os.getloadavg()
    arms = [prepare(factory, args, keys[0], positions, mass) for factory in factories]
    states = [states for _, states, _ in arms]
    rows = [[] for _ in arms]
    for i in range(calls):
        key = keys[i + 1]
        for j in range(len(arms)):
            arm = (i + j) % len(arms)
            started_cpu, started = process_time(), perf_counter()
            states[arm], info = jax.block_until_ready(arms[arm][0](key, states[arm]))
            seconds, cpu = perf_counter() - started, process_time() - started_cpu
            steps = np.asarray(info.num_integration_steps)
            rows[arm].append(dict(round=i // args.calls, call=i, seconds=seconds, process_cpu_seconds=cpu,
                                  steps=int(steps.sum()), longest=int(steps.max()),
                                  divergences=int(np.asarray(info.is_divergent).sum())))
    final = [np.asarray(state.position) for state in states]
    if not all(np.isfinite(position).all() for position in final):
        raise RuntimeError("nonfinite final position")
    device = positions.device
    environment = dict(python=platform.python_version(), device=str(device), device_kind=device.device_kind,
                       precision=str(positions.dtype), cpu_affinity=len(os.sched_getaffinity(0)),
                       pjrt_nproc=os.environ.get("PJRT_NPROC"), xla_flags=os.environ.get("XLA_FLAGS"),
                       load_at_start=starting_load, load_at_end=os.getloadavg(),
                       gpu_slot_shared=os.environ.get("KB_COMPUTE_GPU_SHARED"),
                       versions={p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "blackjax")})
    receipt = dict(settings=vars(args) | dict(output=str(args.output)), environment=environment,
                   import_seconds=import_seconds,
                   arms=[dict(factory=spec, **timing, calls=samples,
                              largest_difference_from_first_arm=float(np.max(np.abs(position - final[0]))))
                         for spec, (_, _, timing), samples, position in zip(args.factory, arms, rows, final)])
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
