"""Time a BlackJAX-compatible, fixed-tuning NUTS transition on the exported panel."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from time import perf_counter, process_time
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "python"))
from rkm_bundle import load_module
from rkm_storage import file_digest


def load_panel(panel):
    directory = ROOT / "generated" / "panel"
    metadata = json.loads((directory / "export.json").read_text())
    check = metadata["check"]
    model = load_module(directory / "model.py")
    maps = load_module(directory / "centering.py")
    data = model.prepare_data(**metadata["inputs"])
    point, control = jnp.asarray(check["point"]), jnp.asarray(check["control"])

    def density(q, control):
        model_q, log_jacobian = maps.map(q, control)
        return model.log_density(model_q, **data) + log_jacobian

    value, gradient = jax.jit(jax.value_and_grad(density))(point, control)
    np.testing.assert_allclose(value, check["value"], rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(gradient, check["gradient"], rtol=1e-8, atol=1e-8)
    timing_control = jnp.full_like(control, panel["centering"])
    def logdensity(q):
        return density(q, timing_control)

    start = jnp.array(panel["start"], dtype=jnp.float64)
    np.testing.assert_allclose(jax.jit(logdensity)(start), panel["start_value"], rtol=1e-10)
    return start, logdensity, dict(
        export_sha256=file_digest(directory / "export.json"),
        value_error=abs(float(value) - check["value"]),
        gradient_error=float(np.max(np.abs(np.asarray(gradient) - check["gradient"]))))


def prepare_step(factory, settings, point, logdensity):
    panel = settings["panel"]
    # The harness's metric is the identity: as a vector, or with `--metric dense` as a matrix.
    mass = jnp.eye(point.size) if settings.get("metric") == "dense" else jnp.ones_like(point)
    sampler = factory(logdensity, panel["step_size"], mass, max_num_doublings=settings["max_depth"])
    initial = jax.block_until_ready(jax.jit(sampler.init)(point))
    key = jax.random.key(0)
    started = perf_counter()
    lowered = jax.jit(sampler.step).lower(key, initial)
    lowered_at = perf_counter()
    step = lowered.compile()
    compiled_at = perf_counter()
    jax.block_until_ready(step(key, initial))
    first_call_seconds = perf_counter() - compiled_at
    timing = dict(trace_and_lower_seconds=lowered_at-started, compile_seconds=compiled_at-lowered_at,
                  first_call_seconds=first_call_seconds)
    return step, initial, timing


def measure_batch(step, initial, settings, seed):
    panel = settings["panel"]
    keys = jax.random.split(jax.random.key(seed), settings["burn_in"] + panel["transitions"])
    # Materialize individual keys before the timer so host key slicing and dispatch
    # for RNG setup have the same timing boundary for the reference and candidate.
    keys = jax.block_until_ready(list(keys))
    state = initial
    for key in keys[:settings["burn_in"]]:
        state, info = step(key, state)
    jax.block_until_ready(state)
    start_position = np.asarray(state.position)
    infos = []
    started_cpu = process_time()
    started_batch = perf_counter()
    for key in keys[settings["burn_in"]:]:
        state, info = step(key, state)
        infos.append(info)
    jax.block_until_ready((state, infos))
    elapsed = perf_counter() - started_batch
    cpu_seconds = process_time() - started_cpu
    position = np.asarray(state.position)
    if not np.isfinite(position).all() or np.array_equal(start_position, position):
        raise RuntimeError(f"invalid or stationary timed batch for seed {seed}")
    steps = sum(int(info.num_integration_steps) for info in infos)
    if steps <= 0:
        raise RuntimeError(f"zero integration steps for seed {seed}")
    return dict(seed=seed, seconds=elapsed, process_cpu_seconds=cpu_seconds, steps=steps,
                transitions=len(infos), divergences=sum(bool(info.is_divergent) for info in infos))


def benchmark_factories(factories, settings):
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    point, logdensity, checkpoint = load_panel(settings["panel"])
    runs = [prepare_step(factory, settings, point, logdensity) for factory in factories]
    samples = [[] for _ in runs]
    starting_load = os.getloadavg()
    for i in range(settings["repeats"]):
        seed = settings["first_seed"] + i
        for j in range(len(runs)):
            arm = (i + j) % len(runs)
            step, initial, _ = runs[arm]
            samples[arm].append(measure_batch(step, initial, settings, seed))
    environment = dict(python=platform.python_version(), device=str(point.device),
                       device_kind=point.device.device_kind, precision=str(point.dtype),
                       cpu_affinity=sorted(os.sched_getaffinity(0)),
                       load_at_start=starting_load, load_at_end=os.getloadavg(),
                       gpu_slot_shared=os.environ.get("KB_COMPUTE_GPU_SHARED"),
                       versions={p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "blackjax")})
    return [dict(settings=settings, checkpoint=checkpoint, **timing, samples=rows, environment=environment)
            for (_, _, timing), rows in zip(runs, samples)]


def benchmark(factory, settings):
    return benchmark_factories([factory], settings)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--factory", default="blackjax:nuts", metavar="MODULE:CALLABLE",
                        help="Factory with the blackjax.nuts init/step interface")
    parser.add_argument("--pair", nargs=2, metavar=("MODULE:CALLABLE", "OUTPUT"),
                        help="alternate the two factories by seed in one process")
    parser.add_argument("--metric", choices=("diagonal", "dense"), default="diagonal",
                        help="pass the identity metric as a vector (default) or as a matrix")
    args = parser.parse_args()
    arms = [(args.factory, args.output)]
    if args.pair:
        arms.append((args.pair[0], Path(args.pair[1])))
    factories = []
    for spec, _ in arms:
        module, name = spec.split(":")
        factories.append(getattr(importlib.import_module(module), name))
    with Path(__file__).with_name("settings.toml").open("rb") as f:
        results = benchmark_factories(factories, tomllib.load(f) | dict(metric=args.metric))
    for (spec, output), result in zip(arms, results):
        result["factory"] = spec
        if args.pair:
            result["rotating_factory_order"] = [arm[0] for arm in arms]
        output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
