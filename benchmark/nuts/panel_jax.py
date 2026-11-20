"""Time a BlackJAX-compatible, fixed-tuning NUTS transition on the exported panel."""
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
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


def benchmark(factory, settings):
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    panel = settings["panel"]
    point, logdensity, checkpoint = load_panel(panel)
    sampler = factory(logdensity, panel["step_size"], jnp.ones_like(point),
                      max_num_doublings=settings["max_depth"])
    initial = jax.block_until_ready(jax.jit(sampler.init)(point))
    key = jax.random.key(0)
    started = perf_counter()
    lowered = jax.jit(sampler.step).lower(key, initial)
    lowered_at = perf_counter()
    step = lowered.compile()
    compiled_at = perf_counter()
    jax.block_until_ready(step(key, initial))
    first_call_seconds = perf_counter() - compiled_at
    starting_load = os.getloadavg()

    samples = []
    for i in range(settings["repeats"]):
        seed = settings["first_seed"] + i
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
        started_batch = perf_counter()
        for key in keys[settings["burn_in"]:]:
            state, info = step(key, state)
            infos.append(info)
        jax.block_until_ready((state, infos))
        elapsed = perf_counter() - started_batch
        position = np.asarray(state.position)
        if not np.isfinite(position).all() or np.array_equal(start_position, position):
            raise RuntimeError(f"invalid or stationary timed batch for seed {seed}")
        steps = sum(int(info.num_integration_steps) for info in infos)
        if steps <= 0:
            raise RuntimeError(f"zero integration steps for seed {seed}")
        samples.append(dict(seed=seed, seconds=elapsed, steps=steps,
                            transitions=len(infos), divergences=sum(bool(info.is_divergent) for info in infos)))
    return dict(settings=settings, checkpoint=checkpoint, trace_and_lower_seconds=lowered_at-started,
                compile_seconds=compiled_at-lowered_at, first_call_seconds=first_call_seconds, samples=samples,
                environment=dict(python=platform.python_version(), device=str(point.device),
                                 device_kind=point.device.device_kind, precision=str(point.dtype),
                                 cpu_affinity=sorted(os.sched_getaffinity(0)),
                                 load_at_start=starting_load, load_at_end=os.getloadavg(),
                                 gpu_slot_shared=os.environ.get("KB_COMPUTE_GPU_SHARED"),
                                 versions={p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "blackjax")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--factory", default="blackjax:nuts", metavar="MODULE:CALLABLE",
                        help="Factory with the blackjax.nuts init/step interface")
    args = parser.parse_args()
    module, name = args.factory.split(":")
    factory = getattr(importlib.import_module(module), name)
    with Path(__file__).with_name("settings.toml").open("rb") as f:
        result = benchmark(factory, tomllib.load(f))
    result["factory"] = args.factory
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
