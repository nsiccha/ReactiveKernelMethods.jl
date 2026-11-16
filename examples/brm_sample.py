"""Run an emitted BRM centering method with BlackJAX on CUDA, without Julia."""
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import treebars as tb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_blackjax import make_adaptive_nuts
from rkm_progress import SamplerProgress
from rkm_state import centering_state, value


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_export(args, phases):
    assert jax.default_backend() == "gpu", jax.devices()
    args.output.mkdir(parents=True, exist_ok=False)
    with tb.with_prepared_progress(phases["load"]):
        exported = json.loads((args.model / "export.json").read_text())
        density = load("brm_density", args.model / "model.py")
        maps = load("brm_centering", args.model / "centering.py")
        module = load("brm_method", args.model / "method.py")
        prepared = density.prepare_data(**exported["inputs"])

    def factory(control):
        def logdensity(position):
            model_position, jacobian = maps.map(position, control)
            return density.log_density(model_position, **prepared) + jacobian
        return logdensity

    check = exported["check"]
    with tb.with_prepared_progress(phases["check"]):
        point, control = jnp.array(check["point"]), jnp.array(check["control"])
        model_point, log_jacobian = jax.jit(maps.map)(point, control)
        round_trip = jax.jit(maps.inverse)(model_point, control)
        np.testing.assert_allclose(model_point, check["model_point"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(round_trip, point, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(log_jacobian, check["log_jacobian"], rtol=1e-10, atol=1e-10)
        actual_value, actual_gradient = jax.jit(jax.value_and_grad(factory(control)))(point)
        np.testing.assert_allclose(actual_value, check["value"], rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(actual_gradient, check["gradient"], rtol=1e-8, atol=1e-8)
    print("Native map, inverse, Jacobian, density and gradient agreement passed", flush=True)
    provenance = {name: hashlib.sha256((args.model / name).read_bytes()).hexdigest()
                  for name in ("model.py", "centering.py", "method.py", "export.json")}
    if (args.model / "reference.json").is_file():
        provenance["reference.json"] = hashlib.sha256((args.model / "reference.json").read_bytes()).hexdigest()
    for name, path in (("driver.py", Path(__file__)),
                       ("rkm_blackjax.py", Path(sys.modules["rkm_blackjax"].__file__)),
                       ("rkm_state.py", Path(sys.modules["rkm_state"].__file__)),
                       ("rkm_progress.py", Path(sys.modules["rkm_progress"].__file__)),
                       ("treebars.py", Path(tb.__file__))):
        provenance[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    environment = {name: importlib.metadata.version(name) for name in ("jax", "jaxlib", "blackjax")}
    environment["treebars"] = tb.__version__
    (args.output / "agreement.json").write_text(json.dumps(
        dict(value=float(actual_value),
             map_max_error=float(np.max(np.abs(np.asarray(model_point) - np.asarray(check["model_point"])))),
             inverse_max_error=float(np.max(np.abs(np.asarray(round_trip) - np.asarray(point)))),
             jacobian_error=float(abs(log_jacobian - check["log_jacobian"])),
             gradient_max_error=float(np.max(np.abs(
            np.asarray(actual_gradient) - np.asarray(check["gradient"])))),
             devices=[str(x) for x in jax.devices()], provenance=provenance,
             environment=environment), indent=2))
    if args.check_only:
        return
    with tb.with_prepared_progress(phases["sample"]):
        sample(args, exported, factory, module, provenance, environment, phases["sample"])


def sample(args, exported, factory, module, provenance, environment, progress):
    reporter = SamplerProgress()
    bindings = make_adaptive_nuts(factory, window_length=args.window_length,
                                 target_acceptance_rate=args.target_acceptance)
    method = module.bind(**reporter.bind(bindings))
    start = exported["start"]
    controls = np.full(len(exported["indices"]), args.initial_control)

    # Input validation belongs on the host. The generated writer changes the
    # key and invalidates the sampler cache before each independent chain.
    template = centering_state(method, key=jax.random.key(0), model_position=start,
                               control=controls, indices=exported["indices"],
                               n_windows=args.windows, window_length=args.window_length,
                               n_draws=args.draws)
    key_writer = method.WRITERS[method.QUANTITIES.index("key")]
    initialize_batch = jax.jit(jax.vmap(lambda key: key_writer(template, key)))
    run_batch = jax.jit(jax.vmap(method.run))
    reports = []
    executable = None
    for seed in args.seeds:
        chain_seeds = [1000 * seed + i for i in range(1, args.chains + 1)]
        keys = jnp.stack([jax.random.key(key) for key in chain_seeds])
        with tb.with_progress(progress, description=f"Seed {seed}") as seed_progress:
            with tb.with_prepared_phases(seed_progress,
                    ["Initialize chains", "Compile", "Warm-up and sampling"]) as (init, compile_phase, sampling):
                with tb.with_prepared_progress(init):
                    state = initialize_batch(keys)
                    jax.block_until_ready(state)
                started = time.monotonic()
                with tb.with_prepared_progress(compile_phase):
                    if executable is None:
                        executable = run_batch.lower(state).compile()
                    else:
                        tb.reuse_progress(compile_phase)
                compilation_seconds = time.monotonic() - started
                transitions = args.chains * ((args.windows + 1) * args.window_length + args.draws)
                with tb.with_prepared_progress(sampling):
                    with reporter.track(sampling, transitions):
                        sample_started = time.monotonic()
                        result = executable(state)
                        jax.block_until_ready(result)
                    sampling_seconds = time.monotonic() - sample_started
                elapsed = time.monotonic() - started
        samples = np.asarray(value(method, result, "draws"))
        history = np.asarray(value(method, result, "control_history"))
        warmup_divergences = np.asarray(value(method, result, "warmup_divergences"))
        sampling_divergences = np.asarray(value(method, result, "sampling_divergences"))
        assert np.isfinite(samples).all()
        assert np.isfinite(history).all()
        # NumPy file: draws x chains x coordinates, coordinate axis contiguous.
        samples = samples.transpose(2, 0, 1).copy()
        with tb.with_progress(progress, description=f"Save seed {seed}"):
            samples.tofile(args.output / f"draws-{seed}.f64")
            np.save(args.output / f"controls-{seed}.npy", history)
        report = dict(seed=seed, chain_seeds=chain_seeds, seconds=elapsed, shape=list(samples.shape),
                      controls=history.tolist(), devices=[str(x) for x in jax.devices()],
                      provenance=provenance, environment=environment,
                      compilation_seconds=compilation_seconds, sampling_seconds=sampling_seconds,
                      progress="Treebars, one host callback per chain transition",
                      windows=args.windows, window_length=args.window_length,
                      target_acceptance=args.target_acceptance, initial_control=args.initial_control,
                      initialization="Shared exported model-frame point; independent per-chain random keys",
                      completion="All requested chains retained after fixed warm-up windows",
                      warmup_divergences=warmup_divergences.tolist(),
                      sampling_divergences=sampling_divergences.tolist(),
                      warmup_transitions_per_chain=(args.windows + 1) * args.window_length,
                      sampling_transitions_per_chain=args.draws,
                      limitation="Retained draws supply centering evidence; native reference initialization and completion differ.")
        reports.append(report)
        (args.output / "runs.json").write_text(json.dumps(reports, indent=2))
        final_control = np.asarray(value(method, result, "control"))
        print("seed", seed, "seconds", elapsed, "final control mean", final_control.mean(), flush=True)


def run(args):
    with tb.with_progress("state", description="BRM centering on CUDA",
                          snapshot=os.environ.get("KB_PROGRESS_FILE")) as root:
        with tb.with_prepared_phases(root, {
                "load": "Load emitted model", "check": "Check native map, Jacobian, density and gradient",
                "sample": "Run seeds"}) as phases:
            run_export(args, phases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[51, 52])
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--windows", type=int, default=8,
                        help="online centering windows before terminal tuning; the exact panel "
                             "met its mixing criterion with 8 and failed one seed with 4")
    parser.add_argument("--window-length", type=int, default=100)
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--target-acceptance", type=float, default=0.8)
    parser.add_argument("--initial-control", type=float, default=0.0)
    parser.add_argument("--check-only", action="store_true",
                        help="verify the native map/inverse/Jacobian/density/gradient checkpoint and exit")
    run(parser.parse_args())
