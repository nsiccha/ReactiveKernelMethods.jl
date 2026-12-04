"""Run an emitted BRM centering method with BlackJAX on CUDA, without Julia."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import treebars as tb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rkm_blackjax import make_adaptive_nuts
from rkm_progress import SamplerProgress
from rkm_state import centering_state, quorum_thresholds, chain_report, value

# WarmupHMC's `_COMPLETION_SELECTION_WARNING`, verbatim.
SELECTION_WARNING = ("Chains were selected by runtime completion. "
                     "Runtime can depend on the sampled states; retaining faster chains can bias inference. "
                     "R-hat, ESS and divergence checks on retained draws cannot rule out this selection bias.")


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


def schedule_settings(args):
    """The quorum, its admission thresholds and the progress bound of a run."""
    quorum = args.schedule == "quorum"
    max_windows = args.max_windows if args.max_windows is not None else (16 if quorum else 8)
    if quorum:
        min_completed = args.min_completed if args.min_completed is not None else max(1, args.chains - 1)
        thresholds = quorum_thresholds(args.stuck_stepsize_ratio, args.max_admitted_divergent_fraction,
                                       args.max_admitted_log_mass_gap)
    else:
        # A fixed schedule keeps every chain, as before the quorum existed.
        min_completed = args.chains
        thresholds = quorum_thresholds(float("inf"), 1.0, float("inf"))
    sampling_rounds = -(-args.draws // args.window_length)
    # Every round is a centring window, terminal tuning or a sampling round; a
    # restart spends a window of the budget, so this bounds the rounds of a chain.
    rounds = (max_windows + 1) * (sampling_rounds + 1) if quorum else max_windows + 1 + sampling_rounds
    return max_windows, min_completed, thresholds, rounds


def sample(args, exported, factory, module, provenance, environment, progress):
    reporter = SamplerProgress()
    bindings = make_adaptive_nuts(factory, window_length=args.window_length,
                                 target_acceptance_rate=args.target_acceptance)
    method = module.bind(**reporter.bind(bindings))
    start = exported["start"]
    controls = np.full(len(exported["indices"]), args.initial_control)
    max_windows, min_completed, thresholds, rounds = schedule_settings(args)
    if not 1 <= min_completed <= args.chains:
        raise ValueError(f"--min-completed must lie in 1:{args.chains}")

    # Input validation belongs on the host. The generated writer changes the
    # key and invalidates the sampler cache before each independent chain.
    template = centering_state(method, key=jax.random.key(0), model_position=start,
                               control=controls, indices=exported["indices"],
                               schedule=args.schedule, max_windows=max_windows,
                               window_length=args.window_length, n_draws=args.draws)
    key_writer = method.WRITERS[method.QUANTITIES.index("key")]
    initialize_batch = jax.jit(jax.vmap(lambda key: key_writer(template, key)))
    run_quorum = jax.jit(method.run_quorum)
    quorum = jnp.asarray(min_completed)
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
                        executable = run_quorum.lower(state, quorum, thresholds).compile()
                    else:
                        tb.reuse_progress(compile_phase)
                compilation_seconds = time.monotonic() - started
                bound = args.chains * rounds * args.window_length
                with tb.with_prepared_progress(sampling):
                    with reporter.track(sampling, bound,
                                        description=f"Lane transitions (at most {bound})"):
                        sample_started = time.monotonic()
                        result = executable(state, quorum, thresholds)
                        jax.block_until_ready(result)
                    sampling_seconds = time.monotonic() - sample_started
                elapsed = time.monotonic() - started
        chains = chain_report(method, result)
        summary = np.asarray(value(method, result, "summary"))
        samples = np.asarray(value(method, result, "draws"))
        history = np.asarray(value(method, result, "control_history"))
        conditions = np.asarray(value(method, result, "condition_history"))
        final_controls = np.asarray(value(method, result, "control"))
        warmup_divergences = np.asarray(value(method, result, "warmup_divergences"))
        sampling_divergences = np.asarray(value(method, result, "sampling_divergences"))
        for i, chain in enumerate(chains):
            chain.update(chain_seed=chain_seeds[i], step_size=float(summary[i, 1]),
                         divergent_fraction=float(summary[i, 2]),
                         log_mass=None if np.isnan(summary[i, 3]) else float(summary[i, 3]),
                         log_mass_se=None if np.isnan(summary[i, 4]) else float(summary[i, 4]),
                         warmup_divergences=int(warmup_divergences[i]),
                         sampling_divergences=int(sampling_divergences[i]),
                         conditions=conditions[i, :chain["windows"]].tolist(),
                         final_control=final_controls[i].tolist())
        admitted = [i for i, chain in enumerate(chains) if chain["status"] == "admitted"]
        left_out = [i for i, chain in enumerate(chains) if chain["status"] != "admitted"]
        unfinished = any(chain["status"] == "unfinished" for chain in chains)
        assert np.isfinite(samples[admitted]).all()
        assert np.isfinite(history).all()
        # NumPy files: draws x chains x coordinates, coordinate axis contiguous.
        # The main file holds the admitted chains only; left-out chains are kept
        # apart with whatever draws they retained, never pooled with them.
        kept = samples[admitted].transpose(2, 0, 1).copy()
        # Left-out buffers are whole: each chain's `retained_draws` says how
        # many leading draws it retained.
        apart = samples[left_out].transpose(2, 0, 1).copy()
        with tb.with_progress(progress, description=f"Save seed {seed}"):
            kept.tofile(args.output / f"draws-{seed}.f64")
            apart.tofile(args.output / f"left-out-draws-{seed}.f64")
            np.save(args.output / f"controls-{seed}.npy", history)
        report = dict(seed=seed, chain_seeds=chain_seeds, seconds=elapsed, shape=list(kept.shape),
                      left_out_shape=list(apart.shape),
                      controls=history.tolist(), devices=[str(x) for x in jax.devices()],
                      provenance=provenance, environment=environment,
                      compilation_seconds=compilation_seconds, sampling_seconds=sampling_seconds,
                      progress="Treebars, one host callback per lane transition under vmap",
                      schedule=args.schedule, max_windows=max_windows, window_length=args.window_length,
                      min_completed=min_completed, thresholds=np.asarray(thresholds).tolist(),
                      target_acceptance=args.target_acceptance, initial_control=args.initial_control,
                      initialization="Shared exported model-frame point; independent per-chain random keys",
                      chains=chains, admitted_chains=[i + 1 for i in admitted],
                      left_out_chains=[i + 1 for i in left_out],
                      quorum_met=len(admitted) >= min_completed,
                      selection_warning=SELECTION_WARNING if unfinished and admitted else "",
                      warmup_divergences=warmup_divergences.tolist(),
                      sampling_divergences=sampling_divergences.tolist(),
                      limitation="Retained draws supply centering evidence; native reference initialization differs.")
        reports.append(report)
        (args.output / "runs.json").write_text(json.dumps(reports, indent=2))
        print("seed", seed, "seconds", elapsed, "statuses", [c["status"] for c in chains],
              "windows", [c["windows"] for c in chains], "restarts", [c["restarts"] for c in chains], flush=True)
        if report["selection_warning"]:
            print("warning:", SELECTION_WARNING, flush=True)
        if not report["quorum_met"]:
            print(f"seed {seed}: quorum not met, {len(admitted)} of {min_completed} chains admitted", flush=True)
    unmet = [report["seed"] for report in reports if not report["quorum_met"]]
    if unmet:
        # Every seed has run and been recorded; the run as a whole fails.
        raise RuntimeError(f"quorum not met for seeds {unmet}")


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
    parser.add_argument("--schedule", choices=["quorum", "fixed"], default="quorum",
                        help="quorum: each chain warms up until WarmupHMC's convergence test passes, "
                             "and the run stops at --min-completed admitted chains; fixed: exactly "
                             "--max-windows centring windows on every chain, every chain kept")
    parser.add_argument("--max-windows", type=int, default=None,
                        help="quorum: the centring-window budget per chain (default 16); "
                             "fixed: the number of windows (default 8; 0 is the uncentered comparison "
                             "with --initial-control 0)")
    parser.add_argument("--min-completed", type=int, default=None,
                        help="admitted chains the quorum waits for (default: chains - 1)")
    parser.add_argument("--stuck-stepsize-ratio", type=float, default=10.0)
    parser.add_argument("--max-admitted-divergent-fraction", type=float, default=0.1)
    parser.add_argument("--max-admitted-log-mass-gap", type=float, default=25.0)
    parser.add_argument("--window-length", type=int, default=100)
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--target-acceptance", type=float, default=0.8)
    parser.add_argument("--initial-control", type=float, default=0.0)
    parser.add_argument("--check-only", action="store_true",
                        help="verify the native map/inverse/Jacobian/density/gradient checkpoint and exit")
    run(parser.parse_args())
