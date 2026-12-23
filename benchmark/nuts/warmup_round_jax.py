"""Time to a first warm-up round in JAX, stage by stage. Run each arm in a fresh process.

``--arm rkm --modules DIR`` loads ``DIR/warmup.py`` (benchmark/nuts/emit_jax.jl), builds
the chains' states from ``DIR/warmup_spec.json`` and times lowering, compiling and running
``round_quorum``: one round of ``segment_evaluations`` gradient evaluations of every chain.
``--arm blackjax`` does the same for ``blackjax.window_adaptation(blackjax.nuts, ...).run``
over ``--transitions`` transitions of every chain: its adaptive warm-up as one compiled
call. The two arms do different amounts of work in a call; only the times to trace and to
compile are comparable. Each arm is called twice on the same input.
"""
import sys

sys.dont_write_bytecode = True
from time import perf_counter, process_time

STARTED = perf_counter()

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def logdensity(q):
    return -0.5 * jnp.sum(q * q)


def rkm(args, positions):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from rkm_state import quorum_thresholds
    from rkm_warmuphmc import warmuphmc_state

    spec = importlib.util.spec_from_file_location("warmup_module", args.modules / "warmup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    imported = perf_counter()
    method = module.bind(value_and_gradient=lambda q, control: (logdensity(q), -q))
    state_spec = json.loads((args.modules / "warmup_spec.json").read_text())
    states = [warmuphmc_state(method, state_spec, key=jax.random.key(args.seed + c), position=positions[c],
                              inverse_mass=np.ones(args.dimension), dtype=jnp.float64)
              for c in range(args.chains)]
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    # The entry carries the target's value and gradient at the start (as rkm_lanes' refill writes them).
    if "logdensity" in method.QUANTITIES and "gradient" in method.QUANTITIES:
        for name, value in (("logdensity", jax.vmap(logdensity)(positions)), ("gradient", -positions)):
            batch = jax.vmap(method.WRITERS[method.QUANTITIES.index(name)])(batch, value)
    # The judge's thresholds are the package's defaults, however many the emitted judge reads.
    carry = jax.jit(method.begin_quorum, static_argnums=1)(batch, args.chains - 1, quorum_thresholds())
    carry = jax.block_until_ready(carry)
    index = method.QUANTITIES.index("evaluations") if "evaluations" in method.QUANTITIES else None
    work = lambda c: int(np.asarray(c.states[0][index]).sum()) if index is not None else None
    return imported, method.round_quorum, (carry,), work


def blackjax_arm(args, positions):
    import blackjax

    imported = perf_counter()

    def run(key, position):
        warmup = blackjax.window_adaptation(blackjax.nuts, logdensity, max_num_doublings=args.max_depth)
        (state, parameters), info = warmup.run(key, position, num_steps=args.transitions)
        return state, parameters["step_size"], jnp.sum(info.info.num_integration_steps)

    keys = jax.random.split(jax.random.key(args.seed), args.chains)
    return imported, jax.vmap(run), (keys, positions), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("rkm", "blackjax"), required=True)
    parser.add_argument("--modules", type=Path)
    parser.add_argument("--dimension", type=int, default=100)
    parser.add_argument("--chains", type=int, default=512)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--transitions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    positions = jax.block_until_ready(jax.random.normal(jax.random.key(args.seed + 1), (args.chains, args.dimension)))
    prepared = perf_counter()
    imported, function, inputs, work = (rkm if args.arm == "rkm" else blackjax_arm)(args, positions)
    ready = perf_counter()
    lowered = jax.jit(function).lower(*inputs)
    lowered_at = perf_counter()
    compiled = lowered.compile()
    compiled_at = perf_counter()
    cpu = process_time()
    out = jax.block_until_ready(compiled(*inputs))
    first_at, first_cpu = perf_counter(), process_time() - cpu
    # The second call repeats the first on the same input, so the two differ by what only a first
    # call pays. (A round on its own result does nothing: that result waits for its judgment.)
    cpu = process_time()
    out2 = jax.block_until_ready(compiled(*inputs))
    second = dict(seconds=perf_counter() - first_at, process_cpu_seconds=process_time() - cpu)
    if work:
        second["evaluations_after"] = work(out2)
    device = positions.device
    receipt = dict(arm=args.arm, settings={k: str(v) for k, v in vars(args).items()},
                   import_seconds=prepared - STARTED, module_and_state_seconds=ready - prepared,
                   trace_and_lower_seconds=lowered_at - ready, compile_seconds=compiled_at - lowered_at,
                   first_call_seconds=first_at - compiled_at, first_call_process_cpu_seconds=first_cpu,
                   second_call=second,
                   evaluations_after_first=work(out) if work else int(np.asarray(out[2]).sum()),
                   environment=dict(device=str(device), device_kind=device.device_kind,
                                    pjrt_nproc=os.environ.get("PJRT_NPROC"), xla_flags=os.environ.get("XLA_FLAGS"),
                                    load=os.getloadavg(), gpu_slot_shared=os.environ.get("KB_COMPUTE_GPU_SHARED"),
                                    versions={p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "blackjax")}))
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("environment", "settings")}))


if __name__ == "__main__":
    main()
