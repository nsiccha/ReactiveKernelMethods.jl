"""Time to a first warm-up round in JAX, stage by stage. Run each arm in a fresh process.

``--arm rkm --modules DIR`` loads ``DIR/warmup.py`` (benchmark/nuts/emit_jax.jl), builds
the chains' states from ``DIR/warmup_spec.json`` and times lowering, compiling and running
``round_quorum``: one round of ``segment_evaluations`` gradient evaluations of every chain,
as the module's own operations run it.
``--arm rkm-lanes`` times the round as a fit pays for it. It loads ``DIR/warmup_checkify.py``,
the same method written with ``runtime_checks = :checkify``, and maps and compiles the
chain's ``run`` as ``python/rkm_lanes.py`` does for ``run_fits``: with the module's own map
over chains and one count of evaluations for the batch. Its call does the round's work
without the quorum's bookkeeping, which a fit driver runs as programs of its own.
``--module FILE`` names another module of ``DIR`` for either arm.
``--arm blackjax`` does the same for ``blackjax.window_adaptation(blackjax.nuts, ...).run``
over ``--transitions`` transitions of every chain: its adaptive warm-up as one compiled
call. BlackJAX's arm does a different amount of work in a call than the two others; only
the times to trace and to compile are comparable with it. Each arm is called twice on the
same input.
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


# The package's Python runtime (python/), for the arms that run an emitted module.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def logdensity(q):
    return -0.5 * jnp.sum(q * q)


def emitted(args, positions, file):
    """The module's bound method, the map and the compilation of its mode, and the chains' states."""
    from rkm_checks import Checks
    from rkm_warmuphmc import warmuphmc_state

    spec = importlib.util.spec_from_file_location("warmup_module", args.modules / (args.module or file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    imported = perf_counter()
    method = module.bind(value_and_gradient=lambda q, control: (logdensity(q), -q))
    checks = Checks.of(method)
    state_spec = json.loads((args.modules / "warmup_spec.json").read_text())
    states = [warmuphmc_state(method, state_spec, key=jax.random.key(args.seed + c), position=positions[c],
                              inverse_mass=np.ones(args.dimension), dtype=jnp.float64)
              for c in range(args.chains)]
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    # The entry carries the target's value and gradient at the start (as rkm_lanes' refill writes them).
    if "logdensity" in method.QUANTITIES and "gradient" in method.QUANTITIES:
        for name, value in (("logdensity", jax.vmap(logdensity)(positions)), ("gradient", -positions)):
            batch = checks.lanes(method.WRITERS[method.QUANTITIES.index(name)])(batch, value)
    return imported, method, checks, batch


def evaluations_of(method, states_of):
    index = method.QUANTITIES.index("evaluations") if "evaluations" in method.QUANTITIES else None
    return lambda out: int(np.asarray(states_of(out)[0][index]).sum()) if index is not None else None


def rkm(args, positions):
    from rkm_state import quorum_thresholds

    imported, method, checks, batch = emitted(args, positions, "warmup.py")
    # The judge's thresholds are the package's defaults, however many the emitted judge reads.
    carry = checks.compiled(method.begin_quorum, static_argnums=1)(batch, args.chains - 1, quorum_thresholds())
    carry = jax.block_until_ready(carry)
    return imported, checks.compiled(method.round_quorum), (carry,), evaluations_of(method, lambda c: c.states)


def rkm_lanes(args, positions):
    imported, method, checks, batch = emitted(args, positions, "warmup_checkify.py")
    at = method.QUANTITIES.index("segment_evaluations")

    # The round of python/rkm_lanes.py: the count is one value for the batch and is not mapped.
    def run(states, evaluations):
        def one(state):
            old = method.READERS[at](state)[1]
            return method.run(method.WRITERS[at](state, evaluations.astype(old.dtype)))
        return checks.lanes(one)(states)

    evaluations = jnp.asarray(np.asarray(batch[0][at])[0])
    return imported, checks.compiled(run), (batch, evaluations), evaluations_of(method, lambda states: states)


def blackjax_arm(args, positions):
    import blackjax

    imported = perf_counter()

    def run(key, position):
        warmup = blackjax.window_adaptation(blackjax.nuts, logdensity, max_num_doublings=args.max_depth)
        (state, parameters), info = warmup.run(key, position, num_steps=args.transitions)
        return state, parameters["step_size"], jnp.sum(info.info.num_integration_steps)

    keys = jax.random.split(jax.random.key(args.seed), args.chains)
    return imported, jax.jit(jax.vmap(run)), (keys, positions), None


ARMS = {"rkm": rkm, "rkm-lanes": rkm_lanes, "blackjax": blackjax_arm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--modules", type=Path)
    parser.add_argument("--module", help="a module file of --modules other than the arm's own")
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
    # Each arm gives its program as its mode compiles it: `jax.jit`, or `rkm_checks.compiled` for a
    # module written with `runtime_checks = :checkify`, whose call raises a failed check on the host.
    imported, program, inputs, work = ARMS[args.arm](args, positions)
    ready = perf_counter()
    lowered = program.lower(*inputs)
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
