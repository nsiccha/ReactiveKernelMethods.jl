"""Time the quorum's admission in emitted JAX, as `run_fits` compiles it.

Usage: python admit_time.py <directory with admission.py> [fits=1] [calls=20] [Float64|Float32]
(PYTHONPATH must hold the package's ``python`` directory. ``admit_time.jl``
writes the module and calls this.)

The program is `run_fits`': `rkm_lanes.mapped_admission`, the admission kernel
mapped over a batch of fits, compiled with the module's runtime checks and the
`settle` flag static. A call is what `settle_quorums` pays once per round:
the inputs go from the host to the device, the program runs, the verdicts
come back.

For 4, 64 and 1,024 chains per fit it is timed on JAX's default device and,
where that is not the CPU, on the CPU: the first call, which compiles, and the
median and the minimum of `calls` later calls. Half of a fit's chains have
finished and half still warm up. Two sets are timed: `healthy`, where neither
step-size verdict leaves a chain out, and `collapsed`, where each leaves one
out and so takes a second pass. Prints one JSON line per device and number
of chains.

`ADMISSION_DEVICE` in `python/rkm_lanes.py` is `"cpu"` by this script's lines
in `receipts/`: with one fit per batch in Float64 the CPU was 5 to 29 times
faster than the card in the median. Set it to `None` for JAX's default device.
"""
import sys

sys.dont_write_bytecode = True

import json
import time
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_checks import Checks
from rkm_lanes import admission_inputs, mapped_admission
from rkm_state import quorum_thresholds

STUCK_STEPSIZE = 4  # `CENTERING_STATUSES` in src/quorum.jl


def chains(n, dtype, collapsed):
    """Summary rows and first verdicts of one fit's `n` chains (`_admit` in src/quorum.jl names the columns)."""
    rng = np.random.default_rng(n)
    finished = np.arange(n) < n - n // 2
    step = np.exp(np.log(0.5) + 0.2 * rng.standard_normal(n))
    window = np.where(finished, np.nan, step)
    if collapsed:
        # A finished chain with a collapsed step size, and a warming chain
        # whose step size was collapsed at its last two window ends.
        step[0] = 1e-6
        step[n - 1] = window[n - 1] = 1e-6
    mass = rng.standard_normal(n)
    summary = np.stack([np.where(finished, 4.0, 1.0), step, np.zeros(n), mass, np.full(n, 0.1),
                        finished.astype(float), mass + 5, window, window], axis=1)
    verdict = np.tile(np.array([0.0, np.nan, np.nan, np.nan]), (n, 1))
    return summary.astype(dtype), verdict.astype(dtype)


def main(directory, fits=1, calls=20, precision="Float64"):
    sys.path.insert(0, directory)
    import admission
    dtype = {"Float64": np.float64, "Float32": np.float32}[precision]
    checks = Checks.of(admission, "the admission")
    # The resolved module's `admit` hands the kernel `settle` as an array.
    module = SimpleNamespace(admit=lambda s, v, settle, t: admission.admit(s, v, jnp.asarray(settle), t))
    thresholds = np.asarray(quorum_thresholds(), dtype)
    devices = [None] + (["cpu"] if jax.default_backend() != "cpu" else [])
    for device in devices:
        for n in (4, 64, 1024):
            program = checks.compiled(mapped_admission(module, checks.lanes), static_argnums=2)

            def call(inputs):
                summary, verdict, limits = admission_inputs(*inputs, thresholds, device=device)
                return [np.asarray(x) for x in jax.device_get(program(summary, verdict, False, limits))]

            sets = {name: tuple(np.stack([x] * fits) for x in chains(n, dtype, name == "collapsed"))
                    for name in ("healthy", "collapsed")}
            start = time.perf_counter()
            call(sets["healthy"])
            record = dict(device=str(jax.devices(device)[0]), chains=n, fits=fits, precision=precision,
                          first_call_seconds=round(time.perf_counter() - start, 4))
            for name, inputs in sets.items():
                seconds = []
                for _ in range(calls):
                    start = time.perf_counter()
                    verdicts, admitted, active = call(inputs)
                    seconds.append(time.perf_counter() - start)
                left_out = int(np.sum(verdicts[0, :, 0] == STUCK_STEPSIZE))
                assert left_out == (2 if name == "collapsed" else 0), (name, n, left_out)
                record[name] = dict(median_seconds=round(float(np.median(seconds)), 6),
                                    min_seconds=round(min(seconds), 6))
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:4]), *sys.argv[4:5])
