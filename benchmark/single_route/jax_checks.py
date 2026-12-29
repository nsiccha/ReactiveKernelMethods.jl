"""JAX: what the runtime checks of the single route's module cost.

ReactiveKernels writes a check that a traced value can fail (an index out of
range, a `throw` behind a data condition) into the module. By default the
check raises through a host callback; with `runtime_checks=:checkify` it is a
`checkify` error that the caller collects. RKM's emitter writes
`checkify.debug_check`, which does nothing unless the caller asks for it.

For one case and each dimension, the warm time of one round through:

- RKM's emitter as it is called by default, and under `checkify.checkify`;
- the single route's module as emitted;
- the same module with its check helper replaced by a function that does
  nothing (a measurement only: this is not a way to call the module);
- the single route's module emitted with `runtime_checks=:checkify`, under
  `checkify.checkify`.

    python jax_checks.py <directory written by emit.jl> <case> <chains> <dimension>...
"""
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import jax
from jax.experimental import checkify

import jax_compare as jc


def plain(function):
    return function


def main(directory, case, chains, dimensions):
    print(f"device: {jax.devices()[0]}, jax {jax.__version__}, {chains} chain(s)"
          + (" under jax.vmap" if chains > 1 else ""))
    print("| case | d | route | bits vs. the single route as emitted | first call, s | µs per round, least | median |")
    print("|---|---|---|---|---|---|---|")
    reference = "single route, as emitted"
    for d in dimensions:
        data = jc.load(directory / f"{case}_data_{d}.py")
        unchecked = jc.load(directory / f"{case}_single.py")
        unchecked._rk_check = lambda valid, message: None
        modules = {
            "RKM emitter": (jc.load(directory / f"{case}_rkm.py"), "transition", plain),
            "RKM emitter, under checkify": (jc.load(directory / f"{case}_rkm.py"), "transition", checkify.checkify),
            reference: (jc.load(directory / f"{case}_single.py"), "kernel", plain),
            "single route, check helper does nothing": (unchecked, "kernel", plain),
            "single route, `runtime_checks=:checkify`, under checkify":
                (jc.load(directory / f"{case}_single_checkify.py"), "kernel", checkify.checkify),
        }
        routes, results, first = {}, {}, {}
        for label, (module, name, wrap) in modules.items():
            function, traced = jc.entry(module, name, data.INPUTS, data.CASES[0]["inputs"], data.STATIC, chains, wrap)
            values = ([data.CASES[0]["inputs"][j] for j in traced] if chains == 1
                      else jc.batch(data.CASES, traced, chains))
            args = [jax.device_put(v) for v in values]
            first[label] = jc.timed(function, args)
            result = function(*args)
            if wrap is not plain:  # (error, outputs): the checks ran and none failed
                result[0].throw()
                result = result[1]
            results[label] = jc.ordered(result, data.OUTPUTS)
            routes[label] = (function, args)
        # Interleaved warm samples.
        samples = {label: [] for label in routes}
        counts = {label: max(1, min(2000, int(0.1 / max(jc.timed(*routes[label]), 1e-7)))) for label in routes}
        for _ in range(15):
            for label, (function, args) in routes.items():
                start = time.perf_counter()
                for _ in range(counts[label]):
                    jax.block_until_ready(function(*args))
                samples[label].append((time.perf_counter() - start) / counts[label])
        for label in routes:
            print(f"| {case} | {d} | {label} | {jc.compare(results[label], results[reference], data.OUTPUTS)} | "
                  f"{first[label]:.2f} | {min(samples[label]) * 1e6:.1f} | {statistics.median(samples[label]) * 1e6:.1f} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4:]])
