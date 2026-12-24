"""Run the emitted JAX modules of MCLMC's step and of its tuning.

    python mclmc.py DIRECTORY

DIRECTORY holds the modules mclmc_step.py and mclmc_tuning.py, both on a
Gaussian, and mclmc_ball.py, the tuning on a target without density outside a
ball. It also holds the calls that test/mclmc.jl made of compiled Julia, what
went in and what came out, in files whose calls differ in the stream alone:

- mclmc_step.txt, and mclmc_step_lost.txt with steps that are not taken;
- mclmc_tuning.txt (stages too short for an estimate of the scale or of the
  decoherence length), mclmc_tuning_estimating.txt (stages long enough for
  both) and mclmc_tuning_lost.txt (no step of any stage is taken);
- mclmc_ball.txt, whose second and third stage have steps that are taken and
  steps that are not, and not the same ones in each lane.

A module runs each call alone, and all calls of a file as lanes of one batched
call with a stream a lane. The ball's module runs its calls as lanes alone.

The stream after a call must be compiled Julia's exactly, which holds the
number of the draws; their order shows in the position. Every other output
must have compiled Julia's shape and agree to RTOL, or to ATOL where it is
that small.

The step's and the tuning's module must also raise from a start at which the
target has no finite value, in the words that Julia's `ArgumentError` has.

One process and five compilations: those two modules alone and batched, and
the ball's batched. The lengths of the stages, the scale and the step size are
arguments and the files of a module have as many calls each, so its further
files compile nothing, and neither does the call that must raise.
Every check runs and prints its result, also after one that failed, and the
process fails if any did.
"""
import importlib
import sys
import traceback

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
directory = sys.argv[1]
sys.path.insert(0, directory)

# A normal draw goes through a logarithm and a root, and a step's kick and
# refresh through exponentials and a further logarithm, which JAX and Julia
# may round differently in the last place. The steps carry that on, a hundred
# of them in the longer tuning, and the rule of the step size takes a power of
# the energy error. Nine digits are far above it and far below any other
# difference.
RTOL, ATOL = 1e-9, 1e-11
# What a module says of a start at which the log density is not finite.
NOT_FINITE = "the log density at the start is not finite"


def value(kind, numbers):
    """A value as test/mclmc.jl wrote it: a stream, a count, a number, a vector or a matrix."""
    if kind == "stream":
        return dict(key=jnp.asarray(int(numbers[0]), jnp.int64), counter=jnp.asarray(int(numbers[1]), jnp.int64))
    if kind == "integer":
        return int(numbers[0])
    if kind == "number":
        return float(numbers[0])
    if kind == "vector":
        return np.array(numbers, float)
    rows, cols = int(numbers[0]), int(numbers[1])
    if kind == "zeros":
        return np.zeros((rows, cols))
    assert kind == "matrix", kind
    # Julia writes a matrix column by column.
    return np.array(numbers[2:], float).reshape((rows, cols), order="F")


def read_calls(path):
    """The calls of a file: for each, what went in and what compiled Julia returned, by name."""
    calls = []
    with open(path) as file:
        for text in file:
            fields = text.split()
            if fields[0] == "case":
                calls.append(({}, {}))
                continue
            side, name, kind, *numbers = fields
            calls[-1][side == "out"][name] = value(kind, numbers)
    return calls


def stream_of(rng):
    """The key and the counter of a stream, which a module returns as a record or as a pair."""
    key, counter = (rng["key"], rng["counter"]) if isinstance(rng, dict) else (rng[0], rng[1])
    return int(key), int(counter)


def differences(label, got, want):
    """What of a call's outputs is not compiled Julia's, a line for each."""
    found = []
    for name, expected in want.items():
        if name == "rng":
            if stream_of(got[name]) != stream_of(expected):
                found.append(f"{label}: the stream after the call is {stream_of(got[name])}, "
                             f"compiled Julia's is {stream_of(expected)}")
            continue
        value = np.asarray(got[name])
        # `allclose` stretches one shape to the other, so the shapes are compared first.
        if value.shape != np.shape(expected):
            found.append(f"{label}: {name} has the shape {value.shape}, compiled Julia's has {np.shape(expected)}")
        elif not np.allclose(value, expected, rtol=RTOL, atol=ATOL, equal_nan=True):
            found.append(f"{label}: {name} is {value}, compiled Julia's is {expected}")
    return found


def alone(module, step):
    """Each call by itself. The lengths of the stages are arguments, so one compilation serves every call."""
    def run(calls):
        found = []
        for i, (entry, want) in enumerate(calls):
            result = step(*(entry[name] for name in module.INPUTS))
            jax.block_until_ready(result)
            found += differences(f"call {i + 1}", dict(zip(module.OUTPUTS, result, strict=True)), want)
        return found

    return run


def refused(module, step):
    """The first call from a finite position so far out that the target's value there is not finite: it must raise."""
    def run(calls):
        entry = dict(calls[0][0])
        entry["position"] = np.full_like(entry["position"], 1e200)
        try:
            jax.block_until_ready(step(*(entry[name] for name in module.INPUTS)))
            jax.effects_barrier()
        except Exception as error:
            return [] if NOT_FINITE in str(error) else [f"it raised other words: {error}"]
        return ["it did not raise"]

    return run


def lanes(module):
    """The calls of a file as lanes of one batched call: a stream a lane, every other input the first call's.

    One compilation serves every file with as many calls.
    """
    def lane(rng, rest):
        entry = rest | dict(rng=rng)
        return module.transition(*(entry[name] for name in module.INPUTS))

    batched = jax.jit(jax.vmap(lane, in_axes=(0, None)))

    def run(calls):
        rest = {name: entry for name, entry in calls[0][0].items() if name != "rng"}
        streams = dict(key=jnp.stack([entry["rng"]["key"] for entry, _ in calls]),
                       counter=jnp.stack([entry["rng"]["counter"] for entry, _ in calls]))
        result = batched(streams, rest)
        jax.block_until_ready(result)
        batch = dict(zip(module.OUTPUTS, result, strict=True))
        found = []
        for i, (_, want) in enumerate(calls):
            found += differences(f"lane {i + 1}", jax.tree_util.tree_map(lambda x: x[i], batch), want)
        return found

    return run


def check(name, files, only_lanes=False):
    """Whether every check of one module passed, on each file of its calls.

    A module that does not load, or a call that does not trace or run, fails its check.
    With `only_lanes` the module is compiled once, as a batch: it runs no call alone, and
    is not asked for the refusal of a start.
    """
    try:
        module = importlib.import_module(name)
    except Exception:
        print(f"{name}: the module did not load\n{traceback.format_exc()}")
        return False
    passed = True
    step = jax.jit(module.transition)
    ways = [("as lanes of one batched call", lanes(module))]
    if not only_lanes:
        ways.insert(0, ("alone", alone(module, step)))
    for file in files:
        try:
            calls = read_calls(f"{directory}/{file}.txt")
        except Exception:
            print(f"{file}: the calls did not load\n{traceback.format_exc()}")
            passed = False
            continue
        for what, run in ways:
            try:
                found = run(calls)
            except Exception:
                found = [f"it did not run\n{traceback.format_exc()}"]
            if found:
                passed = False
                print(f"{file}, {len(calls)} calls {what}: differs from compiled Julia")
                print("\n".join(f"  {line}" for line in found))
            else:
                print(f"{file}, {len(calls)} calls {what}: the stream after the call and every output are compiled Julia's")
    if only_lanes:
        return passed
    try:
        found = refused(module, step)(read_calls(f"{directory}/{files[0]}.txt"))
    except Exception:
        found = [f"it did not run\n{traceback.format_exc()}"]
    print(f"{name}, a start where the target has no finite value: " + ("; ".join(found) or "it raises"))
    return passed and not found


if __name__ == "__main__":
    results = [check("mclmc_step", ["mclmc_step", "mclmc_step_lost"]),
               check("mclmc_tuning", ["mclmc_tuning", "mclmc_tuning_estimating", "mclmc_tuning_lost"]),
               check("mclmc_ball", ["mclmc_ball"], only_lanes=True)]
    sys.exit(0 if all(results) else 1)
