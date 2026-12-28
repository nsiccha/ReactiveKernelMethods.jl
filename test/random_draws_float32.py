"""JIT the emitted modules of a `Float32` position that draw inside the method.

    python random_draws_float32.py DIRECTORY D

A 32-bit module runs without JAX's 64-bit mode, so this is a process of its
own. Each module is compared with what compiled Julia returned for the same
key: the decision exactly, the numbers to `Float32` rounding. In a batch each
key must get its own draws: the decision it has alone, and the numbers it has
alone to the same tolerance, because a batch may be compiled to other
arithmetic than a single call. A vector of draws as long as a `Float32` vector
is checked by itself: the uniform numbers have the bits of compiled Julia's,
alone and in a batch, which is their definition.

The stream of a transition has a key beyond 32 bits, which enters a module
here as one of JAX's typed keys. What the `hmc` module does with such a key
is written in words to `typed_keys_answer.txt`. Julia's test prints the
answer and asks that the module agrees with compiled Julia for every such
stream, in what the step computes and in the stream that it returns: the key
it was given, as a typed key, and Julia's counter. Where JAX refuses the key,
the answer has JAX's words and the statements of the module's text at which
they were raised. This script's own exit is the verdict on the other checks
alone.
"""
import importlib
import os
import sys
import traceback

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np
from same_shape import close, equal

from module_frames import refusal
from random_draws_vectors import check_vectors

assert not jax.config.jax_enable_x64, "this check is for JAX's 32-bit mode"
directory, D = sys.argv[1], int(sys.argv[2])
sys.path.insert(0, directory)

# A few units in the last place of a number near 1: the steps amplify one rounding.
TOLERANCE = 2e-5
POSITION = np.linspace(-.5, .75, D).astype(np.float32)
INVERSE_MASS = np.linspace(.5, 2., D).astype(np.float32)
DENSE_INVERSE_MASS = (np.diag(INVERSE_MASS) + .125 * (np.eye(D, k=1) + np.eye(D, k=-1))).astype(np.float32)
STEP = dict(step_size=np.float32(.125), n_steps=3, control=())
INPUTS = {
    "hmc": STEP | dict(position=POSITION, inverse_mass=INVERSE_MASS),
    "dense": STEP | dict(position=POSITION, inverse_mass=DENSE_INVERSE_MASS),
    "mh": dict(position=POSITION, scale=np.float32(.5), control=()),
}


def target(q, control):
    return -jnp.vdot(q, q) / 2, -q


def density(q, control):
    return -jnp.vdot(q, q) / 2


def stream(key):
    # A small key enters as an integer; a key beyond 32 bits is a typed JAX key (`typed_key`).
    return dict(key=jnp.asarray(key, jnp.int32), counter=jnp.asarray(0, jnp.int32))


def main():
    cases = {}
    with open(f"{directory}/julia_results.txt") as lines:
        for line in lines:
            name, key, accepted, log_acceptance, *position = line.split()
            cases.setdefault(name, []).append((int(key), accepted == "true", float(log_acceptance),
                                               np.array(position, np.float32)))
    for name, rows in cases.items():
        module = importlib.import_module(name)
        bound = module.bind(logdensity=density) if name == "mh" else module.bind(value_and_gradient=target)
        step = jax.jit(bound.transition)
        call = lambda key: step(*((INPUTS[name] | dict(rng=stream(key)))[n] for n in module.INPUTS))
        batch = jax.jit(jax.vmap(call))(jnp.asarray([row[0] for row in rows], jnp.int32))
        batch = dict(zip(module.OUTPUTS, batch, strict=True))
        for i, (key, accepted, log_acceptance, position) in enumerate(rows):
            out = dict(zip(module.OUTPUTS, call(key), strict=True))
            equal(out["accepted"], accepted, err_msg=f"{name} {key}")
            np.testing.assert_allclose(out["position"], position, rtol=TOLERANCE, atol=TOLERANCE, err_msg=f"{name} {key}")
            close(out["log_acceptance"], log_acceptance, rtol=TOLERANCE, atol=TOLERANCE)
            # In a batch the key has its own draws: the same decision, the same numbers to rounding.
            equal(batch["accepted"][i], accepted)
            np.testing.assert_allclose(batch["position"][i], out["position"], rtol=TOLERANCE, atol=TOLERANCE,
                                       err_msg=f"{name} {key} in a batch")
    print(f"Float32 draws inside the method: {sum(map(len, cases.values()))} HMC and Metropolis steps match "
          "compiled Julia to Float32 rounding, alone and in a batch.")


def typed_key(bits):
    """A 64-bit key as this process holds one: a typed JAX key of its two 32-bit words, high word first."""
    bits = int(bits) % 2**64
    words = np.array([bits >> 32, bits & 0xFFFFFFFF], dtype=np.uint32)
    return jax.random.wrap_key_data(jnp.asarray(words), impl="threefry2x32")


def same_stream(returned, given, counter):
    """Whether the stream that a step returns is the one it was given, moved on to `counter`.

    The key has to come back as a typed JAX key with the two words of `given`:
    the step that joins the stream of its key and its counter hands the key on.
    """
    key, moved = (returned["key"], returned["counter"]) if isinstance(returned, dict) else returned
    if not (hasattr(key, "dtype") and jnp.issubdtype(key.dtype, jax.dtypes.prng_key)):
        return False
    words, wanted = np.asarray(jax.random.key_data(key)), np.asarray(jax.random.key_data(given))
    return np.array_equal(words, wanted) and np.array_equal(moved, counter)


def typed_keys(path):
    """What the `hmc` module gives for streams whose key is beyond 32 bits, against compiled Julia: in words."""
    module = importlib.import_module("hmc")
    step = jax.jit(module.bind(value_and_gradient=target).transition)
    rows = [line.split() for line in open(path)]
    differing = []
    for name, key, counter, accepted, log_acceptance, *position in rows:
        given = typed_key(key)
        rng = dict(key=given, counter=jnp.asarray(0, jnp.int32))
        try:
            out = step(*((INPUTS[name] | dict(rng=rng))[n] for n in module.INPUTS))
        except Exception as error:  # the module's step alone runs here
            return "refused. " + refusal(error, module.__file__)
        out = dict(zip(module.OUTPUTS, out, strict=True))
        same = (np.shape(out["accepted"]) == np.shape(out["log_acceptance"]) == ()
                and np.shape(out["position"]) == (len(position),)
                and bool(out["accepted"]) == (accepted == "true")
                and np.allclose(out["position"], np.array(position, np.float32), rtol=TOLERANCE, atol=TOLERANCE)
                and np.allclose(out["log_acceptance"], float(log_acceptance), rtol=TOLERANCE, atol=TOLERANCE))
        if not same:
            differing.append(key)
        elif not same_stream(out["rng"], given, int(counter)):
            differing.append(f"{key} (in the stream that the step returns)")
    if differing:
        return f"differs from compiled Julia for the keys {', '.join(differing)}"
    return f"agrees with compiled Julia for {len(rows)} keys, to Float32 rounding"


check_vectors(directory, D, jnp.int32, TOLERANCE)
main()
# The exit of this script is the verdict on the checks above alone.
if os.path.exists(f"{directory}/julia_typed_keys.txt"):
    try:
        answer = typed_keys(f"{directory}/julia_typed_keys.txt")
    except Exception:
        answer = "fault. " + traceback.format_exc()[-1500:]
    with open(f"{directory}/typed_keys_answer.txt", "w") as file:
        file.write(answer)
