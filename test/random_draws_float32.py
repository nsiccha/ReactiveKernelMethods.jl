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
"""
import importlib
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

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
    # A small key enters as an integer; a key beyond 32 bits would be a typed JAX key.
    return dict(key=jnp.asarray(key, jnp.int32), counter=jnp.asarray(0, jnp.int32))


def check_vectors():
    """`rand(rng, length(x))` and `randn(rng, length(x))` for a `Float32` vector `x`."""
    module = importlib.import_module("vectors")
    draw = jax.jit(module.transition)
    call = lambda key: draw(*(dict(x=np.zeros(D, np.float32), rng=stream(key))[n] for n in module.INPUTS))
    rows = [line.split() for line in open(f"{directory}/julia_vectors.txt")]
    keys = jnp.asarray([int(row[0]) for row in rows], jnp.int32)
    batch = dict(zip(module.OUTPUTS, jax.jit(jax.vmap(call))(keys), strict=True))
    for i, row in enumerate(rows):
        uniforms = np.array(row[1:1 + D], np.uint32).view(np.float32)
        normals = np.array(row[1 + D:], np.float64)
        out = dict(zip(module.OUTPUTS, call(int(row[0])), strict=True))
        for result in (out, {name: values[i] for name, values in batch.items() if name != "rng"}):
            assert result["uniforms"].dtype == result["normals"].dtype == jnp.float32
            np.testing.assert_array_equal(np.asarray(result["uniforms"]).view(np.uint32), uniforms.view(np.uint32),
                                          err_msg=f"uniforms, key {row[0]}")
            np.testing.assert_allclose(result["normals"], normals, rtol=TOLERANCE, atol=TOLERANCE,
                                       err_msg=f"normals, key {row[0]}")
        assert ((0 < uniforms) & (uniforms < 1)).all(), f"a uniform number lies inside (0, 1), key {row[0]}"
    print(f"Float32 vectors of draws: {len(rows) * D} uniform numbers have compiled Julia's bits, alone and in a "
          "batch, and as many normal numbers match to Float32 rounding.")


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
            assert out["position"].dtype == jnp.float32, out["position"].dtype
            assert bool(out["accepted"]) == accepted, (name, key)
            np.testing.assert_allclose(out["position"], position, rtol=TOLERANCE, atol=TOLERANCE, err_msg=f"{name} {key}")
            np.testing.assert_allclose(out["log_acceptance"], log_acceptance, rtol=TOLERANCE, atol=TOLERANCE)
            # In a batch the key has its own draws: the same decision, the same numbers to rounding.
            assert bool(batch["accepted"][i]) == accepted
            np.testing.assert_allclose(batch["position"][i], out["position"], rtol=TOLERANCE, atol=TOLERANCE,
                                       err_msg=f"{name} {key} in a batch")
    print(f"Float32 draws inside the method: {sum(map(len, cases.values()))} HMC and Metropolis steps match "
          "compiled Julia to Float32 rounding, alone and in a batch.")


check_vectors()
main()
