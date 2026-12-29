"""JIT the emitted modules that draw inside the method.

    python random_draws.py DIRECTORY D SAMPLE_D SAMPLE_KEYS N_ITEMS

Each module is compared with today's module on the same draws and with what
compiled Julia returned for the same key. A batch of keys must give each key
the result it has alone, also when the keys take different numbers of draws.
Every kind of draw is compared with compiled Julia bit for bit, and the script
prints how many values differ and by how much. A vector of draws as long as a
`Float32` vector is `Float32` here too, with compiled Julia's uniform numbers
by their bits: in 64-bit mode the stream's numbers are 64-bit, and JAX chooses
the type of the product that rounds one toward zero.
"""
import importlib
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

from random_draws_vectors import check_vectors
from same_shape import close as assert_close, equal, same_shape

jax.config.update("jax_enable_x64", True)
directory, D = sys.argv[1], int(sys.argv[2])
sys.path.insert(0, directory)

TOLERANCE = 1e-12
# A normal number of a `Float32` vector, against compiled Julia's as text.
FLOAT32_TOLERANCE = 1e-6
POSITION = np.linspace(-.5, .75, D)
INVERSE_MASS = np.linspace(.5, 2., D)
DENSE_INVERSE_MASS = np.diag(INVERSE_MASS) + .125 * (np.eye(D, k=1) + np.eye(D, k=-1))


def target(q, control):
    return -jnp.vdot(q, q) / 2, -q


def density(q, control):
    return -jnp.vdot(q, q) / 2


def stream(key, counter=0):
    return dict(key=jnp.asarray(key, jnp.int64), counter=jnp.asarray(counter, jnp.int64))


def counter_of(rng):
    return np.asarray(rng["counter"] if isinstance(rng, dict) else rng[1])


def run(module, fn, inputs):
    result = fn(*(inputs[name] for name in module.INPUTS))
    jax.block_until_ready(result)
    return dict(zip(module.OUTPUTS, result, strict=True))


def close(a, b, what=""):
    assert_close(a, b, rtol=TOLERANCE, atol=TOLERANCE, err_msg=what)


def check_hmc(cases, today="hmc_today", names=("hmc", "hmc_body"), inverse_mass=INVERSE_MASS):
    today = importlib.import_module(today)
    old = jax.jit(today.bind(value_and_gradient=target).transition)
    shared = dict(position=POSITION, step_size=.125, n_steps=3, inverse_mass=inverse_mass, control=())
    for name in names:
        module = importlib.import_module(name)
        assert "rng" in module.INPUTS and "momentum" not in module.INPUTS, module.INPUTS
        new = jax.jit(module.bind(value_and_gradient=target).transition)
        for key, accepted, energy_error, uniform, expected, momentum in cases:
            out = run(module, new, shared | dict(rng=stream(key)))
            ref = run(today, old, shared | dict(momentum=momentum, uniform=uniform))
            for field in today.OUTPUTS:
                close(out[field], ref[field], field)
            # Compiled Julia, from the same key.
            close(out["position"], expected)
            assert_close(out["energy_error"], energy_error, rtol=1e-9, atol=1e-12, err_msg="energy_error")
            equal(out["accepted"], accepted)
            equal(counter_of(out["rng"]), D + 1)
        # A batch of keys gives each key its own step.
        keys = jnp.asarray([case[0] for case in cases], jnp.int64)
        batch = jax.jit(jax.vmap(lambda key: new(*((shared | dict(rng=stream(key)))[n] for n in module.INPUTS))))(keys)
        batch = dict(zip(module.OUTPUTS, batch, strict=True))
        for i, case in enumerate(cases):
            close(batch["position"][i], case[4])
            equal(batch["accepted"][i], case[1])


def check_metropolis(cases):
    today, module = importlib.import_module("mh_today"), importlib.import_module("mh")
    old = jax.jit(today.bind(logdensity=density).transition)
    new = jax.jit(module.bind(logdensity=density).transition)
    shared = dict(position=POSITION, scale=.5, control=())
    for key, _, _, uniform, _, momentum in cases:
        # The HMC cases carry the stream's normals as momentum * sqrt(inverse_mass).
        noise = momentum * np.sqrt(INVERSE_MASS)
        out = run(module, new, shared | dict(rng=stream(key)))
        ref = run(today, old, shared | dict(noise=noise, uniform=uniform))
        for field in today.OUTPUTS:
            close(out[field], ref[field], field)
        equal(counter_of(out["rng"]), D + 1)


def check_loops(rows):
    loop, coins = importlib.import_module("loop"), importlib.import_module("coins")
    draw, walk = jax.jit(loop.transition), jax.jit(coins.transition)
    loop_inputs = lambda key: dict(x=0., rng=stream(key, 3), low=-.25, high=.5, limit=40)
    coin_inputs = lambda key: dict(x=0., rng=stream(key, 3), n_moves=5)
    # One batch whose members leave the loop after different numbers of draws.
    keys = jnp.asarray([row[0] for row in rows], jnp.int64)
    assert len({row[2] for row in rows}) > 2, "the keys should cover loops of different lengths"
    batch = jax.jit(jax.vmap(lambda key: draw(*(loop_inputs(key)[n] for n in loop.INPUTS))))(keys)
    batch = dict(zip(loop.OUTPUTS, batch, strict=True))
    close(batch["x"], [row[1] for row in rows])
    np.testing.assert_array_equal(batch["tries"], [row[2] for row in rows])
    np.testing.assert_array_equal(counter_of(batch["rng"]), [row[3] for row in rows])
    batch = jax.jit(jax.vmap(lambda key: walk(*(coin_inputs(key)[n] for n in coins.INPUTS))))(keys)
    batch = dict(zip(coins.OUTPUTS, batch, strict=True))
    close(batch["x"], [row[4] for row in rows])
    close(batch["scale"], [row[5] for row in rows])
    np.testing.assert_array_equal(counter_of(batch["rng"]), [row[6] for row in rows])
    # One key alone gives what it gives in the batch.
    key, x, tries, counter = rows[0][:4]
    out = run(loop, draw, loop_inputs(key))
    close(out["x"], x)
    equal(out["tries"], tries)
    equal(counter_of(out["rng"]), counter)


def ulps(a, b):
    """The distance of two float64 arrays in units of the last place."""
    same_shape(a, b)
    a, b = (np.atleast_1d(np.asarray(x, np.float64)).view(np.int64) for x in (a, b))
    return np.abs(a - b)


def check_addressed(rows):
    module = importlib.import_module("addressed")
    step = jax.jit(module.transition)
    for key, doubling, leaf, forward, uniform in rows:
        # The stream's counter plays no part.
        out = run(module, step, dict(x=0., rng=stream(key, 4), doubling=doubling, leaf=leaf))
        equal(out["forward"], forward)
        assert ulps(out["uniform"], uniform).max() == 0 and ulps(out["x"], uniform).max() == 0


def check_kept(rows, d):
    module = importlib.import_module("kept")
    step = jax.jit(module.transition)
    for key, values, slots in rows:
        kept, rng = np.zeros(d), stream(key)
        for seen, slot in enumerate(slots, start=1):
            out = run(module, step, dict(kept=kept, rng=rng, item=float(seen), seen=seen))
            equal(out["slot"], slot)
            kept, rng = np.asarray(out["kept"]), out["rng"]
        np.testing.assert_array_equal(kept, values)
        equal(counter_of(rng), len(slots))


def check_calls(rows):
    """The draws of one call come in Julia's order: of an update, of a function, and of the defaults left out."""
    assert {name for name, *_ in rows} == {"by_update", "by_function", "by_default"}
    for name, key, start, end, *numbers in rows:
        module = importlib.import_module(name)
        out = run(module, jax.jit(module.transition), dict(x=0., rng=stream(key, start)))
        close([out[n] for n in module.OUTPUTS if n != "rng"], numbers, name)
        equal(counter_of(out["rng"]), end)


def check_draws(d, n_keys, n_items):
    module = importlib.import_module("sample")
    step = jax.jit(module.transition)
    block = 5 + 2 * d
    julia = np.fromfile(f"{directory}/julia_draws.bin", np.float64).reshape(n_keys, block)
    distance = {name: [] for name in ("uniform", "exponential", "normal", "uniforms", "normals")}
    for key in range(1, n_keys + 1):
        out = run(module, step, dict(x=np.zeros(d), rng=stream(key), n_items=n_items))
        row = julia[key - 1]
        equal(out["coin"], bool(row[1]))
        equal(out["index"], int(row[-1]))
        equal(counter_of(out["rng"]), block)
        for name, expected in (("uniform", row[0]), ("exponential", row[2]), ("normal", row[3]),
                               ("uniforms", row[4:4 + d]), ("normals", row[4 + d:4 + 2 * d])):
            distance[name].append(ulps(out[name], expected))
    print("Compiled Julia against JAX, the same keys:")
    for name, parts in distance.items():
        all_parts = np.concatenate(parts)
        print(f"  {name}: {all_parts.size} values, {int((all_parts != 0).sum())} differ, "
              f"largest difference {int(all_parts.max())} units in the last place")
    # A uniform is integer arithmetic and one exact scaling: the same bits everywhere.
    assert np.concatenate(distance["uniform"] + distance["uniforms"]).max() == 0
    # A normal or an exponential goes through `log` and `sqrt`, which targets may round differently.
    assert max(np.concatenate(distance[n]).max() for n in ("exponential", "normal", "normals")) <= 8


if __name__ == "__main__":
    check_draws(int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    steps, dense, loops, addresses, kept, calls = [], [], [], [], [], []
    with open(f"{directory}/julia_results.txt") as file:
        for line in file:
            kind, *fields = line.split()
            if kind in ("hmc", "dense"):
                numbers = np.array(fields[2:], float)
                (steps if kind == "hmc" else dense).append(
                    (int(fields[0]), fields[1] == "true", numbers[0], numbers[1],
                     numbers[2:2 + D], numbers[2 + D:2 + 2 * D]))
            elif kind == "address":
                addresses.append((int(fields[0]), int(fields[1]), int(fields[2]), fields[3] == "true", float(fields[4])))
            elif kind == "kept":
                kept.append((int(fields[0]), np.array(fields[1:1 + D], float), [int(f) for f in fields[1 + D:]]))
            elif kind == "calls":
                calls.append((fields[0], *map(int, fields[1:4]), *map(float, fields[4:])))
            else:
                key, x, tries, counter, walked, scale, walk_counter = fields
                loops.append((int(key), float(x), int(tries), int(counter), float(walked), float(scale),
                              int(walk_counter)))
    check_hmc(steps)
    # A matrix as inverse mass: the step factors it and solves for the momentum.
    check_hmc(dense, "hmc_dense_today", ("hmc_dense",), DENSE_INVERSE_MASS)
    check_metropolis(steps)
    check_loops(loops)
    check_addressed(addresses)
    check_kept(kept, D)
    check_calls(calls)
    check_vectors(directory, D, jnp.int64, FLOAT32_TOLERANCE)
    print(f"Draws inside the method: {len(steps)} HMC and Metropolis steps and {len(loops)} loops "
          f"match today's modules and compiled Julia, alone and in a batch; {len(addresses)} draws by purpose "
          f"and position and {len(kept)} reservoirs match compiled Julia.")
