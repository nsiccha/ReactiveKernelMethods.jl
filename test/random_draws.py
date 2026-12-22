"""PROTOTYPE: JIT the emitted modules that draw inside the method.

Each is compared with today's module on the same draws and with what compiled
Julia returned for the same key. A batch of keys must give each key the result
it has alone, also when the keys take different numbers of draws. Every kind
of draw is compared with compiled Julia bit for bit, and the script prints how
many values differ and by how much.
"""
import importlib
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
directory = sys.argv[1]
sys.path.insert(0, directory)

TOLERANCE = 1e-12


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


def example(d):
    return np.linspace(-.5, .75, d), np.linspace(.5, 2., d)


def check_hmc(d, cases):
    position, inverse_mass = example(d)
    today = importlib.import_module(f"hmc_today_{d}")
    old = jax.jit(today.bind(value_and_gradient=target).transition)
    shared = dict(position=position, step_size=.125, n_steps=3, inverse_mass=inverse_mass, control=())
    for name in ("hmc", "hmc_body"):
        module = importlib.import_module(f"{name}_{d}")
        assert "rng" in module.INPUTS and "momentum" not in module.INPUTS, module.INPUTS
        new = jax.jit(module.bind(value_and_gradient=target).transition)
        for key, accepted, energy_error, uniform, expected, momentum in cases:
            out = run(module, new, shared | dict(rng=stream(key)))
            ref = run(today, old, shared | dict(momentum=momentum, uniform=uniform))
            for field in today.OUTPUTS:
                np.testing.assert_allclose(out[field], ref[field], rtol=TOLERANCE, atol=TOLERANCE, err_msg=field)
            # Compiled Julia, from the same key.
            np.testing.assert_allclose(out["position"], expected, rtol=TOLERANCE, atol=TOLERANCE)
            np.testing.assert_allclose(out["energy_error"], energy_error, rtol=1e-9, atol=1e-12)
            assert bool(out["accepted"]) == accepted
            assert counter_of(out["rng"]) == d + 1
        # A batch of keys gives each key its own step.
        keys = jnp.asarray([case[0] for case in cases], jnp.int64)
        batch = jax.jit(jax.vmap(lambda key: new(*((shared | dict(rng=stream(key)))[n] for n in module.INPUTS))))(keys)
        batch = dict(zip(module.OUTPUTS, batch, strict=True))
        for i, case in enumerate(cases):
            np.testing.assert_allclose(batch["position"][i], case[4], rtol=TOLERANCE, atol=TOLERANCE)
            assert bool(batch["accepted"][i]) == case[1]


def check_metropolis(d, cases):
    position, _ = example(d)
    today = importlib.import_module(f"mh_today_{d}")
    module = importlib.import_module(f"mh_{d}")
    old = jax.jit(today.bind(logdensity=density).transition)
    new = jax.jit(module.bind(logdensity=density).transition)
    shared = dict(position=position, scale=.5, control=())
    for key, _, _, uniform, _, momentum in cases:
        # The HMC cases carry the stream's normals as momentum * sqrt(inverse_mass).
        noise = momentum * np.sqrt(example(d)[1])
        out = run(module, new, shared | dict(rng=stream(key)))
        ref = run(today, old, shared | dict(noise=noise, uniform=uniform))
        for field in today.OUTPUTS:
            np.testing.assert_allclose(out[field], ref[field], rtol=TOLERANCE, atol=TOLERANCE, err_msg=field)
        assert counter_of(out["rng"]) == d + 1


def check_loops(rows):
    loop, coins = importlib.import_module("loop"), importlib.import_module("coins")
    draw, walk = jax.jit(loop.transition), jax.jit(coins.transition)
    loop_inputs = lambda key: dict(x=0., rng=stream(key, 3), low=-.25, high=.5, limit=40)
    coin_inputs = lambda key: dict(x=0., rng=stream(key, 3), n_moves=5)
    for key, x, tries, counter, walked, scale, walk_counter in rows:
        out = run(loop, draw, loop_inputs(key))
        np.testing.assert_allclose(out["x"], x, rtol=TOLERANCE, atol=TOLERANCE)
        assert int(out["tries"]) == tries and counter_of(out["rng"]) == counter
        out = run(coins, walk, coin_inputs(key))
        np.testing.assert_allclose(out["x"], walked, rtol=TOLERANCE, atol=TOLERANCE)
        np.testing.assert_allclose(out["scale"], scale, rtol=TOLERANCE, atol=TOLERANCE)
        assert counter_of(out["rng"]) == walk_counter
    # One batch whose members leave the loop after different numbers of draws.
    keys = jnp.asarray([row[0] for row in rows], jnp.int64)
    assert len({row[2] for row in rows}) > 2, "the keys should cover loops of different lengths"
    batch = jax.jit(jax.vmap(lambda key: draw(*(loop_inputs(key)[n] for n in loop.INPUTS))))(keys)
    batch = dict(zip(loop.OUTPUTS, batch, strict=True))
    np.testing.assert_allclose(batch["x"], [row[1] for row in rows], rtol=TOLERANCE, atol=TOLERANCE)
    np.testing.assert_array_equal(batch["tries"], [row[2] for row in rows])
    np.testing.assert_array_equal(counter_of(batch["rng"]), [row[3] for row in rows])
    batch = jax.jit(jax.vmap(lambda key: walk(*(coin_inputs(key)[n] for n in coins.INPUTS))))(keys)
    batch = dict(zip(coins.OUTPUTS, batch, strict=True))
    np.testing.assert_allclose(batch["x"], [row[4] for row in rows], rtol=TOLERANCE, atol=TOLERANCE)
    np.testing.assert_array_equal(counter_of(batch["rng"]), [row[6] for row in rows])


def ulps(a, b):
    """The distance of two float64 arrays in units of the last place."""
    a, b = (np.atleast_1d(np.asarray(x, np.float64)).view(np.int64) for x in (a, b))
    return np.abs(a - b)


def check_draws(d, n_keys):
    module = importlib.import_module("sample")
    step = jax.jit(module.transition)
    block = 4 + 2 * d
    julia = np.fromfile(f"{directory}/julia_draws.bin", np.float64).reshape(n_keys, block)
    distance = {name: [] for name in ("uniform", "exponential", "normal", "uniforms", "normals")}
    for key in range(1, n_keys + 1):
        out = run(module, step, dict(x=np.zeros(d), rng=stream(key)))
        row = julia[key - 1]
        assert bool(out["coin"]) == bool(row[1])
        assert counter_of(out["rng"]) == block
        for name, expected in (("uniform", row[0]), ("exponential", row[2]), ("normal", row[3]),
                               ("uniforms", row[4:4 + d]), ("normals", row[4 + d:])):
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
    check_draws(int(sys.argv[2]), int(sys.argv[3]))
    steps, loops = {}, []
    with open(f"{directory}/julia_results.txt") as file:
        for line in file:
            kind, *fields = line.split()
            if kind == "hmc":
                d, key = int(fields[0]), int(fields[1])
                numbers = np.array(fields[3:], float)
                steps.setdefault(d, []).append((key, fields[2] == "true", numbers[0], numbers[1],
                                                numbers[2:2 + d], numbers[2 + d:2 + 2 * d]))
            else:
                key, x, tries, counter, walked, scale, walk_counter = fields
                loops.append((int(key), float(x), int(tries), int(counter), float(walked), float(scale),
                              int(walk_counter)))
    for d, cases in steps.items():
        check_hmc(d, cases)
        check_metropolis(d, cases)
    check_loops(loops)
    print(f"Draws inside the method: {sum(map(len, steps.values()))} HMC and Metropolis steps and "
          f"{len(loops)} loops match today's modules and compiled Julia, alone and in a batch.")
