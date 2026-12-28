"""Compare Float32 NUTS streams with compiled Julia on the selected JAX device.

    python test/nuts_stream_float32.py DIRECTORY [gpu]

DIRECTORY comes from write_float32_cases in nuts_stream_cases.jl. Only the
computed quantities (normal transforms, integration, densities and acceptance
rates) can differ in their last digits. Counts, flags, retained versus moved,
all key words, directions and Float32 uniforms must agree exactly.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

from nuts_stream import STATE, bind_nuts, differences, fails, load, refused, value


def typed_keys(seeds):
    small, large, wide, folded = seeds
    keys = [jax.random.key(small), jax.random.key(large),
            jax.random.wrap_key_data(jnp.array([wide >> 32, wide & 0xFFFFFFFF], dtype=jnp.uint32),
                                     impl="threefry2x32"),
            jax.random.fold_in(jax.random.key(small), 91)]
    for key, seed in zip(keys, seeds, strict=True):
        np.testing.assert_array_equal(jax.random.key_data(key), [(seed >> 32) & 0xFFFFFFFF, seed & 0xFFFFFFFF])
    return keys


def choices(module, keys, rows):
    """Bracket each uniform by adjacent Float32s through the actual '<' in the draw."""
    def draw(seed, t, depth, leaf, u, v):
        key = module.transition_key(seed, t)
        forward, subtree, choice = module.doubling(key, depth)
        return (jax.random.key_data(key), jax.random.key_data(subtree), jax.random.key_data(choice), forward,
                module.choose_leaf(subtree, leaf, u), module.choose_leaf(subtree, leaf, jnp.nextafter(u, 1.0)),
                module.choose_doubling(choice, v), module.choose_doubling(choice, jnp.nextafter(v, 1.0)))

    def column(name, dtype):
        return np.asarray([row[name] for row in rows], dtype=dtype)

    seeds = jnp.stack(keys)[column("lane", int)]
    got = jax.jit(jax.vmap(draw))(seeds, column("t", int), column("depth", int), column("leaf", int),
                                  column("u", np.float32), column("v", np.float32))
    for words, field in zip(got[:3], ("key", "subtree", "choice"), strict=True):
        np.testing.assert_array_equal(words, column(field, np.uint32))
    np.testing.assert_array_equal(got[3], column("forward", bool))
    for decisions, expected in zip(got[4:], (False, True, False, True), strict=True):
        np.testing.assert_array_equal(decisions, expected)
    print(f"Float32 keys, directions and uniforms agree exactly at {len(rows)} counters", flush=True)


def inputs(chain):
    return {name: value(entry) for name, entry in chain["start"].items()}


def check_limits(step, key, start):
    args = (*(start[name] for name in STATE), start["step_size"], start["inverse_mass"], start["control"])
    for other in (jax.random.key(17, impl="rbg"), jax.random.split(key), jax.random.key_data(key),
                  17, jnp.int32(17)):
        refused(lambda: step(other, 1, *args), "Pass jax.random.key(17, impl='threefry2x32')")

    # 2**31 - 1 fits only as the NEXT number. A host value beyond int32 is
    # refused before conversion, even if its low word is a valid transition.
    end = 2**31 - 1
    for n in (end, end + 1, 2**32 + 1, np.int64(2**32 + 1)):
        refused(lambda: step(key, n, *args), "from 1 to 2147483646")
    compiled = jax.jit(step)
    assert int(compiled(key, jnp.int32(end - 1), *args)["transition"]) == end
    for n in (jnp.int32(end), jnp.uint32(end + 1), jnp.int32(0)):
        fails(lambda: compiled(key, n, *args), "Leave room for the next number")


def compare(case, step, keys, count):
    label = case["name"], case["metric"]
    depths, rejected = set(), 0
    for lane, (key, chain) in enumerate(zip(keys, case["chains"], strict=True)):
        start = inputs(chain)
        previous = reference = start["position0" if case["metric"] == "lowrank" else "position"]
        expected = chain["expected"]
        if case["metric"] == "lowrank":
            result = step({**start, "chain_key": key})
            wrong = differences(result, expected, 3.5e-4)
            assert not wrong, (label, lane, wrong)
            points = np.asarray(result["positions"]).T
            targets = value(expected["positions"]).T
            depths.update(np.asarray(result["depths"]).tolist())
            assert int(result["first_transition"]) == count + 1
        else:
            state = start
            number = jnp.asarray(1, dtype=int)
            points, targets = [], []
            for t, want in enumerate(expected, 1):
                result = step(key, number, *(state[n] for n in STATE), start["step_size"],
                              start["inverse_mass"], start["control"])
                wrong = differences(result, want, 3.5e-4)
                assert not wrong, (label, lane, t, wrong)
                depths.add(int(result["depth"]))
                points.append(np.asarray(result["position"]))
                targets.append(value(want["position"]))
                state, number = result, result["transition"]
            assert int(number) == count + 1
        assert len(points) == count
        for t, (point, target) in enumerate(zip(points, targets, strict=True), 1):
            stayed = np.array_equal(point, previous)
            assert stayed == np.array_equal(target, reference), (label, lane, t, "rejection")
            rejected += stayed
            previous, reference = point, target
    assert len(depths) > 1 and 0 < rejected < count * len(keys), (label, depths, rejected)
    print(f"{label} Float32 agrees with compiled Julia for {len(keys)} chains of {count} transitions, "
          f"depths {sorted(depths)}, {rejected} rejections, x64={jax.config.jax_enable_x64}", flush=True)


def segment_step(module, data):
    prepared = module.prepare_data(*(int(data[name]) for name in module.DATA))
    run = jax.jit(lambda *args: module.transition(*args, **prepared))

    def step(start):
        (out,) = run(*(start[name] for name in module.INPUTS))
        return out
    return step


def main(directory):
    data = json.loads((directory / "float32.json").read_text())
    print(f"Float32 comparison on {jax.devices()}", flush=True)
    if len(sys.argv) > 2:
        assert jax.default_backend() == sys.argv[2]
    jax.config.update("jax_enable_x64", False)
    keys = typed_keys(data["seeds"])
    draws = load(directory, "choices")
    choices(draws, keys, data["choices"])
    diagonal = next(case for case in data["cases"] if case["metric"] == "diagonal")
    step = bind_nuts(load(directory, diagonal["name"]), max_depth=data["depth"])
    compare(diagonal, jax.jit(step), keys, data["steps"])
    if jax.default_backend() == "cpu":
        check_limits(step, keys[0], inputs(diagonal["chains"][0]))
    assert not jax.config.jax_enable_x64

    jax.config.update("jax_enable_x64", True)
    keys = [jnp.int64(seed) for seed in data["seeds"]]
    choices(draws, keys, data["choices"])
    steps = {}
    for case in data["cases"]:
        name = case["name"]
        if name not in steps:
            module = load(directory, name)
            steps[name] = (segment_step(module, inputs(case["chains"][0])) if case["metric"] == "lowrank" else
                           jax.jit(bind_nuts(module, max_depth=data["depth"])))
        compare(case, steps[name], keys, data["steps"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
