"""Count logical leaves and actual scalar and vmapped gradient work on the fixed panel."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from argparse import ArgumentParser
import json
from pathlib import Path
import tomllib

import blackjax
import jax
import jax.numpy as jnp

from panel_jax import load_panel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from reactive_nuts_candidate import nuts


def measure(factory, density, point, keys, states, settings):
    calls = []

    @jax.custom_vjp
    def observe(q):
        return q

    def pullback(q, cotangent):
        jax.debug.callback(lambda _: calls.append(1), q[0])
        return (cotangent,)

    observe.defvjp(lambda q: (q, q), pullback)
    def counted(q):
        return density(observe(q))

    sampler = factory(counted, settings["panel"]["step_size"], jnp.ones_like(point),
                      max_num_doublings=settings["max_depth"])
    step = jax.jit(sampler.step)
    scalar = []
    for i, key in enumerate(keys):
        calls.clear()
        initial = jax.tree.map(lambda x: x[i], states)
        _, info = jax.block_until_ready(step(key, initial))
        jax.effects_barrier()
        leaves = int(info.num_integration_steps)
        assert leaves == len(calls), (leaves, len(calls))
        scalar.append(leaves)
    calls.clear()
    batched = jax.jit(jax.vmap(sampler.step))
    _, info = jax.block_until_ready(batched(keys, states))
    jax.effects_barrier()
    leaves = list(map(int, info.num_integration_steps))
    assert leaves == scalar and len(calls) >= sum(leaves)
    return dict(logical_leaves=leaves, scalar_gradient_calls=sum(scalar),
                vmapped_gradient_calls=len(calls))


def main(output):
    settings = tomllib.loads(Path(__file__).with_name("settings.toml").read_text())
    point, density, checkpoint = load_panel(settings["panel"])
    seeds = list(range(settings["first_seed"], settings["first_seed"] + 4))
    streams = jnp.stack([jax.random.split(jax.random.key(seed), settings["burn_in"] + 1)
                         for seed in seeds])
    warmup = blackjax.nuts(density, settings["panel"]["step_size"], jnp.ones_like(point),
                           max_num_doublings=settings["max_depth"])
    states = jax.vmap(warmup.init)(jnp.broadcast_to(point, (len(seeds), *point.shape)))
    advance = jax.jit(jax.vmap(warmup.step))
    for i in range(settings["burn_in"]):
        states, _ = advance(streams[:, i], states)
    keys = streams[:, -1]
    reference = measure(blackjax.nuts, density, point, keys, states, settings)
    candidate = measure(nuts, density, point, keys, states, settings)
    assert reference["logical_leaves"] == candidate["logical_leaves"]
    assert candidate["vmapped_gradient_calls"] <= reference["vmapped_gradient_calls"]
    result = dict(seeds=seeds, burn_in=settings["burn_in"], device=jax.devices()[0].device_kind, checkpoint=checkpoint,
                  blackjax=reference, candidate=candidate)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with jax.enable_x64(True):
        main(parser.parse_args().output)
