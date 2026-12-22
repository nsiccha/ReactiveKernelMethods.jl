"""PROTOTYPE: what draws inside the method cost in the emitted JAX modules.

    python benchmark/random_draws.py <directory written by benchmark/random_draws.jl>

"Today" is the shipped module, which takes the momentum and the uniform as
inputs: its caller draws them with `jax.random` inside the same jitted
function. The new module takes a stream and draws inside the method. Both run
`STEPS` transitions in one `lax.scan`, alone and as a batch of chains.
"""
import importlib
import sys
import time

sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])

STEPS = 200


def target(q, control):
    return -jnp.vdot(q, q) / 2, -q


def density(q, control):
    return -jnp.vdot(q, q) / 2


def call(module, step, values):
    return dict(zip(module.OUTPUTS, step(*(values[n] for n in module.INPUTS)), strict=True))


def chains(module, step, fixed, variates):
    """`STEPS` transitions from one seed; `variates(seed, t)` gives the step its random inputs."""
    def run(seed, position):
        def one(q, t):
            return call(module, step, fixed | dict(position=q) | variates(seed, t))["position"], ()
        return jax.lax.scan(one, position, jnp.arange(STEPS))[0]
    return run


def host_draws(name, d, scale):
    def variates(seed, t):
        key = jax.random.fold_in(jax.random.key(seed), t)
        normal_key, uniform_key = jax.random.split(key)
        return {name: jax.random.normal(normal_key, (d,)) * scale, "uniform": jax.random.uniform(uniform_key)}
    return variates


def stream(seed, t):
    return dict(rng=dict(key=jnp.asarray(seed * 1_000_003 + t, jnp.int64), counter=jnp.asarray(0, jnp.int64)))


def seconds(fn, *args, repeats=7):
    jax.block_until_ready(fn(*args))
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        best = min(best, time.perf_counter() - start)
    return best


def row(label, d, today, new, batch):
    position = jnp.linspace(-.5, .75, d)
    seeds = jnp.arange(batch, dtype=jnp.int64)
    positions = jnp.tile(position, (batch, 1))
    one = [seconds(jax.jit(f), jnp.asarray(1, jnp.int64), position) for f in (today, new)]
    many = [seconds(jax.jit(jax.vmap(f)), seeds, positions) for f in (today, new)]
    us = lambda s, chains: 1e6 * s / STEPS / chains
    print(f"| {label} | {d} | {us(one[0], 1):.2f} us | {us(one[1], 1):.2f} us | {one[1] / one[0]:.2f} | "
          f"{us(many[0], batch):.3f} us | {us(many[1], batch):.3f} us | {many[1] / many[0]:.2f} |")


if __name__ == "__main__":
    print(f"JAX {jax.__version__} on {jax.devices()[0]}; times are per transition and chain, fastest of 7 runs.\n")
    print("| sampler | d | one chain, today | one chain, in the method | ratio | "
          "1000 chains, today | 1000 chains, in the method | ratio |")
    print("|---|---|---|---|---|---|---|---|")
    for d in (10, 1000):
        ones = jnp.ones(d)
        old, new = (importlib.import_module(f"hmc_{kind}_{d}") for kind in ("today", "stream"))
        fixed = dict(step_size=.125, n_steps=10, inverse_mass=ones, control=())
        row("HMC, 10 leapfrog steps", d,
            chains(old, old.bind(value_and_gradient=target).transition, fixed, host_draws("momentum", d, 1.)),
            chains(new, new.bind(value_and_gradient=target).transition, fixed, stream), 1000)
        old, new = (importlib.import_module(f"mh_{kind}_{d}") for kind in ("today", "stream"))
        fixed = dict(scale=.5, control=())
        row("Metropolis", d,
            chains(old, old.bind(logdensity=density).transition, fixed, host_draws("noise", d, 1.)),
            chains(new, new.bind(logdensity=density).transition, fixed, stream), 1000)
