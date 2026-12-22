"""What draws inside the method cost in the emitted JAX modules.

    python benchmark/random_draws.py DIRECTORY OUT D [D ...]

Called by benchmark/random_draws_compare.jl, which writes the modules to
DIRECTORY. Appends `time jax SAMPLER D KIND CHAINS MICROSECONDS` lines to OUT:
microseconds for one transition of one chain, the fastest of 5 runs.

"today" is the shipped module, which takes the momentum and the uniform as
inputs: its caller draws them with `jax.random` inside the same jitted
function. "stream" is the module that takes a stream and draws inside the
method; it exists only where the package's constructors take a stream. Both run `STEPS`
transitions in one `lax.scan`, alone and as a batch of `CHAINS` chains.
"""
import importlib
import os
import sys
import time

sys.dont_write_bytecode = True

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
directory, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, directory)

STEPS = 100
CHAINS = 100


def target(q, control):
    return -jnp.vdot(q, q) / 2, -q


def density(q, control):
    return -jnp.vdot(q, q) / 2


def call(module, step, values):
    return dict(zip(module.OUTPUTS, step(*(values[n] for n in module.INPUTS)), strict=True))


def chain(module, step, fixed, variates):
    """`STEPS` transitions from one seed; `variates(seed, t)` gives the step its random inputs."""
    def run(seed, position):
        def one(q, t):
            return call(module, step, fixed | dict(position=q) | variates(seed, t))["position"], ()
        return jax.lax.scan(one, position, jnp.arange(STEPS))[0]
    return run


def host_draws(name, d):
    def variates(seed, t):
        key = jax.random.fold_in(jax.random.key(seed), t)
        normal_key, uniform_key = jax.random.split(key)
        return {name: jax.random.normal(normal_key, (d,)), "uniform": jax.random.uniform(uniform_key)}
    return variates


def stream(seed, t):
    return dict(rng=dict(key=jnp.asarray(seed * 1_000_003 + t, jnp.int64), counter=jnp.asarray(0, jnp.int64)))


def seconds(fn, *args, repeats=5):
    jax.block_until_ready(fn(*args))
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        best = min(best, time.perf_counter() - start)
    return best


def measure(file, sampler, d, kind, run):
    position = jnp.linspace(-.5, .75, d)
    one = seconds(jax.jit(run), jnp.asarray(1, jnp.int64), position)
    many = seconds(jax.jit(jax.vmap(run)), jnp.arange(CHAINS, dtype=jnp.int64), jnp.tile(position, (CHAINS, 1)))
    file.write(f"time jax {sampler} {d} {kind} 1 {1e6 * one / STEPS:.3f}\n")
    file.write(f"time jax {sampler} {d} {kind} {CHAINS} {1e6 * many / STEPS / CHAINS:.4f}\n")


if __name__ == "__main__":
    with open(out, "a") as file:
        file.write(f"jax {jax.__version__} device={jax.devices()[0]} steps={STEPS}\n")
        for d in map(int, sys.argv[3:]):
            samplers = (("hmc10", "hmc", "momentum", dict(step_size=.125, n_steps=10, inverse_mass=jnp.ones(d), control=()),
                         lambda module: module.bind(value_and_gradient=target).transition),
                        ("metropolis", "mh", "noise", dict(scale=.5, control=()),
                         lambda module: module.bind(logdensity=density).transition))
            for sampler, stem, variate, fixed, bound in samplers:
                today = importlib.import_module(f"{stem}_today_{d}")
                measure(file, sampler, d, "today", chain(today, bound(today), fixed, host_draws(variate, d)))
                if os.path.exists(f"{directory}/{stem}_stream_{d}.py"):
                    new = importlib.import_module(f"{stem}_stream_{d}")
                    measure(file, sampler, d, "stream", chain(new, bound(new), fixed, stream))
