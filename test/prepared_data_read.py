"""Read a generated model's prepared data first inside the fit runners' loops.

Usage: python test/prepared_data_read.py <directory from test/prepared_data_read.jl>
with the package's `python` directory and Treebars' on the path, as the Julia file sets it.

The directory holds `warmup/`, a warmuphmc export whose `model.py` ReactiveKernels
generated, so that its `prepare_data` returns a `PreparedData`, and `exchange/`,
the modules of `write_replica_exchange`. Two compiled programs of the fit
runners unpack that data (`**prepared`) for the first time inside a loop:

- the lane runner's round (`LaneExecutables.run`), which binds the bundle's
  target (`logdensity` in `rkm_bundle.py`) and evaluates it in the loops and
  branches of the warm-up's round;
- the replica runner's segment (`_sample_segments`), whose scan evaluates the
  tempered target (`logdensity` in `rkm_replica.py`), the pair's likelihood and
  the cold density.

Each runs twice from the same start: called as the jitted function, and
compiled ahead of time. Each of the four cases loads the bundle and prepares
the data anew, so that none depends on another. Both ways must return the
same values (floating-point values to about 1e-12, since they are two
compilations; integers, Booleans and keys exactly), and the densities they
return must be the model's at the positions they return, computed here in
NumPy from the data.

What a batch of two fits is given once is held as well, by the names that its
manifest gets, without a compilation: a `PreparedData` keeps its numbers in one
array for each type, and the runners share or stack such an array whole.

Every case runs even after another failed, and the script exits with 1 if any
failed.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path
import traceback

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "python")]

from rkm_bundle import FitJob, WarmupHMCBundle
from rkm_lanes import LaneExecutables, shared_inputs, shared_leaves
from rkm_replica import ReplicaExchangeBundle, _BLOCKS, _empty_blocks, _sample_segments

SHIFT, SCALE = np.array([0.5, -1.0, 2.0]), np.array([1.0, 2.0, 0.5])
INPUTS = dict(shift=SHIFT, scale=SCALE)


def log_density(q):
    """The model of test/prepared_data_read.jl at rows of positions."""
    q = np.asarray(q)
    return -np.sum(q * q, axis=-1) / 2 - np.sum((q - SHIFT) ** 2 / SCALE, axis=-1) / 2


def plain(x):
    """An array on the host; a key array as its data."""
    x = jnp.asarray(x)
    return np.asarray(jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x)


def assert_same(a, b):
    """Two compilations of one program: floating-point leaves agree to about
    1e-12, integers, Booleans and keys exactly."""
    def same(x, y):
        if np.issubdtype(x.dtype, np.inexact):
            np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_array_equal(x, y)
    jax.tree.map(same, a, b)


def prepared_data(bundle):
    prepared = bundle.prepare(INPUTS)
    assert type(prepared).__name__ == "PreparedData", type(prepared)
    return prepared


def check_shared_inputs(directory):
    """Two fits of the model share both of its inputs or none: `shift` and `scale` are one array of floats."""
    bundle = WarmupHMCBundle(directory / "warmup", chains=2, init="start")

    def named(**other):
        trees = [prepared_data(bundle), bundle.prepare(dict(INPUTS, **other))]
        return shared_inputs(trees[0], shared_leaves(trees))

    assert named() == ["scale", "shift"], named()
    assert named(shift=SHIFT + 1) == [], named(shift=SHIFT + 1)


def lane_round(directory, ahead):
    """One round of the lane runner on two chains; `ahead` compiles it before the call."""
    bundle = WarmupHMCBundle(directory / "warmup", chains=2, init="start")
    job = FitJob("prepared", INPUTS, seed=7)
    prepared = prepared_data(bundle)
    stacked = jax.tree.map(lambda x: jnp.expand_dims(x, 0), prepared)
    lane_fit = jnp.zeros(bundle.chains, dtype=jnp.int32)
    lanes = LaneExecutables(bundle, bundle.segment_length)
    template = bundle.template(prepared, bundle.segment_length)
    states = jax.tree.map(lambda x: jnp.stack([x] * bundle.chains), template)
    keys = jax.random.split(jax.random.key(job.seed), bundle.chains)
    states = lanes.start(stacked, states, jnp.ones(bundle.chains, dtype=bool), lane_fit,
                         bundle.initial_values(job, prepared), keys)
    args = (stacked, lane_fit, states, jnp.asarray(bundle.segment_evaluations))
    run = lanes.run.lower(*args).compile() if ahead else lanes.run
    states = run(*args)
    fields = jax.device_get(lanes.read(states, ("position", "logdensity", "evaluations", "in_transition", "n_states")))
    spent = fields["evaluations"] + np.where(fields["in_transition"], fields["n_states"], 0)
    assert np.all(spent == bundle.segment_evaluations), fields
    assert np.any(fields["position"] != 0), fields
    np.testing.assert_allclose(fields["logdensity"], log_density(fields["position"]), rtol=1e-10, atol=1e-10)
    return jax.tree.map(plain, states)


def replica_segment(directory, ahead):
    """One segment of the replica runner on one ladder; `ahead` compiles it before the call."""
    bundle = ReplicaExchangeBundle(directory / "warmup", methods=directory / "exchange",
        temperatures=[0, 0.5, 1], chains=2, init="start", steps=3, draws=6)
    prepared = prepared_data(bundle)
    levels, d, dtype, width = bundle.levels, len(bundle.coordinates), bundle.dtype, 4
    # One ladder: every argument but the start and the width has its axis first.
    data = jax.tree.map(lambda x: jnp.expand_dims(x, 0), prepared)
    q = jnp.asarray(np.linspace(-0.5, 0.5, levels * d).reshape(1, levels, d), dtype)
    control = jnp.zeros((1, levels, bundle.n_controls), dtype)
    metric = jnp.ones((1, levels, d), dtype)
    epsilon = jnp.full((1, levels), 0.2, dtype)
    keys = jax.random.split(jax.random.key(11), 1)
    labels = jnp.tile(jnp.arange(levels), (1, 1))
    blocks = tuple(_empty_blocks(bundle, 1, d, dtype)[name] for name in _BLOCKS)
    sample = _sample_segments(bundle)
    moving = (data, q, control, metric, epsilon, keys, labels, blocks, 0)
    # The width is a static argument: the program compiled ahead of time takes the others.
    result = sample.lower(*moving, width).compile()(*moving) if ahead else sample(*moving, width)
    (position, _, _), events = result = jax.device_get(result)
    cold, density = events[0], events[1]
    assert cold.shape == (1, width, d) and density.shape == (1, width), (cold.shape, density.shape)
    assert np.any(position != np.asarray(q)), position
    np.testing.assert_allclose(density, log_density(cold), rtol=1e-10, atol=1e-10)
    return result


RUNNERS = (("lane round", lane_round), ("replica segment", replica_segment))
WAYS = (("jitted", False), ("compiled ahead of time", True))

if __name__ == "__main__":
    directory = Path(sys.argv[1])
    failed = []
    try:
        check_shared_inputs(directory)
        print("the inputs that two fits are given once: passed", flush=True)
    except Exception:
        failed.append("the inputs that two fits are given once")
        traceback.print_exc()
        print("the inputs that two fits are given once: FAILED", flush=True)
    for runner, run in RUNNERS:
        results = []
        for way, ahead in WAYS:
            try:
                results.append(run(directory, ahead))
                print(f"{runner}, {way}: passed", flush=True)
            except Exception as error:
                failed.append(f"{runner}, {way}")
                traceback.print_exc()
                line = (str(error).strip().splitlines() or [""])[0]
                print(f"{runner}, {way}: FAILED with {type(error).__name__}: {line[:300]}", flush=True)
        if len(results) == len(WAYS):
            try:
                assert_same(*results)
                print(f"{runner}: both ways return the same values", flush=True)
            except AssertionError:
                failed.append(f"{runner}, both ways")
                traceback.print_exc()
                print(f"{runner}: FAILED, the two ways return different values", flush=True)
    if failed:
        sys.exit(1)
    print("Both runners read a generated model's prepared data first inside a loop, jitted and compiled ahead of time.")
